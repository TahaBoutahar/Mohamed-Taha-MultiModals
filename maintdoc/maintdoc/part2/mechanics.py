"""Train the MaintDoc ranker on an external, vote-labeled corpus, isolated from manual annotations."""
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import mean
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download

from .dataset import BASE, metrics
from .experiment import Ranker
from ..part1 import library

DATASET = "flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl"
REV = "5ce5373dcaed72457e1b61860d7368dca0f10179"
FILE = "mechanics.stackexchange.com.jsonl.gz"
MODEL_REV = "1427fd652930e4ba29e8149678df786c240d8825"
ROOT = library.ROOT / "part2" / "mechanics"
SEED = 42
BATCH = 8
LENGTH = 192


def base_path():
    return snapshot_download(BASE, revision=MODEL_REV, allow_patterns=[
        "*.json", "*.model", "model.safetensors", "vocab.txt"])


def corpus():
    path = hf_hub_download(DATASET, FILE, repo_type="dataset", revision=REV)
    with gzip.open(path) as stream:
        raw = list(enumerate(map(json.loads, stream)))
    random.Random(SEED).shuffle(raw)
    seen, data = set(), []
    for idx, (question, answer) in raw:
        q, a = (" ".join(x.split()) for x in (question, answer))
        if not (75 <= len(q) <= 400 and 125 <= len(a) <= 400):
            continue
        if re.search(r"https?://|www[.]|@|\d{8}", q + a, re.I):
            continue
        keys = {re.sub(r"\W", "", text.casefold()) for text in (q, a)}
        if seen & keys:
            continue
        seen.update(keys)
        data.append((idx, q, a))
        if len(data) == 1000:
            break
    if len(data) != 1000:
        raise ValueError("Not enough distinct source rows")
    return {"train": data[:800], "validation": data[800:900], "test": data[900:]}


def negatives(rows):
    """Mine a competing answer by lexical similarity within each partition."""
    def words(text):
        return set(re.findall(r"[a-z0-9]{3,}", text.lower()))
    answers = [words(a) for _, _, a in rows]
    counts = {}
    for terms in answers:
        for word in terms:
            counts[word] = counts.get(word, 0) + 1
    weights = {w: np.log((len(rows)+1)/(n+1)) for w, n in counts.items()}
    output = []
    for i, (_, question, _) in enumerate(rows):
        terms = words(question)
        scores = [sum(weights[w] for w in sorted(terms & a)) / max(1, len(a))**0.5
                  if j != i else -1 for j, a in enumerate(answers)]
        output.append(int(np.argmax(scores)))
    return output


def batches(ranker, rows, rivals):
    questions, answers = [], []
    for i, (_, q, a) in enumerate(rows):
        questions.extend([q, q])
        answers.extend(["Maintenance " + a, "Maintenance " + rows[rivals[i]][2]])
    inputs = ranker.tokenizer(questions, answers, padding="max_length", truncation=True,
                              max_length=LENGTH, return_tensors="pt")
    return {name: tensor.to(ranker.model.device) for name, tensor in inputs.items()}


def losses(model, inputs, ids):
    indices = torch.tensor([k for i in ids for k in (2*i, 2*i+1)], device=model.device)
    scores = model(**{k: v.index_select(0, indices) for k, v in inputs.items()}).logits.view(-1, 2)
    return torch.nn.functional.softplus(scores[:, 1] - scores[:, 0])


@torch.no_grad()
def validate(model, inputs):
    model.eval()
    n = len(inputs["input_ids"]) // 2
    values = torch.cat([losses(model, inputs, range(i, min(i+BATCH, n))) for i in range(0, n, BATCH)])
    return values.mean().item()


def train():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    rows = corpus()
    ranker = Ranker(base_path())
    model = ranker.model
    # Preserve the multilingual embeddings and lower layers on low-memory machines.
    model.roberta.embeddings.requires_grad_(False)
    model.roberta.encoder.layer[:8].requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    run = ROOT / time.strftime("run-%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    print("Run", run, model.device, flush=True)
    info = dict(base=BASE, revision=MODEL_REV, dataset=DATASET, dataset_revision=REV,
                file=FILE, labels="Community top-voted answers, automatically mined negatives",
                counts={k: len(v) for k,v in rows.items()}, seed=SEED, batch=BATCH,
                max_length=LENGTH, learning_rate=1e-5, trainable=sum(p.numel() for p in params),
                frozen_lower_layers=8, history=[])
    manifest = {k: [r[0] for r in v] for k,v in rows.items()}
    (run / "splits.json").write_text(json.dumps(manifest))
    tensors = {k: batches(ranker, rows[k], negatives(rows[k])) for k in ("train","validation")}
    info["initial_validation_loss"] = validate(model, tensors["validation"])
    print("Initial validation", info["initial_validation_loss"], flush=True)
    best = float("inf")
    for epoch in (1,2):
        model.train()
        order = list(range(len(rows["train"])))
        rng.shuffle(order)
        values = []
        for step in range(0, len(order), BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = losses(model, tensors["train"], order[step:step+BATCH]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            values.append(loss.item())
            if step % 80 == 0:
                print(epoch, step+BATCH, round(mean(values),4), time.strftime("%H:%M:%S"), flush=True)
        val = validate(model, tensors["validation"])
        info["history"].append(dict(epoch=epoch, train_loss=mean(values), validation_loss=val))
        if val < best:
            best = val
            info["best_epoch"] = epoch
            model.save_pretrained(run / "model", safe_serialization=True)
            ranker.tokenizer.save_pretrained(run / "model")
        (run/"run.json").write_text(json.dumps(info, indent=2))
        print(info["history"][-1], flush=True)
    return run


def evaluate(run):
    """Use identical top-18 EmbeddingGemma candidates, without inserting missed positives."""
    from ..part1.config import EMBEDDINGS, Settings
    from ..part1.rag_v2 import Models
    if EMBEDDINGS != "ollama":
        raise ValueError("Use local EmbeddingGemma for this benchmark")
    data = corpus()
    if json.loads((run/"splits.json").read_text()) != {k: [r[0] for r in v] for k,v in data.items()}:
        raise ValueError("Source split mismatch")
    info = json.loads((run/"run.json").read_text())
    if len(info["history"]) != 2:
        raise ValueError("Training still in progress")
    test = data["test"]
    model = Models(Settings())
    queries = [row[1] for row in test]
    docs = ["Maintenance " + row[2] for row in test]
    print("Embedding test candidates", flush=True)
    similarity = model.embed_texts(queries) @ model.embed_texts(docs).T
    candidates = np.argsort(-similarity, axis=1, kind="stable")[:, :18]
    orders = {"EmbeddingGemma": candidates.tolist()}
    terms = [set(re.findall(r"\w{3,}", a.casefold())) for _,_,a in test]
    orders["MaintDoc"] = []
    for i, q in enumerate(queries):
        words = set(re.findall(r"\w{3,}", q.casefold()))
        orders["MaintDoc"].append(sorted(candidates[i].tolist(), key=lambda j:
            -(.7*similarity[i,j]+.3*len(words & terms[j])/max(1,len(words)))))
    for label, path in [("Original",base_path()),("Adapted",run/"model")]:
        print("Scoring",label,flush=True)
        ranker = Ranker(path)
        pairs = [(q,docs[j]) for i,q in enumerate(queries) for j in candidates[i]]
        values = []
        with torch.inference_mode():
            for i in range(0,len(pairs),16):
                questions, passages = zip(*pairs[i:i+16])
                inputs = ranker.tokenizer(list(questions),list(passages),padding="max_length",
                                           truncation=True,max_length=LENGTH,return_tensors="pt")
                values.extend(ranker.model(**inputs.to(ranker.model.device)).logits.flatten().tolist())
        scores = np.asarray(values).reshape(candidates.shape)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        orders[label] = np.take_along_axis(candidates,np.argsort(-scores,axis=1),axis=1).tolist()
        del ranker
    report = {"test_count":len(test),"candidate_count":18,"scores":[],"ranks":{}}
    for label, ranking in orders.items():
        rows = [metrics(ids,i) for i,ids in enumerate(ranking)]
        report["scores"].append({"Method":label, **{key:mean(row[key] for row in rows) for key in rows[0]}})
        report["ranks"][label] = [ids.index(i)+1 if i in ids else None for i,ids in enumerate(ranking)]
    report["model_sha256"] = hashlib.sha256((run/"model"/"model.safetensors").read_bytes()).hexdigest()
    (run/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(report["scores"],flush=True)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    evaluate(train() if args.train else args.evaluate)
