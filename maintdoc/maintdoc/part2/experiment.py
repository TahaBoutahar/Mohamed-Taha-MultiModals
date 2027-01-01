"""Entraînement par paires et comparaison sur les mêmes candidats de la partie I."""
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .dataset import BASE, load, root, snapshot, metrics, passage


def device():
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


class Ranker:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device())
        if self.model.config.num_labels != 1:
            raise ValueError("Un score par paire est requis.")
        self.model.eval()

    def logits(self, question, rows):
        inputs = self.tokenizer([question] * len(rows), [passage(r) for r in rows],
                                padding=True, truncation=True, max_length=512, return_tensors="pt")
        return self.model(**inputs.to(self.model.device)).logits.flatten()

    @torch.inference_mode()
    def order(self, question, rows):
        self.model.eval()
        scores = []
        for i in range(0, len(rows), 4):
            scores.extend(self.logits(question, rows[i:i+4]).cpu().tolist())
        return [r for _, r in sorted(zip(scores, rows), key=lambda pair: -pair[0])]


def pair_loss(ranker, r, pool):
    pos, neg = ranker.logits(r["question"], [pool[r["positive"]], pool[r["negative"]]])
    return torch.nn.functional.softplus(neg - pos)


def train(groups, epochs=2, demo=False, notify=lambda text: None):
    parts, pools = load(groups)
    if not all(parts.values()):
        raise ValueError("Il faut des exemples vérifiés dans les trois partitions.")
    if not demo and not 800 <= sum(map(len, parts.values())) <= 1500:
        raise ValueError("Le protocole V2 prévoit 800 à 1 500 exemples. Utilisez le mode essai pour un petit jeu.")
    if not 1 <= epochs <= 10:
        raise ValueError("Nombre d'époques hors limites.")
    torch.manual_seed(42)
    rng = random.Random(42)
    run = root(groups) / datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S-%f")
    run.mkdir()
    ranker = Ranker(BASE)
    optimizer = torch.optim.AdamW(ranker.model.parameters(), lr=1e-5)
    info = dict(base=BASE, dataset=snapshot(parts, pools), demo=demo, seed=42,
                learning_rate=1e-5, counts={k: len(v) for k, v in parts.items()}, history=[])
    best = float("inf")
    for epoch in range(1, epochs + 1):
        ranker.model.train()
        losses = []
        for i, r in enumerate(rng.sample(parts["train"], len(parts["train"])), 1):
            optimizer.zero_grad(set_to_none=True)
            loss = pair_loss(ranker, r, pools["train"])
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ranker.model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if i == 1 or i % 10 == 0:
                notify(f"Époque {epoch}/{epochs} · paire {i}/{len(parts['train'])}")
        ranker.model.eval()
        with torch.inference_mode():
            val = mean(pair_loss(ranker, r, pools["validation"]).item() for r in parts["validation"])
        info["history"].append(dict(epoch=epoch, train_loss=mean(losses), validation_loss=val))
        if val < best:
            best = val
            info["best_epoch"] = epoch
            ranker.model.save_pretrained(run / "model", safe_serialization=True)
            ranker.tokenizer.save_pretrained(run / "model")
    if "best_epoch" not in info:
        raise ValueError("Aucun modèle valide.")
    (run / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return run


def compare(groups, run, models, notify=lambda text: None):
    from maintdoc.part1.rag_v2 import retrieve_candidates
    parts, pools = load(groups)
    info = json.loads((run / "run.json").read_text())
    if info["dataset"] != snapshot(parts, pools):
        raise ValueError("Le jeu a changé depuis cet entraînement.")
    selected = sorted({r["doc"] for r in pools["test"].values()})
    original, adapted = Ranker(info["base"]), Ranker(run / "model")
    results = []
    for i, r in enumerate(parts["test"], 1):
        notify(f"Évaluation · question {i}/{len(parts['test'])}")
        q = r["question"]
        candidates = retrieve_candidates(models, q, groups, selected)
        for name, ranker in (("RRF", None), ("Origine", original), ("Adapté", adapted)):
            rows = ranker.order(q, candidates) if ranker else candidates
            ids = [row["id"] for row in rows]
            results.append(dict(qid=r["id"], method=name, top=ids[:10],
                                **metrics(ids, r["positive"])))
    report = {"dataset": info["dataset"], "results": results, "scores": []}
    for name in ("RRF", "Origine", "Adapté"):
        entries = [r for r in results if r["method"] == name]
        report["scores"].append({"Méthode": name, **{
            k: mean(r[k] for r in entries) for k in ("Recall@5", "nDCG@5", "MRR@10")}})
    (run / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
