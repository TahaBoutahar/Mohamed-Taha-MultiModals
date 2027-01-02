"""Annotations vérifiées. Les passages restent dans la bibliothèque privée de la partie I."""
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing

from maintdoc.part1 import library
from maintdoc.part1.config import CLOUD

BASE = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
SPLITS = ("train", "validation", "test")


def root(groups):
    # Séparer les expériences et les modèles par groupe d'accès.
    if len(groups) != 1:
        raise ValueError("Sélectionnez un seul groupe pour l'expérience.")
    path = library.ROOT / "part2" / hashlib.sha256(groups[0].encode()).hexdigest()[:16]
    if CLOUD:
        path = path / library.INDEX
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def passage(row):
    return row["family"] + " " + row["content"]


def connect(groups):
    db = sqlite3.connect(root(groups) / "labels.sqlite3", timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS labels (qid TEXT PRIMARY KEY, record TEXT NOT NULL)")
    return db


def records(groups):
    with closing(connect(groups)) as db:
        return [json.loads(r[0]) for r in db.execute("SELECT record FROM labels ORDER BY qid")]


def split_map(labels):
    mapping = {}
    for r in labels:
        if r["split"] not in SPLITS:
            raise ValueError("Partition inconnue.")
        for doc in r["documents"]:
            if mapping.setdefault(doc, r["split"]) != r["split"]:
                raise ValueError("Un document est présent dans plusieurs partitions.")
    return mapping


def annotate(groups, split, question, documents, positive, negative, reviewer):
    question = question.strip()
    if not question or not reviewer.strip() or positive == negative:
        raise ValueError("Question, relecteur et deux passages distincts requis.")
    documents = sorted(set(documents))
    rows = {r["id"]: r for r in library.candidates(groups, documents)}
    if not {positive, negative} <= rows.keys() or {r["doc"] for r in rows.values()} != set(documents):
        raise ValueError("Document indisponible ou non autorisé.")
    if rows[positive]["content"].strip() == rows[negative]["content"].strip():
        raise ValueError("Les deux extraits ont le même contenu.")
    qid = digest(" ".join(question.casefold().split()))
    record = dict(id=qid, question=question, split=split, documents=documents,
                  positive=positive, negative=negative, reviewer=reviewer.strip(),
                  verified=True, hashes={i: digest(passage(rows[i])) for i in (positive, negative)})
    with closing(connect(groups)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        existing = [json.loads(r[0]) for r in db.execute("SELECT record FROM labels")]
        assigned = split_map(existing + [record])
        # Ne pas enregistrer une annotation qui rendrait le jeu inutilisable.
        other_docs = [d for d, partition in assigned.items() if partition != split]
        if other_docs:
            fingerprints = {hashlib.sha256(library.asset(d + ":1", groups, pdf=True)).digest()
                            for d in documents}
            for other in other_docs:
                if hashlib.sha256(library.asset(other + ":1", groups, pdf=True)).digest() in fingerprints:
                    raise ValueError("Ce PDF existe déjà dans une autre partition.")
        if any(r["id"] == qid for r in existing):
            raise ValueError("Question déjà annotée.")
        db.execute("INSERT INTO labels VALUES (?,?)", (qid, json.dumps(record, ensure_ascii=False)))


def withdraw(groups, qid, reviewer):
    """Retirer sa propre annotation. Les rapports historiques restent inchangés."""
    with closing(connect(groups)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT record FROM labels WHERE qid=?", (qid,)).fetchone()
        if not row or json.loads(row[0])["reviewer"] != reviewer:
            raise ValueError("Annotation indisponible.")
        db.execute("DELETE FROM labels WHERE qid=?", (qid,))


def load(groups):
    labels = records(groups)
    mapping = split_map(labels)
    docs = {d["id"] for d in library.catalog(groups)}
    if not mapping.keys() <= docs:
        raise ValueError("Document retiré ou accès refusé.")
    parts = {s: [] for s in SPLITS}
    pools = {}
    seen = {}
    for split in SPLITS:
        ids = [doc for doc, s in mapping.items() if s == split]
        pools[split] = {r["id"]: r for r in library.candidates(groups, ids)}
        # Un même PDF peut être importé sous des versions différentes.
        for doc in ids:
            first = next(r for r in pools[split].values() if r["doc"] == doc)
            fingerprint = hashlib.sha256(library.asset(first["id"], groups, pdf=True)).hexdigest()
            if seen.setdefault(fingerprint, split) != split:
                raise ValueError("PDF identique dans plusieurs partitions.")
    for r in labels:
        pool = pools[r["split"]]
        if not r["verified"] or not r["reviewer"]:
            raise ValueError("Annotation non vérifiée.")
        for i in (r["positive"], r["negative"]):
            if i not in pool or digest(passage(pool[i])) != r["hashes"][i]:
                raise ValueError("Un extrait annoté a changé. Revoyez les annotations.")
        parts[r["split"]].append(r)
    return parts, pools


def metrics(ids, positive):
    """Une référence pertinente annotée par question. Une absence vaut zéro."""
    import math
    rank = ids.index(positive) + 1 if positive in ids else None
    return {"Recall@5": float(bool(rank and rank <= 5)),
            "nDCG@5": 1 / math.log2(rank + 1) if rank and rank <= 5 else 0.0,
            "MRR@10": 1 / rank if rank and rank <= 10 else 0.0}


def snapshot(parts, pools):
    signature = {s: [(i, digest(passage(row))) for i, row in sorted(rows.items())]
                 for s, rows in pools.items()}
    return digest(json.dumps([parts, signature], sort_keys=True))


def distinct_evidence(ranked, limit=5):
    """Avoid treating a text chunk repeated on the same PDF page as another source."""
    selected = []
    for row in ranked:
        content = row["content"].strip()
        if row["kind"] == "texte" and content and any(
            prev["doc"] == row["doc"] and prev["page"] == row["page"]
            and prev["kind"] == "page"
            and content in prev["content"][:1200].split("\nDescription automatique ", 1)[0]
            for prev in selected
        ):
            continue
        selected.append(row)
        if len(selected) == limit:
            break
    return selected
