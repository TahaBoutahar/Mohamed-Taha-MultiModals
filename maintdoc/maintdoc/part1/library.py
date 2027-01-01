"""Bibliothèque locale. Filtrer en SQL avant de lire les vecteurs ou les fichiers."""
import hashlib
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .config import EMBEDDINGS

ROOT = Path(os.getenv("MAINTDOC_DATA", Path.home() / ".maintdoc"))
CAPTION_INDEX = EMBEDDINGS != "clip"
INDEX = {
    "ollama": "embeddinggemma-qwenvl-v1",
    "clip": "minilm-clip-multilingual-v1",
    "openai": "openai-embedding3small-gpt54mini-v1",
}[EMBEDDINGS]


@contextmanager
def connection():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(ROOT / "library.sqlite3", timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS documents(
              id TEXT PRIMARY KEY, name TEXT, version TEXT, family TEXT,
              access_group TEXT, revision TEXT, pdf BLOB);
            CREATE TABLE IF NOT EXISTS elements(
              id TEXT PRIMARY KEY, doc TEXT, page INTEGER, kind TEXT, label TEXT,
              content TEXT, image BLOB, embedding BLOB, visual BLOB);
            CREATE INDEX IF NOT EXISTS by_doc ON elements(doc);
            """)
            yield db
    finally:
        db.close()


def identity(data, family, version, group):
    return hashlib.sha256(data + repr((family, version, group)).encode()).hexdigest()


def pack(vector):
    return np.asarray(vector, dtype="<f4").tobytes() if vector is not None else None


def save(data, name, family, version, group, groups, rows):
    if group not in groups or not family.strip() or not version.strip() or not rows:
        raise ValueError("Vérifiez le groupe, la famille, la version et le contenu du PDF.")
    doc = identity(data, family, version, group)
    if CAPTION_INDEX:
        doc = hashlib.sha256((INDEX + doc).encode()).hexdigest()
    with connection() as db:
        db.execute("INSERT OR REPLACE INTO documents VALUES(?,?,?,?,?,?,?)",
                   (doc, name, version, family, group, INDEX, data))
        db.execute("DELETE FROM elements WHERE doc=?", (doc,))
        db.executemany("INSERT INTO elements VALUES(?,?,?,?,?,?,?,?,?)", [
            (f"{doc}:{i}", doc, r["page"], r["kind"], r["label"], r["content"],
             r.get("image"), pack(r["embedding"]), pack(r.get("visual")))
            for i, r in enumerate(rows, 1)])
    return doc


def catalog(groups):
    with connection() as db:
        return [dict(r) for r in db.execute(
            "SELECT id,name,version,family,access_group FROM documents WHERE revision=? "
            "AND access_group IN (" + ",".join("?" for _ in groups) + ") ORDER BY family,name",
            (INDEX, *groups))]


def candidates(groups, selected):
    allowed = {d["id"] for d in catalog(groups)} & set(selected)
    if not allowed:
        return []
    with connection() as db:
        return [dict(r) for r in db.execute(
            "SELECT e.id,e.doc,e.page,e.kind,e.label,e.content,e.embedding,e.visual,"
            "d.name,d.version,d.family FROM elements e JOIN documents d ON e.doc=d.id "
            "WHERE d.id IN (" + ",".join("?" for _ in allowed) + ") "
            "AND d.access_group IN (" + ",".join("?" for _ in groups) + ")",
            (*allowed, *groups))]


def asset(element_id, groups, pdf=False):
    column = "d.pdf" if pdf else "e.image"
    with connection() as db:
        row = db.execute("SELECT " + column + " FROM elements e JOIN documents d ON e.doc=d.id "
                         "WHERE e.id=? AND d.access_group IN (" + ",".join("?" for _ in groups) + ")",
                         (element_id, *groups)).fetchone()
    if row is None:
        raise PermissionError("Accès refusé à la source.")
    return row[0]
