"""Recherche locale par similarité cosinus sur un seul PDF."""
import numpy as np
from llama_index.core.node_parser import SentenceSplitter
from .extraction import extract_pdf
from .models import OpenSourceModels
from .config import Settings


class MaintDocPart1:
    def __init__(self, data, filename, visuals=False):
        self.models = OpenSourceModels(Settings())
        self.rows, self.images = [], []
        self.filename = filename
        splitter = SentenceSplitter(chunk_size=140, chunk_overlap=25)
        for item in extract_pdf(data, filename, visuals):
            if item.kind == "image":
                if visuals:
                    self.images.append(len(self.rows))
                    self.rows.append(dict(content=self.models.caption(item.image),
                                          image=item.image, page=item.page, kind="image"))
            else:
                for chunk in splitter.split_text(item.content):
                    self.rows.append(dict(content=chunk, page=item.page, kind=item.kind))
        if not self.rows:
            raise ValueError("Aucun contenu lisible. Essayez l’option images.")
        self.vectors = np.asarray(self.models.embed_texts([row["content"] for row in self.rows]))
        if self.images:
            self.visual = np.asarray([self.models.embed_images([self.rows[i]["image"]])[0]
                                      for i in self.images])

    def retrieve(self, question):
        scores = self.vectors @ self.models.embed_texts([question])[0]
        if self.images:
            clip = self.visual @ self.models.embed_clip_text([question])[0]
            scores[self.images] = np.maximum(scores[self.images], clip)
        return [dict(self.rows[i], score=float(scores[i]))
                for i in np.argsort(-scores)[:4] if scores[i] > 0.15]

    def answer(self, question, rows):
        context = "\n\n".join(
            f"[{i}] {self.filename} p. {s['page']} ({s['kind']})\n{s['content']}"
            for i, s in enumerate(rows, 1))
        return self.models.generate(question, context)
