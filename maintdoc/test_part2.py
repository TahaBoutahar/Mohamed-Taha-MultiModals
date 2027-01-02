"""Contrôles de la séparation documentaire et des métriques sans modèle distant."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maintdoc.part1 import library
from maintdoc.part2.dataset import annotate, load, metrics, split_map


class PartTwoTests(unittest.TestCase):
    def test_rank_boundaries(self):
        ids = list(range(12))
        self.assertEqual(metrics(ids, 0), {"Recall@5": 1, "nDCG@5": 1, "MRR@10": 1})
        self.assertEqual(metrics(ids, 4)["Recall@5"], 1)
        self.assertEqual(metrics(ids, 5)["nDCG@5"], 0)
        self.assertAlmostEqual(metrics(ids, 9)["MRR@10"], .1)
        self.assertEqual(metrics(ids, 10)["MRR@10"], 0)
        self.assertEqual(sum(metrics(ids, -1).values()), 0)

    def test_split_leakage(self):
        with self.assertRaises(ValueError):
            split_map([dict(split=s, documents=["manual"]) for s in ("train", "test")])

    def test_copied_pdf_is_detected(self):
        with TemporaryDirectory() as tmp, patch.object(library, "ROOT", Path(tmp)):
            groups = ("demo",)
            rows = [dict(page=1, label="Passage", kind="texte", content=t, embedding=[1., 0.])
                    for t in ("alarme rouge", "alarme orange")]
            def add(split):
                doc = library.save(b"same pdf", "a.pdf", "family", split, "demo", groups, rows)
                annotate(groups, split, "question " + split, [doc], doc + ":1", doc + ":2", "test")
            add("train")
            with self.assertRaises(ValueError):
                add("test")
            self.assertEqual(len(load(groups)[0]["train"]), 1)


class EvidenceSelectionTests(unittest.TestCase):
    def test_remove_only_repeated_text_on_same_page(self):
        from maintdoc.part2.dataset import distinct_evidence
        page = dict(doc="a", page=1, kind="page", content="code A\nDescription automatique B")
        text = dict(page, kind="texte", content="code A")
        rest = [dict(text, page=2), dict(text, doc="b"), dict(text, content="code C"),
                dict(text, content="B"), dict(text, kind="tableau")]
        self.assertEqual(distinct_evidence([page, text, *rest], limit=6), [page, *rest])
