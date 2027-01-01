"""Tests locaux sans téléchargement de modèles."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from maintdoc.part1 import library
from maintdoc.part1.rag_v2 import Claim, Draft, Review, answer


class LibraryTests(unittest.TestCase):
    def test_permissions_and_reindexing(self):
        with TemporaryDirectory() as folder, patch.object(library, "ROOT", Path(folder)):
            rows = [dict(page=1, kind="texte", label="Passage 1",
                         content="Extrait test", embedding=[1., 0.])]
            for _ in range(2):
                doc = library.save(b"pdf", "manuel.pdf", "pompes", "1", "A", ["A"], rows)
            found = library.candidates(["A"], [doc])
            self.assertEqual(len(found), 1)
            self.assertEqual(library.candidates(["B"], [doc]), [])
            self.assertEqual(library.catalog(["B"]), [])
            self.assertEqual(library.asset(found[0]["id"], ["A"], pdf=True), b"pdf")
            with self.assertRaises(PermissionError):
                library.asset(found[0]["id"], ["B"], pdf=True)


class EvidenceTests(unittest.TestCase):
    rows = [dict(content="Le voyant est orange.", family="pompes",
                 version="1", visual=None, kind="texte")]

    def test_missing_or_invented_evidence(self):
        model = Mock()
        self.assertEqual(answer(model, "Voyant ?", [], ["A"])["status"], "insufficient")
        model.ask.assert_not_called()
        for number, quote in [(2, "orange"), (1, "vert")]:
            model.ask.return_value = Draft(status="answer", clarification="", claims=[
                Claim(text="Voyant", source=number, quote=quote)])
            self.assertFalse(answer(model, "Voyant ?", self.rows, ["A"])["claims"])

    def test_pdf_line_break_keeps_original_quote(self):
        model = Mock()
        row = dict(self.rows[0], content="Le voyant\nest orange.")
        model.ask.side_effect = [
            Draft(status="answer", clarification="", claims=[
                Claim(text="Orange", source=1, quote="Le voyant est orange.")]),
            Review(supported=[1], contradiction=False)]
        result = answer(model, "Voyant ?", [row], ["A"])
        self.assertEqual(result["claims"][0]["quote"], row["content"])

    def test_review_required(self):
        model = Mock()
        draft = Draft(status="answer", clarification="", claims=[
            Claim(text="Orange", source=1, quote="orange")])
        for ids, conflict, expected in [([], False, "insufficient"), ([1], True, "conflict"),
                                        ([1], False, "answer")]:
            model.ask.side_effect = [draft, Review(supported=ids, contradiction=conflict)]
            self.assertEqual(answer(model, "Voyant ?", self.rows, ["A"])["status"], expected)
