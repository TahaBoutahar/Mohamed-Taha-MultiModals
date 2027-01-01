"""Tests hors ligne — aucun appel à un fournisseur ni entraînement."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from maintdoc.part1 import cloud, library, rag_v2 as rag
from maintdoc.part1.config import Settings


def reply(data):
    response = Mock(status_code=200)
    response.json.return_value = data
    return response


class ProviderTests(unittest.TestCase):
    def test_startup_indexes(self):
        script = ("from maintdoc.part1.library import INDEX; "
                  "from maintdoc.part1.config import PROVIDER; print(PROVIDER, INDEX)")
        for name, expected in [("", "ollama embeddinggemma-qwenvl-v1"),
                               ("openai", "openai openai-embedding3small-gpt54mini-v1")]:
            env = dict(os.environ)
            env.pop("MAINTDOC_PROVIDER", None)
            env.pop("MAINTDOC_EMBEDDINGS", None)
            if name:
                env["MAINTDOC_PROVIDER"] = name
            self.assertEqual(subprocess.check_output([sys.executable, "-c", script],
                             env=env, text=True).strip(), expected)

    @patch("requests.post")
    def test_local_ignores_key(self, post):
        with patch.object(rag, "CLOUD", False), patch.object(library, "CAPTION_INDEX", True), \
                patch.dict(os.environ, OPENAI_API_KEY="test-only"):
            post.return_value = reply({"embeddings": [[3, 4]]})
            model = rag.Models(Settings())
            self.assertAlmostEqual(model.embed_texts(["test"])[0, 0], 0.6)
            post.return_value = reply({"message": {"content": '{"supported":[1],"contradiction":false}'}})
            model.ask(rag.Review, "verify", {}, [], time.monotonic() + 10)
            for call in post.call_args_list:
                self.assertTrue(call.args[0].startswith(model.settings.ollama_base_url))
                self.assertNotIn("headers", call.kwargs)

    @patch("requests.post")
    def test_no_fallback_or_error_leak(self, post):
        with patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_API_KEY_FILE=""):
            with self.assertRaises(cloud.ProviderError):
                cloud.embed(["text"])
            post.assert_not_called()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key"
            path.write_text("test-only")
            with patch.dict(os.environ, OPENAI_API_KEY_FILE=str(path)):
                post.return_value = Mock(status_code=401, text="test-only")
                with self.assertRaisesRegex(cloud.ProviderError, "401") as error:
                    cloud.embed(["text"])
                self.assertNotIn("test-only", str(error.exception))
                self.assertEqual(post.call_count, 1)
                self.assertFalse(post.call_args.kwargs["allow_redirects"])

    @patch("requests.post")
    def test_cloud_index_photo_and_citation(self, post):
        seen = []
        quote = "Sur le simulateur HX-100, le voyant orange signale un filtre à vérifier."

        def simulate(url, **options):
            self.assertTrue(url.startswith("https://api.openai.com/v1/"))
            self.assertEqual(options["headers"]["Authorization"], "Bearer test-only")
            body = options["json"]
            if url.endswith("/embeddings"):
                return reply({"data": [{"index": i, "embedding": [1, 0]}
                                       for i in reversed(range(len(body["input"])))]})
            self.assertTrue(url.endswith("/chat/completions"))
            schema = body["response_format"]["json_schema"]
            name = schema["name"]
            seen.append(name)
            self.assertTrue(schema["strict"])
            self.assertFalse(schema["schema"]["additionalProperties"])
            content = body["messages"][1]["content"]
            if name == "Observation":
                self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
                result = dict(visible="F12 FILTRE", ambiguous=False, clarification="")
            elif name == "Draft":
                self.assertFalse(schema["schema"]["$defs"]["Claim"]["additionalProperties"])
                sources = json.loads(content[0]["text"])["sources"]
                number = next(s["source"] for s in sources if quote in s["extrait"])
                result = dict(status="answer", clarification="", claims=[
                    dict(text="Filtre à vérifier", source=number, quote=quote)])
            else:
                result = dict(supported=[1], contradiction=False)
            return reply({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result)}}]})

        post.side_effect = simulate
        demo = Path(__file__).parent / "demo_hx100"
        pdf = demo / "HX100-demo.pdf"
        image = (demo / "panneau.png").read_bytes()
        models = rag.Models(Settings())
        groups = ["demo"]
        with tempfile.TemporaryDirectory() as folder, patch.object(library, "ROOT", Path(folder)), \
                patch.dict(os.environ, OPENAI_API_KEY="test-only", OPENAI_API_KEY_FILE=""), \
                patch.object(rag, "CLOUD", True), patch.object(library, "CAPTION_INDEX", True), \
                patch.object(library, "INDEX", "cloud-test"), \
                patch("maintdoc.part1.parse_v2.read_image", return_value="F12 FILTRE"):
            rag.ingest(models, pdf.read_bytes(), pdf.name, "HX-100", "1", "demo", groups, False)
            doc = library.catalog(groups)[0]["id"]
            with patch.object(library, "INDEX", "embeddinggemma-qwenvl-v1"):
                self.assertEqual(library.candidates(groups, [doc]), [])
            question = "Que signifie le voyant orange ?"
            rows = rag.retrieve(models, question, groups, [doc], image)
            result = rag.answer(models, question, rows, groups, image)
            self.assertEqual(result["observation"], "F12 FILTRE")
            self.assertEqual(result["claims"][0]["quote"], quote)
            self.assertEqual(seen[-3:], ["Observation", "Draft", "Review"])
