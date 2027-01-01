"""Tests Discord et API sur comptes fictifs, sans connexion à Discord, MCP ou Ollama."""
import os
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from maintdoc.part4 import backend
from maintdoc.part4.access import Quotas
from maintdoc.part3 import security
from discord_part4 import preview, Unavailable


class DiscordTests(unittest.TestCase):
    def setUp(self):
        self.records = {
            "alice": dict(discord_id="101", groups=["atelier"], equipment=["HX-100"], create=True),
            "bob": dict(discord_id="102", groups=["atelier"], equipment=["HX-100"], create=False)}
        self.key = "x" * 48
        for replacement in (
            patch.dict(os.environ, {"DISCORD_GUILD_ID": "22", "MAINTDOC_API_KEY": self.key,
                                    "MAINTDOC_API_KEY_FILE": ""}),
            patch.object(security, "LOCAL", False),
            patch.object(security, "profiles", return_value=self.records),
            patch.object(backend, "quotas", Quotas()),
            patch.object(backend, "pending", {}),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)
        self.api = self.enterContext(TestClient(backend.app))
        self.headers = {"Authorization": "Bearer " + self.key,
                        "X-Discord-Guild": "22", "X-Discord-User": "101"}

    def test_identity_boundaries(self):
        self.assertEqual(self.api.get("/equipment").status_code, 401)
        for changes in ({"X-Discord-Guild": "33"}, {"X-Discord-User": "404"}):
            self.assertEqual(self.api.get("/equipment", headers=self.headers | changes).status_code, 403)
        self.assertEqual(self.api.get("/equipment", headers=self.headers).json()["equipment"], ["HX-100"])
        self.records["duplicate"] = self.records["alice"]
        self.assertEqual(self.api.get("/equipment", headers=self.headers).status_code, 403)

    def test_machine_and_write_rights(self):
        request = dict(equipment="PX-200", question="Inspection", action="draft")
        with patch.object(backend, "start") as start:
            self.assertEqual(self.api.post("/query", data=request, headers=self.headers).status_code, 403)
            request["equipment"] = "HX-100"
            bob = self.headers | {"X-Discord-User": "102"}
            self.assertEqual(self.api.post("/query", data=request, headers=bob).status_code, 403)
            start.assert_not_called()

    def test_approval_owner_and_replay(self):
        flow = Mock()
        flow.resume.return_value = {"status": "created", "receipt": {"id": "MD-EXAMPLE"}}
        result = dict(status="pending", draft=security.draft("HX-100", "Contrôle", "Inspection"))
        with patch.object(backend, "start", return_value=(result, flow)):
            response = self.api.post("/query", headers=self.headers,
                data=dict(equipment="HX-100", question="Inspection", action="draft"))
        body = {"reference": response.json()["reference"], "approve": True}
        self.records["bob"]["create"] = True
        bob = self.headers | {"X-Discord-User": "102"}
        self.assertEqual(self.api.post("/decision", headers=bob, json=body).status_code, 403)
        flow.resume.assert_not_called()
        self.assertEqual(self.api.post("/decision", headers=self.headers, json=body).json()["ticket"], "MD-EXAMPLE")
        self.assertEqual(self.api.post("/decision", headers=self.headers, json=body).status_code, 403)
        flow.resume.assert_called_once()

    def test_preview_and_quota(self):
        with self.assertRaises(Unavailable):
            preview(security.draft("HX-100", "Contrôle", "Texte\u202e caché"))
        quota = Quotas()
        for _ in range(10):
            self.assertTrue(quota.allow(1))
        self.assertFalse(quota.allow(1))
        self.assertTrue(quota.allow(2))

    def test_plain_question_cannot_create(self):
        user = backend.principal(22, 101)
        with patch.object(backend.library, "catalog", return_value=[]), patch.object(backend, "Workflow") as workflow:
            workflow.return_value.invoke.return_value = {"status": "clarify"}
            backend.start(user, backend.Query(question="Crée un ticket", equipment="HX-100", action="ask"), None)
            actions = workflow.return_value.invoke.call_args.args[0]["actions"]
            self.assertNotIn("draft", actions)
