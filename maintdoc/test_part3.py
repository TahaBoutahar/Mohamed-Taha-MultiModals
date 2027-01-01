"""Tests isolés de l'autorisation, du graphe et de l'idempotence. Aucun modèle requis."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from maintdoc.part3 import security, service
from maintdoc.part3.workflow import Workflow, plan


class MaintenanceTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for replacement in [patch.object(security, "ROOT", Path(tmp.name)),
                            patch.object(security, "LOCAL", True),
                            patch("maintdoc.part3.workflow.library.catalog", return_value=[])]:
            replacement.start()
            self.addCleanup(replacement.stop)
        service.initialize()
        self.header = "Bearer " + security.profile("demo")["token"]
        self.content = security.draft("HX-100", "Contrôle", "Demande fictive.")

    def test_permissions(self):
        with self.assertRaises(PermissionError):
            service.history("Bearer inconnu", "HX-100")
        with self.assertRaises(PermissionError):
            service.opened(self.header, "INCONNU")

    def test_approval(self):
        token = security.approve("demo", self.content, uuid4().hex)
        with self.assertRaises(PermissionError):
            service.create(self.header, **{**self.content, "title": "Autre"}, approval_token=token)
        with self.assertRaises(PermissionError):
            service.create(self.header, **self.content, approval_token="")
        with patch("maintdoc.part3.security.time.time", return_value=9999999999):
            with self.assertRaises(PermissionError):
                service.create(self.header, **self.content, approval_token=token)
        a = service.create(self.header, **self.content, approval_token=token)
        b = service.create(self.header, **self.content, approval_token=token)
        self.assertEqual(a["id"], b["id"])
        self.assertTrue(b["reused"])
        self.assertEqual(len(service.opened(self.header, "HX-100")["tickets"]), 1)

    def test_interrupt_and_resume(self):
        def local(user, name, args, timeout):
            return {"get_equipment_history": service.history, "get_open_tickets": service.opened,
                    "create_ticket": service.create}[name](self.header, **args)

        with patch("maintdoc.part3.client.call", side_effect=local):
            for approved in (False, True):
                flow = Workflow("demo", ["demo"], None)
                q = "Consulte les interventions et prépare un ticket."
                state = flow.invoke(dict(question=q, equipment="HX-100", documents=[], actions=plan(q, [])))
                self.assertEqual(state["status"], "pending")
                self.assertEqual(flow.used, 2)
                self.assertFalse(service.opened(self.header, "HX-100")["tickets"])
                result = flow.resume(approved, security.fingerprint("demo", state["draft"]))
                self.assertEqual(result["status"], "created" if approved else "cancelled")
                self.assertEqual(flow.used, 3 if approved else 2)
