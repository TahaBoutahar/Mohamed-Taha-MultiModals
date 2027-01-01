"""Workflow borné. Les textes récupérés et le modèle ne peuvent pas autoriser une action."""
import re
from time import monotonic
from typing import TypedDict
from uuid import uuid4

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command

from maintdoc.part1 import library
from maintdoc.part1.rag_v2 import retrieve, answer
from . import client, security


class State(TypedDict, total=False):
    question: str
    equipment: str
    documents: list[str]
    actions: list[str]
    evidence: list[dict]
    response: dict
    history: list[dict]
    tickets: list[dict]
    draft: dict
    receipt: dict
    trace: list[str]
    calls: int
    status: str


def plan(question, explicit):
    """Routage déterministe sur la demande utilisateur uniquement."""
    text = question.casefold()
    actions = set(explicit) & {"docs", "history", "tickets", "draft"}
    if re.search(r"historique|interventions?|histor(y|ies)|dernières? visites?", text):
        actions.add("history")
    if re.search(r"tickets? (ouverts?|en cours)|open tickets?", text):
        actions.add("tickets")
    if re.search(r"(prépar\w*|cré\w*|ouvr\w*|ouvrir|draft|create|prepare).{0,32}ticket", text):
        actions.add("draft")
    if "draft" in actions:
        actions.add("tickets")
    if not actions or re.search(r"voyant|signifi|alarme|schéma|manuel|panne|erreur|pourquoi|photo", text):
        actions.add("docs")
    return sorted(actions)


class Workflow:
    def __init__(self, user, groups, models, picture=None):
        self.user, self.groups = user, tuple(groups)
        self.models, self.picture = models, picture
        self.operation = uuid4().hex
        self.config = {"configurable": {"thread_id": self.operation}, "recursion_limit": 14}
        self.used = 0
        self.elapsed = 0.0
        self.started = monotonic()
        graph = StateGraph(State)
        for name, fn in [("acces", self.access), ("recherche", self.search),
                         ("lecture_mcp", self.read), ("verification", self.generate),
                         ("brouillon", self.prepare), ("validation", self.review),
                         ("creation_mcp", self.create)]:
            graph.add_node(name, fn)
        graph.add_edge(START, "acces")
        graph.add_conditional_edges("acces", lambda s: "recherche" if "docs" in s["actions"] else "lecture_mcp")
        graph.add_edge("recherche", "lecture_mcp")
        graph.add_edge("lecture_mcp", "verification")
        graph.add_conditional_edges("verification", lambda s:
            "brouillon" if "draft" in s["actions"] and s["status"] == "ready" else END)
        graph.add_edge("brouillon", "validation")
        graph.add_conditional_edges("validation", lambda s: "creation_mcp" if s["status"] == "approved" else END)
        graph.add_edge("creation_mcp", END)
        self.graph = graph.compile(checkpointer=InMemorySaver())

    def remaining(self):
        left = 60 - self.elapsed - (monotonic() - self.started)
        if left <= 0:
            raise TimeoutError("Budget de traitement dépassé.")
        return left

    def invoke(self, data):
        self.started = monotonic()
        try:
            self.graph.invoke(data, self.config)
            return self.graph.get_state(self.config).values
        finally:
            self.elapsed += monotonic() - self.started

    def resume(self, approved, digest):
        return self.invoke(Command(resume={"approved": approved, "digest": digest}))

    def check(self, state):
        record = security.profile(self.user)
        if state["equipment"] not in record["equipment"]:
            raise PermissionError("Équipement non autorisé.")
        if "draft" in state["actions"] and record.get("create") is not True:
            raise PermissionError("Création interdite.")
        if not set(state["documents"]) <= {d["id"] for d in library.catalog(self.groups)}:
            raise PermissionError("Document non autorisé.")

    def access(self, state):
        self.check(state)
        return {"trace": ["Accès vérifiés"], "calls": 0, "status": "ready"}

    def search(self, state):
        self.remaining()

        @tool
        def rechercher_sources(question: str) -> list[dict]:
            """Récupérer les passages et images autorisés avec le RAG de la partie I."""
            if not state["documents"]:
                return []
            return retrieve(self.models, question, self.groups, state["documents"], self.picture)

        rows = rechercher_sources.invoke({"question": state["question"]})
        for row in rows:
            row["visual"] = True if row.get("visual") is not None else None
        return {"evidence": rows, "trace": state["trace"] + ["Recherche LangChain"]}

    def mcp(self, name, arguments):
        if self.used >= 3:
            raise RuntimeError("Budget de trois appels MCP atteint.")
        timeout = min(15, self.remaining())
        self.used += 1
        return client.call(self.user, name, arguments, timeout)

    def read(self, state):
        result = {"trace": list(state["trace"])}
        for key, name in (("history", "get_equipment_history"), ("tickets", "get_open_tickets")):
            if key in state["actions"]:
                data = self.mcp(name, {"equipment_id": state["equipment"]})
                if data.get("equipment_id") != state["equipment"] or not isinstance(data.get(key), list):
                    raise ValueError("Données de maintenance incohérentes.")
                result[key] = data[key]
                result["trace"].append(name)
        result["calls"] = self.used
        return result

    def generate(self, state):
        self.remaining()
        if "docs" not in state["actions"]:
            return {"status": "ready"}
        response = answer(self.models, state["question"], state["evidence"], self.groups,
                          self.picture, deadline=monotonic() + self.remaining())
        self.remaining()
        return {"response": response, "status": "ready" if response["status"] == "answer" else "clarify",
                "trace": state["trace"] + ["Vérification des références"]}

    def prepare(self, state):
        self.remaining()
        lines = [state["question"]]
        for claim in state.get("response", {}).get("claims", []):
            row = state["evidence"][claim["source"]-1]
            lines.append(f"{claim['text']} [{row['name']} p. {row['page']}, {row['label']}]")
        if state.get("history"):
            last = state["history"][0]
            lines.append(f"Dernière intervention du {last['day']} — {last['note']}")
        content = security.draft(state["equipment"], f"Demande de vérification · {state['equipment']}",
                                 "\n".join(lines)[:3000])
        return {"draft": content, "status": "pending", "trace": state["trace"] + ["Brouillon"]}

    def review(self, state):
        digest = security.fingerprint(self.user, state["draft"])
        decision = interrupt({"draft": state["draft"], "digest": digest})
        self.check(state)
        ok = decision.get("approved") is True and decision.get("digest") == digest
        return {"status": "approved" if ok else "cancelled",
                "trace": state["trace"] + ["Accord explicite" if ok else "Annulation"]}

    def create(self, state):
        self.check(state)
        token = security.approve(self.user, state["draft"], self.operation)
        receipt = self.mcp("create_ticket", {**state["draft"], "approval_token": token})
        if not receipt.get("id"):
            raise ValueError("Identifiant du ticket absent.")
        return {"receipt": receipt, "status": "created", "calls": self.used,
                "trace": state["trace"] + ["create_ticket"]}
