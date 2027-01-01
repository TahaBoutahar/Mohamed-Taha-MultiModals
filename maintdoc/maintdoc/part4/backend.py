"""API locale réservée au bot. Un seul processus conserve les interruptions LangGraph."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hmac
import logging
import secrets
import time
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse

from maintdoc.part1 import library
from maintdoc.part1.config import CLOUD, Settings
from maintdoc.part1 import cloud
from maintdoc.part1.parse_v2 import photo, png
from maintdoc.part1.rag_v2 import Models
from maintdoc.part3 import security
from maintdoc.part3.workflow import Workflow, plan
from .access import Principal, Quotas, guild, principal, secret

log = logging.getLogger("maintdoc.audit")
pending = {}
quotas = Quotas()
busy = asyncio.Lock()
models = Models(Settings())
MAX_BYTES = 8 * 1024 * 1024


@dataclass
class Pending:
    owner: Principal
    flow: Workflow
    digest: str
    expires: float


def purge():
    now = time.monotonic()
    for key in list(pending):
        if pending[key].expires <= now:
            pending.pop(key, None)


@asynccontextmanager
async def lifespan(app):
    if security.LOCAL:
        raise RuntimeError("Les profils nominatifs MCP sont obligatoires pour Discord.")
    guild()
    secret("MAINTDOC_API_KEY")
    security.profiles()
    if CLOUD:
        cloud.api_key()

    async def cleanup():
        while True:
            await asyncio.sleep(15)
            purge()

    task = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        pending.clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(Exception)
async def failure(request, exc):
    log.error("failure type=%s", type(exc).__name__)
    return JSONResponse({"detail": "Service indisponible."}, status_code=503)


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.url.path != "/health":
        supplied = request.headers.get("authorization", "").encode()
        expected = ("Bearer " + secret("MAINTDOC_API_KEY")).encode()
        if not hmac.compare_digest(supplied, expected):
            return JSONResponse({"detail": "Accès refusé."}, status_code=401)
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit() or int(length) > MAX_BYTES + 16384:
                return JSONResponse({"detail": "Taille non autorisée."}, status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def actor(x_discord_guild: int = Header(), x_discord_user: int = Header()):
    try:
        return principal(x_discord_guild, x_discord_user)
    except (PermissionError, OSError, ValueError, KeyError):
        log.warning("access_denied")
        raise HTTPException(403, "Accès refusé.") from None


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    equipment: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=1000)
    action: Literal["ask", "history", "tickets", "draft"]


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: str = Field(min_length=32, max_length=64)
    approve: bool = Field(strict=True)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/equipment")
async def equipment(user: Principal = Depends(actor)):
    if not quotas.allow(user.discord_id):
        raise HTTPException(429, "Quota atteint.")
    return {"equipment": user.equipment, "create": user.create}


def start(user, query, raw):
    picture = png(photo(raw)) if raw else None
    actions = plan(query.question, ["docs"]) if query.action == "ask" else {
        "history": ["history"], "tickets": ["tickets"], "draft": ["tickets", "draft"]
    }[query.action]
    if query.action == "ask":
        # Les opérations MCP disposent de commandes distinctes et explicites.
        actions = ["docs"]
    selected = [d["id"] for d in library.catalog(user.groups)] if "docs" in actions else []
    flow = Workflow(user.user, user.groups, models, picture)
    state = flow.invoke(dict(equipment=query.equipment, question=query.question,
                             documents=selected, actions=actions))
    result = {"status": state["status"], "equipment": query.equipment,
              "history": state.get("history", []), "tickets": state.get("tickets", []),
              "claims": [], "message": "", "observation": ""}
    response = state.get("response", {})
    result["message"] = response.get("message", "")
    result["observation"] = response.get("observation", "")
    for claim in response.get("claims", []):
        row = state["evidence"][claim["source"] - 1]
        result["claims"].append({"text": claim["text"], "quote": claim["quote"],
            "source": row["name"], "page": row["page"], "label": row["label"],
            "version": row["version"], "element_id": row["id"]})
    if state["status"] == "pending":
        result["draft"] = state["draft"]
    return result, flow


async def execute(user, fn, *args):
    if busy.locked():
        raise HTTPException(503, "Traitement en cours.")
    async with busy:
        then = time.monotonic()
        try:
            return await asyncio.to_thread(fn, *args)
        except PermissionError:
            raise HTTPException(403, "Accès refusé.") from None
        except TimeoutError:
            raise HTTPException(504, "Délai dépassé.") from None
        except Exception as exc:
            log.warning("workflow_error type=%s", type(exc).__name__)
            raise HTTPException(503, "Service indisponible.") from None
        finally:
            duration = time.monotonic() - then
            quotas.charge(user.discord_id, duration)
            log.info("workflow seconds=%.2f", duration)


@app.post("/query")
async def query(request: Request, user: Principal = Depends(actor)):
    from pydantic import ValidationError
    from starlette.datastructures import UploadFile
    if not quotas.allow(user.discord_id, heavy=True):
        raise HTTPException(429, "Quota atteint.")
    async with request.form(max_files=1, max_fields=3, max_part_size=8192) as form:
        try:
            q = Query.model_validate({k: v for k, v in form.items() if k != "photo"})
        except ValidationError:
            raise HTTPException(422, "Demande invalide.") from None
        if q.equipment not in user.equipment or (q.action == "draft" and not user.create):
            raise HTTPException(403, "Accès refusé.")
        raw = None
        upload = form.get("photo")
        if upload is not None:
            if q.action != "ask" or not isinstance(upload, UploadFile):
                raise HTTPException(422, "Photo invalide.")
            raw = await upload.read(MAX_BYTES + 1)
            if not raw or len(raw) > MAX_BYTES:
                raise HTTPException(413, "Photo invalide.")
    result, flow = await execute(user, start, user, q, raw)
    if principal(guild(), user.discord_id) != user:
        raise HTTPException(403, "Accès modifié.")
    if result["status"] == "pending":
        purge()
        # Une nouvelle demande invalide le brouillon précédent de cet utilisateur.
        for ref in [k for k, v in pending.items() if v.owner.discord_id == user.discord_id]:
            pending.pop(ref)
        ref = secrets.token_urlsafe(30)
        digest = security.fingerprint(user.user, result["draft"])
        pending[ref] = Pending(user, flow, digest, time.monotonic() + 300)
        result["reference"] = ref
    return result


@app.post("/decision")
async def decision(body: Decision, user: Principal = Depends(actor)):
    purge()
    job = pending.get(body.reference)
    if not job or job.owner != user or not user.create:
        raise HTTPException(403, "Approbation expirée ou interdite.")
    if not quotas.allow(user.discord_id):
        raise HTTPException(429, "Quota atteint.")
    if busy.locked():
        raise HTTPException(503, "Traitement en cours.")
    pending.pop(body.reference)
    state = await execute(user, job.flow.resume, body.approve, job.digest)
    return {"status": state["status"], "ticket": state.get("receipt", {}).get("id")}
