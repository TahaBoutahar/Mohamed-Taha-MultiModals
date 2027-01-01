"""Identités de démonstration et validation d'un contenu immuable par l'interface."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time

ROOT = Path(os.environ.get("MAINTDOC_DATA", Path.home() / ".maintdoc")) / "maintenance"
LOCAL = os.getenv("MAINTDOC_ACCESS", "local") == "local"
URL = "http://127.0.0.1:8010/mcp"


def bootstrap():
    """Le serveur local initialise un seul compte fictif, jamais en mode OIDC."""
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = ROOT / "demo.json"
    if LOCAL and not path.exists():
        profile = {"demo": {"token": secrets.token_urlsafe(32),
                            "approval_key": secrets.token_urlsafe(32),
                            "equipment": ["HX-100", "PX-200"], "create": True}}
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
                json.dump(profile, out)
        except FileExistsError:
            pass


def profiles():
    path = ROOT / ("demo.json" if LOCAL else "users.json")
    if not path.is_file() or path.stat().st_mode & 0o077:
        raise PermissionError("Configuration MCP absente ou non privée.")
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = []
    for record in data.values():
        for field in ("token", "approval_key"):
            value = record[field]
            if not isinstance(value, str) or len(value) < 32 or value in keys or not value.isascii():
                raise PermissionError("Configuration MCP invalide.")
            keys.append(value)
    return data


def profile(user):
    record = profiles().get(user)
    if not record:
        raise PermissionError("Compte MCP non autorisé.")
    return record


def authorize(header, equipment, creating=False):
    for user, item in profiles().items():
        if hmac.compare_digest(header.encode(), ("Bearer " + item["token"]).encode()):
            if equipment not in item["equipment"] or (creating and item.get("create") is not True):
                break
            return user, item
    raise PermissionError("Accès refusé.")


def draft(equipment_id, title, description):
    if not title.strip() or not description.strip() or len(title) > 140 or len(description) > 3000:
        raise ValueError("Titre ou description invalide.")
    return dict(equipment_id=equipment_id, title=title, description=description)


def fingerprint(user, content):
    raw = json.dumps([user, content], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def signature(key, operation, expires, digest):
    message = f"maintdoc-create-v1|{operation}|{expires}|{digest}"
    return hmac.new(key.encode(), message.encode(), hashlib.sha256).hexdigest()


def approve(user, content, operation):
    """Appelé exclusivement depuis le bouton de confirmation, hors des outils du modèle."""
    item = profile(user)
    if item.get("create") is not True or content["equipment_id"] not in item["equipment"]:
        raise PermissionError("Création interdite.")
    expires = int(time.time()) + 300
    mac = signature(item["approval_key"], operation, expires, fingerprint(user, content))
    return f"{operation}.{expires}.{mac}"


def verify(user, item, content, token):
    try:
        operation, expires, mac = token.split(".")
        expiry = int(expires)
        if len(operation) != 32 or not 0 < expiry - time.time() <= 300:
            raise ValueError
        digest = fingerprint(user, content)
        expected = signature(item["approval_key"], operation, expires, digest)
        if not hmac.compare_digest(expected, mac):
            raise ValueError
        return operation, digest
    except (TypeError, ValueError):
        raise PermissionError("Approbation invalide, expirée ou contenu modifié.") from None
