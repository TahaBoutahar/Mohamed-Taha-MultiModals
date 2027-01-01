"""Configuration privée, validation des identités et limitations locales."""
from collections import defaultdict, deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

from maintdoc.part3 import security


def secret(name):
    path = os.getenv(name + "_FILE")
    value = Path(path).read_text(encoding="utf-8").strip() if path else os.getenv(name, "").strip()
    if len(value) < 32 or not value.isascii():
        raise RuntimeError(f"Secret absent ou invalide ({name}).")
    return value


def guild():
    value = int(os.environ["DISCORD_GUILD_ID"])
    if value <= 0:
        raise ValueError("Serveur Discord invalide.")
    return value


@dataclass(frozen=True)
class Principal:
    discord_id: int
    user: str
    groups: tuple[str, ...]
    equipment: tuple[str, ...]
    create: bool


def principal(server, discord_id):
    # L'API et MCP doivent utiliser les profils nominatifs. Aucun repli sur demo.
    if server != guild() or security.LOCAL:
        raise PermissionError
    profiles = security.profiles()
    matches = [(name, record) for name, record in profiles.items()
               if str(record.get("discord_id", "")) == str(discord_id)]
    if len(matches) != 1:
        raise PermissionError
    name, record = matches[0]
    groups, machines = record.get("groups"), record.get("equipment")
    if name == "demo" or not all(isinstance(items, list) and items and
            all(isinstance(s, str) and s.strip() for s in items) for items in (groups, machines)):
        raise PermissionError
    return Principal(discord_id, name, tuple(groups), tuple(machines), record.get("create") is True)


class Quotas:
    """Limites par utilisateur dans le processus API unique."""
    def __init__(self):
        self.events = defaultdict(deque)
        self.compute = defaultdict(deque)

    def allow(self, uid, heavy=False):
        now = time.monotonic()
        events = self.events[uid]
        while events and now - events[0] >= 60:
            events.popleft()
        if len(events) >= 10:
            return False
        events.append(now)
        usage = self.compute[uid]
        while usage and now - usage[0][0] >= 3600:
            usage.popleft()
        return not heavy or sum(cost for _, cost in usage) < 600

    def charge(self, uid, seconds):
        self.compute[uid].append((time.monotonic(), seconds))
