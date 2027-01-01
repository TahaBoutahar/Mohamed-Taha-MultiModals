"""Configuration interactive hors dépôt. N'écrase aucun profil ou secret existant."""
from getpass import getpass
import json
import os
from pathlib import Path
import secrets

from maintdoc.part3.security import ROOT


def save(path, text):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        stream.write(text)


def main():
    private = Path(os.getenv("MAINTDOC_SECRET_DIR", Path.home() / ".maintdoc-discord"))
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (private / "discord_token").exists():
        token = getpass("Jeton du bot Discord (saisie masquée) : ").strip()
        if len(token) < 32 or not token.isascii():
            raise ValueError("Jeton invalide.")
        save(private / "discord_token", token)
    if not (private / "api_key").exists():
        save(private / "api_key", secrets.token_urlsafe(48))
    if (ROOT / "users.json").exists():
        print("Profils existants conservés. Associez discord_id et groups aux comptes autorisés.")
        return
    user = input("Identifiant nominatif du technicien : ").strip().casefold()
    discord_id = input("ID numérique du compte Discord : ").strip()
    groups = [g.strip() for g in input("Groupes documentaires autorisés, séparés par des virgules : ").split(",") if g.strip()]
    machines = [m.strip() for m in input("Équipements autorisés, séparés par des virgules : ").split(",") if m.strip()]
    if user in ("", "demo") or not discord_id.isdigit() or not groups or not machines:
        raise ValueError("Profil incomplet.")
    create = input("Autoriser la création de tickets après validation ? [oui/non] ").strip().casefold() == "oui"
    save(ROOT / "users.json", json.dumps({user: dict(discord_id=discord_id, groups=groups,
         equipment=machines, create=create, token=secrets.token_urlsafe(48),
         approval_key=secrets.token_urlsafe(48))}, indent=2))


if __name__ == "__main__":
    main()
