"""Client Discord MaintDoc. Commandes limitées au serveur configuré et réponses privées."""
import asyncio
import io
import unicodedata

import discord
from discord import app_commands
import httpx

from maintdoc.part4.access import guild, secret

API = "http://127.0.0.1:8020"
MAX_PHOTO = 8 * 1024 * 1024
NO_MENTIONS = discord.AllowedMentions.none()


class Unavailable(Exception):
    pass


def identity(interaction):
    if interaction.guild_id != guild() or interaction.user.bot:
        raise Unavailable("Commande interdite sur ce serveur.")
    return {"X-Discord-User": str(interaction.user.id), "X-Discord-Guild": str(interaction.guild_id)}


async def request(interaction, endpoint, **kwargs):
    try:
        response = await interaction.client.http_api.request(
            "GET" if endpoint == "equipment" else "POST", "/" + endpoint,
            headers=identity(interaction), **kwargs)
    except httpx.HTTPError:
        raise Unavailable("Service de maintenance indisponible.") from None
    if not response.is_success:
        raise Unavailable({401: "API non autorisée.", 403: "Accès refusé ou validation expirée.",
                           413: "Photo trop volumineuse.", 422: "Demande ou image invalide.",
                           429: "Quota atteint. Réessayez plus tard.",
                           504: "Délai de traitement dépassé."}.get(response.status_code,
                           "Service occupé ou indisponible."))
    return response.json()


def format_result(result):
    lines = [f"Équipement · {result['equipment']}"]
    if result.get("observation"):
        lines.append("Observation à confirmer · " + result["observation"])
    if result.get("message"):
        lines.append(result["message"])
    for item in result.get("claims", []):
        lines.extend(["", item["text"],
                      f"{item['source']} · v{item['version']} · p. {item['page']} · {item['label']}",
                      f"« {item['quote']} »"])
    for row in result.get("history", []):
        lines.append(f"{row['day']} · {row['note']}")
    for row in result.get("tickets", []):
        lines.append(f"{row['id']} · {row['title']} · {row['status']}")
    if len(lines) == 1:
        lines.append("Aucun résultat enregistré.")
    lines.append("\nAide documentaire. Toute intervention nécessite une validation technique.")
    return "\n".join(lines)


def preview(content):
    """Conserver les trois champs complets dans un seul message, sans mise en forme active."""
    text = "\n\n".join(f"{label}\n{content[key]}" for key, label in (
        ("equipment_id", "Équipement"), ("title", "Titre"), ("description", "Description")))
    if "\x60" in text or any(unicodedata.category(c) in {"Cf", "Cc"} and c != "\n" for c in text):
        raise Unavailable("Retirez les caractères invisibles ou accents graves du brouillon.")
    if len(text.encode("utf-16-le")) // 2 > 3600:
        raise Unavailable("Brouillon trop long. Raccourcissez la demande.")
    return discord.Embed(title="Vérifiez le contenu exact du ticket",
                         description="\x60\x60\x60\n" + text + "\n\x60\x60\x60", color=0x097766)


class Review(discord.ui.View):
    def __init__(self, owner, reference):
        super().__init__(timeout=300)
        self.owner = owner
        self.reference = reference
        self.lock = asyncio.Lock()
        self.finished = False
        self.message = None

    async def interaction_check(self, interaction):
        if interaction.user.id == self.owner and interaction.guild_id == guild():
            return True
        await interaction.response.send_message("Ce brouillon appartient à un autre utilisateur.", ephemeral=True)
        return False

    async def on_timeout(self):
        if self.message and not self.finished:
            try:
                await self.message.edit(content="Validation expirée. Relancez /ticket.", view=None)
            except discord.HTTPException:
                pass

    async def decide(self, interaction, approve):
        await interaction.response.defer()
        async with self.lock:
            if self.finished:
                return
            self.finished = True
            self.stop()
            try:
                result = await request(interaction, "decision",
                                       json={"reference": self.reference, "approve": approve})
                if result["status"] == "created":
                    text = f"Ticket enregistré · {result['ticket']}"
                else:
                    text = "Brouillon annulé. Aucun ticket créé."
            except Unavailable as exc:
                text = str(exc) + " Vérifiez /tickets avant de renouveler la demande."
            await interaction.edit_original_response(content=text, view=None, allowed_mentions=NO_MENTIONS)

    @discord.ui.button(label="Approuver et créer", style=discord.ButtonStyle.success)
    async def approve(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self.decide(interaction, True)

    @discord.ui.button(label="Annuler", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self.decide(interaction, False)


class MaintBot(discord.Client):
    async def setup_hook(self):
        self.http_api = httpx.AsyncClient(base_url=API, timeout=70, trust_env=False,
            headers={"Authorization": "Bearer " + secret("MAINTDOC_API_KEY")})
        scope = discord.Object(id=guild())
        tree.copy_global_to(guild=scope)
        await tree.sync(guild=scope)

    async def close(self):
        if hasattr(self, "http_api"):
            await self.http_api.aclose()
        await super().close()


bot = MaintBot(intents=discord.Intents.none(), allowed_mentions=NO_MENTIONS)
tree = app_commands.CommandTree(bot)


async def respond(interaction, action, equipment="", question="", attachment=None):
    await interaction.response.defer(ephemeral=True, thinking=True)
    try:
        identity(interaction)
        if attachment:
            profile = await request(interaction, "equipment")
            if equipment.strip() not in profile["equipment"]:
                raise Unavailable("Accès refusé à cet équipement.")
        if action == "equipment":
            result = await request(interaction, "equipment")
            text = "Équipements autorisés\n" + "\n".join(result["equipment"])
        else:
            files = None
            if attachment:
                if attachment.size > MAX_PHOTO or attachment.content_type not in ("image/png", "image/jpeg"):
                    raise Unavailable("Utilisez une image JPG ou PNG de 8 Mo maximum.")
                raw = await attachment.read()
                files = {"photo": ("photo", raw, attachment.content_type)}
            result = await request(interaction, "query",
                data={"equipment": equipment.strip(), "question": question, "action": action}, files=files)
            if result["status"] == "pending":
                view = Review(interaction.user.id, result["reference"])
                tickets = result.get("tickets", [])
                warning = f"{len(tickets)} ticket(s) ouvert(s). Consultez /tickets pour éviter un doublon. " if tickets else ""
                view.message = await interaction.edit_original_response(
                    content=warning + "Approbation valable cinq minutes. Un nouveau brouillon remplace le précédent.",
                    embed=preview(result["draft"]), view=view, allowed_mentions=NO_MENTIONS)
                return
            text = format_result(result)
        safe = discord.utils.escape_markdown(discord.utils.escape_mentions(text))
        if len(safe.encode("utf-16-le")) // 2 <= 1900:
            await interaction.edit_original_response(content=safe, allowed_mentions=NO_MENTIONS)
        else:
            report = discord.File(io.BytesIO(text.encode("utf-8")), filename="maintdoc.txt")
            await interaction.edit_original_response(content="Réponse complète et sources en pièce jointe.",
                                                      attachments=[report], allowed_mentions=NO_MENTIONS)
    except Unavailable as exc:
        await interaction.edit_original_response(content=str(exc), allowed_mentions=NO_MENTIONS)
    except (discord.HTTPException, KeyError, ValueError):
        await interaction.edit_original_response(content="Impossible de traiter la demande. Vérifiez le fichier et le service.")


@tree.command(name="equipements", description="Voir mes équipements autorisés")
async def equipments(interaction: discord.Interaction):
    await respond(interaction, "equipment")


@tree.command(name="question", description="Interroger les manuels avec une photo facultative")
async def question(interaction: discord.Interaction, equipement: str,
                   demande: app_commands.Range[str, 1, 1000], photo: discord.Attachment | None = None):
    await respond(interaction, "ask", equipement, demande, photo)


@tree.command(name="historique", description="Consulter les dernières interventions via MCP")
async def history(interaction: discord.Interaction, equipement: str):
    await respond(interaction, "history", equipement, "Consulter les interventions.")


@tree.command(name="tickets", description="Consulter les tickets ouverts via MCP")
async def tickets(interaction: discord.Interaction, equipement: str):
    await respond(interaction, "tickets", equipement, "Lister les tickets ouverts.")


@tree.command(name="ticket", description="Préparer un brouillon à vérifier avant création")
async def ticket(interaction: discord.Interaction, equipement: str, description: app_commands.Range[str, 1, 1000]):
    await respond(interaction, "draft", equipement, description)


if __name__ == "__main__":
    bot.run(secret("DISCORD_BOT_TOKEN"), log_handler=None)
