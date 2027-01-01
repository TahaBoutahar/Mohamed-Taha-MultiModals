"""Optional OpenAI provider. No cloud requests during import or local use."""
import os
from pathlib import Path

import requests

CHAT_MODEL = "gpt-5.4-mini"
EMBED_MODEL = "text-embedding-3-small"


class ProviderError(RuntimeError):
    """Safe to display without request headers or response bodies."""


def api_key():
    path = os.getenv("OPENAI_API_KEY_FILE")
    try:
        value = Path(path).read_text(encoding="utf-8") if path else os.getenv("OPENAI_API_KEY", "")
    except (OSError, UnicodeError):
        raise ProviderError("Fichier de clé OpenAI illisible.") from None
    value = value.strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise ProviderError("Configurez OPENAI_API_KEY ou OPENAI_API_KEY_FILE.")
    return value


def _post(route, body, timeout):
    try:
        response = requests.post(
            "https://api.openai.com/v1/" + route,
            headers={"Authorization": "Bearer " + api_key()},
            json=body, timeout=timeout, allow_redirects=False,
        )
    except requests.Timeout:
        raise TimeoutError("Délai OpenAI dépassé.") from None
    except requests.RequestException:
        raise ProviderError("Connexion à OpenAI impossible.") from None
    if response.status_code != 200:
        hint = {401: "Vérifiez votre clé.", 403: "Vérifiez les accès du projet.",
                429: "Vérifiez les quotas et la facturation."}.get(response.status_code, "")
        raise ProviderError(f"OpenAI HTTP {response.status_code} {hint}".strip())
    try:
        return response.json()
    except ValueError:
        raise ProviderError("Réponse OpenAI illisible.") from None


def embed(texts):
    # Keep long OCR/table rows within the embedding model's token budget.
    inputs = [text.encode("utf-8")[:8000].decode("utf-8", "ignore") for text in texts]
    result = _post("embeddings", {"model": EMBED_MODEL, "input": inputs,
                                  "encoding_format": "float"}, 60)
    try:
        data = sorted(result["data"], key=lambda row: row["index"])
        if [row["index"] for row in data] != list(range(len(texts))):
            raise ValueError
        return [row["embedding"] for row in data]
    except (TypeError, ValueError, KeyError):
        raise ProviderError("Vecteurs OpenAI incomplets.") from None


def _strict(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            node["additionalProperties"] = False
        for child in node.values():
            _strict(child)
    elif isinstance(node, list):
        for child in node:
            _strict(child)
    return node


def ask(schema, system, message, timeout):
    content = [{"type": "text", "text": message["content"]}]
    for encoded in message.get("images", []):
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + encoded}})
    result = _post("chat/completions", {
        "model": CHAT_MODEL, "store": False, "max_completion_tokens": 1600,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": _strict(schema.model_json_schema())}},
    }, timeout)
    try:
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            raise ProviderError("Réponse OpenAI refusée ou incomplète.")
        return schema.model_validate_json(choice["message"]["content"])
    except (IndexError, KeyError, ValueError, TypeError):
        raise ProviderError("Format de réponse OpenAI invalide.") from None
