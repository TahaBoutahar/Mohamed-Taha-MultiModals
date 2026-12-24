"""Serveur MCP du TP5 — deux tools SAV via streamable HTTP."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("sav-multimodal", host="127.0.0.1", port=8000)

GARANTIES = {
    "PX200-0042": {
        "produit": "Imprimante PX-200",
        "expiration": "2027-06-30",
        "statut": "active",
    },
    "TV900-0011": {
        "produit": "Téléviseur TV-900",
        "expiration": "2025-01-01",
        "statut": "expirée",
    },
}


@mcp.tool()
def consulter_garantie(numero_serie: str) -> dict:
    """Consulte en lecture seule la garantie d'un appareil."""
    return GARANTIES.get(numero_serie.upper(), {"statut": "numéro inconnu"})


@mcp.tool()
def rag_multimodal(question: str, image_ref: str | None = None) -> dict:
    """Retourne une réponse sourcée issue du manuel PX-200."""
    question_normalisee = question.lower()
    if "encre" in question_normalisee or "goutte" in question_normalisee:
        texte, page = "Le pictogramme goutte signale un niveau d'encre faible.", 14
    else:
        texte, page = "Un voyant orange clignotant indique généralement un bourrage papier.", 12
    return {
        "reponse": texte,
        "source": "manuel_PX200.pdf",
        "page": page,
        "image_analysee": image_ref,
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
