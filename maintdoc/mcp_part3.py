"""Serveur MCP Streamable HTTP de démonstration, limité à la boucle locale."""
from mcp.server.fastmcp import Context, FastMCP
from maintdoc.part3 import service

server = FastMCP("MaintDoc maintenance", host="127.0.0.1", port=8010, stateless_http=True,
                 json_response=True)


def auth(ctx: Context):
    request = ctx.request_context.request
    if request is None:
        raise PermissionError("Requête HTTP requise.")
    return request.headers.get("authorization", "")


@server.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> dict:
    """Consulter les cinq dernières interventions autorisées."""
    return service.history(auth(ctx), equipment_id)


@server.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> dict:
    """Lister les tickets ouverts de cet équipement."""
    return service.opened(auth(ctx), equipment_id)


@server.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str,
                  ctx: Context) -> dict:
    """Créer uniquement le ticket approuvé dans l'interface de confiance."""
    return service.create(auth(ctx), equipment_id, title, description, approval_token)


if __name__ == "__main__":
    service.initialize()
    server.run(transport="streamable-http")
