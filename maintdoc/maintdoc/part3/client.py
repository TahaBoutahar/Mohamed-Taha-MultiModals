"""Client MCP synchrone pour les nœuds LangGraph. Aucun secret dans l'état du graphe."""
import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from .security import URL, profile


async def _call(user, name, arguments):
    headers = {"Authorization": "Bearer " + profile(user)["token"]}
    async with streamablehttp_client(URL, headers=headers) as (reader, writer, _):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments=arguments)
            if result.isError:
                raise PermissionError("Opération MCP refusée.")
            data = result.structuredContent
            if data is None:
                data = json.loads(result.content[0].text)
            if not isinstance(data, dict):
                raise ValueError("Réponse MCP invalide.")
            return data


def call(user, name, arguments, timeout):
    if name not in {"get_equipment_history", "get_open_tickets", "create_ticket"}:
        raise PermissionError("Outil inconnu.")
    return asyncio.run(asyncio.wait_for(_call(user, name, arguments), timeout=timeout))
