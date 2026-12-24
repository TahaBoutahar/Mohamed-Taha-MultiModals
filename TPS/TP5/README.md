# TP5 — Agentic AI, LangGraph et MCP

Fichiers :

- `TP5_Agentic_AI_LangGraph_MCP_Complete.ipynb` : rendu exécuté et tests de synthèse ;
- `mcp_server.py` : serveur MCP avec `rag_multimodal` et `consulter_garantie` ;
- `streamlit_app.py` : interface web du chatbot SAV ;
- `requirements.txt` : dépendances de la version complète.

Commandes :

```bash
pip install -r requirements.txt
python mcp_server.py
streamlit run streamlit_app.py
```

Le notebook reste exécutable sans API externe. Le serveur MCP utilise le transport `streamable-http` sur `127.0.0.1:8000`.
