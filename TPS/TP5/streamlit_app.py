"""Interface Streamlit minimale du chatbot SAV agentique."""

import re
import streamlit as st

from mcp_server import GARANTIES

st.set_page_config(page_title="Assistant SAV agentique", page_icon="🤖")
st.title("🤖 Assistant SAV agentique")
st.caption("Routage documentation / garantie — TP5")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Décrivez le problème ou donnez un numéro de série")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    match = re.search(r"[A-Z]{2}\d+-\d+", question.upper())
    if "garantie" in question.lower() or match:
        numero = match.group(0) if match else ""
        resultat = GARANTIES.get(numero, {"statut": "numéro inconnu"})
        reponse = f"**Agent garantie** — `{numero or 'non fourni'}` : {resultat}"
    else:
        reponse = (
            "**Agent documentaire** — Un voyant orange clignotant indique généralement "
            "un bourrage papier. Éteignez l'imprimante avant d'ouvrir le capot. "
            "[Source : manuel_PX200.pdf, p.12]"
        )

    st.session_state.messages.append({"role": "assistant", "content": reponse})
    with st.chat_message("assistant"):
        st.markdown(reponse)
