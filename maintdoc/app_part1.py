"""MaintDoc • RAG local avec références par page."""
import streamlit as st
import requests
from maintdoc.part1 import MaintDocPart1

st.set_page_config(page_title="MaintDoc | RAG local", layout="wide")
st.title("MaintDoc · RAG multimodal")
st.caption("Le document reste en mémoire pendant cette session. Après un redémarrage, indexez-le à nouveau.")
with st.sidebar:
    pdf = st.file_uploader("Manuel PDF", type=["pdf"])
    images = st.checkbox("Analyser les images avec CLIP et BLIP")
    generate = st.checkbox("Rédiger avec Qwen via Ollama", value=True)
    st.caption("Les modèles sont téléchargés à la première utilisation.")
    if not pdf:
        st.session_state.pop("index_local", None)
        st.stop()
    key = (pdf.file_id, images)
    if st.session_state.get("pdf_key") != key:
        st.session_state.pop("index_local", None)
    if st.button("Indexer le PDF", type="primary"):
        try:
            with st.spinner("Lecture du document et calcul des vecteurs…"):
                index = MaintDocPart1(pdf.getvalue(), pdf.name, images)
                st.session_state.index_local = index
                st.session_state.pdf_key = key
        except Exception as exc:
            st.error(f"Échec de l’indexation. {exc}")
    index = st.session_state.get("index_local")
    if index is None:
        st.stop()
    st.success(f"{len(index.rows)} extraits indexés, dont {len(index.images)} images.")
with st.form("search"):
    question = st.text_input("Question sur ce document")
    submit = st.form_submit_button("Rechercher", type="primary")
if submit and question.strip():
    rows = index.retrieve(question.strip())
    if not rows:
        st.info("Aucun extrait suffisamment proche.")
        st.stop()
    if generate:
        try:
            with st.spinner("Rédaction de la réponse…"):
                st.write(index.answer(question, rows))
        except (requests.RequestException, ValueError, KeyError):
            st.warning("Qwen indisponible. Consultez les passages ci-dessous.")
    st.subheader("Sources")
    for i, row in enumerate(rows, 1):
        with st.expander(f"[{i}] {pdf.name} · p. {row['page']} · {row['kind']} · {row['score']:.3f}", expanded=i == 1):
            st.text(row["content"])
            if row.get("image") is not None:
                st.image(row["image"], width=400)
