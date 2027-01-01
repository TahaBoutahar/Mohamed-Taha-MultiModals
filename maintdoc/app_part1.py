"""MaintDoc • Partie I. Interface documentaire locale."""
import hashlib
import os
from pathlib import Path

import streamlit as st
from maintdoc.part1 import library
from maintdoc.part1.config import CLOUD, PROVIDER_LABEL, Settings
from maintdoc.part1.parse_v2 import photo
from maintdoc.part1.rag_v2 import Models, ingest, retrieve, answer

st.set_page_config(page_title="MaintDoc | Recherche documentaire", layout="wide")
st.title("MaintDoc")
st.sidebar.caption(f"Fournisseur IA · {PROVIDER_LABEL}")
if CLOUD:
    st.warning("OpenAI · Les textes, images et questions traités sont envoyés à l’API et peuvent être facturés. Utilisez uniquement des données autorisées.")

if not CLOUD and library.CAPTION_INDEX:
    st.caption("Mode local · EmbeddingGemma · images décrites par Qwen-VL · reclassement lexical et vectoriel")
st.caption("Recherche multimodale · Partie I")
st.info("Aide documentaire uniquement. Faites valider toute intervention par un technicien habilité.")


@st.cache_resource
def models():
    return Models(Settings())


def access():
    # Les groupes sont attribués par l’administrateur, jamais par le formulaire.
    if os.getenv("MAINTDOC_ACCESS", "local") == "local":
        st.sidebar.caption("Mode local individuel · bibliothèque de démonstration partagée")
        return ("demo",), True
    if not st.user.is_logged_in:
        if st.button("Se connecter"):
            st.login()
        st.stop()
    if st.sidebar.button("Se déconnecter"):
        st.logout()
    if not st.user.get("email_verified", False):
        st.error("Identité non vérifiée.")
        st.stop()
    email = st.user.email.casefold()
    groups = tuple(st.secrets["document_groups"].get(email, []))
    if not groups:
        st.error("Aucun accès documentaire attribué.")
        st.stop()
    return groups, email in st.secrets.get("indexers", {}).get("emails", [])


groups, can_index = access()
with st.sidebar:
    st.header("Bibliothèque")
    if can_index:
        with st.expander("Ajouter des manuels"):
            uploads = st.file_uploader("Documents PDF", type=["pdf"], accept_multiple_files=True)
            family = st.text_input("Famille d’équipements", placeholder="Pompes hydrauliques")
            version = st.text_input("Version documentaire", value="1")
            group = st.selectbox("Groupe autorisé", groups)
            ocr = st.checkbox("OCR local des scans et figures", value=True)
            st.caption("L’OCR utilise Tesseract avec les langues française et anglaise.")
            if st.button("Indexer les documents", disabled=not uploads or not family.strip() or not version.strip()):
                st.session_state.pop("v2_result", None)
                for file in uploads:
                    try:
                        with st.spinner(f"Indexation de {file.name}…"):
                            count = ingest(models(), file.getvalue(), Path(file.name).name,
                                           family.strip(), version.strip(), group, groups, ocr)
                        st.success(f"{file.name} · {count} éléments")
                    except Exception as exc:
                        st.error(f"{file.name} · {exc}")
    docs = library.catalog(groups)
    families = sorted({d["family"] for d in docs})
    st.metric("Documents accessibles", len(docs))
    st.caption(f"{len(families)} familles d’équipements")
    chosen = st.multiselect("Familles à consulter", families, default=families)
    titles = {d["id"]: f"{d['name']} · v{d['version']} · {d['family']} · {d['id'][:6]}"
              for d in docs if d["family"] in chosen}
    selected = st.multiselect("Manuels", list(titles), default=list(titles), format_func=titles.get)
    st.caption("Les fichiers et vecteurs sont conservés sur cet ordinateur.")
if not selected:
    st.info("Ajoutez ou sélectionnez un manuel dans la bibliothèque.")
    st.stop()

question = st.text_area("Votre question", placeholder="Que signifie ce voyant sur le panneau de commande ?",
                        max_chars=1000, height=100)
upload = st.file_uploader("Photographie facultative", type=["jpg", "jpeg", "png"])
picture = None
if upload:
    if upload.size > 10 * 1024**2:
        st.error("La photo dépasse 10 Mo.")
        st.stop()
    picture = upload.getvalue()
    try:
        st.image(photo(picture), width=300)
    except (OSError, ValueError):
        st.error("Photo illisible. Choisissez une autre image.")
        st.stop()
generate = st.checkbox(f"Analyser les preuves et rédiger avec {PROVIDER_LABEL}", value=True)
key = (groups, tuple(selected), question, hashlib.sha256(picture or b"").hexdigest(), generate)
if st.button("Rechercher", type="primary", disabled=not question.strip()):
    st.session_state.pop("v2_result", None)
    try:
        with st.spinner("Recherche textuelle et visuelle, puis reclassement…"):
            rows = retrieve(models(), question.strip(), groups, selected, picture)
        for row in rows:
            if row["visual"] is not None:
                row["visual"] = True
        result = None
        if generate:
            try:
                with st.spinner("Analyse des images et vérification des citations…"):
                    result = answer(models(), question, rows, groups, picture)
            except Exception:
                st.warning(f"Génération ou vérification indisponible avec {PROVIDER_LABEL}. Les extraits restent disponibles.")
        st.session_state.v2_result = (key, rows, result)
    except Exception as exc:
        st.error(f"Recherche interrompue. {exc}")

saved = st.session_state.get("v2_result")
if saved and saved[0] == key:
    _, rows, result = saved
    if result:
        if result["observation"]:
            st.subheader("Observation visuelle à confirmer")
            st.text(result["observation"])
        if result["message"]:
            st.warning(result["message"])
        if result["claims"]:
            st.subheader("Réponse documentée")
            for claim in result["claims"]:
                row = rows[claim["source"]-1]
                st.text(claim["text"])
                st.caption(f"[{claim['source']}] {row['name']} · v{row['version']} · p. {row['page']} · {row['label']}")
                st.text("« " + claim["quote"] + " »")
    st.subheader("Sources retrouvées")
    if not rows:
        st.info("Aucune source disponible pour cette sélection.")
    for i, row in enumerate(rows, 1):
        with st.expander(f"[{i}] {row['name']} · p. {row['page']} · {row['label']}", expanded=i == 1):
            st.caption(f"{row['family']} · version {row['version']} · {row['kind']} · identifiant {row['id']}")
            st.text(row["content"])
            if row["visual"] is not None:
                st.image(library.asset(row["id"], groups), width=450)
            if st.button("Afficher la page originale", key=f"page-{i}"):
                import pymupdf
                with pymupdf.open(stream=library.asset(row["id"], groups, pdf=True), filetype="pdf") as pdf:
                    page = pdf[row["page"]-1]
                    scale = min(1.6, 1800 / max(page.rect.width, page.rect.height))
                    st.image(page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png"))
