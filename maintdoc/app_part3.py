"""Partie III • client de maintenance. Chaque session possède son propre graphe."""
import hashlib

import streamlit as st

from maintdoc.part1 import library
from maintdoc.part1.config import CLOUD, PROVIDER_LABEL, Settings
from maintdoc.part1.parse_v2 import photo
from maintdoc.part1.rag_v2 import Models
from maintdoc.part3 import security
from maintdoc.part3.workflow import Workflow, plan

st.set_page_config(page_title="MaintDoc · Maintenance", layout="wide")
st.title("MaintDoc · Assistance maintenance")
st.sidebar.caption(f"Fournisseur IA · {PROVIDER_LABEL}")
if CLOUD:
    st.warning("OpenAI · Les textes, images et questions traités sont envoyés à l’API et peuvent être facturés. Utilisez uniquement des données autorisées.")

st.caption("Partie III · LangGraph et MCP · Historique et tickets fictifs")
st.info("Aide documentaire uniquement. Aucune commande de machine. Faites valider les interventions par un technicien habilité.")


@st.cache_resource
def resources():
    return Models(Settings())


if security.LOCAL:
    user, groups = "demo", ("demo",)
    st.sidebar.caption("Mode local individuel · utilisateur fictif")
else:
    if not st.user.is_logged_in:
        if st.button("Se connecter"):
            st.login()
        st.stop()
    if st.sidebar.button("Se déconnecter"):
        st.session_state.pop("case3", None)
        st.logout()
    if st.user.get("email_verified") is not True:
        st.error("Identité non vérifiée.")
        st.stop()
    user = st.user.email.casefold()
    groups = tuple(st.secrets["document_groups"].get(user, []))
    if not groups:
        st.error("Aucun groupe autorisé.")
        st.stop()

try:
    account = security.profile(user)
except (OSError, KeyError, ValueError):
    st.warning("Profil MCP indisponible. Le serveur mcp_part3.py initialise le compte de démonstration au premier démarrage.")
    st.stop()
if not account["equipment"]:
    st.error("Aucun équipement autorisé.")
    st.stop()

equipment = st.sidebar.selectbox("Équipement", account["equipment"])
docs = library.catalog(groups)
titles = {d["id"]: f"{d['family']} · {d['name']} · v{d['version']}" for d in docs}
selected = st.sidebar.multiselect("Manuels de la partie I", list(titles),
                                   default=list(titles), format_func=titles.get)
st.sidebar.caption("Sélectionnez les manuels correspondant à cet équipement.")
if not docs:
    st.sidebar.info("Aucun manuel indexé. Les consultations MCP restent accessibles.")
options = {"docs": "Recherche documentaire", "history": "Dernières interventions",
           "tickets": "Tickets ouverts"}
if account.get("create") is True:
    options["draft"] = "Préparer un ticket"
question = st.text_area("Demande du technicien", max_chars=1000,
                        placeholder="Consulte les dernières interventions et prépare un ticket de vérification.")
file = st.file_uploader("Photo du panneau ou du composant", type=["jpg", "jpeg", "png"])
picture = None
if file:
    if file.size > 10 * 1024**2:
        st.error("La photo dépasse 10 Mo.")
        st.stop()
    picture = file.getvalue()
    try:
        st.image(photo(picture), width=300)
    except (OSError, ValueError):
        st.error("Image illisible.")
        st.stop()
explicit = st.multiselect("Actions supplémentaires", list(options), format_func=options.get)
actions = plan(question, explicit + (["docs"] if picture else []))
st.caption("Parcours prévu · " + " · ".join(options.get(a, "Brouillon") for a in actions))
key = (user, groups, equipment, tuple(selected), question, tuple(actions),
       hashlib.sha256(picture or b"").hexdigest())
case = st.session_state.get("case3")
if case and case["key"] != key:
    st.session_state.pop("case3", None)
    case = None
if st.button("Traiter la demande", type="primary", disabled=not question.strip()):
    st.session_state.pop("case3", None)
    flow = Workflow(user, groups, resources(), picture)
    try:
        with st.spinner("Consultation des sources et du service de maintenance…"):
            state = flow.invoke(dict(equipment=equipment, actions=actions,
                                     documents=selected, question=question.strip()))
        case = {"key": key, "flow": flow, "state": state}
        st.session_state.case3 = case
    except TimeoutError:
        st.warning("Délai dépassé. Réduisez le nombre de documents ou réessayez.")
        st.stop()
    except PermissionError:
        st.error("Accès refusé. Aucune création demandée au serveur.")
        st.stop()
    except Exception:
        st.error(f"Traitement interrompu. Vérifiez le serveur MCP et le fournisseur {PROVIDER_LABEL}.")
        st.stop()

if not case:
    st.stop()
state, flow = case["state"], case["flow"]
try:
    flow.check(state)
except PermissionError:
    st.session_state.pop("case3", None)
    st.error("Les droits ont changé. Relancez la demande.")
    st.stop()

response = state.get("response")
if response:
    if response.get("observation"):
        st.subheader("Observation visuelle à confirmer")
        st.text(response["observation"])
    if response.get("message"):
        st.warning(response["message"])
    for claim in response.get("claims", []):
        row = state["evidence"][claim["source"]-1]
        st.text(claim["text"])
        with st.expander(f"[{claim['source']}] {row['name']} · v{row['version']} · p. {row['page']} · {row['label']}"):
            st.text(claim["quote"])
            if row["visual"] is not None:
                st.image(library.asset(row["id"], groups), width=360)
if "history" in state:
    st.subheader("Dernières interventions")
    if state["history"]:
        st.dataframe(state["history"], hide_index=True)
    else:
        st.caption("Aucune intervention enregistrée.")
if "tickets" in state:
    st.subheader("Tickets ouverts au moment de la consultation")
    if state["tickets"]:
        st.warning("Vérifiez que la demande ne fait pas double emploi.")
        st.dataframe(state["tickets"], hide_index=True)
    else:
        st.caption("Aucun ticket ouvert.")
if state["status"] == "clarify":
    st.info("La demande doit être précisée avant de préparer un ticket.")
if state["status"] == "pending":
    st.subheader("Validation humaine")
    content = state["draft"]
    st.caption("Contenu exact transmis au service MCP après votre accord")
    with st.container(border=True):
        st.text(content["equipment_id"])
        st.text(content["title"])
        st.text(content["description"])
    st.caption("Pour modifier le contenu, modifiez la demande et relancez le traitement. Une nouvelle approbation sera nécessaire.")
    confirmed = st.checkbox("J’approuve ce contenu exact et sa création.", key="ok-" + flow.operation)
    left, right = st.columns(2)
    accept = left.button("Approuver et créer le ticket", type="primary", disabled=not confirmed,
                         key="yes-" + flow.operation)
    cancel = right.button("Annuler le brouillon", key="no-" + flow.operation)
    if accept or cancel:
        try:
            case["state"] = flow.resume(bool(accept and confirmed), security.fingerprint(user, content))
        except Exception:
            case["state"] = {**state, "status": "unknown"}
        st.rerun()
elif state["status"] == "created":
    st.success(f"Ticket enregistré · {state['receipt']['id']}")
elif state["status"] == "cancelled":
    st.info("Brouillon annulé. Aucun ticket créé.")
elif state["status"] == "unknown":
    st.warning("Confirmation indisponible. Consultez les tickets ouverts avant toute nouvelle demande.")
with st.expander("Parcours LangGraph"):
    st.text(" → ".join(state["trace"]))
    st.caption(f"{flow.used} appel(s) MCP sur 3 · {flow.elapsed:.1f} s hors attente humaine")
