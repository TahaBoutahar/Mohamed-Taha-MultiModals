"""Atelier Streamlit de la partie II. Aucun entraînement au démarrage."""
import json
import os
from collections import Counter

import streamlit as st

from maintdoc.part1 import library
from maintdoc.part1.config import CLOUD, PROVIDER_LABEL, Settings, missing_ml_packages
from maintdoc.part1.rag_v2 import Models, answer, retrieve_candidates
from maintdoc.part2.dataset import SPLITS, records, root, split_map, annotate, load, snapshot, withdraw, distinct_evidence

st.set_page_config(page_title="MaintDoc · Adaptation du classement", layout="wide")
st.title("MaintDoc · Fine-tuning du reranker")
st.sidebar.caption(f"Fournisseur IA · {PROVIDER_LABEL}")
if CLOUD:
    st.warning("OpenAI · Les textes, images et questions traités sont envoyés à l’API et peuvent être facturés. Utilisez uniquement des données autorisées.")

st.caption("Partie II · Les modèles de génération et de vision restent inchangés.")

if os.getenv("MAINTDOC_ACCESS", "local") == "local":
    groups = ("demo",)
    reviewer = st.sidebar.text_input("Identifiant du relecteur", placeholder="Ex. tech-01")
else:
    if not st.user.is_logged_in:
        if st.button("Se connecter"):
            st.login()
        st.stop()
    if st.user.get("email_verified") is not True:
        st.error("Adresse non vérifiée.")
        st.stop()
    reviewer = st.user.email.casefold()
    allowed = st.secrets["document_groups"].get(reviewer, [])
    if not allowed or reviewer not in st.secrets.get("indexers", {}).get("emails", []):
        st.error("Accès réservé aux personnes autorisées à indexer.")
        st.stop()
    groups = (st.sidebar.selectbox("Groupe", allowed),)

@st.cache_resource
def encoder():
    return Models(Settings())


def show(row):
    st.caption(f"{row['name']} · v{row['version']} · p. {row['page']} · {row['label']}")
    st.text(row["content"])
    if row["visual"] is not None:
        st.image(library.asset(row["id"], groups), width=280)


def render(result):
    if result.get("message"):
        st.info(result["message"])
    for item in result["claims"]:
        st.text(item["text"])
        st.caption(f"[{item['source']}] « {item['quote']} »")


# Keep community-voted relevance labels separate from human manual annotations.
external = sorted(
    (p.parent for p in (library.ROOT / "part2" / "mechanics").glob("run-*/evaluation.json")
     if (p.parent / "model" / "model.safetensors").is_file()), reverse=True
) if os.getenv("MAINTDOC_ACCESS", "local") == "local" else []
if external and st.sidebar.radio("Corpus", ["Mechanics", "Manuels annotés"]) == "Mechanics":
    run = st.sidebar.selectbox("Expérience", external, format_func=lambda p: p.name)
    info = json.loads((run / "run.json").read_text())
    report = json.loads((run / "evaluation.json").read_text())
    st.subheader("Classement de réponses · Mechanics Stack Exchange")
    st.caption("Questions en anglais · Réponses retenues selon les votes de la communauté · "
               "Négatifs sélectionnés automatiquement · Aucune validation par un technicien")
    st.link_button("Consulter la source", "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl")
    for col, key, title in zip(st.columns(3), SPLITS, ["Entraînement", "Validation", "Test"]):
        col.metric(title, info["counts"][key])
    st.write(f"Modèle sélectionné à l’époque {info['best_epoch']} · {info['trainable']:,} paramètres ajustés")
    st.caption(info["base"])
    st.dataframe(info["history"], hide_index=True)
    st.subheader("Résultats sur les questions de test")
    st.caption(f"Mêmes {report['candidate_count']} candidats par question · plus le score est élevé, mieux le modèle classe la réponse retenue")
    st.dataframe([dict(score, Premier=report["ranks"][score["Method"]].count(1))
                  for score in report["scores"]], hide_index=True)
    st.caption("Premier = nombre de questions où la réponse de référence est classée en tête")
    st.download_button("Exporter les résultats", (run / "evaluation.json").read_bytes(), "mechanics-evaluation.json")
    docs = library.catalog(groups)
    if docs and not missing_ml_packages():
        st.subheader("Essayer le modèle adapté sur vos manuels")
        st.caption("Ce test utilise uniquement les manuels sélectionnés dans votre bibliothèque")
        selected = st.multiselect("Manuels", [d["id"] for d in docs],
            default=[docs[0]["id"]], format_func={d["id"]:d["name"] for d in docs}.get)
        q = st.text_input("Question", max_chars=500)
        if st.button("Interroger le modèle adapté", disabled=not q.strip() or not selected):
            from maintdoc.part2.experiment import Ranker
            try:
                pool = retrieve_candidates(encoder(), q, groups, selected)
                rows = distinct_evidence(Ranker(run / "model").order(q, pool))
                render(answer(encoder(), q, rows, groups))
                for row in rows:
                    show(row)
            except Exception as exc:
                st.error(f"Test interrompu · {exc}")
    st.stop()

folder = root(groups)
labels = records(groups)
counts = Counter(r["split"] for r in labels)
for column, split, label in zip(st.columns(3), SPLITS, ["Entraînement", "Validation", "Test"]):
    column.metric(label, counts[split])
st.progress(min(len(labels) / 800, 1.0), text=f"{len(labels)} exemples vérifiés · cible de 800 à 1 500")
stage = st.sidebar.radio("Étape", ["Annoter", "Entraîner", "Évaluer", "Tester le modèle"])
docs = library.catalog(groups)
if not docs:
    st.info("Indexez d’abord des documents dans la partie I, dans ce même groupe.")
    st.stop()


if stage == "Annoter":
    mine = {r["id"]: r for r in labels if r["reviewer"] == reviewer.strip()}
    if mine:
        with st.expander("Corriger mes annotations"):
            current = st.selectbox("Paire à revoir", list(mine),
                format_func=lambda i: f"{mine[i]['split']} · {mine[i]['question']}")
            if st.checkbox("Retirer cette paire pour pouvoir la saisir à nouveau", key=current):
                if st.button("Confirmer le retrait"):
                    withdraw(groups, current, reviewer.strip())
                    st.rerun()
    st.subheader("Constituer une paire vérifiée")
    st.write("Réservez des manuels différents à chaque partition. Chaque document sélectionné sera affecté à cette partition dès la première validation.")
    split = st.radio("Partition", SPLITS, horizontal=True)
    assigned = split_map(labels)
    titles = {d["id"]: f"{d['family']} · {d['name']} · v{d['version']} · {d['id'][:6]}"
              for d in docs if assigned.get(d["id"], split) == split}
    selected = st.multiselect("Manuels de cette recherche", list(titles), format_func=titles.get)
    question = st.text_input("Question du technicien", max_chars=500).strip()
    key = (groups, split, tuple(selected), question)
    if st.button("Proposer des extraits", disabled=not (selected and question)):
        rows = retrieve_candidates(encoder(), question, groups, selected)
        st.session_state.proposal = (key, rows)
    state = st.session_state.get("proposal")
    if state and state[0] == key:
        rows = state[1]
        if len(rows) < 2:
            st.warning("Il faut au moins deux passages. Élargissez la sélection.")
            st.stop()
        with st.expander("Examiner les candidats"):
            for i, row in enumerate(rows, 1):
                st.markdown(f"**Extrait {i}**")
                show(row)
        with st.form("annotation-" + str(hash(key)), clear_on_submit=True):
            left, right = st.columns(2)
            options = list(range(len(rows)))
            with left:
                pos = st.selectbox("Passage pertinent", options, index=None, format_func=lambda i: f"Extrait {i+1}")
            with right:
                neg = st.selectbox("Négatif difficile", options, index=None, format_func=lambda i: f"Extrait {i+1}")
            verified = st.checkbox("J’ai vérifié que le premier passage répond à la question et que le second est proche mais incorrect.")
            if st.form_submit_button("Enregistrer la paire"):
                if not verified or pos is None or neg is None:
                    st.warning("Choisissez deux extraits et confirmez leur vérification.")
                else:
                    try:
                        annotate(groups, split, question, selected, rows[pos]["id"], rows[neg]["id"], reviewer)
                        st.session_state.pop("proposal", None)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
    st.stop()

if missing_ml_packages():
    st.info("Pour entraîner, tester ou évaluer le modèle, installez les dépendances facultatives puis relancez l’application")
    st.code("python -m pip install -r requirements_part2.txt", language="bash")
    st.stop()

if stage == "Entraîner":
    st.subheader("Adapter le modèle multilingue")
    st.write("Chaque mise à jour apprend à placer le passage pertinent devant le négatif difficile. Seule la validation sert à choisir la meilleure époque.")
    demo = st.checkbox("Essai sur un petit jeu · résultats exploratoires")
    epochs = st.number_input("Époques", 1, 10, 2)
    st.caption("Le premier lancement télécharge le reranker. L’entraînement peut être long sur CPU.")
    if st.button("Démarrer l’entraînement", disabled=not all(counts[s] for s in SPLITS)):
        status = st.empty()
        try:
            from maintdoc.part2.experiment import train
            run = train(groups, epochs, demo, status.info)
            status.success(f"Modèle enregistré · {run.name}")
        except Exception as exc:
            st.error(str(exc))
    st.stop()

runs = sorted((p.parent for p in folder.glob("run-*/run.json")), reverse=True)
if not runs:
    st.info("Aucun entraînement terminé pour ce groupe.")
    st.stop()
run = st.selectbox("Expérience", runs, format_func=lambda p: p.name)
info = json.loads((run / "run.json").read_text())
if info["demo"]:
    st.warning("Essai exploratoire sur un jeu de démonstration.")
st.caption(f"Meilleure époque · {info['best_epoch']} | Modèle initial · {info['base']}")
st.dataframe(info["history"], hide_index=True)

if stage == "Tester le modèle":
    q = st.text_input("Nouvelle question", max_chars=500)
    if st.button("Interroger le RAG adapté", disabled=not q.strip()):
        candidates = retrieve_candidates(encoder(), q, groups, [d["id"] for d in docs])
        from maintdoc.part2.experiment import Ranker
        rows = Ranker(run / "model").order(q, candidates)[:5]
        try:
            render(answer(encoder(), q, rows, groups))
        except Exception as exc:
            st.warning(f"Génération indisponible. {exc}")
        for r in rows:
            show(r)
    st.stop()

st.subheader("Comparaison sur les documents de test")
st.caption("Chaque méthode reçoit les mêmes candidats. Une référence absente du classement vaut zéro.")
if st.button("Calculer les métriques"):
    status = st.empty()
    try:
        from maintdoc.part2.experiment import compare
        compare(groups, run, encoder(), status.info)
        status.success("Évaluation terminée.")
    except Exception as exc:
        st.error(str(exc))
report_path = run / "evaluation.json"
if report_path.exists():
    report = json.loads(report_path.read_text())
    st.dataframe(report["scores"], hide_index=True)
    st.download_button("Exporter les métriques et rangs", report_path.read_bytes(), "evaluation.json")
    st.subheader("Revue humaine des réponses finales")
    parts, pools = load(groups)
    if snapshot(parts, pools) != report["dataset"]:
        st.warning("Le corpus a changé depuis l’évaluation. Les scores affichés sont historiques.")
        st.stop()
    questions = {r["id"]: r["question"] for r in parts["test"]}
    qid = st.selectbox("Question de test", list(questions), format_func=questions.get)
    entries = [r for r in report["results"] if r["qid"] == qid]
    review_path = run / f"review-{qid}.json"
    if not review_path.exists() and st.button(f"Générer les trois réponses avec {PROVIDER_LABEL}"):
        try:
            outputs = {}
            for entry in entries:
                rows = [pools["test"][i] for i in entry["top"][:5]]
                outputs[entry["method"]] = answer(encoder(), questions[qid], rows, groups)
            review_path.write_text(json.dumps(outputs, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            st.error(f"Comparaison interrompue. {exc}")
    if review_path.exists():
        outputs = json.loads(review_path.read_text())
        for entry in entries:
            name = entry["method"]
            st.markdown(f"**{name}**")
            render(outputs[name])
            with st.expander("Vérifier les preuves"):
                for i, item in enumerate(entry["top"][:5], 1):
                    st.caption(f"Source {i}")
                    show(pools["test"][item])
        with st.form(f"review-{run.name}-{qid}"):
            st.caption("0 = incorrect ou absent · 1 = partiel · 2 = satisfaisant")
            ratings = {}
            for name in outputs:
                st.write(name)
                ratings[name] = {k: col.selectbox(k, [0, 1, 2], index=None, key=f"{run.name}-{qid}-{name}-{k}")
                                 for col, k in zip(st.columns(3), ["Exactitude", "Complétude", "Fidélité"])}
            if st.form_submit_button("Enregistrer les notes"):
                if not reviewer.strip() or any(None in scores.values() for scores in ratings.values()):
                    st.warning("Renseignez toutes les notes et l’identifiant du relecteur.")
                else:
                    (run / f"grades-{qid}.json").write_text(json.dumps(
                        dict(qid=qid, reviewer=reviewer, grades=ratings), ensure_ascii=False), encoding="utf-8")
                    st.success("Notes enregistrées pour cette question.")
    grades = [json.loads(f.read_text()) for f in run.glob("grades-*.json")]
    if grades:
        st.caption(f"{len(grades)} questions évaluées sur {len(questions)}")
        st.dataframe([{"Méthode": name, **{metric: sum(g["grades"][name][metric] for g in grades)/len(grades)
                      for metric in scores}} for name, scores in grades[0]["grades"].items()], hide_index=True)
        st.download_button("Exporter les notes", json.dumps(grades, ensure_ascii=False), "notes.json")
