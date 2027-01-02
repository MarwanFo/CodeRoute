"""S7 LangGraph assistant and local instructor monitor."""

from __future__ import annotations

import hashlib
import sys
from io import BytesIO
from pathlib import Path

import streamlit as st
from streamlit_cropper import st_cropper


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.audit import clear_journal, list_events, list_runs
from src.agent.orchestrator import AgentRunner
from src.agent.question_editor import correct_question
from src.agent.tools import default_tools
from src.quiz.engine import grade, load_bank
from src.quiz.storage import record_attempt
from src.vision.crop_suggestion import suggest_red_sign_crop
from src.vision.inference import ImageValidationError, validate_and_load_image


ROUTE_OPTIONS = {
    "— Non précisé —": None,
    "En agglomération": "agglomeration",
    "Hors agglomération": "hors_agglomeration",
    "Autoroute": "autoroute",
    "Intersection": "intersection",
    "Zone de travaux": "zone_travaux",
}
BANKS = {
    "Marwan · 50 QCM": PROJECT_ROOT / "data/quiz/marwan_50_s6.jsonl",
    "Chaymae · 50 QCM": PROJECT_ROOT / "data/quiz/chaymae_50_s6.jsonl",
}


def candidate_view() -> None:
    st.subheader("Assistant de révision")
    st.caption("Posez une question sur un panneau ou demandez un quiz. Outil pédagogique : ne pas utiliser au volant.")
    message = st.text_area("Votre demande", placeholder="Ex. Explique ce panneau et pose-moi une question de révision.")
    photo = st.file_uploader("Photo du panneau (JPG/PNG, 10 Mo maximum)", type=["jpg", "jpeg", "png"])
    image_bytes = None
    if photo is not None:
        try:
            image = validate_and_load_image(photo.getvalue(), photo.name)
        except ImageValidationError as exc:
            st.error(str(exc))
        else:
            suggested = suggest_red_sign_crop(image)
            coords = (suggested[0], suggested[2], suggested[1], suggested[3]) if suggested else (0, image.width, 0, image.height)
            st.caption("Ajustez le cadre rouge autour du panneau avant l'analyse.")
            cropped = st_cropper(
                image, realtime_update=True, default_coords=coords, box_color="#DC2626",
                aspect_ratio=None, return_type="image", should_resize_image=True,
                key=f"agent_crop_{hashlib.sha256(photo.getvalue()).hexdigest()[:12]}",
            )
            buffer = BytesIO()
            cropped.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()
    route_label = st.selectbox("Type de route", list(ROUTE_OPTIONS))
    if st.button("Analyser", type="primary", disabled=photo is not None and image_bytes is None):
        runner = AgentRunner(default_tools())
        result = runner.run(
            message,
            image_bytes=image_bytes,
            filename="panneau_recadre.png" if image_bytes is not None else None,
            route_type=ROUTE_OPTIONS[route_label],
            seen_ids=st.session_state.get("agent_seen_ids", []),
        )
        st.session_state.agent_result = result

    result = st.session_state.get("agent_result")
    if result is None:
        return
    if result.status == "clarification":
        st.info(result.response)
        st.caption("Précisez le type de route ci-dessus, puis cliquez de nouveau sur Analyser.")
    elif result.status in {"tool_error", "uncertain", "limit"}:
        st.warning(result.response)
    else:
        st.markdown(result.response)

    vision = result.results.get("vision")
    if vision and vision.get("top3"):
        st.dataframe(vision["top3"], hide_index=True)
    rag = result.results.get("rag")
    if rag and rag.get("citations"):
        with st.expander("Sources officielles consultées"):
            st.dataframe(rag["citations"], hide_index=True)

    quiz = result.results.get("quiz")
    if quiz and quiz.get("choices"):
        choice = st.radio("Votre réponse", quiz["choices"], key=f"agent_choice_{result.request_id}")
        feedback = st.session_state.get("agent_feedback", {}).get(result.request_id)
        if st.button("Valider la réponse", disabled=feedback is not None):
            correct = grade(quiz, choice)
            record_attempt(quiz["id"], quiz["theme"], choice, quiz["answer"], correct)
            st.session_state.setdefault("agent_seen_ids", []).append(quiz["id"])
            st.session_state.setdefault("agent_feedback", {})[result.request_id] = correct
            st.rerun()
        if feedback is not None:
            if feedback:
                st.success("Bonne réponse !")
            else:
                st.error(f"Réponse correcte : {quiz['answer']}")
            st.write(quiz["explanation"])
            st.caption(f"Source : {quiz['source_doc']} · {quiz['source_date']} · {quiz['source_ref']}")

    with st.expander(f"Journal de cette demande · {result.tool_calls} appel(s) d'outil"):
        st.write(f"Route : {result.intent} · Statut : {result.status}")
        if result.trace:
            st.dataframe(result.trace, hide_index=True)


def monitor_view() -> None:
    st.subheader("Moniteur · journal et correction")
    st.caption("Compte fictif de démonstration locale. Les corrections sont enregistrées dans la banque JSONL du projet.")
    runs = list_runs()
    if runs:
        st.dataframe(runs, hide_index=True)
        run_id = st.selectbox("Afficher les outils de la demande", [row["request_id"] for row in runs])
        st.dataframe(list_events(run_id), hide_index=True)
        if st.button("Effacer le journal"):
            st.session_state.agent_confirm_clear = True
        if st.session_state.get("agent_confirm_clear"):
            st.warning("Supprimer tous les journaux locaux d'exécution ?")
            if st.button("Confirmer la suppression"):
                clear_journal()
                st.session_state.agent_confirm_clear = False
                st.rerun()
    else:
        st.info("Aucune demande enregistrée.")

    st.divider()
    bank_label = st.selectbox("Banque de questions", list(BANKS))
    bank_path = BANKS[bank_label]
    bank = load_bank(bank_path)
    if not bank:
        st.warning("Aucune question dans cette banque.")
        return
    by_id = {item["id"]: item for item in bank}
    question_id = st.selectbox("Question à corriger", list(by_id), format_func=lambda qid: f"{qid} · {by_id[qid]['question']}")
    item = by_id[question_id]
    with st.form(f"edit_{question_id}"):
        question = st.text_area("Question", value=item["question"])
        choices_text = st.text_area("Choix (un par ligne)", value="\n".join(item["choices"]))
        answer = st.text_input("Bonne réponse (texte identique à un choix)", value=item["answer"])
        explanation = st.text_area("Explication", value=item["explanation"])
        source_ref = st.text_input("Page ou section de la source", value=item["source_ref"])
        st.caption(f"Document : {item['source_doc']} · {item['source_date']}")
        submitted = st.form_submit_button("Enregistrer la correction")
    if submitted:
        try:
            correct_question(
                bank_path, question_id, question=question,
                choices=choices_text.splitlines(), answer=answer,
                explanation=explanation, source_ref=source_ref,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.success("Question corrigée et enregistrée.")


def main() -> None:
    st.set_page_config(page_title="CodeRoute · Assistant", page_icon="🧭", layout="wide")
    st.title("CodeRoute · Agent")
    candidate, monitor = st.tabs(["Candidat", "Moniteur (démo)"])
    with candidate:
        candidate_view()
    with monitor:
        monitor_view()


if __name__ == "__main__":
    main()
