"""CodeRoute F14 quiz page: 100 QCM, SQLite history and adaptive revision."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.quiz.engine import choose_question, grade, load_bank, weak_themes
from src.quiz.storage import clear_history, list_attempts, record_attempt


def main() -> None:
    st.set_page_config(page_title="Quiz CodeRoute", page_icon="🚦", layout="wide")
    st.title("Quiz CodeRoute")
    st.caption("Entraînement pédagogique sur le Code de la route marocain. Les réponses sont conservées localement.")

    bank = load_bank(
        PROJECT_ROOT / "data/quiz/marwan_50_s6.jsonl",
        PROJECT_ROOT / "data/quiz/chaymae_50_s6.jsonl",
    )
    if not bank:
        st.error("Aucune question trouvée dans data/quiz.")
        return

    attempts = list_attempts()
    weak = weak_themes(attempts)
    themes = sorted({item["theme"] for item in bank})
    st.metric("Questions disponibles", len(bank))
    st.metric("Réponses enregistrées", len(attempts))
    if weak:
        st.info(f"Thème à réviser : {weak[0][0]} ({weak[0][1]:.0%} de réussite sur {weak[0][2]} réponse(s)).")

    mode = st.radio("Mode", ["Tous les thèmes", "Choisir un thème", "Réviser mes difficultés"], horizontal=True)
    theme = None
    if mode == "Choisir un thème":
        theme = st.selectbox("Thème", themes)
    elif mode == "Réviser mes difficultés":
        available = [row[0] for row in weak if row[0] in themes]
        if available:
            theme = st.selectbox("Thème à réviser", available)
        else:
            st.caption("Répondez à quelques questions pour recevoir des recommandations.")

    selected = st.session_state.get("quiz_question")
    seen = st.session_state.setdefault("quiz_seen", set())
    if selected is None or (theme is not None and selected["theme"] != theme):
        selected = choose_question(bank, theme=theme, seen=seen)
        if selected is None:
            seen.clear()
            selected = choose_question(bank, theme=theme)
        st.session_state.quiz_question = selected
        st.session_state.quiz_result = None

    if selected is None:
        st.warning("Aucune question disponible pour ce thème.")
        return

    st.subheader(selected["question"])
    choice = st.radio("Choisissez une réponse", selected["choices"], key=f"choice_{selected['id']}")
    if st.button("Valider", disabled=st.session_state.quiz_result is not None):
        correct = grade(selected, choice)
        record_attempt(selected["id"], selected["theme"], choice, selected["answer"], correct)
        seen.add(selected["id"])
        st.session_state.quiz_result = correct
        st.rerun()

    if st.session_state.quiz_result is not None:
        if st.session_state.quiz_result:
            st.success("Bonne réponse !")
        else:
            st.error(f"Réponse correcte : {selected['answer']}")
        st.write(selected["explanation"])
        st.caption(f"Source : {selected['source_doc']} · {selected['source_date']} · {selected['source_ref']}")
        if selected.get("source_url"):
            st.link_button("Consulter la source", selected["source_url"])
        if st.button("Question suivante"):
            st.session_state.quiz_question = None
            st.session_state.quiz_result = None
            st.rerun()

    with st.expander("Historique et mémoire de révision"):
        if attempts:
            st.dataframe(attempts, hide_index=True, use_container_width=True)
            st.write("Réussite par thème")
            st.dataframe([{"Thème": name, "Réussite": f"{rate:.0%}", "Réponses": count} for name, rate, count in weak], hide_index=True)
            if st.button("Supprimer tout l'historique", type="secondary"):
                st.session_state.quiz_confirm_delete = True
            if st.session_state.get("quiz_confirm_delete"):
                st.warning("Cette action effacera les réponses enregistrées sur cet ordinateur.")
                if st.button("Confirmer la suppression", type="primary"):
                    clear_history()
                    st.session_state.quiz_confirm_delete = False
                    st.rerun()
                if st.button("Annuler"):
                    st.session_state.quiz_confirm_delete = False
                    st.rerun()
        else:
            st.caption("Aucune réponse enregistrée.")


if __name__ == "__main__":
    main()
