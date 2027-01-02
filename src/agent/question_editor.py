"""Validated, atomic corrections to the source-linked quiz bank (F16)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from src.quiz.engine import load_bank


def correct_question(
    bank_path: Path,
    question_id: str,
    *,
    question: str,
    choices: list[str],
    answer: str,
    explanation: str,
    source_ref: str,
) -> dict:
    """Update one item while retaining its ID, author and source provenance."""
    bank_path = Path(bank_path)
    items = load_bank(bank_path)
    matches = [item for item in items if item["id"] == question_id]
    if len(matches) != 1:
        raise ValueError(f"Question introuvable : {question_id}")

    question = question.strip()
    explanation = explanation.strip()
    source_ref = source_ref.strip()
    choices = [choice.strip() for choice in choices]
    answer = answer.strip()
    if not question or not explanation or not source_ref:
        raise ValueError("Question, explication et référence de source sont obligatoires.")
    if len(choices) < 2 or any(not choice for choice in choices) or len(set(choices)) != len(choices):
        raise ValueError("Indiquez au moins deux choix distincts et non vides.")
    if answer not in choices:
        raise ValueError("La bonne réponse doit être l'un des choix.")

    updated = dict(matches[0])
    updated.update(question=question, choices=choices, answer=answer,
                   explanation=explanation, source_ref=source_ref)
    rewritten = [updated if item["id"] == question_id else item for item in items]
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=bank_path.parent,
                                         prefix=".quiz_edit_", suffix=".jsonl", delete=False) as file:
            temporary = file.name
            for item in rewritten:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        load_bank(Path(temporary))
        os.replace(temporary, bank_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return updated
