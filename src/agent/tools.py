"""Five existing CodeRoute capabilities exposed to the S7 LangGraph agent."""

from __future__ import annotations

from functools import lru_cache

from src.config import DATA_DIR, SELECTED_CLASSES
from src.nlp.f5_schema import canonical_route, sign_from_input
from src.quiz.engine import choose_question, load_bank, weak_themes
from src.quiz.storage import list_attempts


@lru_cache(maxsize=1)
def _classifier():
    from src.vision.inference import SignClassifier

    return SignClassifier(model_type="resnet18")


@lru_cache(maxsize=1)
def _retriever():
    from src.rag.retriever import RuleRetriever

    return RuleRetriever()


def recognize_sign(state: dict) -> dict:
    from src.vision.explainability import predict_with_doubt
    from src.vision.inference import validate_and_load_image

    image = validate_and_load_image(state.get("image_bytes") or b"", state.get("filename") or "")
    predictions, assessment = predict_with_doubt(_classifier(), image)
    best = predictions[0]
    return {
        "label": best.label_fr,
        "gtsrb_id": best.gtsrb_id,
        "confidence": best.score,
        "doubt": assessment.is_doubt,
        "message": assessment.message_fr,
        "top3": [{"label": item.label_fr, "score": item.score} for item in predictions],
    }


def extract_context(state: dict) -> dict:
    """Fast schema-shaped fallback; the QLoRA evaluation remains a separate F5 module."""
    message = state["message"]
    vision = state.get("results", {}).get("vision", {})
    return {
        "panneau": vision.get("label") or sign_from_input(message),
        "situation": message or "Photo d'un panneau à expliquer.",
        "type_de_route": canonical_route(state.get("route_type") or message),
        "question": message or "Que signifie ce panneau ?",
        "mode": "règles déterministes",
    }


def search_rule(state: dict) -> dict:
    from src.rag.generator import CitedRAGAnswerer

    extracted = state.get("results", {}).get("extraction", {})
    sign = extracted.get("panneau")
    message = state["message"]
    query = f"Que signifie le panneau {sign} ? {message}" if sign else message
    answer = CitedRAGAnswerer(_retriever()).answer(query, top_k=5)
    return {
        "found": answer.found,
        "answer_fr": answer.answer_fr,
        "citations": answer.citations,
        "backend": answer.backend,
    }


def read_progress(state: dict) -> dict:
    attempts = list_attempts(limit=100000)
    weaknesses = weak_themes(attempts)
    correct = sum(int(item["correct"]) for item in attempts)
    return {
        "total": len(attempts),
        "accuracy": correct / len(attempts) if attempts else 0.0,
        "weak_theme": weaknesses[0][0] if weaknesses else None,
    }


def select_quiz(state: dict) -> dict:
    bank = load_bank(DATA_DIR / "quiz/marwan_50_s6.jsonl", DATA_DIR / "quiz/chaymae_50_s6.jsonl")
    if not bank:
        raise FileNotFoundError("Banque de questions introuvable")
    results = state.get("results", {})
    sign_id = results.get("vision", {}).get("gtsrb_id")
    if sign_id is None:
        sign = results.get("extraction", {}).get("panneau")
        sign_id = next((cid for cid, data in SELECTED_CLASSES.items() if data["label_fr"] == sign), None)
    candidates = [item for item in bank if item.get("gtsrb_id") == sign_id] if sign_id is not None else []
    if not candidates:
        weak = results.get("progression", {}).get("weak_theme")
        candidates = [item for item in bank if item["theme"] == weak] if weak else bank
    question = choose_question(candidates, seen=set(state.get("seen_ids", [])))
    if question is None:
        question = choose_question(candidates)
    return dict(question or {})


def default_tools() -> dict:
    return {
        "vision": recognize_sign,
        "extraction": extract_context,
        "rag": search_rule,
        "progression": read_progress,
        "quiz": select_quiz,
    }
