"""Behavioral checks for Marwan's S7 LangGraph routing and monitor."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.audit import clear_journal, list_events, list_runs
from src.agent.orchestrator import AgentRunner, TOOL_NAMES
from src.agent.question_editor import correct_question
from src.agent.tools import default_tools
from src.quiz.engine import load_bank


def fake_tools(calls: list[str]) -> dict:
    def make(name: str):
        def call(state: dict) -> dict:
            calls.append(name)
            return {
                "vision": {"label": "Stop", "gtsrb_id": 14, "confidence": 0.99, "doubt": False},
                "extraction": {"panneau": "Stop", "type_de_route": "intersection"},
                "rag": {"found": True, "answer_fr": "Arrêt obligatoire [source].", "citations": []},
                "progression": {"total": 2, "accuracy": 0.5, "weak_theme": "Stop"},
                "quiz": {"id": "M_Q001", "question": "Que faire au STOP ?", "choices": ["S'arrêter", "Accélérer"]},
            }[name]
        return call
    return {name: make(name) for name in TOOL_NAMES}


def test_quiz_only_never_calls_vision_even_with_photo(tmp_path):
    calls: list[str] = []
    runner = AgentRunner(fake_tools(calls), audit_db=tmp_path / "audit.sqlite3")
    result = runner.run("Fais-moi un quiz sur les panneaux", image_bytes=b"photo", filename="stop.png")
    assert result.status == "ok"
    assert calls == ["progression", "quiz"]
    assert result.tool_calls == 2
    assert len(list_events(result.request_id, tmp_path / "audit.sqlite3")) == 2


def test_photo_rule_quiz_and_progression_are_chained(tmp_path):
    calls: list[str] = []
    db = tmp_path / "audit.sqlite3"
    result = AgentRunner(fake_tools(calls), audit_db=db).run(
        "Explique ce panneau et propose un quiz", image_bytes=b"photo", filename="stop.png"
    )
    assert result.status == "ok"
    assert calls == ["vision", "extraction", "rag", "progression", "quiz"]
    assert result.tool_calls <= 6
    assert "Arrêt obligatoire" in result.response
    assert "Que faire au STOP" in result.response
    assert list_runs(db)[0]["tool_calls"] == 5


def test_ambiguous_route_asks_before_tools_and_can_resume(tmp_path):
    calls: list[str] = []
    runner = AgentRunner(fake_tools(calls), audit_db=tmp_path / "audit.sqlite3")
    first = runner.run("Puis-je dépasser ici ?")
    assert first.status == "clarification"
    assert "type de route" in first.response
    assert calls == []
    second = runner.run("Puis-je dépasser ici ?", route_type="hors_agglomeration")
    assert second.status == "ok"
    assert calls == ["extraction", "rag"]


def test_six_call_ceiling_is_enforced(tmp_path):
    calls: list[str] = []
    runner = AgentRunner(fake_tools(calls), max_tool_calls=2, audit_db=tmp_path / "audit.sqlite3")
    result = runner.run("Explique ce panneau et propose un quiz", image_bytes=b"photo", filename="stop.png")
    assert result.status == "limit"
    assert calls == ["vision", "extraction"]
    assert result.tool_calls == 2


def test_moniteur_can_correct_question_without_losing_source(tmp_path):
    source = Path(__file__).resolve().parents[1] / "data/quiz/marwan_50_s6.jsonl"
    bank = tmp_path / "quiz.jsonl"
    bank.write_bytes(source.read_bytes())
    original = load_bank(bank)[0]
    updated = correct_question(
        bank, original["id"], question="Question corrigée ?", choices=["Oui", "Non"],
        answer="Oui", explanation="Explication vérifiée.", source_ref="Section corrigée",
    )
    assert updated["question"] == "Question corrigée ?"
    assert updated["source_doc"] == original["source_doc"]
    assert load_bank(bank)[0]["answer"] == "Oui"
    unchanged = bank.read_bytes()
    with pytest.raises(ValueError):
        correct_question(bank, original["id"], question="Erreur ?", choices=["Oui", "Oui"],
                         answer="Oui", explanation="Explication", source_ref="Section")
    assert bank.read_bytes() == unchanged


def test_local_journal_can_be_erased(tmp_path):
    db = tmp_path / "audit.sqlite3"
    result = AgentRunner(fake_tools([]), audit_db=db).run("Quiz sur les panneaux")
    assert len(list_runs(db)) == 1
    assert clear_journal(db) == 1
    assert list_runs(db) == []
    assert list_events(result.request_id, db) == []


def test_default_quiz_pipeline_uses_the_real_bank_without_vision(tmp_path):
    result = AgentRunner(default_tools(), audit_db=tmp_path / "audit.sqlite3").run("Quiz sur les panneaux")
    assert result.status == "ok"
    assert [event["tool"] for event in result.trace] == ["progression", "quiz"]
    assert result.results["quiz"]["answer"] in result.results["quiz"]["choices"]
