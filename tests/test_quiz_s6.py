from pathlib import Path

import pytest

from src.quiz.engine import choose_question, grade, load_bank, weak_themes
from src.quiz.storage import clear_history, list_attempts, record_attempt


ROOT = Path(__file__).resolve().parents[1]


def test_chaymae_bank_has_50_valid_source_linked_questions():
    bank = load_bank(ROOT / "data/quiz/chaymae_50_s6.jsonl")
    assert len(bank) == 50
    assert len({item["id"] for item in bank}) == 50
    assert len({item["source_doc"] for item in bank}) == 10
    assert all(item["answer"] in item["choices"] and item["source_url"].startswith("https://") for item in bank)


def test_grade_and_no_repeat():
    bank = load_bank(ROOT / "data/quiz/chaymae_50_s6.jsonl")
    first = choose_question(bank)
    assert grade(first, first["answer"])
    wrong = next(choice for choice in first["choices"] if choice != first["answer"])
    assert not grade(first, wrong)
    assert choose_question(bank, seen={item["id"] for item in bank}) is None
    with pytest.raises(ValueError):
        grade(first, "not an option")


def test_sqlite_history_recommendation_and_delete(tmp_path):
    db = tmp_path / "quiz.sqlite3"
    bank = load_bank(ROOT / "data/quiz/chaymae_50_s6.jsonl")
    first, second = bank[0], bank[5]
    record_attempt(first["id"], first["theme"], first["choices"][0], first["answer"], False, db)
    record_attempt(second["id"], second["theme"], second["answer"], second["answer"], True, db)
    history = list_attempts(db)
    assert len(history) == 2
    assert weak_themes(history)[0][0] == first["theme"]
    assert clear_history(db) == 2
    assert list_attempts(db) == []


def test_two_banks_combine_without_duplicate_ids():
    marwan = ROOT / "data/quiz/marwan_50_s6.jsonl"
    if not marwan.exists():
        pytest.skip("Marwan's bank becomes available after copying into CodeRoute")
    combined = load_bank(marwan, ROOT / "data/quiz/chaymae_50_s6.jsonl")
    assert len(combined) == 100
