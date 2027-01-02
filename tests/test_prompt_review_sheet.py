import csv

import pytest

from prompts.review_sheet import write_review_sheet


def _row(answer="Réponse A"):
    return {
        "id": "C01", "strategy": "A_zero_shot", "question": "Question ?", "answer": answer,
        "expected_chunk_id": "DOC_01_s1_c1", "retrieved_chunk_ids": ["DOC_01_s1_c1"],
        "cited_doc_ids": ["DOC_01"],
    }


def test_rerun_preserves_human_ratings_and_rejects_changed_answers(tmp_path):
    path = tmp_path / "review_90.csv"
    assert write_review_sheet([_row()], path)
    with path.open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    row["fidele_0_1"] = "1"
    row["pertinent_0_1"] = "1"
    row["note_chaymae"] = "Relu"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    original = path.read_bytes()

    assert not write_review_sheet([_row()], path)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="different answers"):
        write_review_sheet([_row("Réponse B")], path)
    assert path.read_bytes() == original


def test_unreviewed_sheet_can_be_regenerated(tmp_path):
    path = tmp_path / "review_90.csv"
    write_review_sheet([_row()], path)
    assert write_review_sheet([_row("Réponse B")], path)
    assert "Réponse B" in path.read_text(encoding="utf-8")
