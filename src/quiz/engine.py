"""Load and score source-linked multiple-choice questions."""

from __future__ import annotations

import json
import random
from pathlib import Path


def load_bank(*paths: Path) -> list[dict]:
    items: list[dict] = []
    ids: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            required = ("id", "theme", "question", "choices", "answer", "explanation", "source_doc", "source_date", "source_ref", "author", "reviewed_by")
            if any(not item.get(field) for field in required):
                raise ValueError(f"{path}:{line_number}: incomplete quiz item")
            choices = item["choices"]
            if not isinstance(choices, list) or len(choices) < 2 or len(choices) != len(set(choices)) or item["answer"] not in choices:
                raise ValueError(f"{path}:{line_number}: invalid choices or answer")
            if item["id"] in ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {item['id']}")
            ids.add(item["id"])
            items.append(item)
    return items


def grade(item: dict, choice: str) -> bool:
    if choice not in item["choices"]:
        raise ValueError("Choice is not in the question")
    return choice == item["answer"]


def choose_question(items: list[dict], *, theme: str | None = None, seen: set[str] | None = None, rng: random.Random | None = None) -> dict | None:
    candidates = [item for item in items if (theme is None or item["theme"] == theme) and item["id"] not in (seen or set())]
    return (rng or random).choice(candidates) if candidates else None


def weak_themes(attempts: list[dict], *, min_attempts: int = 1) -> list[tuple[str, float, int]]:
    scores: dict[str, list[int]] = {}
    for attempt in attempts:
        scores.setdefault(attempt["theme"], []).append(int(attempt["correct"]))
    result = [(theme, sum(values) / len(values), len(values)) for theme, values in scores.items() if len(values) >= min_attempts]
    return sorted(result, key=lambda row: (row[1], -row[2], row[0]))
