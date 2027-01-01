"""SQLite persistence for local quiz attempts. The DB is kept outside the Git repo."""

from __future__ import annotations

import sqlite3
from pathlib import Path


DEFAULT_DB = Path.home() / ".coderoute" / "quiz_history.sqlite3"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS quiz_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_id TEXT NOT NULL,
            theme TEXT NOT NULL,
            chosen TEXT NOT NULL,
            answer TEXT NOT NULL,
            correct INTEGER NOT NULL CHECK (correct IN (0, 1)),
            answered_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        )
    """)
    return connection


def record_attempt(question_id: str, theme: str, chosen: str, answer: str, correct: bool, db_path: Path = DEFAULT_DB) -> int:
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "INSERT INTO quiz_attempts (question_id, theme, chosen, answer, correct) VALUES (?, ?, ?, ?, ?)",
            (question_id, theme, chosen, answer, int(correct)),
        )
        return int(cursor.lastrowid)


def list_attempts(db_path: Path = DEFAULT_DB, limit: int = 500) -> list[dict]:
    with _connect(db_path) as connection:
        rows = connection.execute("SELECT * FROM quiz_attempts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]


def clear_history(db_path: Path = DEFAULT_DB) -> int:
    with _connect(db_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM quiz_attempts").fetchone()[0]
        connection.execute("DELETE FROM quiz_attempts")
        return int(count)
