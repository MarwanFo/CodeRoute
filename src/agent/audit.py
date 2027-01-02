"""Local, privacy-conscious execution journal for the S7 agent monitor (F16)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path


DEFAULT_AUDIT_DB = Path.home() / ".coderoute" / "agent_journal.sqlite3"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS agent_runs (
            request_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            intent TEXT NOT NULL,
            status TEXT NOT NULL,
            tool_calls INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS agent_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL REFERENCES agent_runs(request_id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            tool TEXT NOT NULL,
            status TEXT NOT NULL,
            duration_ms REAL NOT NULL,
            detail TEXT NOT NULL
        );
    """)
    return connection


def record_run(request_id: str, intent: str, status: str, trace: list[dict], db_path: Path = DEFAULT_AUDIT_DB) -> None:
    """Store tool names and outcomes; never store candidate text or image bytes."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO agent_runs (request_id, intent, status, tool_calls) VALUES (?, ?, ?, ?)",
            (request_id, intent, status, len(trace)),
        )
        connection.executemany(
            "INSERT INTO agent_events (request_id, position, tool, status, duration_ms, detail) VALUES (?, ?, ?, ?, ?, ?)",
            [(request_id, index, item["tool"], item["status"], item["duration_ms"], item["detail"])
             for index, item in enumerate(trace, 1)],
        )


def list_runs(db_path: Path = DEFAULT_AUDIT_DB, limit: int = 100) -> list[dict]:
    with closing(_connect(db_path)) as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM agent_runs ORDER BY created_at DESC LIMIT ?", (limit,)
        )]


def list_events(request_id: str, db_path: Path = DEFAULT_AUDIT_DB) -> list[dict]:
    with closing(_connect(db_path)) as connection:
        return [dict(row) for row in connection.execute(
            "SELECT position, tool, status, duration_ms, detail FROM agent_events WHERE request_id = ? ORDER BY position",
            (request_id,),
        )]


def clear_journal(db_path: Path = DEFAULT_AUDIT_DB) -> int:
    with closing(_connect(db_path)) as connection, connection:
        count = connection.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0]
        connection.execute("DELETE FROM agent_runs")
        return int(count)
