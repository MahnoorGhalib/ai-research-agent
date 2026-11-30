"""Long-term memory: every finished report is saved to SQLite.

Before a new run, the agent recalls earlier reports on related topics so it can
build on them (and you can browse past research with `research-agent history`).
Short-term memory (the state of one run) is handled by LangGraph's checkpointer.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone

STOPWORDS = {"the", "a", "an", "of", "and", "or", "in", "on", "for", "to", "is", "are", "how", "what", "why"}


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


class ResearchMemory:
    def __init__(self, path: str = "research_memory.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                report TEXT NOT NULL,
                sources TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        self.conn.commit()

    def save(self, topic: str, report: str, sources: list[dict]) -> int:
        cur = self.conn.execute(
            "INSERT INTO reports (topic, report, sources, created_at) VALUES (?, ?, ?, ?)",
            (topic, report, json.dumps(sources), datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid

    def recall(self, topic: str, limit: int = 2, min_overlap: float = 0.3) -> list[dict]:
        """Return past reports whose topic shares enough keywords with this one."""
        wanted = _keywords(topic)
        if not wanted:
            return []
        matches = []
        for row_id, past_topic, report, created in self.conn.execute(
            "SELECT id, topic, report, created_at FROM reports ORDER BY id DESC"
        ):
            overlap = len(wanted & _keywords(past_topic)) / len(wanted)
            if overlap >= min_overlap:
                matches.append({"id": row_id, "topic": past_topic, "summary": report[:800], "created_at": created})
        return matches[:limit]

    def history(self, limit: int = 20) -> list[tuple]:
        return list(
            self.conn.execute("SELECT id, topic, created_at FROM reports ORDER BY id DESC LIMIT ?", (limit,))
        )
