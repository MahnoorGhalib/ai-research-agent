"""Offline demo mode: no API key, no internet.

DemoTools serves the five sample documents in demo_data/sources.json, and DemoLLM
gives simple rule-based answers for each TASK. This lets anyone (a recruiter, CI,
the test suite) run the full graph in seconds. On purpose, DemoLLM's first draft
contains one uncited sentence, so you can watch the verify -> revise loop fix it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .memory import _keywords
from .tools import SearchResult

DEMO_FILE = Path(__file__).resolve().parents[2] / "demo_data" / "sources.json"


class DemoTools:
    def __init__(self, path: Path = DEMO_FILE):
        self.docs = json.loads(Path(path).read_text(encoding="utf-8"))

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        words = _keywords(query)
        ranked = sorted(self.docs, key=lambda d: -len(words & _keywords(d["title"] + " " + d["text"])))
        return [SearchResult(d["title"], d["url"], d["text"][:160]) for d in ranked[:max_results]]

    def read(self, url: str, max_chars: int = 6000) -> str:
        for d in self.docs:
            if d["url"] == url:
                return d["text"][:max_chars]
        return ""


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class DemoLLM:
    def complete(self, system: str, user: str) -> str:
        task = re.search(r"TASK: (\w+)", system).group(1)
        return getattr(self, f"_{task.lower()}")(user)

    def _plan(self, user: str) -> str:
        topic = re.search(r"Topic: (.*)", user).group(1).strip()
        return json.dumps([f"{topic} explained", f"{topic} benefits evidence", f"{topic} risks limitations"])

    def _notes(self, user: str) -> str:
        text = user.split("Text:\n", 1)[1]
        return "\n".join(f"- {s}" for s in _sentences(text)[:5])

    def _write(self, user: str) -> str:
        topic = re.search(r"Topic: (.*)", user).group(1).strip()
        notes = re.findall(r"\[(\d+)\] ([^\n]*)\n((?:- .*\n?)+)", user.split("Notes:", 1)[1])
        by_source: dict[int, list[str]] = {}
        titles: dict[int, str] = {}
        for n, title, block in notes:
            by_source[int(n)] = [line[2:].strip() for line in block.strip().splitlines()]
            titles[int(n)] = title
        order = sorted(by_source)
        # Put a source about open problems (if any) under "Open questions", the rest under findings.
        last = next((n for n in order if "open" in titles[n].lower()), order[-1])
        rest = [n for n in order if n != last] or order
        summary = f"{by_source[rest[0]][0]} [{rest[0]}]"
        if len(rest) > 1:
            summary += f" {by_source[rest[1]][0]} [{rest[1]}]"
        bullets = [f"- {by_source[n][min(1, len(by_source[n]) - 1)]} [{n}]" for n in rest]
        draft = [f"# {topic.capitalize()}: a short research brief", "", summary, "", "## Key findings", *bullets]
        if "fact-checker found" not in user:
            # Deliberate mistake for the demo: a claim with no source.
            draft.append("- Most companies already use this technology in production today.")
        draft += ["", "## Open questions", f"- {by_source[last][0]} [{last}]"]
        return "\n".join(draft)

    def _verify(self, user: str) -> str:
        # The rule-based citation check in agent.check_citations catches the demo's mistake.
        return json.dumps({"unsupported": []})
