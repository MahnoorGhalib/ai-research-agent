"""The research agent as a LangGraph state machine.

    recall_memory -> plan -> search -> read -> write -> verify --(issues?)--> revise -> verify
                                                          \\--(ok or max revisions)--> save -> END

Each node is a plain function: it reads the shared state and returns the keys it
changes. LangGraph merges those updates and decides which node runs next.
"""

from __future__ import annotations

import re
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import prompts
from .config import Settings
from .llm import LLM, parse_json
from .memory import ResearchMemory
from .tools import Tools


class ResearchState(TypedDict, total=False):
    topic: str
    past_research: list[dict]
    queries: list[str]
    sources: list[dict]  # {"n", "title", "url", "snippet"}
    notes: list[dict]  # {"n", "title", "url", "notes"}
    draft: str
    issues: list[str]
    revisions: int
    report: str  # final Markdown, with Sources + verification section


CITATION = re.compile(r"\[(\d+)\]")


def check_citations(draft: str, valid_numbers: set[int]) -> list[str]:
    """Rule-based checks that need no LLM: every claim cited, no invented source numbers."""
    issues = []
    for n in sorted({int(x) for x in CITATION.findall(draft)} - valid_numbers):
        issues.append(f"Cites source [{n}], which does not exist.")
    for line in draft.splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if len(text) > 40 and not CITATION.search(text):
            issues.append(f"No citation: \"{text[:90]}\"")
    return issues


def format_notes(notes: list[dict]) -> str:
    return "\n\n".join(f"[{n['n']}] {n['title']}\n{n['notes']}" for n in notes)


class ResearchAgent:
    def __init__(self, llm: LLM, tools: Tools, memory: ResearchMemory, settings: Settings):
        self.llm, self.tools, self.memory, self.settings = llm, tools, memory, settings
        self.graph = self._build_graph()

    # ---------- nodes ----------
    def recall_memory(self, state: ResearchState) -> dict:
        return {"past_research": self.memory.recall(state["topic"]), "revisions": 0}

    def plan(self, state: ResearchState) -> dict:
        memory_block = ""
        if state.get("past_research"):
            topics = "; ".join(p["topic"] for p in state["past_research"])
            memory_block = f"Earlier research on related topics: {topics}. Look for new angles."
        reply = self.llm.complete(
            prompts.PLAN_SYSTEM,
            prompts.PLAN_USER.format(topic=state["topic"], n=self.settings.max_queries, memory_block=memory_block),
        )
        queries = parse_json(reply, default=[])
        if not isinstance(queries, list) or not queries:
            queries = [state["topic"]]  # fall back to the topic itself
        return {"queries": [str(q) for q in queries][: self.settings.max_queries]}

    def search(self, state: ResearchState) -> dict:
        seen, sources = set(), []
        for query in state["queries"]:
            for hit in self.tools.search(query, max_results=5):
                if hit.url in seen:
                    continue
                seen.add(hit.url)
                sources.append({"title": hit.title, "url": hit.url, "snippet": hit.snippet})
        sources = sources[: self.settings.max_sources]
        for i, s in enumerate(sources, start=1):
            s["n"] = i
        return {"sources": sources}

    def read(self, state: ResearchState) -> dict:
        notes = []
        for s in state["sources"]:
            text = self.tools.read(s["url"], self.settings.chars_per_source) or s["snippet"]
            if not text:
                continue
            extracted = self.llm.complete(
                prompts.NOTES_SYSTEM,
                prompts.NOTES_USER.format(topic=state["topic"], n=s["n"], title=s["title"], text=text),
            )
            if "NOT RELEVANT" in extracted.upper():
                continue
            notes.append({"n": s["n"], "title": s["title"], "url": s["url"], "notes": extracted})
        return {"notes": notes}

    def write(self, state: ResearchState) -> dict:
        feedback_block = ""
        if state.get("issues"):
            feedback_block = (
                "\nA fact-checker found these problems in your previous draft. Fix all of them "
                "(remove or correct the claim, or add the right citation):\n- "
                + "\n- ".join(state["issues"])
                + f"\n\nPrevious draft:\n{state['draft']}"
            )
        draft = self.llm.complete(
            prompts.WRITE_SYSTEM,
            prompts.WRITE_USER.format(
                topic=state["topic"], notes=format_notes(state["notes"]), feedback_block=feedback_block
            ),
        )
        revisions = state.get("revisions", 0) + (1 if state.get("issues") else 0)
        return {"draft": draft, "revisions": revisions}

    def verify(self, state: ResearchState) -> dict:
        valid = {n["n"] for n in state["notes"]}
        issues = check_citations(state["draft"], valid)
        reply = self.llm.complete(
            prompts.VERIFY_SYSTEM,
            prompts.VERIFY_USER.format(notes=format_notes(state["notes"]), report=state["draft"]),
        )
        result = parse_json(reply, default={"unsupported": []})
        for item in result.get("unsupported", []) if isinstance(result, dict) else []:
            issues.append(f"Unsupported: \"{item.get('claim', '')}\" ({item.get('reason', 'no reason')})")
        return {"issues": issues}

    def save(self, state: ResearchState) -> dict:
        cited = {int(x) for x in CITATION.findall(state["draft"])}
        sources = [n for n in state["notes"] if n["n"] in cited] or state["notes"]
        lines = [state["draft"].rstrip(), "", "## Sources"]
        lines += [f"{s['n']}. {s['title']} - {s['url']}" for s in sources]
        lines += ["", "## Verification"]
        if state.get("issues"):
            lines.append(f"Unresolved after {state['revisions']} revision(s) - please check by hand:")
            lines += [f"- {i}" for i in state["issues"]]
        else:
            lines.append(
                f"All claims cite a source and passed the fact-check (revisions: {state['revisions']})."
            )
        report = "\n".join(lines) + "\n"
        self.memory.save(state["topic"], report, [{"n": s["n"], "url": s["url"]} for s in sources])
        return {"report": report}

    # ---------- routing ----------
    def route_after_verify(self, state: ResearchState) -> str:
        if state["issues"] and state["revisions"] < self.settings.max_revisions:
            return "revise"
        return "save"

    def route_after_read(self, state: ResearchState) -> str:
        return "write" if state["notes"] else "save_empty"

    def save_empty(self, state: ResearchState) -> dict:
        return {"report": f"# {state['topic']}\n\nNo usable sources were found. Try a broader topic.\n"}

    def _build_graph(self):
        g = StateGraph(ResearchState)
        for name in ["recall_memory", "plan", "search", "read", "write", "verify", "save", "save_empty"]:
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "recall_memory")
        g.add_edge("recall_memory", "plan")
        g.add_edge("plan", "search")
        g.add_edge("search", "read")
        g.add_conditional_edges("read", self.route_after_read, {"write": "write", "save_empty": "save_empty"})
        g.add_edge("write", "verify")
        g.add_conditional_edges("verify", self.route_after_verify, {"revise": "write", "save": "save"})
        g.add_edge("save", END)
        g.add_edge("save_empty", END)
        # The checkpointer keeps each run's state per thread_id (short-term memory).
        return g.compile(checkpointer=InMemorySaver())

    # ---------- public API ----------
    def stream(self, topic: str, thread_id: str = "default"):
        """Yield (node_name, update) after every step, for live progress in the CLI/UI."""
        config = {"configurable": {"thread_id": thread_id}}
        for chunk in self.graph.stream({"topic": topic}, config, stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}

    def run(self, topic: str, thread_id: str = "default") -> ResearchState:
        config = {"configurable": {"thread_id": thread_id}}
        return self.graph.invoke({"topic": topic}, config)
