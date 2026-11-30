"""Tests run fully offline using the demo LLM and demo tools."""

import json

import pytest

from research_agent.agent import ResearchAgent, check_citations
from research_agent.config import Settings
from research_agent.demo import DemoLLM, DemoTools
from research_agent.llm import parse_json
from research_agent.memory import ResearchMemory


@pytest.fixture
def agent(tmp_path):
    settings = Settings(provider="demo", memory_path=str(tmp_path / "mem.db"))
    return ResearchAgent(DemoLLM(), DemoTools(), ResearchMemory(settings.memory_path), settings)


def test_full_run_produces_cited_verified_report(agent):
    state = agent.run("retrieval-augmented generation")
    report = state["report"]
    assert "## Sources" in report
    assert "https://demo.local/" in report
    assert "passed the fact-check" in report
    assert state["issues"] == []


def test_verify_loop_removes_uncited_claim(agent):
    steps = [node for node, _ in agent.stream("retrieval-augmented generation")]
    # write -> verify (finds issue) -> write (revision) -> verify (passes)
    assert steps.count("write") == 2
    assert steps.count("verify") == 2
    assert steps[-1] == "save"


def test_memory_recalls_related_topic(agent):
    agent.run("retrieval-augmented generation")
    state = agent.run("evaluating retrieval-augmented generation")
    assert len(state["past_research"]) == 1


def test_max_revisions_stops_the_loop(tmp_path):
    class StubbornLLM(DemoLLM):
        def _write(self, user):  # never fixes the mistake
            return "# Title\n\nThis sentence has no citation and is long enough to be checked."

    settings = Settings(provider="demo", memory_path=str(tmp_path / "m.db"), max_revisions=2)
    agent = ResearchAgent(StubbornLLM(), DemoTools(), ResearchMemory(settings.memory_path), settings)
    state = agent.run("rag")
    assert state["revisions"] == 2
    assert "Unresolved" in state["report"]


def test_no_sources_ends_gracefully(tmp_path):
    class EmptyTools(DemoTools):
        def search(self, query, max_results=5):
            return []

    settings = Settings(provider="demo", memory_path=str(tmp_path / "m.db"))
    agent = ResearchAgent(DemoLLM(), EmptyTools(), ResearchMemory(settings.memory_path), settings)
    assert "No usable sources" in agent.run("anything")["report"]


def test_check_citations_flags_invented_and_missing():
    draft = (
        "# T\n\nA real claim that cites a source that is fine here [1].\n"
        "A claim citing a fake source number [9].\n"
        "A long claim that has no citation at all in the text."
    )
    issues = check_citations(draft, valid_numbers={1, 2})
    assert any("[9]" in i for i in issues)
    assert any("No citation" in i for i in issues)


def test_parse_json_handles_fences_and_chatter():
    assert parse_json('Sure!\n```json\n["a", "b"]\n```', []) == ["a", "b"]
    assert parse_json('Result: {"unsupported": []} done', {}) == {"unsupported": []}
    assert parse_json("no json here", "fallback") == "fallback"
    assert json.loads(json.dumps(parse_json('[1, 2]', []))) == [1, 2]
