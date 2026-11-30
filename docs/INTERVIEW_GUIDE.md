# Interview guide: AI Research Agent

Use this to explain the project in interviews. Read the code next to it once, and run the demo yourself, so you can answer follow-up questions with confidence.

## 30-second pitch

> "I built a research agent in LangGraph. You give it a topic, and it plans search queries, searches the web, reads the pages, and writes a short report where every claim has a citation. The part I focused on is reliability. A verify step checks the draft with rules and with an LLM fact-checker. If it finds problems, the draft goes back to the writer with feedback, up to a set limit. It runs on free LLMs (Gemini free tier or Ollama), saves reports in a SQLite memory, and has an offline demo mode so the tests and CI run without any API key."

## Walk through the code (2–3 minutes)

**1. `agent.py`: the graph.**
- `ResearchState` is a `TypedDict`, the shared state that every node reads from and writes to.
- Each node is a normal method that returns only the keys it changes. LangGraph merges those updates into the state.
- `_build_graph()` connects the nodes. There are two **conditional edges**:
  - `route_after_read`: if there are no usable notes, go to `save_empty` instead of writing a report from nothing.
  - `route_after_verify`: if there are issues and revisions are left, go back to `write`; otherwise go to `save`. This is the **self-correction loop**.
- `compile(checkpointer=InMemorySaver())` gives each run its own `thread_id` and keeps its state. That is LangGraph's short-term memory.

**2. `verify` + `check_citations`: why two layers?**
- `check_citations` is plain Python with a regex. It finds citation numbers that do not exist (invented sources) and long lines with no citation. It is free, fast and deterministic.
- The LLM fact-checker compares claims with the notes. It catches meaning errors, such as a claim that cites [2] when [2] says something different.
- If issues remain after `MAX_REVISIONS`, the report has an **"Unresolved"** section. I preferred being transparent over showing a report that only looks clean.

**3. `llm.py`: the provider abstraction.**
- The whole agent depends on one method: `complete(system, user) -> str`.
- `LangChainLLM` wraps Gemini or Ollama, and `DemoLLM` is rule-based. Swapping is one environment variable.
- `parse_json` exists because LLMs often wrap JSON in code fences or add extra text. It cleans that up and falls back to a safe default.

**4. `tools.py`: tools.**
- Search uses `ddgs` (DuckDuckGo), which is free and needs no key. Reading uses `httpx` + `trafilatura`, which pulls the main article text out of the HTML.
- Failures return empty results instead of crashing, and the agent falls back to the search snippet.

**5. `memory.py`: long-term memory.**
- Finished reports go into SQLite. Before planning, `recall()` finds past topics with enough keyword overlap and tells the planner to look for new angles.
- It uses simple keyword overlap on purpose. Next step: embeddings for semantic recall.

**6. `demo.py` + `tests/`: testing an LLM app.**
- LLM output is not deterministic, so the tests use a fake LLM and fake tools. That makes them fast, free and repeatable.
- The demo LLM makes one mistake on purpose, so the tests prove the verify → revise loop really fixes it.
- `test_max_revisions_stops_the_loop` uses an LLM that never fixes its mistake, to prove the loop cannot run forever.

## Likely questions and good answers

**Why LangGraph and not a simple chain, or a ReAct agent?**
A chain cannot loop back, and I needed the verify → revise cycle. A free ReAct agent decides its own steps, which costs more LLM calls and is harder to debug. Research has a known order of steps, so an explicit graph gives control and still has an agent-style feedback loop.

**How do you reduce hallucinations?**
(1) The writer only sees notes taken from real sources. (2) Every claim needs a citation. (3) Rule-based and LLM verification run on every draft. (4) Revision with specific feedback. (5) Honest reporting when issues remain.

**How did you test it?**
Unit and integration tests with a fake LLM and fake tools cover every branch of the graph. CI runs ruff, pytest and a full demo run. For real quality, I would build a small evaluation set of topics and score faithfulness, which is my LLM-evaluation project.

**What would you improve with more time?**
- Run searches and page reads in parallel (LangGraph `Send` API, or async)
- Semantic memory with embeddings and a vector store
- Check claims sentence by sentence against the source text itself, not only the notes
- Track cost and latency per node
- Human-in-the-loop: pause after `plan` so the user can edit the queries (LangGraph `interrupt`)

**What happens if the free tier rate-limits you?**
The graph uses a fixed, small number of calls: 1 plan + up to 5 notes + up to 3 writes + up to 3 verifies, so about 12 calls at most. You can lower `MAX_SOURCES` or switch to Ollama, which has no limits.

## Keywords to use naturally
LangGraph StateGraph · conditional edges · self-correction / reflection loop · tool use · grounding · citations · hallucination mitigation · checkpointer · long-term vs short-term memory · provider abstraction · deterministic tests for LLM apps · CI
