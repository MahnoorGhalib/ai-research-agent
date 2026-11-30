# 🔎 AI Research Agent

**Service: AI research and report agent.** Give it a topic and get a short, fact-checked report with a source for every claim.

![Demo](assets/demo.gif)

## The business problem

Teams spend hours searching the web, opening tabs and copying notes to answer one question, such as a market, a competitor or a new technology. ChatGPT-style answers are faster but often come without sources, so nobody can trust them in a report. This agent does the searching and reading, and gives you a draft you can check line by line.

Built with **LangGraph** and **free LLMs**: Gemini free tier or a local model through Ollama. You can also run an **offline demo mode** with no API key.

## What the agent does

1. **Remembers.** It looks up earlier reports on related topics in its long-term memory (SQLite).
2. **Plans.** The LLM turns your topic into 3 search queries that cover different angles.
3. **Searches.** It runs a free web search (DuckDuckGo) and removes duplicate links.
4. **Reads.** It downloads each page, extracts the main text and takes notes using only that text.
5. **Writes.** It writes a Markdown report in which every claim has a citation like `[2]`.
6. **Verifies.** Rule-based checks catch missing or invented citations. An LLM fact-checker then flags claims the notes do not support.
7. **Revises.** If problems are found, the draft goes back to the writer with the feedback. This repeats up to `MAX_REVISIONS` times.
8. **Saves.** The final report gets a Sources list and an honest Verification section, and it is stored in memory.

## Architecture

```mermaid
flowchart LR
    A([Topic]) --> M[recall_memory<br/>SQLite]
    M --> P[plan<br/>LLM → queries]
    P --> S[search<br/>DuckDuckGo]
    S --> R[read<br/>fetch + notes]
    R -->|notes found| W[write<br/>cited draft]
    R -->|no sources| E([empty report])
    W --> V{verify<br/>rules + LLM}
    V -->|issues & revisions left| W
    V -->|passed or limit reached| SV[save<br/>sources + memory]
    SV --> Z([Report.md])
```

| Part | File | Why it matters |
|---|---|---|
| State machine | `src/research_agent/agent.py` | LangGraph `StateGraph` with a conditional **self-correction loop** |
| LLM interface | `src/research_agent/llm.py` | One `complete(system, user)` method, so you can switch between Gemini, Ollama and demo |
| Tools | `src/research_agent/tools.py` | Web search + page reading, no API keys |
| Memory | `src/research_agent/memory.py` | Long-term: SQLite reports. Short-term: LangGraph checkpointer per `thread_id` |
| Prompts | `src/research_agent/prompts.py` | All prompts in one file, grounded in the notes and with citations required |
| Demo mode | `src/research_agent/demo.py` | Offline LLM + 5 sample documents, used by tests and CI |

![Screenshot](assets/screenshot.png)

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/MahnoorGhalib/ai-research-agent.git
cd ai-research-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
cp .env.example .env               # Windows: copy .env.example .env
```

Then pick **one** LLM:

| Option | Cost | Steps |
|---|---|---|
| **Gemini** (default) | Free tier | Get a key at [Google AI Studio](https://aistudio.google.com/apikey) and put it in `.env` as `GOOGLE_API_KEY`. If the default model is not available to you, set `GEMINI_MODEL` to a current Flash model from AI Studio |
| **Ollama** | Free, runs locally | Install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b`, then set `LLM_PROVIDER=ollama` |
| **Demo** | Free, offline | Set `LLM_PROVIDER=demo` (sample data only) |

> Note: on Gemini's free tier, Google may use your prompts to improve its products. Only research public topics, and never send private or company data.

## Usage

```bash
# Command line
research-agent "heat pumps vs gas boilers in Germany"
research-agent "retrieval-augmented generation" --provider demo
research-agent history                # list past reports in memory

# Web UI
streamlit run app.py
```

Reports are saved in `reports/` as Markdown.

## Tests

```bash
pytest -q          # 7 tests, fully offline (demo LLM + demo tools)
ruff check .
```

The tests cover the full graph, the verify → revise loop, the revision limit, memory recall, the "no sources" path, the citation checker and JSON parsing. GitHub Actions runs them on every push.

## Design decisions

- **Graph instead of a free-running ReAct loop.** Research has a known order of steps. A fixed graph is cheaper, easier to debug and stays within free-tier rate limits.
- **Two-layer verification.** Rule-based checks are free and deterministic. The LLM checker catches meaning-level errors. If problems remain after the revision limit, the report **says so** instead of hiding them.
- **Grounding.** The writer only sees the notes taken from the sources, never the raw web, and has to cite them.
- **Provider-agnostic.** Swapping the LLM is a one-line config change.

## Limitations

- DuckDuckGo search can be rate-limited. The agent then continues with fewer sources.
- Some websites block scraping. In that case the search snippet is used instead.
- An LLM fact-checker can also make mistakes. Treat the Verification section as a helpful check, not a guarantee.

## License

MIT, © 2026 Mahnoor Ghalib

---

**Work with me:** I build AI agents, chatbots and automations like this one for businesses. See my profile: https://github.com/MahnoorGhalib
