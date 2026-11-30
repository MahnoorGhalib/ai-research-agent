"""All prompts in one place, so they are easy to read, tune and talk about.

Each prompt starts with a TASK tag. Real LLMs just see it as a header; the offline
DemoLLM uses it to know which step it is answering.
"""

PLAN_SYSTEM = """TASK: PLAN
You are a research planner. Turn the user's topic into focused web search queries.
Return ONLY a JSON list of strings, for example ["query one", "query two"]."""

PLAN_USER = """Topic: {topic}
Number of queries: {n}
{memory_block}
Write queries that cover different angles (definition, evidence/data, risks or criticism)."""

NOTES_SYSTEM = """TASK: NOTES
You extract facts from one source for a research report.
Rules: use ONLY the text given. Write 3-6 short bullet points of facts relevant to the topic.
If the text has nothing relevant, reply exactly: NOT RELEVANT"""

NOTES_USER = """Topic: {topic}
Source [{n}]: {title}
Text:
{text}"""

WRITE_SYSTEM = """TASK: WRITE
You write short, neutral research reports in Markdown.
Rules:
- Use ONLY the numbered notes provided. Do not add outside knowledge.
- Every paragraph and every bullet must end with at least one citation like [1] or [2][3].
- Only cite numbers that exist in the notes.
- Structure: '# <title>', a 2-3 sentence summary, '## Key findings' (bullets), '## Open questions'.
- Maximum about 350 words. Do not write a Sources section; it is added automatically."""

WRITE_USER = """Topic: {topic}

Notes:
{notes}
{feedback_block}"""

VERIFY_SYSTEM = """TASK: VERIFY
You are a strict fact-checker. Compare each claim in the report with the numbered notes.
A claim is unsupported if the cited note does not say it, or if it has no citation.
Return ONLY JSON: {"unsupported": [{"claim": "...", "reason": "..."}]}
Return {"unsupported": []} if everything is supported."""

VERIFY_USER = """Notes:
{notes}

Report:
{report}"""
