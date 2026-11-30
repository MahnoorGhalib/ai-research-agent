"""Command line: research-agent "your topic" [--provider gemini|ollama|demo]."""

from __future__ import annotations

import argparse
import re
import uuid
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .agent import ResearchAgent
from .config import Settings
from .llm import build_llm
from .memory import ResearchMemory

STEP_LABELS = {
    "recall_memory": "Recalled long-term memory",
    "plan": "Planned search queries",
    "search": "Searched the web",
    "read": "Read sources and took notes",
    "write": "Wrote draft",
    "verify": "Fact-checked draft",
    "save": "Saved report to memory",
    "save_empty": "No usable sources",
}


def build_agent(settings: Settings) -> ResearchAgent:
    if settings.provider == "demo":
        from .demo import DemoTools

        tools = DemoTools()
    else:
        from .tools import WebTools

        tools = WebTools()
    return ResearchAgent(build_llm(settings), tools, ResearchMemory(settings.memory_path), settings)


def describe(node: str, update: dict) -> str:
    if node == "recall_memory":
        return f"{len(update.get('past_research', []))} related past report(s)"
    if node == "plan":
        return " | ".join(update.get("queries", []))
    if node == "search":
        return f"{len(update.get('sources', []))} unique sources"
    if node == "read":
        return f"notes from {len(update.get('notes', []))} source(s)"
    if node == "write":
        return f"revision {update.get('revisions', 0)}"
    if node == "verify":
        issues = update.get("issues", [])
        return "passed" if not issues else f"{len(issues)} issue(s): {issues[0][:70]}"
    return ""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AI research agent with sources and fact-checking.")
    parser.add_argument("topic", nargs="?", help="Research topic, or 'history' to list past reports")
    parser.add_argument("--provider", choices=["gemini", "ollama", "demo"], help="Overrides LLM_PROVIDER")
    parser.add_argument("--out", default="reports", help="Folder for the Markdown report")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.provider:
        settings.provider = args.provider
    console = Console()

    if not args.topic or args.topic == "history":
        table = Table("id", "topic", "created (UTC)", title="Research memory")
        for row_id, topic, created in ResearchMemory(settings.memory_path).history():
            table.add_row(str(row_id), topic, created[:16])
        console.print(table)
        return

    agent = build_agent(settings)
    console.print(Panel(f"[bold]{args.topic}[/bold]\nprovider: {settings.provider}", title="Research agent"))
    final = {}
    with console.status("Working...") as status:
        for node, update in agent.stream(args.topic, thread_id=str(uuid.uuid4())):
            mark = "[yellow]![/yellow]" if node == "verify" and update.get("issues") else "[green]✓[/green]"
            console.print(f"{mark} [bold]{STEP_LABELS.get(node, node)}[/bold] [dim]{describe(node, update)}[/dim]")
            status.update(f"{STEP_LABELS.get(node, node)}...")
            final.update(update)

    console.print(Panel(Markdown(final.get("report", "")), title="Report"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.topic.lower()).strip("-")[:50]
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M}-{slug}.md"
    path.write_text(final.get("report", ""), encoding="utf-8")
    console.print(f"Saved to [bold]{path}[/bold]")


if __name__ == "__main__":
    main()
