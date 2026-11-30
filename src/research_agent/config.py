"""Settings loaded from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

try:  # python-dotenv is optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass
class Settings:
    provider: str = os.getenv("LLM_PROVIDER", "gemini")  # gemini | ollama | demo
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    max_queries: int = int(os.getenv("MAX_QUERIES", "3"))
    max_sources: int = int(os.getenv("MAX_SOURCES", "5"))
    max_revisions: int = int(os.getenv("MAX_REVISIONS", "2"))
    chars_per_source: int = int(os.getenv("CHARS_PER_SOURCE", "6000"))
    memory_path: str = os.getenv("MEMORY_PATH", "research_memory.db")
