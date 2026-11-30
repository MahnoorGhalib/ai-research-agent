"""One tiny interface for every LLM: complete(system, user) -> str.

Keeping the interface this small means the agent code never cares whether it
talks to Gemini (cloud, free tier), Ollama (local, fully free) or the offline
DemoLLM used in tests and the demo GIF.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from .config import Settings


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class LangChainLLM:
    """Wraps any LangChain chat model behind the complete() interface."""

    def __init__(self, chat_model):
        self.chat_model = chat_model

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        reply = self.chat_model.invoke([SystemMessage(system), HumanMessage(user)])
        content = reply.content
        if isinstance(content, list):  # Gemini can return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        return content.strip()


def build_llm(settings: Settings) -> LLM:
    provider = settings.provider.lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Reads GOOGLE_API_KEY from the environment.
        return LangChainLLM(ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0.2))
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return LangChainLLM(
            ChatOllama(model=settings.ollama_model, base_url=settings.ollama_url, temperature=0.2)
        )
    if provider == "demo":
        from .demo import DemoLLM

        return DemoLLM()
    raise ValueError(f"Unknown LLM_PROVIDER '{settings.provider}'. Use gemini, ollama or demo.")


def parse_json(text: str, default):
    """LLMs often wrap JSON in ```json fences or add chatter. Pull out the JSON part."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if not match:
        return default
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return default
