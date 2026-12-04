"""Lightweight console tracing for LLM / tool / RAG usage."""

from __future__ import annotations

from pprint import pprint
from typing import Any


def _banner(kind: str, detail: str) -> None:
    print(f"\n=== [{kind}] {detail} ===")


def trace_llm(*, model: str, mode: str, tool_calls: list | None = None) -> None:
    _banner("LLM", f"model={model} | mode={mode}")
    if tool_calls:
        pprint(
            [
                {
                    "name": tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None),
                    "args": tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None),
                }
                for tc in tool_calls
            ]
        )


def trace_tool(*, name: str, args: dict[str, Any] | None = None) -> None:
    _banner("TOOL", name)
    if args:
        pprint(args)


def trace_rag(*, query: str, k: int, hit_count: int, titles: list[str] | None = None) -> None:
    _banner("RAG", f"knowledge_search | hits={hit_count}/{k}")
    pprint({"query": query, "titles": titles or []})


def trace_ingest(*, path: str, chunk_count: int) -> None:
    _banner("INGEST", f"chunks={chunk_count}")
    pprint({"path": path})


def summarize_run(messages: list) -> None:
    """Print a short end-of-turn summary of what was used."""
    models_used = False
    tools_used: list[str] = []
    rag_used = False

    for msg in messages:
        msg_type = getattr(msg, "type", None) or msg.__class__.__name__
        if msg_type in {"ai", "AIMessage"}:
            models_used = True
            for tc in getattr(msg, "tool_calls", None) or []:
                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                if name:
                    tools_used.append(name)
                if name == "knowledge_search":
                    rag_used = True
        if msg_type in {"tool", "ToolMessage"}:
            name = getattr(msg, "name", "") or ""
            if name and name not in tools_used:
                tools_used.append(name)
            if name == "knowledge_search":
                rag_used = True

    _banner(
        "SUMMARY",
        f"llm={'yes' if models_used else 'no'} | "
        f"tools={tools_used or 'none'} | "
        f"rag={'yes' if rag_used else 'no'}",
    )
