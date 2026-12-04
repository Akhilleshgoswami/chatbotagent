"""LangGraph node functions: chat, tools, and RAG ingest."""

from pathlib import Path

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.prebuilt import ToolNode

from graph.state import ChatState
from prompt.system.prompt import SYSTEM_PROMPT
from rag.services.embeding import embed_file, embed_knowledge_base
from services.llm.service import get_llm
from services.trace import trace_ingest, trace_llm


def make_chat_node(tools: list):
    """Build a chat node with tools bound so the model can call them."""

    def chat_node(state: ChatState) -> dict:
        llm = get_llm()
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "unknown")
        bound = llm.bind_tools(tools)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]
        response = bound.invoke(messages)
        tool_calls = getattr(response, "tool_calls", None) or []
        mode = "tool_call" if tool_calls else "direct_answer"
        trace_llm(model=str(model_name), mode=mode, tool_calls=tool_calls or None)

        used_tools = list(state.get("used_tools") or [])
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
            if name and name not in used_tools:
                used_tools.append(name)

        if response.content:
            print("AI:", response.content)
        return {
            "messages": [response],
            "used_tools": used_tools,
            "used_rag": state.get("used_rag", False)
            or ("knowledge_search" in used_tools),
        }

    return chat_node


def get_chatnode(tools: list | None = None):
    return make_chat_node(tools or [])


def make_tool_node(tools: list):
    """ToolNode that also records which tools / RAG ran for the UI."""
    inner = ToolNode(tools)

    def tool_use(state: ChatState) -> dict:
        result = inner.invoke(state)
        used_tools = list(state.get("used_tools") or [])
        used_rag = bool(state.get("used_rag"))
        rag_titles = list(state.get("rag_titles") or [])

        last = state["messages"][-1]
        for tc in getattr(last, "tool_calls", None) or []:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
            if name and name not in used_tools:
                used_tools.append(name)
            if name == "knowledge_search":
                used_rag = True

        # Pull titles from tool output lines like "[1] Some Title (score=...)"
        if isinstance(result, dict):
            for msg in result.get("messages") or []:
                name = getattr(msg, "name", "") or ""
                if name == "knowledge_search":
                    used_rag = True
                    content = getattr(msg, "content", "") or ""
                    for line in str(content).splitlines():
                        if line.startswith("[") and "]" in line:
                            # "[1] Title ..." or "[1] Title (score=0.1)"
                            after = line.split("]", 1)[1].strip()
                            title = after.split(" (score=")[0].strip()
                            if title and title not in rag_titles:
                                rag_titles.append(title)

            return {
                **result,
                "used_tools": used_tools,
                "used_rag": used_rag,
                "rag_titles": rag_titles,
            }

        return {
            "used_tools": used_tools,
            "used_rag": used_rag,
            "rag_titles": rag_titles,
        }

    return tool_use


def ingest_node(state: ChatState) -> dict:
    """
    RAG WRITE node.

    Reads `file_path` (and optional `title`) from graph state, then:
      load file → recursive chunk → OpenAI embed → Pinecone upsert.

    Special value:
      file_path == "__default_knowledge__"
        → embeds the bundled rag_knowledge.txt
    """
    file_path = state.get("file_path")
    if not file_path:
        msg = AIMessage(content="No file_path provided for ingestion.")
        return {"messages": [msg], "ingest_ids": []}

    title = state.get("title")
    try:
        if file_path == "__default_knowledge__":
            ids = embed_knowledge_base(title=title)
            label = "rag_knowledge.txt"
        else:
            path = Path(file_path).expanduser()
            ids = embed_file(path, title=title)
            label = path.name
    except Exception as exc:
        msg = AIMessage(content=f"Ingestion failed for {file_path}: {exc}")
        return {"messages": [msg], "ingest_ids": [], "file_path": None}

    trace_ingest(path=str(file_path), chunk_count=len(ids))
    summary = (
        f"Ingested `{label}` into the knowledge base "
        f"({len(ids)} chunk(s)). You can now ask questions about it."
    )
    return {
        "messages": [AIMessage(content=summary)],
        "ingest_ids": ids,
        "file_path": None,
    }
