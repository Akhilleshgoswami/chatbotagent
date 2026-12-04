from pathlib import Path

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.prebuilt import ToolNode

from graph.state import ChatState
from prompt.system.prompt import SYSTEM_PROMPT
from services.ingest import ingest_file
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

        if response.content:
            print("AI:", response.content)
        return {"messages": [response]}

    return chat_node


def get_chatnode(tools: list | None = None):
    return make_chat_node(tools or [])


def make_tool_node(tools: list):
    """Standard ToolNode — individual tools print [TOOL]/[RAG] when they run."""
    return ToolNode(tools)


def ingest_node(state: ChatState) -> dict:
    """Load a file/PDF from state, chunk it, and upsert into Pinecone."""
    file_path = state.get("file_path")
    if not file_path:
        msg = AIMessage(content="No file_path provided for ingestion.")
        return {"messages": [msg], "ingest_ids": []}

    path = Path(file_path).expanduser()
    try:
        ids = ingest_file(path, title=state.get("title"))
    except Exception as exc:
        msg = AIMessage(content=f"Ingestion failed for {path}: {exc}")
        return {"messages": [msg], "ingest_ids": [], "file_path": None}

    trace_ingest(path=str(path), chunk_count=len(ids))
    summary = (
        f"Ingested `{path.name}` into the knowledge base "
        f"({len(ids)} chunk(s)). You can now ask questions about it."
    )
    return {
        "messages": [AIMessage(content=summary)],
        "ingest_ids": ids,
        "file_path": None,
    }
