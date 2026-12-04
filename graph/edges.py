from langgraph.graph import END
from graph.state import ChatState


def route_start(state: ChatState) -> str:
    """Send file ingest requests to ingest_node; otherwise chat."""
    if state.get("file_path"):
        return "ingest_node"
    return "chat_node"


def should_continue(state: ChatState) -> str:
    """Route to tools when the model requested them; otherwise finish."""
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []
    if tool_calls:
        return "tool_use"
    return END
