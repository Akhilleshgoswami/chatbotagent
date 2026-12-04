"""Compile the LangGraph app: ingest OR chat (+ tools / RAG)."""

from langgraph.graph import END, START, StateGraph

from graph.edges import route_start, should_continue
from graph.nodes import get_chatnode, ingest_node, make_tool_node
from graph.state import ChatState
from tools.knowledge import get_knowledge_tools
from tools.tavily import get_tavily_search

# News (Tavily) + RAG knowledge search
tools = [*get_tavily_search(), *get_knowledge_tools()]

graph = StateGraph(ChatState)

graph.add_node("chat_node", get_chatnode(tools))
graph.add_node("tool_use", make_tool_node(tools))
graph.add_node("ingest_node", ingest_node)

graph.add_conditional_edges(
    START,
    route_start,
    {
        "ingest_node": "ingest_node",
        "chat_node": "chat_node",
    },
)
graph.add_edge("ingest_node", END)

graph.add_conditional_edges(
    "chat_node",
    should_continue,
    {
        "tool_use": "tool_use",
        END: END,
    },
)
graph.add_edge("tool_use", "chat_node")


def get_graph(checkpointer=None):
    """Compile the chat graph; optional Postgres checkpointer for thread memory."""
    if checkpointer is not None:
        return graph.compile(checkpointer=checkpointer)
    return graph.compile()
