from typing import Annotated, NotRequired
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    # Ingest (write) path
    file_path: NotRequired[str | None]
    title: NotRequired[str | None]
    ingest_ids: NotRequired[list[str]]
    # Usage flags returned to the UI after a chat turn
    used_rag: NotRequired[bool]
    used_tools: NotRequired[list[str]]
    rag_titles: NotRequired[list[str]]
