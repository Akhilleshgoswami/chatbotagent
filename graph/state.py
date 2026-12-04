from typing import Annotated, NotRequired
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    file_path: NotRequired[str | None]
    title: NotRequired[str | None]
    ingest_ids: NotRequired[list[str]]
