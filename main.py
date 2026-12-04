from contextlib import asynccontextmanager
from pathlib import Path
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from agentops.database.checkpointer import (
    close_database,
    list_thread_ids,
    setup_checkpointer,
)
from graph.workflow import get_graph

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Important: use the returned saver. A bare `from … import checkpointer`
    # stays stuck on the pre-setup `None` and the graph gets no memory.
    saver = setup_checkpointer()
    app.state.agent_graph = get_graph(checkpointer=saver)
    yield
    close_database()


app = FastAPI(
    title="AgentOps",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str | None = None


class SourceInfo(BaseModel):
    """What the agent used for this turn — shown as badges in the UI."""

    llm: bool = True
    rag: bool = False
    tools: list[str] = Field(default_factory=list)
    rag_titles: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    thread_id: str
    response: str
    sources: SourceInfo = Field(default_factory=SourceInfo)


class ThreadSummary(BaseModel):
    thread_id: str
    latest_checkpoint_id: str | None = None
    preview: str | None = None


class ThreadMessage(BaseModel):
    role: str
    content: str


class ThreadDetail(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]


def _message_role(msg) -> str:
    msg_type = getattr(msg, "type", None) or msg.__class__.__name__
    if msg_type in {"human", "HumanMessage"} or isinstance(msg, HumanMessage):
        return "user"
    if msg_type in {"ai", "AIMessage"} or isinstance(msg, AIMessage):
        return "agent"
    if msg_type in {"tool", "ToolMessage"} or isinstance(msg, ToolMessage):
        return "tool"
    return "other"


def _message_text(msg) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    return str(content)


def _preview_from_messages(messages: list) -> str | None:
    for msg in reversed(messages or []):
        if _message_role(msg) == "user":
            text = _message_text(msg).strip()
            if text:
                return text[:80]
    return None


class IngestRequest(BaseModel):
    """Trigger the graph ingest_node (RAG write path)."""

    # Pass a real path, or "__default_knowledge__" for bundled rag_knowledge.txt
    file_path: str = Field(default="__default_knowledge__")
    title: str | None = None
    thread_id: str | None = None


class IngestResponse(BaseModel):
    thread_id: str
    response: str
    ingest_ids: list[str] = Field(default_factory=list)


def _sources_from_result(result: dict) -> SourceInfo:
    tools = [t for t in (result.get("used_tools") or []) if t]
    # knowledge_search is RAG; keep it in tools list too for transparency
    used_rag = bool(result.get("used_rag")) or ("knowledge_search" in tools)
    return SourceInfo(
        llm=True,
        rag=used_rag,
        tools=tools,
        rag_titles=list(result.get("rag_titles") or []),
    )


@app.post("/agent/chat", response_model=ChatResponse)
def chat(body: ChatRequest) -> ChatResponse:
    thread_id = body.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = app.state.agent_graph.invoke(
            {
                "messages": [HumanMessage(content=body.message)],
                "used_rag": False,
                "used_tools": [],
                "rag_titles": [],
            },
            config=config,
        )
        content = result["messages"][-1].content
        if not isinstance(content, str):
            content = str(content)
        return ChatResponse(
            thread_id=thread_id,
            response=content,
            sources=_sources_from_result(result),
        )
    except Exception as exc:
        return ChatResponse(
            thread_id=thread_id,
            response=f"Error: {exc}",
            sources=SourceInfo(llm=False),
        )


@app.post("/agent/ingest", response_model=IngestResponse)
def ingest(body: IngestRequest) -> IngestResponse:
    """
    Run START → ingest_node → END.

    Example body: {"file_path": "__default_knowledge__", "title": "RAG Knowledge"}
    """
    thread_id = body.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = app.state.agent_graph.invoke(
            {
                "messages": [
                    HumanMessage(content=f"Ingest file: {body.file_path}")
                ],
                "file_path": body.file_path,
                "title": body.title,
            },
            config=config,
        )
        content = result["messages"][-1].content
        if not isinstance(content, str):
            content = str(content)
        return IngestResponse(
            thread_id=thread_id,
            response=content,
            ingest_ids=list(result.get("ingest_ids") or []),
        )
    except Exception as exc:
        return IngestResponse(
            thread_id=thread_id,
            response=f"Error: {exc}",
            ingest_ids=[],
        )


@app.get("/agent/threads", response_model=list[ThreadSummary])
def threads() -> list[ThreadSummary]:
    items: list[ThreadSummary] = []
    for row in list_thread_ids(limit=100):
        tid = row["thread_id"]
        preview = None
        try:
            state = app.state.agent_graph.get_state(
                {"configurable": {"thread_id": tid}}
            )
            preview = _preview_from_messages((state.values or {}).get("messages") or [])
        except Exception:
            preview = None
        items.append(
            ThreadSummary(
                thread_id=tid,
                latest_checkpoint_id=row.get("latest_checkpoint_id"),
                preview=preview,
            )
        )
    return items


@app.get("/agent/threads/{thread_id}", response_model=ThreadDetail)
def get_thread(thread_id: str) -> ThreadDetail:
    try:
        state = app.state.agent_graph.get_state(
            {"configurable": {"thread_id": thread_id}}
        )
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    values = state.values or {}
    messages = values.get("messages") or []
    if not messages and not state.config:
        raise HTTPException(status_code=404, detail="Thread not found")

    out: list[ThreadMessage] = []
    for msg in messages:
        role = _message_role(msg)
        if role in {"user", "agent"}:
            text = _message_text(msg)
            if text:
                out.append(ThreadMessage(role=role, content=text))
    return ThreadDetail(thread_id=thread_id, messages=out)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(_STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")
