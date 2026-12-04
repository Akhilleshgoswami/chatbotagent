"""Postgres checkpointer for LangGraph (used by FastAPI lifespan)."""

from __future__ import annotations

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config.config import load_settings

_pool: ConnectionPool | None = None
checkpointer: PostgresSaver | None = None


def setup_checkpointer() -> PostgresSaver:
    """Open a connection pool, create checkpoint tables, and set the global saver.

    Always use the *return value* (or call get_checkpointer()) when compiling the
    graph. Importing the module-level `checkpointer` name before setup keeps a
    stale `None` binding in the importer.
    """
    global _pool, checkpointer

    if checkpointer is not None:
        return checkpointer

    settings = load_settings()
    _pool = ConnectionPool(
        conninfo=settings.DATABASE_URL,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=True,
    )
    checkpointer = PostgresSaver(_pool)
    checkpointer.setup()
    return checkpointer


def get_checkpointer() -> PostgresSaver:
    """Return the active saver, setting it up if needed."""
    if checkpointer is None:
        return setup_checkpointer()
    return checkpointer


def list_thread_ids(limit: int = 100) -> list[dict]:
    """Return recent thread ids from the checkpoints table (newest first)."""
    if _pool is None:
        setup_checkpointer()
    assert _pool is not None

    with _pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT thread_id, MAX(checkpoint_id) AS latest_checkpoint_id
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY MAX(checkpoint_id) DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall() or []

    return [
        {
            "thread_id": row["thread_id"],
            "latest_checkpoint_id": row["latest_checkpoint_id"],
        }
        for row in rows
    ]


def close_database() -> None:
    """Close the Postgres pool used by the checkpointer."""
    global _pool, checkpointer

    if _pool is not None:
        _pool.close()
        _pool = None
    checkpointer = None
