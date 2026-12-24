"""LangChain SQL Agent: two read-only SQLite tools driven by a ReAct tool-calling loop."""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, ToolException, tool
from langchain_deepseek import ChatDeepSeek

import config

SYSTEM_PROMPT = (
    "You are a precise SQL database assistant. "
    "Use the provided tools to explore the database schema and run queries. "
    "ALWAYS use the tools to get real data — never fabricate results. "
    "If the answer cannot be determined from the database, say 'No/insufficient information'."
)

NOTES_INTRO = (
    "\n\nThe owner of the database wrote the notes below. Follow their definitions, "
    "units and code values when you write SQL and when you answer.\n\n"
)

NO_ROWS = "(no rows)"
# The text ModelCallLimitMiddleware ends the run with.
CALL_LIMIT_PREFIX = "Model call limits exceeded"
CUT_NOTICE = "[Cut here because the result is too long.]"

# Everything else (writes, ATTACH, other PRAGMAs, ...) is refused by SQLite itself.
READ_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
# data_version is used internally by full-text search tables.
READ_PRAGMAS = {"data_version", "table_info", "table_list"}


class _ChatDeepSeek(ChatDeepSeek):
    """Sends reasoning_content back, which ChatDeepSeek drops.

    DeepSeek answers 400 if a thinking-mode request with tools lacks the
    reasoning of earlier assistant turns.
    """

    def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        for sent, message in zip(payload["messages"], messages, strict=True):
            if reasoning := message.additional_kwargs.get("reasoning_content"):
                sent["reasoning_content"] = reasoning
        return payload


def get_llm(callbacks: list | None = None) -> ChatDeepSeek:
    return _ChatDeepSeek(
        model=config.MODEL_NAME, timeout=config.REQUEST_TIMEOUT_SECONDS, callbacks=callbacks
    )


def _authorize(action: int, arg: str | None, *_: Any) -> int:
    allowed = action in READ_ACTIONS or (
        action == sqlite3.SQLITE_PRAGMA and arg in READ_PRAGMAS
    )
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


@contextmanager
def _connect(db_path: str):
    """A connection that can only read, for a limited time; errors go to the model."""
    deadline = time.monotonic() + config.QUERY_TIMEOUT_SECONDS
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.text_factory = lambda raw: raw.decode(errors="replace")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, config.MAX_VALUE_BYTES)
        conn.set_authorizer(_authorize)
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        yield conn
    except sqlite3.Error as exc:
        if str(exc) == "interrupted":
            exc = f"query exceeded {config.QUERY_TIMEOUT_SECONDS}s"
        raise ToolException(f"Error: {exc}") from None
    finally:
        conn.close()


def _format(cursor: sqlite3.Cursor, max_cell: int) -> str:
    """Column names, then one row per line; cells separated by " | "."""
    lines = [" | ".join(column[0] for column in cursor.description or ())]
    used = len(lines[0])
    for row in cursor:
        cells = map(str, row)
        lines.append(
            " | ".join(c if len(c) <= max_cell else c[:max_cell] + "..." for c in cells)
        )
        used += len(lines[-1]) + 1
        if used > config.MAX_RESULT_CHARS:
            text = "\n".join(lines)[: config.MAX_RESULT_CHARS]
            return f"{text}\n{CUT_NOTICE} Narrow the query."
    return "\n".join(lines) if len(lines) > 1 else NO_ROWS


def _build_tools(db_path: str) -> list[BaseTool]:
    @tool
    def sql_db_schema(tables: list[str] | None = None) -> str:
        """Show the CREATE statement and 3 sample rows of the given tables, or of all."""
        with _connect(db_path) as conn:
            ddl = dict(
                conn.execute(
                    "SELECT name, m.sql FROM sqlite_master m JOIN pragma_table_list USING (name) "
                    "WHERE pragma_table_list.type != 'shadow' AND name NOT LIKE 'sqlite_%'"
                )
            )
            parts = []
            for name in tables or ddl:
                if name not in ddl:
                    raise ToolException(f"Error: no table {name!r}. Tables: {list(ddl)}")
                identifier = name.replace('"', '""')
                try:
                    rows = conn.execute(f'SELECT * FROM "{identifier}" LIMIT 3')
                    sample = _format(rows, 100)
                except sqlite3.Error as exc:  # e.g. a view on a dropped table
                    sample = f"Error: {exc}"
                parts.append(f"{ddl[name]}\n-- sample rows:\n{sample}")
        text = "\n\n".join(parts) or "The database has no tables."
        if len(text) <= config.MAX_RESULT_CHARS:
            return text
        if tables:
            return f"{text[: config.MAX_RESULT_CHARS]}\n{CUT_NOTICE} Ask for fewer tables."
        return "Too much to show. Call again with only the tables you need:\n" + "\n".join(ddl)

    @tool
    def sql_db_query(query: str) -> str:
        """Run one read-only SQLite SELECT; the first line holds the column names.

        Long results are cut, so filter with WHERE and use LIMIT.  If an error
        is returned, fix the query and try again.
        """
        with _connect(db_path) as conn:
            return _format(conn.execute(query), config.MAX_CELL_CHARS)

    tools = [sql_db_schema, sql_db_query]
    for t in tools:
        t.handle_tool_error = True
    return tools


def build_agent(
    db_path: str, notes: str = "", callbacks: list | None = None, verbose: bool = False
) -> Any:
    """Return a compiled agent with read-only access to the SQLite file.

    notes: what the schema does not say, e.g. column meanings, units, definitions.
    """
    prompt = SYSTEM_PROMPT
    if notes.strip():
        prompt += f"{NOTES_INTRO}{notes.strip()}"
    return create_agent(
        get_llm(callbacks),
        _build_tools(db_path),
        system_prompt=prompt,
        middleware=[ModelCallLimitMiddleware(run_limit=config.AGENT_MAX_ITERATIONS)],
        debug=verbose,
    )


async def arun_agent(agent: Any, question: str) -> tuple[str, list[str], bool]:
    """Return (answer, successful sql_db_query results, whether the call limit was hit)."""
    messages = (await agent.ainvoke({"messages": [("user", question)]}))["messages"]
    retrieved = [
        m.text
        for m in messages
        if isinstance(m, ToolMessage)
        and m.name == "sql_db_query"
        and m.status == "success"
        and m.text != NO_ROWS
    ]
    answer = messages[-1].text
    return answer, retrieved, answer.startswith(CALL_LIMIT_PREFIX)
