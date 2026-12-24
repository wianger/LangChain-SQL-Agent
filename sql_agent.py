"""LangChain SQL Agent: two read-only SQLite tools driven by a ReAct tool-calling loop."""

from __future__ import annotations

import sqlite3
import time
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

NO_ROWS = "(no rows)"

# Everything else (writes, ATTACH, PRAGMA, ...) is refused by SQLite itself.
READ_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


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
    return _ChatDeepSeek(model=config.MODEL_NAME, callbacks=callbacks)


def _authorize(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in READ_ACTIONS else sqlite3.SQLITE_DENY


def _run_query(db_path: str, query: str, max_cell: int = config.MAX_CELL_CHARS) -> str:
    """Run one read-only statement; one row per line, cells separated by " | "."""
    deadline = time.monotonic() + config.QUERY_TIMEOUT_SECONDS
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.set_authorizer(_authorize)
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        lines, used = [], 0
        for row in conn.execute(query):
            cells = (str(c) for c in row)
            line = " | ".join(c if len(c) <= max_cell else c[:max_cell] + "..." for c in cells)
            used += len(line)
            if lines and used > config.MAX_RESULT_CHARS:
                lines.append("[Result too long, remaining rows omitted. Narrow the query.]")
                break
            lines.append(line)
        return "\n".join(lines) or NO_ROWS
    except sqlite3.Error as exc:
        if str(exc) == "interrupted":
            exc = f"query exceeded {config.QUERY_TIMEOUT_SECONDS}s"
        raise ToolException(f"Error: {exc}") from None
    finally:
        conn.close()


def _build_tools(db_path: str) -> list[BaseTool]:
    @tool
    def sql_db_schema(tables: list[str] | None = None) -> str:
        """Show the CREATE statement and 3 sample rows of the given tables, or of all."""
        names = _run_query(
            db_path,
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%'",
        )
        parts = []
        for name in tables or names.splitlines():
            literal, identifier = name.replace("'", "''"), name.replace('"', '""')
            ddl = _run_query(
                db_path,
                f"SELECT sql FROM sqlite_master WHERE name = '{literal}'",
                max_cell=config.MAX_RESULT_CHARS,
            )
            sample = _run_query(db_path, f'SELECT * FROM "{identifier}" LIMIT 3', max_cell=100)
            parts.append(f"{ddl}\n-- sample rows:\n{sample}")
            if sum(map(len, parts)) > config.MAX_RESULT_CHARS:
                return f"Too much to show. Call again with only the tables you need:\n{names}"
        return "\n\n".join(parts)

    @tool
    def sql_db_query(query: str) -> str:
        """Run one read-only SQLite SELECT and return the rows.

        Long results are cut, so filter with WHERE and use LIMIT.  If an error
        is returned, fix the query and try again.
        """
        return _run_query(db_path, query)

    tools = [sql_db_schema, sql_db_query]
    for t in tools:
        t.handle_tool_error = True
    return tools


def build_agent(db_path: str, callbacks: list | None = None, verbose: bool = False) -> Any:
    """Return a compiled agent with read-only access to the SQLite file."""
    return create_agent(
        get_llm(callbacks),
        _build_tools(db_path),
        system_prompt=SYSTEM_PROMPT,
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
    # The text ModelCallLimitMiddleware ends the run with.
    return answer, retrieved, answer.startswith("Model call limits exceeded")
