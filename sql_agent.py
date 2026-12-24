"""LangChain SQL Agent: two read-only database tools driven by a ReAct tool-calling loop."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.tools import BaseTool, ToolException, tool
from langchain_deepseek import ChatDeepSeek

import config
from databases import Database, DatabaseError, open_database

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


@contextmanager
def _connect(database: Database):
    """A read-only connection whose errors go to the model."""
    try:
        with database.connect() as conn:
            yield conn
    except DatabaseError as exc:
        raise ToolException(f"Error: {exc}") from None


def _format(cursor: Any, max_cell: int) -> str:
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


def _build_tools(database: Database) -> list[BaseTool]:
    @tool
    def sql_db_schema(tables: list[str] | None = None) -> str:
        """Show the definition and 3 sample rows of the given tables, or of all."""
        with _connect(database) as conn:
            known = database.tables(conn)
            text = ""
            for name in tables or known:
                if name not in known:
                    raise ToolException(f"Error: no table {name!r}. Tables: {list(known)}")
                try:
                    text += database.describe(conn, name) + "\n-- sample rows:\n"
                    with database.execute(
                        conn, f"SELECT * FROM {known[name]} LIMIT 3"
                    ) as rows:
                        text += _format(rows, 100) + "\n\n"
                except DatabaseError as exc:  # e.g. a view on a dropped table
                    text += f"Error: {exc}\n\n"
                if len(text) > config.MAX_RESULT_CHARS:
                    if tables:
                        text = text[: config.MAX_RESULT_CHARS]
                        return f"{text}\n{CUT_NOTICE} Ask for fewer tables."
                    names = "\n".join(known)
                    return (
                        f"Too much to show. Call again with only the tables you need:\n{names}"
                    )
        return text.strip() or "The database has no tables."

    @tool(
        description=f"""Run one read-only {database.dialect} SELECT; the first line holds the column names.

Long results are cut, so filter with WHERE and use LIMIT.  If an error
is returned, fix the query and try again."""
    )
    def sql_db_query(query: str) -> str:
        with _connect(database) as conn, database.execute(conn, query) as cursor:
            return _format(cursor, config.MAX_CELL_CHARS)

    tools = [sql_db_schema, sql_db_query]
    for t in tools:
        t.handle_tool_error = True
    return tools


def build_agent(
    database: str, notes: str = "", callbacks: list | None = None, verbose: bool = False
) -> Any:
    """Return a compiled agent with read-only access to the database.

    database: a SQLite file, or a postgresql:// or mysql:// URL.
    notes: what the schema does not say, e.g. column meanings, units, definitions.
    """
    prompt = SYSTEM_PROMPT
    if notes.strip():
        prompt += f"{NOTES_INTRO}{notes.strip()}"
    return create_agent(
        get_llm(callbacks),
        _build_tools(open_database(database)),
        system_prompt=prompt,
        middleware=[ModelCallLimitMiddleware(run_limit=config.AGENT_MAX_ITERATIONS)],
        debug=verbose,
    )
