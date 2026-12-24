"""LangChain SQL Agent: two read-only database tools driven by a ReAct tool-calling loop."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, dynamic_prompt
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

# %z is there because SQLite's date('now') and many stored times are in UTC.
TODAY = (
    "\n\nToday is %A %Y-%m-%d in the user's time zone (UTC%z). Work out 'today', 'last month' "
    "and the like from this date, not from the clock of the database."
)

NO_ROWS = "(no rows)"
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


def get_llm() -> ChatDeepSeek:
    return _ChatDeepSeek(model=config.MODEL_NAME, timeout=config.REQUEST_TIMEOUT_SECONDS)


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
    def names(known: dict[str, str]) -> str:
        text = "\n".join(known)
        if len(text) <= config.MAX_RESULT_CHARS:
            return text
        text = text[: config.MAX_RESULT_CHARS]
        return f"{text}\n{CUT_NOTICE} Search {database.catalog} for more table names."

    @tool
    def sql_db_schema(tables: list[str] | None = None) -> str:
        """Show the definition and 3 sample rows of the given tables, or of all."""
        with _connect(database) as conn:
            known = database.tables(conn)
            text = ""
            for name in tables or known:
                if name not in known:
                    raise ToolException(f"Error: no table {name!r}. Tables:\n{names(known)}")
                try:
                    text += database.describe(conn, name, known[name]) + "\n-- sample rows:\n"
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
                    return (
                        "Too much to show. Call again with only the tables you need:\n"
                        + names(known)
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


def _now() -> datetime:
    return datetime.now().astimezone()


def build_agent(database: str, notes: str = "") -> Any:
    """Return a compiled agent with read-only access to the database.

    Running it raises ModelCallLimitExceededError after AGENT_MAX_ITERATIONS calls.

    database: a SQLite file, or a postgresql:// or mysql:// URL.
    notes: what the schema does not say, e.g. column meanings, units, definitions.
    """
    prompt = SYSTEM_PROMPT
    if notes.strip():
        prompt += f"{NOTES_INTRO}{notes.strip()}"

    @dynamic_prompt  # not fixed here: an agent may run for days
    def prompt_with_date(_: Any) -> str:
        return prompt + _now().strftime(TODAY)

    return create_agent(
        get_llm(),
        _build_tools(open_database(database)),
        middleware=[
            prompt_with_date,
            ModelCallLimitMiddleware(
                run_limit=config.AGENT_MAX_ITERATIONS, exit_behavior="error"
            ),
        ],
    )
