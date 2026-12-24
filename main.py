#!/usr/bin/env python3
"""Ask a database a question in natural language.

export DEEPSEEK_API_KEY=...
python main.py shop.db "Which five customers spent the most?"
python main.py shop.db                  # ask several questions in a row
python main.py postgresql://user:password@host/shop
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from openai import OpenAIError

from databases import DatabaseError
from sql_agent import CALL_LIMIT_PREFIX, build_agent

with suppress(ImportError):  # not on Windows; gives input() line editing and recall
    import readline  # noqa: F401


class NoAnswer(Exception):
    """The question could not be answered; the message says why."""


def ask(agent: Any, history: list, question: str) -> list:
    """Print the SQL and the answer; return the history including this turn."""
    try:
        messages = agent.invoke({"messages": [*history, HumanMessage(question)]})["messages"]
    except OpenAIError as exc:
        raise NoAnswer(f"DeepSeek request failed: {exc}") from None
    for message in messages[len(history) :]:
        for call in message.tool_calls if isinstance(message, AIMessage) else []:
            if call["name"] == "sql_db_query":
                print(f"[SQL] {call['args'].get('query')}")
    answer = messages[-1].text
    if answer.startswith(CALL_LIMIT_PREFIX):
        raise NoAnswer("No answer: the model reached its call limit (AGENT_MAX_ITERATIONS).")
    print(answer)
    return messages


def chat(agent: Any) -> None:
    """Answer questions until Ctrl-D or Ctrl-C; a failed question is forgotten."""
    history: list = []
    print("Ask a question; follow-ups may refer to earlier answers. Ctrl-D to quit.")
    try:
        while True:
            if question := input("\n> ").strip():
                try:
                    history = ask(agent, history, question)
                except NoAnswer as exc:
                    print(exc)
    except (EOFError, KeyboardInterrupt):
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a database a question")
    parser.add_argument("database", help="SQLite file, or a postgresql:// or mysql:// URL")
    parser.add_argument("question", nargs="?", help="leave out to ask several in a row")
    parser.add_argument("--notes", help="text file explaining columns, units and definitions")
    parser.add_argument("--verbose", action="store_true", help="print every agent step")
    args = parser.parse_args()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("set the DEEPSEEK_API_KEY environment variable")

    try:
        notes = Path(args.notes).read_text("utf-8-sig") if args.notes else ""
    except (OSError, UnicodeDecodeError) as exc:
        parser.error(f"cannot read notes: {exc}")

    try:
        agent = build_agent(args.database, notes, verbose=args.verbose)
    except DatabaseError as exc:
        parser.error(f"cannot open the database: {exc}")
    if args.question is None:
        chat(agent)
        return
    try:
        ask(agent, [], args.question)
    except NoAnswer as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
