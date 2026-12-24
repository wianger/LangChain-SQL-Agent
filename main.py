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

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.messages import HumanMessage
from openai import OpenAIError

from databases import DatabaseError
from sql_agent import build_agent

with suppress(ImportError):  # not on Windows; gives input() line editing and recall
    import readline  # noqa: F401


FAILURES = (OpenAIError, ModelCallLimitExceededError)


def ask(agent: Any, history: list, question: str) -> list:
    """Print each SQL query as it is sent, then the answer; return the longer history."""
    messages = [*history, HumanMessage(question)]
    for state in agent.stream({"messages": messages}, stream_mode="values"):
        for message in state["messages"][len(messages) :]:
            for call in getattr(message, "tool_calls", []):
                if call["name"] == "sql_db_query":
                    print(f"[SQL] {call['args'].get('query')}", flush=True)
        messages = state["messages"]
    print(messages[-1].text)
    return messages


def chat(agent: Any) -> None:
    """Answer questions until Ctrl-D; a question that fails or is stopped is forgotten."""
    history: list = []
    print("Ask a question; follow-ups may refer to earlier answers.")
    print("Ctrl-C stops an answer, Ctrl-D quits.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        try:
            if question:
                history = ask(agent, history, question)
        except FAILURES as exc:
            print(f"No answer: {exc}")
        except KeyboardInterrupt:
            print("\nStopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a database a question")
    parser.add_argument("database", help="SQLite file, or a postgresql:// or mysql:// URL")
    parser.add_argument("question", nargs="?", help="leave out to ask several in a row")
    parser.add_argument("--notes", help="text file explaining columns, units and definitions")
    args = parser.parse_args()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("set the DEEPSEEK_API_KEY environment variable")

    try:
        notes = Path(args.notes).read_text("utf-8-sig") if args.notes else ""
    except (OSError, UnicodeDecodeError) as exc:
        parser.error(f"cannot read notes: {exc}")

    try:
        agent = build_agent(args.database, notes)
    except DatabaseError as exc:
        parser.error(f"cannot open the database: {exc}")
    if args.question is None:
        chat(agent)
        return
    try:
        ask(agent, [], args.question)
    except FAILURES as exc:
        sys.exit(f"No answer: {exc}")
    except KeyboardInterrupt:
        sys.exit("\nStopped.")


if __name__ == "__main__":
    main()
