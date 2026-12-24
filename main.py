#!/usr/bin/env python3
"""Ask a SQLite database a question in natural language.

export DEEPSEEK_API_KEY=...
python main.py shop.db "Which five customers spent the most?"
"""

from __future__ import annotations

import argparse
import os

from langchain_core.messages import AIMessage

from sql_agent import build_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a SQLite database a question")
    parser.add_argument("database", help="path to the SQLite file (opened read-only)")
    parser.add_argument("question")
    parser.add_argument("--verbose", action="store_true", help="print every agent step")
    args = parser.parse_args()
    if not os.path.isfile(args.database):
        parser.error(f"no such file: {args.database}")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("set the DEEPSEEK_API_KEY environment variable")

    agent = build_agent(args.database, verbose=args.verbose)
    messages = agent.invoke({"messages": [("user", args.question)]})["messages"]
    for message in messages:
        for call in message.tool_calls if isinstance(message, AIMessage) else []:
            if call["name"] == "sql_db_query":
                print(f"[SQL] {call['args'].get('query')}")
    print(messages[-1].text)


if __name__ == "__main__":
    main()
