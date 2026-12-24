#!/usr/bin/env python3
"""Ask a SQLite database a question in natural language.

export DEEPSEEK_API_KEY=...
python main.py shop.db "Which five customers spent the most?"
"""

from __future__ import annotations

import argparse
import os
import sys

from langchain_core.messages import AIMessage
from openai import OpenAIError

from sql_agent import CALL_LIMIT_PREFIX, build_agent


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
    try:
        messages = agent.invoke({"messages": [("user", args.question)]})["messages"]
    except OpenAIError as exc:
        sys.exit(f"DeepSeek request failed: {exc}")
    for message in messages:
        for call in message.tool_calls if isinstance(message, AIMessage) else []:
            if call["name"] == "sql_db_query":
                print(f"[SQL] {call['args'].get('query')}")
    answer = messages[-1].text
    if answer.startswith(CALL_LIMIT_PREFIX):
        sys.exit("No answer: the model reached its call limit (AGENT_MAX_ITERATIONS).")
    print(answer)


if __name__ == "__main__":
    main()
