#!/usr/bin/env python3
"""Evaluate the SQL the agent writes, on BIRD Mini-Dev (README: how to get the data).

python evaluate_sql.py                   # 10 questions
python evaluate_sql.py --no-evidence     # the same questions without the hints
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from datetime import datetime

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.callbacks import get_usage_metadata_callback

import config
from databases import Database, DatabaseError, open_database
from sql_agent import build_agent

PROMPT = (
    "{question}\n\n"
    "End your answer with the one SQLite query that answers the question, in a ```sql "
    "block. It must return exactly the columns asked for, and nothing else."
)


def final_sql(answer: str) -> str:
    blocks = re.findall(r"```sql\s*\n(.*?)```", answer, re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else ""


def rows(database: Database, sql: str) -> set[tuple]:
    with database.connect() as conn, database.execute(conn, sql) as cursor:
        return set(cursor)


def score(db_path: str, sql: str, gold: str) -> tuple[bool, str]:
    """BIRD's execution accuracy: both queries return the same set of rows."""
    database = open_database(db_path)
    expected = rows(database, gold)
    if not sql:
        return False, "no SQL in the answer"
    try:
        return rows(database, sql) == expected, ""
    except DatabaseError as exc:
        return False, str(exc)


async def run(sample_size: int, evidence: bool = True) -> dict:
    with open(os.path.join(config.BIRD_DIR, "mini_dev_sqlite.jsonl"), encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    sample = random.Random(42).sample(questions, min(sample_size, len(questions)))
    sem = asyncio.Semaphore(config.CONCURRENCY)

    async def answer(q: dict) -> dict:
        db_path = os.path.join(config.BIRD_DIR, "databases", f"{q['db_id']}.sqlite")
        agent = build_agent(db_path, q["evidence"] if evidence else "")
        async with sem:
            start = time.monotonic()
            try:
                with get_usage_metadata_callback() as usage:
                    state = await agent.ainvoke({"messages": [("user", PROMPT.format(**q))]})
                text = state["messages"][-1].text
            except ModelCallLimitExceededError:
                text = ""  # a wrong answer
            except Exception as exc:
                return {**q, "not_scored": f"agent: {exc}"}
            seconds = time.monotonic() - start
        sql = final_sql(text)
        try:
            correct, error = await asyncio.to_thread(score, db_path, sql, q["SQL"])
        except DatabaseError as exc:
            return {**q, "not_scored": f"reference SQL: {exc}"}
        return {
            **q,
            "answer": text,
            "predicted_sql": sql,
            "correct": correct,
            "error": error,
            "seconds": seconds,
            "usage": usage.usage_metadata,
        }

    items = await asyncio.gather(*map(answer, sample))
    scored = [i for i in items if "correct" in i]
    if not scored:
        raise RuntimeError(f"no question could be scored: {items[0]['not_scored']}")
    return {
        "evidence": evidence,
        "execution_accuracy": sum(i["correct"] for i in scored) / len(scored),
        "correct": sum(i["correct"] for i in scored),
        "scored": len(scored),
        "not_scored": len(items) - len(scored),
        "avg_seconds": sum(i["seconds"] for i in scored) / len(scored),
        "total_tokens": sum(u["total_tokens"] for i in scored for u in i["usage"].values()),
        "per_item": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent's SQL on BIRD Mini-Dev")
    parser.add_argument("--sample-size", type=int, default=10, help="default: %(default)s")
    parser.add_argument(
        "--no-evidence", action="store_true", help="do not pass BIRD's hints as notes"
    )
    args = parser.parse_args()

    report = asyncio.run(run(args.sample_size, not args.no_evidence))
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, f"bird_{datetime.now():%Y%m%d_%H%M%S_%f}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[saved] {path}")
    print(
        f"evidence={report['evidence']}  "
        f"EX={report['execution_accuracy']:.1%} ({report['correct']}/{report['scored']})  "
        f"not_scored={report['not_scored']}  "
        f"avg_seconds={report['avg_seconds']:.1f}  total_tokens={report['total_tokens']}"
    )


if __name__ == "__main__":
    main()
