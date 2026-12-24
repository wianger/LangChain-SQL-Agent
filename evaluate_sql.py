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
from datetime import datetime

import config
from databases import Database, DatabaseError, open_database
from sql_agent import build_agent
from token_tracker import TokenTracker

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
    tracker = TokenTracker()
    sem = asyncio.Semaphore(config.CONCURRENCY)

    async def answer(q: dict) -> dict:
        db_path = os.path.join(config.BIRD_DIR, "databases", f"{q['db_id']}.sqlite")
        agent = build_agent(db_path, q["evidence"] if evidence else "", callbacks=[tracker])
        async with sem:
            try:
                with tracker.track():
                    state = await agent.ainvoke({"messages": [("user", PROMPT.format(**q))]})
            except Exception as exc:
                return {**q, "agent_error": str(exc)}
        text = state["messages"][-1].text
        sql = final_sql(text)
        correct, error = await asyncio.to_thread(score, db_path, sql, q["SQL"])
        return {**q, "answer": text, "predicted_sql": sql, "correct": correct, "error": error}

    items = await asyncio.gather(*map(answer, sample))
    scored = [i for i in items if "correct" in i]
    if not scored:
        raise RuntimeError(f"every question failed: {items[0]['agent_error']}")
    return {
        "evidence": evidence,
        "execution_accuracy": sum(i["correct"] for i in scored) / len(scored),
        "correct": sum(i["correct"] for i in scored),
        "scored": len(scored),
        "agent_errors": len(items) - len(scored),
        "cost": tracker.summary(),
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
    cost = report["cost"]
    print(f"[saved] {path}")
    print(
        f"evidence={report['evidence']}  "
        f"EX={report['execution_accuracy']:.1%} ({report['correct']}/{report['scored']})  "
        f"agent_errors={report['agent_errors']} (not scored)  "
        f"avg_time={cost['avg_time']:.1f}s  avg_tokens={cost['avg_tokens']:.0f}  "
        f"total_tokens={cost['total_tokens']}"
    )


if __name__ == "__main__":
    main()
