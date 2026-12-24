"""Shared evaluation pipeline: load rows into SQLite, query the agent, score, report."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import config
from metrics import accuracy, aggregate, token_f1, token_recall
from sql_agent import arun_agent, build_agent, get_llm
from token_tracker import TokenTracker
from tqdm import tqdm

logger = logging.getLogger(__name__)

# (table name, values for every column after the autoincrement id)
Row = tuple[str, tuple]
# Rows of one document, or of the whole corpus when called with None.
RowSource = Callable[[str | None], Iterable[Row]]


@dataclass
class Dataset:
    """What a benchmark has to provide; everything else is shared.

    ``load`` returns the QA list and a row source.  Each QA dict holds ``doc``
    (key passed to the row source), ``prompt``, ``question``, ``ground_truth``
    (list of accepted answers), ``evidence_texts`` and ``meta`` (extra fields copied into the report).
    """

    name: str
    schema: str
    load: Callable[[], tuple[list[dict], RowSource]]
    # report suffix -> meta field, e.g. {"type": "question_type"}
    breakdowns: dict[str, str] = field(default_factory=dict)


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chunk_text(content: str, size: int = 800, overlap: int = 100) -> list[str]:
    return [content[i : i + size] for i in range(0, len(content), size - overlap)]


def _insert(conn: sqlite3.Connection, rows: Iterable[Row]) -> None:
    with conn:
        for table, values in rows:
            marks = ",".join("?" * len(values))
            conn.execute(f"INSERT INTO {table} VALUES (NULL,{marks})", values)


def _clear(conn: sqlite3.Connection) -> None:
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    with conn:
        for (table,) in tables:
            conn.execute(f"DELETE FROM {table}")


async def run_experiment(
    dataset: Dataset,
    sample_size: int | None = config.SMALL_SAMPLE_SIZE,
    verbose: bool = False,
    mode: str = "bulk",
) -> dict[str, Any]:
    """Evaluate one dataset.  ``sample_size=None`` runs every question.

    bulk: the whole corpus is loaded once.  per-question: only the document a
    group of questions refers to is in the database while they are answered.
    """
    all_qa, rows = dataset.load()
    if not all_qa:
        raise RuntimeError(f"{dataset.name}: no questions loaded, check the data path")
    size = len(all_qa) if sample_size is None else min(sample_size, len(all_qa))
    sample = random.Random(42).sample(all_qa, size)

    groups: dict[str | None, list[dict]] = defaultdict(list)
    for qa in sample:
        groups[None if mode == "bulk" else qa["doc"]].append(qa)

    os.makedirs(config.DATA_DIR, exist_ok=True)
    db_path = os.path.join(config.DATA_DIR, f"{dataset.name.lower()}.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    conn.executescript(dataset.schema)

    tracker = TokenTracker()
    agent = build_agent(db_path, callbacks=[tracker], verbose=verbose)
    sem = asyncio.Semaphore(config.CONCURRENCY)
    pbar = tqdm(total=size, desc=f"{dataset.name} retrieve")

    async def _answer(qa: dict) -> None:
        async with sem:
            try:
                with tracker.track():
                    qa["result"] = await arun_agent(agent, qa["prompt"])
            except Exception as exc:
                logger.warning("Agent error: %s", exc)
                qa["error"] = str(exc)
        pbar.update(1)

    setup_time = teardown_time = 0.0
    for doc, qas in groups.items():
        t0 = time.time()
        _insert(conn, rows(doc))
        setup_time += time.time() - t0

        await asyncio.gather(*[_answer(qa) for qa in qas])

        t0 = time.time()
        _clear(conn)
        teardown_time += time.time() - t0
    pbar.close()
    conn.close()

    answered = [qa for qa in sample if "result" in qa]
    if not answered:
        raise RuntimeError(f"{dataset.name}: every question failed: {sample[0]['error']}")

    judge = get_llm()
    judge_errors = 0
    per_item = []
    for qa in tqdm(answered, desc=f"{dataset.name} judge"):
        prediction, retrieved, hit_limit = qa["result"]
        question, gold, evidence = qa["question"], qa["ground_truth"], qa["evidence_texts"]
        try:
            verdict = accuracy(judge, question, prediction, gold, dataset.name)
        except Exception as exc:
            logger.warning("Judge error: %s", exc)
            verdict = None
            judge_errors += 1
        per_item.append(
            {
                **qa["meta"],
                "question": question,
                "ground_truth": gold,
                "evidence_texts": evidence,
                "prediction": prediction,
                "hit_call_limit": hit_limit,
                "retrieved_texts": retrieved,
                "f1": token_f1(prediction, gold),
                "recall": token_recall(evidence, retrieved),
                "accuracy": verdict,
            }
        )

    report = {
        "dataset": dataset.name,
        "mode": mode,
        "concurrency": config.CONCURRENCY,
        "num_qa_total": len(all_qa),
        "num_retrieve": size,
        "num_doc_groups": len(groups),
        # Agent errors are left out of every average, judge errors only out of
        # accuracy.  Hitting the call limit is a wrong answer and is scored.
        "failures": {
            "agent_error": size - len(answered),
            "judge_error": judge_errors,
            "call_limit": sum(i["hit_call_limit"] for i in per_item),
        },
        "setup_time": setup_time,
        "teardown_time": teardown_time,
        "qa_metrics": aggregate(per_item),
        "retrieve_metrics": tracker.summary(),
    }
    for suffix, key in dataset.breakdowns.items():
        buckets = defaultdict(list)
        for item in per_item:
            buckets[item[key]].append(item)
        report[f"qa_metrics_by_{suffix}"] = {
            k: aggregate(buckets[k]) for k in sorted(buckets)
        }
    report["per_item"] = per_item
    report["agent_errors"] = [
        {**qa["meta"], "question": qa["question"], "error": qa["error"]}
        for qa in sample
        if "error" in qa
    ]
    return report


def print_report(r: dict) -> None:
    def scores(m: dict) -> str:
        return "  ".join(
            f"{k.capitalize()}={'n/a' if v is None else format(v, '.4f')}"
            for k, v in m.items()
        )

    m = r["retrieve_metrics"]
    print("\n" + "-" * 60)
    print(f"  {r['dataset']}  (mode={r['mode']}, n={r['num_retrieve']}/{r['num_qa_total']})")
    print("-" * 60)
    print(f"  {scores(r['qa_metrics'])}")
    for key, buckets in r.items():
        if key.startswith("qa_metrics_by_"):
            for name, metrics in buckets.items():
                print(f"  [{name}]  {scores(metrics)}")
    print(
        f"  Retrieve: avg_time={m['avg_time']:.2f}s  "
        f"avg_tokens={m['avg_tokens']:.0f}  total_tokens={m['total_tokens']}  "
        f"cached={m['total_cached_tokens']}"
    )
    failures = r["failures"]
    print(
        f"  Failures: agent_error={failures['agent_error']} (not scored)  "
        f"judge_error={failures['judge_error']} (not in Accuracy)  "
        f"call_limit={failures['call_limit']} (scored)"
    )
    print(f"  Setup: {r['setup_time']:.2f}s  Teardown: {r['teardown_time']:.2f}s")
