"""LoCoMo: QA over long multi-session conversations."""

from __future__ import annotations

import json
from collections.abc import Iterator

import config
from runner import Dataset, Row, RowSource

SCHEMA = """
CREATE TABLE conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id   TEXT,
    session_id  INTEGER,
    session_date TEXT,
    turn_number INTEGER,
    dia_id      TEXT,
    speaker     TEXT,
    text        TEXT
);

CREATE TABLE session_summaries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id   TEXT,
    session_id  INTEGER,
    summary     TEXT
);

CREATE TABLE observations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id   TEXT,
    session_id  INTEGER,
    speaker     TEXT,
    observation TEXT,
    dia_id      TEXT
);
"""


def _sessions(entry: dict) -> Iterator[tuple[int, list[dict]]]:
    for i in range(1, 100):
        turns = entry["conversation"].get(f"session_{i}")
        if isinstance(turns, list):
            yield i, turns


def _entry_rows(entry: dict) -> Iterator[Row]:
    sid = entry["sample_id"]
    for i, turns in _sessions(entry):
        date = entry["conversation"][f"session_{i}_date_time"]
        for n, turn in enumerate(turns, 1):
            row = (sid, i, date, n, turn["dia_id"], turn["speaker"], turn["text"])
            yield "conversations", row
    for i in range(1, 100):
        summary = entry["session_summary"].get(f"session_{i}_summary")
        if summary is not None:
            yield "session_summaries", (sid, i, summary)
        observations = entry["observation"].get(f"session_{i}_observation", {})
        for speaker, items in observations.items():
            for text, ref in items:
                ref = ", ".join(map(str, ref)) if isinstance(ref, list) else str(ref)
                yield "observations", (sid, i, speaker, str(text), ref)


def _load() -> tuple[list[dict], RowSource]:
    with open(config.LOCOMO_DATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    qas = []
    for entry in data:
        sid, conv = entry["sample_id"], entry["conversation"]
        dialogue = {t["dia_id"]: t["text"] for _, turns in _sessions(entry) for t in turns}
        for qa in entry["qa"]:
            if qa["category"] == 5:  # adversarial: no gold answer
                continue
            answer = str(qa["answer"])
            evidence = [dialogue[r] for r in qa["evidence"] if r in dialogue]
            qas.append(
                {
                    "doc": sid,
                    "question": qa["question"],
                    "ground_truth": [answer],
                    "evidence_texts": evidence or [answer],
                    "meta": {"category": config.LOCOMO_CATEGORIES[qa["category"]]},
                    "prompt": (
                        f"Based on conversations with sample_id '{sid}' "
                        f"between {conv['speaker_a']} and {conv['speaker_b']}, "
                        f"answer the following question. If the answer cannot be found, "
                        f"reply 'unanswerable'.\n\nQuestion: {qa['question']}"
                    ),
                }
            )

    def rows(doc):
        for entry in data:
            if doc in (None, entry["sample_id"]):
                yield from _entry_rows(entry)

    return qas, rows


DATASET = Dataset("LoCoMo", SCHEMA, _load, {"category": "category"})
