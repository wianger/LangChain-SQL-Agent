"""SyllabusQA: QA over university course syllabi."""

from __future__ import annotations

import csv
import json
import os

import config
from runner import Dataset, RowSource, chunk_text

SCHEMA = """
CREATE TABLE syllabi (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    syllabus_name   TEXT,
    course          TEXT,
    major           TEXT,
    area            TEXT,
    university      TEXT,
    num_pages       INTEGER,
    content         TEXT
);

CREATE TABLE syllabus_chunks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    syllabus_name   TEXT,
    chunk_index     INTEGER,
    content         TEXT
);
"""


def _evidence(item: dict) -> list[str]:
    values = [
        item.get(f"{kind}_{i}")
        for kind in ("answer_span", "reasoning_step")
        for i in range(1, 6)
    ]
    return [str(v).strip() for v in values if v]


def _load() -> tuple[list[dict], RowSource]:
    qas = []
    for split in ("test", "train", "val"):
        path = os.path.join(config.SYLLABUSQA_TEST_PATH, f"{split}.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            if item["question_type"].lower() == "no answer":
                continue
            name = item["syllabus_name"]
            qas.append(
                {
                    "doc": name,
                    "question": item["question"],
                    "ground_truth": [item["answer"]],
                    "evidence_texts": _evidence(item),
                    "meta": {"syllabus": name, "question_type": item["question_type"]},
                    "prompt": (
                        f"Using the syllabus data for '{name}' stored in the database, "
                        f"answer the following question. "
                        f"Search in both 'syllabi' and 'syllabus_chunks' tables. "
                        f"If the answer cannot be found, reply 'No/insufficient information'.\n\n"
                        f"Question: {item['question']}"
                    ),
                }
            )

    with open(config.SYLLABI_META_PATH, encoding="utf-8") as f:
        meta = {row["name"]: row for row in csv.DictReader(f)}

    def rows(doc):
        for name in [doc] if doc else sorted({qa["doc"] for qa in qas}):
            path = os.path.join(config.SYLLABI_TEXT_DIR, f"{name}.txt")
            with open(path, encoding="mac_roman") as f:
                content = f.read()
            m = meta[name]
            info = [m[k] for k in ("course", "major", "area", "university")]
            yield "syllabi", (name, *info, int(m["num_pages"]), content)
            for i, chunk in enumerate(chunk_text(content)):
                yield "syllabus_chunks", (name, i, chunk)

    return qas, rows


DATASET = Dataset("SyllabusQA", SCHEMA, _load, {"type": "question_type"})
