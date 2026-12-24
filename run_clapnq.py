"""CLAPNQ: long-form QA over Wikipedia passages (answerable questions only)."""

from __future__ import annotations

import os

import config
from runner import Dataset, RowSource, chunk_text, load_jsonl

SCHEMA = """
CREATE TABLE passages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    qa_id       TEXT,
    title       TEXT,
    content     TEXT
);

CREATE TABLE passage_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    qa_id       TEXT,
    title       TEXT,
    chunk_index INTEGER,
    content     TEXT
);
"""


def _load() -> tuple[list[dict], RowSource]:
    qas = []
    passages: dict[str, list[dict]] = {}
    for split in ("train", "dev"):
        path = os.path.join(config.CLAPNQ_DATA_DIR, split, f"clapnq_{split}_answerable.jsonl")
        for item in load_jsonl(path):
            answers = [o["answer"].strip() for o in item["output"] if o["answer"].strip()]
            qa_id = str(item["id"])
            passages[qa_id] = item["passages"]
            evidence = [s for o in item["output"] for s in o["selected_sentences"]]
            qas.append(
                {
                    "doc": qa_id,
                    "question": item["input"],
                    "ground_truth": answers,
                    "evidence_texts": evidence or answers,
                    "meta": {"qa_id": qa_id},
                    "prompt": (
                        f"Using the passages stored in the database, "
                        f"answer the following question with a concise, cohesive answer. "
                        f"Search in both 'passages' and 'passage_chunks' tables. "
                        f"If the answer cannot be found, reply 'unanswerable'.\n\n"
                        f"Question: {item['input']}"
                    ),
                }
            )

    def rows(doc):
        for qa_id in [doc] if doc else passages:
            for passage in passages[qa_id]:
                title, content = passage["title"], passage["text"]
                yield "passages", (qa_id, title, content)
                for i, chunk in enumerate(chunk_text(content)):
                    yield "passage_chunks", (qa_id, title, i, chunk)

    return qas, rows


DATASET = Dataset("CLAPNQ", SCHEMA, _load)
