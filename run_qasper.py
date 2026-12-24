"""QASPER: QA over NLP research papers, with several annotators per question."""

from __future__ import annotations

import os
from collections import Counter

import config
from runner import Dataset, RowSource, chunk_text, load_jsonl

SCHEMA = """
CREATE TABLE papers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id    TEXT UNIQUE,
    title       TEXT,
    abstract    TEXT
);

CREATE TABLE sections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id      TEXT,
    section_index INTEGER,
    section_name  TEXT,
    content       TEXT
);

CREATE TABLE section_chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id      TEXT,
    section_index INTEGER,
    chunk_index   INTEGER,
    content       TEXT
);
"""


def _gold(answer: dict) -> tuple[str, str]:
    """Return (answer text, answer type) for one annotator; text is "" if unanswerable."""
    if answer["unanswerable"]:
        return "", "unanswerable"
    if answer["yes_no"] is not None:
        return "yes" if answer["yes_no"] else "no", "yes_no"
    if answer["extractive_spans"]:
        return " ".join(answer["extractive_spans"]).strip(), "extractive"
    return answer["free_form_answer"].strip(), "free_form"


def _paper_qas(paper: dict) -> list[dict]:
    pid, title, qas = paper["id"], paper["title"], paper["qas"]
    out = []
    for qid, question, answers in zip(qas["question_id"], qas["question"], qas["answers"]):
        annotations = answers["answer"]
        golds = [(text, kind) for text, kind in map(_gold, annotations) if text]
        if not golds:
            continue
        texts = [text for text, _ in golds]
        evidence = [
            e.strip()
            for a in annotations
            for e in a["evidence"] + a["highlighted_evidence"]
            if e.strip()
        ]
        out.append(
            {
                "doc": pid,
                "question": question,
                "ground_truth": texts,
                "evidence_texts": list(dict.fromkeys(evidence)) or texts,
                "meta": {
                    "paper_id": pid,
                    "question_id": qid,
                    "answer_type": Counter(k for _, k in golds).most_common(1)[0][0],
                },
                "prompt": (
                    f"Using the research paper data stored in the database for "
                    f"paper_id '{pid}' (title: \"{title}\"), "
                    f"answer the following question. "
                    f"Search in the 'papers', 'sections', and 'section_chunks' tables. "
                    f"If the answer cannot be found, reply 'unanswerable'.\n\n"
                    f"Question: {question}"
                ),
            }
        )
    return out


def _load() -> tuple[list[dict], RowSource]:
    papers = {
        p["id"]: p
        for split in ("test", "train", "validation")
        for p in load_jsonl(os.path.join(config.QASPER_PATH, f"{split}.json"))
    }

    def rows(doc):
        for paper in [papers[doc]] if doc else papers.values():
            pid, text = paper["id"], paper["full_text"]
            yield "papers", (pid, paper["title"], paper["abstract"])
            for i, (name, paras) in enumerate(zip(text["section_name"], text["paragraphs"])):
                content = "\n".join(paras)
                yield "sections", (pid, i, name, content)
                for j, chunk in enumerate(chunk_text(content)):
                    yield "section_chunks", (pid, i, j, chunk)

    return [qa for paper in papers.values() for qa in _paper_qas(paper)], rows


DATASET = Dataset("QASPER", SCHEMA, _load, {"answer_type": "answer_type"})
