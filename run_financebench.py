"""FinanceBench: QA over SEC filings (PDF)."""

from __future__ import annotations

import os

from pypdf import PdfReader
from tqdm import tqdm

import config
from runner import Dataset, RowSource, chunk_text, load_jsonl

SCHEMA = """
CREATE TABLE documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_name    TEXT UNIQUE,
    company     TEXT,
    gics_sector TEXT,
    doc_type    TEXT,
    doc_period  INTEGER,
    num_pages   INTEGER,
    content     TEXT
);

CREATE TABLE document_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_name    TEXT,
    chunk_index INTEGER,
    page_num    INTEGER,
    content     TEXT
);
"""


def _pdf_text(doc_name: str) -> str:
    reader = PdfReader(os.path.join(config.FINANCEBENCH_PDF_DIR, f"{doc_name}.pdf"))
    return "".join((page.extract_text() or "") + "\n" for page in reader.pages)


def _load() -> tuple[list[dict], RowSource]:
    qas = []
    for item in load_jsonl(config.FINANCEBENCH_QA_PATH):
        qas.append(
            {
                "doc": item["doc_name"],
                "question": item["question"],
                "ground_truth": [item["answer"]],
                "evidence_texts": [e["evidence_text"] for e in item["evidence"]],
                "meta": {
                    "financebench_id": item["financebench_id"],
                    "doc_name": item["doc_name"],
                    "company": item["company"],
                    "question_type": item["question_type"],
                    "question_reasoning": item["question_reasoning"] or "unknown",
                },
                "prompt": (
                    f"Using the financial document data for '{item['doc_name']}' "
                    f"(company: {item['company']}) stored in the database, "
                    f"answer the following question. "
                    f"Search in both 'documents' and 'document_chunks' tables. "
                    f"If the answer cannot be found, reply 'unanswerable'.\n\n"
                    f"Question: {item['question']}"
                ),
            }
        )

    info = {d["doc_name"]: d for d in load_jsonl(config.FINANCEBENCH_DOC_INFO_PATH)}

    def rows(doc):
        names = [doc] if doc else sorted({qa["doc"] for qa in qas})
        for name in tqdm(names, desc="loading PDFs"):
            content = _pdf_text(name)
            m = info[name]
            fields = [m[k] for k in ("company", "gics_sector", "doc_type", "doc_period")]
            yield "documents", (name, *fields, 0, content)
            for i, chunk in enumerate(chunk_text(content, size=1000, overlap=150)):
                yield "document_chunks", (name, i, 0, chunk)

    return qas, rows


DATASET = Dataset(
    "FinanceBench",
    SCHEMA,
    _load,
    {"type": "question_type", "reasoning": "question_reasoning"},
)
