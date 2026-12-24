"""HotpotQA (small): multi-hop QA over Wikipedia articles.

bulk mode searches the 991-article corpus; per-question mode only loads the
ten context paragraphs that ship with each question.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator

import config
from runner import Dataset, Row, RowSource, chunk_text

SCHEMA = """
CREATE TABLE articles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    wiki_id     TEXT,
    title       TEXT,
    url         TEXT,
    content     TEXT
);

CREATE TABLE article_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    wiki_id     TEXT,
    title       TEXT,
    chunk_index INTEGER,
    content     TEXT
);
"""


def _join(sentences: list[str]) -> str:
    return " ".join(s.strip() for s in sentences if s.strip())


def _article_rows(wiki_id: str, title: str, url: str, content: str) -> Iterator[Row]:
    content = re.sub(r"<[^>]+>", "", content)
    yield "articles", (wiki_id, title, url, content)
    for i, chunk in enumerate(chunk_text(content)):
        yield "article_chunks", (wiki_id, title, i, chunk)


def _load() -> tuple[list[dict], RowSource]:
    with open(config.HOTPOTQA_QA_PATH, encoding="utf-8") as f:
        items = json.load(f)

    qas = []
    contexts = {}
    for item in items:
        facts = item["supporting_facts"]
        context = dict(zip(item["context"]["title"], item["context"]["sentences"]))
        contexts[item["id"]] = context
        evidence = [
            context[t][i].strip()
            for t, i in zip(facts["title"], facts["sent_id"])
        ]
        qas.append(
            {
                "doc": item["id"],
                "question": item["question"],
                "ground_truth": [item["answer"]],
                "evidence_texts": evidence,
                "meta": {"id": item["id"], "type": item["type"], "level": item["level"]},
                "prompt": (
                    f"Using the Wikipedia articles stored in the database, "
                    f"answer the following multi-hop question. "
                    f"Search in both 'articles' and 'article_chunks' tables. "
                    f"Give a concise answer. "
                    f"If the answer cannot be found, reply 'unanswerable'.\n\n"
                    f"Question: {item['question']}"
                ),
            }
        )

    def rows(doc):
        if doc:
            for title, sentences in contexts[doc].items():
                yield from _article_rows(doc, title, "", _join(sentences))
            return
        with open(config.HOTPOTQA_ARTICLES_PATH, encoding="utf-8") as f:
            articles = json.load(f)
        for a in articles:
            paragraphs = [_join(sentences) for sentences in a["text"]]
            content = "\n\n".join(p for p in paragraphs if p)
            yield from _article_rows(str(a["id"]), a["title"], a["url"], content)

    return qas, rows


DATASET = Dataset("HotpotQA", SCHEMA, _load, {"type": "type"})
