"""Evaluation metrics for QA: token-level F1, evidence recall, LLM-judge accuracy."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage


def _get_tokens(text: str) -> list[str]:
    """标准化后分词：转小写、去标点、去冠词"""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the|and)\b", " ", text).split()


# ── F1 ───────────────────────────────────────────────────────────────────────
def token_f1(prediction: str, golds: list[str]) -> float:
    """Token-level F1, the best over all gold answers."""

    def f1(gold: str) -> float:
        pred, truth = _get_tokens(prediction), _get_tokens(gold)
        same = (Counter(pred) & Counter(truth)).total()
        return 2 * same / (len(pred) + len(truth)) if same else 0.0

    return max(map(f1, golds))


# ── Recall ───────────────────────────────────────────────────────────────────
def token_recall(evidences: list[str], retrieved_texts: list[str]) -> float:
    """Fraction of *evidences* found in the raw SQL results; 0 if nothing was retrieved.

    An evidence counts if one single result contains it, or, when it has at least
    4 distinct tokens, contains 80% of them.
    """
    results = [(text, set(_get_tokens(text))) for text in retrieved_texts]

    def hit(evidence: str) -> bool:
        tokens = set(_get_tokens(evidence))
        return any(
            evidence in text
            or (len(tokens) >= 4 and len(tokens & found) / len(tokens) >= 0.8)
            for text, found in results
        )

    return sum(map(hit, evidences)) / len(evidences)


# ── Accuracy (LLM-as-judge) ──────────────────────────────────────────────────
def llm_grader(
    llm,
    question: str,
    gold_answer: str,
    response: str,
    dataset_name: str,
) -> dict:
    """Use an LLM judge to score a generated answer against a gold answer.

    Returns ``{"score": int, "reasoning": raw judge output}``; raises if the call fails or
    the output holds no score.
    LoCoMo → score 0 or 4;  Generic → score 0-4.
    """
    is_locomo = dataset_name.lower() == "locomo"
    if is_locomo:
        system_prompt = (
            "You are an expert grader that determines if answers to questions "
            "match a gold standard answer"
        )
        accuracy_prompt = f"""
Your task is to label an answer to a question by assigning a score of 4 or 0. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer

which you will score as 4 or 0.
The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as correct.
For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as correct. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it correct if it's the same date.

Scoring rule:
- Output score 4 if the generated answer should be considered CORRECT.
- Output score 0 if the generated answer should be considered WRONG.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {response}

First, provide a short (one sentence) explanation of your reasoning.
Respond with JSON only: {{"score": 4 or 0, "reasoning": "your explanation"}}
"""
    else:
        system_prompt = (
            "You are an expert evaluator scoring how well an AI-generated "
            "answer matches a gold standard (ground truth)."
        )
        accuracy_prompt = f"""
Please score the Generated Answer against the Gold Answer on a scale of 0 to 4.

[Evaluation Rubric]
- Score 4 (Perfect): Completely and accurately captures the core meaning and facts of the gold answer.
- Score 3 (Good): Captures the main facts but includes unnecessary verbosity or minor non-contradictory details.
- Score 2 (Partial): Missing some key factual information but touches on the correct topic.
- Score 1 (Poor): Mostly incorrect or severely incomplete.
- Score 0 (Wrong): Completely wrong, contradicts the gold answer, or hallucinates.

Question: {question}
Gold Answer: {gold_answer}
Generated Answer: {response}

First, write a 1-sentence reasoning. Then output the integer score.
Respond ONLY with a JSON object: {{"score": 0 to 4, "reasoning": "string"}}
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=accuracy_prompt),
    ]

    content = llm.invoke(messages).text
    match = re.search(r'"score"\s*:\s*"?([0-4])\b', content)
    if not match:
        raise ValueError(f"No score in judge output: {content!r}")
    score = int(match.group(1))
    if is_locomo and score != 4:
        score = 0
    return {"score": score, "reasoning": content}


def accuracy(
    llm, question: str, prediction: str, golds: list[str], dataset_name: str
) -> dict:
    """LLM-judge accuracy: the best grader result over all gold answers."""
    return max(
        (llm_grader(llm, question, gold, prediction, dataset_name) for gold in golds),
        key=lambda r: r["score"],
    )


# ── Aggregate ────────────────────────────────────────────────────────────────
def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate(items: list[dict[str, Any]]) -> dict[str, float | None]:
    """Average scored items; accuracy is 0-1 (score / 4) and skips failed judgements.

    A metric without any valid item is None, never 0.
    """
    return {
        "f1": _mean([i["f1"] for i in items]),
        "recall": _mean([i["recall"] for i in items]),
        "accuracy": _mean([i["accuracy"]["score"] / 4 for i in items if i["accuracy"]]),
    }
