import asyncio

import pytest
from conftest import FakeModel, call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import config
import metrics
import runner
import sql_agent


def test_f1_ignores_case_articles_and_punctuation():
    assert metrics.token_f1("The Shell-Necklace!", ["a shellnecklace"]) == 1
    assert metrics.token_f1("red car", ["blue", "red bus"]) == 0.5
    assert metrics.token_f1("", ["x"]) == 0


def test_recall_needs_one_single_result():
    evidence = ["the cat sat on red mat"]
    assert metrics.token_recall(evidence, ["on the red mat sat a cat"]) == 1
    assert metrics.token_recall(evidence, ["red cat", "sat on", "mat"]) == 0
    assert metrics.token_recall(evidence, []) == 0
    assert metrics.token_recall(["5%", "7%"], ["it is 5%"]) == 0.5


def judge(output, dataset="QASPER"):
    prompts = []

    def reply(messages):
        prompts.append(messages[-1].text)
        return AIMessage(output)

    return metrics.accuracy(FakeModel(reply=reply), "Q", "PRED", ["GOLD"], dataset), prompts


@pytest.mark.parametrize("dataset", ["QASPER", "LoCoMo"])
def test_judge_gets_gold_and_prediction_in_the_right_place(dataset):
    prompt = judge('{"score": 4}', dataset)[1][0].lower()
    assert "gold answer: gold" in prompt and "generated answer: pred" in prompt


def test_judge_output_parsing():
    assert judge('```json\n{"score": "3"}\n```')[0]["score"] == 3
    assert judge('{"score": 3}', "LoCoMo")[0]["score"] == 0  # LoCoMo is all or nothing
    with pytest.raises(ValueError):
        judge("It lists 3 facts.")


@pytest.mark.parametrize("mode", ["bulk", "per-question"])
def test_run_experiment_counts_failures(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    seen = {}

    def reply(messages):
        if "expert" in messages[0].text:
            return AIMessage("no score" if "q1" in messages[-1].text else '{"score": 2}')
        question = next(m.text for m in messages if isinstance(m, HumanMessage))
        if question == "q0":
            return ConnectionError("rate limited")
        if not isinstance(messages[-1], ToolMessage):
            return call("sql_db_query", query="SELECT body FROM docs ORDER BY id")
        seen[question] = messages[-1].text
        return AIMessage("fact")

    fake = lambda callbacks=None: FakeModel(reply=reply, callbacks=callbacks)  # noqa: E731
    monkeypatch.setattr(sql_agent, "get_llm", fake)
    monkeypatch.setattr(runner, "get_llm", fake)

    names = [f"q{i}" for i in range(4)]
    qas = [
        {
            "doc": n,
            "question": n,
            "prompt": n,
            "ground_truth": ["fact"],
            "evidence_texts": [f"body {n}"],
            "meta": {"kind": n},
        }
        for n in names
    ]
    dataset = runner.Dataset(
        "Fake",
        "CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT);",
        lambda: (
            qas,
            lambda doc: [("docs", (f"body {n}",)) for n in names if doc in (None, n)],
        ),
        {"kind": "kind"},
    )
    report = asyncio.run(runner.run_experiment(dataset, None, mode))

    assert report["failures"] == {"agent_error": 1, "judge_error": 1, "call_limit": 0}
    assert report["qa_metrics"] == {"f1": 1, "recall": 1, "accuracy": 0.5}
    assert report["qa_metrics_by_kind"]["q1"]["accuracy"] is None
    assert report["retrieve_metrics"]["total_tokens"] == 3 * 2 * 12  # q0 is not counted
    bodies = names if mode == "bulk" else ["q2"]
    assert seen["q2"] == "\n".join(["body", *(f"body {n}" for n in bodies)])
    runner.print_report(report)
