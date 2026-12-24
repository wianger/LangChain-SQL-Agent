import asyncio
import json
import os

import pytest
from conftest import FakeModel, call
from langchain_core.messages import AIMessage

import config
import databases
import evaluate_sql
import sql_agent


def test_final_sql_is_the_last_block():
    assert (
        evaluate_sql.final_sql("```sql\nSELECT 1\n```\nor\n```SQL\nSELECT 2;\n```")
        == "SELECT 2;"
    )
    assert evaluate_sql.final_sql("SELECT 1") == ""


def test_score_compares_result_sets(make_db):
    db = make_db("CREATE TABLE t (a, b); INSERT INTO t VALUES (1, 'x'), (2, 'y');")
    gold = "SELECT a FROM t"
    assert evaluate_sql.score(db, "SELECT a FROM t ORDER BY a DESC", gold) == (True, "")
    assert evaluate_sql.score(db, "SELECT a, b FROM t", gold) == (False, "")
    assert evaluate_sql.score(db, "SELECT nope FROM t", gold) == (
        False,
        "no such column: nope",
    )
    assert evaluate_sql.score(db, "", gold)[0] is False
    with pytest.raises(databases.DatabaseError):  # broken gold SQL must not count as wrong
        evaluate_sql.score(db, "SELECT 1", "SELECT nope")


@pytest.mark.parametrize("evidence", [True, False])
def test_run(make_db, tmp_path, monkeypatch, evidence):
    (tmp_path / "databases").mkdir()
    os.rename(make_db("CREATE TABLE t (a);"), tmp_path / "databases" / "d.sqlite")
    questions = [
        {"question": q, "db_id": "d", "evidence": "HINT", "SQL": "SELECT 1"}
        for q in ("right", "wrong", "down", "loop")
    ]
    questions.append({**questions[0], "SQL": "SELECT nope"})  # must not lose the whole run
    (tmp_path / "mini_dev_sqlite.jsonl").write_text("\n".join(map(json.dumps, questions)))
    monkeypatch.setattr(config, "BIRD_DIR", str(tmp_path))

    def reply(messages):
        assert ("HINT" in messages[0].text) is evidence
        question = messages[1].text.split("\n")[0]
        if question == "down":
            return ConnectionError("down")
        if question == "loop":
            return call("sql_db_schema")
        return AIMessage(f"```sql\nSELECT {1 if question == 'right' else 2}\n```")

    monkeypatch.setattr(sql_agent, "get_llm", lambda: FakeModel(reply=reply))
    report = asyncio.run(evaluate_sql.run(10, evidence))
    assert (report["correct"], report["scored"], report["not_scored"]) == (1, 3, 2)
    assert report["execution_accuracy"] == 1 / 3
    # one call each for "right" and "wrong"; those not scored are not counted
    assert report["total_tokens"] == (2 + config.AGENT_MAX_ITERATIONS) * 12
