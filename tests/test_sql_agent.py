import os
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from conftest import FakeModel, call
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import config
import databases
import sql_agent


def tools(db):
    schema, query = sql_agent._build_tools(databases.open_database(db))
    return (lambda *t: schema.invoke({"tables": list(t) or None})), (
        lambda sql: query.invoke({"query": sql})
    )


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM t",
        "DROP TABLE t",
        "INSERT INTO t VALUES (2)",
        "CREATE TEMP TABLE x (a)",
        "ATTACH 'evil.db' AS x",
        "VACUUM INTO 'evil.db'",
        "PRAGMA journal_mode = WAL",
        "PRAGMA writable_schema = 1",
        "SELECT load_extension('x')",
        "SELECT 1; DROP TABLE t",
    ],
)
def test_only_reads_are_allowed(make_db, tmp_path, monkeypatch, sql):
    monkeypatch.chdir(tmp_path)
    db = make_db("CREATE TABLE t (a); INSERT INTO t VALUES (1);")
    assert tools(db)[1](sql).startswith("Error")
    assert sqlite3.connect(db).execute("SELECT * FROM t").fetchall() == [(1,)]
    assert not os.path.exists("evil.db")


def test_query_output(make_db):
    _, query = tools(make_db("CREATE TABLE t (id, name); INSERT INTO t VALUES (1, 'a');"))
    assert query("SELECT * FROM t") == "id | name\n1 | a"
    assert query("SELECT count(*) AS n FROM t") == "n\n1"
    assert query("SELECT * FROM t WHERE id = 9") == sql_agent.NO_ROWS
    assert query("SELECT nope FROM t") == "Error: no such column: nope"
    assert query("SELECT '\ud800'").startswith("Error")  # not valid text


def test_result_size_is_capped(make_db):
    wide = ", ".join(f"printf('%.*c', 1500, 'x') AS c{i}" for i in range(50))
    _, query = tools(make_db("CREATE TABLE t (a);"))
    many = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n LIMIT 90000) SELECT i FROM n"
    for sql in (many, f"SELECT {wide}"):
        result = query(sql)
        assert sql_agent.CUT_NOTICE in result
        assert len(result) < config.MAX_RESULT_CHARS + 200
    assert len(query("SELECT printf('%.*c', 9000, 'x') AS c")) < config.MAX_CELL_CHARS + 10
    assert query("SELECT zeroblob(900000000)").startswith("Error")


def test_slow_query_times_out(make_db, monkeypatch):
    monkeypatch.setattr(config, "QUERY_TIMEOUT_SECONDS", 0.2)
    endless = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT max(i) FROM n"
    )
    assert "exceeded" in tools(make_db("CREATE TABLE t (a);"))[1](endless)


def test_schema_survives_awkward_databases(make_db):
    schema, query = tools(
        make_db(
            """
            CREATE TABLE "order ""items" (id); INSERT INTO "order ""items" VALUES (7);
            CREATE TABLE bad (x); INSERT INTO bad VALUES (CAST(x'ff41' AS TEXT));
            CREATE VIRTUAL TABLE docs USING fts5(body); INSERT INTO docs VALUES ('hello world');
            CREATE TABLE gone (x); CREATE VIEW broken AS SELECT x FROM gone; DROP TABLE gone;
            """
        )
    )
    text = schema()
    assert "id\n7" in text and "\ufffdA" in text and "no such table: main.gone" in text
    assert "docs_data" not in text  # internal tables of the full-text index
    assert query("SELECT body FROM docs WHERE docs MATCH 'hello'") == "body\nhello world"
    assert "no table 'nope'" in schema("nope")


def test_schema_of_many_tables_lists_names_first(make_db):
    columns = ", ".join(f"column_{i} TEXT" for i in range(60))
    schema, _ = tools(make_db("".join(f"CREATE TABLE t{i} ({columns});" for i in range(100))))
    assert "CREATE TABLE" not in schema() and "t99" in schema()
    assert schema("t1", "t2").count("CREATE TABLE") == 2


def test_long_list_of_table_names_is_cut(make_db):
    schema, query = tools(
        make_db("".join(f"CREATE TABLE department_{i:04}_records (a);" for i in range(2000)))
    )
    for text in (schema(), schema("nope")):
        assert len(text) < config.MAX_RESULT_CHARS + 200 and "Search sqlite_master" in text
    found = query("SELECT name FROM sqlite_master WHERE name LIKE '%1999%'")
    assert found == "name\ndepartment_1999_records"


def test_schema_of_empty_database(make_db):
    assert tools(make_db(""))[0]() == "The database has no tables."


def run(monkeypatch, db, reply):
    monkeypatch.setattr(sql_agent, "get_llm", lambda: FakeModel(reply=reply))
    return sql_agent.build_agent(db).invoke({"messages": [("user", "q")]})["messages"]


def test_agent_sees_errors_and_results(make_db, monkeypatch):
    steps = iter(
        [
            call("sql_db_schema"),
            call("sql_db_query", query="SELECT nope"),
            call("sql_db_query", query="SELECT a FROM t WHERE a = 0"),
            call("sql_db_query", query="SELECT a FROM t"),
            AIMessage("done"),
        ]
    )
    db = make_db("CREATE TABLE t (a); INSERT INTO t VALUES ('Error 5');")
    messages = run(monkeypatch, db, lambda _: next(steps))
    results = [m.text for m in messages if isinstance(m, ToolMessage)]
    assert results[1:] == ["Error: no such column: nope", "(no rows)", "a\nError 5"]
    assert messages[-1].text == "done"


def test_notes_are_added_to_the_system_prompt(make_db, monkeypatch):
    def prompt(notes):
        reply = lambda messages: AIMessage(messages[0].text)  # noqa: E731
        monkeypatch.setattr(sql_agent, "get_llm", lambda: FakeModel(reply=reply))
        agent = sql_agent.build_agent(make_db(""), notes)
        return agent.invoke({"messages": [("user", "q")]})["messages"][-1].text

    assert sql_agent.NOTES_INTRO not in prompt(" \n")
    text = prompt("amount is in {cents}, 5%d\n")
    assert text.startswith(sql_agent.SYSTEM_PROMPT)
    assert f"{sql_agent.NOTES_INTRO}amount is in {{cents}}, 5%d\n\nToday is" in text


def test_the_local_date_is_current_on_every_question(make_db, monkeypatch):
    monkeypatch.setattr(
        sql_agent, "get_llm", lambda: FakeModel(reply=lambda m: AIMessage(m[0].text))
    )
    agent = sql_agent.build_agent(make_db(""))
    zone = timezone(timedelta(hours=8))
    for day, expected in ((31, "Thursday 2026-12-31"), (32, "Friday 2027-01-01")):
        now = datetime(2026, 12, 1, 0, 30, tzinfo=zone) + timedelta(days=day - 1)
        monkeypatch.setattr(sql_agent, "_now", lambda now=now: now)
        text = agent.invoke({"messages": [("user", "q")]})["messages"][-1].text
        assert f"Today is {expected} in the user's time zone (UTC+0800)" in text


def test_agent_stops_at_the_call_limit(make_db, monkeypatch):
    calls = []

    def reply(_):
        calls.append(1)
        return call("sql_db_query", query="SELECT 1")

    with pytest.raises(ModelCallLimitExceededError):
        run(monkeypatch, make_db(""), reply)
    assert len(calls) == config.AGENT_MAX_ITERATIONS


def test_reasoning_is_sent_back_to_deepseek(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    turn = call("sql_db_schema")
    turn.additional_kwargs["reasoning_content"] = "thinking"
    llm = sql_agent.get_llm()
    payload = llm._get_request_payload(
        [HumanMessage("q"), turn, ToolMessage("r", tool_call_id="1")]
    )
    assert [m.get("reasoning_content") for m in payload["messages"]] == [
        None,
        "thinking",
        None,
    ]
    assert llm.request_timeout == config.REQUEST_TIMEOUT_SECONDS
