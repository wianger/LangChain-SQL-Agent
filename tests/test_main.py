import httpx
import pytest
from conftest import FakeModel, call
from langchain_core.messages import AIMessage, ToolMessage
from openai import APIConnectionError

import main
import sql_agent


def run(monkeypatch, *argv, reply=None):
    monkeypatch.setattr("sys.argv", ["main.py", *argv])
    monkeypatch.setattr(sql_agent, "get_llm", lambda callbacks=None: FakeModel(reply=reply))
    main.main()


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")


def test_prints_sql_and_answer(make_db, monkeypatch, capsys):
    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage("one")
        return call("sql_db_query", query="SELECT 1")

    run(monkeypatch, make_db(""), "q", reply=reply)
    assert capsys.readouterr().out == "[SQL] SELECT 1\none\n"


def test_api_error_is_one_line(make_db, monkeypatch):
    error = APIConnectionError(request=httpx.Request("POST", "http://x"))
    with pytest.raises(SystemExit, match="^DeepSeek request failed: Connection error.$"):
        run(monkeypatch, make_db(""), "q", reply=lambda _: error)


def test_call_limit_is_a_failure(make_db, monkeypatch):
    with pytest.raises(SystemExit, match="call limit"):
        run(monkeypatch, make_db(""), "q", reply=lambda _: call("sql_db_schema"))


def test_bad_arguments(make_db, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "missing.db", "q")
    assert "no such file: missing.db" in capsys.readouterr().err
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(SystemExit):
        run(monkeypatch, make_db(""), "q")
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().err
