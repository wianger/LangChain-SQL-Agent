import httpx
import pytest
from conftest import FakeModel, call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai import APIConnectionError

import main
import sql_agent


def run(monkeypatch, *argv, reply=None):
    monkeypatch.setattr("sys.argv", ["main.py", *argv])
    monkeypatch.setattr(sql_agent, "get_llm", lambda: FakeModel(reply=reply))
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


def test_notes_file_reaches_the_model(make_db, tmp_path, monkeypatch, capsys):
    notes = tmp_path / "notes.md"
    notes.write_bytes("\ufeff金额单位是分".encode())
    db = make_db("")
    run(monkeypatch, db, "q", "--notes", str(notes), reply=lambda m: AIMessage(m[0].text))
    assert capsys.readouterr().out.count("\n\n金额单位是分\n\n") == 1

    notes.write_bytes("金额".encode("gbk"))
    for bad in (notes, tmp_path / "missing.md", tmp_path):
        with pytest.raises(SystemExit):
            run(monkeypatch, db, "q", "--notes", str(bad))
        assert "cannot read notes" in capsys.readouterr().err


def test_chat_remembers_answers_and_forgets_failures(make_db, monkeypatch, capsys):
    questions = iter(["first", " ", "down", "loop", "stop", "second"])
    seen = []

    def fake_input(_):
        try:
            return next(questions)
        except StopIteration:
            raise EOFError from None

    def reply(messages):
        question = [m.text for m in messages if isinstance(m, HumanMessage)][-1]
        if question == "down":
            return APIConnectionError(request=httpx.Request("POST", "http://x"))
        if question == "stop":
            raise KeyboardInterrupt
        if question == "loop" or not isinstance(messages[-1], ToolMessage):
            return call("sql_db_query", query=f"SELECT '{question}'")
        seen.append([m.text for m in messages[1:] if not m.text.startswith("'")])
        return AIMessage(f"answer to {question}")

    monkeypatch.setattr("builtins.input", fake_input)
    run(monkeypatch, make_db(""), reply=reply)
    out = capsys.readouterr().out
    assert "No answer: Connection error." in out and "limits exceeded" in out
    assert "Stopped." in out
    assert out.count("[SQL] SELECT 'first'") == 1  # earlier SQL is not printed again
    assert seen[1][: len(seen[0]) + 1] == [*seen[0], "answer to first"]
    assert "second" in seen[1] and not {"down", "loop", "stop"} & set(seen[1])


def test_api_error_is_one_line(make_db, monkeypatch):
    error = APIConnectionError(request=httpx.Request("POST", "http://x"))
    with pytest.raises(SystemExit, match="^No answer: Connection error.$"):
        run(monkeypatch, make_db(""), "q", reply=lambda _: error)


def test_call_limit_is_a_failure(make_db, monkeypatch):
    with pytest.raises(SystemExit, match="^No answer: Model call limits exceeded"):
        run(monkeypatch, make_db(""), "q", reply=lambda _: call("sql_db_schema"))


def test_bad_arguments(make_db, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "missing.db", "q")
    assert "no such file: missing.db" in capsys.readouterr().err
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    with pytest.raises(SystemExit):
        run(monkeypatch, make_db(""), "q")
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    for url, error in {
        "oracle://u:secret@h/d": "unsupported database oracle://",
        "mysql://u:p/secret@h/d": "special characters in the password must be encoded",
        "mysql://u:secret@h": "must end with a database name",
        "postgresql://u:secret@h/d?nope=1": "invalid URI query parameter",
    }.items():
        with pytest.raises(SystemExit):
            run(monkeypatch, url, "q")
        err = capsys.readouterr().err
        assert error in err and "secret" not in err
