import sqlite3

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import config


class FakeModel(BaseChatModel):
    """Answers with ``reply(messages)``: an AIMessage, or an exception to raise."""

    reply: object

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = self.reply(messages)
        if isinstance(message, Exception):
            raise message
        message.response_metadata = {"model_name": config.MODEL_NAME}
        message.usage_metadata = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        return ChatResult(generations=[ChatGeneration(message=message)])


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


@pytest.fixture
def make_db(tmp_path):
    def make(script):
        path = tmp_path / "test #1.db"  # characters that need escaping in a URI
        conn = sqlite3.connect(path)
        conn.executescript(script)
        conn.close()
        return str(path)

    return make
