"""Per-question time and token cost, from the usage DeepSeek reports."""

from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager

from langchain_core.callbacks import BaseCallbackHandler

# (input, cached input, output) tokens per LLM call.  Each concurrent question
# sees its own list, so parallel runs don't mix.
_calls: contextvars.ContextVar[list[tuple[int, int, int]]] = contextvars.ContextVar("_calls")


class TokenTracker(BaseCallbackHandler):
    """Records the cost of every ``with track():`` block that succeeds."""

    def __init__(self) -> None:
        self.records: list[tuple[float, int, int, int]] = []

    def on_llm_end(self, response, **kwargs) -> None:
        usage = response.generations[0][0].message.usage_metadata
        cached = usage.get("input_token_details", {}).get("cache_read", 0)
        _calls.get().append((usage["input_tokens"], cached, usage["output_tokens"]))

    @contextmanager
    def track(self):
        calls: list[tuple[int, int, int]] = []
        token = _calls.set(calls)
        start = time.time()
        try:
            yield
            self.records.append((time.time() - start, *map(sum, zip(*calls))))
        finally:
            _calls.reset(token)

    def summary(self) -> dict[str, float]:
        n = len(self.records)
        total_time, prompt, cached, completion = map(sum, zip(*self.records))
        return {
            "count": n,
            "total_time": total_time,
            "avg_time": total_time / n,
            "total_prompt_tokens": prompt,
            "total_cached_tokens": cached,
            "total_completion_tokens": completion,
            "total_tokens": prompt + completion,
            "avg_tokens": (prompt + completion) / n,
        }
