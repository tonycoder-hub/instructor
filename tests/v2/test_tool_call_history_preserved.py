"""Regression tests for tool-call history loss in JSON request handlers.

See GitHub issue #2526. The OpenAI-compatible, Mistral, and Writer JSON /
Markdown-JSON handlers rebuild `messages` through
`merge_consecutive_messages()` after injecting their system instruction. That
helper used to keep only `role` and `content`, so a caller replaying a valid
tool exchange had `tool_calls` and `tool_call_id` stripped before the request
ever reached the provider.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.registry import mode_registry


class Answer(BaseModel):
    name: str
    age: int


TOOL_CALLS = [
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"who": "Ada"}'},
    }
]


def _tool_history() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "How old is Ada?"},
        {"role": "assistant", "content": None, "tool_calls": TOOL_CALLS},
        {"role": "tool", "content": "Ada is 37", "tool_call_id": "call_1"},
    ]


JSON_HANDLER_PAIRS: list[tuple[Provider, Mode]] = [
    (Provider.OPENAI, Mode.JSON),
    (Provider.OPENAI, Mode.MD_JSON),
    (Provider.MISTRAL, Mode.MD_JSON),
    (Provider.WRITER, Mode.MD_JSON),
]


@pytest.mark.parametrize(
    ("provider", "mode"),
    JSON_HANDLER_PAIRS,
    ids=[f"{provider.value}-{mode.value}" for provider, mode in JSON_HANDLER_PAIRS],
)
def test_prepare_request_keeps_tool_call_history(
    provider: Provider, mode: Mode
) -> None:
    handlers = mode_registry.get_handlers(provider, mode)
    _, new_kwargs = handlers.request_handler(
        response_model=Answer,
        kwargs={"model": "test", "messages": _tool_history()},
    )

    messages = new_kwargs["messages"]
    assistant_messages = [
        message for message in messages if message.get("role") == "assistant"
    ]
    tool_messages = [message for message in messages if message.get("role") == "tool"]

    assert [message["tool_calls"] for message in assistant_messages] == [TOOL_CALLS]
    assert [message["tool_call_id"] for message in tool_messages] == ["call_1"]
