"""Message helpers owned by the v2 runtime."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam


def extract_messages(kwargs: dict[str, Any]) -> Any:
    if "messages" in kwargs:
        return kwargs["messages"]
    if "contents" in kwargs:
        return kwargs["contents"]
    if "chat_history" in kwargs:
        return kwargs["chat_history"]
    return []


def copy_messages_for_mutation(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of `messages` that is safe to mutate in place.

    Handlers that inject a system/instruction message do so by mutating a
    `messages` list and its dict elements directly (`.insert()`, `.append()`,
    `message["content"] += ...`). Since `kwargs.copy()` is shallow, `messages`
    is otherwise the exact list (and dict) objects the caller passed in, so
    those in-place edits would corrupt the caller's own conversation state.
    """
    copied = [dict(message) for message in messages]
    for message in copied:
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [
                dict(item) if isinstance(item, dict) else item for item in content
            ]
    return copied


def isolate_retry_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Copy request lists that reask handlers mutate during retries."""
    isolated = dict(kwargs)
    for key_name in ("messages", "contents", "chat_history"):
        value = isolated.get(key_name)
        if isinstance(value, list):
            isolated[key_name] = list(value)
    return isolated


def dump_message(message: ChatCompletionMessage) -> ChatCompletionMessageParam:
    ret: ChatCompletionMessageParam = {
        "role": message.role,
        "content": message.content or "",
    }
    if hasattr(message, "tool_calls") and message.tool_calls is not None:
        ret["tool_calls"] = message.model_dump()["tool_calls"]
    if hasattr(message, "function_call") and message.function_call is not None:
        if not isinstance(ret["content"], str):
            response_message = ""
            for content_message in ret["content"]:
                if isinstance(content_message, dict):
                    if content_message.get("type") == "text":
                        response_message += content_message.get("text", "")
                    elif content_message.get("type") == "refusal":
                        response_message += content_message.get("refusal", "")
            ret["content"] = response_message
        ret["content"] += json.dumps(message.model_dump()["function_call"])
    return ret


# Fields that bind a message to a specific tool/function call. A message
# carrying any of them cannot be folded into a neighbour without breaking that
# binding, so they act as merge boundaries.
_TOOL_PROTOCOL_FIELDS = ("tool_calls", "tool_call_id", "function_call")

# Roles whose messages always answer one specific call and therefore never
# merge, even if a caller omits `tool_call_id`.
_UNMERGEABLE_ROLES = frozenset({"tool", "function"})


def _is_flat_content(content: Any) -> bool:
    return content is None or isinstance(content, str)


def _can_merge(previous: dict[str, Any], message: dict[str, Any], role: str) -> bool:
    """Return whether `message` can be folded into the preceding `previous`."""
    if role != previous.get("role") or role in _UNMERGEABLE_ROLES:
        return False
    if previous.get("name") != message.get("name"):
        return False
    return not any(
        previous.get(field) is not None or message.get(field) is not None
        for field in _TOOL_PROTOCOL_FIELDS
    )


def merge_consecutive_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not messages:
        return []

    # `None` content marks a tool-call-only assistant turn, so it must not drag
    # the whole conversation into content-part form.
    flat_string = all(
        _is_flat_content(message.get("content", "")) for message in messages
    )

    new_messages: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role", "user")
        new_content = message.get("content", "")
        if new_content is None:
            new_content = ""
        if not flat_string:
            if isinstance(new_content, str):
                new_content = [{"type": "text", "text": new_content}]
            elif isinstance(new_content, list):
                new_content = list(new_content)

        if new_messages and _can_merge(new_messages[-1], message, role):
            if flat_string:
                new_messages[-1]["content"] += f"\n\n{new_content}"
            elif isinstance(new_content, list):
                new_messages[-1]["content"].extend(new_content)
            else:
                new_messages[-1]["content"].append(new_content)
        else:
            new_message = dict(message)
            new_message["role"] = role
            new_message["content"] = new_content
            new_messages.append(new_message)

    return new_messages


def get_message_content(message: ChatCompletionMessageParam) -> list[Any]:
    """Return message content in list form for Gemini-style APIs."""
    if not message:
        return [""]
    content = message.get("content", "")
    if isinstance(content, list):
        return content if content else [""]
    return [content if content is not None else ""]
