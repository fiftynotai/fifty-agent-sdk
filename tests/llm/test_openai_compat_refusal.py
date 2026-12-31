"""A Chat Completions ``refusal`` is the answer's text, marked as filtered (BR-038)."""

from __future__ import annotations

from typing import Any

import pytest
from pytest_httpx import HTTPXMock

from fifty_agent_sdk import (
    AgentLoop,
    ErrorEvent,
    FinalEvent,
    PromptSections,
    Registry,
    SafetyConfig,
    ToolMode,
)
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.types import ChatMessage

from .test_openai_compat_streaming import DONE, USAGE, _call, _client, _collect, _event, _serve
from .test_openai_compat_streaming import _request as request_

NO = "I can't help with that."


def _reply(mock: HTTPXMock, finish: str = "stop", **message: Any) -> None:
    choice = {"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}
    body = {"id": "c", "object": "chat.completion", "created": 1, "model": "m", "usage": USAGE}
    mock.add_response(json={**body, "choices": [choice]})


@pytest.mark.parametrize(
    ("message", "finish", "text", "reason"),
    [
        ({"content": None, "refusal": NO}, "stop", NO, "content_filter"),
        ({"content": "Sorry. ", "refusal": NO}, "stop", f"Sorry. {NO}", "content_filter"),
        ({"content": None, "refusal": NO}, "length", NO, "length"),
        ({"content": "hi"}, "stop", "hi", "stop"),
        ({"content": "hi", "refusal": None}, "stop", "hi", "stop"),
        ({"content": "hi", "refusal": ""}, "stop", "hi", "stop"),
    ],
)
async def test_complete(
    httpx_mock: HTTPXMock, message: dict[str, Any], finish: str, text: str, reason: str
) -> None:
    _reply(httpx_mock, finish, **message)
    response = await _client().complete(request_())
    assert (response.message.content, response.finish_reason) == (text, reason)


@pytest.mark.parametrize(
    ("deltas", "finish", "texts", "reason"),
    [
        (
            [{"refusal": "I "}, {"refusal": "can't."}],
            "stop",
            ["I ", "can't.", ""],
            "content_filter",
        ),
        ([{"content": "Sorry. "}, {"refusal": NO}], "stop", ["Sorry. ", NO, ""], "content_filter"),
        ([{"refusal": NO}], "length", [NO, ""], "length"),
        ([{"content": "hi", "refusal": None}], "stop", ["hi", ""], "stop"),
        ([{"content": "hi", "refusal": ""}], "stop", ["hi", ""], "stop"),
    ],
)
async def test_stream(
    httpx_mock: HTTPXMock, deltas: list[dict[str, Any]], finish: str, texts: list[str], reason: str
) -> None:
    _serve(httpx_mock, *map(_event, deltas), _event({}, finish), _event(usage=USAGE), DONE)
    chunks = await _collect()
    assert [chunk.message.content for chunk in chunks] == texts
    assert [c.finish_reason for c in chunks] == ["in_progress"] * (len(texts) - 1) + [reason]
    assert chunks[-1].usage.total_tokens == 7


async def test_a_refusal_on_the_last_chunk(httpx_mock: HTTPXMock) -> None:
    _serve(httpx_mock, _event({"refusal": NO}, "stop"), DONE)
    [chunk] = await _collect()
    assert (chunk.message.content, chunk.finish_reason) == (NO, "content_filter")


async def test_a_refusal_after_the_finish_reason(httpx_mock: HTTPXMock) -> None:
    _serve(httpx_mock, _event({"content": "Sorry. "}, "stop"), _event({"refusal": NO}), DONE)
    chunks = await _collect()
    assert "".join(chunk.message.content for chunk in chunks) == f"Sorry. {NO}"
    assert chunks[-1].finish_reason == "content_filter"


@pytest.mark.parametrize("stream", [False, True])
async def test_a_call_without_arguments_beside_a_refusal_is_not_cut(
    httpx_mock: HTTPXMock, stream: bool
) -> None:
    """The server's own reason decides whether a call was cut off."""
    call = _call(index=0, id="a", name="t", arguments="")
    if stream:
        _serve(httpx_mock, _event({"refusal": NO}), _event(call), _event({}, "tool_calls"), DONE)
        response = (await _collect())[-1]
    else:
        calls = [{**call["tool_calls"][0], "type": "function"}]
        _reply(httpx_mock, "tool_calls", content=None, refusal=NO, tool_calls=calls)
        response = await _client().complete(request_())
    assert response.message.tool_calls is not None
    assert [(c.name, c.args) for c in response.message.tool_calls] == [("t", {})]
    assert response.finish_reason == "content_filter"


@pytest.mark.parametrize("stream", [False, True])
async def test_a_refusal_of_the_wrong_type(httpx_mock: HTTPXMock, stream: bool) -> None:
    if stream:
        _serve(httpx_mock, _event({"refusal": 5}), DONE)
    else:
        _reply(httpx_mock, content=None, refusal=5)
    with pytest.raises(LLMError) as info:
        await (_collect() if stream else _client().complete(request_()))
    assert info.value.context["type"] == ("MalformedChunk" if stream else "MalformedResponse")


@pytest.mark.parametrize("stream", [False, True])
async def test_the_run_ends_with_the_refusal(httpx_mock: HTTPXMock, stream: bool) -> None:
    if stream:
        _serve(httpx_mock, _event({"refusal": NO}), _event({}, "stop"), DONE)
    else:
        _reply(httpx_mock, content=None, refusal=NO)
    loop = AgentLoop(
        llm=_client(),
        registry=Registry(),
        prompts=PromptSections(persona="p"),
        safety=SafetyConfig(),
        model="m",
        stream=stream,
        tool_mode=ToolMode.NATIVE,
    )
    events = [event async for event in loop.run([ChatMessage(role="user", content="q")])]
    assert "error" not in {event.event_type for event in events}
    assert isinstance(events[-1], FinalEvent)
    assert (events[-1].text, events[-1].finish_reason) == (NO, "content_filter")


@pytest.mark.parametrize("retry_works", [True, False])
async def test_under_json_a_refusal_takes_the_parser_retry(
    httpx_mock: HTTPXMock, retry_works: bool
) -> None:
    _reply(httpx_mock, content=None, refusal=NO)
    if retry_works:
        _reply(httpx_mock, content='{"thought": "t", "action": "final", "answer": "Fine."}')
    else:
        _reply(httpx_mock, content=None, refusal=NO)
    loop = AgentLoop(
        llm=_client(),
        registry=Registry(),
        prompts=PromptSections(persona="p"),
        safety=SafetyConfig(error_fallback_message="sorry"),
        model="m",
        tool_mode=ToolMode.JSON,
    )
    events = [event async for event in loop.run([ChatMessage(role="user", content="q")])]
    assert isinstance(events[-1], FinalEvent)
    assert events[-1].text == ("Fine." if retry_works else "sorry")
    errors = [event.error_type for event in events if isinstance(event, ErrorEvent)]
    assert errors == ([] if retry_works else ["ParserError"])
