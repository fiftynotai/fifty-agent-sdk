"""Streamed tool calls, usage and connection handling (FR-006)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from pytest_httpx import HTTPXMock

from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm import OpenAICompatibleClient
from fifty_agent_sdk.llm.types import ChatMessage, ChatRequest, ChatResponse, ToolCall

URL = "https://example.com/v1"
USAGE = {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}


def _client(**kwargs: Any) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(api_key="k", base_url=URL, max_retries=0, **kwargs)


def _request() -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content="hi")], model="m")


def _event(delta: dict[str, Any] | None = None, finish: str | None = None, **top: Any) -> bytes:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    body = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    return f"data: {json.dumps({**body, 'choices': choices, **top})}\n\n".encode()


def _call(**fields: Any) -> dict[str, Any]:
    function = {key: fields.pop(key) for key in ("name", "arguments") if key in fields}
    return {"tool_calls": [{**fields, "function": function}]}


DONE = b"data: [DONE]\n\n"


class _Body(httpx2.AsyncByteStream):
    def __init__(self, parts: Iterable[bytes | Exception | asyncio.Event]) -> None:
        self.parts = parts
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            if isinstance(part, Exception):
                raise part
            if isinstance(part, asyncio.Event):
                await asyncio.wait_for(part.wait(), 5)
            else:
                yield part

    async def aclose(self) -> None:
        self.closed = True


def _serve(mock: HTTPXMock, *parts: bytes | Exception | asyncio.Event) -> _Body:
    body = _Body(parts)
    mock.add_callback(
        lambda _request: httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body
        )
    )
    return body


async def _collect(client: OpenAICompatibleClient | None = None) -> list[ChatResponse]:
    return [chunk async for chunk in (client or _client()).stream(_request())]


async def test_split_calls_and_late_usage_land_on_the_last_chunk(httpx_mock: HTTPXMock) -> None:
    _serve(
        httpx_mock,
        _event({"content": "Looking. "}),
        _event(_call(index=0, id="a", name="add", arguments="")),
        _event(_call(index=0, arguments='{"x": ')),
        _event(_call(index=1, id="b", name="sub", arguments='{"y"')),
        _event(_call(index=0, arguments="1}")),
        _event(_call(index=1, arguments=": 2}")),
        _event({}, "tool_calls"),
        _event(usage=USAGE),
        DONE,
    )
    *before, last = await _collect()
    assert "".join(c.message.content for c in before) == "Looking. "
    assert all(c.finish_reason == "in_progress" and not c.message.tool_calls for c in before)
    assert last.finish_reason == "tool_calls"
    assert last.message.tool_calls == [
        ToolCall(name="add", args={"x": 1}),
        ToolCall(name="sub", args={"y": 2}),
    ]
    assert last.usage.total_tokens == 7


@pytest.mark.parametrize(
    "fragments",
    [
        pytest.param(
            [
                _call(id="a", name="add", arguments='{"x":'),
                _call(arguments="1}"),
                _call(id="b", name="add", arguments='{"x":2}'),
            ],
            id="no-index",
        ),
        pytest.param(
            [
                _call(index=0, id="a", name="add", arguments='{"x":1}'),
                _call(index=0, id="b", name="add", arguments='{"x":2}'),
            ],
            id="index-reused",
        ),
        pytest.param(
            [
                _call(name="add", arguments='{"x":1}'),
                _call(name="add", arguments='{"x":2}'),
            ],
            id="no-index-no-id",
        ),
        pytest.param(
            [
                _call(name="add", arguments='{"x":1}'),
                _call(name="add", arguments=""),
                _call(arguments='{"x":2}'),
            ],
            id="no-index-no-id-name-first",
        ),
        pytest.param(
            [
                _call(index=0, id="a", name="add", arguments='{"x":'),
                _call(index=0, id="other", arguments="1}"),
                _call(index=1, id="b", name="add", arguments='{"x":2}'),
            ],
            id="new-id-per-fragment",
        ),
        pytest.param(
            [
                _call(index=0, id="a", name="add", arguments='{"x":'),
                _call(index=0, id="a", name="add", arguments="1}"),
                _call(index=1, id="b", name="add", arguments='{"x":2}'),
            ],
            id="id-and-name-repeated",
        ),
    ],
)
async def test_servers_that_number_calls_differently(
    httpx_mock: HTTPXMock, fragments: list[dict[str, Any]]
) -> None:
    _serve(httpx_mock, *map(_event, fragments), _event({}, "tool_calls"), DONE)
    calls = (await _collect())[-1].message.tool_calls
    assert calls == [ToolCall(name="add", args={"x": 1}), ToolCall(name="add", args={"x": 2})]


@pytest.mark.parametrize("wanted", [True, False])
async def test_usage_is_requested_unless_turned_off(httpx_mock: HTTPXMock, wanted: bool) -> None:
    _serve(httpx_mock, _event({"content": "a"}, "stop"), DONE)
    await _collect(_client(stream_usage=wanted))
    sent = httpx_mock.get_request()
    assert sent is not None
    options = json.loads(sent.content).get("stream_options")
    assert options == ({"include_usage": True} if wanted else None)


async def test_text_arrives_before_the_provider_finishes(httpx_mock: HTTPXMock) -> None:
    gate = asyncio.Event()  # the server sends nothing more until the first piece is read
    _serve(httpx_mock, _event({"content": "a"}), gate, _event({"content": "b"}, "stop"), DONE)
    seen = []
    async for chunk in _client().stream(_request()):
        seen.append(chunk.message.content)
        gate.set()
    assert seen == ["a", "b"]


async def test_text_after_the_finish_reason_is_kept_in_order(httpx_mock: HTTPXMock) -> None:
    _serve(httpx_mock, _event({"content": "a"}, "length"), _event({"content": "b"}), DONE)
    chunks = await _collect()
    assert [(c.message.content, c.finish_reason) for c in chunks] == [
        ("a", "in_progress"),
        ("b", "length"),
    ]


async def test_a_break_after_the_finish_reason_keeps_the_answer(httpx_mock: HTTPXMock) -> None:
    _serve(httpx_mock, _event({"content": "a"}, "stop"), httpx2.ReadError("gone"))
    chunks = await _collect()
    assert [(c.message.content, c.finish_reason) for c in chunks] == [("a", "stop")]


async def test_a_break_before_the_finish_reason_raises(httpx_mock: HTTPXMock) -> None:
    _serve(httpx_mock, _event({"content": "a"}), httpx2.ReadError("gone"))
    with pytest.raises(LLMError):
        await _collect()


async def test_an_unfinished_tool_call_is_never_returned(httpx_mock: HTTPXMock) -> None:
    _serve(httpx_mock, _event(_call(index=0, id="a", name="rm", arguments="{}")), DONE)
    with pytest.raises(LLMError) as exc:
        await _collect()
    assert exc.value.context["type"] == "IncompleteStream"


@pytest.mark.parametrize("arguments", ['{"x": ', "[1]", "[" * 100])
async def test_bad_arguments_are_a_malformed_response(
    httpx_mock: HTTPXMock, arguments: str
) -> None:
    _serve(
        httpx_mock,
        _event(_call(index=0, id="a", name="t", arguments=arguments)),
        _event({}, "tool_calls"),
        DONE,
    )
    with pytest.raises(LLMError) as exc:
        await _collect()
    assert exc.value.context["type"] == "MalformedResponse"


@pytest.mark.parametrize("reason", ["length", "content_filter"])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_call_cut_before_its_arguments_never_runs(
    httpx_mock: HTTPXMock, reason: str, stream: bool
) -> None:
    cut = _call(index=0, id="a", name="rm", arguments="")
    if stream:
        _serve(httpx_mock, _event(cut), _event({}, reason), DONE)
    else:
        message = {"role": "assistant", "content": None, **cut}
        choice = {"index": 0, "message": message, "finish_reason": reason}
        httpx_mock.add_response(json={"id": "c", "choices": [choice], "usage": None})
    with pytest.raises(LLMError) as exc:
        await (_collect() if stream else _client().complete(_request()))
    assert exc.value.context["type"] == "IncompleteToolCall"


@pytest.mark.parametrize("reason", ["tool_calls", "stop", "eos", "end_turn"])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_call_without_arguments_runs_when_it_is_complete(
    httpx_mock: HTTPXMock, reason: str, stream: bool
) -> None:
    """Some servers end a normal response with a reason of their own."""
    call = _call(index=0, id="a", name="now", arguments="")
    if stream:
        _serve(httpx_mock, _event(call), _event({}, reason), DONE)
        response = (await _collect())[-1]
    else:
        message = {"role": "assistant", "content": None, **call}
        choice = {"index": 0, "message": message, "finish_reason": reason}
        httpx_mock.add_response(json={"id": "c", "choices": [choice], "usage": None})
        response = await _client().complete(_request())
    assert response.message.tool_calls == [ToolCall(name="now", args={})]


async def test_a_call_with_all_its_arguments_survives_the_output_limit(
    httpx_mock: HTTPXMock,
) -> None:
    call = _call(index=0, id="a", name="add", arguments='{"x":1}')
    _serve(httpx_mock, _event(call), _event({}, "length"), DONE)
    assert (await _collect())[-1].message.tool_calls == [ToolCall(name="add", args={"x": 1})]


async def test_another_call_without_arguments_is_kept(httpx_mock: HTTPXMock) -> None:
    fragments = [_call(name="add", arguments='{"x":1}'), _call(name="now", arguments="")]
    _serve(httpx_mock, *map(_event, fragments), _event({}, "tool_calls"), DONE)
    calls = (await _collect())[-1].message.tool_calls
    assert calls == [ToolCall(name="add", args={"x": 1}), ToolCall(name="now", args={})]


async def test_a_name_repeated_after_the_arguments_is_not_a_second_call(
    httpx_mock: HTTPXMock,
) -> None:
    fragments = [_call(name="add", arguments='{"x":1}'), _call(name="add", arguments="")]
    _serve(httpx_mock, *map(_event, fragments), _event({}, "tool_calls"), DONE)
    assert (await _collect())[-1].message.tool_calls == [ToolCall(name="add", args={"x": 1})]


async def test_the_first_name_of_a_call_stands(httpx_mock: HTTPXMock) -> None:
    first = _call(index=0, id="a", name="add", arguments='{"x":')
    later = _call(index=0, name="other", arguments="1}")
    _serve(httpx_mock, _event(first), _event(later), _event({}, "tool_calls"), DONE)
    assert (await _collect())[-1].message.tool_calls == [ToolCall(name="add", args={"x": 1})]


async def test_stopping_early_closes_the_connection(httpx_mock: HTTPXMock) -> None:
    body = _serve(httpx_mock, _event({"content": "a"}), _event({"content": "b"}, "stop"), DONE)
    stream = _client().stream(_request())
    async with aclosing(stream):  # type: ignore[type-var]
        async for _ in stream:
            break
    assert body.closed
