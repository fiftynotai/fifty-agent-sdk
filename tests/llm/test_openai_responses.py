"""The Responses API client, on the real ``openai`` client over mocked HTTP (FR-005)."""

from __future__ import annotations

import copy
import itertools
import json
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from pytest_httpx import HTTPXMock

from fifty_agent_sdk import (
    AgentEvent,
    AgentLoop,
    FinalEvent,
    LLMClient,
    OpenAIResponsesClient,
    Registry,
    SafetyConfig,
    TokenEvent,
    ToolMode,
)
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.types import ChatMessage, ChatRequest, ChatResponse, ToolCall
from fifty_agent_sdk.prompts import PromptSections
from tests.loop.conftest import FakeTool

BASE = "https://example.com/v1"
MODEL = "gpt-6.2-sol"
USER = ChatMessage(role="user", content="hi")

REASONING = {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "secret"}


def _message(text: str, *, phase: str | None = None, **fields: Any) -> dict[str, Any]:
    part = {"type": "output_text", "text": text, "annotations": []}
    item = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed"}
    return {**item, "content": [part], **({"phase": phase} if phase else {}), **fields}


def _function_call(
    call_id: str = "call_1", name: str = "t", arguments: str = "{}", **f: Any
) -> Any:
    item = {"id": f"fc_{call_id}", "type": "function_call", "call_id": call_id, "name": name}
    return {**item, "arguments": arguments, "status": "completed", **f}


def _response(*output: Any, status: str = "completed", **fields: Any) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": MODEL,
        "status": status,
        "output": list(output),
        "error": None,
        "incomplete_details": None,
        "usage": {
            "input_tokens": 3,
            "output_tokens": 4,
            "total_tokens": 7,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 1},
        },
        **fields,
    }


def _sse(*events: dict[str, Any]) -> bytes:
    return b"".join(
        f"event: {e['type']}\ndata: {json.dumps({'sequence_number': n, **e})}\n\n".encode()
        for n, e in enumerate(events)
    )


def _events(response: dict[str, Any], *, deltas: bool = True) -> bytes:
    """The events OpenAI sends for ``response``, each text split in two."""
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": {**response, "output": []}}
    ]
    for index, item in enumerate(response["output"]):
        events.append({"type": "response.output_item.added", "output_index": index, "item": item})
        for part in item.get("content", []) if deltas and item["type"] == "message" else []:
            text = part.get("text") or part.get("refusal")
            kind = "output_text" if "text" in part else "refusal"
            for piece in (text[:2], text[2:]):
                delta = {"output_index": index, "content_index": 0, "item_id": "m", "delta": piece}
                events.append({"type": f"response.{kind}.delta", **delta})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": f"response.{response['status']}", "response": response})
    return _sse(*events)


def _reply(mock: HTTPXMock, response: dict[str, Any], *, stream: bool, **kwargs: Any) -> None:
    if stream:
        mock.add_response(
            headers={"content-type": "text/event-stream"}, content=_events(response, **kwargs)
        )
    else:
        mock.add_response(json=response)


def _client(**kwargs: Any) -> OpenAIResponsesClient:
    return OpenAIResponsesClient(api_key="k", base_url=BASE, max_retries=0, **kwargs)


def _request(*messages: ChatMessage, **kwargs: Any) -> ChatRequest:
    return ChatRequest(messages=list(messages) or [USER], **{"model": MODEL, **kwargs})


async def _call(
    client: OpenAIResponsesClient, request: ChatRequest, *, stream: bool
) -> tuple[str, ChatResponse]:
    """All the text, and the response (its last chunk when streamed)."""
    if not stream:
        response = await client.complete(request)
        return response.message.content, response
    chunks = [chunk async for chunk in client.stream(request)]
    assert all(c.finish_reason == "in_progress" for c in chunks[:-1])
    return "".join(c.message.content for c in chunks), chunks[-1]


def _bodies(mock: HTTPXMock) -> list[dict[str, Any]]:
    return [json.loads(r.content) for r in mock.get_requests()]


both = pytest.mark.parametrize("stream", [False, True])


def test_it_is_an_llm_client() -> None:
    assert isinstance(_client(), LLMClient)


# --- request -------------------------------------------------------------------


async def test_every_request_field_is_translated(httpx_mock: HTTPXMock) -> None:
    _reply(httpx_mock, _response(_message("ok")), stream=False)
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    await _client().complete(
        _request(
            ChatMessage(role="system", content="be brief"),
            USER,
            max_tokens=50,
            reasoning_effort="high",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": schema, "strict": True},
            },
            tools=[
                {
                    "type": "function",
                    "function": {"name": "t", "description": "d", "parameters": schema},
                },
                {"type": "web_search"},
            ],
            tool_choice={"type": "function", "function": {"name": "t"}},
        )
    )
    request = httpx_mock.get_requests()[0]
    assert str(request.url) == f"{BASE}/responses"
    assert _bodies(httpx_mock)[0] == {
        "model": MODEL,
        "input": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 50,
        "reasoning": {"effort": "high"},
        "text": {
            "format": {"type": "json_schema", "name": "out", "schema": schema, "strict": True}
        },
        "tools": [
            {
                "type": "function",
                "strict": False,
                "name": "t",
                "description": "d",
                "parameters": schema,
            },
            {"type": "web_search"},
        ],
        "tool_choice": {"type": "function", "name": "t"},
    }


async def test_a_request_can_offer_tools_and_forbid_calling_them(httpx_mock: HTTPXMock) -> None:
    _reply(httpx_mock, _response(_message("ok")), stream=False)
    tools = [{"type": "function", "function": {"name": "t"}}]
    await _client().complete(_request(tools=tools, tool_choice="none"))
    [body] = _bodies(httpx_mock)
    assert body["tool_choice"] == "none"
    assert body["tools"]


@pytest.mark.parametrize(
    ("model", "fields", "expected"),
    [
        (MODEL, {}, None),
        ("gpt-5.4", {}, None),
        (MODEL, {"temperature": 0.0}, 0.0),
        ("local-model", {}, 0.0),
        ("local-model", {"temperature": None}, None),
    ],
)
def test_temperature(model: str, fields: dict[str, Any], expected: float | None) -> None:
    body = _client()._build_body(_request(model=model, **fields), model=model)
    assert body.get("temperature") == expected


@pytest.mark.parametrize(
    ("model", "option", "asked"),
    [
        (MODEL, None, True),
        ("my-deployment", None, False),
        ("my-deployment", True, True),
        (MODEL, False, False),
    ],
)
def test_when_encrypted_reasoning_is_asked_for(
    model: str, option: bool | None, asked: bool
) -> None:
    body = _client(replay_reasoning=option)._build_body(_request(model=model), model=model)
    assert ("include" in body) is asked


def test_history_without_provider_items_is_rebuilt() -> None:
    """Calls from another client, single (id on the message) and several (id on each)."""
    body = _client()._build_body(
        _request(
            ChatMessage(
                role="assistant",
                content="",
                tool_call_id="a",
                tool_calls=[ToolCall(name="t", args={"x": 1})],
            ),
            ChatMessage(role="tool", content="r", tool_call_id="a", name="t"),
            ChatMessage(role="assistant", content="ok \ud800"),
        ),
        model=MODEL,
    )
    assert body["input"] == [
        {"type": "function_call", "call_id": "a", "name": "t", "arguments": '{"x": 1}'},
        {"type": "function_call_output", "call_id": "a", "output": "r"},
        {"role": "assistant", "content": "ok \\ud800"},
    ]


@pytest.mark.parametrize("before", [[], [_function_call()]])
def test_reasoning_with_nothing_after_it_is_not_sent_back(before: list[Any]) -> None:
    blank = ChatMessage(role="assistant", content="", provider_items=[*before, REASONING])
    assert _client()._build_body(_request(blank, USER), model=MODEL)["input"] == [
        {"role": "user", "content": "hi"}
    ]


def test_items_that_do_not_match_the_turns_calls_are_not_sent_back() -> None:
    turn = ChatMessage(role="assistant", content="hi", provider_items=[_function_call()])
    assert _client()._build_body(_request(turn), model=MODEL)["input"] == [
        {"role": "assistant", "content": "hi"}
    ]


def test_surrogates_in_replayed_items_are_escaped() -> None:
    turn = ChatMessage(role="assistant", content="", provider_items=[_message("a\ud800")])
    (item,) = _client()._build_body(_request(turn), model=MODEL)["input"]
    assert item["content"][0]["text"] == "a\\ud800"


# --- response ------------------------------------------------------------------


@both
@pytest.mark.parametrize(
    ("response", "text", "finish"),
    [
        (_response(REASONING, _message("hello")), "hello", "stop"),
        (_response(_message("one"), _message("two")), "one\n\ntwo", "stop"),
        (
            _response(
                _message("musing", phase="commentary"), _message("yes", phase="final_answer")
            ),
            "yes",
            "stop",
        ),
        (
            _response(
                _message("", content=[{"type": "refusal", "refusal": "I can't"}]),
            ),
            "I can't",
            "content_filter",
        ),
        (
            _response(
                _message("cut"),
                status="incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            ),
            "cut",
            "length",
        ),
        (
            _response(
                _message("cut"),
                status="incomplete",
                incomplete_details={"reason": "content_filter"},
            ),
            "cut",
            "content_filter",
        ),
    ],
    ids=["text", "two-messages", "commentary", "refusal", "length", "filtered"],
)
async def test_text_and_finish_reason(
    httpx_mock: HTTPXMock, stream: bool, response: dict[str, Any], text: str, finish: str
) -> None:
    _reply(httpx_mock, response, stream=stream)
    got, last = await _call(_client(), _request(), stream=stream)
    assert got == text
    assert last.finish_reason == finish
    assert last.usage.model_dump() == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
    }


@both
async def test_tool_calls_and_the_commentary_before_them(
    httpx_mock: HTTPXMock, stream: bool
) -> None:
    calls = [_function_call("c1", arguments='{"x": 1}'), _function_call("c2", "u")]
    _reply(
        httpx_mock,
        _response(REASONING, _message("Looking", phase="commentary"), *calls),
        stream=stream,
    )
    text, last = await _call(_client(), _request(), stream=stream)
    assert text == "Looking"
    assert last.finish_reason == "tool_calls"
    assert last.message.tool_calls == [
        ToolCall(name="t", args={"x": 1}),
        ToolCall(name="u", args={}),
    ]


@both
async def test_commentary_beside_streamed_text_is_kept(httpx_mock: HTTPXMock, stream: bool) -> None:
    output = [_message("musing", phase="commentary"), _message("answering"), _function_call()]
    _reply(httpx_mock, _response(*output), stream=stream)
    text, _ = await _call(_client(), _request(), stream=stream)
    assert text == ("answering\n\nmusing" if stream else "musing\n\nanswering")


@both
async def test_all_text_before_a_tool_call_is_kept(httpx_mock: HTTPXMock, stream: bool) -> None:
    output = [_message("one"), _message("two", phase="final_answer"), _function_call()]
    _reply(httpx_mock, _response(*output), stream=stream)
    assert (await _call(_client(), _request(), stream=stream))[0] == "one\n\ntwo"


async def test_a_refusal_is_streamed(httpx_mock: HTTPXMock) -> None:
    refusal = _message("", content=[{"type": "refusal", "refusal": "I can't"}])
    _reply(httpx_mock, _response(refusal), stream=True)
    chunks = [c.message.content async for c in _client().stream(_request())]
    assert chunks == ["I ", "can't", ""]


@both
@pytest.mark.parametrize(
    ("content", "text"),
    [
        (None, ""),
        ([], ""),
        ([{"type": "output_text"}], ""),
        ([{"type": "refusal", "refusal": None}], ""),
        ([{"type": "output_text", "text": "hi"}, {"type": "output_text"}], "hi"),
    ],
)
async def test_a_message_that_lacks_text_is_not_sent_back(
    httpx_mock: HTTPXMock, stream: bool, content: Any, text: str
) -> None:
    output = [REASONING, _message("", content=content), _function_call()]
    _reply(httpx_mock, _response(*output), stream=stream, deltas=False)
    got, last = await _call(_client(), _request(), stream=stream)
    assert got == text
    assert last.message.tool_calls
    assert last.message.provider_items is None


async def test_a_refusal_is_sent_back(httpx_mock: HTTPXMock) -> None:
    refusal = _message("", content=[{"type": "refusal", "refusal": "I can't"}])
    _reply(httpx_mock, _response(REASONING, refusal), stream=False)
    response = await _client().complete(_request())
    assert response.message.provider_items == [REASONING, refusal]


async def test_replay_can_be_turned_off(httpx_mock: HTTPXMock) -> None:
    _reply(httpx_mock, _response(REASONING, _message("a")), stream=False)
    response = await _client(replay_reasoning=False).complete(_request())
    assert response.message.provider_items is None


async def test_stopping_early_closes_the_connection(httpx_mock: HTTPXMock) -> None:
    class Body(httpx2.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _events(_response(_message("hello")))

        async def aclose(self) -> None:
            self.closed = True

    body = Body()
    headers = {"content-type": "text/event-stream"}
    httpx_mock.add_callback(lambda _: httpx2.Response(200, headers=headers, stream=body))
    async with aclosing(_client().stream(_request())) as chunks:  # type: ignore[type-var]
        async for _ in chunks:
            break
        assert not body.closed
    assert body.closed


COMMENTARY = _message("OK, checking.", phase="commentary")
FINAL = _message("OK", phase="final_answer")


@pytest.mark.parametrize(
    ("deltas", "announced", "output", "rest"),
    [
        (
            [(0, "a"), (1, "OK\n"), (2, "OK\n")],
            [1, 2],
            [_message("a"), {**FINAL, "phase": "commentary"}, FINAL],
            "\n\nOK\n",
        ),
        ([(0, "he")], [], [_message("hello")], ""),
        ([(0, "Hello")], [], [_message("hello!")], ""),
        ([(1, "b")], [], [_message("a"), _message("b"), _function_call()], ""),
        ([(0, "OK, checking."), (1, "OK")], [0], [COMMENTARY, FINAL, _function_call()], "+"),
        ([(0, "OK, "), (1, "OK")], [0], [COMMENTARY, FINAL, _function_call()], "\n\nOK, "),
        ([(0, "OK, checking."), (1, "OK")], [0], [COMMENTARY, FINAL], ""),
        ([(0, "OK, checking.")], [0], [COMMENTARY, FINAL], "OK"),
        ([(0, "OK, checking.")], [0], [_function_call()], "OK, checking."),
        ([(0, "OK"), (1, "OK\n")], [0], [{**FINAL, "phase": "commentary"}, FINAL], ""),
        ([(0, "a"), (1, "OK")], [1], [_message("a"), FINAL], "\n\nOK"),
        ([(0, "OK"), (1, "OK")], [1], [FINAL, FINAL], "\n\nOK"),
        ([(0, "a"), (1, "OK")], [1], [_message("OK\n", phase="final_answer")], "\n\nOK"),
        ([(1, "OK, checking.")], [1], [_message("a"), COMMENTARY, _function_call()], "a+"),
        ([(0, "a"), (1, "  OK\n")], [1], [_message("OK", phase="final_answer")], "\n\n  OK\n"),
        (
            [(0, "a"), (1, "b"), (2, "c"), (3, "b")],
            [1, 2, 3],
            [_message(text, phase="final_answer") for text in "bcb"],
            "\n\nb\n\nc\n\nb",
        ),
    ],
    ids=[
        "answer-and-note-announced-as-commentary",
        "cut-short",
        "other-words",
        "one-without-deltas",
        "commentary",
        "commentary-cut-short",
        "commentary-dropped",
        "answer-without-deltas",
        "commentary-missing-from-output",
        "commentary-in-the-words-of-the-answer",
        "answer-announced-as-commentary",
        "same-answer-announced-as-commentary",
        "untrimmed-answer-announced-as-commentary",
        "only-commentary-has-deltas",
        "spaces-around-an-answer-announced-as-commentary",
        "answers-announced-as-commentary-in-order",
    ],
)
async def test_the_last_chunk_adds_only_what_was_held_back(
    httpx_mock: HTTPXMock,
    deltas: list[tuple[int, str]],
    announced: list[int],
    output: list[Any],
    rest: str,
) -> None:
    """``+`` stands for the commentary; ``announced`` lists what the server calls that."""
    events: list[dict[str, Any]] = []
    for n, text in deltas:
        if n in announced:
            added = {"type": "response.output_item.added", "output_index": n}
            events.append({**added, "item": COMMENTARY})
        events.append({"type": "response.output_text.delta", "output_index": n, "delta": text})
    body = _sse(*events, {"type": "response.completed", "response": _response(*output)})
    httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=body)
    _, last = await _call(_client(), _request(), stream=True)
    assert last.message.content == rest.replace("+", "\n\nOK, checking.")


async def test_a_finished_item_needs_no_index(httpx_mock: HTTPXMock) -> None:
    body = _sse(
        {"type": "response.output_text.delta", "output_index": 0, "delta": "hello"},
        {"type": "response.output_item.done", "item": _message("hello")},
        {"type": "response.completed", "response": _response(_message("hello"))},
    )
    httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=body)
    assert (await _call(_client(), _request(), stream=True))[0] == "hello"


@pytest.mark.parametrize("index", [{}, {"output_index": None}])
async def test_unannounced_text_without_an_index_is_streamed(
    httpx_mock: HTTPXMock, index: dict[str, None]
) -> None:
    body = _sse(
        {"type": "response.output_text.delta", "delta": "hel", **index},
        {"type": "response.output_text.delta", "delta": "lo", **index},
        {"type": "response.completed", "response": _response(_message("hello"))},
    )
    httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=body)
    chunks = [chunk.message.content async for chunk in _client().stream(_request())]
    assert chunks == ["hel", "lo", ""]


# Each entry is one way a compatible server departs from OpenAI's events.
Events = list[dict[str, Any]]
Departure = Callable[[Events], Events]


def _each(kind: str, change: Callable[[dict[str, Any]], Any] | None) -> Departure:
    """Change every event of one kind, or leave them all out."""

    def depart(events: Events) -> Events:
        for event in events:
            if kind in event["type"] and change:
                change(event)
        return [event for event in events if change or kind not in event["type"]]

    return depart


def _index(number: Callable[[int], int]) -> Callable[[dict[str, Any]], Any]:
    return lambda event: event.update(output_index=number(event["output_index"]))


def _item(change: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
    return lambda event: event.update(item=change(event["item"]))


def _output(change: Callable[[dict[str, Any]], Any]) -> Departure:
    def depart(events: Events) -> Events:
        output = events[-1]["response"]["output"]
        output[:] = [change(i) if i["type"] == "message" else i for i in output]
        return events

    return depart


def _swap(first: str, second: str) -> Departure:
    """Swap each pair of neighbours of these kinds."""

    def depart(events: Events) -> Events:
        n = 0
        while n + 1 < len(events):
            if first in events[n]["type"] and second in events[n + 1]["type"]:
                events[n : n + 2] = events[n + 1], events[n]
                n += 1
            n += 1
        return events

    return depart


def _announce_next_early(events: Events) -> Events:
    """Announce each item before the last piece of the message before it."""
    for n in range(2, len(events)):
        if "item.added" in events[n]["type"] and ".delta" in events[n - 2]["type"]:
            events.insert(n - 2, events.pop(n))
    return events


def _announce_again(events: Events) -> Events:
    """Repeat each announcement after the first piece of its message."""
    again: Events = []
    for before, event in itertools.pairwise([{"type": ""}, *events]):
        again += [event, before] if "item.added" in before["type"] else [event]
    return again


def _others_inside(events: Events) -> Events:
    """Send each item that follows a message after the first piece of that message."""
    moved: Events = []
    piece = 0
    for event in events:
        other = event.get("item", {"type": "message"})["type"] != "message"
        if other and piece:
            moved.insert(piece, event)
            piece += 1
            continue
        moved.append(event)
        if ".delta" in event["type"] and ".delta" not in moved[-2]["type"]:
            piece = len(moved)
    return moved


NUMBERING: dict[str, Callable[[dict[str, Any]], Any]] = {
    "no-index": lambda event: event.pop("output_index"),
    "one-index": _index(lambda _: 0),
    "later-index": _index(lambda n: n + 1),
    "earlier-index": _index(lambda n: n - 1),
}
MESSAGES: dict[str, Callable[[dict[str, Any]], Any]] = {
    "no-phase": lambda i: {k: v for k, v in i.items() if k != "phase"},
    "no-content": lambda i: {k: v for k, v in i.items() if k != "content"},
    "null-content": lambda i: {**i, "content": None},
    "empty-content": lambda i: {**i, "content": []},
    "null-text": lambda i: {**i, "content": [{"type": "output_text", "text": None}]},
}
ITEMS = {
    **NUMBERING,
    "no-item": lambda event: event.pop("item"),
    "null-item": _item(lambda _: None),
    "empty-item": _item(lambda _: {}),
    **{name: _item(change) for name, change in MESSAGES.items()},
}
EMPTY_DELTA = {"type": "response.output_text.delta", "output_index": 0, "delta": ""}
DEPARTURES: dict[str, Departure] = {
    "none": lambda events: events,
    **{f"every-{name}": _each("output_", change) for name, change in NUMBERING.items()},
    **{f"delta-{name}": _each(".delta", change) for name, change in NUMBERING.items()},
    **{f"added-{name}": _each("item.added", change) for name, change in ITEMS.items()},
    **{f"done-{name}": _each("item.done", change) for name, change in ITEMS.items()},
    **{f"output-{name}": _output(change) for name, change in MESSAGES.items()},
    "added-all-commentary": _each("item.added", _item(lambda i: {**i, "phase": "commentary"})),
    "added-all-final": _each("item.added", _item(lambda i: {**i, "phase": "final_answer"})),
    "output-all-final": _output(lambda i: {**i, "phase": "final_answer"}),
    "output-empty": _each("completed", lambda e: e["response"].update(output=[])),
    "output-without-reasoning": _each(
        "completed",
        lambda e: e["response"].update(
            output=[i for i in e["response"]["output"] if i["type"] != "reasoning"]
        ),
    ),
    "null-usage-counts": _each(
        "completed", lambda e: e["response"].update(usage=dict.fromkeys(e["response"]["usage"]))
    ),
    "no-added": _each("item.added", None),
    "no-done": _each("item.done", None),
    "no-items": _each("output_item", None),
    "done-calls-only": lambda events: [
        e for e in events if "item.done" not in e["type"] or e["item"]["type"] != "message"
    ],
    "added-first": lambda events: sorted(events, key=lambda e: "item.added" not in e["type"]),
    "added-early": _announce_next_early,
    "added-late": _swap("item.added", ".delta"),
    "added-again": _announce_again,
    "added-twice": lambda events: [
        e for event in events for e in [event] * (1 + ("item.added" in event["type"]))
    ],
    "done-early": _swap(".delta", "item.done"),
    "done-late": _swap("item.done", "item.added"),
    "done-last": lambda events: sorted(
        events, key=lambda e: ("item.done" in e["type"]) + 2 * ("completed" in e["type"])
    ),
    "done-twice": lambda events: [
        e for event in events for e in [event] * (1 + ("item.done" in event["type"]))
    ],
    "others-inside": _others_inside,
    "empty-deltas": lambda events: [
        e
        for event in events
        for e in ([event, EMPTY_DELTA] if "item.added" in event["type"] else [event])
    ],
    # The finished text is trimmed, its deltas are not.
    "trimmed": _each(".delta", lambda e: e.update(delta=e["delta"].replace(".", ".\n"))),
}
OUTPUT_WITHOUT_TEXT = [f"output-{name}" for name in MESSAGES if name != "no-phase"]
# With these the events do not say which text is commentary, or the output says that none is.
UNMARKED = (
    *(f"delta-{name}" for name in NUMBERING),
    *(f"added-{name}" for name in ITEMS if not name.endswith(("content", "text"))),
    *("added-all-final", "no-added", "no-items", "added-late"),
    *("output-no-phase", "output-all-final"),
)
NOTE = _message("Let me check.", phase="commentary")
ANSWER = _message("Done.", phase="final_answer")
OUTPUTS = {
    "text": [_message("One.")],
    "reasoning": [REASONING, _message("One.")],
    "two": [REASONING, _message("One."), _message("Two.")],
    "call-between": [_message("One."), _function_call(), _message("Two.")],
    "calls-between": [_message("One."), *[_function_call()] * 2, _message("Two.")],
    "note-and-answer": [REASONING, NOTE, ANSWER],
    "note-first": [NOTE, ANSWER],
    "note-between": [ANSWER, NOTE, _message("More.", phase="final_answer")],
    "note-with-two-answers": [NOTE, ANSWER, _message("More.", phase="final_answer")],
    "same-words": [_message("Done.", phase="commentary"), ANSWER],
    "note-and-call": [REASONING, NOTE, _function_call()],
    "two-notes-and-call": [
        NOTE,
        _message("Found it.", phase="commentary"),
        _message("Done."),
        _function_call(),
    ],
    "all": [NOTE, REASONING, ANSWER, _function_call()],
    "two-answers": [ANSWER, _message("More.", phase="final_answer")],
}


def _departing(output: list[Any], departure: str, texts: dict[int, str]) -> bytes:
    """The events for ``output``, with ``texts`` streamed in two pieces each."""
    events: Events = []
    for n, item in enumerate(output):
        events.append({"type": "response.output_item.added", "output_index": n, "item": item})
        delta = {"type": "response.output_text.delta", "output_index": n}
        text = texts.get(n, "")
        events += [{**delta, "delta": piece} for piece in (text[:2], text[2:]) if piece]
        events.append({"type": "response.output_item.done", "output_index": n, "item": item})
    events.append({"type": "response.completed", "response": _response(*output)})
    return _sse(*DEPARTURES[departure](copy.deepcopy(events)))


async def _both_ways(
    mock: HTTPXMock, output: list[Any], departure: str, texts: dict[int, str]
) -> tuple[list[str], list[str]]:
    """The messages ``stream()`` gives, and those ``complete()`` gives for ``output``."""
    content = _departing(output, departure, texts)
    mock.add_response(headers={"content-type": "text/event-stream"}, content=content)
    mock.add_response(json=_response(*output))
    streamed, last = await _call(_client(), _request(), stream=True)
    text, complete = await _call(_client(), _request(), stream=False)
    assert last.message.tool_calls == complete.message.tool_calls
    return [part.strip() for part in streamed.split("\n\n")], text.split("\n\n")


def _all_texts(output: list[Any]) -> dict[int, str]:
    return {n: i["content"][0]["text"] for n, i in enumerate(output) if i["type"] == "message"}


@pytest.mark.parametrize("departure", DEPARTURES)
async def test_one_departure_never_repeats_or_loses_text(
    httpx_mock: HTTPXMock, departure: str
) -> None:
    for name, output in OUTPUTS.items():
        texts = _all_texts(output)
        got, expected = await _both_ways(httpx_mock, output, departure, texts)
        if not any(item.get("phase") == "commentary" for item in output):
            assert got == expected, name
        elif departure in UNMARKED:
            # Commentary cannot be left out; it must still come once.
            assert sorted(got) in (sorted(expected), sorted(texts.values())), name
        else:
            assert sorted(got) == sorted(expected), name


@pytest.mark.parametrize("departure", [d for d in DEPARTURES if d not in OUTPUT_WITHOUT_TEXT])
async def test_a_server_that_streams_no_text(httpx_mock: HTTPXMock, departure: str) -> None:
    for name, output in OUTPUTS.items():
        got, expected = await _both_ways(httpx_mock, output, departure, {})
        assert got in (expected, [*_all_texts(output).values()] * (departure in UNMARKED)), name


@pytest.mark.parametrize("departure", DEPARTURES)
@pytest.mark.parametrize("cut", ["every-end", "first"])
async def test_text_that_was_not_streamed_is_not_guessed(
    httpx_mock: HTTPXMock, departure: str, cut: str
) -> None:
    for name, output in OUTPUTS.items():
        texts = {n: text[:-1] for n, text in _all_texts(output).items()}
        if cut == "first":
            texts = _all_texts(output)
            del texts[min(texts)]
        got, expected = await _both_ways(httpx_mock, output, departure, texts)
        if got != expected:  # Not all of it in the last chunk, so only what was streamed.
            streamed = Counter(text.strip() for text in texts.values())
            assert not Counter(filter(None, got)) - streamed, name


@pytest.mark.parametrize("departure", ["none", "every-one-index", "every-no-index"])
async def test_the_answer_after_commentary_is_streamed(
    httpx_mock: HTTPXMock, departure: str
) -> None:
    output = [NOTE, ANSWER]
    content = _departing(output, departure, _all_texts(output))
    httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=content)
    chunks = [chunk.message.content async for chunk in _client().stream(_request())]
    assert chunks == ["Do", "ne.", ""]


async def test_commentary_the_server_does_not_announce_is_sent_once(httpx_mock: HTTPXMock) -> None:
    delta = {"type": "response.output_text.delta", "output_index": 0, "delta": "OK, checking."}
    done = {
        "type": "response.completed",
        "response": _response(REASONING, COMMENTARY, _function_call()),
    }
    headers = {"content-type": "text/event-stream"}
    httpx_mock.add_response(headers=headers, content=_sse(delta, done))
    assert (await _call(_client(), _request(), stream=True))[0] == "OK, checking."


async def test_a_stream_without_deltas_still_gives_the_text(httpx_mock: HTTPXMock) -> None:
    _reply(httpx_mock, _response(_message("hello")), stream=True, deltas=False)
    assert (await _call(_client(), _request(), stream=True))[0] == "hello"


async def test_output_missing_from_the_last_event_comes_from_the_items(
    httpx_mock: HTTPXMock,
) -> None:
    body = _sse(
        {"type": "response.output_item.done", "output_index": 0, "item": _function_call()},
        {"type": "response.completed", "response": _response()},
    )
    httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=body)
    _, last = await _call(_client(), _request(), stream=True)
    assert last.message.tool_calls == [ToolCall(name="t", args={})]


# --- errors --------------------------------------------------------------------


@both
@pytest.mark.parametrize(
    ("status", "error", "type_"),
    [
        (400, {"message": "bad", "code": "x"}, "BadRequestError"),
        (400, {"message": "too long", "code": "context_length_exceeded"}, "ContextLengthExceeded"),
        (429, {"message": "slow down"}, "RateLimitError"),
    ],
)
async def test_http_errors(
    httpx_mock: HTTPXMock, stream: bool, status: int, error: dict[str, Any], type_: str
) -> None:
    httpx_mock.add_response(status_code=status, json={"error": error})
    with pytest.raises(LLMError) as exc:
        await _call(_client(), _request(), stream=stream)
    assert exc.value.context["type"] == type_
    assert exc.value.context["model"] == MODEL
    assert error["message"] in exc.value.message


@both
@pytest.mark.parametrize(
    ("code", "type_"),
    [("server_error", "ResponseFailed"), ("context_length_exceeded", "ContextLengthExceeded")],
)
async def test_a_failed_response_raises(
    httpx_mock: HTTPXMock, stream: bool, code: str, type_: str
) -> None:
    failed = _response(status="failed", error={"code": code, "message": "it broke"})
    _reply(httpx_mock, failed, stream=stream)
    with pytest.raises(LLMError, match="it broke") as exc:
        await _call(_client(), _request(), stream=stream)
    assert exc.value.context["type"] == type_
    assert exc.value.context["code"] == code
    assert exc.value.context.get("phase") == ("stream" if stream else None)


async def test_a_cancelled_response_raises(httpx_mock: HTTPXMock) -> None:
    _reply(httpx_mock, _response(_message("part"), status="cancelled"), stream=False)
    with pytest.raises(LLMError) as exc:
        await _client().complete(_request())
    assert exc.value.context["type"] == "ResponseFailed"


async def test_an_error_while_streaming_names_the_phase(httpx_mock: HTTPXMock) -> None:
    body = _sse({"type": "response.output_text.delta", "output_index": 0, "delta": "a"})
    data = b'data: {"error": {"message": "down"}}\n\n'
    httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=body + data)
    with pytest.raises(LLMError, match="down") as exc:
        await _call(_client(), _request(), stream=True)
    assert exc.value.context["phase"] == "stream"


@both
@pytest.mark.parametrize("item", [{}, {"id": "z"}, _function_call(call_id="")])
async def test_malformed_output_items(httpx_mock: HTTPXMock, stream: bool, item: Any) -> None:
    body = json.dumps({"type": "response.completed", "response": _response(item)})
    if stream:
        headers = {"content-type": "text/event-stream"}
        httpx_mock.add_response(headers=headers, content=f"data: {body}\n\n".encode())
    else:
        httpx_mock.add_response(json=_response(item))
    with pytest.raises(LLMError) as exc:
        await _call(_client(), _request(), stream=stream)
    assert exc.value.context["type"] == "MalformedResponse"
    assert exc.value.context.get("phase") == ("stream" if stream else None)


@both
async def test_connection_errors(httpx_mock: HTTPXMock, stream: bool) -> None:
    httpx_mock.add_exception(httpx2.ConnectError("no route"))
    with pytest.raises(LLMError) as exc:
        await _call(_client(), _request(), stream=stream)
    assert exc.value.context["type"] == "APIConnectionError"


@both
async def test_a_call_with_all_its_arguments_survives_the_output_limit(
    httpx_mock: HTTPXMock, stream: bool
) -> None:
    whole = _response(
        _function_call(arguments='{"x":1}'),
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    _reply(httpx_mock, whole, stream=stream)
    _, response = await _call(_client(), _request(), stream=stream)
    assert [call.args for call in response.message.tool_calls or []] == [{"x": 1}]


@both
async def test_a_call_without_arguments_runs_when_it_is_complete(
    httpx_mock: HTTPXMock, stream: bool
) -> None:
    _reply(httpx_mock, _response(_function_call(arguments="")), stream=stream)
    _, response = await _call(_client(), _request(), stream=stream)
    assert [call.args for call in response.message.tool_calls or []] == [{}]


@both
@pytest.mark.parametrize("fields", [{"status": "incomplete"}, {"arguments": ""}])
async def test_a_call_cut_by_the_output_limit_never_runs(
    httpx_mock: HTTPXMock, stream: bool, fields: dict[str, str]
) -> None:
    cut = _response(
        _function_call(**fields),
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    _reply(httpx_mock, cut, stream=stream)
    with pytest.raises(LLMError) as exc:
        await _call(_client(), _request(), stream=stream)
    assert exc.value.context["type"] == "IncompleteToolCall"
    assert exc.value.context.get("phase") == ("stream" if stream else None)


@both
@pytest.mark.parametrize("arguments", ["", '{"x":1}'])
async def test_only_the_last_call_can_be_cut(
    httpx_mock: HTTPXMock, stream: bool, arguments: str
) -> None:
    calls = _response(
        _function_call(arguments=""),
        _function_call(arguments=arguments),
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    _reply(httpx_mock, calls, stream=stream)
    if not arguments:
        with pytest.raises(LLMError) as exc:
            await _call(_client(), _request(), stream=stream)
        assert exc.value.context["type"] == "IncompleteToolCall"
        return
    _, response = await _call(_client(), _request(), stream=stream)
    assert [call.args for call in response.message.tool_calls or []] == [{}, {"x": 1}]


@both
@pytest.mark.parametrize("arguments", ['{"x"', "[]", "[" * 100])
async def test_bad_tool_arguments(httpx_mock: HTTPXMock, stream: bool, arguments: str) -> None:
    _reply(httpx_mock, _response(_function_call(arguments=arguments)), stream=stream)
    with pytest.raises(LLMError) as exc:
        await _call(_client(), _request(), stream=stream)
    assert exc.value.context["type"] == "MalformedResponse"
    if arguments == "[]":
        assert exc.value.context["tool_call_id"] == "call_1"


@pytest.mark.parametrize(
    ("stream", "content_type", "body", "type_"),
    [
        (False, "text/plain", b"upstream busy", "NonJsonProviderBody"),
        (False, "application/json", b"not json", "NonJsonProviderBody"),
        (False, "application/json", b'{"a": "\xff"}', "UndecodableProviderBody"),
        (False, "application/json", b"{}", "MalformedResponse"),
        (False, "application/json", b'{"error": {"message": "no"}}', "ErrorEnvelopeProviderBody"),
        (
            False,
            "application/json",
            b'{"error": "context_length_exceeded"}',
            "ContextLengthExceeded",
        ),
        (
            False,
            "application/json",
            b'{"status": "error", "error": "context_length_exceeded"}',
            "ContextLengthExceeded",
        ),
        (True, "text/plain", b"upstream busy", "NonStreamProviderBody"),
        (True, "text/event-stream", b"data: nope\n\n", "NonJsonProviderBody"),
        (True, "text/event-stream", b"", "IncompleteStream"),
        (True, "text/event-stream", _sse({"type": "error", "message": "x", "code": "y"}), None),
    ],
)
async def test_unreadable_bodies(
    httpx_mock: HTTPXMock, stream: bool, content_type: str, body: bytes, type_: str | None
) -> None:
    httpx_mock.add_response(headers={"content-type": content_type}, content=body)
    with pytest.raises(LLMError) as exc:
        await _call(_client(), _request(), stream=stream)
    if type_ is not None:
        assert exc.value.context["type"] == type_
    assert exc.value.context.get("phase") == ("stream" if stream else None)


# --- in the loop ---------------------------------------------------------------


def _loop(client: OpenAIResponsesClient, *, stream: bool, **kwargs: Any) -> AgentLoop:
    registry = Registry()
    registry.register(FakeTool("t"))
    registry.register(FakeTool("u"))
    return AgentLoop(
        llm=client,
        registry=registry,
        prompts=PromptSections(persona="p"),
        model=MODEL,
        stream=stream,
        **{"safety": SafetyConfig(), "tool_mode": ToolMode.NATIVE, **kwargs},
    )


@both
async def test_a_run_sends_reasoning_back_with_openais_own_ids(
    httpx_mock: HTTPXMock, stream: bool
) -> None:
    later = {**REASONING, "id": "rs_2", "encrypted_content": "secret 2"}
    first = [REASONING, _function_call("c1")]
    second = [later, _function_call("c2"), _function_call("c3", "u")]
    for response in (_response(*first), _response(*second), _response(_message("done"))):
        _reply(httpx_mock, response, stream=stream)

    events: list[AgentEvent] = [e async for e in _loop(_client(), stream=stream).run([USER])]

    assert isinstance(events[-1], FinalEvent) and events[-1].text == "done"
    tokens = [e.text for e in events if isinstance(e, TokenEvent)]
    assert tokens == (["do", "ne"] if stream else [])
    sent = _bodies(httpx_mock)[2]["input"][2:]
    assert [i for i in sent if i["type"] != "function_call_output"] == first + second
    assert [i["call_id"] for i in sent if i["type"] == "function_call_output"] == ["c1", "c2", "c3"]


@pytest.mark.parametrize(
    ("options", "first"),
    [
        ({"tool_mode": ToolMode.JSON}, "not an envelope"),
        (
            {"tool_mode": ToolMode.JSON},
            '{"thought": "t", "action": "tool", "tool_name": "t", "tool_args": {}}',
        ),
        ({"safety": SafetyConfig(require_tool_before_final=True)}, "too soon"),
    ],
    ids=["parser-retry", "tool-call-as-text", "tool-required"],
)
async def test_turns_without_native_calls_keep_their_reasoning(
    httpx_mock: HTTPXMock, options: dict[str, Any], first: str
) -> None:
    turn = [REASONING, _message(first)]
    _reply(httpx_mock, _response(*turn), stream=False)
    answer = '{"thought": "t", "action": "final", "answer": "a"}'
    _reply(httpx_mock, _response(_message(answer)), stream=False)
    [e async for e in _loop(_client(), stream=False, **options).run([USER])]
    assert _bodies(httpx_mock)[1]["input"][2:4] == turn


async def test_reasoning_without_its_encrypted_form_is_not_sent_back(httpx_mock: HTTPXMock) -> None:
    bare = {k: v for k, v in REASONING.items() if k != "encrypted_content"}
    _reply(httpx_mock, _response(bare, _function_call("c1")), stream=False)
    _reply(httpx_mock, _response(_message("done")), stream=False)
    [e async for e in _loop(_client(), stream=False).run([USER])]
    call, output = _bodies(httpx_mock)[1]["input"][2:]
    assert call["type"] == "function_call" and "id" not in call
    assert call["call_id"] == output["call_id"] != "c1"


def test_provider_items_are_never_stored() -> None:
    message = ChatMessage(role="assistant", content="a", provider_items=[REASONING])
    assert "provider_items" not in message.model_dump_json()
    assert "secret" not in repr(message)
    assert message.model_copy().provider_items == [REASONING]
