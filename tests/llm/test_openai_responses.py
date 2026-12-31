"""The Responses API client, on the real ``openai`` client over mocked HTTP (FR-005)."""

from __future__ import annotations

import copy
import itertools
import json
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
UNREADABLE = {**COMMENTARY, "content": [{"type": "output_text"}]}


@pytest.mark.parametrize(
    ("deltas", "done", "output", "rest"),
    [
        ([(0, "he")], [(0, _message("hello"))], [_message("hello")], "llo"),
        ([(0, "hello")], [], [REASONING, _message("hello")], ""),
        ([(0, "hello")], [(1, _message("hello"))], [REASONING, _message("hello")], ""),
        ([(0, "Hello")], [(0, _message("hello!"))], [_message("hello!")], ""),
        (
            [(0, "OK, ch"), (0, "ecking."), (1, "OK")],
            [],
            [COMMENTARY, FINAL, _function_call()],
            "+",
        ),
        (
            [(3, "OK, ch"), (4, "O")],
            [(3, COMMENTARY), (4, FINAL)],
            [COMMENTARY, FINAL, _function_call()],
            "K+",
        ),
        ([(0, "OK, checking."), (1, "OK")], [(0, COMMENTARY), (1, FINAL)], [COMMENTARY, FINAL], ""),
        ([(0, "OK, checking."), (1, "OK")], [], [COMMENTARY, FINAL], ""),
        ([(1, "OK")], [(0, UNREADABLE), (1, FINAL)], [UNREADABLE, FINAL], ""),
        ([(1, "OK")], [(0, COMMENTARY), (1, FINAL)], [COMMENTARY, FINAL, _function_call()], "+"),
        ([(1, "a"), (2, "ab")], [], [_message("a"), _message("ab")], ""),
        ([(0, "he")], [], [_message("hello")], "llo"),
        ([(1, "b")], [], [_message("a"), _message("b"), _function_call()], "\n\na"),
        (
            [(0, "a"), (1, "b")],
            [],
            [_message("a"), {**FINAL, "content": _message("b")["content"]}],
            "",
        ),
        ([(0, "O"), (1, "a")], [], [FINAL, _message("ab")], "b"),
        (
            [(0, "OK, checking."), (1, "OK")],
            [(1, COMMENTARY), (2, FINAL)],
            [COMMENTARY, FINAL, _function_call()],
            "+",
        ),
        (
            [(4, "x")],
            [(4, _message("x")), (3, _message("c")), (2, _message("b"))],
            [],
            "\n\nb\n\nc",
        ),
        ([(0, "a"), (0, "b")], [(0, _message("a")), (1, _message("b"))], [_message("a")], ""),
        (
            [(0, "a")],
            [(0, _message("a")), (0, _message("ab"))],
            [_message("a"), _message("ab")],
            "\n\nab",
        ),
        ([(0, "OK, checking."), (5, "O")], [], [COMMENTARY, FINAL], ""),
    ],
    ids=[
        "cut-short",
        "other-index",
        "items-disagree",
        "other-words",
        "commentary",
        "commentary-cut-short",
        "commentary-dropped",
        "commentary-dropped-without-items",
        "commentary-unreadable",
        "commentary-without-deltas",
        "shifted",
        "cut-short-without-items",
        "one-without-deltas",
        "unmarked-beside-final",
        "unmarked-cut-short",
        "commentary-other-index",
        "in-order",
        "one-index-for-all",
        "one-index-for-all-items",
        "commentary-dropped-other-index",
    ],
)
async def test_the_last_chunk_adds_only_what_was_not_streamed(
    httpx_mock: HTTPXMock,
    deltas: list[tuple[int, str]],
    done: list[tuple[int, Any]],
    output: list[Any],
    rest: str,
) -> None:
    """``+`` stands for the commentary, which the server announces as such."""
    prefix = "response.output_"
    events: list[dict[str, Any]] = []
    for n, text in deltas:
        if text.startswith("OK, "):
            events.append({"type": f"{prefix}item.added", "output_index": n, "item": COMMENTARY})
        events.append({"type": f"{prefix}text.delta", "output_index": n, "delta": text})
    events += [{"type": f"{prefix}item.done", "output_index": n, "item": i} for n, i in done]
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


# Each entry is one way a compatible server departs from OpenAI's events: the kind of
# event it changes, and how. The stream must still give the text ``complete()`` gives.
Change = Callable[[dict[str, Any]], Any]


def _without(key: str) -> Change:
    return lambda event: event.pop(key)


def _index(number: Callable[[int], int]) -> Change:
    return lambda event: event.update(output_index=number(event["output_index"]))


def _item(change: Callable[[dict[str, Any]], Any]) -> Change:
    return lambda event: event.update(item=change(event["item"]))


NUMBERING = {
    "no-index": _without("output_index"),
    "one-index": _index(lambda _: 0),
    "later-index": _index(lambda n: n + 1),
    "earlier-index": _index(lambda n: n - 1),
}
ITEMS = {
    **NUMBERING,
    "no-item": _without("item"),
    "null-item": _item(lambda _: None),
    "empty-item": _item(lambda _: {}),
    "no-phase": _item(lambda i: {k: v for k, v in i.items() if k != "phase"}),
    "no-content": _item(lambda i: {k: v for k, v in i.items() if k != "content"}),
    "null-content": _item(lambda i: {**i, "content": None}),
    "empty-content": _item(lambda i: {**i, "content": []}),
}
DEPARTURES: dict[str, tuple[str, Change | None]] = {
    "none": ("", None),
    **{f"every-{name}": ("output_", change) for name, change in NUMBERING.items()},
    **{f"delta-{name}": (".delta", change) for name, change in NUMBERING.items()},
    **{f"added-{name}": ("item.added", change) for name, change in ITEMS.items()},
    **{f"done-{name}": ("item.done", change) for name, change in ITEMS.items()},
    "no-added": ("item.added", None),
    "no-done": ("item.done", None),
    "done-calls-only": ("item.done", lambda e: e.clear() if e["item"]["type"] == "message" else 0),
    "output-empty": ("completed", lambda e: e["response"].update(output=[])),
    "output-messages-only": (
        "completed",
        lambda e: e["response"].update(
            output=[i for i in e["response"]["output"] if i["type"] != "reasoning"]
        ),
    ),
}
NOTE = _message("Let me check.", phase="commentary")
ANSWER = _message("Done.", phase="final_answer")
OUTPUTS = {
    "text": [_message("One.")],
    "reasoning": [REASONING, _message("One.")],
    "two": [REASONING, _message("One."), _message("Two.")],
    "call-between": [_message("One."), _function_call(), _message("Two.")],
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


def _departing(output: list[Any], departure: str, deltas: str) -> bytes:
    """The events for ``output``, all changed as the departure says; text split in two."""
    events: list[dict[str, Any]] = []
    messages = [n for n, item in enumerate(output) if item["type"] == "message"]
    for n, item in enumerate(output):
        events.append({"type": "response.output_item.added", "output_index": n, "item": item})
        text = item["content"][0]["text"] if n in messages else ""
        pieces = [text[:2], text[2:]]
        if deltas == "none" or (deltas == "none for the first" and n == messages[0]):
            pieces = []
        elif deltas == "cut short" and n == messages[-1]:
            pieces = pieces[:1]
        kinds = {"type": "response.output_text.delta", "output_index": n}
        events += [{**kinds, "delta": piece} for piece in pieces if piece]
        events.append({"type": "response.output_item.done", "output_index": n, "item": item})
    events.append({"type": "response.completed", "response": _response(*output)})
    events = copy.deepcopy(events)
    kind, change = DEPARTURES[departure]
    for event in events:
        if kind and kind in event["type"]:
            event.clear() if change is None else change(event)
    return _sse(*filter(None, events))


@pytest.mark.parametrize("departure", DEPARTURES)
async def test_one_departure_never_repeats_or_loses_text(
    httpx_mock: HTTPXMock, departure: str
) -> None:
    misnumbered = departure.startswith(("delta-", "every-"))
    # Unsent text cannot be placed by a wrong number: that takes two departures.
    kinds = ["all"] if misnumbered else ["all", "cut short", "none for the first", "none"]
    for (name, output), deltas in itertools.product(OUTPUTS.items(), kinds):
        content = _departing(output, departure, deltas)
        httpx_mock.add_response(headers={"content-type": "text/event-stream"}, content=content)
        httpx_mock.add_response(json=_response(*output))
        streamed, last = await _call(_client(), _request(), stream=True)
        text, complete = await _call(_client(), _request(), stream=False)
        got, expected = streamed.split("\n\n"), text.split("\n\n")
        if misnumbered or departure.startswith(("added-", "no-added")):
            # Commentary can only be held back when the server says that it is.
            notes = [i["content"][0]["text"] for i in output if i.get("phase") == "commentary"]
            if len(got) > len(expected) and notes and notes[0] in got:
                got.remove(notes[0])
        assert sorted(got) == sorted(expected), (name, deltas)
        assert last.message.tool_calls == complete.message.tool_calls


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
