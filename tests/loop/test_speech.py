"""``speak_after``: which text goes out as a ``SpeechEvent``, and when."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from structlog.testing import capture_logs

from fifty_agent_sdk import (
    AgentEvent,
    AgentLoop,
    DenyToolCall,
    ErrorEvent,
    FinalEvent,
    Interventions,
    OpenAICompatibleClient,
    OpenAIResponsesClient,
    PromptSections,
    Registry,
    SafetyConfig,
    SpeechEvent,
    TokenEvent,
    ToolMode,
    ToolResult,
)
from fifty_agent_sdk._phrases import Phrases
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.types import ChatMessage, ChatRequest, ChatResponse

from .conftest import FakeTool, make_multi_tool_response, make_response, make_stream_chunks

USER = [ChatMessage(role="user", content="q")]
ANSWER = ["Here they", " are. ", "Pick", " one."]


class _Gated:
    """Streams scripted turns. At an ``Event`` it stops until the test sets it."""

    def __init__(self, *turns: list[Any]) -> None:
        self.turns = list(turns)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        chunk: ChatResponse = self.turns.pop(0)[0]
        return chunk

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatResponse]:
        self.requests.append(request)
        for item in self.turns.pop(0):
            if isinstance(item, asyncio.Event):
                await item.wait()
            elif isinstance(item, Exception):
                raise item
            else:
                yield item


def _loop(model: _Gated, *tools: FakeTool, **kwargs: Any) -> AgentLoop:
    registry = Registry()
    for each in tools:
        registry.register(each)
    options: dict[str, Any] = {
        "safety": SafetyConfig(),
        "tool_mode": ToolMode.NATIVE,
        "stream": True,
        "speak_after": ["show"],
        **kwargs,
    }
    return AgentLoop(
        llm=model, registry=registry, prompts=PromptSections(persona="p"), model="m", **options
    )


def _calls(*names: str, text: str = "") -> list[Any]:
    return [make_multi_tool_response([(name, {}) for name in names], content=text)]


def _gated_answer(gate: asyncio.Event) -> list[Any]:
    chunks = make_stream_chunks(ANSWER)
    return [*chunks[:3], gate, chunks[3]]


def _spoken(events: list[AgentEvent]) -> list[str]:
    return [e.text for e in events if isinstance(e, SpeechEvent)]


async def _until_blocked(
    loop: AgentLoop, gate: asyncio.Event, *, wait_for: int = 0
) -> tuple[list[str], list[str]]:
    """What was spoken while the model hung at ``gate``, and in the whole run.

    Waits for ``wait_for`` phrases first: a real client needs more turns of the
    event loop than a fake.
    """
    events: list[AgentEvent] = []

    async def read() -> None:
        async for event in loop.run(USER):
            events.append(event)

    task = asyncio.create_task(read())
    async with asyncio.timeout(5):
        while len(_spoken(events)) < wait_for:
            await asyncio.sleep(0)
    for _ in range(50):
        await asyncio.sleep(0)
    assert not task.done()
    early = _spoken(events)
    gate.set()
    await asyncio.wait_for(task, 5)
    final = events[-1]
    assert isinstance(final, FinalEvent)
    assert "".join(_spoken(events)) == final.text
    return early, _spoken(events)


async def test_a_phrase_goes_out_while_the_model_is_still_writing() -> None:
    gate = asyncio.Event()
    model = _Gated(_calls("show", text="Let me show you. "), _gated_answer(gate))
    early, spoken = await _until_blocked(_loop(model, FakeTool("show")), gate)
    assert early == ["Here they are. "]
    assert spoken == ["Here they are. ", "Pick one."]
    assert [r.tool_choice for r in model.requests] == ["auto", "none"]
    assert model.requests[1].tools == model.requests[0].tools


async def test_words_before_a_tool_call_are_tokens_but_never_speech() -> None:
    model = _Gated(
        [*make_stream_chunks(["Showing them now. ", ""])[:1], *_calls("show")],
        make_stream_chunks(["Done."]),
    )
    events = [e async for e in _loop(model, FakeTool("show")).run(USER)]
    assert "Showing them now. " in [e.text for e in events if isinstance(e, TokenEvent)]
    assert _spoken(events) == ["Done."]


def _failing(name: str) -> FakeTool:
    return FakeTool(name, result=ToolResult(is_error=True, error="no"))


async def _deny(**_: Any) -> DenyToolCall:
    return DenyToolCall("no")


@pytest.mark.parametrize(
    ("names", "tools", "options"),
    [
        (["other"], [FakeTool("other")], {}),
        (["show"], [_failing("show")], {}),
        (["show"], [], {}),
        (["show"], [FakeTool("show", raises=RuntimeError("x"))], {}),
        (["show", "other"], [FakeTool("show"), FakeTool("other")], {}),
        (["show", "also"], [FakeTool("show"), _failing("also")], {"speak_after": ["show", "also"]}),
        (["show"], [FakeTool("show")], {"interventions": Interventions(before_tool=_deny)}),
        (["show", "show"], [FakeTool("show")], {"interventions": Interventions(before_tool=_deny)}),
    ],
    ids=[
        "tool not named",
        "tool failed",
        "tool missing",
        "tool raised",
        "one of two not named",
        "one of two failed",
        "denied",
        "both denied",
    ],
)
async def test_speech_waits_for_the_answer_when_a_tool_could_follow(
    names: list[str], tools: list[FakeTool], options: dict[str, Any]
) -> None:
    gate = asyncio.Event()
    if not tools:
        tools = [FakeTool("unrelated")]
    model = _Gated(_calls(*names), _gated_answer(gate))
    early, spoken = await _until_blocked(_loop(model, *tools, **options), gate)
    assert early == []
    assert spoken == ["Here they are. ", "Pick one."]
    assert model.requests[1].tool_choice == "auto"


async def test_two_named_tools_that_both_succeeded_allow_early_speech() -> None:
    gate = asyncio.Event()
    model = _Gated(_calls("show", "also"), _gated_answer(gate))
    loop = _loop(model, FakeTool("show"), FakeTool("also"), speak_after={"show", "also"})
    early, _ = await _until_blocked(loop, gate)
    assert early == ["Here they are. "]


async def test_the_names_can_come_from_a_generator() -> None:
    gate = asyncio.Event()
    loop = _loop(
        _Gated(_calls("show"), _gated_answer(gate)),
        FakeTool("show"),
        speak_after=(name for name in ["show"]),
    )
    early, _ = await _until_blocked(loop, gate)
    assert early == ["Here they are. "]


async def test_a_later_tool_that_is_not_named_ends_early_speech_again() -> None:
    gate = asyncio.Event()
    model = _Gated(_calls("other"), _calls("show"), _gated_answer(gate))
    loop = _loop(model, FakeTool("show"), FakeTool("other"))
    early, _ = await _until_blocked(loop, gate)
    assert early == ["Here they are. "]
    assert [r.tool_choice for r in model.requests] == ["auto", "auto", "none"]


async def test_a_direct_answer_waits_while_tools_are_offered() -> None:
    gate = asyncio.Event()
    early, spoken = await _until_blocked(_loop(_Gated(_gated_answer(gate)), FakeTool("show")), gate)
    assert early == []
    assert spoken == ["Here they are. ", "Pick one."]


async def test_without_any_tool_the_first_answer_is_spoken_early() -> None:
    gate = asyncio.Event()
    model = _Gated(_gated_answer(gate))
    early, _ = await _until_blocked(_loop(model, speak_after=()), gate)
    assert early == ["Here they are. "]
    assert model.requests[0].tools is None


async def test_speech_waits_while_a_tool_is_still_required() -> None:
    gate = asyncio.Event()
    model = _Gated(_gated_answer(asyncio.Event()), _gated_answer(gate))
    first = model.turns[0]
    first[3].set()
    loop = _loop(model, safety=SafetyConfig(require_tool_before_final=True))
    early, spoken = await _until_blocked(loop, gate)
    assert early == ["Here they are. "]
    assert spoken == ["Here they are. ", "Pick one."]


async def test_a_tool_call_the_provider_sends_anyway_is_not_run() -> None:
    show = FakeTool("show")
    chunks = [make_response("Here they are. ", "in_progress"), *_calls("show", text="Pick one.")]
    model = _Gated(_calls("show"), chunks)
    with capture_logs() as logs:
        events = [e async for e in _loop(model, show).run(USER)]
    assert show.call_count == 1
    assert [e["count"] for e in logs if e["event"] == "native_tool_calls_ignored"] == [1]
    assert _spoken(events) == ["Here they are. ", "Pick one."]
    assert isinstance(events[-1], FinalEvent)


@pytest.mark.parametrize("mode", [ToolMode.JSON, ToolMode.PROSE])
async def test_the_text_modes_speak_the_parsed_answer_only(mode: ToolMode) -> None:
    raw = (
        '{"thought": "secret", "action": "final", "answer": "Hi. There."}'
        if mode is ToolMode.JSON
        else "Thought: secret\nFinal Answer: Hi. There."
    )
    parts = [raw[i : i + 7] for i in range(0, len(raw), 7)]
    model = _Gated(make_stream_chunks(parts))
    events = [e async for e in _loop(model, FakeTool("show"), tool_mode=mode).run(USER)]
    assert _spoken(events) == ["Hi. ", "There."]


async def test_without_streaming_the_answer_is_spoken_at_the_end() -> None:
    model = _Gated(_calls("show"), [make_response("Hi. There.")])
    events = [e async for e in _loop(model, FakeTool("show"), stream=False).run(USER)]
    assert _spoken(events) == ["Hi. ", "There."]
    assert [r.tool_choice for r in model.requests] == ["auto", "auto"]


async def test_an_error_text_is_not_speech() -> None:
    broken = [*make_stream_chunks(ANSWER)[:3], LLMError("down")]
    events = [e async for e in _loop(_Gated(_calls("show"), broken), FakeTool("show")).run(USER)]
    assert _spoken(events) == ["Here they are. "]
    assert isinstance(events[-2], ErrorEvent)


async def test_without_speak_after_nothing_changes() -> None:
    model = _Gated(_calls("show"), make_stream_chunks(ANSWER))
    events = [e async for e in _loop(model, FakeTool("show"), speak_after=None).run(USER)]
    assert _spoken(events) == []
    assert [r.tool_choice for r in model.requests] == ["auto", "auto"]


@pytest.mark.parametrize("value", ["show", [FakeTool("show")]])
def test_anything_but_a_collection_of_names_is_refused(value: Any) -> None:
    with pytest.raises(TypeError, match="speak_after"):
        _loop(_Gated(), speak_after=value)


@pytest.mark.parametrize(
    ("text", "phrases"),
    [
        ("One. Two! Three? Four", ["One. ", "Two! ", "Three? ", "Four"]),
        ("Version 3.5 is out. See a.b/c now.", ["Version 3.5 is out. ", "See a.b/c now."]),
        ('He said "go." Then left.', ['He said "go." ', "Then left."]),
        ("... Well. - Yes.", ["... Well. ", "- Yes."]),
        ("A list\n\nfirst\nsecond", ["A list\n", "\nfirst\n", "second"]),
        ("1.\nFirst.", ["1.\nFirst."]),
        ("\n\nHi.\n\n", ["\n\nHi.\n"]),
        ("42.", ["42."]),
        ("", []),
        ("你好。再见！", ["你好。", "再见！"]),
        ("كيف حالك؟ بخير.", ["كيف حالك؟ ", "بخير."]),
        ("no end", ["no end"]),
    ],
)
@pytest.mark.parametrize("size", [1, 2, 5, 100])
def test_phrases_end_where_a_sentence_does(text: str, phrases: list[str], size: int) -> None:
    cutter = Phrases()
    out = [p for i in range(0, len(text), size) for p in cutter.feed(text[i : i + size])]
    out += cutter.finish(text)
    assert out == phrases
    assert "".join(out).rstrip() == text.rstrip()


def test_a_long_text_without_sentences_is_cut_in_linear_time() -> None:
    cutter = Phrases()
    started = time.perf_counter()
    for piece in ["! "] * 200_000 + ["word"] * 200_000:
        cutter.feed(piece)
    text = "! " * 200_000 + "word" * 200_000
    assert cutter.finish(text) == [text]
    assert time.perf_counter() - started < 5  # about 0.3 s, over 10 s when quadratic


async def test_a_tool_call_after_unspoken_words_still_runs() -> None:
    show = FakeTool("show")
    model = _Gated(
        _calls("show"),
        [make_response("Let me", "in_progress"), *_calls("show", text=" check")],
        make_stream_chunks(["Done."]),
    )
    events = [e async for e in _loop(model, show).run(USER)]
    assert show.call_count == 2
    assert _spoken(events) == ["Done."]


async def test_a_failed_call_sent_despite_the_ban_ends_early_speech() -> None:
    gate = asyncio.Event()
    model = _Gated(_calls("show"), _calls("gone"), _gated_answer(gate))
    early, _ = await _until_blocked(_loop(model, FakeTool("show")), gate)
    assert early == []
    assert [r.tool_choice for r in model.requests] == ["auto", "none", "auto"]


class _Server(httpx2.AsyncByteStream):
    """One streamed reply; stops at ``gate`` before its last event."""

    def __init__(self, events: list[dict[str, Any]], gate: asyncio.Event) -> None:
        self.events = events
        self.gate = gate

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, event in enumerate(self.events):
            if index == len(self.events) - 1:
                await self.gate.wait()
            head = f"event: {event['type']}\n" if "type" in event else ""
            yield f"{head}data: {json.dumps(event)}\n\n".encode()


def _chat_events() -> list[list[dict[str, Any]]]:
    def chunk(delta: dict[str, Any], reason: str | None = None) -> dict[str, Any]:
        choice = {"index": 0, "delta": delta, "finish_reason": reason}
        kind = "chat.completion.chunk"
        return {"id": "c", "object": kind, "created": 0, "model": "m", "choices": [choice]}

    function = {"name": "show", "arguments": "{}"}
    call = {"index": 0, "id": "1", "type": "function", "function": function}
    return [
        [chunk({"tool_calls": [call]}), chunk({}, "tool_calls")],
        [*(chunk({"content": text}) for text in ANSWER), chunk({}, "stop")],
    ]


def _responses_events() -> list[list[dict[str, Any]]]:
    def done(item: dict[str, Any]) -> dict[str, Any]:
        response = {"id": "r", "object": "response", "created_at": 0, "model": "m"}
        response |= {"status": "completed", "output": [item], "tools": [], "tool_choice": "auto"}
        return {"type": "response.completed", "sequence_number": 9, "response": response}

    call = {"type": "function_call", "id": "f", "call_id": "1", "name": "show", "arguments": "{}"}
    text = {"type": "output_text", "text": "".join(ANSWER), "annotations": []}
    message = {"type": "message", "id": "m", "role": "assistant", "status": "completed"}
    message["content"] = [text]
    where = {"output_index": 0, "content_index": 0, "item_id": "m", "sequence_number": 1}
    kind = "response.output_text.delta"
    deltas = [{"type": kind, **where, "delta": delta} for delta in ANSWER]
    return [[done(call)], [*deltas, done(message)]]


@pytest.mark.parametrize("name", ["chat completions", "responses"])
async def test_the_shipped_clients_pass_a_phrase_on_before_the_reply_ends(name: str) -> None:
    gate, opened = asyncio.Event(), asyncio.Event()
    opened.set()
    first, second = _chat_events() if name == "chat completions" else _responses_events()
    replies = [_Server(first, opened), _Server(second, gate)]
    bodies: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        headers = {"content-type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, stream=replies.pop(0))

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(answer)) as http:
        options: dict[str, Any] = {
            "api_key": "k",
            "base_url": "http://test/v1",
            "http_client": http,
        }
        client: Any = (
            OpenAICompatibleClient(**options)
            if name == "chat completions"
            else OpenAIResponsesClient(**options)
        )
        early, spoken = await _until_blocked(_loop(client, FakeTool("show")), gate, wait_for=1)
    assert early == ["Here they are. "]
    assert spoken == ["Here they are. ", "Pick one."]
    assert [body["tool_choice"] for body in bodies] == ["auto", "none"]
