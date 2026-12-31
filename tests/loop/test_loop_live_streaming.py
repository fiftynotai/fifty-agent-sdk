"""Live tokens under ``ToolMode.NATIVE`` (FR-006)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from fifty_agent_sdk import (
    ActionEvent,
    AgentEvent,
    AgentLoop,
    AgentRunner,
    ErrorEvent,
    FinalEvent,
    Hooks,
    MemoryStateStore,
    Registry,
    SafetyConfig,
    ThoughtEvent,
    TokenEvent,
    ToolMode,
)
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.types import ChatMessage, ChatRequest, ChatResponse, ToolCall, Usage
from fifty_agent_sdk.prompts import PromptSections

from .conftest import FakeLLMClient, FakeTool, make_stream_chunks

USER = [ChatMessage(role="user", content="q")]


def _loop(llm: Any, **kwargs: Any) -> AgentLoop:
    registry = Registry()
    registry.register(FakeTool("t"))
    options: dict[str, Any] = {"safety": SafetyConfig(), "tool_mode": ToolMode.NATIVE, **kwargs}
    return AgentLoop(
        llm=llm,
        registry=registry,
        prompts=PromptSections(persona="p"),
        model="m",
        stream=True,
        **options,
    )


async def _run(loop: AgentLoop) -> list[AgentEvent]:
    return [event async for event in loop.run(USER)]


def _tokens(events: list[AgentEvent]) -> list[str]:
    return [e.text for e in events if isinstance(e, TokenEvent)]


def _tool_turn(text: str = "", names: tuple[str, ...] = ("t",)) -> list[ChatResponse]:
    chunks = make_stream_chunks([text, ""])
    calls = [ToolCall(name=name, args={}) for name in names]
    chunks[-1] = ChatResponse(
        message=ChatMessage(role="assistant", content="", tool_calls=calls),
        usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        finish_reason="tool_calls",
    )
    return chunks


class _Script:
    """A client whose stream is the given async generator; records its closing."""

    def __init__(self, body: Callable[[], AsyncIterator[ChatResponse]]) -> None:
        self.body = body
        self.closed = False

    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise AssertionError("not used")

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatResponse]:
        try:
            async for chunk in self.body():
                yield chunk
        finally:
            self.closed = True


async def test_the_first_token_arrives_while_the_model_is_still_writing() -> None:
    gate = asyncio.Event()
    first, second = make_stream_chunks(["Hel", "lo"])

    async def body() -> AsyncIterator[ChatResponse]:
        yield first
        await asyncio.wait_for(gate.wait(), 5)
        yield second

    events = []
    async for event in _loop(_Script(body)).run(USER):
        events.append(event)
        if isinstance(event, TokenEvent):
            gate.set()
    assert _tokens(events) == ["Hel", "lo"]
    assert [type(e) for e in events[-2:]] == [ThoughtEvent, FinalEvent]
    assert [e.sequence for e in events] == list(range(len(events)))


async def test_text_before_a_tool_call_is_streamed_then_acted_on() -> None:
    llm = FakeLLMClient([_tool_turn("Let me look.", ("t", "t")), make_stream_chunks(["Done"])])
    events = await _run(_loop(llm))
    assert _tokens(events) == ["Let me look.", "Done"]
    assert sum(isinstance(e, ActionEvent) for e in events) == 2
    assert isinstance(events[-1], FinalEvent) and events[-1].text == "Done"
    assert [m.role for m in llm.calls[1].messages[-3:]] == ["assistant", "tool", "tool"]


@pytest.mark.parametrize("parts", [[" \n", "Hi ", " "], ["Hi"], ["", "\n", "Hi"]])
async def test_tokens_join_to_the_final_text(parts: list[str]) -> None:
    events = await _run(_loop(FakeLLMClient([make_stream_chunks(parts)])))
    assert isinstance(events[-1], FinalEvent)
    assert "".join(_tokens(events)) == events[-1].text == "".join(parts)
    assert all(token.strip() for token in _tokens(events)[:1])


async def test_a_blank_completion_streams_nothing_and_is_retried() -> None:
    llm = FakeLLMClient([make_stream_chunks([" ", "\n"]), make_stream_chunks(["Hi"])])
    assert _tokens(await _run(_loop(llm))) == ["Hi"]


async def test_an_answer_that_may_be_rejected_is_not_streamed() -> None:
    llm = FakeLLMClient(
        [make_stream_chunks(["Early"]), _tool_turn("Checking"), make_stream_chunks(["Real"])]
    )
    events = await _run(_loop(llm, safety=SafetyConfig(require_tool_before_final=True)))
    assert "Early" not in _tokens(events)
    assert _tokens(events)[-1] == "Real"


async def test_an_answer_is_live_again_once_it_can_no_longer_be_rejected() -> None:
    llm = FakeLLMClient([make_stream_chunks(["Early"]), make_stream_chunks(["Re", "al"])])
    events = await _run(_loop(llm, safety=SafetyConfig(require_tool_before_final=True)))
    assert [e.event_type for e in events] == ["token", "token", "thought", "final"]


async def test_a_failure_mid_answer_ends_with_the_fallback() -> None:
    async def body() -> AsyncIterator[ChatResponse]:
        yield make_stream_chunks(["Par", "x"])[0]
        raise LLMError("down")

    events = await _run(_loop(_Script(body)))
    assert [type(e) for e in events] == [TokenEvent, ErrorEvent, FinalEvent]


async def test_stopping_the_run_closes_the_stream() -> None:
    async def body() -> AsyncIterator[ChatResponse]:
        for chunk in make_stream_chunks(["a", "b", "c"]):
            yield chunk

    script = _Script(body)
    run = _loop(script).run(USER)
    async for _ in run:
        break
    await run.aclose()  # type: ignore[attr-defined]
    assert script.closed


async def test_stopping_a_runner_closes_the_stream() -> None:
    async def body() -> AsyncIterator[ChatResponse]:
        for chunk in make_stream_chunks(["a", "b", "c"]):
            yield chunk

    script = _Script(body)
    run = AgentRunner(loop=_loop(script), state=MemoryStateStore()).run("s", "hi")
    async for _ in run:
        break
    await run.aclose()  # type: ignore[attr-defined]
    assert script.closed


async def test_hook_gets_the_whole_response_and_only_the_models_time() -> None:
    seen: list[tuple[ChatResponse, float]] = []

    def hook(_sid: str | None, _req: ChatRequest, response: ChatResponse, ms: float) -> None:
        seen.append((response, ms))

    llm = FakeLLMClient([_tool_turn("Look"), make_stream_chunks(["Done"])])
    async for event in _loop(llm, hooks=Hooks(on_llm_call=hook)).run(USER):
        if isinstance(event, TokenEvent):
            await asyncio.sleep(0.2)
    response, ms = seen[0]
    assert response.message.content == "Look"
    assert response.message.tool_calls == [ToolCall(name="t", args={})]
    assert response.usage.total_tokens == 3
    assert ms < 150


async def test_plain_text_replays_the_original_pieces_when_they_are_the_answer() -> None:
    from fifty_agent_sdk.parser.final_only import _FinalOnlyParser

    llm = FakeLLMClient([make_stream_chunks(["a", "b"])])
    events = await _run(_loop(llm, tool_mode=None, parser=_FinalOnlyParser()))
    assert [type(e) for e in events] == [ThoughtEvent, TokenEvent, TokenEvent, FinalEvent]
