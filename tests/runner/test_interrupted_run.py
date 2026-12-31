"""What an interrupted run leaves behind, as the README states it (TD-012)."""

from __future__ import annotations

import ast
import asyncio
import gc
import re
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any, get_origin, get_type_hints

import pytest

from fifty_agent_sdk import (
    AgentEvent,
    AgentLoop,
    AgentRunner,
    FinalEvent,
    MemoryStateStore,
    ObservationEvent,
    PromptSections,
    Registry,
    SafetyConfig,
    TokenEvent,
    Tool,
    ToolMode,
    tool,
)
from fifty_agent_sdk.llm.types import ChatRequest, ChatResponse
from tests.loop.conftest import make_multi_tool_response, make_response, make_stream_chunks

README = Path(__file__).parents[2] / "README.md"


class _Model:
    """Streams one scripted turn per request. An ``Event`` in a turn is set, then it hangs."""

    def __init__(self, *turns: list[ChatResponse | asyncio.Event]) -> None:
        self.turns = list(turns)
        self.requests: list[ChatRequest] = []
        self.open = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise AssertionError("streamed only")

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatResponse]:
        self.requests.append(request)
        self.open += 1
        try:
            for item in self.turns.pop(0):
                if isinstance(item, asyncio.Event):
                    item.set()
                    await asyncio.sleep(60)
                else:
                    yield item
        finally:
            self.open -= 1


def _runner(model: _Model, *tools: Tool, registry: Registry | None = None) -> AgentRunner:
    registry = Registry() if registry is None else registry
    for each in tools:
        registry.register(each)
    loop = AgentLoop(
        llm=model,
        registry=registry,
        prompts=PromptSections(persona="p"),
        safety=SafetyConfig(),
        model="m",
        stream=True,
        tool_mode=ToolMode.NATIVE,
    )
    return AgentRunner(loop=loop, state=MemoryStateStore())


def _answer(text: str) -> list[ChatResponse | asyncio.Event]:
    return [*make_stream_chunks([text])]


async def _saved(runner: AgentRunner) -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in await runner.state.get_messages("s")]


async def _cancel_once(ready: asyncio.Event, task: asyncio.Task[Any]) -> None:
    await asyncio.wait_for(ready.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("during", ["model", "tool"])
async def test_a_cancelled_run_stops_everything(during: str) -> None:
    ready = asyncio.Event()

    @tool(name="wait", description="d")
    async def wait() -> None:
        ready.set()
        await asyncio.sleep(60)

    model = _Model(
        [make_response("Let me", "in_progress"), ready]
        if during == "model"
        else [make_multi_tool_response([("wait", {})])],
        _answer("second"),
    )
    runner = _runner(model, wait)
    gc.collect()  # a client another test left behind starts a task when it is collected
    before = asyncio.all_tasks()

    async def read() -> None:
        async for _ in runner.run("s", "one"):
            pass

    await _cancel_once(ready, asyncio.create_task(read()))
    assert model.open == 0
    assert asyncio.all_tasks() - before == set()
    assert await _saved(runner) == [("user", "one")]

    events = [event async for event in runner.run("s", "two")]
    assert isinstance(events[-1], FinalEvent)
    assert await _saved(runner) == [("user", "one"), ("user", "two"), ("assistant", "second")]


@pytest.mark.parametrize("play_after_the_stream", [True, False])
async def test_the_answer_is_saved_once_the_stream_was_read(play_after_the_stream: bool) -> None:
    playing = asyncio.Event()
    runner = _runner(_Model(_answer("hello")))

    async def play() -> None:
        playing.set()
        await asyncio.sleep(60)

    async def turn() -> None:
        async for event in runner.run("s", "hi"):
            if isinstance(event, FinalEvent) and not play_after_the_stream:
                await play()
        await play()

    await _cancel_once(playing, asyncio.create_task(turn()))
    answer = [("assistant", "hello")] if play_after_the_stream else []
    assert await _saved(runner) == [("user", "hi"), *answer]


async def test_a_run_cancelled_in_the_loop_body_is_closed_by_aclosing() -> None:
    """The cancellation never reaches the run, so the host closes it."""
    busy = asyncio.Event()
    model = _Model([make_response("Once", "in_progress"), make_response("upon", "in_progress")])
    runner = _runner(model)

    async def read() -> None:
        async with aclosing(runner.run("s", "go")) as events:
            async for event in events:
                if isinstance(event, TokenEvent):
                    busy.set()
                    await asyncio.sleep(60)

    task = asyncio.create_task(read())
    await asyncio.wait_for(busy.wait(), 5)
    assert model.open == 1
    task.cancel()
    await asyncio.wait([task])
    assert model.open == 0


@pytest.mark.parametrize("run", [AgentRunner.run, AgentLoop.run])
def test_a_run_is_typed_as_closable(run: Any) -> None:
    """``aclosing(run(...))`` type-checks only if the return type has ``aclose``."""
    assert get_origin(get_type_hints(run)["return"]) is AsyncGenerator


async def test_two_runs_on_one_session_interleave() -> None:
    ready = asyncio.Event()
    runner = _runner(_Model([ready], _answer("second")))

    async def read() -> None:
        async for _ in runner.run("s", "one"):
            pass

    first = asyncio.create_task(read())
    await asyncio.wait_for(ready.wait(), 5)
    _ = [event async for event in runner.run("s", "two")]
    assert await _saved(runner) == [("user", "one"), ("user", "two"), ("assistant", "second")]
    await _cancel_once(ready, first)


async def test_a_batch_reports_its_calls_once_all_have_ended() -> None:
    ready = asyncio.Event()
    finished: list[int] = []

    @tool(name="act", description="d")
    async def act(n: int) -> None:
        if n:
            ready.set()
            await asyncio.sleep(60)
        finished.append(n)

    batch = make_multi_tool_response([("act", {"n": 0}), ("act", {"n": 1})])
    runner = _runner(_Model([batch]), act)
    events: list[AgentEvent] = []

    async def read() -> None:
        async for event in runner.run("s", "go"):
            events.append(event)

    await _cancel_once(ready, asyncio.create_task(read()))
    assert finished == [0]
    assert not any(isinstance(event, ObservationEvent) for event in events)


async def test_tool_calls_are_not_saved() -> None:
    @tool(name="act", description="d")
    async def act() -> str:
        return "acted"

    model = _Model([make_multi_tool_response([("act", {})])], _answer("done"))
    runner = _runner(model, act)
    _ = [event async for event in runner.run("s", "go")]
    assert await _saved(runner) == [("user", "go"), ("assistant", "done")]


async def test_the_readme_example() -> None:
    """The block runs as written, on the names its text leaves to the reader."""
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    [example] = [block for block in blocks if "turn.cancel()" in block]
    interrupted = asyncio.Event()
    switched: list[tuple[str, bool]] = []

    class Lights:
        async def set(self, room: str, on: bool) -> None:
            switched.append((room, on))

    model = _Model(
        [make_multi_tool_response([("set_light", {"room": "hall", "on": True})])],
        [make_response("Once upon", "in_progress"), interrupted],
        _answer("It is on."),
    )
    registry = Registry()
    runner = _runner(model, registry=registry)
    names = {"registry": registry, "runner": runner, "lights": Lights(), "interrupted": interrupted}
    code = compile(example, "README.md", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
    await asyncio.wait_for(eval(code, names), 5)

    note = "[interrupted. done: ['hall light on']. said: 'Once upon']"
    _ = [event async for event in runner.run("s1", "is it on?")]
    sent = [(m.role, m.content) for m in model.requests[-1].messages if m.role != "system"]
    assert switched == [("hall", True)]
    assert [role for role, _ in sent] == ["user", "assistant", "user"]
    assert sent[1][1] == note
