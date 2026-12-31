"""``current_tool_call``: a tool reads which call it is serving (FR-007)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextvars import copy_context
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from fifty_agent_sdk import (
    AgentEvent,
    AgentLoop,
    AgentRunner,
    Interventions,
    MemoryStateStore,
    PromptSections,
    Registry,
    SafetyConfig,
    ToolCallContext,
    ToolMode,
    ToolStartedEvent,
    current_tool_call,
    tool,
)
from fifty_agent_sdk.llm.types import ChatMessage

from .conftest import FakeLLMClient, make_multi_tool_response, make_response

USER = [ChatMessage(role="user", content="q")]
Body = Callable[[int], Awaitable[Any]]


def _loop(calls: int, body: Body, *, limit: float | None = 5.0, **kwargs: Any) -> AgentLoop:
    """A loop whose model calls ``probe(n=0..calls-1)`` in one turn, then answers."""

    @tool(name="probe", description="d")
    async def probe(n: int) -> Any:
        return await body(n)

    registry = Registry()
    registry.register(probe)
    turn = make_multi_tool_response([("probe", {"n": n}) for n in range(calls)])
    concurrency = kwargs.pop("concurrency", 1)
    return AgentLoop(
        llm=FakeLLMClient([turn, make_response("done")]),
        registry=registry,
        prompts=PromptSections(persona="p"),
        safety=SafetyConfig(tool_timeout_seconds=limit, max_concurrent_tool_calls=concurrency),
        model="m",
        tool_mode=ToolMode.NATIVE,
        **kwargs,
    )


def _started(events: list[AgentEvent]) -> list[str]:
    return [e.call_id for e in events if isinstance(e, ToolStartedEvent)]


@pytest.mark.parametrize(("calls", "concurrency"), [(1, 1), (2, 1), (3, 2)])
async def test_each_call_sees_its_own_id(calls: int, concurrency: int) -> None:
    seen: dict[int, ToolCallContext | None] = {}

    async def body(n: int) -> None:
        await asyncio.sleep(0.01 * (calls - n))
        seen[n] = current_tool_call()

    runner = AgentRunner(loop=_loop(calls, body, concurrency=concurrency), state=MemoryStateStore())
    ids = _started([event async for event in runner.run("s", "q")])
    assert len(set(ids)) == calls
    assert seen == {
        n: ToolCallContext(session_id="s", call_id=ids[n], tool_name="probe") for n in range(calls)
    }


async def test_without_a_runner_there_is_no_session() -> None:
    seen: list[ToolCallContext | None] = []

    async def body(_: int) -> None:
        seen.append(current_tool_call())

    ids = _started([event async for event in _loop(1, body).run(USER)])
    assert seen == [ToolCallContext(session_id=None, call_id=ids[0], tool_name="probe")]


async def test_a_worker_thread_sees_the_call() -> None:
    seen: list[ToolCallContext | None] = []

    async def body(_: int) -> None:
        seen.append(await asyncio.to_thread(current_tool_call))

    ids = _started([event async for event in _loop(1, body).run(USER)])
    assert [call.call_id for call in seen if call] == ids


async def test_a_background_task_keeps_the_call_after_it_ended() -> None:
    ended = asyncio.Event()
    started: list[asyncio.Task[ToolCallContext | None]] = []

    async def later() -> ToolCallContext | None:
        await ended.wait()
        return current_tool_call()

    async def body(_: int) -> None:
        started.append(asyncio.create_task(later()))

    ids = _started([event async for event in _loop(1, body).run(USER)])
    ended.set()
    call = await started[0]
    assert call is not None
    assert [call.call_id] == ids


async def _returns(_: int) -> str:
    return "ok"


async def _raises(_: int) -> str:
    raise RuntimeError("no")


async def _hangs(_: int) -> str:
    await asyncio.sleep(60)
    return "never"


@pytest.mark.parametrize("calls", [1, 2])
@pytest.mark.parametrize("body", [_returns, _raises, _hangs])
async def test_nothing_is_left_after_the_call(body: Body, calls: int) -> None:
    """Neither the hooks around a call nor the consumer see a context."""
    seen: list[ToolCallContext | None] = []

    async def before(*_: Any) -> None:
        seen.append(current_tool_call())

    async def after(*_: Any) -> None:
        seen.append(current_tool_call())

    hooks = Interventions(before_tool=before, after_tool=after)
    async for _ in _loop(calls, body, limit=0.02, interventions=hooks).run(USER):
        seen.append(current_tool_call())
    assert len(seen) > calls
    assert set(seen) == {None}


@pytest.mark.parametrize("calls", [1, 2])
async def test_nothing_is_left_after_a_cancelled_call(calls: int) -> None:
    waiting = asyncio.Event()

    async def body(_: int) -> None:
        assert current_tool_call() is not None
        waiting.set()
        await asyncio.sleep(60)

    left: list[ToolCallContext | None] = []

    async def consume() -> None:
        try:
            async for _ in _loop(calls, body).run(USER):
                pass
        finally:
            left.append(current_tool_call())

    task = asyncio.create_task(consume())
    await asyncio.wait_for(waiting.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert left == [None]


def test_a_run_closed_from_another_context_closes_cleanly() -> None:
    """As when Python collects a run whose event loop was closed under a tool."""

    class Suspended:
        def __await__(self) -> Iterator[None]:
            yield

    async def body(_: int) -> None:
        await Suspended()

    async def read() -> None:
        async for _ in _loop(1, body, limit=None).run(USER):
            pass

    reading = read()
    copy_context().run(reading.send, None)
    reading.close()
    assert current_tool_call() is None


async def test_a_tool_that_runs_an_agent_gets_its_own_call_back() -> None:
    order: list[str] = []

    def note() -> None:
        call = current_tool_call()
        assert call is not None
        order.append(call.call_id)

    async def inner(_: int) -> None:
        note()

    async def outer(_: int) -> None:
        note()
        nested = _started([event async for event in _loop(1, inner).run(USER)])
        assert order[-1:] == nested
        note()

    ids = _started([event async for event in _loop(1, outer).run(USER)])
    assert len(order) == 3
    assert order[0] == order[2] == ids[0] != order[1]


def test_there_is_no_call_outside_a_tool() -> None:
    assert current_tool_call() is None


def test_the_context_cannot_be_changed() -> None:
    call = ToolCallContext(session_id="s", call_id="c", tool_name="t")
    with pytest.raises(FrozenInstanceError):
        call.call_id = "other"  # type: ignore[misc]


async def test_a_session_id_of_another_type_still_runs() -> None:
    """The context is not validated, so it cannot stop a run that worked before."""
    seen: list[Any] = []

    async def body(_: int) -> None:
        call = current_tool_call()
        assert call is not None
        seen.append(call.session_id)

    session: Any = 7
    events = [event async for event in _loop(1, body).run(USER, session_id=session)]
    assert events[-1].event_type == "final"
    assert seen == [7]
