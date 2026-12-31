"""A ``TimeoutError`` from inside a tool is the tool's failure, not the SDK's limit (BR-037)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from fifty_agent_sdk import (
    AgentLoop,
    FinalEvent,
    Interventions,
    PromptSections,
    Registry,
    SafetyConfig,
    ToolFailedEvent,
    ToolMode,
    tool,
)
from fifty_agent_sdk.llm.types import ChatMessage

from .conftest import FakeLLMClient, make_multi_tool_response, make_response


@pytest.mark.parametrize("calls", [1, 2])
@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (30.0, "TimeoutError: no reply in 4.5 s"),
        (None, "TimeoutError: no reply in 4.5 s"),
        (0.02, "ToolTimeout: Tool 'ask' exceeded timeout of 0.02s"),
    ],
)
async def test_the_model_reads_which_limit_ran_out(
    limit: float | None, expected: str, calls: int
) -> None:
    @tool(name="ask", description="d")
    async def ask() -> str:
        if limit == 0.02:
            await asyncio.sleep(60)
        raise TimeoutError("no reply in 4.5 s")

    noted: list[Any] = []

    async def after(_s: Any, _c: Any, _n: Any, _a: Any, result: Any) -> None:
        noted.append(result.error)

    registry = Registry()
    registry.register(ask)
    llm = FakeLLMClient([make_multi_tool_response([("ask", {})] * calls), make_response("done")])
    loop = AgentLoop(
        llm=llm,
        registry=registry,
        prompts=PromptSections(persona="p"),
        safety=SafetyConfig(tool_timeout_seconds=limit),
        model="m",
        tool_mode=ToolMode.NATIVE,
        interventions=Interventions(after_tool=after),
    )
    events = [event async for event in loop.run([ChatMessage(role="user", content="q")])]

    assert [e.error for e in events if isinstance(e, ToolFailedEvent)] == [expected] * calls
    prefix = "" if limit == 0.02 else "Tool error: "
    replies = [m.content for m in llm.calls[1].messages if m.role == "tool"]
    assert replies == [prefix + expected] * calls
    assert isinstance(events[-1], FinalEvent)
    assert events[-1].text == "done"
    # `after_tool` sees a result; the SDK's own limit leaves none.
    assert noted == ([] if limit == 0.02 else [expected] * calls)
