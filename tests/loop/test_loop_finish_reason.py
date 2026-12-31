"""A cut-off or filtered answer is told apart from a complete one (BR-034)."""

from __future__ import annotations

import pytest
import structlog
from structlog.testing import capture_logs

from fifty_agent_sdk import AgentLoop, FinalEvent, Hooks, Registry, SafetyConfig, ToolMode
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.types import ChatMessage, ChatRequest, ChatResponse, FinishReason
from fifty_agent_sdk.prompts import PromptSections

from .conftest import FakeLLMClient, make_response, make_stream_chunks

_TEXT = "The dose is 5"
_ENVELOPE = '{"thought": "t", "action": "final", "answer": "The dose is 5"}'


@pytest.fixture(autouse=True)
def _structlog_defaults() -> None:
    structlog.reset_defaults()


async def _final(
    llm: FakeLLMClient, mode: ToolMode, *, stream: bool = False, hooks: Hooks | None = None
) -> tuple[FinalEvent, list[dict[str, object]]]:
    loop = AgentLoop(
        llm=llm,
        registry=Registry(),
        prompts=PromptSections(persona="p"),
        safety=SafetyConfig(),
        model="m",
        tool_mode=mode,
        stream=stream,
        hooks=hooks,
    )
    with capture_logs() as logs:
        events = [e async for e in loop.run([ChatMessage(role="user", content="hi")])]
    final = events[-1]
    assert isinstance(final, FinalEvent)
    return final, [dict(e) for e in logs if e["event"] == "final_answer_incomplete"]


@pytest.mark.parametrize("reason", ["stop", "length", "content_filter", "error"])
@pytest.mark.parametrize("mode", [ToolMode.NATIVE, ToolMode.JSON])
async def test_final_event_carries_the_finish_reason(mode: ToolMode, reason: FinishReason) -> None:
    text = _TEXT if mode is ToolMode.NATIVE else _ENVELOPE
    final, warnings = await _final(FakeLLMClient([make_response(text, reason)]), mode)
    assert final.text == _TEXT
    assert final.finish_reason == reason
    assert len(warnings) == (0 if reason == "stop" else 1)
    for warning in warnings:
        assert warning["log_level"] == "warning"
        assert warning["finish_reason"] == reason
        assert _TEXT not in repr(warning)


@pytest.mark.parametrize("reason", ["stop", "length", "in_progress"])
async def test_streamed_answer_reports_its_real_reason(reason: FinishReason) -> None:
    """``"in_progress"``: the stream ended without a terminal reason."""
    chunks = make_stream_chunks([_ENVELOPE[:20], _ENVELOPE[20:]])
    chunks[-1] = chunks[-1].model_copy(update={"finish_reason": reason})
    seen: list[FinishReason] = []

    def on_llm_call(
        _session_id: str | None, _request: ChatRequest, response: ChatResponse, _ms: float
    ) -> None:
        seen.append(response.finish_reason)

    final, warnings = await _final(
        FakeLLMClient([chunks]), ToolMode.JSON, stream=True, hooks=Hooks(on_llm_call=on_llm_call)
    )
    assert final.finish_reason == reason
    assert seen == [reason]
    assert len(warnings) == (0 if reason == "stop" else 1)


async def test_fallback_answer_has_no_finish_reason() -> None:
    final, warnings = await _final(FakeLLMClient([LLMError("down")]), ToolMode.NATIVE)
    assert final.finish_reason is None
    assert warnings == []
