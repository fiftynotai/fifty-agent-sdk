"""Which tool call is running (FR-007).

A :class:`~fifty_agent_sdk.tools.protocol.Tool` receives only the model's
arguments. A tool that hands work to something outside the run, such as a
browser or a device, also needs the call's id, to match its request to the
events the run emits, and must never take that id from the model.
:func:`current_tool_call` gives it.

The context is a :class:`~contextvars.ContextVar` that
:class:`~fifty_agent_sdk.loop.AgentLoop` sets around each dispatch, so calls
that run at the same time stay apart. Tasks a tool starts, and
:func:`asyncio.to_thread`, inherit it, as they do any context variable: a task
that outlives its call still sees that call.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """The tool call being served.

    A dataclass and not a Pydantic model: it repeats values the run already
    holds, and checking them again could only stop a run that worked before.

    Attributes:
        session_id: The session the run belongs to; ``None`` when
            :meth:`AgentLoop.run <fifty_agent_sdk.loop.AgentLoop.run>` was
            called directly and without one.
        call_id: The id on this call's
            :class:`~fifty_agent_sdk.streaming.ToolStartedEvent` and on the
            event that ends it.
        tool_name: The name the tool was called by.
    """

    session_id: str | None
    call_id: str
    tool_name: str


_current: ContextVar[ToolCallContext | None] = ContextVar("fifty_agent_sdk_tool_call", default=None)


def current_tool_call() -> ToolCallContext | None:
    """The call the running tool is serving, or ``None`` outside a tool.

    It is also ``None`` in a tool that is invoked directly and not by an
    :class:`~fifty_agent_sdk.loop.AgentLoop`, as in a unit test.
    """
    return _current.get()


@contextmanager
def serving_tool_call(call: ToolCallContext) -> Iterator[None]:
    """Make ``call`` the current one for the duration of the block."""
    token = _current.set(call)
    try:
        yield
    finally:
        # A run that Python collects can be closed from another context, where the
        # token is not valid and there is nothing to restore.
        with suppress(ValueError):
            _current.reset(token)


__all__ = ["ToolCallContext", "current_tool_call", "serving_tool_call"]
