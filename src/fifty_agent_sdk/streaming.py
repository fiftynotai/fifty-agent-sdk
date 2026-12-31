"""Typed event stream for the agent loop.

Every step of the ReACT cycle emits exactly one :class:`AgentEvent` subclass.
The union is discriminated on the literal ``event_type`` field — callers can
``match event: case ThoughtEvent(): ...`` or branch with :func:`isinstance`.

All events are frozen Pydantic v2 models with ``extra="forbid"``. The loop
assigns ``sequence`` (a monotonic per-run counter starting at 0) and
``timestamp`` (UTC) so consumers can detect drops/reorders and reconstruct
timelines.

Reserved future events:
    :class:`ToolProgressEvent` ships in the union so consumers can write
    exhaustive ``match`` statements, but the v1 loop never emits it —
    :class:`fifty_agent_sdk.tools.protocol.Tool` has no progress channel. A future
    brief that widens the tool contract (or adds a sibling streaming method)
    will be the integration point.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fifty_agent_sdk.llm.types import FinishReason
from fifty_agent_sdk.tools.protocol import ToolResult


class _EventBase(BaseModel):
    """Shared frozen base for every :class:`AgentEvent` member.

    Not part of the public API — exists only to share the
    ``model_config``, ``sequence``, and ``timestamp`` fields across every
    event class. Consumers should branch on the concrete event types or on
    ``event_type`` directly, not on this class.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sequence: int = Field(ge=0)
    timestamp: datetime


class ThoughtEvent(_EventBase):
    """The model produced reasoning text on this iteration.

    Emitted exactly once per successful parse, regardless of whether the
    parse resolved to a tool call or a final answer.

    Attributes:
        event_type: Literal discriminator; always ``"thought"``.
        text: The model's reasoning string, taken verbatim from the parser.
    """

    event_type: Literal["thought"] = "thought"
    text: str


class ActionEvent(_EventBase):
    """The model chose to invoke a tool.

    Emitted immediately after a :class:`ThoughtEvent` when the parser
    returned a :class:`fifty_agent_sdk.parser.base.ThoughtAction`.

    Attributes:
        event_type: Literal discriminator; always ``"action"``.
        tool_name: Name of the tool the model asked to invoke.
        args: The arguments the call is dispatched with. These are the
            model's arguments unless a ``before_tool`` intervention returned
            a :class:`fifty_agent_sdk.interventions.ReplaceToolArgs`, in which
            case they are the replacement (FR-003); for a call that
            ``before_tool`` denies they are the model's. Defaults to ``{}``.
    """

    event_type: Literal["action"] = "action"
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolStartedEvent(_EventBase):
    """The loop is about to dispatch a tool call.

    Emitted right before :meth:`fifty_agent_sdk.tools.registry.Registry.invoke`
    is awaited. Pairs with a later :class:`ObservationEvent` or
    :class:`ToolFailedEvent` carrying the same ``call_id``. Also emitted for a
    call that a ``before_tool`` intervention denies (FR-003), which is then
    never dispatched and ends in a :class:`ToolFailedEvent`, the same shape as
    an unregistered tool name: every tool call has exactly one
    ``ToolStartedEvent``.

    Attributes:
        event_type: Literal discriminator; always ``"tool_started"``.
        tool_name: Name of the tool being invoked.
        call_id: Opaque correlation id (UUID4 hex). Matches the id on the
            corresponding :class:`ObservationEvent` / :class:`ToolFailedEvent`.
    """

    event_type: Literal["tool_started"] = "tool_started"
    tool_name: str
    call_id: str


class ToolProgressEvent(_EventBase):
    """Reserved — the v1 loop does not emit this event.

    Included in the discriminated union so consumers can write exhaustive
    ``match`` statements and forward-compatible code. A later brief that
    widens the :class:`fifty_agent_sdk.tools.protocol.Tool` contract to support
    in-flight progress will be the integration point.

    Attributes:
        event_type: Literal discriminator; always ``"tool_progress"``.
        tool_name: Name of the in-flight tool.
        call_id: Correlation id of the originating
            :class:`ToolStartedEvent`.
        message: Human-readable progress description provided by the tool.
    """

    event_type: Literal["tool_progress"] = "tool_progress"
    tool_name: str
    call_id: str
    message: str


class ObservationEvent(_EventBase):
    """A tool returned a successful :class:`ToolResult`.

    Emitted when ``registry.invoke`` resolved to a result with
    ``is_error=False``. The full :class:`ToolResult` is carried so consumers
    can inspect the entire return value (output, is_error, error).

    Attributes:
        event_type: Literal discriminator; always ``"observation"``.
        tool_name: Name of the tool that returned.
        call_id: Correlation id of the originating
            :class:`ToolStartedEvent`.
        result: The full :class:`ToolResult` returned by the tool.
    """

    event_type: Literal["observation"] = "observation"
    tool_name: str
    call_id: str
    result: ToolResult


class ToolFailedEvent(_EventBase):
    """A tool invocation failed in a recoverable way.

    Emitted in any of the following situations:

    * The tool returned ``ToolResult(is_error=True)``.
    * :class:`fifty_agent_sdk.errors.ToolNotFound` raised (hallucinated tool name).
    * :class:`fifty_agent_sdk.errors.ToolTimeout` raised (per-tool timeout).
    * A ``before_tool`` intervention denied the call, so it never ran
      (FR-003). ``error`` is ``"Tool call denied: <reason>"``.

    The loop appends a synthesized ``role="tool"`` message to the working
    history so the model can reason about the failure on the next
    iteration. Unrecoverable SDK errors are NOT mapped to this event —
    they propagate out of the loop.

    Attributes:
        event_type: Literal discriminator; always ``"tool_failed"``.
        tool_name: Name of the tool that failed.
        call_id: Correlation id of the originating
            :class:`ToolStartedEvent`.
        error: Human-readable description of the failure.
    """

    event_type: Literal["tool_failed"] = "tool_failed"
    tool_name: str
    call_id: str
    error: str


class TokenEvent(_EventBase):
    """A piece of the answer's text.

    Only emitted when :class:`fifty_agent_sdk.loop.AgentLoop` was constructed
    with ``stream=True``. Under ``ToolMode.NATIVE`` tokens are live, and may
    also carry text the model writes before a tool call; in every other mode
    they follow the parsed answer (FR-006; see
    :mod:`fifty_agent_sdk.loop`, "Streaming semantics"). A final answer's
    tokens join to :attr:`FinalEvent.text`.

    Attributes:
        event_type: Literal discriminator; always ``"token"``.
        text: The text of this piece. Empty
            deltas are dropped by the loop and never reach consumers.
    """

    event_type: Literal["token"] = "token"
    text: str


class SpeechEvent(_EventBase):
    """A phrase of the answer that is safe to speak now.

    Only emitted when :class:`fifty_agent_sdk.loop.AgentLoop` was constructed
    with ``speak_after``, which also decides how early (see
    :mod:`fifty_agent_sdk.loop`, "Speech"). Unlike :class:`TokenEvent` text, a
    phrase is never followed by a tool call. The phrases of a run join to
    :attr:`FinalEvent.text`, apart from whitespace at its end, with two
    exceptions: once the answer is known to be incomplete (see
    :attr:`FinalEvent.finish_reason`) no more are sent, so there may be none,
    and none come after an :class:`ErrorEvent`.

    Attributes:
        event_type: Literal discriminator; always ``"speech"``.
        text: The phrase, exactly as the model wrote it.
    """

    event_type: Literal["speech"] = "speech"
    text: str


class FinalEvent(_EventBase):
    """The terminal answer for this run.

    Every successful or safety-terminated ``run()`` ends with exactly one
    :class:`FinalEvent`. Consumers may rely on this as their "iteration
    done" signal.

    Attributes:
        event_type: Literal discriminator; always ``"final"``.
        text: The terminal answer text. On safety-cap termination
            (``error_type="MaxIterationsExceeded"``) this is
            :attr:`fifty_agent_sdk.safety.SafetyConfig.fallback_message`; on
            parser error or LLM error termination it is
            :attr:`fifty_agent_sdk.safety.SafetyConfig.error_fallback_message`
            (BR-021; before 1.11.0 those also used ``fallback_message``). On
            those paths it is never the error's message.
        raw_completion: The raw LLM completion that produced this answer
            (the JSON envelope under JSON-mode). Set ONLY on the happy-path
            :class:`fifty_agent_sdk.parser.base.FinalAnswer` branch; ``None`` on
            every safety-fallback path (LLM error, parser error, iteration
            cap). This is what the
            :class:`fifty_agent_sdk.runner.AgentRunner` persists when present,
            so multi-turn sessions get a faithful assistant turn — turn
            ``N+1`` then sees the same structured envelope shape the
            provider produced on turn ``N``, which is what JSON-mode
            parsers (and provider format detectors) rely on. The default
            of ``None`` keeps the model backward-compatible for callers
            that ignore the field.
        finish_reason: Why the provider stopped writing this answer (BR-034).
            ``"stop"`` is a complete answer. ``"length"``,
            ``"content_filter"`` and ``"error"`` mean ``text`` is cut off or
            filtered, and ``"in_progress"`` that a stream ended without
            saying why, so ``text`` may be cut off too. ``None`` on the
            safety-fallback paths, where no completion produced ``text``.
    """

    event_type: Literal["final"] = "final"
    text: str
    raw_completion: str | None = None
    finish_reason: FinishReason | None = None


class ErrorEvent(_EventBase):
    """A non-recoverable failure occurred and the run is about to terminate.

    Always followed by a :class:`FinalEvent`. That event carries
    :attr:`fifty_agent_sdk.safety.SafetyConfig.fallback_message` when
    ``error_type == "MaxIterationsExceeded"``, and
    :attr:`fifty_agent_sdk.safety.SafetyConfig.error_fallback_message` for
    ``"LLMError"`` and ``"ParserError"`` (BR-021). Consumers can
    pattern-match on ``error_type`` to take application-specific action
    (for instance, re-raising :class:`fifty_agent_sdk.errors.MaxIterationsExceeded`
    when ``error_type == "MaxIterationsExceeded"``).

    Attributes:
        event_type: Literal discriminator; always ``"error"``.
        error_type: Short tag identifying the kind of failure (e.g.
            ``"LLMError"``, ``"ParserError"``, ``"MaxIterationsExceeded"``).
        message: Human-readable failure description, for diagnostics. Not
            end-user text: for an ``"LLMError"`` it is the error's message,
            which from :class:`fifty_agent_sdk.llm.openai_compat.
            OpenAICompatibleClient` is often the provider's own error text
            and may quote its response body (since 1.11.0 the provider-body
            errors listed in that client's module docstring quote up to 500
            characters of the body, except an ``"UndecodableProviderBody"``
            from ``stream()``, which quotes the decoder's error instead;
            4xx/5xx text is not cut, as before). Show the
            following :class:`FinalEvent` to end users instead.
        context: Structured debugging payload forwarded verbatim from the
            originating error (when applicable). Always a ``dict``,
            defaults to ``{}``. For an ``"LLMError"`` from
            :class:`fifty_agent_sdk.llm.openai_compat.OpenAICompatibleClient`,
            ``context["type"]`` classifies the failure, for example
            ``"ContextLengthExceeded"`` when the provider's error names a
            context-window overflow on a path that client classifies (its
            module docstring lists those paths and the ones it does not;
            BR-021).
    """

    event_type: Literal["error"] = "error"
    error_type: str
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


AgentEvent = Annotated[
    ThoughtEvent
    | ActionEvent
    | ToolStartedEvent
    | ToolProgressEvent
    | ObservationEvent
    | ToolFailedEvent
    | TokenEvent
    | SpeechEvent
    | FinalEvent
    | ErrorEvent,
    Field(discriminator="event_type"),
]
"""Discriminated union of every event the loop may emit.

Use with :class:`pydantic.TypeAdapter` for programmatic round-trip
validation, or branch on :func:`isinstance` against the concrete event
classes for ergonomic match-style consumption.
"""


__all__ = [
    "ActionEvent",
    "AgentEvent",
    "ErrorEvent",
    "FinalEvent",
    "ObservationEvent",
    "SpeechEvent",
    "ThoughtEvent",
    "TokenEvent",
    "ToolFailedEvent",
    "ToolProgressEvent",
    "ToolStartedEvent",
]
