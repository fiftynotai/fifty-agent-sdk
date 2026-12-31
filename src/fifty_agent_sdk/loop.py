"""ReACT loop entry point.

:class:`AgentLoop` is the orchestrator that drives a Thought-Action-Observation
cycle against a pluggable LLM, parser, tool registry, and prompt set. It is
the bridge that turns the four foundation layers (BR-003 prompts, BR-004
tools, BR-005 parser, BR-003 LLM) into a single async iterator of typed
:class:`fifty_agent_sdk.streaming.AgentEvent` values.

Tool modes (FR-001)
    ``AgentLoop(tool_mode=...)`` takes a :class:`fifty_agent_sdk.tool_mode.
    ToolMode` (``JSON``, ``PROSE`` or ``NATIVE``) that sets the text parser,
    output format, tool-result role, tool declaration and parser-retry
    reminder together; see :mod:`fifty_agent_sdk.tool_mode` for the table and
    the conflict rule. Under ``NATIVE`` a tool call is only ever a structured
    ``tool_calls`` entry: text is always the final answer, so a
    ``role="tool"`` reply always follows an assistant turn whose
    ``tool_calls`` carry its id. When ``tool_mode`` is omitted the loop
    sends the same request bodies (same keys, values and JSON types) and
    system prompt as 1.7.0, including the four independent knobs, apart
    from the changes 2.0.0 makes (see the CHANGELOG); before those, the one
    event-level change was ``ThoughtEvent.text`` on native tool turns (see
    CHANGELOG).

Request options (FR-002)
    ``AgentLoop(reasoning_effort=..., temperature=...)`` set request parameters
    on EVERY request the loop builds. All of them go through the single
    ``_build_request`` call site: tool steps, parser-retry and
    require-tool-before-final re-asks, native and streamed turns. With both
    kwargs omitted the loop sends the same request bodies as 1.8.0 (same keys,
    values and JSON types), apart from the changes 2.0.0 makes (see the
    CHANGELOG). The two are independent: setting
    ``reasoning_effort`` never drops or changes ``temperature``.

Interventions (FR-003)
    ``AgentLoop(interventions=...)`` takes a :class:`fifty_agent_sdk.
    interventions.Interventions`, the loop's only value-honouring hooks (a
    Runner has none). ``before_tool`` runs before each tool call's
    ``ActionEvent`` and may deny the call or replace its arguments.
    ``after_tool`` runs after each dispatched call's terminal event has been
    yielded, and a note it returns is appended after a blank line to that
    call's observation, at one point in :meth:`AgentLoop._build_tool_message`,
    so every tool mode and role gets the same suffix. Notes and denials live
    in the working list for the rest of the run and are never persisted.
    With ``interventions`` omitted the loop sends the same request bodies
    (same keys, values and JSON types) and emits the same event stream as
    1.9.0 (timestamps and minted ids aside, and apart from the
    changes 2.0.0 makes, see the CHANGELOG); see
    :mod:`fifty_agent_sdk.interventions` for the contract.

Skills (FR-004)
    ``AgentLoop(skills=...)`` takes a :class:`fifty_agent_sdk.skills.SkillSet`.
    The loop renders its catalog (each skill's name and description) into the
    system prompt's ``# Skills`` section, between ``# Tools`` and
    ``# Output Format``, once, at construction, and adds the set's load tool
    (``load_skill`` by default) to the tools the model sees: last in the
    prompt-side ``# Tools`` block under ``ToolMode.JSON`` / ``PROSE`` and the
    legacy text path, last in the ``tools`` request parameter when tools are
    declared natively. The caller's :class:`~fifty_agent_sdk.tools.registry.
    Registry` is NOT modified: the load tool lives in a private one-tool
    ``Registry``, and the loop sends calls to that name there and every other
    call to the caller's registry, through the same ``Registry.invoke`` (same
    timeout, same exception classification). A host tool registered under the
    load tool's name after construction is shadowed by the loop's tool, in
    the declaration and in dispatch. The load tool is an ordinary tool to the
    rest of the loop: interventions and hooks see its calls, and a call to it
    counts for ``require_tool_before_final``. A loaded skill body is a tool
    result: it lasts for the run and, like every tool roundtrip, is never
    persisted; the catalog is part of the loop's own system prompt, which a
    Runner never persists either. With ``skills`` omitted, or an empty
    ``SkillSet``, the loop sends the same request bodies (same keys, values
    and JSON types), the same system prompt and the same event stream as
    1.11.0 (timestamps and minted ids aside, and apart from the
    changes 2.0.0 makes, see the CHANGELOG). That statement compares with
    1.11.0, which already has every change the seven scope paragraphs below
    describe (BR-020 to BR-028, changes since 1.10.1), so those scopes do not
    apply to it; they scope the statements that compare with 1.7.0, 1.8.0
    and 1.9.0.

Non-ASCII text (BR-020)
    Since 1.11.0, JSON the SDK writes for the model carries non-ASCII text
    literally instead of as ``\\uXXXX`` escapes: non-string tool results,
    the text-mode tool list, and the ``arguments`` string of a replayed
    native tool call (a value holding a surrogate code point keeps the
    escaped form; see :mod:`fifty_agent_sdk._model_json`). The
    release-equivalence statements in this module (above, in
    :class:`AgentLoop`'s Args and in its ``__init__`` comments), and the
    matching ones in :mod:`fifty_agent_sdk.tool_mode` and
    :mod:`fifty_agent_sdk.interventions`, were measured with golden fixtures
    in which that JSON contains only code points U+0000-U+007E, and they hold
    for runs where it does.

Error-path final text (BR-021)
    Since 1.11.0 a run that ends on an ``LLMError`` or a ``ParserError`` ends
    with :attr:`SafetyConfig.error_fallback_message`, where earlier releases
    used ``fallback_message``. An ``LLMError`` from
    :class:`~fifty_agent_sdk.llm.openai_compat.OpenAICompatibleClient` can
    carry a different message and ``context`` for the same provider answer.
    A streamed request answered with a 200 that is not labelled
    ``text/event-stream`` and yields no chunk now ends the run after one
    request with an ``LLMError``, where earlier releases, with the shipped
    text parsers, ended it with a ``ParserError``, after a parser retry when
    that is enabled. The golden fixtures that record events (the 1.9.0 and,
    since FR-004, 1.11.0 baselines and the skills forward pin) hold no run
    that ends on an ``ErrorEvent``. The release-equivalence
    statements in this module (above, in :class:`AgentLoop`'s Args and in
    its ``__init__`` comments),
    and the matching ones in :mod:`fifty_agent_sdk.tool_mode` and
    :mod:`fifty_agent_sdk.interventions`, are claimed only for runs that do
    not end on an ``LLMError`` or a ``ParserError``.

Tool-argument nesting (BR-019)
    Since 1.11.0 the shipped
    :class:`~fifty_agent_sdk.llm.openai_compat.OpenAICompatibleClient`,
    :class:`~fifty_agent_sdk.parser.json_mode.JsonModeParser` and
    :class:`~fifty_agent_sdk.parser.prose_mode.ProseModeParser` check the
    text they are about to decode (a native call's ``arguments``; in JSON
    mode the whole completion and its recovery candidate; in PROSE mode the
    ``Action Input:`` body and its recovery candidate) before decoding it,
    and refuse tool arguments nested deeper than 64 levels (one level per
    JSON object or array, the JSON-mode envelope counting one more;
    :mod:`fifty_agent_sdk._json_depth`). Earlier
    releases decoded and dispatched every such argument ``json.loads`` could
    decode. On a native turn the run now ends on that turn, with no further
    request, with an ``LLMError`` (``MalformedResponse``), and none of that
    turn's tools runs. In JSON and PROSE mode the parser first sends a
    refused text to its recovery pass; a ``ParserError`` from the refusal
    takes the parser retry when it is enabled. A custom ``LLMClient`` or ``Parser`` is
    not checked. The check refuses no text in any golden scenario, whose
    tool arguments nest at most 1 level. The release-equivalence statements
    in this module (above, in :class:`AgentLoop`'s Args and in its
    ``__init__`` comments), and the matching ones in
    :mod:`fifty_agent_sdk.tool_mode` and :mod:`fifty_agent_sdk.interventions`,
    are claimed only for runs in which that check refuses no text. A
    JSON-mode or PROSE text it refuses goes to the parser's recovery pass,
    so such a run can differ from earlier releases even when its tool
    arguments nest at most 64 levels.

Tool-result text (BR-022)
    Since 1.11.0 the text of each tool-result message the loop builds has
    every surrogate code point (U+D800-U+DFFF), which UTF-8 cannot encode,
    written as its six-character ``\\udXXX`` escape
    (:func:`fifty_agent_sdk._model_json.escape_surrogates`), whatever
    produced the text: a string result, an ``is_error`` text, an
    ``after_tool`` note, a denial reason or the ``repr`` fallback. The model
    cannot tell that escape from the same six characters typed. A
    non-string result that ``json.dumps`` cannot render because it nests
    too deeply, or whose ``repr`` fallback raises, is sent as a fixed
    sentence, a WARNING ``tool_output_not_rendered`` is logged, and the run
    continues; any ``Exception`` from ``json.dumps`` other than
    ``TypeError``, ``ValueError`` or ``RecursionError`` (one raised by a
    value's ``__str__``, say) now falls back to ``repr``, as those first
    two always did (``_serialize_tool_output``). Before, each of these ended ``run()``
    with a raw exception and no ``ErrorEvent`` or ``FinalEvent``: the
    surrogate code point in the shipped client, whose
    ``openai`` releases BR-022 measured (2.43.0, 2.54.0) encode the request
    body as strict UTF-8, and the others in the loop itself. A custom
    ``LLMClient`` received the surrogate code point itself. A non-string
    result is now rendered once per call instead of twice. Events still
    carry the tool's own value and text. The release-equivalence
    statements in this module (above, in :class:`AgentLoop`'s Args and in
    its ``__init__`` comments), and the matching ones in
    :mod:`fifty_agent_sdk.tool_mode` and :mod:`fifty_agent_sdk.interventions`,
    are claimed only for runs in which the escape changes no tool-result
    message (no text that goes into one holds a surrogate code point) and
    every non-string tool result renders to the text 1.10.1 rendered: JSON,
    or ``repr`` after a ``TypeError`` or ``ValueError`` from
    ``json.dumps``. A value whose ``__str__`` returns different text on
    each call is outside that scope: it now renders once, so the
    ``"user"`` and ``"assistant"`` roles show its first text where they
    showed its second. No golden scenario's tool-result text held a
    surrogate code point before the escape, and every successful tool
    result in them renders as JSON. The loop passes text it does not build
    to the ``LLMClient`` as it is (the model's own completion, its tool
    names in an assistant turn or a tool reply's ``name``, messages passed
    to ``run()``); a tool name the loop quotes in tool-result text is
    escaped with that text, and so is the name in its ``tool_invoked``
    debug log line. The shipped client escapes the fields the model writes
    when it sends them (see "Model-written text in requests (BR-024)").

Model-written text in requests (BR-024)
    Since 1.11.0 the shipped
    :class:`~fifty_agent_sdk.llm.openai_compat.OpenAICompatibleClient`
    writes each surrogate code point in an assistant message's content, a
    tool call's name and a ``"tool"`` message's name as its ``\\udXXX``
    escape when it sends a request. That text comes from the model (a
    completion echoed back on a tool step, a parser retry or a require-tool
    re-ask; a native tool call's name or its turn's content; a tool name
    :class:`~fifty_agent_sdk.parser.json_mode.JsonModeParser` decoded from
    an escape and sent as the tool reply's name) or from an assistant
    message passed to :meth:`AgentLoop.run`, such as a final answer the
    Runner stored. Before, the request carrying it was not sent and
    ``run()`` ended with a raw ``UnicodeEncodeError`` and no ``ErrorEvent``
    or ``FinalEvent`` (BR-024 probe P4, ``openai`` 2.43.0 and 2.54.0 on
    CPython 3.14.3, 2.54.0 on 3.11.15 and 3.13.2, structlog silenced). The
    ``tool_invoked`` debug log line writes the model's tool name with the
    same escape: under structlog's default configuration, which prints to
    stdout, a strict UTF-8 stdout (a file or a TTY under a UTF-8 locale)
    made that line raise ``UnicodeEncodeError`` first, before the request,
    unless the name held a space, tab, ``=``, a quote or a line break, which
    the default renderer writes with ``repr`` (BR-024 evidence, rounds 2 and
    3); with a JSON renderer the line now shows the escape's backslash escaped again.
    Otherwise the client's escape exists only in the request, and the model cannot
    tell it from the same six characters typed: the messages the loop builds, its
    events and the messages the Runner passes to its state store keep the model's
    text (since BR-025 ``SqlStateStore`` and ``RedisStateStore`` store such text with
    the same escape), and a custom ``LLMClient`` receives it as before. User and
    system messages are sent as they are. The release-equivalence statements in
    this module (above, in :class:`AgentLoop`'s Args and in its
    ``__init__`` comments), and the matching ones in
    :mod:`fifty_agent_sdk.tool_mode` and :mod:`fifty_agent_sdk.interventions`,
    are claimed only for runs in which no text that goes into an assistant
    message's content, a tool call's name or a ``"tool"`` message's name
    holds a surrogate code point. No golden scenario holds such text
    (BR-024 probe P5).

Log keys under stdlib logging (BR-026)
    Since 1.11.0 the loop's ``tool_invoked`` debug line logs the tool name
    under ``tool_name``, not ``name``, which stdlib's ``LogRecord`` reserves.
    When structlog passed the loop's log keys to stdlib ``logging`` as a
    record's ``extra``, as ``structlog.stdlib.render_to_log_kwargs`` and
    ``render_to_log_args_and_kwargs`` do, with DEBUG enabled for the
    ``fifty_agent_sdk.loop`` logger, that line raised ``KeyError`` at the
    run's first dispatched tool call, with no ``FinalEvent``, on 1.7.0,
    1.8.0, 1.9.0 and 1.10.1 (measured with those two recipes and structlog
    26.1.0; the CHANGELOG names the interpreters and the cases run on each
    release). Such a run now continues. The release-equivalence statements
    in this module (above, in :class:`AgentLoop`'s Args and in its
    ``__init__`` comments), and the matching ones in
    :mod:`fifty_agent_sdk.tool_mode` and :mod:`fifty_agent_sdk.interventions`,
    are claimed only for runs that do not dispatch a tool call under such a
    configuration. No golden scenario routes structlog through stdlib (by
    reading).

Control characters in log values (BR-028)
    Since 1.11.0 the ``tool_invoked`` debug line also writes each control
    character (U+0000-U+001F, U+007F-U+009F) in the model's tool name as six
    characters, a backslash, ``u`` and four lowercase hex digits
    (:func:`fifty_agent_sdk._model_json.escape_for_log`), which cannot be
    told apart from the same six characters typed. Under structlog's default
    configuration, which prints to stdout, such a character reached the
    output as it was unless the name held a space, tab, ``=``, a quote, CR
    or LF (structlog 26.1.0; with 24.1.0, whatever the name held). Events
    and requests keep the model's name. On a stream whose encoding cannot
    encode a C1 control character (U+0080-U+009F), such as an ASCII or
    cp1252 stdout, a dispatched call whose name held one, and on structlog
    26.1.0 none of those characters, made that line raise
    ``UnicodeEncodeError`` out of :meth:`AgentLoop.run` (after one request
    when the first response named it), with no ``FinalEvent``, before BR-028
    and on 1.7.0, 1.8.0, 1.9.0 and 1.10.1; such a run now continues
    (measured; the CHANGELOG names the library sets). An MCP tool call whose
    error hook line logged such a name holding a C1 control character, or a
    surrogate code point (on any strict stream, UTF-8 included), got that
    exception's text as its error result instead of the ``isError`` message
    (measured through ``Registry.invoke``). The release-equivalence
    statements in this module (above, in :class:`AgentLoop`'s Args and in
    its ``__init__`` comments), and the matching ones in
    :mod:`fifty_agent_sdk.tool_mode` and :mod:`fifty_agent_sdk.interventions`,
    are claimed only for runs in which no value the SDK escapes for a log
    line held, before the escape, a character that the stream structlog
    writes that line to cannot encode. With structlog 26.1.0 that includes a
    run that now raises: a name whose only characters from the renderer's
    ``repr`` list were a tab, CR or LF was written with ``repr``, which
    escaped a character such as U+202E or NBSP in it, and it is now written
    as it is after the escape (measured with structlog 26.1.0 for U+202E,
    U+200B and NBSP after a tab or LF, on ASCII and cp1252 streams, NBSP on
    ASCII only; such a run completed before BR-028, and with U+202E after a
    tab also on 1.7.0, 1.8.0, 1.9.0 and 1.10.1). The golden tests capture no log lines, no golden
    scenario uses MCP, and the golden fixtures hold no control character
    other than line feed, none in a tool name, and no surrogate code point.

Statelessness
    Every :meth:`AgentLoop.run` call is its own scoped iteration. The
    loop holds no state across calls — conversation persistence and
    retry orchestration are a higher Runner's job (see BR-007).

System prompt snapshot
    The system prompt is constructed ONCE at ``AgentLoop.__init__``
    from a snapshot of :meth:`fifty_agent_sdk.tools.registry.Registry.list`.
    In the text modes (``ToolMode.JSON`` / ``ToolMode.PROSE``, or the legacy
    default), tools registered AFTER construction are NOT visible to the
    model. Dynamic-tool consumers must rebuild the loop.
    Under native-tools mode (``ToolMode.NATIVE``, or
    :attr:`fifty_agent_sdk.safety.SafetyConfig.native_tools_enabled` on the
    legacy path) the prompt-side tool block is suppressed and the OpenAI ``tools`` request
    param is rebuilt from the registry on EVERY iteration, so late
    registrations ARE declared to the provider on subsequent turns.

Cancellation
    :class:`asyncio.CancelledError` propagates untouched. The most
    recent tool call may still be running depending on its own
    cancellation discipline (see the
    :class:`fifty_agent_sdk.tools.protocol.Tool` contract).

Streaming semantics
    When ``stream=True``, :class:`fifty_agent_sdk.streaming.TokenEvent` deltas
    carry the answer's text (FR-006). When they arrive depends on the mode.

    ``ToolMode.NATIVE`` is live: each piece is yielded as the model writes it,
    before that turn's ``ThoughtEvent``. Text the model writes before calling
    a tool is streamed too, and is then followed by an ``ActionEvent``
    instead of a ``FinalEvent``; a UI should treat tokens as provisional until
    then. If the provider fails mid-answer, the tokens already sent are
    followed by an ``ErrorEvent`` and the fallback ``FinalEvent``. While
    ``SafetyConfig.require_tool_before_final`` could still reject the answer,
    nothing is streamed.

    ``JSON``, ``PROSE`` and custom parsers need the whole completion to tell a
    tool call from an answer, so their tokens come after it is parsed: the
    original pieces when they are exactly the answer, otherwise the answer as
    one token. Before 2.0.0 they were the raw pieces, envelope included.

    A final answer's tokens join to ``FinalEvent.text``. The legacy
    ``SafetyConfig(native_tools_enabled=True)`` does not stream; use
    ``tool_mode=ToolMode.NATIVE``.

Speech
    With ``speak_after`` set, the answer also comes as
    :class:`fifty_agent_sdk.streaming.SpeechEvent` phrases. Only text that is
    certain to be the answer is sent, so a phrase is never followed by a tool
    call.

    Under ``ToolMode.NATIVE`` with ``stream=True``, phrases go out while the
    model is still writing in two cases:

    * The step before ran only tools named in ``speak_after``, and all of them
      succeeded. The next request then has ``tool_choice="none"``, which tells
      the model not to call another tool, so name only tools after which it
      should answer.
    * The request offers no tools, and
      ``SafetyConfig.require_tool_before_final`` cannot still reject the
      answer.

    In every other case the phrases come once the answer is complete, right
    before the ``FinalEvent``. That is so for a direct answer while tools are
    offered, after a tool that failed, was denied or is not named, in the
    other tool modes, and without ``stream=True``.

    An incomplete answer is not spoken to its end. Once its ``finish_reason``
    is known to be ``"length"``, ``"content_filter"`` or ``"error"``, or its
    stream ended without one (``"in_progress"``), no more phrases are sent: none
    at all if they waited for the complete answer. Phrases that already went
    out cannot be taken back. ``FinalEvent`` still has the whole text and the
    reason, so a host that wants to say something then can. Under
    ``ToolMode.NATIVE`` a refusal in OpenAI's ``refusal`` field comes as
    ``"content_filter"`` (``"length"`` when cut off), so it is held back too.

    If the provider returns tool calls in a reply that is spoken early, after a
    phrase was sent, or held back because it came with the reason for an
    incomplete answer, they are not run, and the warning
    ``native_tool_calls_ignored`` is logged. The text after an ``ErrorEvent`` is not sent as speech.
"""

from __future__ import annotations

import asyncio
import enum
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Collection, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, TypeVar
from uuid import uuid4

import structlog
from pydantic import ValidationError

from fifty_agent_sdk._model_json import dumps_for_model, escape_for_log, escape_surrogates
from fifty_agent_sdk._phrases import Phrases
from fifty_agent_sdk.errors import (
    AgentSdkError,
    LLMError,
    ParserError,
    ToolNotFound,
    ToolTimeout,
)
from fifty_agent_sdk.interventions import (
    _AFTER_TOOL_SEPARATOR,
    AfterToolHook,
    BeforeToolFallback,
    BeforeToolHook,
    Interventions,
    _apply_after_tool,
    _apply_before_tool,
)
from fifty_agent_sdk.llm.protocol import LLMClient
from fifty_agent_sdk.llm.types import (
    _REASONING_EFFORT_PATTERN,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ToolCall,
    Usage,
)
from fifty_agent_sdk.observability import Hooks
from fifty_agent_sdk.observability.hooks import invoke_hook
from fifty_agent_sdk.parser.base import FinalAnswer, MultiAction, Parser, ParseResult
from fifty_agent_sdk.parser.native_tools import NativeToolsParser
from fifty_agent_sdk.prompts import PromptSections, render_system_prompt
from fifty_agent_sdk.safety import SafetyConfig
from fifty_agent_sdk.skills.skill_set import SkillSet
from fifty_agent_sdk.streaming import (
    ActionEvent,
    AgentEvent,
    ErrorEvent,
    FinalEvent,
    ObservationEvent,
    SpeechEvent,
    ThoughtEvent,
    TokenEvent,
    ToolFailedEvent,
    ToolStartedEvent,
)
from fifty_agent_sdk.tool_mode import ToolMode, _resolve_tool_mode
from fifty_agent_sdk.tools.context import ToolCallContext, serving_tool_call
from fifty_agent_sdk.tools.protocol import Tool, ToolResult
from fifty_agent_sdk.tools.registry import Registry

_log: Final = structlog.get_logger(__name__)
"""Module-level structured logger. INFO at iteration boundaries; DEBUG per sub-event."""


class _Unset(enum.Enum):
    """Private "not passed" marker for ``AgentLoop(temperature=...)`` (FR-002 D9).

    ``temperature=None`` is a real instruction (omit the key from every
    request), so ``None`` cannot also mean "not passed". A single-member enum
    lets mypy narrow ``is _UNSET`` / ``is not _UNSET`` exactly, which a bare
    ``object()`` sentinel does not. Consumers never pass it: they omit the
    kwarg. Not exported and not part of the public API.
    """

    UNSET = "UNSET"


_UNSET: Final = _Unset.UNSET
"""The single :class:`_Unset` member, the default of ``AgentLoop(temperature=)``."""


@dataclass(frozen=True, slots=True)
class _DeniedCall:
    """A batch member that ``before_tool`` denied, carried through the gather (FR-003 D3).

    ``_run_one`` returns it at once, without taking a semaphore slot, so the
    gathered results stay index-aligned with the calls. The classification
    loop turns it into a ``ToolFailedEvent`` and the denial observation.

    Attributes:
        text: The full denial text, ``"Tool call denied: <reason>"``.
    """

    text: str


_AgentEventT = TypeVar(
    "_AgentEventT",
    ThoughtEvent,
    ActionEvent,
    ToolStartedEvent,
    ObservationEvent,
    ToolFailedEvent,
    TokenEvent,
    SpeechEvent,
    FinalEvent,
    ErrorEvent,
)
"""Constrained TypeVar over the concrete event classes emitted by the loop.

Excludes :class:`fifty_agent_sdk.streaming.ToolProgressEvent` because the v1 loop
does not emit it (see :mod:`fifty_agent_sdk.streaming` for the reservation rationale).
"""


def _render_tool_descriptions(tools: list[Tool]) -> str:
    """Format a snapshot of registered tools for the system prompt.

    Output is deterministic — same input always produces the same string.
    Empty list returns ``""`` so :func:`render_system_prompt` will omit
    the tool section entirely.

    Format::

        - <name>: <description>
          args: <JSON of schema.properties with sorted keys, non-ASCII literal>

    The ``args`` JSON comes from :func:`fifty_agent_sdk._model_json.dumps_for_model`
    (BR-020), so non-ASCII text in a property ``description`` or ``enum``
    reaches the system prompt as written rather than as ``\\uXXXX`` escapes.

    Args:
        tools: Snapshot of registered tools from
            :meth:`fifty_agent_sdk.tools.registry.Registry.list`.

    Returns:
        A formatted block describing each tool, or ``""`` for an empty
        list.
    """
    if not tools:
        return ""
    lines: list[str] = []
    for tool in tools:
        args_json = dumps_for_model(tool.schema.properties, sort_keys=True)
        lines.append(f"- {tool.name}: {tool.description}\n  args: {args_json}")
    return "\n".join(lines)


def _render_openai_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """Build the OpenAI ``tools`` request-param envelope from registered tools.

    Each tool becomes::

        {"type": "function",
         "function": {"name": t.name, "description": t.description,
                      "parameters": {"type": t.schema.type,
                                     "properties": t.schema.properties,
                                     "required": t.schema.required,
                                     "additionalProperties": t.schema.additionalProperties}}}

    The ``parameters`` sub-object mirrors the four fields on
    :class:`fifty_agent_sdk.tools.protocol.ToolSchema` exactly. This is only
    called when native tools are declared — ``tool_mode=ToolMode.NATIVE``, or
    :attr:`SafetyConfig.native_tools_enabled` on the legacy path. Every other
    path never builds this envelope, so no tool declaration reaches the wire
    and the request is byte-for-byte pre-BR-008.

    Args:
        tools: Snapshot of registered tools from
            :meth:`fifty_agent_sdk.tools.registry.Registry.list`.

    Returns:
        A list of OpenAI ``tools`` entries, one per tool. Empty list for an
        empty tool set (the caller decides whether to omit the param —
        ``ToolMode.NATIVE`` omits it, the legacy flag sends ``[]``).
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": tool.schema.type,
                    "properties": tool.schema.properties,
                    "required": tool.schema.required,
                    "additionalProperties": tool.schema.additionalProperties,
                },
            },
        }
        for tool in tools
    ]


_UNRENDERED_TOOL_OUTPUT: Final = (
    "The tool's output could not be converted to text, so it is not shown."
)
"""What the model reads for a tool result that cannot be converted to text (BR-022).

Fixed and ASCII. It quotes nothing from the value or from the exception, so
a failing value cannot put its own text in front of the model this way.
:func:`_serialize_tool_output` returns it, and the call sites lay it out like
any successful result (``Tool <name> returned: ...`` outside the ``"tool"``
role).
"""


def _serialize_tool_output(
    output: Any,
    *,
    call_id: str | None = None,
    run_id: str | None = None,
) -> str:
    """Convert a tool's return value into the text of its tool-result message.

    Steps, in order:

    1. A ``str`` is returned unchanged. A surrogate code point in it is
       escaped later, with the rest of the message, by
       :meth:`AgentLoop._build_tool_message` (BR-022).
    2. Anything else goes to
       :func:`fifty_agent_sdk._model_json.dumps_for_model` with
       ``default=str``, which converts values JSON has no type for
       (datetimes, paths, custom classes) with their ``__str__``. Non-ASCII
       text stays literal (BR-020); a value holding a surrogate code point
       gets the escaped form.
    3. If that raises ``RecursionError``, the fixed sentence
       :data:`_UNRENDERED_TOOL_OUTPUT` is returned and ``repr`` is not tried
       (BR-022). It is raised when the value nests deeper than ``json.dumps``
       reaches from this call's stack, which depends on the interpreter,
       the value's shape and how deep the stack already is. For scale,
       inside async pytest tests ``dumps_for_model`` rendered a dict chain
       ``{"a": {"a": ...}}`` about 950 levels deep on CPython 3.11.15,
       about 9,980 on 3.13.2 and about 61,470 on 3.14.3 (about 104,500 for
       a list chain there); each figure moved by up to 10 levels between
       the test harnesses BR-022 measured in. These are examples, not a
       bound the SDK sets. It is also raised when
       ``default=str`` calls a ``__str__`` that recurses without end, for
       example the default ``__str__`` of an object whose ``__repr__``
       returns ``repr(self)``.
    4. If it raises any other ``Exception``, ``repr(output)`` is returned.
       1.10.1 did this for ``TypeError`` (for example a tuple key) and
       ``ValueError`` (for example a circular reference). Since 1.11.0 it
       also covers an exception raised by a value's ``__str__`` under
       ``default=str`` (BR-022 measured ``RuntimeError`` and ``KeyError``),
       which used to propagate.
    5. If that ``repr`` raises any ``Exception``, the fixed sentence is
       returned (BR-022). Measured cases: an ``int`` with more digits than
       ``sys.get_int_max_str_digits()`` allows (4300 by default), bare or
       inside a container, makes ``json.dumps`` and ``repr`` both raise
       ``ValueError``; and a value whose ``__str__`` and ``__repr__`` both
       raise.

    Each time the fixed sentence is returned, one WARNING
    ``tool_output_not_rendered`` is logged with ``call_id``, ``run_id``,
    ``output_type`` (the value's type name) and ``error_type`` (the
    exception's type name), never the value or the exception's text. The
    ``repr`` route logs nothing, as in 1.10.1.

    Not caught: a ``BaseException`` that is not an ``Exception``
    (``KeyboardInterrupt``, ``SystemExit``, ``asyncio.CancelledError``)
    propagates, and so does an exception raised by the WARNING call itself.
    Nothing here bounds the time or memory ``json.dumps`` or ``repr`` spend
    on a value they can render, or the time they spend before they fail.

    Args:
        output: Anything a tool may return as :attr:`fifty_agent_sdk.tools.
            protocol.ToolResult.output`.
        call_id: The call's id, for the WARNING only.
        run_id: The run's id, for the WARNING only.

    Returns:
        ``output`` itself when it is a ``str``; otherwise its JSON text, its
        ``repr``, or :data:`_UNRENDERED_TOOL_OUTPUT`.
    """
    if isinstance(output, str):
        return output
    try:
        # BR-020: the ``UnicodeEncodeError`` a surrogate code point causes is
        # a ``ValueError`` subclass, but the helper handles it, so it never
        # reaches the ``repr`` arm below (pinned by
        # test_serialize_tool_output_lone_surrogate_keeps_json_not_repr).
        return dumps_for_model(output, default=str)
    except RecursionError as exc:
        # BR-022: this arm must stay first; RecursionError is a RuntimeError,
        # so the `except Exception` arm below would otherwise take it and try
        # `repr`. `repr` recurses through the same value, so it would fail the
        # same way after more work: on CPython 3.14.3 a failing `repr` of a
        # 200,000-level list took about 0.8 s, the failing `json.dumps` about
        # 0.03 s (BR-022 evidence, P4). Only the type name is kept.
        error_type = type(exc).__name__
    except Exception:
        # BR-022: `default=str` runs the value's own `__str__`, host code in a
        # value-producing position, so any exception can come out of here.
        # Fall back to `repr` (coding_guidelines §9b's fallback, without its
        # log line: the `repr` route stays silent, as 1.10.1's
        # `TypeError`/`ValueError` arm was).
        try:
            return repr(output)
        except Exception as exc:
            error_type = type(exc).__name__
    _log.warning(
        "tool_output_not_rendered",
        call_id=call_id,
        run_id=run_id,
        output_type=type(output).__name__,
        error_type=error_type,
    )
    return _UNRENDERED_TOOL_OUTPUT


_INCOMPLETE_FINISH_REASONS: Final = frozenset({"length", "content_filter", "error", "in_progress"})
"""Finish reasons of an answer that may not be complete (BR-034).

``"in_progress"`` is what a stream that ended without a terminal reason gives.
"""


class _StreamedReply:
    """Turns :meth:`LLMClient.stream` chunks into one response (FR-006)."""

    def __init__(self) -> None:
        self.deltas: list[str] = []
        self._last: ChatResponse | None = None
        self._usage: Usage | None = None
        self._tool_calls: list[ToolCall] | None = None
        self._provider_items: list[dict[str, Any]] | None = None

    async def read(self, chunks: AsyncIterator[ChatResponse]) -> AsyncGenerator[str]:
        """Yield each non-empty delta, up to the chunk with a finish reason.

        Closes ``chunks`` at the end, also when the caller stops early.
        """
        try:
            async for chunk in chunks:
                self._last = chunk
                if chunk.usage.total_tokens:
                    self._usage = chunk.usage
                if chunk.message.tool_calls:
                    self._tool_calls = chunk.message.tool_calls
                if chunk.message.provider_items:
                    self._provider_items = chunk.message.provider_items
                if chunk.message.content:
                    self.deltas.append(chunk.message.content)
                    yield chunk.message.content
                if chunk.finish_reason != "in_progress":
                    break
        finally:
            close = getattr(chunks, "aclose", None)
            if close is not None:
                await close()

    @property
    def ended_incomplete(self) -> bool:
        """Whether the last chunk read gave a reason for an incomplete answer."""
        return (
            self._last is not None
            and self._last.finish_reason != "in_progress"
            and self._last.finish_reason in _INCOMPLETE_FINISH_REASONS
        )

    def response(self) -> ChatResponse:
        """The assembled response.

        Its ``finish_reason`` is ``"in_progress"`` when the stream ended
        without a terminal chunk (BR-034).
        """
        return ChatResponse(
            message=ChatMessage(
                role="assistant",
                content="".join(self.deltas),
                tool_calls=self._tool_calls,
                provider_items=self._provider_items,
            ),
            usage=self._usage or Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            finish_reason=self._last.finish_reason if self._last is not None else "in_progress",
        )


def _validate_reasoning_effort(reasoning_effort: object) -> str | None:
    """Check ``AgentLoop(reasoning_effort=)`` at construction (FR-002 D4).

    Uses the same lexical guard as :attr:`ChatRequest.reasoning_effort`.
    Validating here, rather than letting the first ``_build_request`` raise a
    pydantic ``ValidationError`` inside :meth:`AgentLoop.run`, keeps the
    "every run ends with a FinalEvent" guarantee: a bad value never reaches
    the generator.

    Raises:
        ValueError: When the value is neither ``None`` nor a lowercase token.
    """
    if reasoning_effort is None:
        return None
    if not isinstance(reasoning_effort, str) or not re.fullmatch(
        _REASONING_EFFORT_PATTERN, reasoning_effort
    ):
        raise ValueError(
            "reasoning_effort must be a lowercase provider level such as 'low', "
            f"'medium' or 'high', or None to omit it; got {reasoning_effort!r}"
        )
    return reasoning_effort


def _validate_temperature(temperature: float | None | _Unset) -> float | None | _Unset:
    """Check ``AgentLoop(temperature=)`` at construction (FR-002 D10).

    The omitted marker and ``None`` pass through unchanged. Any other value
    must be an ``int`` or ``float`` (``bool`` excluded; a numeric ``str`` is
    rejected rather than coerced) and is then validated through the real
    :attr:`ChatRequest.temperature` field, so the ``[0.0, 2.0]`` range has a
    single source of truth. The VALIDATED value is returned, so an ``int``
    such as ``1`` is stamped as the float ``1.0``, the value a direct
    ``ChatRequest(temperature=1)`` carries.

    Raises:
        ValueError: When the value is not a number in ``[0.0, 2.0]`` (NaN and
            infinities included) and is not ``None``.
    """
    if temperature is _UNSET or temperature is None:
        return temperature
    message = f"temperature must be a number in [0.0, 2.0], or None to omit it; got {temperature!r}"
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(message)
    try:
        validated = ChatRequest.model_validate(
            {"messages": [], "model": "_", "temperature": temperature}
        ).temperature
    except ValidationError as exc:
        raise ValueError(message) from exc
    return validated


def _resolve_skills(
    skills: SkillSet | None, *, prompts: PromptSections, registry: Registry
) -> SkillSet | None:
    """Check ``AgentLoop(skills=...)`` and return the set to use, or ``None`` (FR-004).

    An empty :class:`SkillSet` resolves to ``None`` (D9): no section and no
    tool. The collision checks (D4) read the registry once, here; a tool
    registered later under the load tool's name is shadowed instead (see
    :meth:`AgentLoop._tool_snapshot`).

    Raises:
        TypeError: When ``skills`` is neither ``None`` nor a ``SkillSet``.
        ValueError: For a non-empty set, when ``prompts.skills`` is set, when
            the registry has a tool named ``skills.tool_name``, or when a skill
            shares its name with a registered tool.
    """
    if skills is not None and not isinstance(skills, SkillSet):
        # escape_for_log: a host class name is arbitrary text (aegis L2 sweep).
        raise TypeError(
            f"skills must be a SkillSet or None; got {escape_for_log(type(skills).__name__)}"
        )
    if skills is None or len(skills) == 0:
        return None
    if prompts.skills:
        raise ValueError(
            "skills=SkillSet(...) conflicts with prompts.skills: the loop renders the "
            "skills catalog itself when skills= is set. Drop prompts.skills, or wire the "
            "catalog and the load tool by hand and drop skills=."
        )
    host_names = {tool.name for tool in registry.list()}
    if skills.tool_name in host_names:
        raise ValueError(
            f"skills=SkillSet(...) adds a tool named {skills.tool_name!r}, but the registry "
            "already has a tool with that name. Pass SkillSet(..., tool_name=...) with "
            "another name."
        )
    clash = sorted(set(skills.names) & host_names)
    if clash:
        raise ValueError(
            f"skill names {clash!r} are also names of registered tools; rename the skills "
            "or the tools, so the model cannot confuse a skill with a tool."
        )
    return skills


class AgentLoop:
    """Production ReACT loop.

    The loop drives a Thought-Action-Observation cycle, emits a fully-typed
    event stream, and terminates cleanly under every documented failure
    mode (LLM error, parser error, tool failure, iteration cap). See the
    module docstring for the cross-cutting contracts.

    Every :meth:`run` ends with exactly one :class:`fifty_agent_sdk.streaming.
    FinalEvent`. Consumers can rely on this as their "iteration done"
    signal.

    Args:
        llm: Pluggable :class:`fifty_agent_sdk.llm.protocol.LLMClient`
            implementation. Must satisfy the protocol's error contract
            (raise :class:`fifty_agent_sdk.errors.LLMError` on any provider
            failure).
        registry: :class:`fifty_agent_sdk.tools.registry.Registry` of available
            tools. A snapshot of :meth:`Registry.list` is taken at
            construction and embedded in the system prompt. With ``skills``
            set, the tools offered are this registry's plus the skills load
            tool, appended last; the registry itself is not modified.
        parser: :class:`fifty_agent_sdk.parser.base.Parser` matching the LLM's
            output format. REQUIRED when ``tool_mode`` is omitted (a
            :class:`TypeError` otherwise, as in 1.7.0). Optional under
            ``ToolMode.JSON`` / ``ToolMode.PROSE``, where the mode supplies
            its parser and a compatible custom parser (for example a wrapper
            around :class:`JsonModeParser`) is honoured. Must be omitted under
            ``ToolMode.NATIVE``.
        prompts: :class:`fifty_agent_sdk.prompts.PromptSections` slots. The
            loop OWNS the ``tool_descriptions`` slot (it is rebuilt from
            the registry snapshot), and the ``skills`` slot when ``skills``
            is set (FR-004); the caller supplies the rest. If
            ``prompts.output_format`` is empty and ``output_format`` is
            also empty, no output-format section appears in the system
            prompt.
        safety: :class:`fifty_agent_sdk.safety.SafetyConfig` with iteration cap,
            tool timeout, and fallback messages (one for the iteration cap,
            one for errors; BR-021).
        model: Model identifier embedded in every
            :class:`fifty_agent_sdk.llm.types.ChatRequest`.
        stream: If ``True``, use :meth:`LLMClient.stream` and emit
            :class:`fifty_agent_sdk.streaming.TokenEvent` events: live
            under ``tool_mode=ToolMode.NATIVE``, after the completion is
            parsed otherwise (see "Streaming semantics" above). Default
            ``False`` — uses :meth:`LLMClient.complete`, no token events.
            Cannot be combined with
            ``SafetyConfig(native_tools_enabled=True)`` (see Raises).
        output_format: Optional override for the system prompt's
            ``output_format`` slot. When non-empty, replaces whatever is
            in ``prompts.output_format``. Useful for callers that want
            to pin the parser-aligned format without rebuilding
            ``prompts``. Under an explicit ``tool_mode`` an empty value (in
            both slots) takes the mode's own format, and a shipped format
            constant belonging to a different mode raises
            :class:`ValueError`.
        tool_message_role: Wire-format role used for the synthetic message
            the loop appends after a tool invocation. ``None`` (the default)
            means "not set": it resolves to ``"tool"`` when ``tool_mode`` is
            omitted (the 1.7.0 default), to ``"assistant"`` under
            ``ToolMode.JSON`` / ``ToolMode.PROSE`` (``"user"`` allowed,
            ``"tool"`` rejected — a text tool call has no id to pair with),
            and to ``"tool"`` under ``ToolMode.NATIVE`` (the only allowed
            value). On the legacy path, ``"tool"`` preserves the OpenAI
            tool-role wire format and is
            correct for any provider whose chat-message schema accepts
            ``role="tool"`` with ``tool_call_id`` and ``name`` fields. Set
            to ``"user"`` or ``"assistant"`` for providers whose
            chat-message schema only accepts ``system | user | assistant``
            (e.g. some OpenAI-compatible gateways/proxies, which
            return HTTP 500 on ``role="tool"``). In non-``"tool"`` mode
            the synthetic message carries the tool name inline in its
            content (so the model retains identity context) and omits
            ``tool_call_id`` / ``name``.
        hooks: Optional :class:`fifty_agent_sdk.observability.Hooks`
            (observability only; see ``interventions``). When set,
            the loop fires the two Loop-tier hooks — ``on_iteration`` once
            per ReACT iteration and ``on_llm_call`` once per successful LLM
            call. The other five hooks are Runner-tier; wire the SAME
            :class:`Hooks` instance into :class:`fifty_agent_sdk.runner.
            AgentRunner` as well so all seven fire (the loop does NOT
            receive ``hooks`` from a Runner — the two are wired
            independently by the consumer). A raising hook never aborts the
            loop. When ``None`` (default), hook dispatch is zero-overhead.
        interventions: FR-003. Optional :class:`fifty_agent_sdk.
            interventions.Interventions`: hooks whose return values the loop
            honours, wired on the loop only (an :class:`fifty_agent_sdk.
            runner.AgentRunner` takes none and forwards its ``session_id``
            instead). ``before_tool`` runs before each tool call and may deny
            it or replace its arguments; its failure behaviour is
            ``Interventions.before_tool_fallback`` (``DENY``, the default,
            fails closed). ``after_tool`` runs after each dispatched call's
            terminal event and may return a note, appended after a blank line
            to that call's model-facing observation in every tool mode and
            role; it always fails soft. Neither changes a ``ToolResult``, and
            neither note nor denial is ever persisted. With ``None`` (the
            default) no hook is called and no extra argument copy or per-call
            carrier is made, and the loop sends the same request bodies (same
            keys, values and JSON types) and emits the same event stream as
            1.9.0 (timestamps and minted ids aside, and apart from the
            changes 2.0.0 makes, see the CHANGELOG).
        tool_mode: FR-001. A :class:`fifty_agent_sdk.tool_mode.ToolMode` (or
            its string value) that configures the parser, output format,
            tool-result role, tool declaration and parser-retry reminder
            together, so switching protocol is a one-value change. Passing
            it together with an owned knob (``parser``, ``output_format``,
            ``tool_message_role``, ``SafetyConfig.native_tools_enabled``)
            whose value belongs to another mode raises :class:`ValueError`.
            ``None`` (default) sends the same request bodies and system
            prompt as 1.7.0 (same keys, values and JSON types), apart from
            the changes 2.0.0 makes (see the CHANGELOG); before those, the
            one event-level change was ``ThoughtEvent.text`` on native tool
            turns (see CHANGELOG).
        reasoning_effort: FR-002. A provider reasoning level such as
            ``"low"``, ``"medium"`` or ``"high"`` (a lowercase token; which
            levels a model accepts is up to the provider). Set as
            :attr:`ChatRequest.reasoning_effort` on EVERY request this loop
            builds: tool steps, parser-retry and require-tool-before-final
            re-asks, native and streamed turns. It is sent for every model
            name, with no model-name filter, so a provider that rejects it
            ends the run on the first call with an ``ErrorEvent`` and the
            fallback ``FinalEvent``. The string ``"none"`` is a level and is
            sent; ``None`` (default) omits it and sends the same request
            bodies as 1.8.0 (same keys, values and JSON types), apart from
            the changes 2.0.0 makes (see the CHANGELOG). There is no
            per-run override: use a direct ``ChatRequest`` or an
            :class:`~fifty_agent_sdk.llm.protocol.LLMClient` wrapper for
            per-request values. Independent of ``tool_mode``.
        temperature: FR-002. Omitted (the default), the loop keeps sending
            ``temperature`` ``0.0`` as in 1.8.0 (the same request bodies:
            same keys, values and JSON types), apart from the changes 2.0.0
            makes (see the CHANGELOG). A
            number in ``[0.0, 2.0]`` is sent on every request this loop
            builds. ``None`` OMITS the key from every request, for providers
            or models that reject sampling parameters; it means "leave it
            out", not "use the default". Independent of ``reasoning_effort``
            and ``tool_mode``: the loop never drops ``temperature`` because
            ``reasoning_effort`` is set. If your provider rejects
            ``temperature`` alongside ``reasoning_effort`` (OpenAI documents
            this for gpt-5.1 with a level other than ``"none"``; not verified
            by this SDK), pass ``temperature=None`` yourself. Omit the kwarg
            rather than passing the private default marker.
        skills: FR-004. An optional :class:`fifty_agent_sdk.skills.SkillSet`.
            Its catalog (each skill's name and description) is rendered into
            the system prompt's ``# Skills`` section, and its load tool
            (``SkillSet.tool_name``, ``load_skill`` by default) is offered to
            the model after the registry's tools, in every tool mode. The
            caller's ``registry`` is not modified. The set is a snapshot:
            the catalog is rendered once, here, and skill bodies were read
            when the skills were built; reference files are read when the
            model asks for one. Rebuild the ``SkillSet`` and the loop to pick
            up edited skills. Interventions and hooks see ``load_skill``
            calls like any tool call, and such a call counts for
            ``require_tool_before_final``. An empty ``SkillSet`` is the same
            as ``None``. With ``None`` (the default) the loop sends the same
            request bodies (same keys, values and JSON types), the same
            system prompt and the same event stream as 1.11.0 (timestamps
            and minted ids aside, and apart from the
            changes 2.0.0 makes, see the CHANGELOG). The module docstring's BR-020 to BR-028
            scope paragraphs do not apply to this statement: they describe
            changes since 1.10.1, which 1.11.0 already has (see "Skills
            (FR-004)").
        speak_after: The names of the tools after which the model should
            answer. When set, the answer also comes as
            :class:`~fifty_agent_sdk.streaming.SpeechEvent` phrases, early
            where that is safe (see the module docstring, "Speech"). An empty
            collection turns the phrases on without naming a tool. A name that
            is not a tool has no effect. With ``None`` (the default) there are
            no ``SpeechEvent`` and no change to any request.

    Raises:
        TypeError: When both ``parser`` and ``tool_mode`` are omitted; when
            ``interventions`` is neither ``None`` nor an
            :class:`~fifty_agent_sdk.interventions.Interventions` (for example
            a :class:`Hooks` passed by mistake); when ``skills`` is neither
            ``None`` nor a :class:`~fifty_agent_sdk.skills.SkillSet`; when
            ``speak_after`` is a string or holds anything but strings.
        ValueError: When ``reasoning_effort`` is neither ``None`` nor a
            lowercase token; when ``temperature`` is neither ``None`` nor a
            number in ``[0.0, 2.0]`` (``bool`` and numeric strings are
            rejected); when ``tool_mode`` is not a valid :class:`ToolMode`; when
            ``tool_mode`` conflicts with an owned knob (see ``tool_mode``);
            and when ``stream=True`` is combined with the legacy
            ``SafetyConfig(native_tools_enabled=True)``. Also
            (FR-004, a non-empty ``skills`` only): when ``prompts.skills`` is
            not empty (the loop renders that slot itself); when the registry
            already has a tool named ``skills.tool_name`` (pass
            ``SkillSet(..., tool_name=...)``); and when a skill has the name
            of a registered tool.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        # TODO(BR-008+): Widen `registry` to a RegistryProtocol once non-in-process
        # providers (MCP, RPC) land — current type pins us to the concrete class.
        registry: Registry,
        parser: Parser | None = None,
        prompts: PromptSections,
        safety: SafetyConfig,
        model: str,
        stream: bool = False,
        output_format: str = "",
        tool_message_role: Literal["tool", "user", "assistant"] | None = None,
        hooks: Hooks | None = None,
        interventions: Interventions | None = None,
        tool_mode: ToolMode | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None | _Unset = _UNSET,
        skills: SkillSet | None = None,
        speak_after: Collection[str] | None = None,
    ) -> None:
        # FR-002: validate the request options first, before the tool-mode
        # resolver, so a bad value fails cheaply at construction and never as
        # a pydantic ValidationError inside run().
        reasoning_effort = _validate_reasoning_effort(reasoning_effort)
        temperature = _validate_temperature(temperature)
        # FR-003: a wrong type (a Hooks passed by mistake, a dict) fails here,
        # never on the first tool call inside run().
        if interventions is not None and not isinstance(interventions, Interventions):
            raise TypeError(
                "interventions must be an Interventions instance or None; "
                f"got {type(interventions).__name__}"
            )
        spoken_after = None if speak_after is None else tuple(speak_after)
        if isinstance(speak_after, str) or not all(isinstance(n, str) for n in spoken_after or ()):
            raise TypeError("speak_after must be a collection of tool names or None")
        # FR-004: the skills checks run here, before the tool-mode resolver,
        # so a bad value fails cheaply at construction.
        active_skills = _resolve_skills(skills, prompts=prompts, registry=registry)
        # FR-001: resolve every tool-calling knob together. `tool_mode=None`
        # is the frozen legacy path — each resolved value equals what 1.7.0
        # read directly (parser required, role "tool", native behaviour keyed
        # on `safety.native_tools_enabled`, the stream/native ValueError
        # verbatim) — so omitting it sends the same request bodies as 1.7.0
        # apart from the changes 2.0.0 makes (AC-3: content pinned by tests/loop/test_legacy_golden.py; key order
        # by the unchanged _build_body).
        resolved = _resolve_tool_mode(
            tool_mode=tool_mode,
            parser=parser,
            prompts=prompts,
            output_format=output_format,
            tool_message_role=tool_message_role,
            safety=safety,
            stream=stream,
        )
        self._llm = llm
        self._registry = registry
        self._parser = resolved.parser
        # BR-007: native (provider-structured) tool-call parser. Constructed
        # here (no constructor arg — concrete class) so the precedence branch
        # in `run()` can dispatch a populated `response.message.tool_calls`
        # through it. Independent of the text `Parser`; does not participate
        # in prompt building (the system-prompt snapshot below is unchanged).
        self._native_parser = NativeToolsParser()
        # The consumer's own frozen SafetyConfig, never copied or mutated.
        # Values derived from the tool mode live in the attributes below.
        self._safety = safety
        self._model = model
        self._stream = stream
        self._live_tokens = stream and resolved.mode is ToolMode.NATIVE
        self._speak_after = None if spoken_after is None else frozenset(spoken_after)
        self._tool_message_role: Literal["tool", "user", "assistant"] = resolved.tool_message_role
        self._hooks = hooks
        # FR-003: resolved once, at construction (coding_guidelines §8b); run()
        # reads only these. `_before_tool_fallback` is read only when
        # `_before_tool` is set, and `Interventions` has already normalised it
        # to a BeforeToolFallback member.
        self._interventions = interventions
        self._before_tool: BeforeToolHook | None = (
            interventions.before_tool if interventions is not None else None
        )
        self._after_tool: AfterToolHook | None = (
            interventions.after_tool if interventions is not None else None
        )
        self._before_tool_fallback: BeforeToolFallback = (
            interventions.before_tool_fallback
            if interventions is not None
            else BeforeToolFallback.DENY
        )
        # FR-004 D2: the load tool lives in a private one-tool Registry, never in
        # the caller's (`self._registry` stays the caller's object and contents),
        # and `_tool_snapshot` / `_registry_for` route that one name to it. With
        # no (or an empty) SkillSet all three are None and both helpers return
        # exactly what the loop used before FR-004.
        self._skill_set: SkillSet | None = active_skills
        self._skill_tool_name: str | None = (
            active_skills.tool_name if active_skills is not None else None
        )
        self._skill_registry: Registry | None = None
        if active_skills is not None:
            self._skill_registry = Registry()
            self._skill_registry.register(active_skills.load_tool())
        self._tool_mode: ToolMode | None = resolved.mode
        self._declare_native_tools = resolved.declare_native_tools
        self._native_precedence = resolved.native_precedence
        self._omit_empty_tools = resolved.omit_empty_tools
        self._parser_retry_reminder = resolved.parser_retry_reminder
        self._echo_blank_retry = resolved.echo_blank_retry
        # FR-002 D7: request options, composed ONCE and spread into every
        # ChatRequest in `_build_request`. A key is present only when the
        # consumer passed the kwarg (`temperature=None` included, which is a
        # real "omit the key" instruction), so a loop with both omitted builds
        # requests whose values for 1.8.0's fields, and `model_fields_set`,
        # match 1.8.0 (the new `reasoning_effort` field stays None). The two
        # options are never coupled (D9).
        self._reasoning_effort = reasoning_effort
        self._temperature = temperature
        self._request_options: dict[str, Any] = {}
        if reasoning_effort is not None:
            self._request_options["reasoning_effort"] = reasoning_effort
        if temperature is not _UNSET:
            self._request_options["temperature"] = temperature
        # Snapshot tool descriptions ONCE; subsequent registry mutations are
        # invisible to this loop instance. Documented behavior.
        self._system_prompt = self._build_system_prompt(prompts, resolved.output_format)

    def _build_system_prompt(self, prompts: PromptSections, output_format: str) -> str:
        """Render the system prompt from a registry snapshot and the provided slots.

        When native tools are declared (``ToolMode.NATIVE``, or
        :attr:`SafetyConfig.native_tools_enabled` on the legacy path), the
        prompt-side tool-description block is SUPPRESSED (left empty) so tools
        are declared to the model ONLY via the OpenAI ``tools`` request param.
        Declaring them in both places risks the model emitting text-mode JSON
        tool calls instead of native ``tool_calls`` — the structured ``tools``
        param is the sole source of truth under native mode. Otherwise the
        renderer runs exactly as before — byte-for-byte.

        ``output_format`` is the resolved value from the tool-mode resolver:
        the raw kwarg on the legacy path, the mode's effective format under an
        explicit ``tool_mode`` (FR-001).
        """
        if self._declare_native_tools:
            tool_block = ""
        else:
            tool_block = _render_tool_descriptions(self._tool_snapshot())
        chosen_format = output_format or prompts.output_format
        # FR-004: the loop renders the catalog when `skills=` is set (and then
        # `prompts.skills` is empty, checked in __init__); otherwise the
        # caller's slot passes through, "" by default, which renders nothing.
        skills_block = (
            self._skill_set.render_catalog() if self._skill_set is not None else prompts.skills
        )
        composed = PromptSections(
            persona=prompts.persona,
            tool_descriptions=tool_block,
            output_format=chosen_format,
            additional_context=prompts.additional_context,
            skills=skills_block,
        )
        return render_system_prompt(composed)

    def _tool_snapshot(self) -> list[Tool]:
        """The tools the model is offered: the registry's, plus the skills load tool last.

        With no skills (FR-004) this is ``self._registry.list()``, the same
        expression the loop used before. With skills, a host tool under the
        load tool's name (registered after construction; the constructor
        rejects one registered before) is left out, so the model never sees
        two tools with one name, and the load tool is appended.
        """
        base = self._registry.list()
        if self._skill_registry is None or self._skill_tool_name is None:
            return base
        return [tool for tool in base if tool.name != self._skill_tool_name] + [
            self._skill_registry.get(self._skill_tool_name)
        ]

    def _registry_for(self, name: str) -> Registry:
        """The registry a call to tool ``name`` is dispatched to (FR-004 D2).

        The private one-tool registry for the skills load tool's name, the
        caller's registry for every other name (and for every name with no
        skills).
        """
        if self._skill_registry is not None and name == self._skill_tool_name:
            return self._skill_registry
        return self._registry

    async def _dispatch(
        self, tool_name: str, args: dict[str, Any], *, call_id: str, session_id: str | None
    ) -> ToolResult:
        """Invoke one tool call, which can read its ids meanwhile (FR-007)."""
        call = ToolCallContext(session_id=session_id, call_id=call_id, tool_name=tool_name)
        with serving_tool_call(call):
            return await self._registry_for(tool_name).invoke(
                tool_name, dict(args), timeout=self._safety.tool_timeout_seconds
            )

    def _must_answer_after(self, names: Sequence[str], results: Sequence[object]) -> bool:
        """Whether ``speak_after`` makes the model answer after these calls."""
        return (
            self._speak_after is not None
            and self._live_tokens
            and self._speak_after.issuperset(names)
            and all(isinstance(r, ToolResult) and not r.is_error for r in results)
        )

    def _build_request(
        self, messages: list[ChatMessage], *, must_answer: bool = False
    ) -> ChatRequest:
        """Wrap the working message list in a :class:`ChatRequest` for this loop's model.

        When native tools are declared (``ToolMode.NATIVE``, or
        :attr:`SafetyConfig.native_tools_enabled` on the legacy path), the
        request carries the registry's tools (plus the skills load tool,
        last, when ``skills`` is set; :meth:`_tool_snapshot`) as the OpenAI
        ``tools`` param (built via :func:`_render_openai_tools`) plus
        ``tool_choice="auto"``, or ``"none"`` when ``must_answer`` is set.
        Otherwise the request is ``ChatRequest(messages=..., model=...)``
        plus the request options described below.

        Under ``ToolMode.NATIVE`` an EMPTY registry sends neither ``tools`` nor
        ``tool_choice`` (OpenAI rejects an empty ``tools`` array); the registry
        is re-read every iteration, so a later registration is declared on the
        next turn. The legacy flag keeps sending ``tools=[]`` (FR-001 D10).
        With ``skills`` set the load tool is always declared, so an empty
        host registry still sends ``tools`` with that one entry.

        Every request, on all three branches, also carries the loop's request
        options (FR-002): ``reasoning_effort`` when set, and ``temperature``
        when passed (``None`` included, which omits the key on the wire). This
        method is the one place every loop request is built, so tool steps,
        re-asks, native and streamed turns all get them. With both options
        omitted nothing extra is passed to ``ChatRequest``, so each request's
        values for 1.8.0's fields, and its ``model_fields_set``, match 1.8.0's
        (the new ``reasoning_effort`` field stays ``None``).
        """
        if self._declare_native_tools:
            tools = _render_openai_tools(self._tool_snapshot())
            if not tools and self._omit_empty_tools:
                return ChatRequest(
                    messages=list(messages), model=self._model, **self._request_options
                )
            return ChatRequest(
                messages=list(messages),
                model=self._model,
                tools=tools,
                tool_choice="none" if must_answer else "auto",
                **self._request_options,
            )
        return ChatRequest(messages=list(messages), model=self._model, **self._request_options)

    async def run(
        self, messages: list[ChatMessage], *, session_id: str | None = None
    ) -> AsyncGenerator[AgentEvent]:
        """Drive a single ReACT run.

        Yields events as they happen. Always terminates with a
        :class:`fifty_agent_sdk.streaming.FinalEvent`. Recoverable failures
        (``ToolNotFound``, ``ToolTimeout``, ``ToolResult(is_error=True)``)
        are emitted as :class:`fifty_agent_sdk.streaming.ToolFailedEvent` and
        the loop continues so the model can reason about the failure.
        Non-recoverable failures (``LLMError``, ``ParserError``, iteration
        cap exhaustion) emit an :class:`fifty_agent_sdk.streaming.ErrorEvent`
        followed by a fallback :class:`fifty_agent_sdk.streaming.FinalEvent`,
        then return. Since 1.11.0 (BR-021) that ``FinalEvent`` carries
        :attr:`SafetyConfig.fallback_message` only after iteration cap
        exhaustion (``error_type="MaxIterationsExceeded"``), and
        :attr:`SafetyConfig.error_fallback_message` after an ``LLMError`` or
        a ``ParserError``. Neither is ever the error's own message.

        :class:`asyncio.CancelledError` and any
        :class:`fifty_agent_sdk.errors.AgentSdkError` subclass not explicitly
        handled propagate out of the generator.

        Args:
            messages: Caller's conversation messages. Not mutated. The
                loop builds a private working list prefixed with the
                system message it constructed at ``__init__`` time.
            session_id: Opaque session identifier forwarded verbatim to the
                Loop-tier observability hooks (``on_iteration`` and
                ``on_llm_call``) and to the intervention hooks
                (``before_tool`` and ``after_tool``, FR-003). ``None`` — the
                default — when the loop is
                driven directly without an :class:`fifty_agent_sdk.runner.
                AgentRunner`; a Runner passes the conversation's
                ``session_id`` down. The hook contracts type this parameter
                as ``str | None`` for exactly this reason.

        Yields:
            :class:`fifty_agent_sdk.streaming.AgentEvent` values in monotonic
            ``sequence`` order. The terminal event is always a
            :class:`fifty_agent_sdk.streaming.FinalEvent`.
        """
        run_id = uuid4().hex
        sequence_box: list[int] = [0]
        _log.info(
            "agent_loop_started",
            run_id=run_id,
            max_iterations=self._safety.max_iterations,
            stream=self._stream,
        )

        working: list[ChatMessage] = [
            ChatMessage(role="system", content=self._system_prompt),
            *messages,
        ]

        # BR-036 require-tool-before-final state, scoped to THIS run() call.
        # `tool_invoked_this_run` starts False so a brand-new conversational
        # turn cannot inherit "a tool already ran" from a prior turn — the
        # current turn must invoke a tool of its own to satisfy the guard.
        # `tool_final_forced` makes the force-reconsider strictly one-shot per
        # run (mirrors the per-iteration parser-retry budget): after one forced
        # reconsideration the next `final` is accepted at the loop layer.
        tool_invoked_this_run = False
        tool_final_forced = False
        must_answer = False  # set by a step that `speak_after` covers

        iteration = 0
        while iteration < self._safety.max_iterations:
            iteration += 1
            _log.info("iteration_started", iteration=iteration, run_id=run_id)
            await self._invoke_hook(
                "on_iteration",
                self._hooks.on_iteration if self._hooks is not None else None,
                session_id,
                iteration,
            )

            # ----- 1+2. LLM call and parse, with BR-018 one-shot retry -----
            # Retry budget is PER-iteration (not cumulative): every outer
            # iteration starts fresh so multi-tool runs cannot silently
            # exhaust a global budget on the first drift. The inner loop
            # runs once on the success path, twice when a single parse
            # failure triggers the format-reminder retry.
            parser_retries_this_iteration: int = 0
            completion: str = ""
            deltas: list[str] = []
            parsed: ParseResult
            native_turn: bool = False
            while True:
                # ----- 1. Build request and call LLM ------------------------
                request = self._build_request(working, must_answer=must_answer)
                started = False
                phrases = Phrases()
                is_answer = False
                try:
                    llm_t0 = time.perf_counter()
                    if self._stream:
                        # FR-006: under NATIVE any text is the answer (or the
                        # model's words before a tool call), so it goes out as
                        # it arrives, unless `require_tool_before_final` could
                        # still reject it. The text formats need the whole
                        # completion first.
                        live = self._live_tokens and not (
                            self._safety.require_tool_before_final
                            and not tool_invoked_this_run
                            and not tool_final_forced
                        )
                        speak = self._speak_after is not None and (
                            must_answer or request.tools is None
                        )
                        reply = _StreamedReply()
                        held = ""
                        async with aclosing(reply.read(self._llm.stream(request))) as texts:
                            async for text in texts:
                                if not live:
                                    continue
                                # Leading whitespace waits for visible text: a
                                # blank completion is retried, not answered.
                                held += text
                                if not started and not held.strip():
                                    continue
                                started = True
                                consumer_t0 = time.perf_counter()
                                yield self._make_event(TokenEvent, sequence_box, text=held)
                                for phrase in phrases.feed(held) if speak else ():
                                    # Also for a phrase that is held back because
                                    # this chunk says the answer is incomplete.
                                    is_answer = True
                                    if not reply.ended_incomplete:
                                        yield self._make_event(
                                            SpeechEvent, sequence_box, text=phrase
                                        )
                                # The consumer's own time is not the LLM's.
                                llm_t0 += time.perf_counter() - consumer_t0
                                held = ""
                        response = reply.response()
                        deltas = reply.deltas
                    else:
                        response = await self._llm.complete(request)
                    completion = response.message.content
                    llm_duration_ms = (time.perf_counter() - llm_t0) * 1000
                except LLMError as exc:
                    yield self._make_event(
                        ErrorEvent,
                        sequence_box,
                        error_type="LLMError",
                        message=exc.message,
                        context=dict(exc.context),
                    )
                    # BR-021: a provider failure is not exhausted steps, so the
                    # end user gets the error text, never `exc.message` (which
                    # may quote the provider's body).
                    yield self._make_event(
                        FinalEvent,
                        sequence_box,
                        text=self._safety.error_fallback_message,
                    )
                    # BR-021: `llm_error_type` is `context["type"]`; for the shipped
                    # client a type code (for example "ContextLengthExceeded"), not
                    # message text (§10). A custom LLMClient sets that key itself.
                    llm_error_type = exc.context.get("type")
                    _log.info(
                        "agent_loop_completed",
                        iterations=iteration,
                        run_id=run_id,
                        terminated_by="llm_error",
                        llm_error_type=llm_error_type if isinstance(llm_error_type, str) else None,
                    )
                    return

                # `on_llm_call` fires once per SUCCESSFUL LLM call only — an
                # LLMError surfaces via the Runner-tier `on_error` hook
                # (driven by the ErrorEvent above), so firing here with no
                # response would be ill-defined. In stream mode the response
                # is assembled from the chunks. On a BR-018 retry this hook fires
                # TWICE per outer iteration (once per inner LLM call) by
                # design.
                if self._hooks is not None and self._hooks.on_llm_call is not None:
                    await self._invoke_hook(
                        "on_llm_call",
                        self._hooks.on_llm_call,
                        session_id,
                        request,
                        response,
                        llm_duration_ms,
                    )

                # ----- 2. Parse the completion -----------------------------
                # BR-007 precedence branch: if the adapter populated a
                # structured `response.message.tool_calls`, dispatch through
                # the native parser (bypassing text parsing entirely). Native
                # parse does NOT participate in the BR-018 one-shot retry
                # (D4): a structured `tool_calls` array comes from the
                # provider SDK already formed, so a malformed one is an
                # unrecoverable adapter/provider error — emit the same
                # terminal ErrorEvent + fallback FinalEvent as the
                # retry-disabled / budget-exhausted text path below, then
                # return.
                # FR-001 D9: the precedence is mode-gated. Legacy and NATIVE
                # keep it; an explicit JSON/PROSE loop turns it off (below).
                # A phrase of an answer that is spoken early makes the reply the
                # answer, so calls that come with it anyway are not run.
                run_calls = self._native_precedence and not is_answer
                if run_calls and response.message.tool_calls:
                    try:
                        parsed = self._native_parser.parse(response)
                    except ParserError as exc:
                        yield self._make_event(
                            ErrorEvent,
                            sequence_box,
                            error_type="ParserError",
                            message=exc.message,
                            context=dict(exc.context),
                        )
                        # BR-021: a malformed native envelope is an error, not
                        # exhausted steps.
                        yield self._make_event(
                            FinalEvent,
                            sequence_box,
                            text=self._safety.error_fallback_message,
                        )
                        _log.info(
                            "agent_loop_completed",
                            iterations=iteration,
                            run_id=run_id,
                            terminated_by="parser_error",
                        )
                        return
                    native_turn = True
                    # Native parse does not retry — leave the inner loop and
                    # continue with the unchanged branching logic below.
                    break
                if not run_calls and response.message.tool_calls:
                    # FR-001 D9: an explicit JSON/PROSE loop never declared
                    # tools, so structured tool_calls are unrequested. Running
                    # them would put a native assistant turn before a
                    # role="assistant"/"user" result — the mirror image of the
                    # half-native 400. Ignore them and parse the text instead.
                    # Log the count only, never content (§10). Unreachable on
                    # the legacy path, where `_native_precedence` is True and
                    # nothing is spoken early. NATIVE gets here after speech, or
                    # after a phrase held back as incomplete.
                    _log.warning(
                        "native_tool_calls_ignored",
                        count=len(response.message.tool_calls),
                        run_id=run_id,
                    )
                native_turn = False
                try:
                    parsed = self._parser.parse(completion)
                except ParserError as exc:
                    if self._safety.parser_retry_enabled and parser_retries_this_iteration < 1:
                        # BR-018 one-shot retry: echo the malformed
                        # completion back as an assistant turn (so the
                        # model sees what it actually said) and inject
                        # the reminder as a user turn, then re-enter the
                        # inner loop. No events are emitted for the
                        # failed attempt — the iteration is still "in
                        # progress" from the consumer's view.
                        _log.info(
                            "parser_retry_triggered",
                            iteration=iteration,
                            error_phase=exc.context.get("error_phase"),
                            run_id=run_id,
                        )
                        # FR-001 D6: under an explicit tool_mode a BLANK
                        # completion is not echoed (it carries no information
                        # and some backends reject an empty assistant
                        # message). Legacy always echoes, as in 1.7.0.
                        if self._echo_blank_retry or completion.strip():
                            working.append(
                                ChatMessage(
                                    role="assistant",
                                    content=completion,
                                    provider_items=response.message.provider_items,
                                )
                            )
                        # FR-001 D11 (AC-6): the mode-appropriate reminder.
                        # Legacy resolves this to `safety.parser_retry_reminder`.
                        working.append(
                            ChatMessage(
                                role="user",
                                content=self._parser_retry_reminder,
                            )
                        )
                        parser_retries_this_iteration += 1
                        continue
                    # Retry disabled OR per-iteration budget exhausted:
                    # preserve the pre-BR-018 terminal ParserError shape
                    # verbatim — ErrorEvent + fallback FinalEvent + return.
                    # BR-021: the run stopped on output it could not parse,
                    # before the iteration cap, so the final text is the
                    # error text, not the step-limit text.
                    yield self._make_event(
                        ErrorEvent,
                        sequence_box,
                        error_type="ParserError",
                        message=exc.message,
                        context=dict(exc.context),
                    )
                    yield self._make_event(
                        FinalEvent,
                        sequence_box,
                        text=self._safety.error_fallback_message,
                    )
                    _log.info(
                        "agent_loop_completed",
                        iterations=iteration,
                        run_id=run_id,
                        terminated_by="parser_error",
                    )
                    return
                # Parse succeeded — leave the inner retry loop and
                # continue with the existing branching logic below.
                break

            _log.debug("parsed_result", kind=parsed.kind, run_id=run_id)

            # ----- 3. Branch on parse result -------------------------------
            if isinstance(parsed, FinalAnswer):
                # BR-036 force-reconsider: if the consumer opted in, the model
                # tried to finalize without invoking ANY tool this run, and we
                # have not already forced once, do NOT emit the final. Instead
                # echo the completion back as an assistant turn, inject the
                # permissive tool-required reminder as a user turn, mark the
                # one-shot budget spent, and `continue` — re-entering the outer
                # iteration (still bounded by `max_iterations`). This mirrors
                # the BR-018 parser-retry mechanism. When the flag is OFF (the
                # default), or a tool already ran, or the budget is spent, this
                # block is skipped entirely and the original emit-and-return
                # logic below runs byte-for-byte unchanged.
                if (
                    self._safety.require_tool_before_final
                    and not tool_invoked_this_run
                    and not tool_final_forced
                ):
                    _log.info(
                        "tool_required_force_triggered",
                        iteration=iteration,
                        run_id=run_id,
                    )
                    working.append(
                        ChatMessage(
                            role="assistant",
                            content=completion,
                            provider_items=response.message.provider_items,
                        )
                    )
                    working.append(
                        ChatMessage(
                            role="user",
                            content=self._safety.tool_required_reminder,
                        )
                    )
                    # Re-anchor the ORIGINAL question as the model's latest
                    # message. Without this the reminder is the most recent
                    # user turn, and the model tends to "reply to the reminder"
                    # with a meta-acknowledgment ("Thank you, I will use the
                    # tool…") as its next final instead of acting. Re-appending
                    # the current turn's last user message makes the question —
                    # not the reminder — the thing the model must answer next.
                    # The reminder still precedes it, so it frames HOW to act
                    # (search-then-answer, or direct-answer a greeting). When
                    # the caller sent no user message (degenerate), nothing is
                    # re-anchored and the reminder alone drives the retry.
                    last_user_message = next(
                        (m for m in reversed(messages) if m.role == "user"), None
                    )
                    if last_user_message is not None:
                        working.append(ChatMessage(role="user", content=last_user_message.content))
                    tool_final_forced = True
                    continue

                incomplete = response.finish_reason in _INCOMPLETE_FINISH_REASONS
                if incomplete:
                    # BR-034: never the text (§10), only why it stopped.
                    _log.warning(
                        "final_answer_incomplete",
                        finish_reason=response.finish_reason,
                        run_id=run_id,
                    )
                yield self._make_event(ThoughtEvent, sequence_box, text=parsed.thought)
                if self._stream and not started:
                    # FR-006: the tokens always join to `FinalEvent.text`, so
                    # an answer inside an envelope goes out as one token.
                    if "".join(deltas) != parsed.content:
                        deltas = [parsed.content] if parsed.content else []
                    for delta in deltas:
                        yield self._make_event(TokenEvent, sequence_box, text=delta)
                if self._speak_after is not None and not incomplete:
                    for phrase in phrases.finish(parsed.content):
                        yield self._make_event(SpeechEvent, sequence_box, text=phrase)
                yield self._make_event(
                    FinalEvent,
                    sequence_box,
                    text=parsed.content,
                    raw_completion=completion,
                    finish_reason=response.finish_reason,
                )
                _log.info(
                    "agent_loop_completed",
                    iterations=iteration,
                    run_id=run_id,
                    terminated_by="final_answer",
                )
                return

            # BR-006: a native response carrying MORE THAN ONE tool call yields
            # a MultiAction. Dispatch all N calls concurrently under a
            # Semaphore-bounded gather, feed their observations back in CALL
            # order, and emit per-call events with monotonic sequence — then
            # `continue` (the batch counts as ONE iteration unit). The single-
            # call path (ThoughtAction, below) is UNCHANGED: a single native
            # call returns ThoughtAction, never MultiAction, so this branch is
            # dead code for every text/JSON/single-call turn.
            if isinstance(parsed, MultiAction):
                calls = parsed.tool_calls
                # Mint N DISTINCT call_ids BEFORE the assistant-turn append so
                # each entry on the replayed assistant turn carries its own
                # pairing key (learning #934: minting after would share one id
                # across N entries → the provider cannot pair N distinct tool
                # replies → HTTP 400). Each id is reused for the matching
                # ToolStartedEvent, registry.invoke, and tool-reply message.
                call_ids = [uuid4().hex for _ in calls]

                # One ThoughtEvent for the batch (the MultiAction's thought,
                # mirroring the single-call ThoughtEvent below).
                yield self._make_event(ThoughtEvent, sequence_box, text=parsed.thought)

                # FR-003 D3: what each call dispatches, and whether
                # `before_tool` denied it. Without the hook every call passes
                # through with the model's own args object: no hook call, no
                # copy, no per-call carrier (coding_guidelines §9b), exactly as
                # on the single-call path. With it, one decision per call, one
                # at a time in CALL order with that call's own pre-minted id,
                # before any ActionEvent.
                batch_args: list[dict[str, Any]] = [tc.args for tc in calls]
                batch_denials: list[str | None] = [None] * len(calls)
                if self._before_tool is not None:
                    for index, (tc, cid) in enumerate(zip(calls, call_ids, strict=True)):
                        outcome = await _apply_before_tool(
                            self._before_tool,
                            fallback=self._before_tool_fallback,
                            session_id=session_id,
                            call_id=cid,
                            tool_name=tc.name,
                            args=tc.args,
                        )
                        batch_args[index] = outcome.args
                        batch_denials[index] = outcome.denial

                # One ActionEvent PER call, in CALL order, via _make_event so
                # sequence stays monotonic and dense. Each carries the args
                # that call will be dispatched with (FR-003: a `before_tool`
                # replacement when there is one; the model's args otherwise,
                # including for a denied call).
                for tc, call_args in zip(calls, batch_args, strict=True):
                    yield self._make_event(
                        ActionEvent,
                        sequence_box,
                        tool_name=tc.name,
                        args=dict(call_args),
                    )

                # Append the assistant turn carrying ALL N tool_calls (each
                # with its minted id). ChatMessage.tool_call_id is left None —
                # it is single-valued and cannot carry N ids; the per-call ids
                # live on tool_calls[].id and _serialize_message sources each
                # wire id from there (falling back to tool_call_id for the
                # single-call path). The entries keep the MODEL's args: a
                # `before_tool` replacement never rewrites the model's own
                # turn (FR-003 D5).
                working.append(
                    ChatMessage(
                        role="assistant",
                        content=completion,
                        tool_calls=[
                            ToolCall(name=tc.name, args=dict(tc.args), id=cid)
                            for tc, cid in zip(calls, call_ids, strict=True)
                        ],
                        provider_items=response.message.provider_items,
                    )
                )

                # BR-036: a tool is being dispatched this run, so a later
                # `final` is now grounded and must NOT trigger the
                # force-reconsider guard.
                tool_invoked_this_run = True

                # One ToolStartedEvent PER call, in CALL order. A call that
                # `before_tool` denied gets one too, exactly like a ToolNotFound
                # call (FR-003 D5). This is load-bearing: the Runner claims
                # ActionEvent args FIFO per ToolStartedEvent, so skipping it
                # for a denied member would hand the next call its args.
                for tc, cid, call_denial in zip(calls, call_ids, batch_denials, strict=True):
                    yield self._make_event(
                        ToolStartedEvent,
                        sequence_box,
                        tool_name=tc.name,
                        call_id=cid,
                    )
                    if call_denial is not None:
                        _log.debug("tool_denied", call_id=cid, run_id=run_id)
                    else:
                        # BR-024: the model's tool name, escaped as on the wire, so a
                        # surrogate code point cannot make a strict UTF-8 log stream
                        # (structlog's default configuration prints to stdout) raise.
                        # BR-026: under `tool_name`, not `name`, which stdlib's
                        # LogRecord reserves: with structlog routed through stdlib
                        # (`render_to_log_kwargs`) and DEBUG enabled, `name=` raised
                        # KeyError here.
                        # BR-028: control characters too (see
                        # `_model_json.escape_for_log`): structlog's default
                        # ConsoleRenderer wrote such a name as it was, so a model
                        # could send a terminal control sequence to a console log.
                        _log.debug(
                            "tool_invoked",
                            tool_name=escape_for_log(tc.name),
                            call_id=cid,
                            run_id=run_id,
                        )

                # Semaphore-bounded gather (Decision §C). `return_exceptions=
                # True` is MANDATORY: without it, the first failing call
                # cancels all sibling tasks (learning #886 — per-call
                # isolation). NO asyncio.wait_for is added (learning #819) —
                # Registry.invoke already enforces the per-tool timeout via
                # `async with asyncio.timeout`, so the gather inherits correct
                # inline-task timeout/cancellation semantics.
                sem = asyncio.Semaphore(self._safety.max_concurrent_tool_calls)

                async def _run_one(
                    cid: str,
                    tc: ToolCall,
                    call_args: dict[str, Any],
                    call_denial: str | None,
                    _sem: asyncio.Semaphore = sem,
                ) -> ToolResult | _DeniedCall:
                    # FR-003 D3: a denied call returns its carrier at once,
                    # without taking a semaphore slot, so raw_results stays
                    # index-aligned with calls and call_ids.
                    if call_denial is not None:
                        return _DeniedCall(call_denial)
                    async with _sem:
                        return await self._dispatch(
                            tc.name, call_args, call_id=cid, session_id=session_id
                        )

                raw_results = await asyncio.gather(
                    *[
                        _run_one(cid, tc, call_args, call_denial)
                        for cid, tc, call_args, call_denial in zip(
                            call_ids, calls, batch_args, batch_denials, strict=True
                        )
                    ],
                    return_exceptions=True,
                )
                must_answer = self._must_answer_after([tc.name for tc in calls], raw_results)

                # Per-call classification loop, in CALL order (NOT completion
                # order — zip preserves the call index, so observations are
                # appended deterministically regardless of which call finished
                # first). Fatal BaseExceptions / AgentSdkError returned by
                # return_exceptions=True are RE-RAISED here (learning #886):
                # a genuinely fatal error must still terminate; recoverable
                # tool failures (ToolNotFound/ToolTimeout/is_error) yield a
                # ToolFailedEvent + observation for THAT call only. FR-003: one
                # iteration is one call, so `after_tool` can only ever see this
                # call's own id, args and result, and its note can only land in
                # this call's own message.
                for tc, cid, call_args, raw in zip(
                    calls, call_ids, batch_args, raw_results, strict=True
                ):
                    tool_name = tc.name
                    if isinstance(raw, _DeniedCall):
                        # FR-003 D5: `before_tool` denied this call, so it never
                        # ran. Same terminal shape and observation layout as
                        # ToolNotFound below; `after_tool` does not run. This arm
                        # is disjoint from every arm below (a _DeniedCall is
                        # never an exception or a ToolResult).
                        yield self._make_event(
                            ToolFailedEvent,
                            sequence_box,
                            tool_name=tool_name,
                            call_id=cid,
                            error=raw.text,
                        )
                        working.append(
                            self._build_tool_message(
                                tool_name=tool_name,
                                call_id=cid,
                                content_for_tool_role=raw.text,
                                content_for_other_role=f"Tool {tool_name} failed: {raw.text}",
                            )
                        )
                    elif isinstance(raw, ToolNotFound):
                        yield self._make_event(
                            ToolFailedEvent,
                            sequence_box,
                            tool_name=tool_name,
                            call_id=cid,
                            error=f"ToolNotFound: {raw.message}",
                        )
                        working.append(
                            self._build_tool_message(
                                tool_name=tool_name,
                                call_id=cid,
                                content_for_tool_role=(
                                    f"ToolNotFound: tool '{tool_name}' is not registered."
                                ),
                                content_for_other_role=(
                                    f"Tool {tool_name} failed: "
                                    f"ToolNotFound: tool '{tool_name}' is not registered."
                                ),
                            )
                        )
                    elif isinstance(raw, ToolTimeout):
                        yield self._make_event(
                            ToolFailedEvent,
                            sequence_box,
                            tool_name=tool_name,
                            call_id=cid,
                            error=f"ToolTimeout: {raw.message}",
                        )
                        working.append(
                            self._build_tool_message(
                                tool_name=tool_name,
                                call_id=cid,
                                content_for_tool_role=f"ToolTimeout: {raw.message}",
                                content_for_other_role=(
                                    f"Tool {tool_name} failed: ToolTimeout: {raw.message}"
                                ),
                            )
                        )
                    elif isinstance(
                        raw, (AgentSdkError, asyncio.CancelledError, KeyboardInterrupt, SystemExit)
                    ):
                        # Fatal: do NOT swallow as a recoverable observation.
                        # Registry.invoke re-raises these untouched; their
                        # presence here means they escaped as a returned
                        # value via return_exceptions=True — re-raise so the
                        # run terminates (and consumer CancelledError
                        # propagates out of gather untouched).
                        #
                        # ORDER IS LOAD-BEARING: this arm MUST stay AFTER the
                        # ToolNotFound/ToolTimeout arms above — both are
                        # AgentSdkError subclasses, so checking AgentSdkError
                        # first would silently turn a recoverable tool error
                        # into a fatal run termination. test_multi_call_failure_isolation
                        # locks the recoverable contract.
                        raise raw
                    elif isinstance(raw, ToolResult):
                        # FR-003 D2 (G1): `after_tool` runs only here, where a
                        # ToolResult exists, AFTER this call's terminal event
                        # is yielded and before its observation is appended.
                        if raw.is_error:
                            error_text = (
                                raw.error
                                if raw.error is not None
                                else "tool reported error with no message"
                            )
                            yield self._make_event(
                                ToolFailedEvent,
                                sequence_box,
                                tool_name=tool_name,
                                call_id=cid,
                                error=error_text,
                            )
                            note = (
                                None
                                if self._after_tool is None
                                else await _apply_after_tool(
                                    self._after_tool,
                                    session_id=session_id,
                                    call_id=cid,
                                    tool_name=tool_name,
                                    args=call_args,
                                    result=raw,
                                )
                            )
                            working.append(
                                self._build_tool_message(
                                    tool_name=tool_name,
                                    call_id=cid,
                                    content_for_tool_role=f"Tool error: {error_text}",
                                    content_for_other_role=(
                                        f"Tool {tool_name} failed: {error_text}"
                                    ),
                                    augmentation=note,
                                )
                            )
                        else:
                            yield self._make_event(
                                ObservationEvent,
                                sequence_box,
                                tool_name=tool_name,
                                call_id=cid,
                                result=raw,
                            )
                            note = (
                                None
                                if self._after_tool is None
                                else await _apply_after_tool(
                                    self._after_tool,
                                    session_id=session_id,
                                    call_id=cid,
                                    tool_name=tool_name,
                                    args=call_args,
                                    result=raw,
                                )
                            )
                            # BR-022: render once per call (it used to be
                            # rendered for both layouts), still after
                            # `after_tool` and right before the append.
                            rendered = _serialize_tool_output(
                                raw.output, call_id=cid, run_id=run_id
                            )
                            working.append(
                                self._build_tool_message(
                                    tool_name=tool_name,
                                    call_id=cid,
                                    content_for_tool_role=rendered,
                                    content_for_other_role=(
                                        f"Tool {tool_name} returned: {rendered}"
                                    ),
                                    augmentation=note,
                                )
                            )
                    elif isinstance(raw, Exception):
                        # Defensive: a plain non-SDK Exception should not
                        # occur post-Registry.invoke (the registry catches
                        # Exception → ToolResult(is_error=True)). Treat as a
                        # recoverable tool error rather than terminating.
                        error_text = f"{type(raw).__name__}: {raw}"
                        yield self._make_event(
                            ToolFailedEvent,
                            sequence_box,
                            tool_name=tool_name,
                            call_id=cid,
                            error=error_text,
                        )
                        working.append(
                            self._build_tool_message(
                                tool_name=tool_name,
                                call_id=cid,
                                content_for_tool_role=f"Tool error: {error_text}",
                                content_for_other_role=(f"Tool {tool_name} failed: {error_text}"),
                            )
                        )
                    else:
                        # Unexpected non-Exception, non-ToolResult value —
                        # raise loudly rather than silently dropping a call.
                        raise TypeError(
                            f"unexpected gather result type for tool '{tool_name}': "
                            f"{type(raw).__name__}",
                        )
                # The batch consumed ONE iteration unit; re-enter the outer
                # while loop for the next round (still bounded by
                # max_iterations).
                continue

            # parsed is a ThoughtAction (narrowed by isinstance check above).
            yield self._make_event(ThoughtEvent, sequence_box, text=parsed.thought)

            # BR-008 (Decision B — the id-pairing reordering): mint the
            # `call_id` BEFORE the assistant-turn append and embed it on the
            # assistant message's `tool_call_id` (reusing the existing field —
            # `ToolCall` carries only `{name, args}` per BR-007 D7). The SAME
            # `call_id` is then reused for the `ToolStartedEvent`,
            # `registry.invoke`, and the `_build_tool_message(call_id=...)`
            # reply, so the assistant turn's id and the tool reply's
            # `tool_call_id` match — a strict OpenAI endpoint requires the
            # pairing key on BOTH sides or it returns 400 on turn 2. The
            # text-path `else` branch never read `call_id`; hoisting the mint
            # above both branches is a no-op for text. FR-003 hoists it once
            # more, above the ActionEvent, so `before_tool` receives the same
            # id; it is still ONE uuid4 per call (learning #934).
            tool_name = parsed.tool_call.name
            call_id = uuid4().hex

            # FR-003 D5: `before_tool` decides what this call dispatches (or
            # that it is denied) before its ActionEvent. Without the hook the
            # model's own args object passes through: no call, no copy.
            dispatch_args = parsed.tool_call.args
            denial: str | None = None
            if self._before_tool is not None:
                outcome = await _apply_before_tool(
                    self._before_tool,
                    fallback=self._before_tool_fallback,
                    session_id=session_id,
                    call_id=call_id,
                    tool_name=tool_name,
                    args=parsed.tool_call.args,
                )
                dispatch_args = outcome.args
                denial = outcome.denial

            # The ActionEvent carries the args this call is dispatched with: a
            # `before_tool` replacement when there is one, else the model's.
            yield self._make_event(
                ActionEvent,
                sequence_box,
                tool_name=parsed.tool_call.name,
                args=dict(dispatch_args),
            )

            # Append the assistant turn to history before emitting ToolStarted, so the
            # subsequent tool reply sits on top of the model's reasoning turn.
            # BR-007 (D6): a native tool turn MUST carry the structured
            # `tool_calls` on the assistant turn so provider-native replay can
            # pair the subsequent `role="tool"` reply (keyed by `tool_call_id`)
            # to this turn. It carries the MODEL's args: a `before_tool`
            # replacement never rewrites the model's own turn (FR-003 D5).
            if native_turn:
                working.append(
                    ChatMessage(
                        role="assistant",
                        content=completion,
                        tool_call_id=call_id,
                        tool_calls=[
                            ToolCall(
                                name=parsed.tool_call.name,
                                args=dict(parsed.tool_call.args),
                            )
                        ],
                        provider_items=response.message.provider_items,
                    )
                )
            else:
                working.append(
                    ChatMessage(
                        role="assistant",
                        content=completion,
                        provider_items=response.message.provider_items,
                    )
                )

            # BR-036: a tool is being dispatched this run, so a later `final`
            # is now grounded (from the loop's structural view) and must NOT
            # trigger the force-reconsider guard.
            tool_invoked_this_run = True
            must_answer = False

            # ----- 4. Invoke tool ------------------------------------------
            yield self._make_event(
                ToolStartedEvent,
                sequence_box,
                tool_name=tool_name,
                call_id=call_id,
            )
            if denial is not None:
                # FR-003 D5: `before_tool` denied the call, so it is not run.
                # The ToolStartedEvent above is still emitted, exactly as for a
                # ToolNotFound call, and that is LOAD-BEARING: the Runner claims
                # ActionEvent args FIFO per ToolStartedEvent. The terminal event
                # and observation mirror ToolNotFound; `after_tool` does not run.
                _log.debug("tool_denied", call_id=call_id, run_id=run_id)
                yield self._make_event(
                    ToolFailedEvent,
                    sequence_box,
                    tool_name=tool_name,
                    call_id=call_id,
                    error=denial,
                )
                working.append(
                    self._build_tool_message(
                        tool_name=tool_name,
                        call_id=call_id,
                        content_for_tool_role=denial,
                        content_for_other_role=f"Tool {tool_name} failed: {denial}",
                    )
                )
                continue
            # BR-024: escaped as on the wire (see the batch path above).
            # BR-026: under `tool_name`, not `name` (see the batch path above).
            # BR-028: control characters escaped too (see the batch path above).
            _log.debug(
                "tool_invoked",
                tool_name=escape_for_log(tool_name),
                call_id=call_id,
                run_id=run_id,
            )

            try:
                tool_result = await self._dispatch(
                    tool_name, dispatch_args, call_id=call_id, session_id=session_id
                )
            except ToolNotFound as exc:
                yield self._make_event(
                    ToolFailedEvent,
                    sequence_box,
                    tool_name=tool_name,
                    call_id=call_id,
                    error=f"ToolNotFound: {exc.message}",
                )
                working.append(
                    self._build_tool_message(
                        tool_name=tool_name,
                        call_id=call_id,
                        content_for_tool_role=(
                            f"ToolNotFound: tool '{tool_name}' is not registered."
                        ),
                        content_for_other_role=(
                            f"Tool {tool_name} failed: "
                            f"ToolNotFound: tool '{tool_name}' is not registered."
                        ),
                    )
                )
                continue
            except ToolTimeout as exc:
                yield self._make_event(
                    ToolFailedEvent,
                    sequence_box,
                    tool_name=tool_name,
                    call_id=call_id,
                    error=f"ToolTimeout: {exc.message}",
                )
                working.append(
                    self._build_tool_message(
                        tool_name=tool_name,
                        call_id=call_id,
                        content_for_tool_role=f"ToolTimeout: {exc.message}",
                        content_for_other_role=(
                            f"Tool {tool_name} failed: ToolTimeout: {exc.message}"
                        ),
                    )
                )
                continue

            must_answer = self._must_answer_after([tool_name], [tool_result])

            # ----- 5. Classify ToolResult ----------------------------------
            # FR-003 D2 (G1): `after_tool` runs only on these two arms, where a
            # ToolResult exists, AFTER the terminal event is yielded and before
            # the observation is appended.
            if tool_result.is_error:
                error_text = (
                    tool_result.error
                    if tool_result.error is not None
                    else "tool reported error with no message"
                )
                yield self._make_event(
                    ToolFailedEvent,
                    sequence_box,
                    tool_name=tool_name,
                    call_id=call_id,
                    error=error_text,
                )
                note = (
                    None
                    if self._after_tool is None
                    else await _apply_after_tool(
                        self._after_tool,
                        session_id=session_id,
                        call_id=call_id,
                        tool_name=tool_name,
                        args=dispatch_args,
                        result=tool_result,
                    )
                )
                working.append(
                    self._build_tool_message(
                        tool_name=tool_name,
                        call_id=call_id,
                        content_for_tool_role=f"Tool error: {error_text}",
                        content_for_other_role=(f"Tool {tool_name} failed: {error_text}"),
                        augmentation=note,
                    )
                )
            else:
                yield self._make_event(
                    ObservationEvent,
                    sequence_box,
                    tool_name=tool_name,
                    call_id=call_id,
                    result=tool_result,
                )
                note = (
                    None
                    if self._after_tool is None
                    else await _apply_after_tool(
                        self._after_tool,
                        session_id=session_id,
                        call_id=call_id,
                        tool_name=tool_name,
                        args=dispatch_args,
                        result=tool_result,
                    )
                )
                # BR-022: render once per call (it used to be rendered for both
                # layouts), still after `after_tool` and right before the append.
                rendered = _serialize_tool_output(
                    tool_result.output, call_id=call_id, run_id=run_id
                )
                working.append(
                    self._build_tool_message(
                        tool_name=tool_name,
                        call_id=call_id,
                        content_for_tool_role=rendered,
                        content_for_other_role=f"Tool {tool_name} returned: {rendered}",
                        augmentation=note,
                    )
                )
            # Loop continues.

        # ----- 6. Iteration cap reached ------------------------------------
        _log.warning(
            "max_iterations_exceeded",
            iteration=iteration,
            max_iterations=self._safety.max_iterations,
            run_id=run_id,
        )
        yield self._make_event(
            ErrorEvent,
            sequence_box,
            error_type="MaxIterationsExceeded",
            message=(f"loop did not terminate within {self._safety.max_iterations} iterations"),
            context={
                "max_iterations": self._safety.max_iterations,
                "iteration_count": iteration,
            },
        )
        # BR-021: the one path that keeps `fallback_message` (steps exhausted).
        yield self._make_event(FinalEvent, sequence_box, text=self._safety.fallback_message)
        _log.info(
            "agent_loop_completed",
            iterations=iteration,
            run_id=run_id,
            terminated_by="safety_cap",
        )

    def _build_tool_message(
        self,
        *,
        tool_name: str,
        call_id: str,
        content_for_tool_role: str,
        content_for_other_role: str,
        augmentation: str | None = None,
    ) -> ChatMessage:
        """Build the synthetic post-tool message in the configured wire-format role.

        When :attr:`_tool_message_role` is the default ``"tool"``, the
        message uses the OpenAI tool-role envelope: ``role="tool"`` with
        ``tool_call_id`` and ``name`` populated and ``content_for_tool_role``
        as the body. When it is ``"user"`` or ``"assistant"`` (used for
        providers that reject ``role="tool"``), the envelope is collapsed
        to a plain ``user``/``assistant`` message whose content is
        ``content_for_other_role`` — the caller prefixes the tool name into
        that string so the model retains identity context without
        ``tool_call_id`` / ``name`` fields.

        FR-003: an ``after_tool`` note is appended HERE, once, after the role
        has chosen the content, as ``content + "\\n\\n" + augmentation``. This
        is the only append point, so the same suffix lands on the
        ``role="tool"`` body and on the collapsed ``user``/``assistant`` body
        alike. With ``augmentation=None`` (every call site when no
        ``after_tool`` is configured, and every non-``ToolResult`` outcome)
        the content is the chosen string, escaped as described next.

        BR-022: the final content, note included, then goes through
        :func:`fifty_agent_sdk._model_json.escape_surrogates`, once, here, for
        every caller: a string result, an ``is_error`` text, an
        ``after_tool`` note, a denial reason, a ``ToolNotFound`` or
        ``ToolTimeout`` text and the ``repr`` fallback all reach the model
        with each surrogate code point (U+D800-U+DFFF) written as its
        six-character ``\\udXXX`` escape. Content without one is unchanged.
        The model-facing message is the only thing that changes: events keep
        the tool's own text. The ``name`` field of the ``"tool"``-role
        message is the model's tool name and is not escaped here; the shipped
        client escapes it when it sends the request (BR-024).

        Args:
            tool_name: The name of the tool that was invoked (only used in
                the ``"tool"`` role branch; the caller embeds it into
                ``content_for_other_role`` for the other branches).
            call_id: The synthesized tool-call identifier (only used in the
                ``"tool"`` role branch).
            content_for_tool_role: Body string for the ``role="tool"``
                envelope. For text without surrogate code points it MUST
                remain byte-identical to the previous implementation so
                default-path callers see no wire change (BR-022 escapes
                those code points).
            content_for_other_role: Body string for the
                ``role="user"`` / ``role="assistant"`` envelope. Carries the
                tool name inline since the envelope drops ``name``.
            augmentation: FR-003. A non-blank ``after_tool`` note to append
                after a blank line, or ``None`` (the default) for none.

        Returns:
            A :class:`ChatMessage` ready to append to the loop's working
            message list.
        """
        tool_role = self._tool_message_role == "tool"
        content = content_for_tool_role if tool_role else content_for_other_role
        if augmentation is not None:
            content = content + _AFTER_TOOL_SEPARATOR + augmentation
        # BR-022: escape AFTER the role has chosen the content and the note is
        # appended, so one call covers every source of tool-message text in
        # every tool mode and role (a surrogate code point would otherwise make
        # a strict-UTF-8 request encoder raise on the next request).
        content = escape_surrogates(content)
        if tool_role:
            return ChatMessage(
                role="tool",
                tool_call_id=call_id,
                name=tool_name,
                content=content,
            )
        return ChatMessage(
            role=self._tool_message_role,
            content=content,
        )

    async def _invoke_hook(self, hook_name: str, hook: Any, *args: Any) -> None:
        """Dispatch a single Loop-tier observability hook.

        A thin wrapper over :func:`fifty_agent_sdk.observability.hooks.invoke_hook`
        that keeps the loop's two fire points terse. ``hook`` is ``None``
        when no :class:`Hooks` is configured or the specific field is unset,
        in which case the delegate short-circuits with zero overhead. A
        raising hook is logged and swallowed by the delegate;
        :class:`asyncio.CancelledError` is re-raised untouched.

        Args:
            hook_name: Stable name of the hook for the failure log line.
            hook: The hook callable, or ``None`` for a no-op.
            *args: Positional arguments forwarded verbatim to the hook.
        """
        await invoke_hook(hook, hook_name, *args)

    def _make_event(
        self,
        event_cls: type[_AgentEventT],
        sequence_box: list[int],
        **payload: Any,
    ) -> _AgentEventT:
        """Construct an event with the next sequence number and a fresh UTC timestamp.

        Mutates ``sequence_box[0]`` so the next call sees the incremented
        counter. Returns the constructed event.
        """
        event = event_cls(
            sequence=sequence_box[0],
            timestamp=datetime.now(UTC),
            **payload,
        )
        sequence_box[0] += 1
        _log.debug(
            "event_emitted",
            event_type=event.event_type,
            sequence=event.sequence,
        )
        return event


__all__ = ["AgentLoop"]
