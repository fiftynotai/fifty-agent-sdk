"""OpenAI-compatible :class:`LLMClient` adapter.

Backed by the official ``openai`` Python SDK pointed at any OpenAI-compatible
``/v1/chat/completions`` endpoint — OpenAI itself, Google Distributed Cloud
(GDC), local OSS servers (vLLM, Ollama via the openai-compat layer, etc.).
The provider differences are absorbed by ``base_url``.

All provider SDK exceptions are wrapped into :class:`fifty_agent_sdk.errors.LLMError`
at the public method boundary, in line with the
:class:`fifty_agent_sdk.llm.protocol.LLMClient` contract.

Provider bodies and context-window errors (BR-021, BR-023)
    An OpenAI-compatible endpoint can answer an error with HTTP 200 and a
    body that is not a chat completion, for example plain text. Measured on
    ``openai`` 2.43.0 and 2.54.0, such a body reaches the adapter as a
    ``str``, as a :class:`json.JSONDecodeError` (a body labelled JSON whose
    text is not JSON), as another failure of the client's decode (a body
    labelled JSON that is not valid UTF-8, holds an integer literal over the
    interpreter's int-to-str digit limit, or nests deeper than ``json.loads``
    decodes), as a JSON object without ``choices``, or on a streaming
    request as a stream with no events. The adapter raises
    :class:`~fifty_agent_sdk.errors.LLMError` for each, with one of these
    ``context["type"]`` values:

    * ``"NonJsonProviderBody"``: the adapter got text where it expected a
      JSON object, as the response body or as the data of a stream event:
      text that is not JSON, a bare JSON string, or (a non-streaming body
      whose Content-Type is not JSON) JSON the client could not decode.
    * ``"NonStreamProviderBody"``: a streaming request got a 200 whose
      media type is not ``text/event-stream``, or that has no
      ``Content-Type``, and that produced no chunk. The type names what was
      detected, not the body's format: an SSE-framed body holding only
      ``data: [DONE]`` gets it too. ``context["content_type"]`` holds the
      media type (``""`` when the header is missing), cut to 100 characters.
    * ``"UndecodableProviderBody"`` (BR-023): the ``openai`` client could
      not decode the body. On ``complete()``, a 200 whose Content-Type the
      client treats as JSON (on 2.43.0 and 2.54.0, when the part before
      ``;`` ends in ``json``, case-sensitively; measured labelled
      ``application/json``, ``application/problem+json`` and
      ``text/json``) and whose body is not valid UTF-8, holds an integer literal over the digit limit, or nests
      deeper than ``json.loads`` decodes; also a 200 not labelled JSON
      whose text the client's decode, with the ``charset`` its
      Content-Type names, rejects with a ``ValueError`` (measured:
      ``text/plain; charset=utf-16`` or ``utf-32`` on a UTF-8 body, and
      ``charset=idna``). ``context["decode_error"]`` holds the class name
      of the exception the client raised: for a body labelled JSON,
      ``"UnicodeDecodeError"``, ``"ValueError"`` or ``"RecursionError"``;
      for the ``charset`` case, measured ``"UnicodeDecodeError"`` for
      ``utf-16`` and ``utf-32`` on CPython 3.13.2 and 3.14.3, and
      ``"UnicodeError"`` for them on 3.11.15 and for ``idna`` on all
      three.
      On ``stream()``, the same three failures while the ``openai``
      iterator decodes the stream: a line that is not valid UTF-8, or event
      data over the digit limit or nested past the decoder. There the
      message quotes the exception's own text, which holds no provider
      text, and ``context`` holds only ``model``, ``type``,
      ``decode_error`` and ``phase="stream"``.
    * ``"ErrorEnvelopeProviderBody"`` (BR-023): a non-streaming 200 whose
      body is a JSON object without ``choices`` and with a truthy
      ``error`` member, such as ``{"error": {"message": ...}}`` (measured
      labelled ``application/json`` and ``text/plain``). The streamed twin
      is a ``NonStreamProviderBody`` error, which quotes the same text.
    * ``"ContextLengthExceeded"``: see below.

    The message is a fixed prefix plus the first 500 characters of the
    stripped provider text, with ``…[truncated]`` appended when it was cut.
    That text is the decoded body, the value of a body that is a bare JSON
    string, or the data of the one stream event that failed. For
    ``UndecodableProviderBody`` and ``ErrorEnvelopeProviderBody`` the
    decoded body is the body's bytes read as UTF-8, invalid bytes as
    U+FFFD, whatever ``charset`` the Content-Type names (BR-023 round 2):
    ``httpx2``'s ``Response.text`` decodes with that charset, and for some
    labels it raises (measured: ``utf-16`` and ``utf-32`` on a UTF-8 body,
    ``hex``, ``base64``, ``rot13``). So a body actually encoded in UTF-16
    or UTF-32 is quoted as its UTF-8 reading, NUL characters included, and
    is not classified (measured for an error envelope in each, with and
    without a byte-order mark). ``context`` holds ``model``, ``type``,
    ``body_length`` (the length in characters of that text before
    stripping), ``decode_error`` for ``UndecodableProviderBody`` and, on a
    stream, ``phase="stream"`` (plus ``content_type`` for
    ``NonStreamProviderBody``, the provider's media type cut to 100
    characters). It holds none of the body's text.

    How ``complete()`` reads the body (BR-023): it calls the ``openai``
    client's ``with_raw_response.create(...)``, which encodes and sends the
    request and returns the response without decoding its body, and then
    decodes the body with ``parse()`` in a separate step. Only that step's
    ``ValueError`` and ``RecursionError`` become provider-body errors. An
    error while encoding the request propagates unchanged, with nothing
    sent: ``UnicodeEncodeError`` for a non-ASCII API key (``httpx2`` encodes
    headers as ASCII) or for a surrogate code point in a field the adapter
    sends as it is, such as a user or system message (the ``openai`` client
    encodes the body as strict UTF-8; the fields the model writes are escaped
    first, see "Model-written text in requests (BR-024)"). In that mode the
    ``openai`` client adds the header ``X-Stainless-Raw-Response: true`` to each
    non-streamed request. BR-023's probe P2 compared requests with and
    without it on ``openai`` 2.43.0 and 2.54.0: every other header had the
    same value, the header order differed (the new header comes before
    ``x-stainless-retry-count``), and the method, URL and body bytes were
    the same.
    ``stream()`` calls ``create()`` as before.

    Not every such body becomes one of these errors (measured on 2.43.0):

    * A non-streaming 200 whose body is a JSON object without ``choices``
      and without a truthy ``error`` member (``{"choices": []}``, or an
      error in another shape such as ``{"detail": ...}``) stays
      ``"MalformedResponse"`` (``Provider returned no choices.``) and its
      text is not kept, so it is never classified.
    * A streaming 200 labelled ``text/event-stream`` whose body holds no SSE
      field (plain text, or a JSON error envelope) yields no chunk and no
      error: the ``openai`` SSE decoder drops it before the adapter sees it.
    * A 200 body, or a stream event's data, that is JSON but neither an
      object nor a string (an array, a number, ``null``, ``true`` or
      ``false``) still raises ``"MalformedResponse"`` or
      ``"MalformedChunk"`` without its text, as before BR-021 (measured
      labelled ``application/json``).
    * A non-streaming 200 not labelled JSON whose body ``json.loads``
      cannot decode (measured: plain text, a body that is not valid UTF-8,
      an integer literal over the digit limit, nesting past the decoder)
      and whose Content-Type names a codec that is not a text encoding
      (measured: ``hex``, ``base64``, ``rot13``, ``zlib``, ``uu``) still
      raises ``AssertionError`` or ``TypeError`` raw out of ``complete()``,
      from the ``openai`` client's own ``Response.text`` read inside
      ``parse()``, as before BR-023 (measured on 2.43.0 and 2.54.0). A
      body under those labels that ``json.loads`` decodes (a completion,
      an error envelope) is handled as above.
    * On ``stream()``, a 200 read ahead (not ``text/event-stream``) whose
      ``charset`` the read cannot decode with (measured: the same five
      codecs, ``idna``, and ``utf-16`` and ``utf-32`` on a UTF-8 body)
      and that produced no chunk ends with the generic wrap
      (``context["type"]`` is the exception's class name) instead of
      ``NonStreamProviderBody``: that read is BR-021's and uses
      ``Response.text``.

    The provider text is diagnostic text, not end-user text. It
    reaches ``LLMError.message``, and from there
    :attr:`fifty_agent_sdk.streaming.ErrorEvent.message`, the Runner's
    ``error`` audit payload (``error_message``) and the ``on_error`` hook,
    the same places the provider's 4xx/5xx text already reaches (that text
    is not cut to a bound). :class:`fifty_agent_sdk.loop.AgentLoop` ends
    the run with :attr:`fifty_agent_sdk.safety.SafetyConfig.
    error_fallback_message`, never with this text.

    Context-window overflow is classified on these paths only: the
    ``NonJsonProviderBody``, ``NonStreamProviderBody`` and
    ``ErrorEnvelopeProviderBody`` errors above, ``UndecodableProviderBody``
    from ``complete()``, and any ``openai.APIError`` other than
    ``APITimeoutError``, ``APIConnectionError`` or ``RateLimitError``
    (``BadRequestError``, ``InternalServerError``, a mid-stream error
    event, ...), whether ``complete()`` gets it, ``stream()`` gets it when
    opening the request, or ``stream()`` gets it while iterating. It is
    never applied to those three when ``complete()`` gets them or
    ``stream()`` opens the request. While iterating, ``stream()`` has no
    ``RateLimitError`` arm: ``openai`` 2.43.0 raises only the base
    ``APIError`` for a mid-stream error event, so no rate limit was
    measured there. It is never applied to ``UndecodableProviderBody`` from
    ``stream()``, whose message holds no provider text, to any other
    failure while a stream is read (an ``httpx2`` read error, for example),
    or to the bodies the list above leaves unhandled. When the full text
    contains ``max_prompt_length``, ``context_length_exceeded`` or
    ``maximum context length`` (compared case-insensitively), or the
    error's ``code`` is ``context_length_exceeded``, ``context["type"]`` is
    ``"ContextLengthExceeded"`` and ``context["classified_from"]`` holds the
    type it would otherwise have had. For an error envelope that "full
    text" is the whole body, so an envelope whose ``code`` is
    ``context_length_exceeded`` and whose message names no overflow is
    classified too, as on ``stream()``. The marker list is closed: other
    phrasings of the same failure stay unclassified, and an unrelated error
    whose text quotes a marker is misclassified.

Fields of the wrong type (BR-023)
    A non-streaming 200 completion with a field of the wrong JSON type or
    value raises :class:`~fifty_agent_sdk.errors.LLMError` with
    ``context["type"] == "MalformedResponse"`` and the exception as
    ``__cause__``. Which message depends on the exception mapping raises:

    * ``ValueError`` (a pydantic ``ValidationError`` included),
      ``OverflowError`` or a ``LookupError`` other than ``IndexError``: the
      fixed message ``Malformed provider response: a field has the wrong
      type or value (<exception class>).``, which quotes no value, because
      ``str()`` of a ``ValidationError`` does. Measured: ``content`` of
      ``5``, ``[1]``, an object or ``true``; a tool call's ``name`` of
      ``null`` or ``5``; a usage count of ``-1``, ``"abc"``, ``"nan"``,
      ``1e400`` or a string of digits over the int-to-str limit; and
      ``choices`` sent as an object (``KeyError``). Before BR-023 each of
      these escaped ``complete()`` raw.
    * ``AttributeError``, ``IndexError`` or ``TypeError``: the earlier
      message ``Malformed provider response: <the exception's text>``, as
      before BR-023. Measured: ``choices`` as a string, a number, ``[5]``
      or ``[[]]``; ``message`` of ``null`` or ``5``; ``finish_reason`` of
      ``[1]`` or ``{}``; a usage count of ``[1]``; ``tool_calls`` as a
      number, a string, an object, ``[5]`` or ``[{"function": 5}]``; and a
      tool call's ``arguments`` of ``5``, ``true``, ``[1]`` or
      ``{"a": 1}`` (an ``arguments`` of ``null``, ``false``, ``0``,
      ``""``, ``[]`` or ``{}`` reads as ``{}``).

    None of the shapes measured still escapes ``complete()`` raw. Some
    wrong-typed values are accepted rather than refused (a ``usage`` that
    is a list or a string reads as zero counts, a ``finish_reason`` of
    ``5`` as ``"error"``). A stream chunk with such a field keeps the
    generic wrap (``context["type"]`` is the exception's class name,
    ``phase="stream"``).

Tool-call arguments (BR-019)
    Before decoding the ``arguments`` string of a native tool call, the
    adapter checks how deeply it nests, one level per JSON object or array
    (``{"q": [1]}`` is 2 levels; brackets inside strings do not count).
    Arguments nested deeper than 64 levels
    (:data:`fifty_agent_sdk._json_depth.MAX_TOOL_ARGS_DEPTH`) raise
    :class:`~fifty_agent_sdk.errors.LLMError` with ``context["type"] ==
    "MalformedResponse"`` and the fixed message ``provider tool_call
    arguments nest deeper than 64 levels``. ``context`` holds ``model``,
    ``type``, ``tool_call_id``, ``arguments_excerpt`` (the first 200
    characters of the arguments, as for invalid JSON) and
    ``max_tool_args_depth`` (``64``), the key that tells this refusal apart
    from the other ``MalformedResponse`` errors. The check reads brackets,
    not JSON: invalid text whose brackets open more than 64 levels (``x``
    followed by 100 ``[``, for example) gets this error too, where earlier
    releases raised ``provider tool_call arguments is not valid JSON``, so
    the key means the check refused the text, not that the text decodes to
    a deeply nested value. The whole response is
    refused: ``complete()`` returns no :class:`ChatResponse`, so one such
    entry in a multi-call response refuses every call in it. Before BR-019
    such arguments were decoded wherever ``json.loads`` could decode them,
    and re-encoding them for the next request could raise a raw
    :class:`RecursionError`; past ``json.loads``'s own limit, the decode
    itself raised it, out of ``complete()``.

Model-written text in requests (BR-024)
    When it builds a request, the adapter writes each surrogate code point
    (U+D800-U+DFFF) as its six-character ``\\udXXX`` escape
    (:func:`fifty_agent_sdk._model_json.escape_surrogates`) in three fields:
    an assistant message's ``content``, the ``name`` of each tool call an
    assistant message carries, and a ``"tool"`` message's ``name``. UTF-8
    cannot encode those code points, and the ``openai`` releases measured
    (2.43.0 and 2.54.0 on CPython 3.14.3, 2.54.0 on 3.11.15 and 3.13.2;
    BR-024 probe P4) encode the request body as strict UTF-8, so before
    BR-024 such a request was not sent: ``UnicodeEncodeError`` propagated
    out of ``complete()`` and ``stream()``. The rule follows the message's
    role, not where the text came from, so an assistant message the caller
    passes in is escaped too. A message without a surrogate code point in
    those fields serialises to the same dict as before, keys in the same
    order. Every other field is sent as it is (the ``arguments`` string
    keeps BR-020's form, escaped in full when a value holds one): a
    surrogate code point in a user or system message, in a ``"tool"``
    message's content, or in the ``name`` of a user, assistant or system
    message still raises ``UnicodeEncodeError`` with nothing sent (BR-024
    probe P4). The returned
    :class:`ChatResponse` and the caller's messages are not changed; the
    escape exists only in the request, and the model cannot tell it from
    the same six characters typed.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace, TracebackType
from typing import Any, Literal, Self, TypeGuard, get_args

import httpx2
import structlog
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from fifty_agent_sdk._json_depth import MAX_TOOL_ARGS_DEPTH, json_nesting_exceeds
from fifty_agent_sdk._model_json import dumps_for_model, escape_surrogates
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    FinishReason,
    ToolCall,
    Usage,
)

_log = structlog.get_logger(__name__)

# OpenAI returns ``"function_call"`` as a legacy finish reason that maps to
# our protocol's ``"tool_calls"``. Anything outside this map is treated as an
# error condition (see :func:`_normalize_finish_reason`).
_FINISH_REASON_MAP: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "content_filter": "content_filter",
    "function_call": "tool_calls",
    "error": "error",
}

_MAX_TOOL_CALL_ARG_EXCERPT: int = 200
"""Maximum length of ``arguments_excerpt`` in the malformed-arguments context."""

_MAX_PROVIDER_BODY_EXCERPT: int = 500
"""Maximum characters of a provider body quoted in an ``LLMError`` message (BR-021)."""

_PROVIDER_BODY_TRUNCATION_MARKER: str = "…[truncated]"
"""Appended to a provider-body excerpt that was cut (BR-021).

The same text as the Runner's result-summary marker. It is defined here
because ``llm/`` must not import ``runner.py``.
"""

_CONTEXT_LENGTH_MARKERS: tuple[str, ...] = (
    "max_prompt_length",
    "context_length_exceeded",
    "maximum context length",
)
"""Lower-case substrings that classify a provider error as a context-window overflow.

BR-021. Matched case-insensitively against the full provider text. The list
is closed: other phrasings stay unclassified, and a provider error that
merely quotes one of these strings is misclassified. Adding a marker moves
those errors to a new ``context["type"]``, so it is a CHANGELOG item.
"""

_CONTEXT_LENGTH_CODE: str = "context_length_exceeded"
"""Provider error ``code`` that classifies an error as a context-window overflow (BR-021)."""

_EVENT_STREAM_MEDIA_TYPE: str = "text/event-stream"
"""The one media type a streamed response is iterated without reading it first (BR-021)."""

_MAX_CONTENT_TYPE_LENGTH: int = 100
"""Maximum length of the media type recorded as ``context["content_type"]`` (BR-021)."""

# Fixed message prefixes of the three provider-body errors (BR-021). The
# excerpt of the provider's own text follows the prefix.
_NON_JSON_BODY_PREFIX: str = "Provider response body could not be read as a JSON object: "
_NON_JSON_EVENT_PREFIX: str = "Provider stream event is not a JSON object: "
# The stream prefix states what was detected (no chunk, and a media type that
# is not text/event-stream), not that the body is not SSE: an SSE-framed body
# holding only `data: [DONE]` also ends here.
_NON_STREAM_BODY_PREFIX: str = (
    "Provider stream produced no chunk and its Content-Type is not text/event-stream. Body: "
)

_UNDECODABLE_BODY_PREFIX: str = "Provider response body could not be decoded: "
"""Message prefix when ``complete()``'s decode step fails; the body's text follows (BR-023)."""

_UNDECODABLE_STREAM_PREFIX: str = "Provider stream could not be decoded: "
"""Message prefix when the ``openai`` stream iterator fails to decode; ``str(e)`` follows (BR-023)."""

_ERROR_ENVELOPE_PREFIX: str = "Provider returned an error object instead of a completion: "
"""Message prefix of a non-streamed 200 error envelope; the body's text follows (BR-023)."""

_MaxTokensParam = Literal["max_tokens", "max_completion_tokens"]
"""Request-body key that carries :attr:`ChatRequest.max_tokens` on the wire."""

# OpenAI's reasoning-model families (o1 / o3 / o4 and gpt-5 onward) reject
# ``max_tokens`` with HTTP 400 ("Unsupported parameter ... Use
# 'max_completion_tokens' instead"), including when served through
# OpenAI-compatible gateways. Matches the bare family name or a family name
# followed by a non-alphanumeric suffix (``gpt-5.1``, ``o3-mini``), optionally
# behind a routing/fine-tune prefix (``openai/gpt-5``, ``ft:o4-mini:...``).
# BR-036: later families count too, up to gpt-19: a wider rule would match
# Azure's ``gpt-35-turbo``.
_MAX_COMPLETION_TOKENS_MODEL_RE = re.compile(
    r"^(?:.*[/:])?(?:gpt-(?:[5-9]|1[0-9])|o[134])(?![0-9a-z])",
    re.IGNORECASE,
)

# BR-036: OpenAI documents that GPT-6 Astra takes no custom temperature. The
# rule covers the whole family and later ones up to gpt-19, because the only
# effect is to leave out a value the caller never chose.
_NO_DEFAULT_TEMPERATURE_MODEL_RE = re.compile(
    r"^(?:.*[/:])?gpt-(?:[6-9]|1[0-9])(?![0-9a-z])",
    re.IGNORECASE,
)


def _is_http_response(value: object) -> TypeGuard[httpx2.Response]:
    """Whether ``value`` is a response of ``httpx2``, or of the older ``httpx``.

    ``openai`` 3.x still accepts an ``httpx.AsyncClient`` (MG-002), whose
    responses have the same members. ``httpx`` is looked up rather than
    imported: this package does not depend on it.
    """
    legacy = getattr(sys.modules.get("httpx"), "Response", None)
    return isinstance(value, httpx2.Response) or (legacy is not None and isinstance(value, legacy))


def _wire_temperature(request: ChatRequest, model: str) -> float | None:
    """The ``temperature`` to send, or ``None`` to leave the key out (BR-036).

    A value the caller set is always sent. The ``0.0`` that
    :attr:`ChatRequest.temperature` defaults to is left out for GPT-6 to
    GPT-19 models. ``model_fields_set`` tells the two apart; it survives
    ``model_copy``.
    """
    if "temperature" not in request.model_fields_set and _NO_DEFAULT_TEMPERATURE_MODEL_RE.match(
        model
    ):
        return None
    return request.temperature


def _is_context_length_exceeded(text: str, code: object = None) -> bool:
    """Return whether a provider error reports a context-window overflow (BR-021).

    True when ``text`` contains any of :data:`_CONTEXT_LENGTH_MARKERS`
    (compared after :meth:`str.casefold`), or when ``code`` is a ``str``
    equal to :data:`_CONTEXT_LENGTH_CODE` after casefolding. The ``code``
    rule covers a provider error whose message carries no marker. A
    non-``str`` ``code`` is ignored.

    Args:
        text: The full provider text: a body, or ``str()`` of an ``openai``
            exception. Never an excerpt, so a marker past the excerpt bound
            still counts.
        code: The ``code`` attribute of an ``openai.APIError``, if any.

    Returns:
        ``True`` when the error should be typed ``"ContextLengthExceeded"``.
    """
    folded = text.casefold()
    if any(marker in folded for marker in _CONTEXT_LENGTH_MARKERS):
        return True
    return isinstance(code, str) and code.casefold() == _CONTEXT_LENGTH_CODE


def _classify(context: dict[str, Any], text: str, code: object = None) -> dict[str, Any]:
    """Re-type an error context as ``"ContextLengthExceeded"`` when the text says so (BR-021).

    Returns ``context`` itself, unchanged, when
    :func:`_is_context_length_exceeded` is false, so an unclassified error
    gains no key. Otherwise returns a new dict with ``type`` set to
    ``"ContextLengthExceeded"`` and ``classified_from`` set to the type it
    replaced (for example ``"BadRequestError"`` or ``"NonJsonProviderBody"``).

    Args:
        context: The error context, which must hold a ``"type"`` key.
        text: The full provider text the classification reads.
        code: The provider error ``code``, if any.

    Returns:
        The context to attach to the :class:`LLMError`.
    """
    if not _is_context_length_exceeded(text, code):
        return context
    return {**context, "type": "ContextLengthExceeded", "classified_from": context["type"]}


def _excerpt(text: str) -> str:
    """The start of ``text``, marked when it was cut."""
    if len(text) <= _MAX_PROVIDER_BODY_EXCERPT:
        return text
    return text[:_MAX_PROVIDER_BODY_EXCERPT] + _PROVIDER_BODY_TRUNCATION_MARKER


def _error_text(error: APIError) -> tuple[str, str]:
    """The message for ``error``, and the full text to classify it on (MG-002).

    ``openai`` 3.x (seen in 3.76.1, not 3.0.0) puts only a JSON body's ``message`` field into the
    exception text, so a plain-text body, or JSON without that field, would
    reach the caller as a bare ``"Error code: 400"``. Such a body is appended,
    cut to :data:`_MAX_PROVIDER_BODY_EXCERPT` characters in the message.
    """
    text = str(error)
    body = error.body
    if not isinstance(error, APIStatusError) or not body:
        return text, text
    if text != f"Error code: {error.status_code}":
        return text, text
    if isinstance(body, str):
        detail = body.strip()
    else:
        try:
            detail = json.dumps(body, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError):
            return text, text
    return f"{text} - {_excerpt(detail)}", f"{text} - {detail}"


def _provider_body_error(
    text: str,
    *,
    model: str,
    type_: str,
    prefix: str,
    extra: dict[str, Any] | None = None,
) -> LLMError:
    """Build the :class:`LLMError` for a provider body the adapter cannot map (BR-021).

    The message is ``prefix`` plus the stripped ``text`` cut to
    :data:`_MAX_PROVIDER_BODY_EXCERPT` characters, with
    :data:`_PROVIDER_BODY_TRUNCATION_MARKER` appended when it was cut. The
    context holds ``model``, ``type``, ``body_length`` (``len(text)``,
    before stripping) and ``extra``, and is passed through :func:`_classify`
    on the WHOLE ``text``. The context holds none of ``text``.

    The error is returned, not raised, so each caller chooses its cause
    (``raise ... from e`` after a decode failure; no cause on a ``str`` body).

    Args:
        text: The provider text: the decoded body, the value of a body that
            is a bare JSON string, or the data of one stream event.
        model: Model identifier for the context.
        type_: The context type before classification.
        prefix: The fixed message prefix naming the failure.
        extra: Further context keys that carry no body text (``phase``,
            ``content_type``).

    Returns:
        The error to raise.
    """
    context: dict[str, Any] = {"model": model, "type": type_, "body_length": len(text)}
    if extra:
        context.update(extra)
    return LLMError(prefix + _excerpt(text.strip()), context=_classify(context, text))


def _media_type(content_type: str | None) -> str:
    """Return the media type of a ``Content-Type`` header value, casefolded (BR-021).

    The parameters after ``;`` are dropped, so ``"text/event-stream;
    charset=utf-8"`` gives ``"text/event-stream"``. A missing header gives
    ``""``.
    """
    if content_type is None:
        return ""
    return content_type.split(";", 1)[0].strip().casefold()


def _decode_body(raw_response: Any, *, model: str) -> Any:  # noqa: ANN401 - SDK shape is opaque
    """Decode a raw ``openai`` response, reporting a body it cannot decode as an ``LLMError``."""
    # The decode step (`parse()`) decodes the provider's bytes and
    # builds the openai model from them; it encodes nothing, so a
    # ValueError or RecursionError from it is reported as a body the
    # client could not decode. The order is load-bearing:
    # JSONDecodeError (a ValueError) first.
    try:
        return raw_response.parse()
    except json.JSONDecodeError as e:
        # BR-021: a 200 labelled JSON whose text is not JSON. `e.doc` is
        # the decoded body.
        raise _provider_body_error(
            e.doc,
            model=model,
            type_="NonJsonProviderBody",
            prefix=_NON_JSON_BODY_PREFIX,
        ) from e
    except (ValueError, RecursionError) as e:
        # BR-023: a 200 that the client could not decode: not valid
        # UTF-8 (UnicodeDecodeError), an integer literal over the
        # interpreter's digit limit (bare ValueError) or nested past the
        # decoder (RecursionError). `decode_error` names the exception
        # class; its text is not parsed (coding_guidelines §3). The
        # quote is the body's bytes read as UTF-8 with invalid bytes as
        # U+FFFD, whatever `charset` the Content-Type names: httpx2's
        # `.text` decodes with that charset and can itself raise (for
        # example `charset=utf-16` or `charset=hex`; BR-023 round 2).
        raise _provider_body_error(
            raw_response.http_response.content.decode("utf-8", "replace"),
            model=model,
            type_="UndecodableProviderBody",
            prefix=_UNDECODABLE_BODY_PREFIX,
            extra={"decode_error": type(e).__name__},
        ) from e


@dataclass
class _StreamedToolCall:
    """One tool call being assembled from stream fragments."""

    id: str | None = None
    name: str = ""
    arguments: str = ""
    may_repeat: bool = False
    """Whether it can be the previous call's name sent again, not a new call."""


class _StreamedToolCalls:
    """Assembles the tool calls of one stream (FR-006).

    Fragments are matched by ``index``. Compatible servers differ from OpenAI
    in three ways this allows for: no ``index``, one ``index`` reused for
    several calls (each new call then has its own id and name), and a new id on
    every fragment of one call (those carry no name).
    """

    def __init__(self) -> None:
        self.calls: list[_StreamedToolCall] = []
        self._by_index: dict[int, _StreamedToolCall] = {}

    def add(self, raw: Any) -> None:  # noqa: ANN401 - SDK shape is opaque
        """Add the fragments in one upstream chunk, if it has any."""
        choices = getattr(raw, "choices", None)
        delta = getattr(choices[0], "delta", None) if choices else None
        fragments = getattr(delta, "tool_calls", None)
        if not isinstance(fragments, list):
            return
        for fragment in fragments:
            function = getattr(fragment, "function", None)
            name = getattr(function, "name", None) or ""
            call = self._find(
                getattr(fragment, "index", None), getattr(fragment, "id", None) or None, name
            )
            # The first name stands: some servers repeat it on every fragment.
            call.name = call.name or name
            call.arguments += getattr(function, "arguments", None) or ""

    def _find(self, index: int | None, call_id: str | None, name: str) -> _StreamedToolCall:
        if index is None:
            call = self.calls[-1] if self.calls else None
            if call is not None and name and call_id is None and _is_json(call.arguments):
                # The last call is complete, so this name starts another.
                self.calls.append(_StreamedToolCall(may_repeat=name == call.name))
                return self.calls[-1]
        else:
            call = self._by_index.get(index)
        if call is None or (name and call_id is not None and call.id not in (None, call_id)):
            call = _StreamedToolCall()
            self.calls.append(call)
        if index is not None:
            self._by_index[index] = call
        call.id = call.id or call_id
        return call

    def finished(self) -> list[_StreamedToolCall]:
        """The calls to run, without a repeated name that brought no arguments."""
        return [call for call in self.calls if call.arguments or not call.may_repeat]


_CUT_TOOL_CALL = "The response was cut off inside a tool call."


def _is_cut(arguments: str | None, finish_reason: FinishReason) -> bool:
    """Whether the last tool call lost its arguments when the response was cut off.

    Empty arguments otherwise mean ``{}``, so the tool would run without them.
    Other reasons do not count: servers have their own names for a normal end,
    which all read as ``"error"`` here.
    """
    return not arguments and finish_reason in ("length", "content_filter")


def _has_refusal(chunk: Any) -> bool:  # noqa: ANN401 - SDK shape is opaque
    """Whether a streamed chunk carries a piece of a refusal."""
    choices = getattr(chunk, "choices", None)
    delta = getattr(choices[0], "delta", None) if choices else None
    return bool(getattr(delta, "refusal", None))


def _refused(finish_reason: FinishReason) -> FinishReason:
    """The finish reason of an answer that holds a refusal (BR-038).

    Servers send ``"stop"`` with one. A refusal that was cut off stays cut off.
    """
    return finish_reason if finish_reason == "length" else "content_filter"


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


async def _close_stream(stream: object) -> None:
    """Close an upstream stream; a failure to close is only logged."""
    close = getattr(stream, "close", None)
    if close is None:
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as e:
        _log.debug("stream_close_failed", error_type=type(e).__name__)


class _OpenAIClient:
    """What the two ``openai``-backed clients share: construction and closing."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None,
        model: str | None,
        timeout: float,
        max_retries: int,
        http_client: httpx2.AsyncClient | None,
    ) -> None:
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if base_url is not None:
            kwargs["base_url"] = base_url
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = AsyncOpenAI(**kwargs)
        self._default_model = model
        # Ownership discipline mirrors MCPClient: an injected http_client is
        # the caller's to close; only the client built here is closed by
        # aclose(). (`AsyncOpenAI.close()` closes the underlying HTTP client
        # unconditionally, so it must only be called on the owned path.)
        self._owns_client = http_client is None
        self._closed = False

    async def aclose(self) -> None:
        """Close the underlying ``openai`` client and its connection pool.

        Only an OWNED client is closed: when ``http_client`` was injected at
        construction, its lifecycle belongs to the caller and ``aclose()``
        leaves it open. Idempotent: a second ``aclose()`` is a no-op and does
        NOT raise. The client MUST NOT be used after ``aclose()`` returns.
        """
        if self._closed:
            return
        if self._owns_client:
            await self._client.close()
        self._closed = True

    async def __aenter__(self) -> Self:
        """Enter the async context manager, returning ``self``."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the async context manager, closing via :meth:`aclose`."""
        await self.aclose()

    def _model_for(self, request: ChatRequest) -> str:
        """The model to call: the request's, else the client's default."""
        model = request.model or self._default_model
        if not model:
            raise LLMError(
                "No model specified: pass `model` to ChatRequest or set a default on the client.",
                context={"request_model": request.model, "client_default": self._default_model},
            )
        return model


class OpenAICompatibleClient(_OpenAIClient):
    """:class:`LLMClient` implementation backed by the ``openai`` Python SDK.

    Works against any OpenAI-compatible ``/v1/chat/completions`` endpoint.
    Provider variation is absorbed by ``base_url`` — the same client class
    drives OpenAI itself, GDC, and local OSS servers. OpenAI's own models from
    GPT-5.4 on call tools here only with ``reasoning_effort="none"``, and some
    not at all: use
    :class:`~fifty_agent_sdk.llm.openai_responses.OpenAIResponsesClient` for
    them (FR-005).

    Async context management
        The client is an async context manager: ``async with
        OpenAICompatibleClient(...) as client:`` closes the underlying
        connection pool on exit via :meth:`aclose`. Without the context
        manager, call :meth:`aclose` explicitly — an unclosed client leaks
        its ``httpx2.AsyncClient`` pool until GC.

    Args:
        api_key: API key passed to the upstream provider. Required even for
            local servers that ignore it; pass any non-empty string.
        base_url: Override the default OpenAI base URL. Use for GDC or a
            self-hosted endpoint. ``None`` means use the SDK default.
        model: Default model identifier used when a :class:`ChatRequest` does
            not set one. ``None`` means callers MUST set ``request.model``.
        timeout: Per-request timeout in seconds. Defaults to ``60.0``.
        max_retries: SDK-level retry count for transient failures (429, 5xx,
            connection errors). Defaults to ``2``. Set to ``0`` to make
            errors surface immediately, which is what tests want.
        http_client: Optional pre-configured ``httpx2.AsyncClient``, the HTTP
            library ``openai`` 3.x is built on. An ``httpx.AsyncClient`` still
            works at runtime while ``openai`` accepts it, but is not in the
            type (MG-002). Useful for tests that need to inject a mock
            transport. When omitted, the SDK builds its own client, OWNS it, and closes it on
            :meth:`aclose`. An INJECTED client is NOT closed by
            :meth:`aclose` — its lifecycle belongs to the caller. This
            owned-vs-injected discipline mirrors
            :class:`fifty_agent_sdk.mcp.client.MCPClient`.
        max_tokens_param: Which request-body key carries
            :attr:`ChatRequest.max_tokens`. ``None`` (the default) picks per
            request from the model name: ``"max_completion_tokens"`` for
            OpenAI reasoning-model families (``o1`` / ``o3`` / ``o4`` and
            ``gpt-5`` to ``gpt-19``, which reject ``max_tokens``),
            ``"max_tokens"`` for everything else. Set it explicitly when the model name does not
            reveal the family — e.g. an Azure deployment name — or to force
            ``"max_tokens"`` for a server that does not understand
            ``max_completion_tokens``. Has no effect when ``max_tokens`` is
            unset. On reasoning models the cap includes reasoning tokens, so
            a small cap can exhaust the budget before any visible output.
        stream_usage: Ask for token usage on streamed responses
            (``stream_options={"include_usage": True}``; FR-006). Without it
            most providers report none. Set to ``False`` for a server that
            rejects ``stream_options``.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        http_client: httpx2.AsyncClient | None = None,
        max_tokens_param: _MaxTokensParam | None = None,
        stream_usage: bool = True,
    ) -> None:
        if max_tokens_param is not None and max_tokens_param not in get_args(_MaxTokensParam):
            raise ValueError(
                f"max_tokens_param must be one of {get_args(_MaxTokensParam)} or None; "
                f"got {max_tokens_param!r}"
            )
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )
        self._max_tokens_param = max_tokens_param
        self._stream_usage = stream_usage

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """Run a single non-streaming completion.

        Args:
            request: The chat completion request.

        Returns:
            The mapped :class:`ChatResponse`.

        Raises:
            fifty_agent_sdk.errors.LLMError: Wraps any failure of the underlying
                provider call (network, timeout, rate-limit, malformed
                envelope, missing fields). A 200 whose body the adapter
                receives as text (text that is not JSON, or a bare JSON
                string; see the module docstring) is ``context["type"] ==
                "NonJsonProviderBody"``, with the body's start in the message
                (BR-021). A 200 labelled JSON that the ``openai`` client
                cannot decode (not valid UTF-8, an integer over the digit
                limit, nested past ``json.loads``) is
                ``"UndecodableProviderBody"``, and a JSON error envelope is
                ``"ErrorEnvelopeProviderBody"``, each with the body's start
                in the message; a field of the wrong type or value is
                ``"MalformedResponse"`` (see "Fields of the wrong type" in
                the module docstring for which message) (BR-023). A
                context-window overflow is ``"ContextLengthExceeded"`` (see
                the module docstring). Tool call ``arguments`` nested deeper
                than 64 levels are ``"MalformedResponse"`` with
                ``context["max_tool_args_depth"]`` (BR-019; see the module
                docstring).
            UnicodeEncodeError: Not wrapped. The request could not be
                encoded, and nothing was sent: a non-ASCII ``api_key``, or a
                surrogate code point in a field the adapter sends as it is,
                such as a user or system message (BR-023 probe P2 and
                BR-024 probe P4, ``openai`` 2.43.0 and 2.54.0). The fields
                the model writes are escaped since BR-024; see the module
                docstring.
        """
        model = self._model_for(request)
        body = self._build_body(request, model=model, stream=False)
        try:
            # BR-023: two steps, so that each `except` arm sees only one of
            # them. The request step encodes and sends the request:
            # `with_raw_response` makes the openai client return the response
            # without decoding its body. Only the four openai arms below cover
            # it, never `ValueError`: encoding raises `UnicodeEncodeError` (a
            # ValueError) for a surrogate code point in a field
            # `_serialize_message` sends as it is (a user or system message;
            # BR-024 escapes the model-written fields before this step), and
            # httpx2 raises it for a non-ASCII API key, and neither is a
            # provider body (BR-021 D9; BR-022 and BR-024 added no arm).
            raw_response = await self._client.chat.completions.with_raw_response.create(**body)
            raw = _decode_body(raw_response, model=model)
        except APITimeoutError as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": "APITimeoutError"},
            ) from e
        except APIConnectionError as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": "APIConnectionError"},
            ) from e
        except RateLimitError as e:
            raise LLMError(
                _error_text(e)[0],
                context={"model": model, "type": "RateLimitError"},
            ) from e
        except APIError as e:
            message, full_text = _error_text(e)
            raise LLMError(
                message,
                context=_classify(
                    {"model": model, "type": type(e).__name__},
                    full_text,
                    getattr(e, "code", None),
                ),
            ) from e
        return self._map_response(raw, model=model, response=raw_response.http_response)

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatResponse]:
        """Stream a completion as incremental chunks.

        Each yielded :class:`ChatResponse` carries the delta in
        ``message.content`` (not the running accumulation). Intermediate
        chunks emit ``finish_reason="in_progress"``; the terminal chunk
        carries a real terminal reason (``"stop"`` / ``"length"`` /
        ``"tool_calls"`` / ``"content_filter"`` / ``"error"``) mapped from
        the upstream provider's value. Consumers can therefore branch on
        ``finish_reason`` without misreading an intermediate delta as
        terminal.

        The terminal chunk is yielded last, once the upstream stream has ended
        (FR-006). It also carries the stream's usage and the complete
        ``message.tool_calls``, assembled from their fragments. A stream that
        breaks off after the finish reason still yields it. One that ends
        without a finish reason while tool calls are arriving raises
        :class:`LLMError` with ``context["type"] == "IncompleteStream"``. A
        response cut off (by the output limit or a filter) before the last
        call's arguments raises ``"IncompleteToolCall"``, here and in
        :meth:`complete`.

        A refusal (OpenAI's ``refusal`` field) is part of the text, and the
        terminal reason is then ``"content_filter"``, or ``"length"`` when it
        was cut off; :meth:`complete` does the same (BR-038).

        Non-event-stream responses (BR-021)
            A 200 whose media type is not ``text/event-stream`` (a missing
            ``Content-Type`` included) is read whole before its first chunk
            is yielded, so a direct caller gets that response's chunks only
            after its body has arrived. If it then yields no chunk, the
            adapter raises :class:`LLMError` with ``context["type"] ==
            "NonStreamProviderBody"`` and the body's start in the message,
            whatever the body holds: an SSE-framed body with only
            ``data: [DONE]`` gets this error too. If reading the body fails,
            the adapter raises :class:`LLMError` whose ``context["type"]``
            is the ``httpx2`` exception's class name (for example
            ``"ReadError"``) and ``context["phase"]`` is ``"stream"``. A
            ``text/event-stream`` response is not read ahead. One case is
            not recoverable: a body without SSE fields (plain text, or a
            JSON error envelope) labelled ``text/event-stream`` yields no
            chunk and no error, because the ``openai`` SSE decoder discards
            it (measured on 2.43.0).

        Args:
            request: The chat completion request.

        Yields:
            :class:`ChatResponse` chunks containing the latest delta.

        Raises:
            fifty_agent_sdk.errors.LLMError: Wraps any failure of the underlying
                provider call. Errors mid-stream surface from the iterator.
                A stream event whose data is not JSON, or is a bare JSON
                string, is ``context["type"] == "NonJsonProviderBody"``
                (before BR-021 the first was ``"JSONDecodeError"`` and the
                second ``"MalformedChunk"``). A line the ``openai`` client
                cannot decode as UTF-8, or event data over the digit limit
                or nested past ``json.loads``, is
                ``"UndecodableProviderBody"`` with the exception's class
                name in ``context["decode_error"]`` and its text after a
                fixed prefix (before BR-023 ``context["type"]`` was that
                class name and the message its text). A context-window
                overflow is ``"ContextLengthExceeded"`` (see the module
                docstring); a failure of the ``httpx2`` read itself, such as
                a dropped connection, is never classified. A read timeout
                mid-stream is ``"APITimeoutError"`` or ``"ReadTimeout"``, depending
                on the ``openai`` 3.x release.
                Provider-body errors carry ``context["phase"] == "stream"``.
            UnicodeEncodeError: Not wrapped, as for :meth:`complete`: the
                request could not be encoded, and nothing was sent.
        """
        model = self._model_for(request)
        body = self._build_body(request, model=model, stream=True)
        try:
            stream = await self._client.chat.completions.create(**body)
        except APITimeoutError as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": "APITimeoutError"},
            ) from e
        except APIConnectionError as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": "APIConnectionError"},
            ) from e
        except RateLimitError as e:
            raise LLMError(
                _error_text(e)[0],
                context={"model": model, "type": "RateLimitError"},
            ) from e
        except APIError as e:
            message, full_text = _error_text(e)
            raise LLMError(
                message,
                context=_classify(
                    {"model": model, "type": type(e).__name__},
                    full_text,
                    getattr(e, "code", None),
                ),
            ) from e

        try:
            # BR-021 (D8): the openai client iterates a 200 stream without
            # looking at its Content-Type, and its SSE decoder silently drops
            # a body that is not SSE, so a plain-text error would look like an
            # empty stream. Read every non-event-stream body first (the openai
            # iterator then replays it from httpx2's cache), so its text is
            # still available if it yields no chunk. `getattr` + `isinstance`
            # keep a stream object without an HTTP `response` (another
            # openai release, a test double) on the unbuffered path.
            response = getattr(stream, "response", None)
            buffered: httpx2.Response | None = None
            media_type = ""
            if _is_http_response(response):
                media_type = _media_type(response.headers.get("content-type"))
                if media_type != _EVENT_STREAM_MEDIA_TYPE:
                    await response.aread()
                    buffered = response
            upstream_chunks = 0
            # FR-006: the chunk with the finish reason is held back until the
            # stream ends, because the usage chunk comes after it.
            held: ChatResponse | None = None
            usage: Usage | None = None
            calls = _StreamedToolCalls()
            refused = False
            events = aiter(stream)
            while True:
                # BR-023: only the openai iterator step is inside this `try`.
                # It reads and decodes the stream (each line as strict UTF-8,
                # each event's data with json.loads) and builds the openai
                # chunk; the request was encoded by the `create()` above,
                # outside this `try`. So a ValueError or RecursionError here is
                # reported as a stream the client could not decode. `_map_chunk`
                # and the `yield` stay outside it: a ValueError from mapping a
                # chunk (an `int()` of a usage field, a pydantic
                # ValidationError) keeps the generic wrap below.
                try:
                    raw_chunk = await anext(events)
                except StopAsyncIteration:
                    break
                except Exception as e:
                    if held is not None:
                        # FR-006: the answer is complete; only the usage chunk
                        # or the end marker was lost.
                        _log.warning("stream_failed_after_finish", error_type=type(e).__name__)
                        break
                    if isinstance(e, json.JSONDecodeError) or not isinstance(
                        e, (ValueError, RecursionError)
                    ):
                        # The arms below handle these (JSONDecodeError: BR-021's,
                        # because the event data is text).
                        raise
                    raise LLMError(
                        _UNDECODABLE_STREAM_PREFIX + str(e),
                        context={
                            "model": model,
                            "type": "UndecodableProviderBody",
                            "decode_error": type(e).__name__,
                            "phase": "stream",
                        },
                    ) from e
                upstream_chunks += 1
                chunk = self._map_chunk(raw_chunk, model=model)
                calls.add(raw_chunk)
                refused = refused or _has_refusal(raw_chunk)
                if chunk.usage.total_tokens:
                    usage = chunk.usage
                if held is None and chunk.finish_reason == "in_progress":
                    yield chunk
                elif held is None:
                    held = chunk
                elif chunk.message.content:
                    # Text after the finish reason: keep it, in order.
                    late, held = held.message, held.model_copy(update={"message": chunk.message})
                    if late.content:
                        yield chunk.model_copy(
                            update={"message": late, "finish_reason": "in_progress"}
                        )
            if buffered is not None and upstream_chunks == 0:
                raise _provider_body_error(
                    buffered.text,
                    model=model,
                    type_="NonStreamProviderBody",
                    prefix=_NON_STREAM_BODY_PREFIX,
                    extra={
                        "phase": "stream",
                        "content_type": media_type[:_MAX_CONTENT_TYPE_LENGTH],
                    },
                )
            if held is not None:
                if calls.calls and _is_cut(calls.calls[-1].arguments, held.finish_reason):
                    raise LLMError(
                        _CUT_TOOL_CALL,
                        context={"model": model, "type": "IncompleteToolCall", "phase": "stream"},
                    )
                tool_calls = self._map_stream_tool_calls(calls.finished(), model=model)
                yield held.model_copy(
                    update={
                        "message": held.message.model_copy(update={"tool_calls": tool_calls}),
                        "usage": usage or held.usage,
                        "finish_reason": _refused(held.finish_reason)
                        if refused
                        else held.finish_reason,
                    }
                )
            elif calls.calls:
                raise LLMError(
                    "The stream ended before the model finished its tool calls.",
                    context={"model": model, "type": "IncompleteStream", "phase": "stream"},
                )
        except APITimeoutError as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": "APITimeoutError", "phase": "stream"},
            ) from e
        except APIConnectionError as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": "APIConnectionError", "phase": "stream"},
            ) from e
        except APIError as e:
            message, full_text = _error_text(e)
            raise LLMError(
                message,
                context=_classify(
                    {"model": model, "type": type(e).__name__, "phase": "stream"},
                    full_text,
                    getattr(e, "code", None),
                ),
            ) from e
        except LLMError:
            # Allow defensive mapping errors raised from `_map_chunk` (and the
            # BR-021 and BR-023 provider-body errors above) to surface
            # unchanged.
            raise
        except json.JSONDecodeError as e:
            # BR-021: SSE-framed data that is not JSON (`data: <text>`). `e.doc`
            # is the event data. Deliberately NOT `ValueError` here: this
            # `try` also covers `_map_chunk`, whose ValueErrors are not decode
            # failures (no `e.doc` body to quote) and keep the generic wrap
            # below, which quotes `str(e)` (that text can hold a field value,
            # such as `'abc'` from `int()`). The iterator's
            # other decode failures are typed by the inner arm above (BR-023).
            # Encoding the request happens in the `create()` call above,
            # outside this `try`: a surrogate code point in a field
            # `_serialize_message` sends as it is (a user or system message)
            # raises `UnicodeEncodeError` raw there (measured for BR-022 on
            # openai 2.43.0 and 2.54.0; pinned for user and system messages by
            # test_request_encoding_errors_stay_raw_through_the_real_client).
            raise _provider_body_error(
                e.doc,
                model=model,
                type_="NonJsonProviderBody",
                prefix=_NON_JSON_EVENT_PREFIX,
                extra={"phase": "stream"},
            ) from e
        except Exception as e:
            raise LLMError(
                str(e),
                context={"model": model, "type": type(e).__name__, "phase": "stream"},
            ) from e
        finally:
            # FR-006: a consumer that stops early must not leave the provider
            # generating.
            await _close_stream(stream)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_message(msg: ChatMessage) -> dict[str, Any]:
        """Serialize a single :class:`ChatMessage` for the request wire.

        For every message EXCEPT an assistant turn carrying native
        ``tool_calls``, this is byte-for-byte ``msg.model_dump(exclude_none=True)``
        (the pre-BR-008 behavior), apart from the surrogate escape described
        below (BR-024). For an assistant turn carrying
        ``tool_calls`` (only set when native function-calling is on), the
        message is translated into the OpenAI envelope:

            {role:"assistant", content, tool_calls: [
                {id, type:"function",
                 function:{name, arguments: dumps_for_model(args)}}
            ]}

        The ``id`` is sourced PER ENTRY from the entry's own
        :attr:`~fifty_agent_sdk.llm.types.ToolCall.id` (BR-006): the loop
        mints a distinct id per dispatched call so a multi-call assistant
        turn carries N DISTINCT ids, and each subsequent ``role="tool"``
        reply pairs with exactly one entry (a strict OpenAI endpoint returns
        400 otherwise). The fallback
        ``tc.id if tc.id is not None else msg.tool_call_id`` preserves the
        BR-008 single-call wire byte-for-byte: the single-call native path
        sets ``ToolCall(id=None)`` and ``msg.tool_call_id=call_id``, so
        ``tc.id is None`` falls back to ``msg.tool_call_id`` and emits the
        same id BR-008 did. ``arguments`` is emitted as a JSON STRING (not an
        object), per the OpenAI function-calling spec. Since 1.11.0 that
        string keeps non-ASCII text literal rather than as ``\\uXXXX``
        escapes (a value holding a surrogate code point keeps the escaped
        form; :func:`fifty_agent_sdk._model_json.dumps_for_model`, BR-020);
        it decodes to the same value the 1.10.1 string did. BR-020 changed
        only ``arguments``: the ``id`` expression above is untouched.

        Flag-OFF proof: ``ChatMessage.tool_calls`` defaults to ``None`` and is
        only populated on a native turn (which requires
        ``native_tools_enabled=True`` to even reach the provider), so every
        flag-OFF message takes the ``model_dump`` branch — identical to the
        pre-BR-008 form apart from the surrogate escape described next.

        BR-024: three fields carry text the model writes, and each surrogate
        code point (U+D800-U+DFFF) in them is written as its six-character
        ``\\udXXX`` escape (:func:`fifty_agent_sdk._model_json.escape_surrogates`):
        an assistant message's ``content`` (in the envelope and in the
        ``model_dump`` branch), each ``tool_calls[].function.name``, and a
        ``"tool"`` message's ``name``. The rule follows the role, not where
        the text came from: an assistant message the host passes in (history,
        a few-shot example, a turn the Runner stored) is escaped too. User and
        system messages, a ``"tool"`` message's ``content`` (the loop escapes
        the content it builds, BR-022), every other ``name`` and the ids are
        left as they are, and ``arguments`` keeps the form described above.
        The escape is not reversible: the model cannot tell it from the same
        six characters typed. ``escape_surrogates`` returns its argument itself
        when the text holds no surrogate code point, and the ``model_dump``
        branch re-assigns the existing key, so a message without a surrogate
        code point in those fields serialises to the same dict, keys in the
        same order.
        """
        if msg.role == "assistant" and msg.tool_calls:
            tool_calls_envelope = [
                {
                    "id": tc.id if tc.id is not None else msg.tool_call_id,
                    "type": "function",
                    "function": {
                        "name": escape_surrogates(tc.name),
                        "arguments": dumps_for_model(tc.args),
                    },
                }
                for tc in msg.tool_calls
            ]
            return {
                "role": "assistant",
                "content": escape_surrogates(msg.content),
                "tool_calls": tool_calls_envelope,
            }
        dumped = msg.model_dump(exclude_none=True)
        # BR-024: re-assign the existing key, so the key order is unchanged.
        if msg.role == "assistant":
            dumped["content"] = escape_surrogates(msg.content)
        elif msg.role == "tool" and msg.name is not None:
            dumped["name"] = escape_surrogates(msg.name)
        return dumped

    def _max_tokens_key(self, model: str) -> _MaxTokensParam:
        """Resolve the body key for ``max_tokens`` (see ``max_tokens_param``)."""
        if self._max_tokens_param is not None:
            return self._max_tokens_param
        if _MAX_COMPLETION_TOKENS_MODEL_RE.match(model):
            return "max_completion_tokens"
        return "max_tokens"

    def _build_body(self, request: ChatRequest, *, model: str, stream: bool) -> dict[str, Any]:
        """Build the kwargs passed to ``client.chat.completions.create``.

        ``temperature`` is omitted entirely when :attr:`ChatRequest.temperature`
        is ``None`` (the opt-out for providers that reject a non-default
        temperature); at the ``0.0`` default it is sent, except for GPT-6 to
        GPT-19 models (BR-036; :func:`_wire_temperature`).

        :attr:`ChatRequest.max_tokens` is sent under the key chosen by
        :meth:`_max_tokens_key` — ``max_tokens`` unless the client option or
        the model-name rule selects ``max_completion_tokens``.

        :attr:`ChatRequest.reasoning_effort` (FR-002) is omitted when ``None``,
        so the returned dict gains no key. When set, it is placed under
        ``extra_body``, which the ``openai`` SDK merges into the top level of
        the JSON request, so the provider receives a top-level
        ``reasoning_effort``. It is sent for every model name; there is no
        model-name filter.
        """
        body: dict[str, Any] = {
            "model": model,
            "messages": [self._serialize_message(m) for m in request.messages],
            "stream": stream,
        }
        if stream and self._stream_usage:
            body["stream_options"] = {"include_usage": True}
        temperature = _wire_temperature(request, model)
        if temperature is not None:
            body["temperature"] = temperature
        if request.max_tokens is not None:
            body[self._max_tokens_key(model)] = request.max_tokens
        if request.response_format is not None:
            body["response_format"] = request.response_format
        if request.tools is not None:
            body["tools"] = request.tools
            body["tool_choice"] = request.tool_choice or "auto"
        if request.reasoning_effort is not None:
            # FR-002 D5: `extra_body` merges at the top level of the JSON body.
            # FR-002 D3: no model-name gate (unlike BR-018's max_tokens key).
            # That rule TRANSLATES a portable field; a gate here would only
            # FILTER out an explicit consumer instruction on a guess from the
            # model name, which is silent when wrong. Sent whenever set; a
            # provider that rejects it fails loudly with LLMError.
            body["extra_body"] = {"reasoning_effort": request.reasoning_effort}
        return body

    @staticmethod
    def _normalize_finish_reason(raw: str | None) -> FinishReason:
        """Map an upstream ``finish_reason`` to our :data:`FinishReason` union.

        Unknown or absent values map to ``"error"`` so consumers can detect
        provider drift without crashing.
        """
        if raw is None:
            return "error"
        return _FINISH_REASON_MAP.get(raw, "error")

    @classmethod
    def _map_response(
        cls,
        raw: Any,  # noqa: ANN401 - SDK shape is opaque
        *,
        model: str,
        response: httpx2.Response,
    ) -> ChatResponse:
        """Map a non-streaming SDK response into our :class:`ChatResponse`.

        Defensive: if any required field is missing or has the wrong shape,
        raise :class:`LLMError` rather than letting a ``KeyError`` /
        ``AttributeError`` leak.

        When the upstream provider emits structured ``tool_calls`` (OpenAI
        function-calling), each entry is normalized into the SDK's
        :class:`~fifty_agent_sdk.llm.types.ToolCall` (``{name, args: dict}``)
        by parsing the provider's JSON-string ``arguments``. Parse failure of
        ``arguments`` raises :class:`LLMError` (``type="MalformedResponse"``)
        with the offending ``tool_call_id`` and a bounded
        ``arguments_excerpt`` — a provider sending malformed ``arguments`` is
        an unrecoverable envelope error, not model drift. So do
        ``arguments`` nested deeper than 64 levels, which are refused
        before decoding (BR-019; see :meth:`_map_tool_calls`).

        A ``str`` ``raw`` is a provider body that could not be read as a
        JSON object: measured on ``openai`` 2.43.0, the client returns a 200
        body as text when its Content-Type is not JSON and it does not
        decode, and returns a bare JSON string as that string. It raises
        :class:`LLMError` with ``context["type"] == "NonJsonProviderBody"``
        (or ``"ContextLengthExceeded"``) and the body's start in the
        message, instead of ``"MalformedResponse"`` (BR-021).

        A JSON object without ``choices`` but with a truthy ``error`` member
        is an error envelope: it raises :class:`LLMError` with
        ``context["type"] == "ErrorEnvelopeProviderBody"`` (or
        ``"ContextLengthExceeded"``), quoting the response's bytes read as
        UTF-8 with replacement (not ``response.text``, which decodes with
        the Content-Type's ``charset`` and can raise) and classifying the
        whole of that text, as the streamed twin does. Without such a
        member it still raises ``"MalformedResponse"`` (``Provider
        returned no choices.``) without its text. ``choices`` is checked
        first, so an ``error`` member beside a usable choice is ignored. A
        field of the wrong type or value raises ``"MalformedResponse"``:
        with a fixed message naming only the exception class for a
        ``ValueError`` (pydantic ``ValidationError`` included),
        ``OverflowError`` or a ``LookupError`` other than ``IndexError``
        (BR-023), and with ``Malformed provider response: <error>`` for an
        ``AttributeError``, ``IndexError`` or ``TypeError``, as before.

        Args:
            raw: What the ``openai`` client's ``parse()`` returned.
            model: Model identifier for the error context payload.
            response: The HTTP response ``raw`` was decoded from; its bytes
                are read only for an error envelope (BR-023).
        """
        if isinstance(raw, str):
            raise _provider_body_error(
                raw,
                model=model,
                type_="NonJsonProviderBody",
                prefix=_NON_JSON_BODY_PREFIX,
            )
        try:
            choices = raw.choices
            if not choices:
                if getattr(raw, "error", None):
                    # BR-023: a JSON error envelope. A truthy `error` member is
                    # the openai client's own rule for a streamed error event.
                    # Quote and classify the whole body text, as the streamed
                    # twin does (`NonStreamProviderBody`), so a `code`-only
                    # overflow classifies on both. The text is the bytes read
                    # as UTF-8 with replacement, not httpx2's `.text`, which
                    # decodes with the `charset` the Content-Type names and can
                    # raise (BR-023 round 2).
                    raise _provider_body_error(
                        response.content.decode("utf-8", "replace"),
                        model=model,
                        type_="ErrorEnvelopeProviderBody",
                        prefix=_ERROR_ENVELOPE_PREFIX,
                    )
                raise LLMError(
                    "Provider returned no choices.",
                    context={"model": model, "type": "MalformedResponse"},
                )
            choice = choices[0]
            sdk_message = choice.message
            content = sdk_message.content if sdk_message.content is not None else ""
            finish_reason = cls._normalize_finish_reason(choice.finish_reason)
            usage = cls._map_usage(raw.usage)
            raw_calls = getattr(sdk_message, "tool_calls", None)
            if raw_calls and _is_cut(raw_calls[-1].function.arguments, finish_reason):
                raise LLMError(
                    _CUT_TOOL_CALL, context={"model": model, "type": "IncompleteToolCall"}
                )
            tool_calls = cls._map_tool_calls(raw_calls, model=model)
            refusal = getattr(sdk_message, "refusal", None)
            if refusal:
                content += refusal
                finish_reason = _refused(finish_reason)
            # BR-023: built inside the `try`, so a field of the wrong JSON type
            # reaches the arm below instead of escaping complete() raw.
            return ChatResponse(
                message=ChatMessage(role="assistant", content=content, tool_calls=tool_calls),
                usage=usage,
                finish_reason=finish_reason,
            )
        except LLMError:
            raise
        except (AttributeError, IndexError, TypeError) as e:
            raise LLMError(
                f"Malformed provider response: {e}",
                context={"model": model, "type": "MalformedResponse"},
            ) from e
        except (ValueError, OverflowError, LookupError) as e:
            # BR-023 (AC-8): a field of the wrong type or value, such as
            # `content: 5` or a tool call's `name: null` (a pydantic
            # ValidationError, which is a ValueError), a usage count of -1, a
            # usage count `int()` cannot convert ("abc": ValueError; 1e400:
            # OverflowError), or `choices` sent as an object (`choices[0]`
            # raises KeyError; round 2). IndexError, also a LookupError, is
            # taken by the arm above first. The message is fixed: `str(e)` of
            # a ValidationError quotes the provider's value.
            raise LLMError(
                "Malformed provider response: a field has the wrong type or value "
                f"({type(e).__name__}).",
                context={"model": model, "type": "MalformedResponse"},
            ) from e

    @classmethod
    def _map_tool_calls(cls, raw: Any, *, model: str) -> list[ToolCall] | None:  # noqa: ANN401 - SDK shape is opaque
        """Normalize upstream OpenAI ``tool_calls`` into SDK :class:`ToolCall`.

        Each upstream entry has the OpenAI shape
        ``{id, type, function: {name, arguments(JSON string)}}``. The SDK
        :class:`ToolCall` is ``{name, args: dict}`` (no ``id`` — see BR-007
        D7: the loop synthesizes the pairing ``call_id`` for history replay).
        The provider's JSON-string ``arguments`` is parsed into ``args``;
        parse failure raises :class:`LLMError` (``type="MalformedResponse"``).

        Returns ``None`` (not ``[]``) when there are no upstream tool calls so
        ``model_dump(exclude_none=True)`` in :meth:`_build_body` stays clean
        on the request wire for every existing caller.

        Args:
            raw: The upstream ``message.tool_calls`` value, or ``None``.
            model: Model identifier for the error context payload.

        Returns:
            A list of SDK :class:`ToolCall` values, or ``None`` when
            ``raw`` is absent/empty.

        Raises:
            fifty_agent_sdk.errors.LLMError: When an entry's ``arguments``
                is not valid JSON or not a JSON object, or (BR-019) nests
                deeper than :data:`~fifty_agent_sdk._json_depth.
                MAX_TOOL_ARGS_DEPTH` levels. The depth check reads
                brackets before ``json.loads`` runs, so invalid text whose
                brackets open more than 64 levels (``x`` followed by 100
                ``[``, which ``json.loads`` rejects at its first character)
                gets the depth error where earlier releases raised the
                invalid-JSON one. All three are
                ``"MalformedResponse"``; only the depth error carries
                ``context["max_tool_args_depth"]``, and it has no
                ``__cause__``. The first such entry in ``raw`` ends the
                mapping, so no :class:`ToolCall` is returned for any entry.
        """
        if not raw:
            return None
        mapped: list[ToolCall] = []
        for tc in raw:
            function = tc.function
            arguments = function.arguments if function.arguments is not None else ""
            # BR-019: check the nesting of the exact text json.loads would
            # decode, before decoding it. Deeply nested arguments used to
            # decode and then make the next request's re-encode raise a raw
            # RecursionError, or raise it here, past the decoder's own limit
            # (BR-019 evidence, P1).
            # The message is fixed and holds no model text; the excerpt goes
            # in `context`, as in the two arms below. A non-`str` value skips
            # the check and keeps its pre-BR-019 path: an empty or false one
            # becomes `{}` without decoding, and any other makes json.loads
            # raise TypeError, which `_map_response` reports as
            # MalformedResponse.
            if (
                isinstance(arguments, str)
                and arguments
                and json_nesting_exceeds(arguments, MAX_TOOL_ARGS_DEPTH)
            ):
                raise LLMError(
                    f"provider tool_call arguments nest deeper than {MAX_TOOL_ARGS_DEPTH} levels",
                    context={
                        "model": model,
                        "type": "MalformedResponse",
                        "tool_call_id": getattr(tc, "id", None),
                        "arguments_excerpt": arguments[:_MAX_TOOL_CALL_ARG_EXCERPT],
                        "max_tool_args_depth": MAX_TOOL_ARGS_DEPTH,
                    },
                )
            # No RecursionError arm (BR-019): after the check, json.loads sees
            # at most MAX_TOOL_ARGS_DEPTH levels. An arm would also hide the
            # check's removal from part of the regression suite: with the
            # check removed and such an arm added, the four codec-limit loop
            # cases and the past-the-decoder client test passed on CPython
            # 3.11.15 and 3.13.2, where their arguments fail inside
            # json.loads itself; the tests one level past the limit stayed
            # red (BR-019 evidence, mutant M1a). Not measured: a host whose
            # stack is nearly exhausted when this decodes up to 64 levels.
            try:
                args = json.loads(arguments) if arguments else {}
            except ValueError as e:
                # json.loads also raises bare ValueError for interpreter
                # limits such as oversized integers. Provider payloads must
                # remain contained as LLMError without parsing exception text.
                raise LLMError(
                    "provider tool_call arguments is not valid JSON",
                    context={
                        "model": model,
                        "type": "MalformedResponse",
                        "tool_call_id": getattr(tc, "id", None),
                        "arguments_excerpt": arguments[:_MAX_TOOL_CALL_ARG_EXCERPT],
                    },
                ) from e
            if not isinstance(args, dict):
                # The OpenAI spec requires `arguments` to be a JSON object;
                # a non-object (e.g. a bare string or number) is malformed.
                raise LLMError(
                    "provider tool_call arguments is not a JSON object",
                    context={
                        "model": model,
                        "type": "MalformedResponse",
                        "tool_call_id": getattr(tc, "id", None),
                        "arguments_excerpt": arguments[:_MAX_TOOL_CALL_ARG_EXCERPT],
                    },
                )
            mapped.append(ToolCall(name=function.name, args=args))
        return mapped

    @classmethod
    def _map_stream_tool_calls(
        cls, calls: list[_StreamedToolCall], *, model: str
    ) -> list[ToolCall] | None:
        """Map assembled streamed calls with the checks of :meth:`_map_tool_calls` (FR-006)."""
        raw = [
            SimpleNamespace(
                id=call.id,
                function=SimpleNamespace(name=call.name, arguments=call.arguments),
            )
            for call in calls
        ]
        try:
            return cls._map_tool_calls(raw, model=model)
        except ValidationError as e:
            raise LLMError(
                "provider tool_call has no usable name",
                context={"model": model, "type": "MalformedResponse", "phase": "stream"},
            ) from e

    @classmethod
    def _map_chunk(cls, raw: Any, *, model: str) -> ChatResponse:  # noqa: ANN401 - SDK shape is opaque
        """Map a streaming SDK chunk into a delta-carrying :class:`ChatResponse`.

        ``message.content`` is the chunk's delta. ``finish_reason`` is
        ``"in_progress"`` on intermediate chunks (and on header-only chunks
        with no ``choices``) and only resolves to a terminal value
        (``"stop"``/``"length"``/``"tool_calls"``/``"content_filter"``/``"error"``)
        on the chunk whose upstream ``finish_reason`` is non-``None``. This
        lets consumers branch on ``finish_reason`` without misreading an
        intermediate delta as terminal.

        A ``str`` ``raw`` is a stream event whose data is a bare JSON string.
        It raises :class:`LLMError` with ``context["type"] ==
        "NonJsonProviderBody"`` (or ``"ContextLengthExceeded"``),
        ``context["phase"] == "stream"`` and the text in the message,
        instead of ``"MalformedChunk"`` (BR-021).
        """
        if isinstance(raw, str):
            raise _provider_body_error(
                raw,
                model=model,
                type_="NonJsonProviderBody",
                prefix=_NON_JSON_EVENT_PREFIX,
                extra={"phase": "stream"},
            )
        try:
            choices = raw.choices
            if not choices:
                # Some providers emit a header chunk with only usage and no choices.
                usage = cls._map_usage(getattr(raw, "usage", None))
                return ChatResponse(
                    message=ChatMessage(role="assistant", content=""),
                    usage=usage,
                    finish_reason="in_progress",
                )
            choice = choices[0]
            delta = choice.delta
            content = ""
            # Tool calls arrive in fragments, which `stream()` assembles onto
            # the terminal chunk (FR-006).
            if delta is not None and delta.content is not None:
                content = delta.content
            refusal = getattr(delta, "refusal", None)
            if refusal:
                content += refusal
            upstream_finish = choice.finish_reason
            finish_reason: FinishReason
            if upstream_finish is None:
                finish_reason = "in_progress"
            else:
                finish_reason = cls._normalize_finish_reason(upstream_finish)
            usage = cls._map_usage(getattr(raw, "usage", None))
        except (AttributeError, IndexError, TypeError) as e:
            raise LLMError(
                f"Malformed provider stream chunk: {e}",
                context={"model": model, "type": "MalformedChunk"},
            ) from e
        return ChatResponse(
            message=ChatMessage(role="assistant", content=content),
            usage=usage,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _map_usage(raw: Any) -> Usage:  # noqa: ANN401 - SDK shape is opaque
        """Map an SDK usage object into our :class:`Usage`.

        Missing or absent usage data resolves to zeros — providers vary in
        whether they emit usage on streaming chunks.
        """
        if raw is None:
            return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        prompt_tokens = getattr(raw, "prompt_tokens", 0) or 0
        completion_tokens = getattr(raw, "completion_tokens", 0) or 0
        total_tokens = getattr(raw, "total_tokens", 0) or 0
        return Usage(
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            total_tokens=int(total_tokens),
        )


__all__ = ["OpenAICompatibleClient"]
