"""OpenAI Responses API adapter (FR-005).

OpenAI's newer models call tools only through ``/v1/responses`` once they are
allowed to reason: Chat Completions refuses tools with a ``reasoning_effort``
other than ``"none"`` from GPT-5.4 on, and refuses tools altogether for some
GPT-6 models. :class:`OpenAIResponsesClient` speaks that API behind the same
:class:`~fifty_agent_sdk.llm.protocol.LLMClient` protocol, so it drops into
:class:`~fifty_agent_sdk.loop.AgentLoop` unchanged.

Nothing is stored at OpenAI
    Every request sends ``store: false`` and the whole conversation. A
    reasoning model needs its earlier reasoning back when it continues after a
    tool call, so the client asks for it in encrypted form, hands it to the
    loop on :attr:`ChatMessage.provider_items`, and sends it back unchanged on
    the next request. It lasts for one run; stored history holds text only.

Errors
    Failures are :class:`~fifty_agent_sdk.errors.LLMError` with the same
    ``context`` keys and types as
    :class:`~fifty_agent_sdk.llm.openai_compat.OpenAICompatibleClient`,
    ``"ContextLengthExceeded"`` included. ``"ResponseFailed"`` is this
    client's own (OpenAI reported the response as failed; its error code is
    ``context["code"]``). ``"IncompleteToolCall"`` (the response was
    cut off inside a tool call) and ``"IncompleteStream"`` (the stream ended early) are
    also raised by the Chat client.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from operator import itemgetter
from types import SimpleNamespace
from typing import Any

import httpx2
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError
from pydantic import ValidationError

from fifty_agent_sdk._model_json import dumps_for_model, escape_surrogates
from fifty_agent_sdk.errors import LLMError
from fifty_agent_sdk.llm.openai_compat import (
    _CUT_TOOL_CALL,
    _ERROR_ENVELOPE_PREFIX,
    _EVENT_STREAM_MEDIA_TYPE,
    _MAX_COMPLETION_TOKENS_MODEL_RE,
    _MAX_CONTENT_TYPE_LENGTH,
    _NON_JSON_BODY_PREFIX,
    _NON_JSON_EVENT_PREFIX,
    _NON_STREAM_BODY_PREFIX,
    _UNDECODABLE_STREAM_PREFIX,
    OpenAICompatibleClient,
    _classify,
    _close_stream,
    _decode_body,
    _error_text,
    _is_http_response,
    _media_type,
    _OpenAIClient,
    _provider_body_error,
)
from fifty_agent_sdk.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    FinishReason,
    ToolCall,
    Usage,
)

_ENCRYPTED_REASONING = "reasoning.encrypted_content"
_MESSAGE_SEPARATOR = "\n\n"
"""Joins the text of separate output messages, streamed or not."""


class OpenAIResponsesClient(_OpenAIClient):
    """:class:`LLMClient` implementation for OpenAI's Responses API (FR-005).

    Use it for OpenAI's own reasoning models with tools, and
    :class:`~fifty_agent_sdk.llm.openai_compat.OpenAICompatibleClient` for
    other providers. :class:`ChatRequest` means the same on both:
    ``max_tokens`` is sent as ``max_output_tokens`` (it counts reasoning
    tokens too), ``reasoning_effort`` as ``reasoning.effort``,
    ``response_format`` as ``text.format``. The ``0.0`` that ``temperature``
    defaults to is not sent to a reasoning model; a value the caller sets is.

    Close it with :meth:`aclose` or ``async with``.

    Args:
        api_key: API key passed to OpenAI.
        base_url: Override the default OpenAI base URL.
        model: Default model identifier used when a :class:`ChatRequest` does
            not set one.
        timeout: Per-request timeout in seconds. A reasoning model can think
            for longer than the default ``60.0`` before it answers a
            non-streamed request.
        max_retries: SDK-level retry count for transient failures.
        http_client: Optional pre-configured ``httpx2.AsyncClient``. An
            injected client is the caller's to close.
        replay_reasoning: Whether to ask for encrypted reasoning and send it
            back within a run. ``None`` (the default) asks for it when the
            model name is an OpenAI reasoning model's. Pass ``True`` when the
            name does not show it, as with an Azure deployment name, and
            ``False`` for a server that rejects it.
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
        replay_reasoning: bool | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )
        self._replay_reasoning = replay_reasoning

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """Run a single non-streaming response.

        Args:
            request: The chat request.

        Returns:
            The mapped :class:`ChatResponse`.

        Raises:
            fifty_agent_sdk.errors.LLMError: On any provider failure (see the
                module docstring).
            UnicodeEncodeError: As for
                :meth:`OpenAICompatibleClient.complete`: the request could not
                be encoded, and nothing was sent.
        """
        model = self._model_for(request)
        body = self._build_body(request, model=model)
        try:
            raw_response = await self._client.responses.with_raw_response.create(**body)
            raw = _decode_body(raw_response, model=model)
        except APIError as e:
            raise _api_error(e, model=model) from e
        if isinstance(raw, str):
            raise _provider_body_error(
                raw, model=model, type_="NonJsonProviderBody", prefix=_NON_JSON_BODY_PREFIX
            )
        error = getattr(raw, "error", None)
        if error and (isinstance(error, str) or not getattr(raw, "status", None)):
            # An error envelope, not a response OpenAI reports as failed.
            raise _provider_body_error(
                raw_response.content.decode("utf-8", "replace"),
                model=model,
                type_="ErrorEnvelopeProviderBody",
                prefix=_ERROR_ENVELOPE_PREFIX,
            )
        return self._map_response(raw, model=model)

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatResponse]:
        """Stream a response as incremental chunks.

        The last chunk carries the finish reason, the usage and the complete
        ``message.tool_calls``. Text the server announces as commentary is not
        streamed; it comes with the last chunk, after any text that was, unless
        :meth:`complete` would leave it out. Text the server sent no deltas for
        comes there too, but is left out if the numbers on the server's deltas
        do not match its messages either.

        Args:
            request: The chat request.

        Yields:
            :class:`ChatResponse` chunks containing the latest delta.

        Raises:
            fifty_agent_sdk.errors.LLMError: On any provider failure (see the
                module docstring).
        """
        model = self._model_for(request)
        body = self._build_body(request, model=model)
        try:
            stream = await self._client.responses.create(**body, stream=True)
        except APIError as e:
            raise _api_error(e, model=model) from e

        streamed: dict[int, str] = {}
        speaking = 0
        new_message = False
        commentary: set[int] = set()
        held: dict[int, str] = {}
        sent = ""
        items: list[tuple[int, Any]] = []
        try:
            async for event in _events(stream, model=model):
                kind = getattr(event, "type", None)
                if kind == "response.output_item.added":
                    new_message = True
                    commentary.discard(event.output_index)
                    if getattr(event.item, "phase", None) == "commentary":
                        commentary.add(event.output_index)
                elif kind == "response.output_item.done":
                    items.append((event.output_index, event.item))
                elif kind in ("response.output_text.delta", "response.refusal.delta"):
                    if not event.delta:
                        continue
                    sent += event.delta
                    if event.output_index in commentary:
                        before = held.get(event.output_index, "")
                        if before and new_message:
                            before += _MESSAGE_SEPARATOR
                        held[event.output_index] = before + event.delta
                        new_message = False
                        continue
                    text = event.delta
                    if streamed and (new_message or speaking != event.output_index):
                        text = _MESSAGE_SEPARATOR + text
                    speaking = event.output_index
                    new_message = False
                    streamed[event.output_index] = (
                        streamed.get(event.output_index, "") + event.delta
                    )
                    yield _chunk(text)
                elif kind in ("response.completed", "response.incomplete", "response.failed"):
                    if all(isinstance(n, int) for n, _ in items):
                        items.sort(key=itemgetter(0))
                    listed = [item for _, item in items]
                    final = self._map_response(
                        event.response, model=model, items=listed, phase="stream"
                    )
                    rest = _unstreamed(
                        event.response.output or listed, items, streamed, speaking, held, sent
                    )
                    yield final.model_copy(
                        update={"message": final.message.model_copy(update={"content": rest})}
                    )
                    return
                elif kind == "error":
                    raise _failed(event, model=model, phase="stream")
        except LLMError:
            raise
        except APIError as e:
            raise _api_error(e, model=model, phase="stream") from e
        except Exception as e:
            raise LLMError(
                str(e), context={"model": model, "type": type(e).__name__, "phase": "stream"}
            ) from e
        finally:
            await _close_stream(stream)
        raise LLMError(
            "The stream ended before the response was complete.",
            context={"model": model, "type": "IncompleteStream", "phase": "stream"},
        )

    # ------------------------------------------------------------------
    # Request
    # ------------------------------------------------------------------

    def _build_body(self, request: ChatRequest, *, model: str) -> dict[str, Any]:
        """Build the kwargs passed to ``client.responses.create``."""
        reasoning_model = _MAX_COMPLETION_TOKENS_MODEL_RE.match(model) is not None
        body: dict[str, Any] = {
            "model": model,
            "input": _input_items(request.messages),
            "store": False,
        }
        replay = self._replay_reasoning
        if reasoning_model if replay is None else replay:
            body["include"] = [_ENCRYPTED_REASONING]
        if request.temperature is not None and (
            not reasoning_model or "temperature" in request.model_fields_set
        ):
            body["temperature"] = request.temperature
        if request.max_tokens is not None:
            body["max_output_tokens"] = request.max_tokens
        if request.response_format is not None:
            body["text"] = {"format": _text_format(request.response_format)}
        if request.tools is not None:
            body["tools"] = [_tool(tool) for tool in request.tools]
            choice = request.tool_choice or "auto"
            body["tool_choice"] = (
                choice
                if isinstance(choice, str)
                else {"type": "function", "name": choice["function"]["name"]}
            )
        if request.reasoning_effort is not None:
            body["reasoning"] = {"effort": request.reasoning_effort}
        return body

    # ------------------------------------------------------------------
    # Response
    # ------------------------------------------------------------------

    def _map_response(
        self,
        raw: Any,  # noqa: ANN401 - SDK shape is opaque
        *,
        model: str,
        items: Iterable[Any] = (),
        phase: str | None = None,
    ) -> ChatResponse:
        """Map a finished response; ``items`` stand in when it lists no output."""
        status = getattr(raw, "status", None)
        if getattr(raw, "error", None) or status in ("failed", "cancelled"):
            raise _failed(getattr(raw, "error", None), model=model, phase=phase)
        try:
            # No output at all is malformed (`list(None)`); an empty one is not.
            output = list(raw.output or items or raw.output)
            texts, refused = _texts(dict(enumerate(output)), final_only=_drops_commentary(output))
            calls = self._map_calls(output, model=model, phase=phase, cut=status == "incomplete")
            replayed = self._provider_items(output)
            usage = _usage(raw.usage)
            finish: FinishReason = "tool_calls" if calls else "stop"
            if refused:
                finish = "content_filter"
            if status == "incomplete":
                finish = _incomplete_reason(raw)
        except (AttributeError, KeyError, TypeError, ValidationError) as e:
            raise LLMError(
                f"Malformed provider response: {type(e).__name__}",
                context=_context(model, "MalformedResponse", phase),
            ) from e
        return ChatResponse(
            message=ChatMessage(
                role="assistant",
                content=_MESSAGE_SEPARATOR.join(texts.values()),
                tool_calls=calls,
                provider_items=replayed,
            ),
            usage=usage,
            finish_reason=finish,
        )

    @staticmethod
    def _map_calls(
        output: list[Any], *, model: str, phase: str | None, cut: bool
    ) -> list[ToolCall] | None:
        """Map the ``function_call`` items, with the checks of the Chat Completions client."""
        raw = [item for item in output if item.type == "function_call"]
        for item in raw:
            lost = cut and item is raw[-1] and not item.arguments
            if lost or item.status == "incomplete":
                raise LLMError(
                    _CUT_TOOL_CALL,
                    context=_context(model, "IncompleteToolCall", phase),
                )
            if not item.call_id:
                raise LLMError(
                    "The provider sent a tool call without a call_id.",
                    context=_context(model, "MalformedResponse", phase),
                )
        return OpenAICompatibleClient._map_tool_calls(
            [SimpleNamespace(id=item.call_id, function=item) for item in raw], model=model
        )

    def _provider_items(self, output: list[Any]) -> list[dict[str, Any]] | None:
        """The output to send back on the next request, or ``None`` for text and calls alone.

        Reasoning that came without its encrypted form cannot be sent back,
        and the items that followed it are refused without it.
        """
        if self._replay_reasoning is False:
            return None
        items = [
            item.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
            for item in output
        ]
        if any(i["type"] == "reasoning" and not i.get("encrypted_content") for i in items):
            return None
        return items or None


# ----------------------------------------------------------------------
# Request helpers
# ----------------------------------------------------------------------


def _input_items(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    """Translate the conversation into Responses input items."""
    items: list[dict[str, Any]] = []
    # The loop gives calls its own ids. A turn sent back in OpenAI's own form
    # keeps OpenAI's, so the results that follow must name those.
    provider_ids: dict[str, str] = {}
    for msg in messages:
        if msg.role == "tool":
            call_id = msg.tool_call_id or ""
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": provider_ids.get(call_id, call_id),
                    "output": msg.content,
                }
            )
            continue
        if msg.role != "assistant":
            items.append({"role": msg.role, "content": msg.content})
            continue
        calls = msg.tool_calls or []
        ids = [call.id or msg.tool_call_id or "" for call in calls]
        replay = msg.provider_items or []
        sent = [i["call_id"] for i in replay if i["type"] == "function_call"]
        # Reasoning with nothing after it is refused, so it is not sent back.
        if replay and replay[-1]["type"] != "reasoning" and len(sent) == len(calls):
            items.extend(_escaped(replay))
            provider_ids.update(zip(ids, sent, strict=True))
            continue
        if msg.content:
            items.append({"role": "assistant", "content": escape_surrogates(msg.content)})
        items.extend(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": escape_surrogates(call.name),
                "arguments": dumps_for_model(call.args),
            }
            for call, call_id in zip(calls, ids, strict=True)
        )
    return items


def _escaped(value: Any) -> Any:  # noqa: ANN401 - any JSON value
    """Escape surrogate code points in model-written JSON, as BR-024 does for text."""
    if isinstance(value, str):
        return escape_surrogates(value)
    if isinstance(value, list):
        return [_escaped(entry) for entry in value]
    if isinstance(value, dict):
        return {key: _escaped(entry) for key, entry in value.items()}
    return value


def _tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Flatten a function declaration; pass any other tool through.

    The Responses API treats a missing ``strict`` as true and then rejects
    schemas with optional arguments, so it is sent as ``False``.
    """
    if tool.get("type") != "function" or "function" not in tool:
        return tool
    return {"type": "function", "strict": False, **tool["function"]}


def _text_format(response_format: dict[str, Any]) -> dict[str, Any]:
    """Translate a Chat Completions ``response_format`` into ``text.format``."""
    if isinstance(response_format.get("json_schema"), dict):
        return {"type": "json_schema", **response_format["json_schema"]}
    return response_format


# ----------------------------------------------------------------------
# Response helpers
# ----------------------------------------------------------------------


def _texts(output: dict[int, Any], *, final_only: bool) -> tuple[dict[int, str], bool]:
    """The text of each output message by position, and whether the model refused.

    ``final_only`` leaves out what is not marked as a final answer.
    """
    messages = [(n, item) for n, item in output.items() if item.type == "message"]
    if final_only:
        messages = [(n, m) for n, m in messages if getattr(m, "phase", None) == "final_answer"]
    refused = False
    texts: dict[int, str] = {}
    for position, message in messages:
        text = ""
        for part in message.content:
            if part.type == "refusal":
                refused = True
                text += part.refusal
            elif part.type == "output_text":
                text += part.text
        if text:
            texts[position] = text
    return texts, refused


def _drops_commentary(output: list[Any]) -> bool:
    """Whether only the final answer counts: the model marks one and calls no tool."""
    final = any(getattr(item, "phase", None) == "final_answer" for item in output)
    return final and not any(item.type == "function_call" for item in output)


def _unstreamed(
    output: list[Any],
    done: list[tuple[int, Any]],
    streamed: dict[int, str],
    last: int,
    held: dict[int, str],
    sent: str,
) -> str:
    """The text to send with the last chunk, after what was streamed.

    ``sent`` is the text of every delta in the order it came, and ``held`` the
    commentary among it that was not passed on. When the deltas gave all the
    text of ``output``, only that commentary is left. Otherwise it is the end
    of the ``last`` message and every message that was not streamed. A message
    is found by the number its ``done`` event had, or else by its place in
    ``output``; if the streamed text fits neither, it is not known what is
    missing, and only the commentary is sent, or what was held back as such
    but is in fact the final answer.
    """
    final_only = _drops_commentary(output)
    texts, _ = _texts(dict(enumerate(output)), final_only=final_only)
    if not streamed:
        return _MESSAGE_SEPARATOR.join(texts.values())
    unsent = {} if final_only else held
    rest = ""
    if "".join(texts.values()) != ("".join(streamed.values()) if final_only else sent):
        places = [n for n, item in enumerate(output) if item.type == "message"]
        numbers = [n for n, item in done if getattr(item, "type", None) == "message"]
        for numbering in (numbers, places):
            if len(set(numbering)) != len(places) or not held.keys() <= set(numbering):
                continue
            items = dict(zip(numbering, (output[n] for n in places), strict=True))
            whole, _ = _texts(items, final_only=final_only)
            whole |= _texts({n: items[n] for n in streamed if n in items}, final_only=False)[0]
            if all(whole.get(n, "").startswith(t) for n, t in (unsent | streamed).items()):
                rest = whole[last][len(streamed[last]) :]
                unsent = {n: whole[n] for n in items if n in whole and n not in streamed}
                break
        else:
            if final_only:
                unsent = {n: text for n, text in held.items() if text in texts.values()}
    return rest + "".join(_MESSAGE_SEPARATOR + text for text in unsent.values())


def _incomplete_reason(raw: Any) -> FinishReason:  # noqa: ANN401 - SDK shape is opaque
    reason = getattr(getattr(raw, "incomplete_details", None), "reason", None)
    if reason == "max_output_tokens":
        return "length"
    return "content_filter" if reason == "content_filter" else "error"


def _usage(raw: Any) -> Usage:  # noqa: ANN401 - SDK shape is opaque
    if raw is None:
        return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    return Usage(
        prompt_tokens=raw.input_tokens,
        completion_tokens=raw.output_tokens,
        total_tokens=raw.total_tokens,
    )


def _chunk(text: str) -> ChatResponse:
    return ChatResponse(
        message=ChatMessage(role="assistant", content=text),
        usage=_usage(None),
        finish_reason="in_progress",
    )


async def _events(stream: Any, *, model: str) -> AsyncIterator[Any]:  # noqa: ANN401 - SDK shape is opaque
    """Iterate the events, reporting bodies that are not a readable event stream.

    The same cases as the Chat Completions client (BR-021, BR-023).
    """
    response = getattr(stream, "response", None)
    buffered: httpx2.Response | None = None
    media_type = ""
    if _is_http_response(response):
        media_type = _media_type(response.headers.get("content-type"))
        if media_type != _EVENT_STREAM_MEDIA_TYPE:
            await response.aread()
            buffered = response
    count = 0
    events = aiter(stream)
    while True:
        try:
            event = await anext(events)
        except StopAsyncIteration:
            break
        except json.JSONDecodeError as e:
            raise _provider_body_error(
                e.doc,
                model=model,
                type_="NonJsonProviderBody",
                prefix=_NON_JSON_EVENT_PREFIX,
                extra={"phase": "stream"},
            ) from e
        except (ValueError, RecursionError) as e:
            raise LLMError(
                _UNDECODABLE_STREAM_PREFIX + str(e),
                context={
                    "model": model,
                    "type": "UndecodableProviderBody",
                    "decode_error": type(e).__name__,
                    "phase": "stream",
                },
            ) from e
        count += 1
        yield event
    if buffered is not None and count == 0:
        raise _provider_body_error(
            buffered.text,
            model=model,
            type_="NonStreamProviderBody",
            prefix=_NON_STREAM_BODY_PREFIX,
            extra={"phase": "stream", "content_type": media_type[:_MAX_CONTENT_TYPE_LENGTH]},
        )


def _api_error(error: APIError, *, model: str, phase: str | None = None) -> LLMError:
    """Translate an ``openai`` exception, with the context the other client gives it."""
    message, full_text = _error_text(error)
    context: dict[str, Any] = {"model": model, "type": type(error).__name__}
    if phase is not None:
        context["phase"] = phase
    if not isinstance(error, (APITimeoutError, APIConnectionError, RateLimitError)):
        context = _classify(context, full_text, getattr(error, "code", None))
    return LLMError(message, context=context)


def _context(model: str, type_: str, phase: str | None) -> dict[str, Any]:
    """Error context, with ``phase`` only for a streamed response."""
    return {"model": model, "type": type_, **({"phase": phase} if phase else {})}


def _failed(error: Any, *, model: str, phase: str | None = None) -> LLMError:  # noqa: ANN401 - SDK shape is opaque
    """The error for a response OpenAI itself reports as failed."""
    code = getattr(error, "code", None)
    message = getattr(error, "message", None) or "The response failed without an error message."
    context: dict[str, Any] = {"model": model, "type": "ResponseFailed", "code": code}
    if phase is not None:
        context["phase"] = phase
    return LLMError(str(message), context=_classify(context, str(message), code))


__all__ = ["OpenAIResponsesClient"]
