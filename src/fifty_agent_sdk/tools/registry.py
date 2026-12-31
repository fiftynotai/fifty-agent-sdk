"""The :class:`Registry` — the loop's only view into the tool universe.

The Registry knows nothing about how a :class:`Tool` came to exist —
in-proc, MCP, RPC, dynamic stubs are all the same to it. Its responsibilities
are exactly three:

1. Name lookup (:meth:`Registry.get`).
2. Timeout enforcement (:meth:`Registry.invoke` runs the call under
   :func:`asyncio.timeout`).
3. Exception classification: not-found and that timeout escape as exceptions;
   ordinary tool exceptions, a ``TimeoutError`` of the tool's own included,
   become :class:`ToolResult` with ``is_error=True``;
   :class:`BaseException` and :class:`AgentSdkError` propagate untouched.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from fifty_agent_sdk._model_json import escape_for_log
from fifty_agent_sdk.errors import AgentSdkError, ToolNotFound, ToolTimeout
from fifty_agent_sdk.tools.protocol import Tool, ToolResult

_log = structlog.get_logger(__name__)


class Registry:
    """In-memory dispatch table from tool name to :class:`Tool`.

    The registry is intentionally narrow. It does not own tool lifecycles,
    does not enforce schemas at invocation time (the tool implementation
    does), and does not introspect arguments. Its job is to be the boundary
    the ReACT loop talks to so that no other layer needs to think about how
    a tool was constructed.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a :class:`Tool` instance.

        Subsequent registrations with the same ``tool.name`` overwrite the
        previous entry (last write wins). This is deliberate: tests, fixtures,
        and providers commonly re-register tools when reconfiguring. A
        ``structlog`` WARNING ``tool overwritten``, with the name under
        ``tool_name`` and its control characters and surrogate code points
        escaped, is emitted on overwrite so unintended collisions in
        production are still visible. (The key is not ``name``, which
        stdlib's ``LogRecord`` reserves; BR-026. The escape is BR-028's: an
        MCP server's tool name reaches this line when
        :class:`~fifty_agent_sdk.tools.mcp_provider.MCPProvider` registers
        it again; a name that is not a ``str`` is logged as it is.) The
        escape cannot be told apart from the same six characters typed
        (:func:`fifty_agent_sdk._model_json.escape_for_log`).

        Args:
            tool: An object satisfying the :class:`Tool` protocol.

        Raises:
            TypeError: If ``tool`` does not satisfy the :class:`Tool`
                protocol at runtime. The ``runtime_checkable`` Protocol's
                ``isinstance`` check verifies that ``name``, ``description``,
                ``schema``, and an ``invoke`` attribute are all present.
        """
        if not isinstance(tool, Tool):
            raise TypeError(f"register() requires a Tool; got {type(tool).__name__}")
        if tool.name in self._tools:
            # BR-028: the `Tool` isinstance check tests that `name` is present, not its
            # type, so guard the escape (it would raise AttributeError on a non-str
            # name, which this line used to log as it was).
            logged = escape_for_log(tool.name) if isinstance(tool.name, str) else tool.name
            _log.warning("tool overwritten", tool_name=logged)
        self._tools[tool.name] = tool

    def list(self) -> list[Tool]:
        """Return a snapshot of currently registered tools.

        The returned list is freshly constructed on each call; mutating it
        does not affect the registry. Order is insertion order (Python dicts
        preserve insertion order since 3.7).
        """
        return list(self._tools.values())

    def get(self, name: str) -> Tool:
        """Look up a tool by name.

        Args:
            name: The tool name to resolve.

        Returns:
            The registered :class:`Tool`.

        Raises:
            ToolNotFound: When ``name`` is not registered. ``context``
                contains ``name`` and ``available`` (the list of currently
                registered names) so callers can produce useful error
                messages.
        """
        try:
            return self._tools[name]
        except KeyError as e:
            raise ToolNotFound(
                f"Tool '{name}' is not registered",
                context={"name": name, "available": list(self._tools)},
            ) from e

    async def invoke(
        self,
        name: str,
        args: dict[str, Any],
        *,
        timeout: float | None,
    ) -> ToolResult:
        """Dispatch to a tool with timeout enforcement and exception classification.

        Failure handling is split deliberately into three classes:

        - **Unknown name** -> :class:`ToolNotFound` raises. This is a caller
          bug (the LLM hallucinated a tool, the registry was wired wrong); it
          should never be swallowed.
        - **Timeout** -> :class:`ToolTimeout` raises when ``timeout`` ran out.
          The loop in BR-006 will catch this and decide whether to retry or
          abort. A ``TimeoutError`` raised inside the tool before that is a
          tool failure like any other (BR-037).
        - **Tool raises Exception** -> a :class:`ToolResult` with
          ``is_error=True`` is returned. The LLM sees the failure as data and
          can choose to retry with different args or pick a different tool.
        - **SDK errors, ``CancelledError``, ``KeyboardInterrupt``,
          ``SystemExit``** -> propagate untouched. SDK errors are typed
          contracts and shouldn't be silently downgraded; the others are
          process-fatal / cancellation signals that must not be swallowed.

        Args:
            name: Name of the tool to invoke.
            args: Argument dict forwarded to ``tool.invoke``.
            timeout: Maximum number of seconds to wait. Pass ``None`` to
                disable timeout enforcement.

        Returns:
            The :class:`ToolResult` produced by the tool, or a synthesized
            :class:`ToolResult` with ``is_error=True`` if the tool body
            raised a plain :class:`Exception`.

        Raises:
            ToolNotFound: If ``name`` is not registered.
            ToolTimeout: If the tool's invocation exceeds ``timeout`` seconds.
            fifty_agent_sdk.errors.AgentSdkError: If the tool raises any SDK error.
            asyncio.CancelledError: If the surrounding task is cancelled.
            KeyboardInterrupt, SystemExit: Never swallowed.
        """
        tool = self.get(name)  # raises ToolNotFound
        coro = tool.invoke(args)
        limit: asyncio.Timeout | None = None
        try:
            if timeout is None:
                return await coro
            # asyncio.timeout() runs `coro` inline in the *current* task,
            # unlike asyncio.wait_for() which drives it in a child task. The
            # distinction is load-bearing for process-fatal BaseExceptions:
            # on Python <=3.11 a KeyboardInterrupt/SystemExit raised inside a
            # child task is re-raised straight out of the event loop
            # (Task.__step -> Handle._run), bypassing this frame's `except`
            # and any caller's handler, so it cannot be classified here.
            # Running inline keeps propagation identical across 3.11-3.13. (BR-002)
            async with asyncio.timeout(timeout) as limit:
                return await coro
        except TimeoutError as e:
            # asyncio.timeout raises builtins.TimeoutError on expiry
            # (asyncio.TimeoutError is aliased to it in Python 3.11+). So do a
            # tool's own `asyncio.timeout`, a socket and many clients; only
            # `expired()` tells them apart (BR-037).
            if limit is None or not limit.expired():
                reason = str(e) or "a time limit inside the tool ran out"
                return ToolResult(output=None, is_error=True, error=f"{type(e).__name__}: {reason}")
            raise ToolTimeout(
                f"Tool '{name}' exceeded timeout of {timeout}s",
                context={"name": name, "timeout": timeout},
            ) from e
        except (AgentSdkError, asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            # SDK errors are typed contracts and shouldn't be downgraded.
            # CancelledError / KeyboardInterrupt / SystemExit must not be
            # swallowed (cancellation and process-fatal signals).
            raise
        except Exception as e:
            return ToolResult(
                output=None,
                is_error=True,
                error=f"{type(e).__name__}: {e}",
            )


__all__ = ["Registry"]
