"""Transport abstraction for the MCP client wrapper.

The MCP protocol/wire is owned by the official :mod:`mcp` Python SDK. This
module isolates *how a connection is established* behind a small
:class:`Transport` protocol so the
:class:`fifty_agent_sdk.mcp.client.MCPClient` is transport-agnostic.

Streamable HTTP today, stdio later
    :class:`StreamableHttpTransport` is the only concrete transport shipped
    today. It builds the auth/timeout-configured :class:`httpx2.AsyncClient`,
    opens :func:`mcp.client.streamable_http.streamable_http_client`, and
    yields a connected :class:`mcp.Client`. A future ``StdioTransport`` would
    implement the SAME :meth:`Transport.connect` contract, and nothing above
    this module (notably
    :class:`fifty_agent_sdk.tools.mcp_provider.MCPProvider`) changes.

The auth/header/timeout seam
    The supported seam is the :class:`httpx2.AsyncClient` passed as
    ``http_client=`` to :func:`streamable_http_client`. Auth headers,
    timeouts, and the user-agent live on the client built here.

Two protocol eras (MG-001)
    Servers on protocol 2026-07-28 or later need no session: a call is one
    HTTP request. Older servers need the ``initialize`` handshake and end with
    a ``DELETE``. :class:`Exchange` remembers which one answered, so only the
    first connection (and every :meth:`MCPClient.discover
    <fifty_agent_sdk.mcp.client.MCPClient.discover>`) spends a request on
    finding out.

Lifecycle
    :meth:`Transport.connect` is an async context manager yielding a connected
    client. Exiting it unwinds the connection. An *externally-provided*
    ``httpx2`` client is NEVER closed here; one built here is closed on exit.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Final, Protocol, runtime_checkable

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import DiscoverResult, Implementation


@runtime_checkable
class Transport(Protocol):
    """A source of connected :class:`mcp.Client` objects.

    A transport encapsulates connection establishment (HTTP, stdio, …) and
    protocol negotiation. :class:`fifty_agent_sdk.mcp.client.MCPClient` opens
    one connection per ``discover``/``invoke`` call, so :meth:`connect` is
    entered and exited around each operation.
    """

    def connect(self) -> AbstractAsyncContextManager[Client]:  # pragma: no cover
        """Return an async context manager yielding a connected client.

        Implementations decorate the method body with
        :func:`contextlib.asynccontextmanager`; that decoration produces an
        object satisfying :class:`contextlib.AbstractAsyncContextManager`,
        which is what callers ``async with``.
        """
        ...


@dataclass
class ServerEra:
    """How a server negotiated, kept by one :class:`MCPClient` between calls.

    Attributes:
        known: ``False`` until a connection has succeeded, and again after a
            failed call, so the next one negotiates afresh.
        discover: The server's answer when it speaks protocol 2026-07-28 or
            later; ``None`` for one that needs the ``initialize`` handshake.
        version: The negotiated version belonging to ``discover``.
    """

    known: bool = False
    discover: DiscoverResult | None = None
    version: str | None = None

    def forget(self) -> None:
        """Negotiate again on the next connection."""
        self.known, self.discover, self.version = False, None, None


@dataclass
class Exchange:
    """State one ``discover``/``invoke`` call shares with its transport.

    Attributes:
        era: What earlier calls learned about the server.
        failed_status: HTTP status that answered the last MCP request, when it
            was 400 or higher; ``None`` while no answer has come. ``mcp``
            2.x turns such a response into a protocol error that does not carry
            the status.
    """

    era: ServerEra = field(default_factory=ServerEra)
    failed_status: int | None = None


_exchange: ContextVar[Exchange | None] = ContextVar("fifty_agent_sdk_mcp_exchange", default=None)


def _is_mcp_request(request: httpx2.Request) -> bool:
    """Whether an HTTP request carries an MCP request, which gets an answer.

    A notification does not. ``mcp`` sends one after a timeout, and a server
    that rejects it must not give the timed-out call a status.
    """
    if request.method != "POST":
        return False
    try:
        message = json.loads(request.content)
    except (ValueError, httpx2.RequestNotRead):
        return False
    return isinstance(message, dict) and "id" in message and "method" in message


async def _clear_status(request: httpx2.Request) -> None:
    """``httpx2`` request hook: a new MCP request has no status yet.

    Without it, one that is never answered would report the status of the
    one before it, such as the 400 an older server gives the probe.
    """
    exchange = _exchange.get()
    if exchange is not None and _is_mcp_request(request):
        exchange.failed_status = None


async def _record_status(response: httpx2.Response) -> None:
    """``httpx2`` response hook: note a failed MCP request on its call.

    The call is found through a context variable, which the tasks ``mcp``
    starts inherit, so calls sharing one injected client stay apart.
    """
    exchange = _exchange.get()
    if exchange is not None and _is_mcp_request(response.request):
        exchange.failed_status = response.status_code if response.status_code >= 400 else None


_CLIENT_VERSION: Final = "1.0.0"


class StreamableHttpTransport:
    """Streamable HTTP transport over the official :mod:`mcp` SDK.

    Builds the auth/timeout/user-agent-configured :class:`httpx2.AsyncClient`
    (the supported seam — see module docstring) and yields a connected
    :class:`mcp.Client`.

    Args:
        base_url: Full URL of the MCP server's Streamable HTTP endpoint.
        read_timeout_seconds: Read timeout of each MCP request and the read
            slot of the HTTP timeout.
        connect_timeout_seconds: TCP connect timeout for the HTTP client.
        user_agent: ``User-Agent`` header set on the owned HTTP client. When
            an external ``http_client`` is provided, its own headers win and
            this value is ignored (config-shape stability; see
            :class:`fifty_agent_sdk.mcp.client.MCPClientConfig`).
        connect_retries: Number of TCP connect retries for the owned HTTP
            transport. When an external ``http_client`` is provided this is a
            documented no-op (the external client's transport governs).
        headers: Resolved auth/header mapping merged onto the HTTP client.
            Resolved fresh per-call by the client so callable auth keeps
            rotating; never logged, never captured into error context.
        http_client: An externally-provided client. When set, it is used
            verbatim (its headers/transport/timeout win) and is NOT closed by
            this transport.
        exchange: State shared with the calling :class:`MCPClient`; ``None``
            negotiates from scratch.
    """

    def __init__(
        self,
        *,
        base_url: str,
        read_timeout_seconds: float,
        connect_timeout_seconds: float,
        user_agent: str,
        connect_retries: int,
        headers: Mapping[str, str],
        http_client: httpx2.AsyncClient | None,
        exchange: Exchange | None = None,
    ) -> None:
        self._base_url = base_url
        self._read_timeout_seconds = read_timeout_seconds
        self._connect_timeout_seconds = connect_timeout_seconds
        self._user_agent = user_agent
        self._connect_retries = connect_retries
        self._headers = dict(headers)
        self._http_client = http_client
        self._exchange = exchange if exchange is not None else Exchange()

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[Client]:
        """Open a connected client for a single operation.

        Builds (or reuses the injected) HTTP client, negotiates with the
        server unless its era is already known, and yields the
        :class:`mcp.Client`. The connection and any internally-built HTTP
        client are unwound on exit; an injected client is left open.
        """
        http = self._http_client
        owns_client = http is None
        if http is None:
            http = httpx2.AsyncClient(
                timeout=httpx2.Timeout(
                    connect=self._connect_timeout_seconds,
                    read=self._read_timeout_seconds,
                    write=self._read_timeout_seconds,
                    pool=self._read_timeout_seconds,
                ),
                transport=httpx2.AsyncHTTPTransport(retries=self._connect_retries),
                headers={"User-Agent": self._user_agent, **self._headers},
            )
        else:
            # Externally-provided client: merge the per-call auth headers IN
            # PLACE on the injected client's default-header set. This DOES
            # mutate the caller's client — intentionally: per-call resolution
            # (callable auth) rotates tokens, so each call must overwrite the
            # client's auth header with the freshly-resolved value. Callers
            # injecting a client therefore share its header state with this
            # transport; an MCPClient that owns its client (the common path)
            # builds a fresh client per call and is unaffected.
            for key, value in self._headers.items():
                http.headers[key] = value
        hooks = http.event_hooks
        if _record_status not in hooks["response"]:
            http.event_hooks = {
                "request": [*hooks["request"], _clear_status],
                "response": [*hooks["response"], _record_status],
            }

        era = self._exchange.era
        mode = (era.version or "legacy") if era.known else "auto"
        client = Client(
            streamable_http_client(self._base_url, http_client=http),
            mode=mode,
            prior_discover=era.discover,
            read_timeout_seconds=self._read_timeout_seconds,
            client_info=Implementation(name=self._user_agent, version=_CLIENT_VERSION),
            # MG-001: checking a result against the tool's output schema costs
            # a `tools/list` per call here, because every call connects anew.
            validate_tool_results=False,
            cache=None,
        )
        token = _exchange.set(self._exchange)
        try:
            async with client:
                discovered = client.session.discover_result
                era.discover = discovered
                era.version = client.protocol_version if discovered is not None else None
                era.known = True
                yield client
        finally:
            _exchange.reset(token)
            if owns_client:
                await http.aclose()


__all__ = [
    "StreamableHttpTransport",
    "Transport",
]
