"""How many requests a call costs, on both protocol eras (MG-001).

The 2026-era server is the official ``MCPServer`` over ASGI. The older one is
a hand-written handler, because ``mcp`` 2.x has no handshake-only server.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest
from mcp.server.mcpserver import MCPServer

from fifty_agent_sdk.errors import MCPError
from fifty_agent_sdk.mcp import MCPClient, MCPClientConfig
from fifty_agent_sdk.mcp.transport import _is_mcp_request

URL = "http://127.0.0.1:8000/mcp"


def _method(request: httpx2.Request) -> str:
    if request.method != "POST":
        return request.method
    return str(json.loads(request.content)["method"])


def _config() -> MCPClientConfig:
    return MCPClientConfig(base_url=URL, read_timeout_seconds=5.0)


@asynccontextmanager
async def _modern_server() -> AsyncIterator[tuple[MCPClient, list[str]]]:
    server = MCPServer("modern")

    @server.tool()
    def add(a: int, b: int) -> int:
        return a + b

    app = server.streamable_http_app()
    seen: list[str] = []

    async def record(request: httpx2.Request) -> None:
        seen.append(_method(request))

    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), event_hooks={"request": [record]}
        ) as http,
    ):
        yield MCPClient(_config(), client=http), seen


class _OldServer:
    """A stateful server on protocol 2025-06-18 that has never heard of discover."""

    def __init__(self) -> None:
        self.seen: list[str] = []
        self.call: Callable[[Any], httpx2.Response] = lambda request_id: self._result(
            request_id, {"content": [{"type": "text", "text": "ok"}]}
        )

    @staticmethod
    def _result(request_id: Any, result: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={"jsonrpc": "2.0", "id": request_id, "result": result},
            headers={"mcp-session-id": "s1"},
        )

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        method = _method(request)
        self.seen.append(method)
        if method == "GET":
            return httpx2.Response(405)
        if method == "DELETE":
            return httpx2.Response(200)
        if method == "notifications/initialized":
            return httpx2.Response(202)
        request_id = json.loads(request.content)["id"]
        if method == "initialize":
            return self._result(
                request_id,
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "old", "version": "1"},
                },
            )
        if "mcp-session-id" not in request.headers:
            return httpx2.Response(400, text="Missing session ID")
        if method == "tools/list":
            tool = {"name": "t", "inputSchema": {"type": "object"}}
            return self._result(request_id, {"tools": [tool]})
        return self.call(request_id)

    def client(self) -> MCPClient:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))
        return MCPClient(_config(), client=http)


async def test_a_call_is_one_request_once_a_modern_server_is_known() -> None:
    async with _modern_server() as (client, seen):
        assert [tool.name for tool in await client.discover()] == ["add"]
        assert seen == ["server/discover", "tools/list"]
        seen.clear()
        assert await client.invoke("add", {"a": 1, "b": 2}) == {"result": 3}
        assert await client.invoke("add", {"a": 2, "b": 2}) == {"result": 4}
        assert seen == ["tools/call", "tools/call"]


async def test_first_call_negotiates_when_nothing_was_discovered() -> None:
    async with _modern_server() as (client, seen):
        await client.invoke("add", {"a": 1, "b": 2})
        assert seen == ["server/discover", "tools/call"]


async def test_an_old_server_is_probed_once_and_lists_no_tools_per_call() -> None:
    server = _OldServer()
    client = server.client()
    assert [tool.name for tool in await client.discover()] == ["t"]
    assert server.seen[:2] == ["server/discover", "initialize"]
    server.seen.clear()
    assert await client.invoke("t", {}) == [
        {"type": "text", "text": "ok", "annotations": None, "meta": None}
    ]
    # GET is a stream opened alongside, so its place in the order varies.
    assert sorted(server.seen) == sorted(
        ["initialize", "notifications/initialized", "GET", "tools/call", "DELETE"]
    )


async def test_a_failed_call_negotiates_again() -> None:
    server = _OldServer()
    client = server.client()
    await client.discover()
    server.call = lambda _id: httpx2.Response(503, text="down")
    server.seen.clear()
    with pytest.raises(MCPError) as exc:
        await client.invoke("t", {})
    assert exc.value.context["status_code"] == 503
    assert exc.value.context["wrapped"] == "HTTPStatusError"
    # Never sent twice: the tool may have run.
    assert server.seen.count("tools/call") == 1
    server.seen.clear()
    with pytest.raises(MCPError):
        await client.invoke("t", {})
    assert server.seen[0] == "server/discover"


async def test_a_json_rpc_error_keeps_its_code_and_adds_the_status() -> None:
    server = _OldServer()
    server.call = lambda request_id: httpx2.Response(
        400,
        json={"jsonrpc": "2.0", "id": request_id, "error": {"code": -32602, "message": "bad"}},
    )
    with pytest.raises(MCPError) as exc:
        await server.client().invoke("t", {})
    assert exc.value.message == "bad"
    assert exc.value.context["error_code"] == -32602
    assert exc.value.context["status_code"] == 400


async def test_the_probe_status_is_not_blamed_for_a_later_error() -> None:
    server = _OldServer()  # answers the probe with 400
    server.call = lambda request_id: httpx2.Response(
        200,
        json={"jsonrpc": "2.0", "id": request_id, "error": {"code": -32000, "message": "no"}},
    )
    with pytest.raises(MCPError) as exc:
        await server.client().invoke("t", {})
    assert "status_code" not in exc.value.context


@pytest.mark.parametrize("hangs", ["initialize", "tools/call"])
async def test_a_timeout_reports_no_status_of_another_message(hangs: str) -> None:
    """The probe before it gets a 400, and so does the cancel notice after it."""
    server = _OldServer()

    async def handle(request: httpx2.Request) -> httpx2.Response:
        if _method(request) == hangs:
            await asyncio.sleep(60)
        if _method(request) == "notifications/cancelled":
            return httpx2.Response(400, text="no")
        return server.handle(request)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    config = MCPClientConfig(base_url=URL, read_timeout_seconds=0.2)
    with pytest.raises(MCPError) as exc:
        await MCPClient(config, client=http).invoke("t", {})
    assert "status_code" not in exc.value.context


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"id": 1, "method": "tools/call"}, True),
        ({"method": "notifications/cancelled"}, False),
        ({"id": 1, "result": {}}, False),
    ],
    ids=["request", "notification", "reply-to-the-server"],
)
def test_only_a_request_gets_a_status(message: dict[str, Any], expected: bool) -> None:
    assert _is_mcp_request(httpx2.Request("POST", URL, json=message)) is expected


async def test_content_blocks_keep_the_wire_key_names() -> None:
    server = _OldServer()
    blocks = [
        {"type": "image", "data": "aa", "mimeType": "image/png", "_meta": {"k": 1}},
        {"type": "resource", "resource": {"uri": "file:///a", "text": "x", "_meta": {"z": 2}}},
    ]
    server.call = lambda request_id: server._result(request_id, {"content": blocks})
    image, resource = await server.client().invoke("t", {})
    assert image["mimeType"] == "image/png"
    assert image["meta"] == {"k": 1}
    assert resource["resource"]["meta"] == {"z": 2}
    assert "mime_type" not in image


async def test_a_malformed_result_is_an_mcp_error() -> None:
    server = _OldServer()
    server.call = lambda request_id: server._result(request_id, {"content": "not a list"})
    with pytest.raises(MCPError):
        await server.client().invoke("t", {})


def test_an_httpx_client_is_refused_by_name() -> None:
    httpx = pytest.importorskip("httpx")
    with pytest.raises(TypeError, match="httpx2.AsyncClient"):
        MCPClient(_config(), client=httpx.AsyncClient())
