"""SQL store and audit sink: connection failures and UTC timestamps (BR-035)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import StaticPool

from fifty_agent_sdk import ChatMessage, SqlAuditSink, SqlStateStore, StateStoreError
from fifty_agent_sdk.audit import AuditEvent, audit_metadata
from fifty_agent_sdk.state.sql import sql_metadata

_SID = "s1"


@pytest_asyncio.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(sql_metadata.create_all)
        await conn.run_sync(audit_metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
def refused_engine() -> AsyncEngine:
    """An engine whose driver fails to connect with a bare ``OSError``."""

    async def refuse() -> object:
        raise ConnectionRefusedError(61, "Connection refused")

    return create_async_engine("sqlite+aiosqlite://", async_creator=refuse)


_OPERATIONS: dict[str, Callable[[SqlStateStore], Awaitable[object]]] = {
    "get_messages": lambda s: s.get_messages(_SID),
    "append": lambda s: s.append(_SID, ChatMessage(role="user", content="x")),
    "delete": lambda s: s.delete(_SID),
    "fork": lambda s: s.fork(_SID, 0),
    "list_branches": lambda s: s.list_branches(_SID),
    "switch_branch": lambda s: s.switch_branch(_SID, "trunk"),
    "truncate_after": lambda s: s.truncate_after(_SID, 0),
}


def _event(when: datetime) -> AuditEvent:
    return AuditEvent(session_id=_SID, event_type="tool_invocation", timestamp=when, payload={})


@pytest.mark.parametrize("operation", _OPERATIONS)
async def test_refused_connection_is_a_state_store_error(
    refused_engine: AsyncEngine, operation: str
) -> None:
    with pytest.raises(StateStoreError) as excinfo:
        await _OPERATIONS[operation](SqlStateStore(refused_engine))
    assert excinfo.value.context["wrapped"] == "ConnectionRefusedError"
    assert excinfo.value.context["operation"] == operation


async def test_refused_connection_is_wrapped_by_the_audit_sink(
    refused_engine: AsyncEngine,
) -> None:
    with pytest.raises(StateStoreError) as excinfo:
        await SqlAuditSink(refused_engine).record(_event(datetime.now(UTC)))
    assert excinfo.value.context["wrapped"] == "ConnectionRefusedError"


async def test_branches_have_utc_times_and_creation_order(engine: AsyncEngine) -> None:
    store = SqlStateStore(engine)
    await store.append(_SID, ChatMessage(role="user", content="a"))
    forks = [await store.fork(_SID, 1) for _ in range(6)]
    branches = await store.list_branches(_SID)
    assert [b.branch_id for b in branches] == ["trunk", *forks]
    now = datetime.now(UTC)
    for branch in branches:
        assert branch.created_at.utcoffset() == timedelta(0)
        assert abs(now - branch.created_at) < timedelta(minutes=1)


async def test_audit_timestamp_keeps_its_instant(engine: AsyncEngine) -> None:
    when = datetime(2026, 12, 30, 1, 30, tzinfo=timezone(timedelta(hours=3)))
    await SqlAuditSink(engine).record(_event(when))
    async with engine.connect() as conn:
        stored = (await conn.execute(text("SELECT timestamp FROM agent_audit_log"))).scalar_one()
    assert stored.startswith("2026-12-29 22:30:00")
