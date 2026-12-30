"""Redis store under lost connections and concurrent writers (BR-032)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import fakeredis
import pytest
import pytest_asyncio
from redis.asyncio.client import Pipeline
from redis.exceptions import ConnectionError as RedisConnectionError

from fifty_agent_sdk import ChatMessage, RedisStateStore, StateStoreError

_SID = "s1"


def _store(server: fakeredis.FakeServer) -> RedisStateStore:
    store = RedisStateStore("redis://localhost:6379/0")
    store._client = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    return store


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest_asyncio.fixture
async def store(server: fakeredis.FakeServer) -> AsyncIterator[RedisStateStore]:
    store = _store(server)
    yield store
    await store.aclose()


def _user(content: str) -> ChatMessage:
    return ChatMessage(role="user", content=content)


async def _texts(store: RedisStateStore, branch_id: str | None = None) -> list[str]:
    return [m.content for m in await store.get_messages(_SID, branch_id=branch_id)]


async def test_append_is_not_repeated_when_the_exec_reply_is_lost(
    store: RedisStateStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server applied the write; retrying it stored the message twice."""
    await store.append(_SID, _user("first"))
    run = Pipeline._execute_transaction
    executions = 0

    async def applied_then_dropped(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal executions
        executions += 1
        result = await run(self, *args, **kwargs)
        if executions > 1:
            return result
        # redis-py clears the flag only once it has read EXEC's reply.
        self.watching = True
        raise RedisConnectionError("Connection closed by server.")

    monkeypatch.setattr(Pipeline, "_execute_transaction", applied_then_dropped)
    with pytest.raises(StateStoreError) as excinfo:
        await store.append(_SID, _user("once"))
    assert excinfo.value.context["wrapped"] == "ConnectionError"
    monkeypatch.undo()
    assert await _texts(store) == ["first", "once"]


async def test_a_burst_of_appends_on_one_store_all_succeed(store: RedisStateStore) -> None:
    await asyncio.gather(*(store.append(_SID, _user(str(n))) for n in range(20)))
    assert await _texts(store) == [str(n) for n in range(20)]
    assert len(store._session_locks) == 0


async def test_appends_from_several_stores_all_succeed(server: fakeredis.FakeServer) -> None:
    """Separate stores share no lock, so the retry has to resolve the conflicts."""
    stores = [_store(server) for _ in range(4)]
    await asyncio.gather(
        *(s.append(_SID, _user(f"{i}-{n}")) for n in range(5) for i, s in enumerate(stores))
    )
    texts = await _texts(stores[0])
    assert sorted(texts) == sorted(f"{i}-{n}" for i in range(4) for n in range(5))
    for s in stores:
        await s.aclose()


async def test_delete_racing_a_fork_leaves_no_key(
    store: RedisStateStore, server: fakeredis.FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process forks and writes after delete listed the forks."""
    other = _store(server)
    await store.append(_SID, _user("a"))
    hkeys = Pipeline.hkeys
    raced = False

    async def racing_hkeys(self: Any, name: str) -> Any:
        nonlocal raced
        found = await hkeys(self, name)
        if not raced:
            raced = True
            fork = await other.fork(_SID, 1)
            await other.switch_branch(_SID, fork)
            await other.append(_SID, _user("late"))
        return found

    monkeypatch.setattr(Pipeline, "hkeys", racing_hkeys)
    await store.delete(_SID)
    assert raced
    assert await store._client.keys("*") == []
    await other.aclose()


async def test_read_racing_a_switch_sees_the_old_or_the_new_branch(
    store: RedisStateStore, server: fakeredis.FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At every point between two round trips, another process moves the head."""
    other = _store(server)
    await store.append(_SID, _user("a"))
    first = await store.fork(_SID, 1)
    await store.switch_branch(_SID, first)
    await store.append(_SID, _user("one"))
    execute = Pipeline.execute
    in_race = False
    raced = 0

    async def racing_execute(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal in_race, raced
        result = await execute(self, *args, **kwargs)
        if not in_race and raced < 2:
            in_race = True
            raced += 1
            fork = await other.fork(_SID, 1)
            await other.switch_branch(_SID, fork)
            await other.append(_SID, _user(f"new{raced}"))
            in_race = False
        return result

    monkeypatch.setattr(Pipeline, "execute", racing_execute)
    assert await _texts(store) in (["a", "one"], ["a", "new1"], ["a", "new2"])
    assert raced == 2
    await other.aclose()


async def test_a_read_survives_a_head_that_keeps_moving_between_two_forks(
    store: RedisStateStore, server: fakeredis.FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lists asked for once stay in the next attempts, so the read settles."""
    other = _store(server)
    await store.append(_SID, _user("a"))
    forks = [await store.fork(_SID, 1) for _ in range(2)]
    await store.switch_branch(_SID, forks[0])
    execute = Pipeline.execute
    in_race = False
    reads = 0

    async def racing_execute(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal in_race, reads
        result = await execute(self, *args, **kwargs)
        if not in_race:
            in_race = True
            reads += 1
            await other.switch_branch(_SID, forks[reads % 2])
            in_race = False
        return result

    monkeypatch.setattr(Pipeline, "execute", racing_execute)
    assert await _texts(store) == ["a"]
    assert reads == 3
    await other.aclose()


async def test_session_with_a_corrupt_registry_entry_can_be_deleted(
    store: RedisStateStore,
) -> None:
    await store.append(_SID, _user("a"))
    await store._client.hset(store._branches_key(_SID), "bad", "{not json")
    await store.delete(_SID)
    assert await store._client.keys("*") == []
