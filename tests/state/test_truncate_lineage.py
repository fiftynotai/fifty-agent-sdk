"""Truncating a branch that has forks, on every store (BR-031)."""

from __future__ import annotations

import os
import random
from collections.abc import AsyncIterator

import fakeredis
import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool

from fifty_agent_sdk import (
    ChatMessage,
    MemoryStateStore,
    RedisStateStore,
    SqlStateStore,
    StateStore,
    sql_metadata,
)
from fifty_agent_sdk.state.sql import AgentBranch

_SID = "s1"


@pytest_asyncio.fixture(params=["memory", "sql", "postgres", "redis"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[StateStore]:
    if request.param == "memory":
        yield MemoryStateStore()
    elif request.param == "sql":
        engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
        async with engine.begin() as conn:
            await conn.run_sync(sql_metadata.create_all)
        yield SqlStateStore(engine)
        await engine.dispose()
    elif request.param == "postgres":
        url = os.environ.get("POSTGRES_TEST_URL")
        if url is None:
            pytest.skip("POSTGRES_TEST_URL is not set")
        engine = create_async_engine(url)
        async with engine.begin() as conn:
            await conn.run_sync(sql_metadata.drop_all)
            await conn.run_sync(sql_metadata.create_all)
        yield SqlStateStore(engine)
        await engine.dispose()
    else:
        redis = RedisStateStore("redis://localhost:6379/0")
        redis._client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        yield redis
        await redis.aclose()


async def _add(store: StateStore, *contents: str) -> None:
    for content in contents:
        await store.append(_SID, ChatMessage(role="user", content=content))


async def _read(store: StateStore, branch_id: str) -> list[str]:
    return [m.content for m in await store.get_messages(_SID, branch_id=branch_id)]


async def _head(store: StateStore, branch_id: str) -> int:
    return next(
        b.head_sequence for b in await store.list_branches(_SID) if b.branch_id == branch_id
    )


async def _forked(store: StateStore) -> str:
    """Trunk ``a b c`` with a fork at 3 holding ``B1 B2``; the fork is active."""
    await _add(store, "a", "b", "c")
    fork = await store.fork(_SID, 3)
    await store.switch_branch(_SID, fork)
    await _add(store, "B1", "B2")
    return fork


async def test_truncating_a_fork_at_its_head_changes_nothing(store: StateStore) -> None:
    fork = await _forked(store)
    await store.truncate_after(_SID, 1, branch_id="trunk")
    assert await _read(store, fork) == ["a", "B1", "B2"]
    await store.truncate_after(_SID, await _head(store, fork), branch_id=fork)
    assert await _read(store, fork) == ["a", "B1", "B2"]
    await store.truncate_after(_SID, 2, branch_id=fork)
    assert await _read(store, fork) == ["a", "B1"]


async def test_later_trunk_messages_stay_out_of_a_fork(store: StateStore) -> None:
    fork = await _forked(store)
    await store.truncate_after(_SID, 1, branch_id="trunk")
    await store.switch_branch(_SID, "trunk")
    await _add(store, "X", "Y")
    assert await _read(store, "trunk") == ["a", "X", "Y"]
    assert await _read(store, fork) == ["a", "B1", "B2"]


async def test_nested_fork_keeps_its_own_prefix(store: StateStore) -> None:
    """The grandchild inherits ``a b c B1``; losing ``b c`` must not give it ``B2``."""
    await _forked(store)
    nested = await store.fork(_SID, 4)
    await store.switch_branch(_SID, nested)
    await _add(store, "N1")
    await store.truncate_after(_SID, 1, branch_id="trunk")
    assert await _read(store, nested) == ["a", "B1", "N1"]
    assert await _head(store, nested) == 3


async def test_fork_truncated_by_an_older_release_is_safe(store: StateStore) -> None:
    """An older release left the anchor above the parent's length."""
    fork = await _forked(store)
    await store.truncate_after(_SID, 1, branch_id="trunk")
    if isinstance(store, MemoryStateStore):
        store._sessions[_SID].branches[fork].forked_from_sequence = 3
    elif isinstance(store, SqlStateStore):
        async with store._session_factory() as session, session.begin():
            await session.execute(
                update(AgentBranch)
                .where(AgentBranch.branch_id == fork)
                .values(forked_from_sequence=3)
            )
    else:
        assert isinstance(store, RedisStateStore)
        await store._client.hset(
            store._branches_key(_SID),
            fork,
            '{"parent_branch_id": "trunk", "forked_from_sequence": 3, "created_at": null}',
        )
    await store.truncate_after(_SID, 3, branch_id=fork)
    assert await _read(store, fork) == ["a", "B1", "B2"]


async def test_random_histories_match_a_copying_model(store: StateStore) -> None:
    """Oracle: each branch is a plain list, and truncation removes *the same messages*.

    A message removed from a branch disappears from every branch that
    inherited it; nothing else changes. Contents are unique, so the model
    needs no lineage arithmetic.
    """
    rng = random.Random(31)
    await _add(store, "m0")
    model: dict[str, list[str]] = {"trunk": ["m0"]}
    owner = {"m0": "trunk"}
    active = "trunk"
    for step in range(1, 160):
        roll = rng.random()
        if roll < 0.5:
            await _add(store, f"m{step}")
            model[active].append(f"m{step}")
            owner[f"m{step}"] = active
        elif roll < 0.65:
            at = rng.randint(0, len(model[active]))
            fork = await store.fork(_SID, at)
            model[fork] = model[active][:at]
        elif roll < 0.8:
            active = rng.choice(list(model))
            await store.switch_branch(_SID, active)
        else:
            target = rng.choice(list(model))
            at = rng.randint(0, len(model[target]))
            await store.truncate_after(_SID, at, branch_id=target)
            gone = {m for m in model[target][at:] if owner[m] == target}
            model = {b: [m for m in msgs if m not in gone] for b, msgs in model.items()}
        for branch_id, expected in model.items():
            assert await _read(store, branch_id) == expected, step
