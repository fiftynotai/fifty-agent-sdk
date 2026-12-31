"""What ``examples/live_speech.py`` shows, on its own fakes."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import fakeredis
import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from fifty_agent_sdk import (
    LLMError,
    MemoryStateStore,
    RedisStateStore,
    SqlStateStore,
    StateStore,
    StateStoreError,
    ToolCall,
    sql_metadata,
)

PATH = Path(__file__).parents[1] / "examples" / "live_speech.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("live_speech_example", PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


demo = _load()
until: Callable[[Callable[[], object]], Any] = demo.until


def _show(items: str) -> ToolCall:
    return ToolCall(name="show", args={"items": items})


def _talk(*turns: list[Any], state: StateStore | None = None, **options: Any) -> Any:
    model = demo.FakeModel(*turns)
    talk = demo.build(model, state).open("s1", **options)
    talk.model = model
    return talk


async def _history(talk: Any) -> list[tuple[str, str]]:
    saved = await talk.runner.state.get_messages(talk.session_id)
    return [(message.role, message.content) for message in saved]


async def _until_saved(talk: Any, messages: int) -> None:
    async with asyncio.timeout(5):
        while len(await _history(talk)) < messages:
            await asyncio.sleep(0)


async def _carry_out(talk: Any) -> str:
    """The page does the next command and says so."""
    await until(lambda: talk.browser.commands)
    call_id: str = talk.browser.carry_out()
    assert talk.confirmed(call_id)
    return call_id


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


def _play(talk: Any, words: int) -> None:
    while talk.speech.requests:
        assert talk.audio(*talk.speech.deliver())
    talk.player.tick(words)


def _spoken(talk: Any) -> list[str]:
    return [text for _, text in talk.speech.requests]


async def test_the_demo_runs(capsys: pytest.CaptureFixture[str]) -> None:
    await demo.main()
    out = capsys.readouterr().out
    assert "model still writing   -> True" in out
    assert "late sound is played  -> False" in out
    assert "assistant: Here are the [stopped here; show apps: done]" in out
    assert out.rstrip().endswith("assistant: Only the games now. [show games: done]")


async def test_the_first_phrase_goes_out_while_the_model_is_writing() -> None:
    gate = asyncio.Event()
    talk = _talk(
        ["I am opening the apps. ", _show("apps")], ["Here they are. ", "Pick", gate, " one."]
    )
    await talk.confirm("show my apps")
    await until(lambda: talk.browser.commands)
    await _settle()
    assert _spoken(talk) == []  # the page has not confirmed, so nothing is claimed
    await _carry_out(talk)
    await until(lambda: talk.speech.requests)
    assert _spoken(talk) == ["Here they are. "]
    assert talk.model.open == 1
    gate.set()
    await until(lambda: len(talk.speech.requests) == 2)
    assert _spoken(talk) == ["Here they are. ", "Pick one."]


async def test_partial_transcripts_start_nothing_and_a_confirmed_turn_starts_one_run() -> None:
    talk = _talk(["Hello."])
    for partial in ("who", "who are", "who are", "who are you"):
        talk.hear(partial)
        await _settle()
    assert talk.model.requests == []
    assert talk.browser.commands == []
    assert await _history(talk) == []
    await talk.confirm("who are you")
    await until(lambda: talk.speech.requests)
    _play(talk, 5)
    assert talk.player.heard == ["Hello."]
    assert len(talk.model.requests) == 1


async def test_a_turn_resumed_before_its_reply_began_becomes_one_turn() -> None:
    talk = _talk(["Fine."])
    await talk.confirm("show my apps")
    await talk.confirm("no, only the games")
    await until(lambda: talk.speech.requests)
    assert await _history(talk) == [
        ("user", "show my apps no, only the games"),
        ("assistant", "Fine."),
    ]
    assert len(talk.model.requests) == 1


async def test_interrupted_while_the_model_writes() -> None:
    gate = asyncio.Event()
    talk = _talk(
        [_show("apps")], ["Here are the apps. ", "One", gate, " is a planner. "], ["Sure."]
    )
    await talk.confirm("show my apps")
    await _carry_out(talk)
    await until(lambda: talk.speech.requests)
    _play(talk, 2)
    await talk.interrupt()
    assert talk.model.open == 0
    gate.set()
    await _settle()
    assert talk.speech.requests == []
    assert await _history(talk) == [
        ("user", "show my apps"),
        ("assistant", "Here are [stopped here; show apps: done]"),
    ]
    await talk.confirm("go on")
    await until(lambda: talk.speech.requests)
    sent = [m.content for m in talk.model.requests[-1].messages[1:]]
    assert sent == ["show my apps", "Here are [stopped here; show apps: done]", "go on"]


async def test_interrupted_while_the_page_works() -> None:
    talk = _talk([_show("apps")], [_show("games")], ["Only the games."])
    await talk.confirm("show my apps")
    await until(lambda: talk.browser.commands)
    [(old, _)] = talk.browser.commands
    await talk.confirm("only the games")
    assert talk.browser.withdrawn == [old]
    await until(lambda: talk.browser.commands)
    assert not talk.confirmed(old)
    await _settle()
    assert len(talk.model.requests) == 2  # the old acknowledgement did not answer the new command
    new = await _carry_out(talk)
    assert new != old
    assert not talk.confirmed(new)  # a repeated one is ignored
    await until(lambda: talk.speech.requests)
    assert _spoken(talk) == ["Only the games."]
    assert (await _history(talk))[1] == (
        "assistant",
        "[stopped here; show apps: not confirmed]",
    )


async def test_an_action_that_never_reached_the_page_is_not_called_done() -> None:
    talk = _talk([_show("apps")], ["Sorry."])

    def send(call_id: str, action: Any) -> None:
        raise ConnectionError("gone")

    talk.browser.send = send
    await talk.confirm("show my apps")
    await until(lambda: talk.speech.requests)
    await talk.interrupt()
    assert (await _history(talk))[-1] == (
        "assistant",
        "[stopped here; show apps: not confirmed]",
    )


async def test_an_action_is_kept_when_the_reply_was_heard_to_its_end() -> None:
    talk = _talk([_show("games")], ["Done.\n\n", "Only the games."], ["The games."])
    await talk.confirm("only the games")
    await _carry_out(talk)
    await _until_saved(talk, 2)
    _play(talk, 100)
    await talk.confirm("what do I see")
    await until(lambda: talk.speech.requests)
    sent = [m.content for m in talk.model.requests[-1].messages[1:]]
    assert sent == [
        "only the games",
        "Done.\n\nOnly the games. [show games: done]",
        "what do I see",
    ]


async def test_an_action_confirmed_just_before_the_interruption_is_kept() -> None:
    talk = _talk([_show("apps")], ["never sent"])
    await talk.confirm("show my apps")
    await _carry_out(talk)
    await talk.interrupt()  # the tool had no chance to wake up
    assert (await _history(talk))[-1] == ("assistant", "[stopped here; show apps: done]")
    assert talk.browser.withdrawn == []


@pytest.fixture(params=["memory", "sql", "redis"])
async def state(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[StateStore]:
    if request.param == "memory":
        yield MemoryStateStore()
    elif request.param == "sql":
        # A file: a call that is cancelled loses its connection, and an in-memory
        # database with it.
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'state.db'}")
        async with engine.begin() as connection:
            await connection.run_sync(sql_metadata.create_all)
        yield SqlStateStore(engine)
        await engine.dispose()
    else:
        redis = RedisStateStore("redis://unused")
        redis._client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        yield redis
        await redis.aclose()


async def test_interrupted_while_playing_a_finished_answer(state: StateStore) -> None:
    talk = _talk(
        ["Hi. ", "Ask me anything."], ["Yes.\n\nIt is new.\n"], ["Bye now, friend."], state=state
    )
    await talk.confirm("hello")
    await _until_saved(talk, 2)
    assert (await _history(talk))[-1] == ("assistant", "Hi. Ask me anything.")
    _play(talk, 3)
    await talk.confirm("is it new")
    await _until_saved(talk, 4)
    _play(talk, 100)
    await talk.confirm("bye")
    await until(lambda: talk.speech.requests)
    await talk.interrupt()
    assert await _history(talk) == [
        ("user", "hello"),
        ("assistant", "Hi. Ask me [stopped here]"),
        ("user", "is it new"),
        ("assistant", "Yes.\n\nIt is new.\n"),
        ("user", "bye"),
        ("assistant", "[stopped here]"),
    ]


async def test_a_pause_or_an_mhm_loses_nothing() -> None:
    gate = asyncio.Event()
    talk = _talk([_show("apps")], ["One two three. ", gate, "Four five six."])
    await talk.confirm("show my apps")
    await _carry_out(talk)
    await until(lambda: talk.speech.requests)
    _play(talk, 2)
    talk.hear("mhm")
    gate.set()
    await until(lambda: talk.speech.requests)
    _play(talk, 5)
    assert talk.player.heard == ["One", "two"]
    talk.carry_on()
    talk.player.tick(10)
    assert " ".join(talk.player.heard) == "One two three. Four five six."
    await talk.interrupt()
    assert (await _history(talk))[-1] == (
        "assistant",
        "One two three. Four five six. [show apps: done]",
    )
    assert len(talk.model.requests) == 2


async def test_late_sound_never_joins_the_next_turn() -> None:
    talk = _talk(["Old answer."], ["New answer."])
    await talk.confirm("one")
    await until(lambda: talk.speech.requests)
    late = talk.speech.deliver()
    await talk.interrupt()
    assert not talk.audio(*late)
    await talk.confirm("two")
    assert not talk.audio(*late)
    await until(lambda: talk.speech.requests)
    _play(talk, 10)
    assert " ".join(talk.player.heard) == "New answer."


async def test_a_page_that_does_not_answer_is_not_called_done() -> None:
    gate = asyncio.Event()
    talk = _talk([_show("apps")], ["The page is slow. ", gate, "Sorry."], patience=0.01)
    await talk.confirm("show my apps")
    await until(lambda: len(talk.model.requests) == 2)
    await _settle()
    assert _spoken(talk) == []  # after a failure the model may still call a tool
    assert "The page did not confirm in time." in talk.model.requests[1].messages[-1].content
    [late] = talk.browser.withdrawn
    assert not talk.confirmed(late)
    gate.set()
    await until(lambda: talk.speech.requests)
    assert _spoken(talk) == ["The page is slow. ", "Sorry."]


async def test_a_failing_model_ends_in_the_fallback_text() -> None:
    talk = _talk([LLMError("secret detail")])
    await talk.confirm("hello")
    await until(lambda: talk.speech.requests)
    assert len(talk.speech.requests) == 1
    assert "secret" not in _spoken(talk)[0]


async def test_a_failure_heard_to_its_end_is_saved_as_it_was_heard() -> None:
    talk = _talk([LLMError("down")])
    await talk.confirm("hello")
    await until(lambda: talk.speech.requests)
    said = _spoken(talk)[0]
    await _settle()
    _play(talk, 100)
    await talk.interrupt()
    assert await _history(talk) == [("user", "hello"), ("assistant", said)]


async def test_an_answered_turn_is_not_repeated_when_the_store_forgot_it() -> None:
    talk = _talk(["Gone."], ["Hello."])
    await talk.confirm("delete my list")
    await _until_saved(talk, 2)
    _play(talk, 100)
    await talk.runner.state.delete("s1")  # as an expired session
    await talk.confirm("hi")
    await _until_saved(talk, 2)
    assert await _history(talk) == [("user", "hi"), ("assistant", "Hello.")]


async def test_a_run_that_raises_is_saved_as_stopped() -> None:
    talk = _talk([RuntimeError("bug")], ["Hello."])
    await talk.confirm("one")
    await until(lambda: talk._turn.task.done())
    with pytest.raises(RuntimeError, match="bug"):
        talk._turn.task.result()
    await talk.confirm("two")
    await until(lambda: talk.speech.requests)
    assert (await _history(talk))[:2] == [("user", "one"), ("assistant", "[stopped here]")]


async def test_an_answer_without_spaces_heard_to_its_end_is_left_alone() -> None:
    talk = _talk(["你好。再见！"])
    await talk.confirm("你好")
    await _until_saved(talk, 2)
    _play(talk, 100)
    await talk.interrupt()
    assert await _history(talk) == [("user", "你好"), ("assistant", "你好。再见！")]


@pytest.mark.parametrize("broken", ["get_messages", "truncate_after", "append"])
async def test_a_failed_write_is_repeated_before_the_next_turn(
    broken: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    talk = _talk(["One two three."], ["Yes."])
    await talk.confirm("a")
    await _until_saved(talk, 2)
    _play(talk, 1)

    async def fail(*args: Any, **kwargs: Any) -> None:
        raise StateStoreError("down")

    with monkeypatch.context() as patch:
        patch.setattr(talk.runner.state, broken, fail)
        with pytest.raises(StateStoreError):
            await talk.confirm("b")
    await talk.confirm("b")
    await _until_saved(talk, 4)
    assert await _history(talk) == [
        ("user", "a"),
        ("assistant", "One [stopped here]"),
        ("user", "b"),
        ("assistant", "Yes."),
    ]


async def test_words_already_saved_are_not_saved_again_after_a_failed_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    talk = _talk([asyncio.Event()], ["Yes."])
    await talk.confirm("a")
    await until(lambda: talk.model.open)  # saved, but no event has come yet
    append = talk.runner.state.append

    async def save_and_fail(*args: Any) -> None:
        await append(*args)
        raise StateStoreError("the answer got lost")

    with monkeypatch.context() as patch:
        patch.setattr(talk.runner.state, "append", save_and_fail)
        with pytest.raises(StateStoreError):
            await talk.confirm("b")
    await talk.confirm("b")
    await _until_saved(talk, 4)
    assert await _history(talk) == [
        ("user", "a"),
        ("assistant", "[stopped here]"),
        ("user", "b"),
        ("assistant", "Yes."),
    ]


async def test_an_unfinished_reply_is_stopped_even_if_all_of_it_was_heard() -> None:
    talk = _talk([_show("apps")], ["One. ", asyncio.Event(), "Two."])
    await talk.confirm("show my apps")
    await _carry_out(talk)
    await until(lambda: talk.speech.requests)
    _play(talk, 100)
    await talk.interrupt()
    assert (await _history(talk))[-1] == ("assistant", "One. [stopped here; show apps: done]")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="eager tasks are new in Python 3.12")
async def test_a_reply_that_starts_at_once_is_spoken() -> None:
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    talk = _talk(["Hello."])
    await talk.confirm("hi")
    await until(lambda: talk.speech.requests)
    assert _spoken(talk) == ["Hello."]


async def test_an_interruption_waits_for_the_turn_being_confirmed() -> None:
    talk = _talk(["One. ", asyncio.Event()], ["Two. ", asyncio.Event()])
    await talk.confirm("a")
    await until(lambda: talk.model.open)
    await asyncio.gather(talk.confirm("b"), talk.interrupt())
    await _settle()
    assert talk.model.open == 0
    assert talk._turn is None


async def test_two_visitors_do_not_meet() -> None:
    model = demo.FakeModel([_show("apps")], [_show("games")], ["Games."], ["Apps."])
    host = demo.build(model)
    one, two = host.open("one"), host.open("two")
    await one.confirm("show my apps")
    await until(lambda: one.browser.commands)
    await two.confirm("show my games")
    await until(lambda: two.browser.commands)
    [(first, _)], [(second, _)] = one.browser.commands, two.browser.commands
    assert not one.confirmed(second)
    assert not two.confirmed(first)
    await _carry_out(two)
    await until(lambda: two.speech.requests)
    assert not one.audio(*two.speech.requests[0])
    await two.interrupt()
    await _carry_out(one)
    await until(lambda: one.speech.requests)
    assert (_spoken(one), one.browser.showing) == (["Apps."], "apps")
    assert (_spoken(two), two.browser.showing) == (["Games."], "games")
    assert await _history(two) == [
        ("user", "show my games"),
        ("assistant", "[stopped here; show games: done]"),
    ]


async def test_turns_confirmed_at_the_same_time_run_one_after_the_other() -> None:
    talk = _talk(*[["Word. ", asyncio.Event()] for _ in range(6)])
    most = 0

    async def watch() -> None:
        nonlocal most
        while True:
            most = max(most, talk.model.open)
            await asyncio.sleep(0)

    watcher = asyncio.create_task(watch())
    for number in range(3):
        await asyncio.gather(talk.confirm(f"a{number}"), talk.confirm(f"b{number}"))
        await until(lambda: talk.model.open)
    await talk.interrupt()
    watcher.cancel()
    assert most == 1
    history = await _history(talk)
    assert [role for role, _ in history] == ["user", "assistant"] * (len(history) // 2)
    said = " ".join(content for role, content in history if role == "user")
    assert said == "a0 b0 a1 b1 a2 b2"


async def test_a_run_that_ignores_its_cancellation_stays_silent() -> None:
    talk = _talk(["Old. "], ["New."])
    stubborn = talk.model.stream

    async def stream(request: Any) -> AsyncIterator[Any]:
        if not talk.model.requests:
            talk.model.requests.append(request)
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                talk.model.requests.clear()
        async for chunk in stubborn(request):
            yield chunk

    talk.model.stream = stream
    await talk.confirm("one")
    await until(lambda: talk.model.requests)
    await talk.interrupt()
    assert talk.speech.requests == []


async def test_the_correction_mid_reply() -> None:
    gate = asyncio.Event()
    talk = _talk(
        [_show("apps")],
        ["Here are the apps. ", "The first", gate, " one is a planner."],
        [_show("games")],
        ["Only the games now."],
    )
    await talk.confirm("show my apps")
    old = await _carry_out(talk)
    await until(lambda: talk.speech.requests)
    old_turn = talk.speech.requests[0][0]
    _play(talk, 3)
    await talk.confirm("only the games")
    gate.set()
    await until(lambda: talk.browser.commands)
    assert not talk.confirmed(old)
    assert not talk.audio(old_turn, "The first one")
    await _carry_out(talk)
    await until(lambda: talk.speech.requests)
    _play(talk, 100)
    assert talk.browser.showing == "games"
    assert " ".join(talk.player.heard) == "Only the games now."
    assert await _history(talk) == [
        ("user", "show my apps"),
        ("assistant", "Here are the [stopped here; show apps: done]"),
        ("user", "only the games"),
        ("assistant", "Only the games now."),
    ]
