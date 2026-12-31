"""A spoken conversation that the visitor can interrupt, without a network.

Run it with ``python examples/live_speech.py``. The model, the speech provider,
the audio player and the browser are fakes. :class:`Conversation` is the part a
host would keep; ``live_speech.md`` lists what the host has to provide.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

import structlog

from fifty_agent_sdk import (
    AgentLoop,
    AgentRunner,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ErrorEvent,
    FinalEvent,
    MemoryStateStore,
    PromptSections,
    Registry,
    SafetyConfig,
    SpeechEvent,
    StateStore,
    ToolCall,
    ToolMode,
    Usage,
    current_tool_call,
    tool,
)

Items = Literal["everything", "apps", "games"]


@dataclass(frozen=True)
class Show:
    """The one action this page knows: show only these items."""

    items: Items


# --- the host's part ----------------------------------------------------------


@dataclass
class _Turn:
    """One confirmed thing the visitor said, and the reply to it."""

    text: str
    id: str = field(default_factory=lambda: uuid4().hex)
    asked: dict[str, tuple[Show, asyncio.Future[None]]] = field(default_factory=dict)
    said: list[str] = field(default_factory=list)
    began: bool = False
    task: asyncio.Task[None] = field(init=False)


class Conversation:
    """One visitor's conversation: one turn at a time, and only the current turn counts."""

    def __init__(
        self,
        session_id: str,
        runner: AgentRunner,
        browser: FakeBrowser,
        speech: FakeSpeech,
        player: FakePlayer,
        *,
        patience: float = 5.0,
    ) -> None:
        self.session_id = session_id
        self.runner = runner
        self.browser = browser
        self.speech = speech
        self.player = player
        self.patience = patience
        self._turn: _Turn | None = None
        self._ended: tuple[_Turn, str] | None = None
        self._unsaved = ""
        self._one_at_a_time = asyncio.Lock()

    # What the host's ears report.

    def hear(self, partial: str) -> None:
        """Someone is talking. It may be nothing, so only hold the voice."""
        self.player.pause()

    def carry_on(self) -> None:
        """It was a pause, a cough or an "mhm": go on where the voice stopped."""
        self.player.resume()

    async def interrupt(self) -> None:
        """The visitor means it: end the current turn."""
        async with self._one_at_a_time:
            await self._stop()

    async def confirm(self, text: str) -> None:
        """The visitor has said this, as one whole turn. Ends the current one."""
        async with self._one_at_a_time:
            await self._stop()
            text, self._unsaved = f"{self._unsaved} {text}".strip(), ""
            turn = self._turn = _Turn(text)
            turn.task = asyncio.create_task(self._reply(turn))

    # What the browser and the speech provider report. ``False``: too late.

    def confirmed(self, call_id: str) -> bool:
        """The page has carried out an action."""
        if self._turn is None or call_id not in self._turn.asked:
            return False
        _, answer = self._turn.asked[call_id]
        if answer.done():
            return False
        # This also notes it for the history, should the tool be cancelled before it wakes up.
        answer.set_result(None)
        return True

    def audio(self, turn_id: str, chunk: str) -> bool:
        """The speech provider has sent sound."""
        if self._turn is None or turn_id != self._turn.id:
            return False
        self.player.play(chunk)
        return True

    # The turn itself.

    async def act(self, call_id: str, action: Show) -> str:
        """Ask the page for ``action`` and wait until it is done. Runs inside the tool."""
        if self._turn is None:
            raise RuntimeError("no turn is running")
        answer = asyncio.get_running_loop().create_future()
        self._turn.asked[call_id] = (action, answer)
        self.browser.send(call_id, action)
        try:
            async with asyncio.timeout(self.patience):
                await answer
        except TimeoutError:
            raise TimeoutError("The page did not confirm in time.") from None
        finally:
            if answer.cancelled():
                self.browser.withdraw(call_id)
        return f"The page now shows {action.items}."

    async def _reply(self, turn: _Turn) -> None:
        failed = False
        async with aclosing(self.runner.run(self.session_id, turn.text)) as events:
            async for event in events:
                if self._turn is not turn:
                    return
                turn.began = True  # so the visitor's words are saved
                if isinstance(event, ErrorEvent):
                    failed = True
                elif isinstance(event, SpeechEvent) or (failed and isinstance(event, FinalEvent)):
                    turn.said.append(event.text)
                    self.speech.request(turn.id, event.text)

    async def _stop(self) -> None:
        turn, self._turn = self._turn, None  # from here on, whatever it sends is too late
        if turn is not None:
            self.speech.cancel(turn.id)
            turn.task.cancel()
        heard = await self.player.stop()
        if turn is not None:
            self._ended = turn, heard
            await asyncio.wait([turn.task])
        if self._ended is not None:
            await self._remember(*self._ended)
            self._ended = None  # kept until then, so a failed write is repeated

    async def _remember(self, turn: _Turn, heard: str) -> None:
        """Make the history say what the visitor heard and what the page did."""
        state = self.runner.state
        saved = await state.get_messages(self.session_id)
        last = saved[-1] if saved else None
        if not turn.began and (last is None or (last.role, last.content) != ("user", turn.text)):
            self._unsaved = turn.text  # stopped before it was saved: part of the next turn
            return
        turn.began = True  # also when this has to be repeated
        if last is None:
            return  # the store has dropped this conversation
        said = "".join(turn.said).strip()
        notes = [
            f"show {action.items}: {'done' if _is_done(answer) else 'not confirmed'}"
            for action, answer in turn.asked.values()
        ]
        whole = "".join(heard.split()) == "".join(said.split())
        if turn.task.cancelled() or not said or not whole:
            notes.insert(0, "stopped here")
        else:
            heard = said
        if last.role == "assistant":
            if not notes:
                return
            await state.truncate_after(self.session_id, len(saved) - 1)
        content = f"{heard} [{'; '.join(notes)}]" if notes else heard
        await state.append(self.session_id, ChatMessage(role="assistant", content=content.strip()))


def _is_done(answer: asyncio.Future[None]) -> bool:
    return answer.done() and not answer.cancelled()


def build(model: FakeModel, state: StateStore | None = None) -> Host:
    """One agent for all visitors. The page tool finds its visitor by the call."""
    conversations: dict[str, Conversation] = {}

    @tool()
    async def show(items: Items) -> str:
        """Show only these items on the page the visitor is looking at."""
        call = current_tool_call()
        if call is None or call.session_id is None:
            raise RuntimeError("not called by a conversation")
        return await conversations[call.session_id].act(call.call_id, Show(items))

    registry = Registry()
    registry.register(show)
    loop = AgentLoop(
        llm=model,
        registry=registry,
        prompts=PromptSections(persona="You guide visitors through a page. Answer briefly."),
        safety=SafetyConfig(),
        model="fake",
        stream=True,
        tool_mode=ToolMode.NATIVE,
        speak_after=["show"],
    )
    return Host(AgentRunner(loop=loop, state=state or MemoryStateStore()), conversations)


@dataclass
class Host:
    """The agent and its open conversations."""

    runner: AgentRunner
    conversations: dict[str, Conversation]

    def open(self, session_id: str, *, patience: float = 5.0) -> Conversation:
        """Start a conversation with a new visitor."""
        conversation = self.conversations[session_id] = Conversation(
            session_id,
            self.runner,
            FakeBrowser(),
            FakeSpeech(),
            FakePlayer(),
            patience=patience,
        )
        return conversation


# --- fakes --------------------------------------------------------------------


class FakeModel:
    """Streams scripted turns: text, a tool call, or an event to wait for."""

    def __init__(self, *turns: list[str | ToolCall | asyncio.Event | Exception]) -> None:
        self.turns = list(turns)
        self.requests: list[ChatRequest] = []
        self.open = 0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """Not used: the loop streams."""
        raise NotImplementedError

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatResponse]:
        """Play the next turn."""
        self.requests.append(request)
        self.open += 1
        calls: list[ToolCall] = []
        try:
            for item in self.turns.pop(0):
                if isinstance(item, asyncio.Event):
                    await item.wait()
                elif isinstance(item, Exception):
                    raise item
                elif isinstance(item, ToolCall):
                    calls.append(item)
                else:
                    yield _chunk(item)
            yield _chunk("", calls=calls, last=True)
        finally:
            self.open -= 1


def _chunk(text: str, *, calls: list[ToolCall] | None = None, last: bool = False) -> ChatResponse:
    return ChatResponse(
        message=ChatMessage(role="assistant", content=text, tool_calls=calls or None),
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        finish_reason=("tool_calls" if calls else "stop") if last else "in_progress",
    )


class FakeBrowser:
    """A page that carries out a command only when told to, so it can be late."""

    def __init__(self) -> None:
        self.showing: Items = "everything"
        self.commands: list[tuple[str, Show]] = []
        self.withdrawn: list[str] = []

    def send(self, call_id: str, action: Show) -> None:
        """Receive a command."""
        self.commands.append((call_id, action))

    def withdraw(self, call_id: str) -> None:
        """Forget a command, if it is not carried out yet."""
        self.withdrawn.append(call_id)
        self.commands = [command for command in self.commands if command[0] != call_id]

    def carry_out(self) -> str:
        """Do the oldest command and return its id, for the acknowledgement."""
        call_id, action = self.commands.pop(0)
        self.showing = action.items
        return call_id


class FakeSpeech:
    """A speech provider whose sound arrives when told to, cancelled or not."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.cancelled: list[str] = []

    def request(self, turn_id: str, text: str) -> None:
        """Turn ``text`` into sound."""
        self.requests.append((turn_id, text))

    def cancel(self, turn_id: str) -> None:
        """Stop working on a turn. What is under way still arrives."""
        self.cancelled.append(turn_id)

    def deliver(self) -> tuple[str, str]:
        """The oldest sound that is ready, with its turn."""
        return self.requests.pop(0)


class FakePlayer:
    """Plays "sound", which is text here, one word at a time."""

    def __init__(self) -> None:
        self.waiting: list[str] = []
        self.heard: list[str] = []
        self.paused = False

    def play(self, chunk: str) -> None:
        """Queue sound."""
        self.waiting += chunk.split()

    def pause(self) -> None:
        """Hold the sound."""
        self.paused = True

    def resume(self) -> None:
        """Go on with the next word."""
        self.paused = False

    def tick(self, words: int = 1) -> None:
        """Let time pass: play up to ``words`` words."""
        for _ in range(0 if self.paused else min(words, len(self.waiting))):
            self.heard.append(self.waiting.pop(0))

    async def stop(self) -> str:
        """Drop the rest and return the words that were played."""
        heard = " ".join(self.heard)
        self.waiting, self.heard, self.paused = [], [], False
        return heard


# --- the demo -----------------------------------------------------------------


async def until(true: Callable[[], object]) -> None:
    """Let the other tasks run until ``true()`` holds."""
    async with asyncio.timeout(5):
        while not true():
            await asyncio.sleep(0)


async def main() -> None:
    """A visitor asks for the apps, then corrects it to the games mid-reply."""
    rest_of_reply = asyncio.Event()
    model = FakeModel(
        ["Let me look. ", ToolCall(name="show", args={"items": "apps"})],
        ["Here are the apps. ", "The first", rest_of_reply, " one is a planner."],
        [ToolCall(name="show", args={"items": "games"})],
        ["Only the games ", "now."],
    )
    talk = build(model).open("visitor-1")
    browser, speech, player = talk.browser, talk.speech, talk.player

    for partial in ("show", "show my", "show my apps"):
        talk.hear(partial)
    print(f"visitor is talking    -> model requests: {len(model.requests)}")

    await talk.confirm("show my apps")
    await until(lambda: browser.commands)
    talk.confirmed(browser.carry_out())
    await until(lambda: speech.requests)
    print(f"page shows {browser.showing}       -> first phrase: {speech.requests[0][1]!r}")
    print(f"model still writing   -> {model.open == 1}")

    talk.audio(*speech.deliver())
    player.tick(2)
    talk.hear("mhm")
    player.tick(5)
    talk.carry_on()
    player.tick(1)
    print(f"after an 'mhm'        -> heard: {' '.join(player.heard)!r}")

    await talk.confirm("only the games")
    rest_of_reply.set()
    old_turn = speech.cancelled[0]
    print(f"late sound is played  -> {talk.audio(old_turn, 'The first one')}")
    await until(lambda: browser.commands)
    talk.confirmed(browser.carry_out())
    await until(lambda: speech.requests)
    talk.audio(*speech.deliver())
    player.tick(10)
    print(f"page shows {browser.showing}      -> heard: {' '.join(player.heard)!r}")

    await talk.interrupt()
    print("history:")
    for message in await talk.runner.state.get_messages("visitor-1"):
        print(f"  {message.role}: {message.content}")


if __name__ == "__main__":
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    asyncio.run(main())
