"""Golden tests: with no interventions, requests and events keep their 1.9.0 content (FR-003 AC-4).

Every scenario in :mod:`tests.loop.golden_capture_1_9_0` drives a loop built
WITHOUT ``interventions``: four observation kinds (success, ``is_error``,
``ToolNotFound``, ``ToolTimeout``) through the JSON (``assistant`` and
``user`` role), PROSE, NATIVE single-call, NATIVE batch, legacy ``"tool"``,
legacy ``"assistant"`` and legacy ``native_tools_enabled`` batch paths, plus a
streamed JSON run and the two 1.9.0 request-option shapes. The recorded
bodies (through the real ``OpenAICompatibleClient._build_body``) and the
event stream must equal the checked-in fixture ``golden/requests_1_9_0.json``.

This complements ``test_legacy_golden.py`` (13 ``tool_mode``-omitted shapes,
captured from 1.7.0) and ``test_golden_1_8_0.py`` (22 scenarios captured from
1.8.0), which both keep running unmodified.

Provenance: the fixture was captured from the UNMODIFIED 1.9.0 tree (commit
``50560a3``) BEFORE any FR-003 edit under ``src/``, cross-checked against a
capture run on the published 1.9.0 PyPI wheel (identical file), and its size
and sha256 are recorded in the FR-003 evidence file.

**Never regenerate the fixture to make a failing diff pass.** There is
deliberately no regenerate flag here. A diff means a no-intervention request
or event moved, which FR-003 promises it does not.

What this pins, per scenario:

* every wire body's keys, values and JSON types, the system prompt included
  as each body's first message;
* the event stream: event types, order, ``sequence`` values and payloads
  (``args``, ``result``, ``error``, ``text``, ``raw_completion``);
* id pairing: call ids are normalised with ONE first-appearance mapping over
  the bodies and then the events, so on the ``"tool"``-role paths an event's
  ``call_id`` and the wire ``tool_call_id`` must share a placeholder.

The comparison is canonical JSON text, so ``0``, ``0.0`` and ``False`` differ.

What this does NOT pin:

* Key order. The fixture is written with ``sort_keys=True`` and
  :func:`_canonical` sorts too. Key order holds by construction: FR-003
  touches neither ``_build_body`` nor ``_build_request``.
* HTTP bytes. The ``openai`` SDK's serialisation of these bodies was not
  measured.
* Timestamps (excluded) and raw ``uuid4`` values (normalised), so it cannot
  tell WHEN an id is minted, only how ids pair.
* Any intervention path. No scenario passes ``interventions``; the
  configured-but-passive cases are pinned by
  ``test_passive_interventions_leave_requests_and_events_unchanged``.
* Non-ASCII text or U+007F in the JSON the SDK writes for the model, which
  1.11.0 changed (BR-020). No scenario's tool results, tool schemas or
  replayed arguments hold any.
* Any error path. No scenario ends on an ``ErrorEvent``, so the error-path
  final text, message and context that 1.11.0 changed (BR-021) are outside it.
* Any text the 64-level nesting check refuses (BR-019). It refuses no text
  in any scenario, whose tool arguments nest at most 1 level.
* Tool-result text holding a surrogate code point before the escape, or a
  non-string tool result that cannot be rendered (BR-022). No scenario's
  tool-result text holds one, and every successful tool result in the
  scenarios is a non-string value that renders as JSON.
* Model-written text the client sends (an assistant message's content, a
  tool call's name, a tool reply's name) holding a surrogate code point
  (BR-024). No scenario's text in those fields holds one (BR-024 evidence,
  P5).
* A run that dispatches a tool call while structlog passes the SDK's log keys
  to stdlib ``logging`` as ``extra`` with DEBUG enabled (BR-026). No scenario
  routes structlog through stdlib, and the fixtures hold no log lines (by
  reading).
* A run in which a value the SDK escapes for a log line held, before the
  escape, a character that the stream structlog writes that line to cannot
  encode (BR-028). No scenario uses MCP, the fixtures hold no log lines, and
  they hold no control character other than line feed, none in a tool name,
  and no surrogate code point (BR-028 evidence, P5).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.loop.golden_capture_1_9_0 import (
    GOLDEN_1_9_0_PATH,
    SCENARIOS_1_9_0,
    capture_scenario_1_9_0,
)


def _fixture() -> dict[str, dict[str, list[dict[str, Any]]]]:
    data: dict[str, dict[str, list[dict[str, Any]]]] = json.loads(
        GOLDEN_1_9_0_PATH.read_text(encoding="utf-8")
    )
    return data


def _canonical(scenario: dict[str, list[dict[str, Any]]]) -> str:
    """Serialise a scenario so the comparison is textual: ``0``, ``0.0`` and ``False`` differ."""
    return json.dumps(scenario, sort_keys=True, ensure_ascii=False)


def _one_token_per_answer(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The 1.9.0 events with the 2.0.0 token rule applied (FR-006).

    Raw pieces of a JSON envelope became one token holding the answer.
    """
    answer = events[-1]["text"]
    tokens = [e for e in events if e["event_type"] == "token"]
    kept = [{**e, "text": answer} if e in tokens else e for e in events if e not in tokens[1:]]
    return [{**e, "sequence": n} for n, e in enumerate(kept)]


def test_golden_1_9_0_fixture_covers_every_scenario() -> None:
    """The fixture and the scenario table have exactly the same keys (FR-003 AC-4)."""
    assert sorted(_fixture()) == sorted(SCENARIOS_1_9_0)


@pytest.mark.parametrize("key", sorted(SCENARIOS_1_9_0))
async def test_golden_1_9_0(key: str) -> None:
    """With no interventions, bodies and events equal the 1.9.0 capture (FR-003 AC-4)."""
    expected = _fixture()[key]
    if any(e["event_type"] == "token" for e in expected["events"]):
        expected = {**expected, "events": _one_token_per_answer(expected["events"])}
    assert _canonical(await capture_scenario_1_9_0(key)) == _canonical(expected)
