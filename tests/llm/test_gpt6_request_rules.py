"""Token-cap key and default temperature per model name (BR-036)."""

from __future__ import annotations

from typing import Any

import pytest

from fifty_agent_sdk.llm.openai_compat import OpenAICompatibleClient
from fifty_agent_sdk.llm.types import ChatMessage, ChatRequest

_GPT6 = [
    "gpt-6-astra",
    "gpt-6.3-astra",
    "gpt-6.2-sol",
    "GPT-6-luna",
    "openai/gpt-6.1-terra",
    "ft:gpt-6-luna:org::id",
    "gpt-7",
    "gpt-10-x",
]
_REASONING = ["gpt-5", "gpt-5.1", "o3-mini", "openai/o4-mini"]
_OTHER = [
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-32k",
    "gpt-35-turbo",
    "gpt-3.5-turbo",
    "gpt-60b",
    "my-gpt-6",
    "llama-3",
]


def _body(model: str, **fields: Any) -> dict[str, Any]:
    request = ChatRequest(
        messages=[ChatMessage(role="user", content="hi")], model=model, max_tokens=9, **fields
    )
    return OpenAICompatibleClient(api_key="k")._build_body(request, model=model, stream=False)


@pytest.mark.parametrize("model", _GPT6)
def test_gpt6_gets_the_new_cap_and_no_default_temperature(model: str) -> None:
    body = _body(model)
    assert body["max_completion_tokens"] == 9
    assert "max_tokens" not in body
    assert "temperature" not in body


@pytest.mark.parametrize("model", _GPT6 + _REASONING + _OTHER)
@pytest.mark.parametrize("value", [0.0, 0.7])
def test_an_explicit_temperature_is_always_sent(model: str, value: float) -> None:
    assert _body(model, temperature=value)["temperature"] == value


@pytest.mark.parametrize("model", _REASONING + _OTHER)
def test_other_models_are_unchanged(model: str) -> None:
    body = _body(model)
    key = "max_completion_tokens" if model in _REASONING else "max_tokens"
    assert body == {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "temperature": 0.0,
        key: 9,
    }


def test_default_is_told_apart_after_model_copy() -> None:
    """A wrapper that copies the request must not turn the default into a choice."""
    request = ChatRequest(messages=[], model="gpt-6-luna").model_copy(update={"max_tokens": 3})
    client = OpenAICompatibleClient(api_key="k")
    assert "temperature" not in client._build_body(request, model="gpt-6-luna", stream=False)
