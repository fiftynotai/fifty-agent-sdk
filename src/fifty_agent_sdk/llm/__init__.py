"""LLM contract subpackage.

Public surface: the :class:`LLMClient` protocol, the
:class:`OpenAICompatibleClient` (Chat Completions) and
:class:`OpenAIResponsesClient` (Responses API) adapters, and the Pydantic v2 message,
request, and response types.
"""

from fifty_agent_sdk.llm.openai_compat import OpenAICompatibleClient
from fifty_agent_sdk.llm.openai_responses import OpenAIResponsesClient
from fifty_agent_sdk.llm.protocol import LLMClient
from fifty_agent_sdk.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    FinishReason,
    Role,
    ToolCall,
    ToolChoiceFunction,
    ToolChoiceFunctionName,
    Usage,
)

__all__ = [
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "FinishReason",
    "LLMClient",
    "OpenAICompatibleClient",
    "OpenAIResponsesClient",
    "Role",
    "ToolCall",
    "ToolChoiceFunction",
    "ToolChoiceFunctionName",
    "Usage",
]
