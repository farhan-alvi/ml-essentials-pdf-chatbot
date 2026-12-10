"""LLM client.

The pipeline only needs one operation: "given a system prompt, a conversation and a list
of tools, give me either some tool calls or a final text answer". `LLMClient` describes
that, `GeminiClient` implements it with Google's google-genai SDK, and tests plug in a
fake. Swapping to another provider means writing one more small class.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The LLM could not produce an answer (no key, quota, network, safety block...)."""


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class LLMTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    raw_content: Any = None  # provider message, re-sent with tool results


class LLMClient(Protocol):
    model: str

    def generate(self, system: str, messages: list[Any], tools: list[dict]) -> LLMTurn: ...

    def user_message(self, text: str) -> Any: ...

    def tool_results_message(self, results: list[tuple[ToolCall, dict]]) -> Any: ...


class GeminiClient:
    """Google Gemini through the official google-genai SDK, with manual function calling
    (we execute the tools ourselves so every calculation is logged and shown)."""

    RETRYABLE = ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE", "timed out")

    def __init__(self, api_key: str, model: str, temperature: float = 0.0, timeout_s: float = 60, max_retries: int = 3):
        if not api_key or api_key.startswith("your-"):
            raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        from google import genai
        from google.genai import types

        self._types = types
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))

    # -- message builders ---------------------------------------------------------
    def user_message(self, text: str) -> Any:
        return self._types.Content(role="user", parts=[self._types.Part.from_text(text=text)])

    def tool_results_message(self, results: list[tuple[ToolCall, dict]]) -> Any:
        parts = [self._types.Part.from_function_response(name=call.name, response={"output": result})
                 for call, result in results]
        return self._types.Content(role="user", parts=parts)

    # -- generation ---------------------------------------------------------------
    def generate(self, system: str, messages: list[Any], tools: list[dict]) -> LLMTurn:
        t = self._types
        config = t.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            tools=[t.Tool(function_declarations=[t.FunctionDeclaration(**tool) for tool in tools])] if tools else None,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(model=self.model, contents=messages, config=config)
                return self._parse(response)
            except LLMError:
                raise
            except Exception as exc:  # SDK raises several error classes; classify by message
                last_exc = exc
                message = str(exc)
                if attempt < self.max_retries and any(code in message for code in self.RETRYABLE):
                    wait = min(2 ** attempt * 2, 20)
                    log.warning("Gemini call failed (%s), retrying in %ss", message[:120], wait)
                    time.sleep(wait)
                    continue
                break
        raise LLMError(f"Gemini request failed: {str(last_exc)[:300]}")

    def _parse(self, response: Any) -> LLMTurn:
        usage = getattr(response, "usage_metadata", None)
        turn = LLMTurn(
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=(getattr(usage, "candidates_token_count", 0) or 0)
            + (getattr(usage, "thoughts_token_count", 0) or 0),
        )
        candidates = getattr(response, "candidates", None) or []
        if not candidates or candidates[0].content is None:
            reason = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            finish = getattr(candidates[0], "finish_reason", None) if candidates else None
            raise LLMError(f"Gemini returned no answer (block reason: {reason}, finish reason: {finish})")
        content = candidates[0].content
        turn.raw_content = content
        texts = []
        for part in content.parts or []:
            if getattr(part, "function_call", None):
                fc = part.function_call
                turn.tool_calls.append(ToolCall(name=fc.name, args=dict(fc.args or {})))
            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                texts.append(part.text)
        turn.text = "".join(texts).strip()
        return turn
