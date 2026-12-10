"""LLM client.

The pipeline only needs one operation: "given a system prompt, a conversation and a list
of tools, give me either some tool calls or a final text answer". `LLMClient` describes
that, `GeminiClient` implements it with Google's google-genai SDK, and tests plug in a
fake. Swapping to another provider means writing one more small class.
"""

from __future__ import annotations

import logging
import re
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
    raw_content: Any = None
    model: str = ""  # provider message, re-sent with tool results


class LLMClient(Protocol):
    model: str

    def generate(self, system: str, messages: list[Any], tools: list[dict]) -> LLMTurn: ...

    def user_message(self, text: str) -> Any: ...

    def tool_results_message(self, results: list[tuple[ToolCall, dict]]) -> Any: ...


class GeminiClient:
    """Google Gemini through the official google-genai SDK, with manual function calling
    (we execute the tools ourselves so every calculation is logged and shown).

    Free-tier keys have small limits (e.g. 20 requests per day per model), so the client
    keeps a list of models: the main one first, then fallbacks. When a model's DAILY quota
    is used up, or the model is unavailable, it switches to the next one at once and
    remembers to skip the exhausted model until its quota resets. A per-minute limit is
    handled by waiting the delay Gemini asks for and trying again.
    """

    def __init__(self, api_key: str, model: str, temperature: float = 0.0, timeout_s: float = 60,
                 max_retries: int = 3, fallback_models: list[str] | tuple[str, ...] = ()):
        if not api_key or api_key.startswith("your-"):
            raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        from google import genai
        from google.genai import types

        self._types = types
        self.models = list(dict.fromkeys([model, *[m for m in fallback_models if m]]))
        self.model = model  # the model that answered last
        self.temperature = temperature
        self.max_retries = max_retries
        self._blocked_until: dict[str, float] = {}
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))

    # -- message builders ---------------------------------------------------------
    def user_message(self, text: str) -> Any:
        return self._types.Content(role="user", parts=[self._types.Part.from_text(text=text)])

    def tool_results_message(self, results: list[tuple[ToolCall, dict]]) -> Any:
        parts = [self._types.Part.from_function_response(name=call.name, response={"output": result})
                 for call, result in results]
        return self._types.Content(role="user", parts=parts)

    # -- error classification -----------------------------------------------------
    @staticmethod
    def _classify(message: str) -> str:
        if "429" in message or "RESOURCE_EXHAUSTED" in message:
            return "daily_quota" if "PerDay" in message else "rate_limit"
        if "404" in message or "NOT_FOUND" in message:
            return "model_missing"
        if any(c in message for c in ("500", "503", "UNAVAILABLE", "INTERNAL", "DEADLINE", "timed out", "Timeout")):
            return "temporary"
        return "fatal"

    @staticmethod
    def _retry_delay(message: str, default: float) -> float:
        match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", message)
        return float(match.group(1)) if match else default

    # -- generation ---------------------------------------------------------------
    def generate(self, system: str, messages: list[Any], tools: list[dict]) -> LLMTurn:
        t = self._types
        config = t.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            tools=[t.Tool(function_declarations=[t.FunctionDeclaration(**tool) for tool in tools])] if tools else None,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )
        problems: list[str] = []
        now = time.time()
        candidates = [m for m in self.models if self._blocked_until.get(m, 0) <= now]
        if not candidates:  # everything is marked exhausted: try them all again anyway
            candidates = list(self.models)
        for model in candidates:
            for attempt in range(self.max_retries + 1):
                try:
                    response = self._client.models.generate_content(model=model, contents=messages, config=config)
                    turn = self._parse(response)
                    turn.model = model
                    self.model = model
                    return turn
                except LLMError:
                    raise
                except Exception as exc:  # SDK raises several error classes; classify by message
                    message = str(exc)
                    kind = self._classify(message)
                    if kind == "daily_quota":
                        delay = self._retry_delay(message, 3600)
                        self._blocked_until[model] = time.time() + delay
                        problems.append(f"{model}: daily free-tier limit used up (resets in about {delay / 3600:.0f} h)")
                        log.warning("%s daily quota used up, switching model", model)
                        break
                    if kind == "model_missing":
                        self._blocked_until[model] = time.time() + 24 * 3600
                        problems.append(f"{model}: not available for this API key")
                        break
                    if kind == "fatal":
                        raise LLMError(f"Gemini request failed ({model}): {message[:300]}") from exc
                    if attempt >= self.max_retries:
                        problems.append(f"{model}: {'rate limited' if kind == 'rate_limit' else 'temporarily unavailable'}")
                        break
                    wait = min(self._retry_delay(message, 2 ** attempt * 2), 30)
                    log.warning("%s call failed (%s), retrying in %.0fs", model, kind, wait)
                    time.sleep(wait)
        raise LLMError("All Gemini models failed. " + "; ".join(problems) +
                       ". Wait and try again later, or put a different key / GEMINI_MODEL in .env.")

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
