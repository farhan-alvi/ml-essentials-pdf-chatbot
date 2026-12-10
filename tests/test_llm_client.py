"""The Gemini client switches models when a free daily quota is used up (no network: the
SDK client is replaced by a fake)."""

import pytest

from app.llm.client import GeminiClient, LLMError

DAILY = ("429 RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
         "'quotaValue': '20'}, {'retryDelay': '65023s'}")


class FakeModels:
    def __init__(self, behaviour):
        self.behaviour, self.calls = behaviour, []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        outcome = self.behaviour[model]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeResponse:
    usage_metadata = None
    prompt_feedback = None

    def __init__(self, text):
        from google.genai import types
        self.candidates = [types.Candidate(content=types.Content(role="model", parts=[types.Part.from_text(text=text)]))]


def make_client(behaviour):
    client = GeminiClient("test-key", "main", max_retries=1, fallback_models=["backup", "spare"])
    client._client = type("C", (), {"models": FakeModels(behaviour)})()
    return client


def test_switches_model_when_daily_quota_used_up():
    client = make_client({"main": RuntimeError(DAILY), "backup": FakeResponse("hello"), "spare": FakeResponse("x")})
    turn = client.generate("sys", [], [])
    assert turn.text == "hello" and turn.model == "backup"
    client.generate("sys", [], [])  # the exhausted model is skipped next time
    assert client._client.models.calls == ["main", "backup", "backup"]


def test_missing_model_is_skipped():
    client = make_client({"main": RuntimeError("404 NOT_FOUND"), "backup": FakeResponse("ok"), "spare": FakeResponse("x")})
    assert client.generate("sys", [], []).model == "backup"


def test_all_models_exhausted_gives_readable_error():
    client = make_client({m: RuntimeError(DAILY) for m in ("main", "backup", "spare")})
    with pytest.raises(LLMError, match="daily free-tier limit used up"):
        client.generate("sys", [], [])


def test_bad_request_is_not_retried():
    client = make_client({"main": RuntimeError("400 INVALID_ARGUMENT bad schema"), "backup": FakeResponse("x"), "spare": FakeResponse("x")})
    with pytest.raises(LLMError, match="INVALID_ARGUMENT"):
        client.generate("sys", [], [])
    assert client._client.models.calls == ["main"]


def test_missing_key_is_reported():
    with pytest.raises(LLMError, match="GEMINI_API_KEY is not set"):
        GeminiClient("", "main")
