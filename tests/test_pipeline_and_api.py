"""Pipeline logic and API behaviour, using a scripted fake LLM (no network, no key)."""

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.llm.client import LLMError, ToolCall
from app.qa.pipeline import QAPipeline
from tests.conftest import FakeLLM


def test_answer_with_citations_maps_to_sources(index):
    llm = FakeLLM(["No. Ridge rarely sets weights to exactly zero; only lasso does [S1]."])
    result = QAPipeline(index, llm).ask("Does ridge regression set weights to exactly zero?")
    assert result.found
    assert "[S1]" not in result.answer
    assert result.sources and result.sources[0].section.startswith("3.5")


def test_calculation_uses_python_and_appends_working(index):
    llm = FakeLLM([[ToolCall("house_price_model", {"area_m2": 70, "age_years": 5})],
                   "The predicted price is $179,500 [S1]."])
    result = QAPipeline(index, llm).ask("House-price model: 70 m2, 5 years old. Price?")
    assert "40 + 2.1 × 70 − 1.5 × 5" in result.answer
    assert any(s.page == 16 for s in result.sources)
    assert result.debug["tool_calls"][0]["output"]["result"] == 179500


def test_tool_error_is_given_back_to_llm(index):
    llm = FakeLLM([[ToolCall("house_price_model", {"area_m2": "seventy"})],
                   [ToolCall("house_price_model", {"area_m2": 70, "age_years": 5})],
                   "It is $179,500 [S1]."])
    result = QAPipeline(index, llm).ask("House price for 70 m2 and 5 years?")
    assert "error" in result.debug["tool_calls"][0]["output"]
    assert "$179,500" in result.answer


def test_llm_says_idk_gives_empty_sources(index):
    llm = FakeLLM(["I don't know. The book does not cover this."])
    result = QAPipeline(index, llm).ask("Who invented the transformer architecture?")
    assert not result.found and result.sources == []


def test_off_topic_is_refused_without_calling_llm(index):
    llm = FakeLLM([])  # would raise IndexError if it were called
    result = QAPipeline(index, llm).ask("What is the capital of France?")
    assert result.answer.startswith("I don't know") and result.sources == []


@pytest.fixture
def client(index, monkeypatch):
    monkeypatch.setattr(main, "startup", lambda: None)  # skip real startup (no Gemini needed)
    with TestClient(main.app) as c:
        yield c


def use_llm(index, script):
    main.state.pipeline = QAPipeline(index, FakeLLM(script))


def test_ask_returns_exact_task_format(client, index):
    use_llm(index, ["Kernel SVM and k-NN are slow, see Table A.1.1 [S1]."])
    r = client.post("/ask", json={"question": "Which algorithms are slow to scale to big data?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"answer", "sources"}
    assert set(body["sources"][0]) == {"section", "page", "type", "label"}
    assert body["sources"][0] == {"section": "A.1 Algorithm Selection Guide", "page": 47,
                                  "type": "table", "label": "Table A.1.1"}


@pytest.mark.parametrize("payload, fragment", [
    ({"question": ""}, "must not be empty"),
    ({"question": "    "}, "must not be empty"),
    ({}, "Field required"),
    ({"question": 123}, "must be a string"),
    ({"question": "x" * 1001}, "too long"),
])
def test_ask_rejects_bad_input(client, payload, fragment):
    r = client.post("/ask", json=payload)
    assert r.status_code == 422 and fragment in r.json()["detail"]


def test_ask_rejects_invalid_json(client):
    r = client.post("/ask", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and "not valid JSON" in r.json()["detail"]


def test_llm_failure_gives_502(client, index):
    use_llm(index, [LLMError("quota exceeded")])
    r = client.post("/ask", json={"question": "What is ridge regression?"})
    assert r.status_code == 502 and "quota exceeded" in r.json()["detail"]


def test_no_index_gives_503(client):
    main.state.pipeline = None
    main.state.index_error = "PDF not found: book.pdf"
    r = client.post("/ask", json={"question": "What is ridge regression?"})
    assert r.status_code == 503 and "PDF not found" in r.json()["detail"]


def test_ingest_rejects_non_pdf_and_broken_pdf(client, index):
    use_llm(index, [])
    main.state.embedder = index.embedder
    r = client.post("/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and ".pdf" in r.json()["detail"]
    r = client.post("/ingest", files={"file": ("broken.pdf", b"%PDF-garbage", "application/pdf")})
    assert r.status_code == 400 and "Cannot read the PDF" in r.json()["detail"]
    r = client.post("/ingest", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert r.status_code == 400 and "empty" in r.json()["detail"]


@pytest.mark.parametrize("message, expected", [
    ("Hello", "Hello!"),
    ("good morning", "Hello!"),
    ("Thank you", "You're welcome"),
    ("okay thank you so much!", "You're welcome"),
    ("ok", "Great!"),
    ("bye", "Goodbye"),
    ("how are you?", "doing well"),
    ("what can you do?", "I'm a chatbot"),
])
def test_small_talk_gets_fitting_reply_without_sources(index, message, expected):
    result = QAPipeline(index, FakeLLM([])).ask(message)  # the LLM is never called
    assert expected in result.answer and result.sources == []


@pytest.mark.parametrize("question", ["thanks, what is ridge regression?", "ok so what is k-means",
                                      "What is the capital of France?", "help me with Table 3.5.1"])
def test_real_questions_are_not_small_talk(question):
    from app.qa.pipeline import small_talk_reply
    assert small_talk_reply(question) is None
