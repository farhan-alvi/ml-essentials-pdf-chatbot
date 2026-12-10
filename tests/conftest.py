"""Shared test fixtures.

The real book index is built once per test session (no LLM needed). LLM behaviour is
tested with a scripted fake model, so the tests are fast, free and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from app.config import settings
from app.ingest.build_index import load_or_build
from app.ingest.chunker import make_chunks
from app.ingest.extract import extract_book
from app.llm.client import LLMTurn, ToolCall
from app.retrieval.index import Embedder


@pytest.fixture(scope="session")
def elements(tmp_path_factory):
    figures = tmp_path_factory.mktemp("figures")
    return extract_book(settings.pdf_path, Path(figures), settings.figure_descriptions_path)


@pytest.fixture(scope="session")
def chunks(elements):
    return make_chunks(elements)


@pytest.fixture(scope="session")
def index():
    return load_or_build(Embedder(settings.embedding_model))


@dataclass
class FakeLLM:
    """Replays scripted turns. Each item is either text or a list of ToolCall."""

    script: list
    model: str = "fake"
    seen_prompts: list = field(default_factory=list)

    def user_message(self, text):
        self.seen_prompts.append(text)
        return {"role": "user", "text": text}

    def tool_results_message(self, results):
        return {"role": "tool", "results": [(c.name, r) for c, r in results]}

    def generate(self, system, messages, tools):
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, list):
            return LLMTurn(tool_calls=step, raw_content={"role": "model"}, input_tokens=10, output_tokens=5)
        return LLMTurn(text=step, raw_content={"role": "model"}, input_tokens=10, output_tokens=5)


@pytest.fixture
def fake_llm_factory():
    return FakeLLM


__all__ = ["FakeLLM", "ToolCall"]
