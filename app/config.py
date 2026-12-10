"""Central configuration. Every value can be overridden with an environment variable
(or a line in the .env file at the project root)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _path(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else ROOT_DIR / value


@dataclass(frozen=True)
class Settings:
    # --- source document ---------------------------------------------------
    pdf_path: Path = field(default_factory=lambda: _path("PDF_PATH", "data/pdf/Machine_Learning_Essentials.pdf"))
    figure_descriptions_path: Path = field(
        default_factory=lambda: _path("FIGURE_DESCRIPTIONS_PATH", "data/figure_descriptions.json")
    )
    figures_dir: Path = field(default_factory=lambda: _path("FIGURES_DIR", "data/figures"))
    processed_dir: Path = field(default_factory=lambda: _path("PROCESSED_DIR", "data/processed"))
    index_dir: Path = field(default_factory=lambda: _path("INDEX_DIR", "data/index"))

    # --- retrieval ---------------------------------------------------------
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    top_k: int = int(os.getenv("TOP_K", "8"))

    # --- LLM ---------------------------------------------------------------
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    # tried in order when the main model's free daily quota is used up or it is unavailable
    gemini_fallback_models: tuple[str, ...] = tuple(
        m.strip() for m in os.getenv(
            "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.1-flash-lite,gemini-2.5-flash-lite"
        ).split(",") if m.strip()
    )
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "60"))
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))

    # --- API ---------------------------------------------------------------
    max_question_chars: int = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))


settings = Settings()
