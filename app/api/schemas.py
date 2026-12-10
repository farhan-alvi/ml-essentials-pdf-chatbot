"""Request / response models. /ask uses exactly the format given in the task."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import settings


class AskRequest(BaseModel):
    question: str = Field(..., description="The question about the book")

    @field_validator("question", mode="before")
    @classmethod
    def check_question(cls, value):
        if value is None:
            raise ValueError("question is required")
        if not isinstance(value, str):
            raise ValueError("question must be a string")
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        if len(value) > settings.max_question_chars:
            raise ValueError(f"question is too long (max {settings.max_question_chars} characters)")
        return value


class SourceOut(BaseModel):
    section: str
    page: int = Field(..., ge=1)
    type: Literal["text", "table", "figure", "formula"]
    label: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


class AskDetailedResponse(AskResponse):
    """Same as /ask plus what was retrieved, tool calls, timing and token use (for the web page)."""

    found: bool
    retrieved: list[dict]
    tool_calls: list[dict]
    timing_s: dict
    tokens: dict
    model: str


class ErrorResponse(BaseModel):
    detail: str
