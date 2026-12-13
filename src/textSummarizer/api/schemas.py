"""Request and response models.

Pydantic validates incoming JSON against these, so malformed requests are
rejected with a clear 422 before any model code runs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

LengthPreset = Literal["short", "medium", "long"]
EngineChoice = Literal["auto", "abstractive", "extractive"]
OutputFormat = Literal["paragraph", "bullets"]


class SummarizeRequest(BaseModel):
    """A request to summarise pasted text."""

    text: str = Field(..., min_length=1, max_length=400_000,
                      description="The text to summarise.")
    length: LengthPreset = Field("medium", description="How long the summary should be.")
    engine: EngineChoice = Field("auto", description="Which summarisation engine to use.")
    output_format: OutputFormat = Field("paragraph", description="Paragraph or bullets.")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty or only whitespace.")
        return value

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Paste a long article here ...",
                "length": "medium",
                "engine": "auto",
                "output_format": "paragraph",
            }
        }
    }


class SummaryStats(BaseModel):
    original_word_count: int
    summary_word_count: int
    compression_ratio: float
    original_reading_time_minutes: float
    summary_reading_time_minutes: float
    chunks_processed: int
    duration_seconds: float


class SummarizeResponse(BaseModel):
    summary: str
    engine: str
    length_preset: str
    output_format: str
    stats: SummaryStats
    keywords: list[str] = []
    warnings: list[str] = []
    source: dict | None = None


class HealthResponse(BaseModel):
    status: str
    configured_engine: str
    active_engine: str
    abstractive_available: bool
    abstractive_model_loaded: bool
    extractive_available: bool
    model_name: str
    device: str
    version: str


class ErrorResponse(BaseModel):
    detail: str
