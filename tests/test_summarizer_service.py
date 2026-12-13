"""Tests for the orchestration layer and its post-processing."""

from __future__ import annotations

import pytest

from textSummarizer.components.summarizer import (
    SummarizationService,
    as_bullets,
    polish,
)
from textSummarizer.config.configuration import ConfigurationManager


@pytest.fixture(scope="module")
def service() -> SummarizationService:
    config = ConfigurationManager().get_summarizer_config()
    return SummarizationService(config)


def test_polish_capitalises_and_terminates():
    assert polish("hello world") == "Hello world."


def test_polish_fixes_spacing_before_punctuation():
    assert polish("Hello , world .") == "Hello, world."


def test_polish_removes_duplicate_sentences():
    text = "The cat sat on the mat. The cat sat on the mat. Then it left."
    result = polish(text)
    assert result.count("The cat sat on the mat") == 1


def test_polish_handles_empty():
    assert polish("") == ""


def test_as_bullets_formats_each_sentence():
    bullets = as_bullets("First point. Second point. Third point.")
    lines = bullets.split("\n")
    assert len(lines) == 3
    assert all(line.startswith("- ") for line in lines)


def test_extractive_summarise_returns_stats(service, sample_text):
    result = service.summarize(sample_text, length="short", engine="extractive")
    assert result.summary
    assert result.engine == "extractive"
    assert result.original_word_count > result.summary_word_count
    assert 0.0 < result.compression_ratio < 1.0
    assert result.duration_seconds >= 0.0


def test_length_presets_differ(service, sample_text):
    short = service.summarize(sample_text, length="short", engine="extractive")
    long_ = service.summarize(sample_text, length="long", engine="extractive")
    assert short.summary_word_count <= long_.summary_word_count


def test_bullet_output_format(service, sample_text):
    result = service.summarize(
        sample_text, length="short", engine="extractive", output_format="bullets"
    )
    assert result.summary.startswith("- ")
    assert result.output_format == "bullets"


def test_blank_input_raises(service):
    with pytest.raises(ValueError):
        service.summarize("   ", engine="extractive")


def test_very_short_input_is_flagged(service):
    result = service.summarize("A short sentence. Another one.", engine="extractive")
    assert result.warnings
    assert any("too short" in warning.lower() for warning in result.warnings)


def test_engine_resolution(service):
    assert service.resolve_engine("extractive") == "extractive"
    assert service.resolve_engine("abstractive") == "abstractive"
    assert service.resolve_engine("auto") in {"abstractive", "extractive"}


def test_health_reports_engines(service):
    health = service.health()
    assert health["status"] == "ok"
    assert health["extractive_available"] is True
    assert "model_name" in health


def test_result_serialises_to_dict(service, sample_text):
    payload = service.summarize(sample_text, engine="extractive").to_dict()
    assert set(payload) >= {"summary", "engine", "stats", "keywords", "warnings"}
    assert "original_word_count" in payload["stats"]
