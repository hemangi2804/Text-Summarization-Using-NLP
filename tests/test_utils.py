"""Tests for the shared helpers."""

from __future__ import annotations

import pytest

from textSummarizer.utils.common import (
    ConfigBox,
    clean_text,
    read_yaml,
    reading_time_minutes,
    word_count,
)


def test_configbox_attribute_access():
    box = ConfigBox({"a": 1, "nested": {"b": 2}})
    assert box.a == 1
    assert box.nested.b == 2


def test_configbox_missing_key_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = ConfigBox({}).nope


def test_clean_text_joins_hyphenated_line_breaks():
    assert "summarization" in clean_text("summari-\nzation works")


def test_clean_text_collapses_spaces():
    assert clean_text("a     b\t\tc") == "a b c"


def test_clean_text_preserves_paragraphs():
    assert clean_text("one\n\n\n\n\ntwo") == "one\n\ntwo"


def test_clean_text_handles_empty():
    assert clean_text("") == ""


def test_word_and_reading_time():
    assert word_count("one two three") == 3
    assert reading_time_minutes(" ".join(["w"] * 400), words_per_minute=200) == 2.0


def test_read_yaml_missing_file():
    with pytest.raises(FileNotFoundError):
        read_yaml("does/not/exist.yaml")


def test_read_project_config():
    config = read_yaml("config/config.yaml")
    assert config.summarizer.model_name
    assert config.app.port


def test_clean_text_folds_soft_line_wraps():
    """A PDF wraps every visual line; those newlines are not paragraph breaks."""
    extracted = "The quick brown fox\njumps over the lazy dog."
    assert clean_text(extracted) == "The quick brown fox jumps over the lazy dog."


def test_clean_text_keeps_paragraph_breaks_while_folding_wraps():
    extracted = "First line\nwrapped here.\n\nSecond paragraph\nalso wrapped."
    assert clean_text(extracted) == "First line wrapped here.\n\nSecond paragraph also wrapped."


def test_clean_text_normalises_windows_newlines():
    assert clean_text("one\r\ntwo") == "one two"
