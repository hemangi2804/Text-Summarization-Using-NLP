"""Tests for the TextRank extractive engine."""

from __future__ import annotations

from textSummarizer.components.extractive import ExtractiveSummarizer
from textSummarizer.components.text_processing import split_sentences


def test_summary_is_shorter_than_source(sample_text):
    summarizer = ExtractiveSummarizer()
    summary = summarizer.summarize(sample_text, target_sentences=3)
    assert summary
    assert len(summary.split()) < len(sample_text.split())


def test_every_sentence_comes_from_the_source(sample_text):
    """Extractive output must never invent text."""
    summarizer = ExtractiveSummarizer()
    summary = summarizer.summarize(sample_text, target_sentences=4)
    originals = set(split_sentences(sample_text))
    assert all(sentence in originals for sentence in split_sentences(summary))


def test_respects_requested_sentence_count(sample_text):
    summarizer = ExtractiveSummarizer()
    summary = summarizer.summarize(sample_text, target_sentences=2)
    assert len(split_sentences(summary)) <= 2


def test_preserves_original_order(sample_text):
    summarizer = ExtractiveSummarizer()
    summary = summarizer.summarize(sample_text, target_sentences=4)
    originals = split_sentences(sample_text)
    positions = [originals.index(s) for s in split_sentences(summary) if s in originals]
    assert positions == sorted(positions)


def test_short_input_returned_whole():
    summarizer = ExtractiveSummarizer()
    text = "Only one sentence here."
    assert summarizer.summarize(text, target_sentences=5) == text


def test_handles_empty_input():
    assert ExtractiveSummarizer().summarize("", target_sentences=3) == ""


def test_keywords_are_relevant(sample_text):
    keywords = ExtractiveSummarizer().keywords(sample_text, top_n=8)
    assert keywords
    assert all(word.islower() for word in keywords)
    # Stopwords must never survive into the keyword list.
    assert "the" not in keywords and "and" not in keywords


def test_text_without_usable_words_does_not_crash():
    summarizer = ExtractiveSummarizer()
    result = summarizer.summarize("1. 2. 3. 4. 5. 6.", target_sentences=2)
    assert isinstance(result, str)
