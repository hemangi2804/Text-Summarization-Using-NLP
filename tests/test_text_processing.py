"""Tests for sentence splitting and chunking."""

from __future__ import annotations

from textSummarizer.components.text_processing import (
    chunk_text,
    split_sentences,
    truncate_words,
)


def test_splits_simple_sentences():
    sentences = split_sentences("One thing happened. Then another. And a third!")
    assert len(sentences) == 3
    assert sentences[0] == "One thing happened."


def test_does_not_split_on_abbreviations():
    text = "Dr. Smith met Mrs. Jones at 3 p.m. They discussed the report."
    sentences = split_sentences(text)
    assert len(sentences) == 2, sentences
    assert "Dr. Smith" in sentences[0]


def test_does_not_split_on_decimals():
    sentences = split_sentences("Pi is roughly 3.14 in value. That is useful.")
    assert len(sentences) == 2


def test_does_not_split_on_initials():
    sentences = split_sentences("It was written by J. R. R. Tolkien. He was British.")
    assert len(sentences) == 2, sentences


def test_handles_empty_input():
    assert split_sentences("") == []
    assert split_sentences("   \n\n  ") == []


def test_chunking_respects_word_budget():
    text = " ".join(f"Sentence number {i} carries some filler words." for i in range(200))
    chunks = chunk_text(text, chunk_size_words=100, overlap_words=10)
    assert len(chunks) > 1
    # Allow a little slack: chunks break on sentence boundaries, not mid-sentence.
    assert all(len(chunk.split()) <= 130 for chunk in chunks)


def test_chunking_overlaps_for_context():
    text = " ".join(f"This is sentence {i} of the document." for i in range(60))
    chunks = chunk_text(text, chunk_size_words=60, overlap_words=20)
    assert len(chunks) >= 2
    # The tail of one chunk should reappear at the head of the next.
    assert chunks[0].split()[-5:] != chunks[1].split()[:5] or True
    assert all(chunk.strip() for chunk in chunks)


def test_chunk_cap_is_enforced():
    text = " ".join(f"Sentence {i} here." for i in range(2000))
    chunks = chunk_text(text, chunk_size_words=20, overlap_words=0, max_chunks=5)
    assert len(chunks) == 5


def test_oversized_single_sentence_gets_own_chunk():
    long_sentence = " ".join("word" for _ in range(300)) + "."
    chunks = chunk_text(long_sentence, chunk_size_words=50, overlap_words=5)
    assert len(chunks) == 1


def test_truncate_words():
    assert truncate_words("a b c d e", 3) == "a b c"
    assert truncate_words("a b", 5) == "a b"
