"""Sentence splitting and chunking - no external NLP downloads required.

Transformer summarisers have a hard input limit (1024 tokens for BART). Real
documents are far longer, so long text is split into overlapping, sentence-
aligned chunks before it reaches a model.
"""

from __future__ import annotations

import re

# Words that end in a period but almost never end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg",
    "ie", "fig", "no", "vol", "inc", "ltd", "co", "corp", "dept", "univ",
    "approx", "al", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "p", "pp", "ch", "ed", "est", "min", "max",
}

# Split after . ! ? (plus any closing quote/bracket) followed by whitespace.
_BOUNDARY_RE = re.compile(r'(?<=[.!?])["\'”’)\]]*\s+')

# A lone capital letter + period, e.g. the "J." in "J. R. R. Tolkien".
_INITIAL_RE = re.compile(r"\b[A-Z]\.$")

# Trailing decimal number such as "3.14" or a numbered list marker "1."
_NUMBER_RE = re.compile(r"\b\d+\.$")

_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def _ends_with_abbreviation(fragment: str) -> bool:
    """True when ``fragment`` ends in something that only looks like a full stop."""
    stripped = fragment.rstrip()
    if not stripped.endswith("."):
        return False
    if _INITIAL_RE.search(stripped) or _NUMBER_RE.search(stripped):
        return True
    last_word = re.split(r"[\s(\[\"']", stripped)[-1]
    return last_word[:-1].lower().strip(".") in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences.

    A regex pass proposes boundaries, then fragments that were cut after an
    abbreviation, an initial or a decimal number are glued back together.
    """
    if not text or not text.strip():
        return []

    sentences: list[str] = []
    for paragraph in _PARAGRAPH_RE.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        buffer = ""
        for fragment in _BOUNDARY_RE.split(paragraph):
            fragment = fragment.strip()
            if not fragment:
                continue
            buffer = f"{buffer} {fragment}".strip() if buffer else fragment
            if not _ends_with_abbreviation(buffer):
                sentences.append(buffer)
                buffer = ""
        if buffer:
            sentences.append(buffer)

    return [s for s in sentences if s.strip()]


def chunk_text(
    text: str,
    chunk_size_words: int = 700,
    overlap_words: int = 60,
    max_chunks: int = 40,
) -> list[str]:
    """Break ``text`` into sentence-aligned chunks of roughly ``chunk_size_words``.

    Consecutive chunks share ``overlap_words`` of trailing context so a thought
    split across a boundary still appears whole in at least one chunk.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        # A single sentence longer than the budget gets its own chunk.
        if sentence_words >= chunk_size_words:
            if current:
                chunks.append(" ".join(current))
                current, current_words = [], 0
            chunks.append(sentence)
            continue

        if current_words + sentence_words > chunk_size_words and current:
            chunks.append(" ".join(current))
            # Carry the tail of this chunk into the next one as overlap.
            tail: list[str] = []
            tail_words = 0
            for previous in reversed(current):
                previous_words = len(previous.split())
                if tail_words + previous_words > overlap_words:
                    break
                tail.insert(0, previous)
                tail_words += previous_words
            current = tail
            current_words = tail_words

        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(" ".join(current))

    if len(chunks) > max_chunks:
        chunks = chunks[:max_chunks]

    return chunks


def truncate_words(text: str, limit: int) -> str:
    """Return at most ``limit`` words from ``text``."""
    words = text.split()
    return " ".join(words[:limit]) if len(words) > limit else text


__all__ = ["split_sentences", "chunk_text", "truncate_words"]
