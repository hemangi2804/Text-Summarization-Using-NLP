"""The orchestrator that turns raw text into a finished, readable summary.

Pipeline for a single request::

    clean -> chunk -> summarise each chunk -> stitch -> (re-summarise) -> polish

The middle step is a map-reduce: every chunk is summarised independently (the
"map"), the pieces are joined, and if the joined result is still too long for
one readable summary it is summarised again (the "reduce"). That is what lets a
40-page document go through a model that only accepts 1024 tokens at a time.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from textSummarizer.components.abstractive import (
    AbstractiveSummarizer,
    TransformersUnavailableError,
)
from textSummarizer.components.extractive import ExtractiveSummarizer
from textSummarizer.components.text_processing import chunk_text, split_sentences
from textSummarizer.entity import SummarizerConfig
from textSummarizer.logging import logger
from textSummarizer.utils.common import clean_text, reading_time_minutes, word_count

#: Roughly how many words fit in one token budget unit, used to size the
#: extractive fallback so both engines produce comparable lengths.
_WORDS_PER_TOKEN = 0.75


@dataclass
class SummaryResult:
    """Everything the API returns about one summarisation."""

    summary: str
    engine: str
    length_preset: str
    output_format: str
    original_word_count: int
    summary_word_count: int
    compression_ratio: float
    original_reading_time: float
    summary_reading_time: float
    chunks_processed: int
    duration_seconds: float
    keywords: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "engine": self.engine,
            "length_preset": self.length_preset,
            "output_format": self.output_format,
            "stats": {
                "original_word_count": self.original_word_count,
                "summary_word_count": self.summary_word_count,
                "compression_ratio": self.compression_ratio,
                "original_reading_time_minutes": self.original_reading_time,
                "summary_reading_time_minutes": self.summary_reading_time,
                "chunks_processed": self.chunks_processed,
                "duration_seconds": self.duration_seconds,
            },
            "keywords": self.keywords,
            "warnings": self.warnings,
        }


def polish(text: str) -> str:
    """Tidy model output into something that reads like edited prose.

    Fixes the small artefacts seq2seq models leave behind: space before
    punctuation, a lowercase opening letter, missing terminal punctuation and
    duplicated sentences across chunk boundaries.
    """
    if not text:
        return ""

    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't")

    # Drop near-duplicate sentences produced by overlapping chunks.
    seen: set[str] = set()
    unique: list[str] = []
    for sentence in split_sentences(text):
        fingerprint = re.sub(r"[^a-z0-9 ]", "", sentence.lower())
        fingerprint = " ".join(fingerprint.split()[:12])
        if fingerprint and fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(sentence)

    text = " ".join(unique)

    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if text and text[-1] not in ".!?":
        text += "."
    return text


def as_bullets(text: str) -> str:
    """Render a summary as one Markdown bullet per sentence."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    return "\n".join(f"- {sentence.strip()}" for sentence in sentences)


class SummarizationService:
    """Chooses an engine, handles long input, and returns a polished summary."""

    def __init__(self, config: SummarizerConfig) -> None:
        self.config = config
        self.extractive = ExtractiveSummarizer()
        self.abstractive = AbstractiveSummarizer(config)
        self._resolved_engine: str | None = None

    # ------------------------------------------------------------------
    # Engine selection
    # ------------------------------------------------------------------
    def resolve_engine(self, requested: str | None = None) -> str:
        """Decide which engine to use for this request.

        ``auto`` prefers the transformer and silently falls back to TextRank
        when torch/transformers are missing, so the app always works.
        """
        choice = (requested or "auto").lower()

        # "auto" from the caller defers to whatever the deployment configured;
        # only when that is also "auto" do we pick the best engine available.
        if choice == "auto":
            choice = (self.config.engine or "auto").lower()

        if choice == "extractive":
            return "extractive"
        if choice == "abstractive":
            return "abstractive"

        if AbstractiveSummarizer.dependencies_available():
            return "abstractive"
        return "extractive"

    def health(self) -> dict:
        """Report which engines this process can actually serve."""
        abstractive_ready = AbstractiveSummarizer.dependencies_available()
        return {
            "status": "ok",
            "configured_engine": self.config.engine,
            "active_engine": self.resolve_engine(),
            "abstractive_available": abstractive_ready,
            "abstractive_model_loaded": self.abstractive.is_loaded,
            "extractive_available": True,
            "model_name": self.config.model_name,
            "device": self.config.device,
        }

    def warmup(self) -> bool:
        """Pre-load the transformer so the first real request is not slow."""
        if not AbstractiveSummarizer.dependencies_available():
            logger.info("Skipping warmup: transformers not installed.")
            return False
        try:
            self.abstractive.load()
            return True
        except TransformersUnavailableError as exc:
            logger.warning("Warmup failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def summarize(
        self,
        text: str,
        length: str = "medium",
        engine: str | None = None,
        output_format: str = "paragraph",
    ) -> SummaryResult:
        """Summarise ``text`` and return a :class:`SummaryResult`."""
        started = time.perf_counter()
        warnings: list[str] = []

        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("No readable text was provided.")

        preset = self.config.length_presets.get(
            length, self.config.length_presets.get("medium", {})
        )
        min_length = int(preset.get("min_length", 70))
        max_length = int(preset.get("max_length", 180))

        chosen = self.resolve_engine(engine)
        if engine in (None, "auto") and chosen == "extractive":
            warnings.append(
                "Transformer model unavailable - used the extractive engine, "
                "which selects key sentences instead of rewriting them."
            )

        original_words = word_count(cleaned)
        sentences = split_sentences(cleaned)

        # Very short input: summarising it would lose more than it saves.
        if original_words < 60 or len(sentences) < 3:
            warnings.append(
                "Input was too short to compress meaningfully; returned as-is."
            )
            summary = polish(cleaned)
            chunks_processed = 1
        elif chosen == "abstractive":
            try:
                summary, chunks_processed = self._summarize_abstractive(
                    cleaned, min_length, max_length
                )
            except TransformersUnavailableError as exc:
                logger.warning("Abstractive failed, falling back: %s", exc)
                warnings.append(f"Transformer unavailable ({exc}); used TextRank.")
                chosen = "extractive"
                summary, chunks_processed = self._summarize_extractive(
                    cleaned, max_length
                )
        else:
            summary, chunks_processed = self._summarize_extractive(cleaned, max_length)

        summary = polish(summary)
        if output_format == "bullets":
            summary = as_bullets(summary)

        summary_words = word_count(summary)
        return SummaryResult(
            summary=summary,
            engine=chosen,
            length_preset=length,
            output_format=output_format,
            original_word_count=original_words,
            summary_word_count=summary_words,
            compression_ratio=(
                round(1.0 - summary_words / original_words, 3)
                if original_words
                else 0.0
            ),
            original_reading_time=reading_time_minutes(cleaned),
            summary_reading_time=reading_time_minutes(summary),
            chunks_processed=chunks_processed,
            duration_seconds=round(time.perf_counter() - started, 2),
            keywords=self.extractive.keywords(cleaned, top_n=8),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Engine implementations
    # ------------------------------------------------------------------
    def _summarize_abstractive(
        self, text: str, min_length: int, max_length: int
    ) -> tuple[str, int]:
        """Map-reduce summarisation through the transformer."""
        chunks = chunk_text(
            text,
            chunk_size_words=self.config.chunk_size_words,
            overlap_words=self.config.chunk_overlap_words,
            max_chunks=self.config.max_chunks,
        )
        if not chunks:
            return "", 0

        if len(chunks) == 1:
            return (
                self.abstractive.summarize_chunk(chunks[0], min_length, max_length),
                1,
            )

        # MAP: give each chunk a share of the overall budget.
        per_chunk_max = max(40, min(140, int(max_length * 1.5 / len(chunks)) + 40))
        per_chunk_min = max(16, per_chunk_max // 3)

        partials: list[str] = []
        batch_size = 4
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            partials.extend(
                self.abstractive.summarize_batch(batch, per_chunk_min, per_chunk_max)
            )
            logger.info(
                "Summarised chunks %d-%d of %d",
                start + 1,
                min(start + batch_size, len(chunks)),
                len(chunks),
            )

        stitched = " ".join(part.strip() for part in partials if part.strip())

        # REDUCE: if the stitched draft still overruns the budget, condense it.
        if word_count(stitched) > max_length * _WORDS_PER_TOKEN * 1.4:
            logger.info("Reducing stitched draft of %d words", word_count(stitched))
            reduce_chunks = chunk_text(
                stitched,
                chunk_size_words=self.config.chunk_size_words,
                overlap_words=0,
                max_chunks=8,
            )
            reduced = self.abstractive.summarize_batch(
                reduce_chunks or [stitched], min_length, max_length
            )
            stitched = " ".join(reduced)

        return stitched, len(chunks)

    def _summarize_extractive(self, text: str, max_length: int) -> tuple[str, int]:
        """Pick a sentence count that matches the requested token budget."""
        sentences = split_sentences(text)
        target_words = max_length * _WORDS_PER_TOKEN
        average_sentence_words = max(
            8.0, word_count(text) / max(len(sentences), 1)
        )
        target_sentences = max(
            1, min(len(sentences), round(target_words / average_sentence_words))
        )
        return self.extractive.summarize(text, target_sentences), 1


__all__ = ["SummarizationService", "SummaryResult", "polish", "as_bullets"]
