"""Abstractive summarisation with a seq2seq transformer (BART / PEGASUS / T5).

Unlike the extractive engine, this one *writes new sentences*, which is what
makes the output read like a human wrote it rather than like a set of quotes
stitched together.

The model is loaded lazily on first use and cached for the process lifetime -
loading BART takes several seconds and ~1.5 GB of RAM, so it must never happen
per request.
"""

from __future__ import annotations

import threading
import time

from textSummarizer.entity import SummarizerConfig
from textSummarizer.logging import logger


class TransformersUnavailableError(RuntimeError):
    """Raised when torch/transformers are not installed or the model won't load."""


class AbstractiveSummarizer:
    """Thin, thread-safe wrapper around a Hugging Face summarisation model."""

    name = "abstractive"

    def __init__(self, config: SummarizerConfig) -> None:
        self.config = config
        self._tokenizer = None
        self._model = None
        self._device = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Availability and loading
    # ------------------------------------------------------------------
    @staticmethod
    def dependencies_available() -> bool:
        """True when torch and transformers can be imported."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception:
            return False
        return True

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _resolve_device(self) -> str:
        import torch

        requested = (self.config.device or "auto").lower()
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        return requested

    def load(self) -> None:
        """Load tokenizer and weights once, under a lock."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:  # another thread won the race
                return

            if not self.dependencies_available():
                raise TransformersUnavailableError(
                    "torch and transformers are required for abstractive "
                    "summarisation. Install them with: pip install -r requirements.txt"
                )

            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            source = str(self.config.local_model_path or self.config.model_name)
            started = time.perf_counter()
            logger.info("Loading summarisation model from %s ...", source)

            try:
                tokenizer = AutoTokenizer.from_pretrained(source)
                model = AutoModelForSeq2SeqLM.from_pretrained(source)
            except Exception as exc:  # network failure, bad path, OOM
                raise TransformersUnavailableError(
                    f"Could not load model '{source}': {exc}"
                ) from exc

            device = self._resolve_device()
            model.to(device)
            model.eval()

            if device == "cpu":
                # Keeps CPU inference from oversubscribing cores under uvicorn.
                torch.set_num_threads(max(1, (torch.get_num_threads() or 2) // 1))

            self._tokenizer = tokenizer
            self._model = model
            self._device = device

            logger.info(
                "Model ready on %s in %.1fs", device, time.perf_counter() - started
            )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def summarize_chunk(self, text: str, min_length: int, max_length: int) -> str:
        """Summarise one chunk that already fits inside the model's input window."""
        return self.summarize_batch([text], min_length, max_length)[0]

    def summarize_batch(
        self, texts: list[str], min_length: int, max_length: int
    ) -> list[str]:
        """Summarise several chunks in a single forward pass."""
        if not texts:
            return []

        self.load()
        import torch

        tokenizer = self._tokenizer
        model = self._model

        max_input = getattr(model.config, "max_position_embeddings", 1024)
        max_input = min(int(max_input or 1024), 1024)

        inputs = tokenizer(
            texts,
            max_length=max_input,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(self._device)

        # A summary longer than its source reads badly; cap it per batch.
        shortest_source = min(len(tokenizer.tokenize(t)) for t in texts)
        effective_max = max(16, min(int(max_length), max(24, shortest_source - 4)))
        effective_min = max(8, min(int(min_length), effective_max - 8))

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                min_length=effective_min,
                max_length=effective_max,
                num_beams=self.config.num_beams,
                length_penalty=self.config.length_penalty,
                no_repeat_ngram_size=self.config.no_repeat_ngram_size,
                early_stopping=self.config.early_stopping,
            )

        return [
            tokenizer.decode(sequence, skip_special_tokens=True,
                             clean_up_tokenization_spaces=True).strip()
            for sequence in generated
        ]


__all__ = ["AbstractiveSummarizer", "TransformersUnavailableError"]
