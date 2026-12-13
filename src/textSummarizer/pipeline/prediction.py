"""The inference entry point used by the API, the CLI and the tests.

The service is expensive to build (it owns the loaded model), so one instance
is shared process-wide through :func:`get_prediction_pipeline`.
"""

from __future__ import annotations

import threading

from textSummarizer.components.summarizer import SummarizationService, SummaryResult
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger

_instance: PredictionPipeline | None = None
_instance_lock = threading.Lock()


class PredictionPipeline:
    """Wraps :class:`SummarizationService` with configuration loading."""

    def __init__(self) -> None:
        config = ConfigurationManager().get_summarizer_config()
        self.service = SummarizationService(config)
        logger.info("Prediction pipeline initialised.")

    def predict(
        self,
        text: str,
        length: str = "medium",
        engine: str | None = None,
        output_format: str = "paragraph",
    ) -> SummaryResult:
        """Summarise ``text``; see :meth:`SummarizationService.summarize`."""
        return self.service.summarize(
            text, length=length, engine=engine, output_format=output_format
        )

    def health(self) -> dict:
        return self.service.health()

    def warmup(self) -> bool:
        return self.service.warmup()


def get_prediction_pipeline() -> PredictionPipeline:
    """Return the process-wide pipeline, creating it on first call."""
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = PredictionPipeline()
    return _instance


__all__ = ["PredictionPipeline", "get_prediction_pipeline"]
