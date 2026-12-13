"""Pipelines: thin conductors that wire configuration to components."""

from textSummarizer.pipeline.prediction import (
    PredictionPipeline,
    get_prediction_pipeline,
)

__all__ = ["PredictionPipeline", "get_prediction_pipeline"]
