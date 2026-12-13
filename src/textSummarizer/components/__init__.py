"""Components: the classes that do the actual work, one concern each."""

from textSummarizer.components.document_loader import (
    DocumentError,
    ExtractedDocument,
    extract_text,
    extract_text_from_path,
)
from textSummarizer.components.extractive import ExtractiveSummarizer
from textSummarizer.components.summarizer import SummarizationService, SummaryResult
from textSummarizer.components.text_processing import chunk_text, split_sentences

__all__ = [
    "DocumentError",
    "ExtractedDocument",
    "extract_text",
    "extract_text_from_path",
    "ExtractiveSummarizer",
    "SummarizationService",
    "SummaryResult",
    "chunk_text",
    "split_sentences",
]
