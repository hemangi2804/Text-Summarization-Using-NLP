"""Typed configuration objects.

Each dataclass is the *shape* of one slice of configuration. The configuration
layer builds these from YAML so that components receive validated, typed
objects instead of loose dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    """Where the training dataset comes from and where it lands."""

    root_dir: Path
    source_url: str
    local_data_file: Path
    unzip_dir: Path


@dataclass(frozen=True)
class DataValidationConfig:
    """Which files must exist for the dataset to count as valid."""

    root_dir: Path
    status_file: Path
    required_files: list[str]


@dataclass(frozen=True)
class DataTransformationConfig:
    """Tokenisation settings for turning raw text into model inputs."""

    root_dir: Path
    data_path: Path
    tokenizer_name: str
    max_input_length: int
    max_target_length: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    """Fine-tuning hyperparameters."""

    root_dir: Path
    data_path: Path
    model_checkpoint: str
    num_train_epochs: float
    warmup_steps: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    weight_decay: float
    logging_steps: int
    eval_strategy: str
    save_steps: float
    gradient_accumulation_steps: int
    learning_rate: float


@dataclass(frozen=True)
class ModelEvaluationConfig:
    """Where to find the trained model and where to write metrics."""

    root_dir: Path
    data_path: Path
    model_path: Path
    tokenizer_path: Path
    metric_file_name: Path


@dataclass(frozen=True)
class SummarizerConfig:
    """Everything the inference engine needs at runtime."""

    model_name: str
    local_model_path: Path | None
    device: str
    engine: str
    chunk_size_words: int
    chunk_overlap_words: int
    max_chunks: int
    length_presets: dict = field(default_factory=dict)
    num_beams: int = 4
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 3
    early_stopping: bool = True


@dataclass(frozen=True)
class AppConfig:
    """Web-layer settings."""

    title: str
    description: str
    version: str
    host: str
    port: int
    max_upload_mb: int
    allowed_origins: list[str]
