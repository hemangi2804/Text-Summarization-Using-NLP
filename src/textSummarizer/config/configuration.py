"""The single place that reads YAML and hands out typed config objects.

No other module in the project opens ``config.yaml`` or ``params.yaml``.
Components ask this class for exactly the slice of configuration they need.
"""

from __future__ import annotations

import os
from pathlib import Path

from textSummarizer.constants import CONFIG_FILE_PATH, PARAMS_FILE_PATH
from textSummarizer.entity import (
    AppConfig,
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
    SummarizerConfig,
)
from textSummarizer.logging import logger
from textSummarizer.utils.common import create_directories, read_yaml


def _env_override(key: str, default):
    """Let environment variables win over YAML, for container deployments."""
    value = os.environ.get(key)
    return value if value not in (None, "") else default


class ConfigurationManager:
    """Reads the YAML files once and builds typed configs on demand."""

    def __init__(
        self,
        config_filepath: Path | str = CONFIG_FILE_PATH,
        params_filepath: Path | str = PARAMS_FILE_PATH,
    ) -> None:
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        create_directories([self.config.artifacts_root], verbose=False)

    # ------------------------------------------------------------------
    # Training pipeline stages
    # ------------------------------------------------------------------
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        cfg = self.config.data_ingestion
        create_directories([cfg.root_dir], verbose=False)
        return DataIngestionConfig(
            root_dir=Path(cfg.root_dir),
            source_url=cfg.source_url,
            local_data_file=Path(cfg.local_data_file),
            unzip_dir=Path(cfg.unzip_dir),
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        cfg = self.config.data_validation
        create_directories([cfg.root_dir], verbose=False)
        return DataValidationConfig(
            root_dir=Path(cfg.root_dir),
            status_file=Path(cfg.status_file),
            required_files=list(cfg.required_files),
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        cfg = self.config.data_transformation
        tok = self.params.TokenizerArguments
        create_directories([cfg.root_dir], verbose=False)
        return DataTransformationConfig(
            root_dir=Path(cfg.root_dir),
            data_path=Path(cfg.data_path),
            tokenizer_name=cfg.tokenizer_name,
            max_input_length=int(tok.max_input_length),
            max_target_length=int(tok.max_target_length),
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        cfg = self.config.model_trainer
        args = self.params.TrainingArguments
        create_directories([cfg.root_dir], verbose=False)
        return ModelTrainerConfig(
            root_dir=Path(cfg.root_dir),
            data_path=Path(cfg.data_path),
            model_checkpoint=cfg.model_checkpoint,
            num_train_epochs=float(args.num_train_epochs),
            warmup_steps=int(args.warmup_steps),
            per_device_train_batch_size=int(args.per_device_train_batch_size),
            per_device_eval_batch_size=int(args.per_device_eval_batch_size),
            weight_decay=float(args.weight_decay),
            logging_steps=int(args.logging_steps),
            eval_strategy=str(args.eval_strategy),
            save_steps=float(args.save_steps),
            gradient_accumulation_steps=int(args.gradient_accumulation_steps),
            learning_rate=float(args.learning_rate),
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        cfg = self.config.model_evaluation
        create_directories([cfg.root_dir], verbose=False)
        return ModelEvaluationConfig(
            root_dir=Path(cfg.root_dir),
            data_path=Path(cfg.data_path),
            model_path=Path(cfg.model_path),
            tokenizer_path=Path(cfg.tokenizer_path),
            metric_file_name=Path(cfg.metric_file_name),
        )

    # ------------------------------------------------------------------
    # Serving
    # ------------------------------------------------------------------
    def get_summarizer_config(self) -> SummarizerConfig:
        cfg = self.config.summarizer
        gen = self.params.GenerationArguments

        local_path = _env_override("TS_LOCAL_MODEL_PATH", cfg.local_model_path)
        presets = {
            name: {
                "min_length": int(values["min_length"]),
                "max_length": int(values["max_length"]),
            }
            for name, values in dict(gen.length_presets).items()
        }

        summarizer_config = SummarizerConfig(
            model_name=str(_env_override("TS_MODEL_NAME", cfg.model_name)),
            local_model_path=Path(local_path) if local_path else None,
            device=str(_env_override("TS_DEVICE", cfg.device)),
            engine=str(_env_override("TS_ENGINE", cfg.engine)),
            chunk_size_words=int(gen.chunk_size_words),
            chunk_overlap_words=int(gen.chunk_overlap_words),
            max_chunks=int(gen.max_chunks),
            length_presets=presets,
            num_beams=int(gen.num_beams),
            length_penalty=float(gen.length_penalty),
            no_repeat_ngram_size=int(gen.no_repeat_ngram_size),
            early_stopping=bool(gen.early_stopping),
        )
        logger.info(
            "Summarizer config: engine=%s model=%s device=%s",
            summarizer_config.engine,
            summarizer_config.model_name,
            summarizer_config.device,
        )
        return summarizer_config

    def get_app_config(self) -> AppConfig:
        cfg = self.config.app
        return AppConfig(
            title=str(cfg.title),
            description=str(cfg.description),
            version=str(cfg.version),
            host=str(_env_override("TS_HOST", cfg.host)),
            port=int(_env_override("TS_PORT", cfg.port)),
            max_upload_mb=int(cfg.max_upload_mb),
            allowed_origins=list(cfg.allowed_origins),
        )
