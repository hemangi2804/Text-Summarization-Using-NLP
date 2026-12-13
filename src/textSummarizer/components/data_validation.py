"""Stage 2 - confirm the dataset looks the way the next stages expect."""

from __future__ import annotations

from textSummarizer.entity import DataValidationConfig
from textSummarizer.logging import logger


class DataValidation:
    def __init__(self, config: DataValidationConfig) -> None:
        self.config = config

    def validate_all_files_exist(self) -> bool:
        """Write a pass/fail status file and return the verdict."""
        dataset_dirs = [p.name for p in self.config.root_dir.parent.rglob("*") if p.is_dir()]
        missing = [name for name in self.config.required_files if name not in dataset_dirs]
        status = not missing

        self.config.status_file.parent.mkdir(parents=True, exist_ok=True)
        message = (
            "Validation status: True"
            if status
            else f"Validation status: False - missing {missing}"
        )
        self.config.status_file.write_text(message, encoding="utf-8")
        logger.info(message)
        return status
