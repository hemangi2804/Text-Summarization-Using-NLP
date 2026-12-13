"""Stage 02 - Data Validation.

Each stage pipeline does the same three things: ask the configuration manager
for its config, hand it to the matching component, and run it.
"""

from __future__ import annotations

from textSummarizer.components.data_validation import DataValidation
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger

STAGE_NAME = "Data Validation Stage"


class DataValidationTrainingPipeline:
    def main(self) -> None:
        config = ConfigurationManager().get_data_validation_config()
        validation = DataValidation(config)
        validation.validate_all_files_exist()


if __name__ == "__main__":
    logger.info(">>>>>> stage %s started <<<<<<", STAGE_NAME)
    DataValidationTrainingPipeline().main()
    logger.info(">>>>>> stage %s completed <<<<<<", STAGE_NAME)
