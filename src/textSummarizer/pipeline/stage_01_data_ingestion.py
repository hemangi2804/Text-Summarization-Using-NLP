"""Stage 01 - Data Ingestion.

Each stage pipeline does the same three things: ask the configuration manager
for its config, hand it to the matching component, and run it.
"""

from __future__ import annotations

from textSummarizer.components.data_ingestion import DataIngestion
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger

STAGE_NAME = "Data Ingestion Stage"


class DataIngestionTrainingPipeline:
    def main(self) -> None:
        config = ConfigurationManager().get_data_ingestion_config()
        ingestion = DataIngestion(config)
        ingestion.download_file()
        ingestion.extract_zip_file()


if __name__ == "__main__":
    logger.info(">>>>>> stage %s started <<<<<<", STAGE_NAME)
    DataIngestionTrainingPipeline().main()
    logger.info(">>>>>> stage %s completed <<<<<<", STAGE_NAME)
