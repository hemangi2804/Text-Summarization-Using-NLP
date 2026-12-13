"""Stage 03 - Data Transformation.

Each stage pipeline does the same three things: ask the configuration manager
for its config, hand it to the matching component, and run it.
"""

from __future__ import annotations

from textSummarizer.components.data_transformation import DataTransformation
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger

STAGE_NAME = "Data Transformation Stage"


class DataTransformationTrainingPipeline:
    def main(self) -> None:
        config = ConfigurationManager().get_data_transformation_config()
        transformation = DataTransformation(config)
        transformation.convert()


if __name__ == "__main__":
    logger.info(">>>>>> stage %s started <<<<<<", STAGE_NAME)
    DataTransformationTrainingPipeline().main()
    logger.info(">>>>>> stage %s completed <<<<<<", STAGE_NAME)
