"""Stage 04 - Model Trainer.

Each stage pipeline does the same three things: ask the configuration manager
for its config, hand it to the matching component, and run it.
"""

from __future__ import annotations

from textSummarizer.components.model_trainer import ModelTrainer
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger

STAGE_NAME = "Model Trainer Stage"


class ModelTrainerTrainingPipeline:
    def main(self) -> None:
        config = ConfigurationManager().get_model_trainer_config()
        trainer = ModelTrainer(config)
        trainer.train()


if __name__ == "__main__":
    logger.info(">>>>>> stage %s started <<<<<<", STAGE_NAME)
    ModelTrainerTrainingPipeline().main()
    logger.info(">>>>>> stage %s completed <<<<<<", STAGE_NAME)
