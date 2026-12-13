"""Stage 05 - Model Evaluation.

Each stage pipeline does the same three things: ask the configuration manager
for its config, hand it to the matching component, and run it.
"""

from __future__ import annotations

from textSummarizer.components.model_evaluation import ModelEvaluation
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger

STAGE_NAME = "Model Evaluation Stage"


class ModelEvaluationTrainingPipeline:
    def main(self) -> None:
        config = ConfigurationManager().get_model_evaluation_config()
        evaluation = ModelEvaluation(config)
        evaluation.evaluate()


if __name__ == "__main__":
    logger.info(">>>>>> stage %s started <<<<<<", STAGE_NAME)
    ModelEvaluationTrainingPipeline().main()
    logger.info(">>>>>> stage %s completed <<<<<<", STAGE_NAME)
