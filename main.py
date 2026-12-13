"""Training entry point: runs the five pipeline stages in order.

    python main.py              # run every stage
    python main.py --stage 3    # run only stage 3
    python main.py --from 3     # run stage 3 onwards

Serving the API needs none of this - it is only for fine-tuning your own model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from textSummarizer.logging import logger  # noqa: E402
from textSummarizer.pipeline.stage_01_data_ingestion import (  # noqa: E402
    DataIngestionTrainingPipeline,
)
from textSummarizer.pipeline.stage_02_data_validation import (  # noqa: E402
    DataValidationTrainingPipeline,
)
from textSummarizer.pipeline.stage_03_data_transformation import (  # noqa: E402
    DataTransformationTrainingPipeline,
)
from textSummarizer.pipeline.stage_04_model_trainer import (  # noqa: E402
    ModelTrainerTrainingPipeline,
)
from textSummarizer.pipeline.stage_05_model_evaluation import (  # noqa: E402
    ModelEvaluationTrainingPipeline,
)

STAGES = [
    ("Data Ingestion", DataIngestionTrainingPipeline),
    ("Data Validation", DataValidationTrainingPipeline),
    ("Data Transformation", DataTransformationTrainingPipeline),
    ("Model Trainer", ModelTrainerTrainingPipeline),
    ("Model Evaluation", ModelEvaluationTrainingPipeline),
]


def run_stage(index: int) -> None:
    """Run a single stage by its 1-based number."""
    name, pipeline_class = STAGES[index - 1]
    logger.info(">>>>>> stage %d/%d: %s started <<<<<<", index, len(STAGES), name)
    try:
        pipeline_class().main()
    except Exception:
        logger.exception(">>>>>> stage %s FAILED <<<<<<", name)
        raise
    logger.info(">>>>>> stage %d/%d: %s completed <<<<<<", index, len(STAGES), name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the training pipeline.")
    parser.add_argument("--stage", type=int, choices=range(1, len(STAGES) + 1),
                        help="Run only this stage.")
    parser.add_argument("--from", dest="from_stage", type=int,
                        choices=range(1, len(STAGES) + 1),
                        help="Run from this stage to the end.")
    args = parser.parse_args()

    if args.stage:
        run_stage(args.stage)
        return

    start = args.from_stage or 1
    for index in range(start, len(STAGES) + 1):
        run_stage(index)

    logger.info("All stages completed. Point config/config.yaml's "
                "summarizer.local_model_path at artifacts/model_trainer/model "
                "to serve your fine-tuned weights.")


if __name__ == "__main__":
    main()
