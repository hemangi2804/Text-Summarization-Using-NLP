"""Stage 5 - score the trained model with ROUGE and save the metrics."""

from __future__ import annotations

from textSummarizer.entity import ModelEvaluationConfig
from textSummarizer.logging import logger
from textSummarizer.utils.common import save_json


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig) -> None:
        self.config = config

    @staticmethod
    def _batches(items, batch_size: int):
        """Yield ``items`` in slices of ``batch_size``."""
        for start in range(0, len(items), batch_size):
            yield items[start : start + batch_size]

    def evaluate(self, sample_size: int = 200, batch_size: int = 4) -> dict:
        """Generate summaries for a held-out sample and compare to references."""
        import evaluate as hf_evaluate
        import torch
        from datasets import load_from_disk
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(str(self.config.tokenizer_path))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(self.config.model_path))
        model.to(device).eval()

        dataset = load_from_disk(str(self.config.data_path))["test"]
        dataset = dataset.select(range(min(sample_size, len(dataset))))

        source_key = "dialogue" if "dialogue" in dataset.column_names else "document"
        target_key = "summary" if "summary" in dataset.column_names else "highlights"

        rouge = hf_evaluate.load("rouge")
        sources = list(dataset[source_key])
        references = list(dataset[target_key])
        predictions: list[str] = []

        for batch in self._batches(sources, batch_size):
            inputs = tokenizer(
                batch, max_length=1024, truncation=True,
                padding="max_length", return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, length_penalty=0.8, num_beams=8, max_length=128
                )
            predictions.extend(
                tokenizer.decode(sequence, skip_special_tokens=True)
                for sequence in generated
            )

        scores = rouge.compute(predictions=predictions, references=references)
        metrics = {key: round(float(value), 4) for key, value in scores.items()}

        save_json(self.config.metric_file_name, metrics)
        logger.info("Evaluation metrics: %s", metrics)
        return metrics
