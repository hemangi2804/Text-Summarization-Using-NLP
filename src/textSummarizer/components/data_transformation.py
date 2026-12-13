"""Stage 3 - turn raw dialogue/summary pairs into tokenised model inputs."""

from __future__ import annotations

from textSummarizer.entity import DataTransformationConfig
from textSummarizer.logging import logger


class DataTransformation:
    def __init__(self, config: DataTransformationConfig) -> None:
        self.config = config
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_name)
        return self._tokenizer

    def _to_features(self, batch: dict) -> dict:
        """Tokenise the source text and its reference summary."""
        source_key = "dialogue" if "dialogue" in batch else "document"
        target_key = "summary" if "summary" in batch else "highlights"

        model_inputs = self.tokenizer(
            batch[source_key],
            max_length=self.config.max_input_length,
            truncation=True,
        )
        labels = self.tokenizer(
            text_target=batch[target_key],
            max_length=self.config.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def convert(self) -> None:
        """Map the tokeniser over the dataset and save it to disk."""
        from datasets import load_from_disk

        dataset = load_from_disk(str(self.config.data_path))
        tokenized = dataset.map(self._to_features, batched=True)

        output_path = self.config.root_dir / self.config.data_path.name
        tokenized.save_to_disk(str(output_path))
        logger.info("Saved tokenised dataset to %s", output_path)
