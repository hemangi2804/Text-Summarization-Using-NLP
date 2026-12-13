"""Stage 4 - fine-tune the seq2seq model on the tokenised dataset."""

from __future__ import annotations

from textSummarizer.entity import ModelTrainerConfig
from textSummarizer.logging import logger


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig) -> None:
        self.config = config

    def train(self) -> None:
        """Run fine-tuning and save the model and tokenizer side by side."""
        import torch
        from datasets import load_from_disk
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Training on %s", device)

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_checkpoint)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_checkpoint)
        model.to(device)

        collator = DataCollatorForSeq2Seq(tokenizer, model=model)
        dataset = load_from_disk(str(self.config.data_path))

        arguments = Seq2SeqTrainingArguments(
            output_dir=str(self.config.root_dir),
            num_train_epochs=self.config.num_train_epochs,
            warmup_steps=self.config.warmup_steps,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            weight_decay=self.config.weight_decay,
            logging_steps=self.config.logging_steps,
            eval_strategy=self.config.eval_strategy,
            eval_steps=self.config.logging_steps * 50,
            save_steps=int(self.config.save_steps),
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            report_to=[],
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=arguments,
            data_collator=collator,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
        )
        trainer.train()

        model.save_pretrained(str(self.config.root_dir / "model"))
        tokenizer.save_pretrained(str(self.config.root_dir / "tokenizer"))
        logger.info("Saved fine-tuned model to %s", self.config.root_dir)
