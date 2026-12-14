"""Fine-tune LayoutLMv3 on FUNSD form entities and report held-out entity F1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (AutoProcessor, LayoutLMv3ForTokenClassification,
                          Trainer, TrainingArguments, default_data_collator)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/layoutlmv3-base")
    parser.add_argument('--model-source', default='')
    parser.add_argument("--dataset", default="nielsr/funsd-layoutlmv3")
    parser.add_argument("--output", default="artifacts/layoutlmv3-funsd")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    dataset = load_dataset(args.dataset)
    label_names = dataset["train"].features["ner_tags"].feature.names
    id2label = dict(enumerate(label_names))
    label2id = {label: idx for idx, label in id2label.items()}
    processor = AutoProcessor.from_pretrained(args.model, apply_ocr=False)

    def encode(example):
        image = example["image"].convert("RGB")
        encoded = processor(
            images=image,
            text=example["tokens"],
            boxes=example["bboxes"],
            word_labels=example["ner_tags"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
            return_tensors="pt",
        )
        # Dataset.map stores one example per row; remove the processor's batch axis.
        return {key: value.squeeze(0).tolist() for key, value in encoded.items()}

    train_raw = dataset["train"]
    if args.max_train_samples:
        train_raw = train_raw.select(range(min(args.max_train_samples, len(train_raw))))
    split = train_raw.train_test_split(test_size=0.12, seed=42)
    train_ds = split["train"].map(encode, remove_columns=split["train"].column_names)
    valid_ds = split["test"].map(encode, remove_columns=split["test"].column_names)
    test_ds = dataset["test"].map(encode, remove_columns=dataset["test"].column_names)

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.model, num_labels=len(label_names), id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    def compute_metrics(eval_prediction):
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=-1)
        true_sequences, pred_sequences = [], []
        token_correct = token_total = 0
        for predicted_row, label_row in zip(predictions, labels):
            true_labels, predicted_labels = [], []
            for pred_id, true_id in zip(predicted_row, label_row):
                if true_id == -100:
                    continue
                true_labels.append(id2label[int(true_id)])
                predicted_labels.append(id2label[int(pred_id)])
                token_correct += int(pred_id == true_id)
                token_total += 1
            true_sequences.append(true_labels)
            pred_sequences.append(predicted_labels)
        return {
            "entity_precision": precision_score(true_sequences, pred_sequences),
            "entity_recall": recall_score(true_sequences, pred_sequences),
            "entity_f1": f1_score(true_sequences, pred_sequences),
            "token_accuracy": token_correct / max(token_total, 1),
        }

    training_args = TrainingArguments(
        output_dir=args.output,
        learning_rate=3e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_steps=10,
        seed=42,
        fp16=torch.cuda.is_available(),
        report_to="none",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="entity_f1",
        greater_is_better=True,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=processor,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    Path(args.output).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output)
    processor.save_pretrained(args.output)
    metrics.update({
        "dataset": args.dataset,
        "base_model": args.model_source or args.model,
        "model_path": args.model,
        "labels": label_names,
        "epochs": args.epochs,
        "seed": 42,
        "train_documents": len(train_ds),
        "validation_documents": len(valid_ds),
        "test_documents": len(test_ds),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    })
    Path(args.output, "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
