"""Lazy-loaded OCR + LayoutLMv3 inference service."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from .extractor import image_from_bytes, pair_form_fields, predict_entities, run_ocr


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any, dict[int, str]]:
    import torch
    from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

    model_path = os.environ.get("DOCAI_MODEL_PATH", "artifacts/layoutlmv3-funsd")
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {model_path}. Run: "
            "python -m document_ai.train_layoutlmv3"
        )
    processor = AutoProcessor.from_pretrained(model_path, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(model_path)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    return processor, model, id2label


def extract_document(content: bytes) -> dict[str, Any]:
    image = image_from_bytes(content)
    words = run_ocr(image)
    processor, model, id2label = load_model()
    entities = predict_entities(image, words, processor, model, id2label)
    pairs = pair_form_fields(entities)
    fields: dict[str, dict[str, Any] | None] = {key: None for key in ("name", "training", "date", "hours")}
    for pair in pairs:
        field = pair.get("field")
        if field and (fields[field] is None or pair["confidence"] > fields[field]["confidence"]):
            fields[field] = {"value": pair["value"], "confidence": pair["confidence"]}
    missing = [field for field, value in fields.items() if value is None]
    return {
        "fields": fields,
        "field_pairs": pairs,
        "entities": entities,
        "ocr_text": " ".join(word.text for word in words),
        "missing_fields": missing,
        "certificate_ready": not missing,
        "human_review_required": True,
    }
