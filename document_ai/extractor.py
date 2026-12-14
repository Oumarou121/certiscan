"""OCR and LayoutLMv3 inference for scanned attendance documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class OCRWord:
    text: str
    box: list[int]
    confidence: float


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def run_ocr(image: Image.Image) -> list[OCRWord]:
    """Run RapidOCR's learned detection/recognition models; boxes are 0..1000."""
    engine = _ocr_engine()
    result, _ = engine(image.convert("RGB"))
    if not result:
        return []
    width, height = image.size
    words: list[OCRWord] = []
    for points, text, confidence in result:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        box = [
            max(0, min(1000, int(min(xs) * 1000 / width))),
            max(0, min(1000, int(min(ys) * 1000 / height))),
            max(0, min(1000, int(max(xs) * 1000 / width))),
            max(0, min(1000, int(max(ys) * 1000 / height))),
        ]
        # RapidOCR returns line boxes. Split them into proportional word boxes
        # so LayoutLM receives a useful left-to-right reading order.
        tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        total = max(sum(len(token) for token in tokens), 1)
        cursor = box[0]
        for token in tokens:
            next_x = cursor + (box[2] - box[0]) * len(token) // total
            words.append(OCRWord(token, [cursor, box[1], max(cursor + 1, next_x), box[3]], float(confidence)))
            cursor = next_x
    return words


def image_from_bytes(content: bytes) -> Image.Image:
    return Image.open(BytesIO(content)).convert("RGB")


def predict_entities(
    image: Image.Image,
    words: list[OCRWord],
    processor: Any,
    model: Any,
    id2label: dict[int, str],
) -> list[dict[str, Any]]:
    """Classify OCR words with a fine-tuned LayoutLMv3 token tagger."""
    import torch

    if not words:
        return []
    batch = processor(
        images=image,
        text=[word.text for word in words],
        boxes=[word.box for word in words],
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.inference_mode():
        probabilities = model(**batch).logits.softmax(dim=-1)[0]

    # The installed LayoutLMv3 tokenizer is the slow tokenizer and does not
    # expose BatchEncoding.word_ids(). Recreate the same alignment from its
    # per-word BPE pieces; the first subword is the trained word-level label.
    pieces_by_word = [processor.tokenizer.tokenize(word.text) for word in words]
    content_word_ids = [
        word_index
        for word_index, pieces in enumerate(pieces_by_word)
        for _ in pieces
    ]
    sequence_length = int(batch["input_ids"].shape[1])
    word_ids: list[int | None] = [None, *content_word_ids[: max(sequence_length - 2, 0)], None]
    if len(word_ids) != sequence_length:
        raise ValueError(
            f"Tokenizer alignment mismatch: {len(word_ids)} word positions for "
            f"{sequence_length} model tokens"
        )
    entities: list[dict[str, Any]] = []
    seen: set[int] = set()
    for token_index, word_index in enumerate(word_ids):
        if word_index is None or word_index in seen or word_index >= len(words):
            continue
        seen.add(word_index)
        scores = probabilities[token_index]
        label_id = int(scores.argmax().item())
        label = id2label[label_id]
        if label == "O" or label.endswith("-O"):
            continue
        word = words[word_index]
        entities.append({
            "text": word.text,
            "label": label,
            "confidence": float(scores[label_id].item()),
            "ocr_confidence": word.confidence,
            "box": word.box,
        })
    return entities


ALIASES = {
    "name": ("nom", "name", "participant", "stagiaire", "attendee"),
    "training": ("formation", "course", "training", "atelier", "session"),
    "date": ("date", "jour"),
    "hours": ("heures", "hours", "durée", "duration", "volume horaire"),
}


def pair_form_fields(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair FUNSD QUESTION/ANSWER spans and map known attendance keys."""
    spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for token in entities:
        prefix, _, category = token["label"].partition("-")
        category = category.upper()
        if prefix == "B" or current is None or current["label"] != category:
            if current is not None:
                spans.append(current)
            current = {**token, "label": category, "_tokens": [token["text"]], "_scores": [token["confidence"]]}
        else:
            current["_tokens"].append(token["text"])
            current["_scores"].append(token["confidence"])
            current["box"] = [
                min(current["box"][0], token["box"][0]),
                min(current["box"][1], token["box"][1]),
                max(current["box"][2], token["box"][2]),
                max(current["box"][3], token["box"][3]),
            ]
    if current is not None:
        spans.append(current)
    for span in spans:
        span["text"] = " ".join(span.pop("_tokens"))
        scores = span.pop("_scores")
        span["confidence"] = sum(scores) / len(scores)
    questions = [e for e in spans if e["label"] == "QUESTION"]
    answers = [e for e in spans if e["label"] == "ANSWER"]
    pairs = []
    for answer in answers:
        ax, ay = (answer["box"][0] + answer["box"][2]) / 2, (answer["box"][1] + answer["box"][3]) / 2
        ranked = []
        for question in questions:
            qx, qy = (question["box"][0] + question["box"][2]) / 2, (question["box"][1] + question["box"][3]) / 2
            # Same-row and same-column neighbors receive higher weights.
            distance = abs(ax - qx) / 1000 + abs(ay - qy) / 650
            ranked.append((distance, question))
        question = min(ranked, key=lambda item: item[0])[1] if ranked else None
        key_text = question["text"] if question else ""
        normalized = re.sub(r"[^a-zà-ÿ]+", " ", key_text.lower()).strip()
        canonical = next((field for field, terms in ALIASES.items() if any(term in normalized for term in terms)), None)
        pairs.append({
            "key": key_text or None,
            "value": answer["text"],
            "field": canonical,
            "confidence": answer["confidence"],
            "value_box": answer["box"],
            "key_box": question["box"] if question else None,
        })
    return pairs
