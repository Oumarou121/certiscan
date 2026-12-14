"""Field-level exact-match evaluation on the bundled synthetic fixture set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .extractor import extract_records

FIELDS = ("name", "training", "date", "hours")


def score(gold: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = 0
    for field in FIELDS:
        g = [str(row[field]).casefold().strip() for row in gold]
        p = [str(row[field]).casefold().strip() for row in predicted]
        # Order is meaningful in attendance sheets; compare aligned rows.
        matched = sum(1 for a, b in zip(g, p) if a == b)
        tp += matched
        fp += len(p) - matched
        fn += len(g) - matched
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "eval.json"
    examples = json.loads(path.read_text(encoding="utf-8"))
    gold = [record for example in examples for record in example["records"]]
    predicted = [record for example in examples for record in extract_records(example["text"])]
    result = score(gold, predicted)
    print(json.dumps({"examples": len(examples), "records": len(gold), **result}, indent=2))


if __name__ == "__main__":
    main()
