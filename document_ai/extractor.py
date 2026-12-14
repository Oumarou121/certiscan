"""OCR wrapper and transparent, format-specific field extraction rules."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

DATE = r"\d{1,2}[/-]\d{1,2}[/-]\d{4}"
RECORD = re.compile(
    rf"(?P<name>[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ' -]+?)\s+\|\s*"
    rf"(?P<training>[^|\n]+?)\s*\|\s*(?P<date>{DATE})\s*\|\s*"
    r"(?P<hours>\d+(?:[.,]\d+)?)\s*(?:h|heures?)?",
    re.IGNORECASE,
)


def extract_records(text: str) -> list[dict[str, Any]]:
    """Extract rows from text formatted as name | training | date | hours."""
    records: list[dict[str, Any]] = []
    for match in RECORD.finditer(text):
        row = match.groupdict()
        records.append(
            {
                "name": " ".join(row["name"].split()).strip(" -|"),
                "training": " ".join(row["training"].split()).strip(" -|"),
                "date": row["date"],
                "hours": float(row["hours"].replace(",", ".")),
            }
        )
    return records


def ocr_image(image_bytes: bytes) -> str:
    """Run Tesseract OCR on an uploaded image; raises a helpful error if absent."""
    from io import BytesIO

    from PIL import Image
    import pytesseract

    try:
        return pytesseract.image_to_string(Image.open(BytesIO(image_bytes)), lang="fra")
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError("Tesseract executable is not installed or not on PATH") from exc
