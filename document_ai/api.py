"""FastAPI endpoints for OCR and field extraction."""

from fastapi import FastAPI, File, HTTPException, UploadFile

from .extractor import extract_records, ocr_image

app = FastAPI(title="Attendance Sheet Extractor", version="0.1.0")
MAX_BYTES = 8 * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/tiff"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract-text")
def extract_text(payload: dict[str, str]) -> dict[str, object]:
    text = payload.get("text", "")
    return {"records": extract_records(text)}


@app.post("/extract")
async def extract(file: UploadFile = File(...)) -> dict[str, object]:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, or TIFF image")
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 8 MiB limit")
    try:
        text = ocr_image(content)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"text": text, "records": extract_records(text)}
