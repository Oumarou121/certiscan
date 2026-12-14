"""Human-reviewed attendance extraction API using learned OCR and LayoutLMv3."""

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .certificate import render_certificate
from .inference import extract_document

app = FastAPI(title="Attendance Document AI", version="1.0.0")
MAX_BYTES = 12 * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/tiff"}


class CertificateReview(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    training: str = Field(min_length=1, max_length=200)
    date: str = Field(min_length=1, max_length=40)
    hours: float = Field(gt=0, le=500)
    human_verified: bool


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)) -> dict[str, object]:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, or TIFF scan")
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Document exceeds 12 MiB limit")
    try:
        return extract_document(content)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Document could not be processed: {exc}") from exc


@app.post("/certificate-preview", response_class=HTMLResponse)
def certificate_preview(review: CertificateReview) -> HTMLResponse:
    if not review.human_verified:
        raise HTTPException(status_code=409, detail="A person must verify extracted fields first")
    html = render_certificate(review.name, review.training, review.date, review.hours)
    return HTMLResponse(content=html)
