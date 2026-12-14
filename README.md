# Attendance Sheet Extractor (Document AI)

An OCR + rule-based baseline that turns a scanned attendance sheet into structured JSON. This repository is an honest MVP: the bundled evaluation uses synthetic OCR text fixtures, not real scans, and there is no trained LayoutLMv3/Donut model yet.

## Quick start

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv run --python .venv\Scripts\python.exe python -m document_ai.eval
uv run --python .venv\Scripts\python.exe uvicorn document_ai.api:app --reload
```

Install the Tesseract OCR executable separately and put it on `PATH`. `POST /extract` accepts a PNG/JPEG upload and returns fields for each detected attendance record. `POST /extract-text` is useful for debugging and evaluates the field extraction step without OCR.

## Scope and evaluation

The baseline parses name, training, date, and hours with regular expressions. Field-level exact-match precision, recall, and F1 are computed by `document_ai.eval` over the small synthetic fixture set in `data/eval.json`. Current result: 12/12 fields correct (precision 1.00, recall 1.00, F1 1.00) across 3 synthetic rows. The score describes only this fixture set and must not be presented as performance on real documents. No personal or Justech data is included.

The next research step is to annotate consented, de-identified scans and compare this baseline against a fine-tuned document model. Until that dataset exists, the repository does not claim a model comparison or real-world accuracy.

## API example

```powershell
curl.exe -F "file=@sample.png" http://127.0.0.1:8000/extract
```

## Limitations

- OCR quality depends on an external Tesseract installation and scan quality.
- Field rules target the included French attendance-sheet format.
- Certificates are not generated; the API returns structured records only.
- The evaluation corpus is synthetic and intentionally small.

## License

MIT
