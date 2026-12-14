# CertiScan — Attendance Document AI

An end-to-end form-understanding pipeline for the document workflow behind training attendance and certificate issuance. A learned OCR model detects and reads text, LayoutLMv3 predicts the form entity (question, answer, header, or other) using text, image, and page position, and a key-value linker maps attendance labels to a reviewable JSON record.

The model is fine-tuned in this repository on **FUNSD**, a public set of 199 noisy scanned forms (149 train, 50 test). This provides a reproducible real-document benchmark. FUNSD is English and is not an attendance dataset, so its score measures form entity extraction, not field accuracy on Justech records. No private attendance sheets are included.

## Why this is specific to attendance/certificates

- The service emits `name`, `training`, `date`, and `hours` fields rather than an untyped OCR dump.
- Question/answer entities are linked spatially, including keys above or beside values.
- `/extract` returns confidence, OCR text, missing fields, and a certificate-readiness flag.
- Certificate preview is gated on explicit human verification; the endpoint never issues a certificate from unreviewed OCR output.

## Install (Windows, NVIDIA GPU)

Python 3.12–3.14 is recommended. The CUDA wheel is published by PyTorch separately from its CPU wheel:

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv run --python .venv\Scripts\python.exe python -m document_ai.train_layoutlmv3 --epochs 2 --max-length 512
uv run --python .venv\Scripts\python.exe uvicorn document_ai.api:app --reload
```

CPU is also supported; training will be much slower. The FUNSD split, pretrained weights, and OCR weights are downloaded into local caches and are not committed.

## Reproducible evaluation

The non-neural comparison is also implemented: a token-level logistic regression uses each word, adjacent words, and 2D page bins on the same FUNSD split. It reached **0.336 entity F1** (precision 0.260, recall 0.476) across the 50 held-out test forms after 660 iterations. This is the lightweight comparison model; the matched LayoutLMv3 result is reported below.

The measured LayoutLMv3 run fine-tuned `microsoft/layoutlmv3-base` for two epochs (131 train, 18 validation documents; seed 42) and reached **0.792 entity F1** on the 50 held-out FUNSD forms (precision 0.758, recall 0.830, token accuracy 0.796). The logistic-regression baseline scored 0.336 entity F1 on the same test set. Exact run details are in `artifacts/layoutlmv3-funsd/metrics.json`. Because FUNSD is small, English, and not an attendance dataset, this is a form-entity benchmark—not an attendance-field accuracy claim.

## API

```powershell
curl.exe -F "file=@attendance-scan.png" http://127.0.0.1:8000/extract
```

The response is transient JSON. For a printable certificate preview, POST the reviewed fields to `/certificate-preview` with `human_verified: true`.

## Limits

- FUNSD has only 199 English forms. It does not establish performance on French, Hausa, or local attendance layouts.
- The attendance-field aliases are a post-processing layer; adapting them to real layouts needs an approved, de-identified, annotated sample.
- Low-confidence output must be corrected before certificate generation.

## Data and model references

- [FUNSD LayoutLMv3 dataset and schema](https://huggingface.co/datasets/nielsr/funsd-layoutlmv3)
- [LayoutLMv3 model documentation](https://huggingface.co/docs/transformers/model_doc/layoutlmv3)
- [LayoutLMv3 form-understanding fine-tuning example](https://github.com/huggingface/transformers-research-projects/tree/main/layoutlmv3)

Project code: MIT. FUNSD has its own terms; check the dataset card before reuse.
