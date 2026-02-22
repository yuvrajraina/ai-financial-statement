# Financial Statement Extraction to Excel/CSV

`finstmt` extracts income statement line items from annual report PDFs and exports analysis-ready data.

## Features
- Native text PDF extraction (single file or folder batch).
- Canonical mapping for US GAAP + IFRS income statement labels.
- Latest year extraction by default (or manual year override).
- Deterministic parsing first, optional local Ollama fallback for unresolved label mapping.
- Output:
  - CSV (`Data` table in long format)
  - XLSX (`Data`, `QA_Flags`, `Metadata`, `Calculations`)

## Install
```bash
pip install -e .
```

With frontend UI:
```bash
pip install -e .[ui]
```

With OCR support for scanned PDFs:
```bash
pip install -e .[ui,ocr]
```

## Usage
Single file:
```bash
finstmt extract ./reports/acme_2024_annual_report.pdf --out ./out
```

Batch folder:
```bash
finstmt extract ./reports --out ./out
```

Common options:
```bash
finstmt extract ./reports --out ./out \
  --min-confidence 0.8 \
  --page-hint 45-60 \
  --currency-override USD \
  --unit-override millions \
  --year-override 2025 \
  --enable-ocr-fallback \
  --ocr-engine rapidocr \
  --ocr-render-scale 2.0 \
  --statement-variant-preference consolidated_first \
  --interim-period-rule latest_quarter \
  --enable-llm-fallback \
  --ollama-model qwen2.5:3b-instruct \
  --log-level INFO
```

## Notes
- v1 targets English-language statements; native-text and scanned PDFs are supported (OCR uses RapidOCR).
- Numeric values are extracted from parsed table/text only; LLM is never used for numeric extraction.

## Minimal Frontend (Upload PDF -> Download CSV/XLSX)
Run:
```bash
streamlit run finstmt/ui.py
```

Then open the local URL shown by Streamlit (usually `http://localhost:8501`), upload a PDF, and click **Extract to CSV/XLSX**.
