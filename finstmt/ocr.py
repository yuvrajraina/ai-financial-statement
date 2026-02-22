from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class OCRUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class OCRSpan:
    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float


def run_rapidocr_on_pdf(
    pdf_path: str | Path,
    *,
    render_scale: float = 2.0,
    page_indices: list[int] | None = None,
) -> tuple[list[str], dict[int, list[dict[str, Any]]]]:
    """
    Return OCR page texts and OCR spans keyed by 0-based page index.
    """
    try:
        import numpy as np
        import pypdfium2 as pdfium
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:  # pragma: no cover - exercised in integration only.
        raise OCRUnavailableError("RapidOCR dependencies are not available.") from exc

    document = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(document)
        pages_to_process = page_indices if page_indices is not None else list(range(total_pages))

        ocr_engine = RapidOCR()
        page_texts: list[str] = ["" for _ in range(total_pages)]
        spans_by_page: dict[int, list[dict[str, Any]]] = {}

        for page_index in pages_to_process:
            page = document[page_index]
            bitmap = None
            image_array = None
            try:
                bitmap = page.render(scale=render_scale)
                image_array = np.array(bitmap.to_pil())
                raw_result, _ = ocr_engine(image_array)

                spans: list[dict[str, Any]] = []
                text_lines: list[str] = []
                if raw_result:
                    for item in raw_result:
                        box, text, conf = item
                        if not isinstance(text, str):
                            continue
                        cleaned = text.strip()
                        if not cleaned:
                            continue
                        xs = [float(point[0]) for point in box]
                        ys = [float(point[1]) for point in box]
                        span = OCRSpan(
                            text=cleaned,
                            confidence=float(conf),
                            x0=min(xs),
                            y0=min(ys),
                            x1=max(xs),
                            y1=max(ys),
                        )
                        spans.append(
                            {
                                "text": span.text,
                                "confidence": span.confidence,
                                "x0": span.x0,
                                "y0": span.y0,
                                "x1": span.x1,
                                "y1": span.y1,
                            }
                        )
                        text_lines.append(cleaned)

                page_texts[page_index] = "\n".join(text_lines)
                spans_by_page[page_index] = spans
            finally:
                if bitmap is not None and hasattr(bitmap, "close"):
                    try:
                        bitmap.close()
                    except Exception:
                        pass
                if hasattr(page, "close"):
                    try:
                        page.close()
                    except Exception:
                        pass
                del image_array

        return page_texts, spans_by_page
    finally:
        if hasattr(document, "close"):
            try:
                document.close()
            except Exception:
                pass
