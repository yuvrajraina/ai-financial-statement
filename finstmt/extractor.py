from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import logging
from pathlib import Path
from typing import Any

from .llm import OllamaLabelMapper
from .models import DocumentMetadata, ExtractionConfig, ExtractionResult, LineItemRecord, ParseMode, QAFlag
from .ocr import OCRUnavailableError, run_rapidocr_on_pdf
from .parsing import (
    apply_unit_scale,
    detect_currency,
    detect_statement_variant,
    detect_unit_scale,
    detect_year_columns,
    extract_candidate_rows,
    extract_candidates_from_ocr_spans,
    extract_candidates_from_text,
    extract_dates,
    extract_years,
    identify_label_column,
    is_scanned_document,
    normalize_page_score,
    score_income_statement_page,
    select_statement_page_cluster,
    select_year,
)
from .schema import (
    CANONICAL_CODES,
    CODE_TO_LABEL,
    CORE_CANONICAL_ITEMS,
    NO_SCALE_CODES,
    map_label_to_canonical,
    normalize_label,
)

LOGGER = logging.getLogger("finstmt.extractor")


def compute_overall_confidence(
    *,
    page_confidence: float,
    row_parse_quality: float,
    label_confidence: float,
    currency_confidence: float,
    unit_confidence: float,
    column_confidence: float,
    ocr_text_confidence: float = 1.0,
    structural_confidence: float = 1.0,
) -> float:
    meta_confidence = (currency_confidence + unit_confidence + column_confidence) / 3.0
    score = (
        0.20 * page_confidence
        + 0.20 * row_parse_quality
        + 0.28 * label_confidence
        + 0.17 * meta_confidence
        + 0.10 * ocr_text_confidence
        + 0.05 * structural_confidence
    )
    return max(0.0, min(1.0, score))


def _add_flag(
    flags: list[QAFlag],
    *,
    code: str,
    message: str,
    severity: str = "warning",
    row_label: str | None = None,
    page_number: int | None = None,
    canonical_code: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    flags.append(
        QAFlag(
            code=code,
            message=message,
            severity=severity,  # type: ignore[arg-type]
            row_label=row_label,
            page_number=page_number,
            canonical_code=canonical_code,
            details=details or {},
        )
    )


def _variant_bonus(statement_variant: str, preference: str) -> float:
    if preference == "consolidated_first":
        if statement_variant == "consolidated":
            return 0.08
        if statement_variant == "standalone":
            return -0.03
    elif preference == "standalone_first":
        if statement_variant == "standalone":
            return 0.08
        if statement_variant == "consolidated":
            return -0.03
    return 0.0


def _empty_records(
    *,
    document_id: str,
    source_file: str,
    fiscal_year: int | None,
    currency: str | None,
    unit_scale: str,
) -> list[LineItemRecord]:
    records: list[LineItemRecord] = []
    for item in CORE_CANONICAL_ITEMS:
        records.append(
            LineItemRecord(
                document_id=document_id,
                source_file=source_file,
                fiscal_year=fiscal_year,
                canonical_code=item.code,
                canonical_label=item.label,
                amount=None,
                currency=currency,
                unit_scale=unit_scale,  # type: ignore[arg-type]
                confidence=0.0,
                status="missing",
                notes="No candidate mapped.",
            )
        )
    return records


def extract_income_statement(pdf_path: str, cfg: ExtractionConfig) -> ExtractionResult:
    import pdfplumber

    page_texts: list[str] = []
    page_tables: dict[int, list[list[list[str]]]] = {}
    page_word_counts: list[int] = []
    page_table_counts: list[int] = []

    with pdfplumber.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf.pages):
            extracted_text = page.extract_text() or ""
            page_texts.append(extracted_text)
            words = page.extract_words() or []
            page_word_counts.append(len(words))
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []
            page_table_counts.append(len(tables))

            normalized_tables: list[list[list[str]]] = []
            for table in tables:
                normalized_rows: list[list[str]] = []
                for row in table:
                    if row is None:
                        continue
                    normalized_rows.append([str(cell or "").strip() for cell in row])
                if normalized_rows:
                    normalized_tables.append(normalized_rows)
            page_tables[idx] = normalized_tables

    parse_mode_hint: ParseMode = "native_text"
    ocr_spans_by_page: dict[int, list[dict[str, Any]]] | None = None
    ocr_pages_processed = 0
    pre_flags: list[QAFlag] = []
    pre_warnings: list[str] = []

    scanned_pdf = is_scanned_document(page_texts, page_word_counts, page_table_counts)
    if scanned_pdf:
        pre_warnings.append("Document appears image-based; native text extraction is sparse.")

    if scanned_pdf and cfg.enable_ocr_fallback:
        if cfg.ocr_engine != "rapidocr":
            pre_warnings.append(f"Unsupported OCR engine '{cfg.ocr_engine}', using native parser only.")
            _add_flag(
                pre_flags,
                code="ocr_unavailable",
                message=f"OCR engine '{cfg.ocr_engine}' is not supported.",
                severity="warning",
            )
        else:
            try:
                ocr_texts, ocr_spans_by_page = run_rapidocr_on_pdf(
                    pdf_path,
                    render_scale=cfg.ocr_render_scale,
                )
                parse_mode_hint = "ocr"
                ocr_pages_processed = len(ocr_spans_by_page)
                # Use OCR text as primary source for scanned pages.
                for idx in range(len(page_texts)):
                    if len(page_texts[idx].strip()) < 5 and idx < len(ocr_texts):
                        page_texts[idx] = ocr_texts[idx]
                pre_warnings.append("OCR fallback activated for scanned PDF.")
            except OCRUnavailableError as exc:
                _add_flag(
                    pre_flags,
                    code="ocr_unavailable",
                    message=str(exc),
                    severity="warning",
                )
                pre_warnings.append("OCR fallback was requested but OCR dependencies are missing.")
            except Exception as exc:
                _add_flag(
                    pre_flags,
                    code="ocr_failed",
                    message=f"OCR processing failed: {exc}",
                    severity="warning",
                )
                pre_warnings.append("OCR fallback failed; continuing with native parser.")
    elif scanned_pdf and not cfg.enable_ocr_fallback:
        _add_flag(
            pre_flags,
            code="ocr_disabled",
            message="PDF appears scanned but OCR fallback is disabled.",
            severity="warning",
        )

    return extract_from_parsed_document(
        source_file=pdf_path,
        page_texts=page_texts,
        page_tables=page_tables,
        cfg=cfg,
        ocr_spans_by_page=ocr_spans_by_page,
        parse_mode_hint=parse_mode_hint,
        ocr_pages_processed=ocr_pages_processed,
        pre_flags=pre_flags,
        pre_warnings=pre_warnings,
    )


def extract_from_parsed_document(
    *,
    source_file: str,
    page_texts: list[str],
    page_tables: dict[int, list[list[list[str]]]],
    cfg: ExtractionConfig,
    ocr_spans_by_page: dict[int, list[dict[str, Any]]] | None = None,
    parse_mode_hint: ParseMode = "native_text",
    ocr_pages_processed: int = 0,
    pre_flags: list[QAFlag] | None = None,
    pre_warnings: list[str] | None = None,
) -> ExtractionResult:
    document_id = Path(source_file).stem
    qa_flags: list[QAFlag] = list(pre_flags or [])
    parse_warnings: list[str] = list(pre_warnings or [])

    page_scores = [
        score_income_statement_page(page_text, cfg.statement_variant_preference)
        for page_text in page_texts
    ]
    selected_pages, cluster_confidence = select_statement_page_cluster(page_scores, cfg.page_hint)
    if selected_pages and max(page_scores[idx] for idx in selected_pages) < 1.0:
        parse_warnings.append("Weak statement-page match; extraction may contain noise.")
        _add_flag(
            qa_flags,
            code="statement_detection_warning",
            message="Income statement pages were weakly matched by heading/context rules.",
            details={"selected_pages": [idx + 1 for idx in selected_pages]},
        )

    statement_text = " ".join(page_texts[idx] for idx in selected_pages if idx < len(page_texts))
    full_text = " ".join(page_texts)
    primary_statement_text = " ".join(
        page_texts[idx] for idx in selected_pages[:2] if idx < len(page_texts)
    )

    currency, currency_conf = detect_currency(statement_text)
    if currency is None:
        currency, currency_conf = detect_currency(full_text)

    unit_scale, unit_conf = detect_unit_scale(statement_text)
    if unit_scale == "unknown":
        unit_scale, unit_conf = detect_unit_scale(full_text)

    if unit_scale in {"crores", "lakhs"} and currency is None:
        currency = "INR"
        currency_conf = 0.55
        _add_flag(
            qa_flags,
            code="currency_inferred_from_unit",
            message="Currency inferred as INR from Indian unit scale.",
            severity="info",
            details={"unit_scale": unit_scale},
        )

    if cfg.currency_override:
        currency = cfg.currency_override.upper()
        currency_conf = 1.0
    if cfg.unit_override:
        unit_scale = cfg.unit_override
        unit_conf = 1.0

    if currency is None:
        _add_flag(
            qa_flags,
            code="unknown_currency",
            message="Currency could not be inferred from statement/document headers.",
        )
    if unit_scale == "unknown":
        _add_flag(
            qa_flags,
            code="unknown_unit_scale",
            message="Unit scale could not be inferred (ones/thousands/millions/billions/crores/lakhs).",
        )

    detected_years: set[int] = set(extract_years(primary_statement_text))
    for iso_date in extract_dates(primary_statement_text):
        detected_years.add(int(iso_date[:4]))
    for page_rank, page_idx in enumerate(selected_pages):
        for table in page_tables.get(page_idx, []):
            _, table_years, _ = detect_year_columns(table)
            detected_years.update(table_years)

    selected_year_guess = cfg.year_override if cfg.year_override is not None else (max(detected_years) if detected_years else None)

    raw_candidates: list[dict[str, Any]] = []
    context_labels: list[str] = []
    selected_period_label: str | None = None

    for page_idx in selected_pages:
        page_number = page_idx + 1
        page_confidence = normalize_page_score(page_scores[page_idx])
        page_text = page_texts[page_idx] if page_idx < len(page_texts) else ""
        page_text_lower = page_text.lower()
        note_like_page = page_text_lower.startswith("notes") or "notes :" in page_text_lower[:240]
        segment_like_page = (
            "segment wise" in page_text_lower
            or "segment-wise" in page_text_lower
            or "segment results" in page_text_lower
            or "segment revenue" in page_text_lower
            or note_like_page
        )
        statement_variant = detect_statement_variant(page_text)
        tables = page_tables.get(page_idx, [])

        for table in tables:
            year_columns, _, header_row_idx = detect_year_columns(table)
            label_column = identify_label_column(table)
            table_rows = extract_candidate_rows(
                table=table,
                selected_year=selected_year_guess,
                year_columns=year_columns,
                label_column=label_column,
                page_number=page_number,
                header_row_idx=header_row_idx,
            )
            for row in table_rows:
                row["page_confidence"] = page_confidence
                row["column_confidence"] = 1.0 if row["selected_year_column_found"] else 0.7
                row["source"] = "table"
                row["page_rank"] = page_rank
                row["segment_like_page"] = segment_like_page
                row["statement_variant"] = statement_variant
                raw_candidates.append(row)
                context_labels.append(row["label"])

        if parse_mode_hint == "ocr" and ocr_spans_by_page is not None and page_idx in ocr_spans_by_page:
            ocr_rows, page_period_label, ocr_detected_years = extract_candidates_from_ocr_spans(
                ocr_spans_by_page[page_idx],
                page_number=page_number,
                interim_period_rule=cfg.interim_period_rule,
                statement_variant=statement_variant,
            )
            detected_years.update(ocr_detected_years)
            if selected_period_label is None and page_period_label:
                selected_period_label = page_period_label
            for row in ocr_rows:
                row["page_confidence"] = page_confidence
                row["source"] = "ocr_table"
                row["page_rank"] = page_rank
                row["segment_like_page"] = segment_like_page
                raw_candidates.append(row)
                context_labels.append(row["label"])
        else:
            text_rows = extract_candidates_from_text(page_text, page_number=page_number)
            for row in text_rows:
                row["page_confidence"] = max(0.0, page_confidence - 0.1)
                row["column_confidence"] = 0.6
                row["source"] = "text"
                row["page_rank"] = page_rank
                row["segment_like_page"] = segment_like_page
                row["statement_variant"] = statement_variant
                raw_candidates.append(row)
                context_labels.append(row["label"])

    selected_year, year_warnings = select_year(detected_years, cfg.year_override)
    if (
        cfg.year_override is None
        and selected_period_label
        and ":" in selected_period_label
    ):
        period_end = selected_period_label.split(":", 1)[1]
        if len(period_end) >= 4 and period_end[:4].isdigit():
            selected_year = int(period_end[:4])
    for warning in year_warnings:
        parse_warnings.append(warning)
        _add_flag(
            qa_flags,
            code="year_detection_warning",
            message=warning,
            details={"detected_years": sorted(detected_years)},
        )

    llm_mapper = None
    if cfg.enable_llm_fallback:
        ollama = OllamaLabelMapper(model=cfg.ollama_model, base_url=cfg.ollama_url)
        valid_codes = set(CANONICAL_CODES)

        def _map_via_ollama(label: str) -> tuple[str | None, float] | None:
            return ollama.map_label(label=label, context_labels=context_labels, valid_codes=valid_codes)

        llm_mapper = _map_via_ollama

    mapped_candidates: list[dict[str, Any]] = []
    for candidate in raw_candidates:
        period_end = candidate.get("period_end")
        if (
            cfg.interim_period_rule != "all_periods"
            and selected_year is not None
            and isinstance(period_end, str)
            and len(period_end) >= 4
        ):
            try:
                candidate_year = int(period_end[:4])
            except ValueError:
                candidate_year = None
            if candidate_year is not None and candidate_year != selected_year:
                continue

        map_result = map_label_to_canonical(
            candidate["label"],
            allow_fuzzy=True,
            llm_mapper=llm_mapper,
        )
        if map_result.code is None:
            continue
        label_norm = normalize_label(candidate["label"])
        if map_result.code == "income_tax_expense" and "tax" not in label_norm:
            continue
        if map_result.code == "income_before_tax" and not (
            "before tax" in label_norm or "pre tax" in label_norm or "profit before" in label_norm
        ):
            continue
        if map_result.code == "revenue" and not (
            "revenue" in label_norm or "sales" in label_norm or "turnover" in label_norm
        ):
            continue
        if map_result.code == "net_income" and not (
            "net income" in label_norm
            or "net profit" in label_norm
            or "profit for" in label_norm
            or "profit attributable" in label_norm
            or "net earnings" in label_norm
        ):
            continue
        if map_result.code in {"eps_basic", "eps_diluted"} and not (
            "per share" in label_norm or "eps" in label_norm
        ):
            continue

        amount_scaled: Decimal | None = candidate["amount"]
        if map_result.code not in NO_SCALE_CODES:
            amount_scaled = apply_unit_scale(amount_scaled, unit_scale)

        structural_confidence = 0.9 if candidate.get("source") == "ocr_table" else 1.0
        if candidate.get("segment_like_page"):
            structural_confidence *= 0.6
        page_rank = int(candidate.get("page_rank", 0))
        structural_confidence *= max(0.75, 1.0 - 0.07 * page_rank)

        confidence = compute_overall_confidence(
            page_confidence=float(candidate.get("page_confidence", 0.5)),
            row_parse_quality=float(candidate.get("row_parse_quality", 0.5)),
            label_confidence=map_result.confidence,
            currency_confidence=currency_conf,
            unit_confidence=unit_conf,
            column_confidence=float(candidate.get("column_confidence", 0.7)),
            ocr_text_confidence=float(candidate.get("ocr_text_confidence", 1.0)),
            structural_confidence=structural_confidence,
        )
        mapped_candidates.append(
            {
                **candidate,
                "canonical_code": map_result.code,
                "canonical_label": CODE_TO_LABEL[map_result.code],
                "label_confidence": map_result.confidence,
                "mapping_method": map_result.method,
                "confidence": confidence,
                "amount_scaled": amount_scaled,
            }
        )

    def _period_key(row: dict[str, Any]) -> tuple[str | None, str | None, str]:
        if cfg.interim_period_rule == "all_periods":
            return (
                row.get("period_type"),
                row.get("period_end"),
                row.get("statement_variant", "unknown"),
            )
        return ("single", None, "unknown")

    best_by_key: dict[tuple[str, tuple[str | None, str | None, str]], dict[str, Any]] = {}
    duplicate_cap: defaultdict[tuple[str, tuple[str | None, str | None, str]], int] = defaultdict(int)
    for candidate in sorted(mapped_candidates, key=lambda row: row["confidence"], reverse=True):
        period_key = _period_key(candidate)
        code = candidate["canonical_code"]
        key = (code, period_key)
        existing = best_by_key.get(key)
        candidate_effective = candidate["confidence"] + _variant_bonus(
            candidate.get("statement_variant", "unknown"), cfg.statement_variant_preference
        )
        if existing is None:
            best_by_key[key] = candidate
            continue

        existing_effective = existing["confidence"] + _variant_bonus(
            existing.get("statement_variant", "unknown"), cfg.statement_variant_preference
        )
        if candidate_effective > existing_effective:
            dropped = existing
            best_by_key[key] = candidate
            candidate = dropped

        if duplicate_cap[key] < 3:
            _add_flag(
                qa_flags,
                code="duplicate_candidate",
                message=f"Multiple rows mapped to {code}; kept highest-confidence candidate.",
                severity="info",
                row_label=candidate["label"],
                page_number=candidate["page_number"],
                canonical_code=code,
                details={
                    "kept_confidence": round(best_by_key[key]["confidence"], 4),
                    "dropped_confidence": round(candidate["confidence"], 4),
                    "period_key": str(period_key),
                },
            )
            duplicate_cap[key] += 1

    period_keys: list[tuple[str | None, str | None, str]]
    if cfg.interim_period_rule == "all_periods":
        observed_keys = sorted({key[1] for key in best_by_key.keys()}, key=lambda entry: str(entry))
        period_keys = observed_keys or [("quarter", None, "unknown")]
    else:
        period_keys = [("single", None, "unknown")]

    records: list[LineItemRecord] = []
    for period_key in period_keys:
        for item in CORE_CANONICAL_ITEMS:
            candidate = best_by_key.get((item.code, period_key))
            if candidate is None:
                _add_flag(
                    qa_flags,
                    code="missing_line_item",
                    message=f"Line item {item.code} not found for selected year/period.",
                    canonical_code=item.code,
                    details={"period_key": str(period_key)},
                )
                records.append(
                    LineItemRecord(
                        document_id=document_id,
                        source_file=source_file,
                        fiscal_year=selected_year,
                        canonical_code=item.code,
                        canonical_label=item.label,
                        source_label=None,
                        amount=None,
                        currency=currency,
                        unit_scale=unit_scale,
                        confidence=0.0,
                        status="missing",
                        page_number=None,
                        source_snippet=None,
                        period_type=None if period_key[0] == "single" else period_key[0],  # type: ignore[arg-type]
                        period_end=None if period_key[0] == "single" else period_key[1],
                        statement_variant=period_key[2],  # type: ignore[arg-type]
                        notes="No candidate mapped.",
                    )
                )
                continue

            status = "extracted"
            amount = candidate["amount_scaled"]
            notes = (
                f"mapping={candidate['mapping_method']}; source={candidate['source']}; "
                f"raw={candidate['raw_value']}"
            )

            if candidate["amount"] is None:
                status = "ambiguous"
                amount = None
                _add_flag(
                    qa_flags,
                    code="ambiguous_mapping",
                    message="Mapped label but numeric value could not be parsed reliably.",
                    row_label=candidate["label"],
                    page_number=candidate["page_number"],
                    canonical_code=item.code,
                )
            elif candidate["confidence"] < cfg.min_confidence:
                status = "below_threshold"
                amount = None
                _add_flag(
                    qa_flags,
                    code="below_threshold",
                    message=(
                        f"Candidate confidence {candidate['confidence']:.3f} "
                        f"is below threshold {cfg.min_confidence:.3f}."
                    ),
                    row_label=candidate["label"],
                    page_number=candidate["page_number"],
                    canonical_code=item.code,
                )

            records.append(
                LineItemRecord(
                    document_id=document_id,
                    source_file=source_file,
                    fiscal_year=selected_year,
                    canonical_code=item.code,
                    canonical_label=item.label,
                    source_label=candidate["label"],
                    amount=amount,
                    currency=currency,
                    unit_scale=unit_scale,
                    confidence=round(candidate["confidence"], 4),
                    status=status,  # type: ignore[arg-type]
                    page_number=candidate["page_number"],
                    source_snippet=candidate["source_snippet"],
                    period_type=candidate.get("period_type"),
                    period_end=candidate.get("period_end"),
                    statement_variant=candidate.get("statement_variant", "unknown"),
                    notes=notes,
                )
            )

    metadata = DocumentMetadata(
        document_id=document_id,
        source_file=source_file,
        detected_years=sorted(detected_years),
        selected_year=selected_year,
        statement_pages=[idx + 1 for idx in selected_pages],
        detected_currency=currency,
        detected_unit_scale=unit_scale,
        parse_mode=parse_mode_hint,
        ocr_used=parse_mode_hint == "ocr",
        ocr_pages_processed=ocr_pages_processed,
        selected_period_label=selected_period_label,
        parse_warnings=parse_warnings,
        runtime_settings={
            "min_confidence": cfg.min_confidence,
            "page_hint": cfg.page_hint,
            "enable_llm_fallback": cfg.enable_llm_fallback,
            "enable_ocr_fallback": cfg.enable_ocr_fallback,
            "ocr_engine": cfg.ocr_engine,
            "ocr_render_scale": cfg.ocr_render_scale,
            "interim_period_rule": cfg.interim_period_rule,
            "statement_variant_preference": cfg.statement_variant_preference,
            "ollama_model": cfg.ollama_model,
            "cluster_confidence": round(cluster_confidence, 4),
        },
    )

    extracted_count = sum(1 for record in records if record.status == "extracted")
    LOGGER.info(
        "document_processed",
        extra={
            "extra_data": {
                "source_file": source_file,
                "selected_year": selected_year,
                "statement_pages": metadata.statement_pages,
                "parse_mode": metadata.parse_mode,
                "extracted_count": extracted_count,
                "qa_flag_count": len(qa_flags),
            }
        },
    )
    return ExtractionResult(metadata=metadata, data=records, qa_flags=qa_flags, success=extracted_count > 0)


def _error_result(source_file: str, cfg: ExtractionConfig, exc: Exception) -> ExtractionResult:
    document_id = Path(source_file).stem
    currency = cfg.currency_override.upper() if cfg.currency_override else None
    unit_scale = cfg.unit_override if cfg.unit_override else "unknown"
    warnings = [f"Processing error: {exc}"]
    metadata = DocumentMetadata(
        document_id=document_id,
        source_file=source_file,
        detected_years=[],
        selected_year=cfg.year_override,
        statement_pages=[],
        detected_currency=currency,
        detected_unit_scale=unit_scale,  # type: ignore[arg-type]
        parse_mode="native_text",
        ocr_used=False,
        ocr_pages_processed=0,
        parse_warnings=warnings,
        runtime_settings={"min_confidence": cfg.min_confidence},
    )
    qa_flags = [
        QAFlag(
            code="processing_error",
            message=str(exc),
            severity="error",
            details={"source_file": source_file},
        )
    ]
    records = _empty_records(
        document_id=document_id,
        source_file=source_file,
        fiscal_year=cfg.year_override,
        currency=currency,
        unit_scale=unit_scale,
    )
    return ExtractionResult(metadata=metadata, data=records, qa_flags=qa_flags, success=False)


def run_batch(input_dir: str, cfg: ExtractionConfig) -> list[ExtractionResult]:
    pdf_paths = sorted(Path(input_dir).rglob("*.pdf"))
    results: list[ExtractionResult] = []
    for pdf_path in pdf_paths:
        try:
            result = extract_income_statement(str(pdf_path), cfg)
        except Exception as exc:
            LOGGER.exception("document_failed", extra={"extra_data": {"source_file": str(pdf_path)}})
            result = _error_result(str(pdf_path), cfg, exc)
        results.append(result)
    return results
