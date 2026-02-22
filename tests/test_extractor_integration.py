from decimal import Decimal

from finstmt.extractor import compute_overall_confidence, extract_from_parsed_document
from finstmt.models import ExtractionConfig
from finstmt.schema import CORE_CANONICAL_ITEMS


def _record_by_code(result, code: str):
    for record in result.data:
        if record.canonical_code == code:
            return record
    raise AssertionError(f"Record not found: {code}")


def test_synthetic_income_statement_latest_year_only() -> None:
    page_texts = [
        "Consolidated Statements of Operations\nYears Ended December 31, 2024 and 2023\n(in millions of U.S. dollars)"
    ]
    table = [
        ["", "2024", "2023"],
        ["Revenue", "1,200", "1,000"],
        ["Cost of revenue", "(700)", "(650)"],
        ["Gross profit", "500", "350"],
        ["Operating expenses", "(250)", "(200)"],
        ["Operating income", "250", "150"],
        ["Income before tax", "220", "130"],
        ["Income tax expense", "(40)", "(30)"],
        ["Net income", "180", "100"],
        ["Basic EPS", "1.80", "1.00"],
        ["Diluted EPS", "1.70", "0.95"],
        ["Weighted average shares basic", "100", "100"],
        ["Weighted average shares diluted", "105", "105"],
    ]
    page_tables = {0: [table]}
    cfg = ExtractionConfig(min_confidence=0.0)

    result = extract_from_parsed_document(
        source_file="sample_report.pdf",
        page_texts=page_texts,
        page_tables=page_tables,
        cfg=cfg,
    )

    assert result.metadata.selected_year == 2024
    assert len(result.data) == len(CORE_CANONICAL_ITEMS)
    revenue = _record_by_code(result, "revenue")
    assert revenue.status == "extracted"
    assert revenue.amount == Decimal("1200000000")
    assert revenue.currency == "USD"
    assert revenue.unit_scale == "millions"


def test_missing_line_items_are_present_and_flagged() -> None:
    page_texts = ["Consolidated Statement of Income 2025 2024 (in thousands of USD)"]
    table = [
        ["", "2025", "2024"],
        ["Revenue", "500", "450"],
        ["Net income", "50", "40"],
    ]
    cfg = ExtractionConfig(min_confidence=0.0)
    result = extract_from_parsed_document(
        source_file="minimal_report.pdf",
        page_texts=page_texts,
        page_tables={0: [table]},
        cfg=cfg,
    )

    assert len(result.data) == len(CORE_CANONICAL_ITEMS)
    operating_income = _record_by_code(result, "operating_income")
    assert operating_income.status == "missing"
    assert any(flag.code == "missing_line_item" for flag in result.qa_flags)


def test_statement_detection_warning_when_no_clear_match() -> None:
    cfg = ExtractionConfig(min_confidence=0.0)
    result = extract_from_parsed_document(
        source_file="unknown_layout.pdf",
        page_texts=["Appendix and supplementary tables without primary financial headings"],
        page_tables={0: []},
        cfg=cfg,
    )
    assert any(flag.code == "statement_detection_warning" for flag in result.qa_flags)


def test_confidence_score_boundaries() -> None:
    score = compute_overall_confidence(
        page_confidence=1.0,
        row_parse_quality=1.0,
        label_confidence=1.0,
        currency_confidence=1.0,
        unit_confidence=1.0,
        column_confidence=1.0,
    )
    assert score == 1.0


def test_ocr_mode_extracts_non_empty_rows_and_sets_metadata() -> None:
    page_texts = ["Statement of unaudited consolidated financial results for quarter and nine months ended 31 December 2025 (in crores)"]
    ocr_spans = {
        0: [
            {"text": "Quarter ended", "x0": 300, "y0": 20, "x1": 390, "y1": 35, "confidence": 0.9},
            {"text": "Nine months ended", "x0": 580, "y0": 20, "x1": 710, "y1": 35, "confidence": 0.9},
            {"text": "31/12/2025", "x0": 305, "y0": 40, "x1": 390, "y1": 55, "confidence": 0.9},
            {"text": "30/09/2025", "x0": 405, "y0": 40, "x1": 490, "y1": 55, "confidence": 0.9},
            {"text": "31/12/2024", "x0": 505, "y0": 40, "x1": 590, "y1": 55, "confidence": 0.9},
            {"text": "31/12/2025", "x0": 605, "y0": 40, "x1": 690, "y1": 55, "confidence": 0.9},
            {"text": "31/12/2024", "x0": 705, "y0": 40, "x1": 790, "y1": 55, "confidence": 0.9},
            {"text": "31/03/2025", "x0": 805, "y0": 40, "x1": 890, "y1": 55, "confidence": 0.9},
            {"text": "Revenue from operations", "x0": 80, "y0": 90, "x1": 260, "y1": 105, "confidence": 0.95},
            {"text": "3,558.65", "x0": 305, "y0": 90, "x1": 370, "y1": 105, "confidence": 0.95},
            {"text": "Profit before tax", "x0": 80, "y0": 110, "x1": 220, "y1": 125, "confidence": 0.95},
            {"text": "675.44", "x0": 305, "y0": 110, "x1": 360, "y1": 125, "confidence": 0.95},
            {"text": "Tax expense", "x0": 80, "y0": 130, "x1": 180, "y1": 145, "confidence": 0.95},
            {"text": "116.04", "x0": 305, "y0": 130, "x1": 360, "y1": 145, "confidence": 0.95},
            {"text": "Net profit for the period/year", "x0": 80, "y0": 150, "x1": 290, "y1": 165, "confidence": 0.95},
            {"text": "559.40", "x0": 305, "y0": 150, "x1": 360, "y1": 165, "confidence": 0.95},
            {"text": "Basic earnings per share", "x0": 80, "y0": 170, "x1": 260, "y1": 185, "confidence": 0.95},
            {"text": "3.12", "x0": 305, "y0": 170, "x1": 340, "y1": 185, "confidence": 0.95},
            {"text": "Diluted earnings per share", "x0": 80, "y0": 190, "x1": 270, "y1": 205, "confidence": 0.95},
            {"text": "3.10", "x0": 305, "y0": 190, "x1": 340, "y1": 205, "confidence": 0.95},
        ]
    }
    cfg = ExtractionConfig(min_confidence=0.0, interim_period_rule="latest_quarter")
    result = extract_from_parsed_document(
        source_file="scanned_quarterly.pdf",
        page_texts=page_texts,
        page_tables={0: []},
        ocr_spans_by_page=ocr_spans,
        parse_mode_hint="ocr",
        ocr_pages_processed=1,
        cfg=cfg,
    )

    assert result.metadata.parse_mode == "ocr"
    assert result.metadata.ocr_used is True
    assert result.metadata.selected_year == 2025
    assert result.metadata.detected_unit_scale == "crores"
    revenue = _record_by_code(result, "revenue")
    assert revenue.status == "extracted"
    assert revenue.amount == Decimal("35586500000")


def test_consolidated_preferred_over_standalone() -> None:
    page_texts = [
        "Statement of unaudited consolidated financial results quarter ended 31/12/2025 (in crores)",
        "Statement of unaudited standalone financial results quarter ended 31/12/2025 (in crores)",
    ]
    ocr_spans = {
        0: [
            {"text": "Quarter ended", "x0": 300, "y0": 20, "x1": 390, "y1": 35, "confidence": 0.9},
            {"text": "31/12/2025", "x0": 305, "y0": 40, "x1": 390, "y1": 55, "confidence": 0.9},
            {"text": "Revenue from operations", "x0": 80, "y0": 90, "x1": 260, "y1": 105, "confidence": 0.95},
            {"text": "500.00", "x0": 305, "y0": 90, "x1": 360, "y1": 105, "confidence": 0.95},
        ],
        1: [
            {"text": "Quarter ended", "x0": 300, "y0": 20, "x1": 390, "y1": 35, "confidence": 0.9},
            {"text": "31/12/2025", "x0": 305, "y0": 40, "x1": 390, "y1": 55, "confidence": 0.9},
            {"text": "Revenue from operations", "x0": 80, "y0": 90, "x1": 260, "y1": 105, "confidence": 0.95},
            {"text": "200.00", "x0": 305, "y0": 90, "x1": 360, "y1": 105, "confidence": 0.95},
        ],
    }
    cfg = ExtractionConfig(min_confidence=0.0, statement_variant_preference="consolidated_first")
    result = extract_from_parsed_document(
        source_file="variant_report.pdf",
        page_texts=page_texts,
        page_tables={0: [], 1: []},
        ocr_spans_by_page=ocr_spans,
        parse_mode_hint="ocr",
        ocr_pages_processed=2,
        cfg=cfg,
    )
    revenue = _record_by_code(result, "revenue")
    # Unit is crores, so 500.00 -> 5,000,000,000.
    assert revenue.amount == Decimal("5000000000")
