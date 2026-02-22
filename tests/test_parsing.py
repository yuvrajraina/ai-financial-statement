from decimal import Decimal

from finstmt.parsing import (
    detect_currency,
    detect_unit_scale,
    extract_candidates_from_ocr_spans,
    is_scanned_document,
    parse_numeric_value,
    score_income_statement_page,
    select_statement_page_cluster,
    select_year,
)


def test_parse_numeric_value_cases() -> None:
    assert parse_numeric_value("1,234") == Decimal("1234")
    assert parse_numeric_value("(1,234)") == Decimal("-1234")
    assert parse_numeric_value("1,234(1)") == Decimal("1234")
    assert parse_numeric_value("123.45") == Decimal("123.45")
    assert parse_numeric_value("—") is None
    assert parse_numeric_value("-") is None


def test_detect_currency_and_unit_scale() -> None:
    text = "Consolidated Statements of Operations (in millions of U.S. dollars)"
    currency, currency_conf = detect_currency(text)
    unit, unit_conf = detect_unit_scale(text)
    assert currency == "USD"
    assert currency_conf > 0.9
    assert unit == "millions"
    assert unit_conf > 0.9

    inr_text = "Statement of financial results (in crores of Indian Rupees)"
    inr_currency, _ = detect_currency(inr_text)
    inr_unit, _ = detect_unit_scale(inr_text)
    assert inr_currency == "INR"
    assert inr_unit == "crores"


def test_select_year_latest_and_override() -> None:
    selected, warnings = select_year({2022, 2023, 2024}, None)
    assert selected == 2024
    assert warnings == []

    selected_override, override_warnings = select_year({2022, 2023, 2024}, 2021)
    assert selected_override == 2021
    assert override_warnings


def test_page_scoring_and_cluster_selection() -> None:
    scores = [
        score_income_statement_page("Balance Sheet"),
        score_income_statement_page("Consolidated Statements of Operations Years Ended 2024 2023"),
        score_income_statement_page("Net income revenue income before tax"),
    ]
    pages, confidence = select_statement_page_cluster(scores, None)
    assert pages == [1]
    assert confidence > 0.5


def test_is_scanned_document_detection() -> None:
    assert is_scanned_document(["", "", ""], [0, 0, 0], [0, 0, 0]) is True
    assert is_scanned_document(["some text", "", ""], [5, 0, 0], [0, 0, 0]) is False


def test_extract_candidates_from_ocr_spans_latest_quarter() -> None:
    spans = [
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
        {"text": "3,191.32", "x0": 405, "y0": 90, "x1": 470, "y1": 105, "confidence": 0.95},
        {"text": "3,355.25", "x0": 505, "y0": 90, "x1": 570, "y1": 105, "confidence": 0.95},
        {"text": "10,154.55", "x0": 605, "y0": 90, "x1": 680, "y1": 105, "confidence": 0.95},
        {"text": "9,732.95", "x0": 705, "y0": 90, "x1": 775, "y1": 105, "confidence": 0.95},
        {"text": "12,563.09", "x0": 805, "y0": 90, "x1": 880, "y1": 105, "confidence": 0.95},
    ]
    candidates, period_label, years = extract_candidates_from_ocr_spans(
        spans,
        page_number=5,
        interim_period_rule="latest_quarter",
        statement_variant="consolidated",
    )
    assert candidates
    assert any(c["label"].lower().startswith("revenue") for c in candidates)
    revenue_candidate = next(c for c in candidates if c["label"].lower().startswith("revenue"))
    assert revenue_candidate["raw_value"] == "3,558.65"
    assert period_label is not None
    assert 2025 in years
