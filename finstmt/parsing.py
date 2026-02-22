from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
import math
import re
from typing import Any, Literal

from .models import InterimPeriodRule, StatementVariantPreference, UnitScale

YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
DATE_SLASH_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
DATE_WORD_RE = re.compile(
    r"\b(\d{1,2})\s+"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
NUMERIC_TOKEN_RE = re.compile(r"\(?[₹$€£¥]?\d[\d,\s]*(?:\.\d+)?\)?")

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

SCALE_FACTORS: dict[UnitScale, Decimal] = {
    "ones": Decimal("1"),
    "thousands": Decimal("1000"),
    "millions": Decimal("1000000"),
    "billions": Decimal("1000000000"),
    "crores": Decimal("10000000"),
    "lakhs": Decimal("100000"),
    "unknown": Decimal("1"),
}


def extract_years(text: str) -> list[int]:
    years = {int(match.group(1)) for match in YEAR_RE.finditer(text or "")}
    return sorted(year for year in years if 1900 <= year <= 2100)


def _normalize_year(year_value: int) -> int:
    if year_value < 100:
        return 2000 + year_value
    return year_value


def _iso_date_from_parts(day: int, month: int, year: int) -> str | None:
    try:
        return date(year=year, month=month, day=day).isoformat()
    except ValueError:
        return None


def extract_dates(text: str) -> list[str]:
    out: list[str] = []
    normalized_text = text or ""

    for match in DATE_SLASH_RE.finditer(normalized_text):
        day = int(match.group(1))
        month = int(match.group(2))
        year = _normalize_year(int(match.group(3)))
        iso_value = _iso_date_from_parts(day, month, year)
        if iso_value:
            out.append(iso_value)

    for match in DATE_WORD_RE.finditer(normalized_text):
        day = int(match.group(1))
        month = MONTHS[match.group(2).lower()]
        year = int(match.group(3))
        iso_value = _iso_date_from_parts(day, month, year)
        if iso_value:
            out.append(iso_value)

    # Keep stable ordering, remove duplicates.
    seen: set[str] = set()
    deduped: list[str] = []
    for item in out:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def select_year(detected_years: set[int], override_year: int | None) -> tuple[int | None, list[str]]:
    warnings: list[str] = []
    if override_year is not None:
        if detected_years and override_year not in detected_years:
            warnings.append(
                f"Override year {override_year} not found in detected years {sorted(detected_years)}; using override."
            )
        return override_year, warnings

    if not detected_years:
        warnings.append("No fiscal year detected from statement headers/tables.")
        return None, warnings

    return max(detected_years), warnings


def parse_numeric_value(raw: str | None) -> Decimal | None:
    if raw is None:
        return None

    text = str(raw).strip()
    if not text:
        return None
    if text in {"-", "—", "–", "--", "N/A", "n/a"}:
        return None

    cleaned = re.sub(r"(?<=\d)\((?:\d+|[a-zA-Z])\)$", "", text)
    cleaned = re.sub(r"(?<=\d)[a-zA-Z]+$", "", cleaned)
    cleaned = cleaned.replace("\u2212", "-")

    negative = False
    cleaned = cleaned.strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1]

    cleaned = cleaned.replace(",", "")
    cleaned = (
        cleaned.replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace("¥", "")
        .replace("₹", "")
    )
    cleaned = cleaned.replace(" ", "")
    cleaned = cleaned.rstrip("%")

    if cleaned in {"", "-", "--"}:
        return None
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return None

    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return -value if negative else value


def apply_unit_scale(value: Decimal | None, scale: UnitScale) -> Decimal | None:
    if value is None:
        return None
    return value * SCALE_FACTORS.get(scale, Decimal("1"))


def detect_currency(text: str) -> tuple[str | None, float]:
    normalized = (text or "").lower()

    if re.search(r"\binr\b|indian rupees?\b|\brupees?\b|\brs\.?\b|₹", normalized):
        return "INR", 0.98
    if re.search(r"\busd\b|u\.s\.\s*dollars?|us\$", normalized):
        return "USD", 0.98
    if re.search(r"\beur\b|euro", normalized):
        return "EUR", 0.98
    if re.search(r"\bgbp\b|pounds?\s+sterling", normalized):
        return "GBP", 0.98
    if re.search(r"\bjpy\b|yen", normalized):
        return "JPY", 0.98
    if re.search(r"\bcny\b|renminbi|yuan", normalized):
        return "CNY", 0.98

    if "₹" in normalized:
        return "INR", 0.65
    if "$" in normalized:
        return "USD", 0.65
    if "€" in normalized:
        return "EUR", 0.65
    if "£" in normalized:
        return "GBP", 0.65
    if "¥" in normalized:
        return "JPY", 0.65
    return None, 0.0


def detect_unit_scale(text: str) -> tuple[UnitScale, float]:
    normalized = (text or "").lower()
    if re.search(r"\bin\s+crores?\b|\bcrores?\b", normalized):
        return "crores", 0.98
    if re.search(r"\bin\s+lakhs?\b|\blakhs?\b", normalized):
        return "lakhs", 0.98
    if re.search(r"\bin\s+billions?\b", normalized):
        return "billions", 0.98
    if re.search(r"\bin\s+millions?\b", normalized):
        return "millions", 0.98
    if re.search(r"\bin\s+thousands?\b", normalized):
        return "thousands", 0.98
    if re.search(r"\bin\s+ones\b|\bin\s+units\b", normalized):
        return "ones", 0.9
    return "unknown", 0.0


def detect_statement_variant(text: str) -> Literal["consolidated", "standalone", "unknown"]:
    normalized = (text or "").lower()
    if "consolidated" in normalized:
        return "consolidated"
    if "standalone" in normalized:
        return "standalone"
    return "unknown"


def score_income_statement_page(
    text: str,
    variant_preference: StatementVariantPreference = "consolidated_first",
) -> float:
    normalized = (text or "").lower()
    score = 0.0

    positives = {
        "consolidated statements of income": 3.4,
        "consolidated statement of income": 3.3,
        "consolidated statements of operations": 3.3,
        "consolidated statement of operations": 3.3,
        "statement of unaudited consolidated financial results": 3.8,
        "unaudited consolidated financial results": 3.6,
        "statement of financial results": 2.6,
        "statement of profit or loss": 3.0,
        "quarter and nine months ended": 2.2,
        "revenue from operations": 1.6,
        "profit before tax": 1.8,
        "earnings per share": 1.4,
        "net profit": 1.2,
        "income statement": 2.5,
    }
    negatives = {
        "balance sheet": -2.6,
        "cash flows": -2.4,
        "shareholders equity": -1.8,
        "stockholders equity": -1.8,
        "statement of financial position": -2.2,
        "dear sir": -2.6,
        "to,": -1.8,
        "listing department": -2.1,
        "sebi": -1.9,
        "bse": -1.1,
        "national stock exchange": -1.1,
        "independent auditor": -1.8,
    }

    for phrase, weight in positives.items():
        if phrase in normalized:
            score += weight
    for phrase, weight in negatives.items():
        if phrase in normalized:
            score += weight

    if variant_preference == "consolidated_first":
        if "consolidated" in normalized:
            score += 0.9
        if "standalone" in normalized:
            score -= 0.4
    elif variant_preference == "standalone_first":
        if "standalone" in normalized:
            score += 0.9
        if "consolidated" in normalized:
            score -= 0.4

    if "year ended" in normalized or "years ended" in normalized:
        score += 0.6
    if len(extract_years(normalized)) >= 2:
        score += 0.4
    return score


def normalize_page_score(raw_score: float) -> float:
    if raw_score <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - math.exp(-raw_score / 6.0)))


def select_statement_page_cluster(
    page_scores: list[float], page_hint: tuple[int, int] | None = None
) -> tuple[list[int], float]:
    if not page_scores:
        return [], 0.0

    all_indices = list(range(len(page_scores)))
    if page_hint is not None:
        start, end = page_hint
        start = max(1, start)
        end = min(len(page_scores), end)
        if start <= end:
            all_indices = [index for index in range(start - 1, end)]

    candidates = [index for index in all_indices if page_scores[index] >= 1.0]
    if not candidates:
        best_idx = max(all_indices, key=lambda index: page_scores[index])
        return [best_idx], normalize_page_score(page_scores[best_idx])

    clusters: list[list[int]] = []
    current_cluster: list[int] = [candidates[0]]
    for index in candidates[1:]:
        if index == current_cluster[-1] + 1:
            current_cluster.append(index)
        else:
            clusters.append(current_cluster)
            current_cluster = [index]
    clusters.append(current_cluster)

    best_cluster = max(clusters, key=lambda cluster: sum(page_scores[idx] for idx in cluster))
    avg_score = sum(normalize_page_score(page_scores[idx]) for idx in best_cluster) / len(best_cluster)
    return best_cluster, avg_score


def detect_year_columns(table: list[list[Any]]) -> tuple[dict[int, int], set[int], int | None]:
    best_row_index: int | None = None
    best_year_cols: dict[int, int] = {}
    all_years: set[int] = set()

    for row_idx, row in enumerate(table):
        row_year_cols: dict[int, int] = {}
        for col_idx, cell in enumerate(row):
            years = extract_years(str(cell or ""))
            if years:
                row_year_cols[col_idx] = years[0]
                all_years.update(years)
        if len(row_year_cols) > len(best_year_cols):
            best_year_cols = row_year_cols
            best_row_index = row_idx

    return best_year_cols, all_years, best_row_index


def identify_label_column(table: list[list[Any]]) -> int:
    if not table:
        return 0
    col_stats: dict[int, int] = defaultdict(int)
    max_cols = max(len(row) for row in table)
    for row in table:
        for idx in range(max_cols):
            cell = str(row[idx] if idx < len(row) else "").strip()
            if not cell:
                continue
            if parse_numeric_value(cell) is None and not YEAR_RE.fullmatch(cell):
                col_stats[idx] += len(cell)
    if not col_stats:
        return 0
    return max(col_stats, key=col_stats.get)


def extract_candidate_rows(
    table: list[list[Any]],
    selected_year: int | None,
    year_columns: dict[int, int],
    label_column: int,
    page_number: int,
    header_row_idx: int | None,
) -> list[dict[str, Any]]:
    year_col_idx: int | None = None
    if selected_year is not None:
        for col_idx, year in year_columns.items():
            if year == selected_year:
                year_col_idx = col_idx
                break

    start_idx = (header_row_idx + 1) if header_row_idx is not None else 0
    out: list[dict[str, Any]] = []

    for row in table[start_idx:]:
        cells = [str(cell or "").strip() for cell in row]
        if label_column >= len(cells):
            continue
        label = cells[label_column]
        if len(label) < 2 or YEAR_RE.fullmatch(label):
            continue

        raw_value: str | None = None
        selected_year_column_found = False
        if year_col_idx is not None and year_col_idx < len(cells):
            raw_value = cells[year_col_idx]
            selected_year_column_found = True
        else:
            numeric_candidates: list[tuple[int, str]] = []
            for idx, cell in enumerate(cells):
                if idx == label_column:
                    continue
                if parse_numeric_value(cell) is not None:
                    numeric_candidates.append((idx, cell))
                elif re.search(r"\d", cell) and len(cell) <= 24:
                    numeric_candidates.append((idx, cell))
            if numeric_candidates:
                raw_value = numeric_candidates[-1][1]

        if raw_value is None:
            continue

        amount = parse_numeric_value(raw_value)
        row_parse_quality = 1.0 if amount is not None else 0.5
        snippet_parts = [part for part in cells if part][:4]
        out.append(
            {
                "label": label,
                "raw_value": raw_value,
                "amount": amount,
                "source_snippet": " | ".join(snippet_parts),
                "page_number": page_number,
                "selected_year_column_found": selected_year_column_found,
                "row_parse_quality": row_parse_quality,
                "period_type": "year",
                "period_end": f"{selected_year}-12-31" if selected_year else None,
            }
        )
    return out


def extract_candidates_from_text(text: str, page_number: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if len(cleaned) < 5 or not re.search(r"[A-Za-z]", cleaned):
            continue
        lowered = cleaned.lower()
        if lowered in {"income", "expenses", "particulars"}:
            continue
        if lowered.startswith("statement of") or lowered.startswith("notes"):
            continue

        tokens = NUMERIC_TOKEN_RE.findall(cleaned)
        if not tokens:
            continue
        raw_value = tokens[-1]
        amount = parse_numeric_value(raw_value)
        label = cleaned.rsplit(raw_value, 1)[0].strip(" .:-")
        if len(label) < 3:
            continue
        out.append(
            {
                "label": label,
                "raw_value": raw_value,
                "amount": amount,
                "source_snippet": cleaned[:300],
                "page_number": page_number,
                "selected_year_column_found": False,
                "row_parse_quality": 0.55 if amount is not None else 0.35,
                "period_type": None,
                "period_end": None,
            }
        )
    return out


def is_scanned_document(page_texts: list[str], page_word_counts: list[int], page_table_counts: list[int]) -> bool:
    if not page_texts:
        return False
    sample_size = min(3, len(page_texts))
    text_len_sum = sum(len(page_texts[idx].strip()) for idx in range(sample_size))
    word_sum = sum(page_word_counts[idx] for idx in range(sample_size))
    table_sum = sum(page_table_counts[idx] for idx in range(sample_size))
    return text_len_sum < 40 and word_sum == 0 and table_sum == 0


@dataclass(frozen=True)
class OCRRow:
    y: float
    items: list[dict[str, Any]]
    text: str


def _cluster_values(values: list[float], tolerance: float) -> list[float]:
    if not values:
        return []
    sorted_values = sorted(values)
    clusters: list[list[float]] = [[sorted_values[0]]]
    for value in sorted_values[1:]:
        if abs(value - clusters[-1][-1]) <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [sum(cluster) / len(cluster) for cluster in clusters]


def cluster_ocr_rows(ocr_spans: list[dict[str, Any]], y_tolerance: float = 8.0) -> list[OCRRow]:
    rows: list[dict[str, Any]] = []
    for span in sorted(ocr_spans, key=lambda entry: float(entry["y0"])):
        y_value = float(span["y0"])
        placed = False
        for row in rows:
            if abs(y_value - row["y"]) <= y_tolerance:
                row["items"].append(span)
                row["y"] = (row["y"] * row["count"] + y_value) / (row["count"] + 1)
                row["count"] += 1
                placed = True
                break
        if not placed:
            rows.append({"y": y_value, "items": [span], "count": 1})

    result: list[OCRRow] = []
    for row in rows:
        items = sorted(row["items"], key=lambda entry: float(entry["x0"]))
        text = " ".join(str(item["text"]).strip() for item in items if str(item["text"]).strip())
        result.append(OCRRow(y=float(row["y"]), items=items, text=text))
    result.sort(key=lambda row: row.y)
    return result


def _infer_numeric_column_centers(rows: list[OCRRow], x_tolerance: float = 40.0) -> list[float]:
    numeric_x: list[float] = []
    for row in rows:
        row_numeric_count = 0
        for item in row.items:
            value = parse_numeric_value(str(item.get("text", "")))
            if value is None:
                continue
            row_numeric_count += 1
            x_center = (float(item["x0"]) + float(item["x1"])) / 2.0
            if x_center < 250:
                # Drop serial number/index columns on the far left.
                continue
            numeric_x.append(x_center)
        if row_numeric_count >= 6:
            # keep dense financial rows more influential
            numeric_x.extend(numeric_x[-row_numeric_count:])

    centers = _cluster_values(numeric_x, tolerance=x_tolerance)
    return centers[:8]


def _default_period_types(num_cols: int) -> list[str]:
    if num_cols <= 0:
        return []
    if num_cols >= 6:
        return ["quarter", "quarter", "quarter", "nine_months", "nine_months", "year"] + ["year"] * (num_cols - 6)
    if num_cols == 5:
        return ["quarter", "quarter", "quarter", "nine_months", "year"]
    if num_cols == 4:
        return ["quarter", "quarter", "nine_months", "year"]
    if num_cols == 3:
        return ["quarter", "quarter", "year"]
    if num_cols == 2:
        return ["quarter", "year"]
    return ["quarter"]


def _nearest_column_index(x: float, centers: list[float]) -> int:
    return min(range(len(centers)), key=lambda idx: abs(x - centers[idx]))


def _parse_period_metadata_from_headers(rows: list[OCRRow], centers: list[float]) -> dict[int, dict[str, Any]]:
    metadata: dict[int, dict[str, Any]] = {
        idx: {"period_type": _default_period_types(len(centers))[idx], "period_end": None, "year": None}
        for idx in range(len(centers))
    }
    if not centers:
        return metadata

    type_hints: list[tuple[float, str]] = []
    date_by_col: dict[int, str] = {}
    year_by_col: dict[int, int] = {}

    header_rows = rows[: min(20, len(rows))]
    for row in header_rows:
        for item in row.items:
            text = str(item.get("text", ""))
            text_lower = text.lower()
            if "quarter ended" in text_lower:
                type_hints.append((float(item["x0"]), "quarter"))
            if "nine months" in text_lower:
                type_hints.append((float(item["x0"]), "nine_months"))
            if "previous year" in text_lower or "year ended" in text_lower:
                type_hints.append((float(item["x0"]), "year"))

            x_center = (float(item["x0"]) + float(item["x1"])) / 2.0
            col_idx = _nearest_column_index(x_center, centers)
            dates = extract_dates(text)
            if dates:
                date_by_col[col_idx] = dates[0]
                year_by_col[col_idx] = int(dates[0][:4])
                continue
            years = extract_years(text)
            if years:
                year_by_col[col_idx] = years[0]

    type_hints.sort(key=lambda value: value[0])
    if type_hints:
        for idx, center in enumerate(centers):
            applicable = [hint for hint in type_hints if hint[0] <= center]
            if applicable:
                metadata[idx]["period_type"] = applicable[-1][1]

    for idx in range(len(centers)):
        if idx in date_by_col:
            metadata[idx]["period_end"] = date_by_col[idx]
        if idx in year_by_col:
            metadata[idx]["year"] = year_by_col[idx]
    return metadata


def _select_period_columns(
    period_meta: dict[int, dict[str, Any]],
    interim_period_rule: InterimPeriodRule,
) -> list[int]:
    indices = sorted(period_meta.keys())
    if not indices:
        return []
    if interim_period_rule == "all_periods":
        return indices

    target_type = "quarter" if interim_period_rule == "latest_quarter" else "nine_months"
    target_indices = [idx for idx in indices if period_meta[idx].get("period_type") == target_type]
    if not target_indices:
        return [indices[0] if interim_period_rule == "latest_quarter" else indices[-1]]

    def _sort_key(idx: int) -> tuple[int, str, int]:
        year = int(period_meta[idx].get("year") or 0)
        period_end = str(period_meta[idx].get("period_end") or "")
        # Prefer left-most quarter for current period when same year.
        if interim_period_rule == "latest_quarter":
            return (year, period_end, -idx)
        return (year, period_end, idx)

    best = max(target_indices, key=_sort_key)
    return [best]


def extract_candidates_from_ocr_spans(
    ocr_spans: list[dict[str, Any]],
    *,
    page_number: int,
    interim_period_rule: InterimPeriodRule,
    statement_variant: Literal["consolidated", "standalone", "unknown"] = "unknown",
) -> tuple[list[dict[str, Any]], str | None, set[int]]:
    rows = cluster_ocr_rows(ocr_spans)
    if not rows:
        return [], None, set()

    column_centers = _infer_numeric_column_centers(rows)
    if not column_centers:
        return [], None, set()

    period_meta = _parse_period_metadata_from_headers(rows, column_centers)
    selected_columns = _select_period_columns(period_meta, interim_period_rule)
    selected_period_label = None
    detected_years: set[int] = set()

    if selected_columns:
        col = selected_columns[0]
        period_type = str(period_meta[col].get("period_type") or "quarter")
        period_end = period_meta[col].get("period_end")
        selected_period_label = f"{period_type}:{period_end or 'unknown'}"

    # Determine likely data start row.
    data_start_idx = 0
    for idx, row in enumerate(rows):
        numeric_count = sum(1 for item in row.items if parse_numeric_value(str(item["text"])) is not None)
        if numeric_count >= 3 and re.search(r"[A-Za-z]", row.text):
            data_start_idx = idx
            break

    out: list[dict[str, Any]] = []
    skip_exact = {"income", "expenses", "particulars", "si.no", "sino"}
    for row in rows[data_start_idx:]:
        row_text = row.text.strip()
        if not row_text:
            continue
        lowered = row_text.lower()
        if lowered in skip_exact:
            continue
        if lowered.startswith("statement of") or lowered.startswith("notes"):
            continue
        if "margin" in lowered or "(in %)" in lowered:
            continue
        if "regulation 52" in lowered or "additional disclosures" in lowered:
            continue
        if "profit after tax / revenue from operations" in lowered:
            continue

        numeric_items: list[dict[str, Any]] = []
        for item in row.items:
            parsed = parse_numeric_value(str(item["text"]))
            if parsed is None:
                continue
            x_center = (float(item["x0"]) + float(item["x1"])) / 2.0
            numeric_items.append(
                {
                    "text": str(item["text"]).strip(),
                    "amount": parsed,
                    "x_center": x_center,
                    "confidence": float(item.get("confidence", 0.8)),
                }
            )
        if column_centers:
            min_center = min(column_centers)
            max_center = max(column_centers)
            numeric_items = [
                item
                for item in numeric_items
                if min_center - 25 <= item["x_center"] <= max_center + 25
            ]
        if not numeric_items:
            continue

        leftmost_numeric_x = min(item["x_center"] for item in numeric_items)
        label_parts = [
            str(item["text"]).strip()
            for item in row.items
            if (float(item["x0"]) + float(item["x1"])) / 2.0 < leftmost_numeric_x - 10
        ]
        label = " ".join(part for part in label_parts if part).strip()
        if len(label) < 3:
            # fallback to first non-numeric text token
            label = " ".join(
                str(item["text"]).strip()
                for item in row.items
                if parse_numeric_value(str(item["text"])) is None
            ).strip()
        if len(label) < 3:
            continue

        numeric_by_col: dict[int, dict[str, Any]] = {}
        for item in numeric_items:
            col_idx = _nearest_column_index(item["x_center"], column_centers)
            existing = numeric_by_col.get(col_idx)
            if existing is None or item["confidence"] > existing["confidence"]:
                numeric_by_col[col_idx] = item

        for selected_col in selected_columns:
            selected = numeric_by_col.get(selected_col)
            if selected is None:
                continue

            period_type = str(period_meta[selected_col].get("period_type") or "quarter")
            period_end = period_meta[selected_col].get("period_end")
            period_year = period_meta[selected_col].get("year")
            if isinstance(period_year, int):
                detected_years.add(period_year)

            out.append(
                {
                    "label": label,
                    "raw_value": selected["text"],
                    "amount": selected["amount"],
                    "source_snippet": row_text[:300],
                    "page_number": page_number,
                    "selected_year_column_found": True,
                    "row_parse_quality": 0.9,
                    "column_confidence": 0.92,
                    "period_type": period_type,
                    "period_end": period_end,
                    "statement_variant": statement_variant,
                    "ocr_text_confidence": float(selected["confidence"]),
                }
            )
    return out, selected_period_label, detected_years
