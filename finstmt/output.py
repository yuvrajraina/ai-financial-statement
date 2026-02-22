from __future__ import annotations

from io import BytesIO
from decimal import Decimal
import json
from pathlib import Path

import pandas as pd

from .models import ExtractionResult, LineItemRecord


def _serialize_amount(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return float(value)


def records_to_dataframe(records: list[LineItemRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                "document_id": record.document_id,
                "source_file": record.source_file,
                "statement_type": record.statement_type,
                "fiscal_year": record.fiscal_year,
                "canonical_code": record.canonical_code,
                "canonical_label": record.canonical_label,
                "source_label": record.source_label,
                "amount": _serialize_amount(record.amount),
                "currency": record.currency,
                "unit_scale": record.unit_scale,
                "confidence": record.confidence,
                "status": record.status,
                "page_number": record.page_number,
                "source_snippet": record.source_snippet,
                "period_type": record.period_type,
                "period_end": record.period_end,
                "statement_variant": record.statement_variant,
                "notes": record.notes,
            }
        )
    return pd.DataFrame(rows)


def metadata_to_dataframe(result: ExtractionResult) -> pd.DataFrame:
    meta = result.metadata
    rows = [
        {"key": "document_id", "value": meta.document_id},
        {"key": "source_file", "value": meta.source_file},
        {"key": "selected_year", "value": meta.selected_year},
        {"key": "detected_years", "value": ", ".join(str(y) for y in meta.detected_years)},
        {"key": "statement_pages", "value": ", ".join(str(p) for p in meta.statement_pages)},
        {"key": "detected_currency", "value": meta.detected_currency},
        {"key": "detected_unit_scale", "value": meta.detected_unit_scale},
        {"key": "parse_mode", "value": meta.parse_mode},
        {"key": "ocr_used", "value": meta.ocr_used},
        {"key": "ocr_pages_processed", "value": meta.ocr_pages_processed},
        {"key": "selected_period_label", "value": meta.selected_period_label},
        {"key": "parse_warnings", "value": " | ".join(meta.parse_warnings)},
        {"key": "runtime_settings", "value": json.dumps(meta.runtime_settings, sort_keys=True)},
    ]
    return pd.DataFrame(rows)


def qa_flags_to_dataframe(result: ExtractionResult) -> pd.DataFrame:
    rows = []
    for flag in result.qa_flags:
        rows.append(
            {
                "code": flag.code,
                "severity": flag.severity,
                "message": flag.message,
                "canonical_code": flag.canonical_code,
                "row_label": flag.row_label,
                "page_number": flag.page_number,
                "details": json.dumps(flag.details, sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def calculations_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "metric_name": "gross_margin",
                "formula": "gross_profit / revenue",
                "value": '=IFERROR(SUMIFS(Data!$H:$H,Data!$E:$E,"gross_profit")/SUMIFS(Data!$H:$H,Data!$E:$E,"revenue"),"")',
            },
            {
                "metric_name": "operating_margin",
                "formula": "operating_income / revenue",
                "value": '=IFERROR(SUMIFS(Data!$H:$H,Data!$E:$E,"operating_income")/SUMIFS(Data!$H:$H,Data!$E:$E,"revenue"),"")',
            },
            {
                "metric_name": "net_margin",
                "formula": "net_income / revenue",
                "value": '=IFERROR(SUMIFS(Data!$H:$H,Data!$E:$E,"net_income")/SUMIFS(Data!$H:$H,Data!$E:$E,"revenue"),"")',
            },
            {
                "metric_name": "effective_tax_rate",
                "formula": "income_tax_expense / income_before_tax",
                "value": '=IFERROR(SUMIFS(Data!$H:$H,Data!$E:$E,"income_tax_expense")/SUMIFS(Data!$H:$H,Data!$E:$E,"income_before_tax"),"")',
            },
            {
                "metric_name": "ebitda",
                "formula": "operating_income + depreciation_and_amortization (if present)",
                "value": '=IFERROR(IF(COUNTIFS(Data!$E:$E,"depreciation_and_amortization")>0,SUMIFS(Data!$H:$H,Data!$E:$E,"operating_income")+SUMIFS(Data!$H:$H,Data!$E:$E,"depreciation_and_amortization"),""),"")',
            },
        ]
    )


def build_csv_bytes(result: ExtractionResult) -> bytes:
    data_df = records_to_dataframe(result.data)
    return data_df.to_csv(index=False).encode("utf-8")


def build_xlsx_bytes(result: ExtractionResult) -> bytes:
    data_df = records_to_dataframe(result.data)
    flags_df = qa_flags_to_dataframe(result)
    meta_df = metadata_to_dataframe(result)
    calc_df = calculations_dataframe()

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        data_df.to_excel(writer, sheet_name="Data", index=False)
        flags_df.to_excel(writer, sheet_name="QA_Flags", index=False)
        meta_df.to_excel(writer, sheet_name="Metadata", index=False)
        calc_df.to_excel(writer, sheet_name="Calculations", index=False)
    buffer.seek(0)
    return buffer.read()


def write_extraction_outputs(result: ExtractionResult, output_dir: str | Path) -> dict[str, Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    stem = Path(result.metadata.source_file).stem
    csv_path = output_root / f"{stem}_income_statement.csv"
    xlsx_path = output_root / f"{stem}_income_statement.xlsx"

    csv_path.write_bytes(build_csv_bytes(result))
    xlsx_path.write_bytes(build_xlsx_bytes(result))

    return {"csv": csv_path, "xlsx": xlsx_path}


def write_batch_summary(results: list[ExtractionResult], output_dir: str | Path) -> Path:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "batch_summary.csv"

    rows = []
    for result in results:
        extracted_count = sum(1 for r in result.data if r.status == "extracted")
        missing_count = sum(1 for r in result.data if r.status == "missing")
        below_threshold_count = sum(1 for r in result.data if r.status == "below_threshold")
        rows.append(
            {
                "document_id": result.metadata.document_id,
                "source_file": result.metadata.source_file,
                "selected_year": result.metadata.selected_year,
                "currency": result.metadata.detected_currency,
                "unit_scale": result.metadata.detected_unit_scale,
                "statement_pages": ",".join(str(p) for p in result.metadata.statement_pages),
                "extracted_count": extracted_count,
                "missing_count": missing_count,
                "below_threshold_count": below_threshold_count,
                "qa_flag_count": len(result.qa_flags),
                "success": result.success,
            }
        )
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    return summary_path
