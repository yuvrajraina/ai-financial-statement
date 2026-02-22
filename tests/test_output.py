from io import BytesIO
from decimal import Decimal

from openpyxl import load_workbook

from finstmt.models import DocumentMetadata, ExtractionResult, LineItemRecord
from finstmt.output import build_csv_bytes, build_xlsx_bytes, calculations_dataframe, records_to_dataframe


def test_records_to_dataframe_and_calculations_shape() -> None:
    result = ExtractionResult(
        metadata=DocumentMetadata(document_id="doc", source_file="doc.pdf"),
        data=[
            LineItemRecord(
                document_id="doc",
                source_file="doc.pdf",
                fiscal_year=2024,
                canonical_code="revenue",
                canonical_label="Revenue",
                amount=Decimal("1234"),
                currency="USD",
                unit_scale="ones",
                confidence=0.99,
                status="extracted",
            )
        ],
        qa_flags=[],
        success=True,
    )
    df = records_to_dataframe(result.data)
    calc_df = calculations_dataframe()

    assert list(df.columns)[0] == "document_id"
    assert float(df.loc[0, "amount"]) == 1234.0
    assert "period_type" in df.columns
    assert "statement_variant" in df.columns
    assert set(calc_df["metric_name"]) == {
        "gross_margin",
        "operating_margin",
        "net_margin",
        "effective_tax_rate",
        "ebitda",
    }


def test_in_memory_exports() -> None:
    result = ExtractionResult(
        metadata=DocumentMetadata(document_id="doc", source_file="doc.pdf"),
        data=[
            LineItemRecord(
                document_id="doc",
                source_file="doc.pdf",
                fiscal_year=2024,
                canonical_code="revenue",
                canonical_label="Revenue",
                amount=Decimal("1234"),
                currency="USD",
                unit_scale="ones",
                confidence=0.99,
                status="extracted",
            )
        ],
        qa_flags=[],
        success=True,
    )

    csv_blob = build_csv_bytes(result)
    xlsx_blob = build_xlsx_bytes(result)

    assert b"canonical_code" in csv_blob
    workbook = load_workbook(BytesIO(xlsx_blob))
    assert workbook.sheetnames == ["Data", "QA_Flags", "Metadata", "Calculations"]
