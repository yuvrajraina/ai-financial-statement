from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

UnitScale = Literal["ones", "thousands", "millions", "billions", "crores", "lakhs", "unknown"]
RecordStatus = Literal["extracted", "missing", "ambiguous", "below_threshold"]
StatementVariantPreference = Literal["consolidated_first", "standalone_first", "all"]
InterimPeriodRule = Literal["latest_quarter", "nine_months", "all_periods"]
ParseMode = Literal["native_text", "ocr"]
RecordPeriodType = Literal["quarter", "nine_months", "year"]
RecordStatementVariant = Literal["consolidated", "standalone", "unknown"]


class ExtractionConfig(BaseModel):
    min_confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    currency_override: str | None = None
    unit_override: UnitScale | None = None
    year_override: int | None = None
    page_hint: tuple[int, int] | None = None
    enable_llm_fallback: bool = False
    ollama_model: str = "qwen2.5:3b-instruct"
    ollama_url: str = "http://localhost:11434"
    enable_ocr_fallback: bool = True
    ocr_engine: Literal["rapidocr"] = "rapidocr"
    ocr_render_scale: float = Field(default=2.0, ge=1.0, le=4.0)
    statement_variant_preference: StatementVariantPreference = "consolidated_first"
    interim_period_rule: InterimPeriodRule = "latest_quarter"
    log_level: Literal["INFO", "DEBUG"] = "INFO"


class DocumentMetadata(BaseModel):
    document_id: str
    source_file: str
    detected_years: list[int] = Field(default_factory=list)
    selected_year: int | None = None
    statement_pages: list[int] = Field(default_factory=list)  # 1-based page numbers
    detected_currency: str | None = None
    detected_unit_scale: UnitScale = "unknown"
    parse_mode: ParseMode = "native_text"
    ocr_used: bool = False
    ocr_pages_processed: int = 0
    selected_period_label: str | None = None
    parse_warnings: list[str] = Field(default_factory=list)
    runtime_settings: dict[str, Any] = Field(default_factory=dict)


class QAFlag(BaseModel):
    code: str
    message: str
    severity: Literal["info", "warning", "error"] = "warning"
    row_label: str | None = None
    page_number: int | None = None
    canonical_code: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class LineItemRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    document_id: str
    source_file: str
    statement_type: Literal["income_statement"] = "income_statement"
    fiscal_year: int | None = None
    canonical_code: str
    canonical_label: str
    source_label: str | None = None
    amount: Decimal | None = None
    currency: str | None = None
    unit_scale: UnitScale = "unknown"
    confidence: float = 0.0
    status: RecordStatus = "missing"
    page_number: int | None = None
    source_snippet: str | None = None
    period_type: RecordPeriodType | None = None
    period_end: str | None = None
    statement_variant: RecordStatementVariant = "unknown"
    notes: str | None = None


class ExtractionResult(BaseModel):
    metadata: DocumentMetadata
    data: list[LineItemRecord] = Field(default_factory=list)
    qa_flags: list[QAFlag] = Field(default_factory=list)
    success: bool = True
