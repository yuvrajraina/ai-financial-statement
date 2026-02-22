from __future__ import annotations

import logging
from pathlib import Path
import re
from importlib.metadata import version as package_version

import typer

from .extractor import extract_income_statement, run_batch
from .logging_utils import configure_logging
from .models import ExtractionConfig
from .output import write_batch_summary, write_extraction_outputs

app = typer.Typer(no_args_is_help=True, add_completion=False)
LOGGER = logging.getLogger("finstmt.cli")


def parse_page_hint(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", value)
    if not match:
        raise typer.BadParameter("Page hint must be in the form START-END, e.g. 45-60.")
    start = int(match.group(1))
    end = int(match.group(2))
    if start <= 0 or end <= 0 or end < start:
        raise typer.BadParameter("Page hint must be positive and END must be >= START.")
    return start, end


@app.command()
def extract(
    input_path: Path = typer.Argument(..., help="Path to a PDF file or folder containing PDFs."),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory for CSV/XLSX."),
    min_confidence: float = typer.Option(0.8, help="Confidence threshold for accepted values."),
    currency_override: str | None = typer.Option(None, help="Optional currency override, e.g. USD."),
    unit_override: str | None = typer.Option(
        None, help="Optional unit override: ones, thousands, millions, billions, crores, or lakhs."
    ),
    year_override: int | None = typer.Option(None, help="Optional fiscal year override."),
    page_hint: str | None = typer.Option(None, help="Optional page range hint, e.g. 45-60."),
    enable_llm_fallback: bool = typer.Option(
        False, help="Enable local Ollama fallback for unresolved label mapping."
    ),
    enable_ocr_fallback: bool = typer.Option(
        True, "--enable-ocr-fallback/--no-enable-ocr-fallback", help="Enable OCR fallback for scanned PDFs."
    ),
    ocr_engine: str = typer.Option("rapidocr", help="OCR engine (currently: rapidocr)."),
    ocr_render_scale: float = typer.Option(2.0, help="OCR page render scale (1.0-4.0)."),
    statement_variant_preference: str = typer.Option(
        "consolidated_first",
        help="Statement preference: consolidated_first, standalone_first, all.",
    ),
    interim_period_rule: str = typer.Option(
        "latest_quarter",
        help="Interim period rule: latest_quarter, nine_months, all_periods.",
    ),
    ollama_model: str = typer.Option("qwen2.5:3b-instruct", help="Ollama model name."),
    log_level: str = typer.Option("INFO", help="Logging level: INFO or DEBUG."),
) -> None:
    if not input_path.exists():
        raise typer.BadParameter(f"Input path does not exist: {input_path}")

    normalized_unit_override = unit_override.lower() if unit_override else None
    if normalized_unit_override and normalized_unit_override not in {
        "ones",
        "thousands",
        "millions",
        "billions",
        "crores",
        "lakhs",
        "unknown",
    }:
        raise typer.BadParameter(
            "unit-override must be one of: ones, thousands, millions, billions, crores, lakhs, unknown."
        )
    if ocr_engine.lower() != "rapidocr":
        raise typer.BadParameter("ocr-engine must be 'rapidocr'.")
    if statement_variant_preference not in {"consolidated_first", "standalone_first", "all"}:
        raise typer.BadParameter("statement-variant-preference must be one of: consolidated_first, standalone_first, all.")
    if interim_period_rule not in {"latest_quarter", "nine_months", "all_periods"}:
        raise typer.BadParameter("interim-period-rule must be one of: latest_quarter, nine_months, all_periods.")

    configure_logging(log_level)
    cfg = ExtractionConfig(
        min_confidence=min_confidence,
        currency_override=currency_override,
        unit_override=normalized_unit_override,  # type: ignore[arg-type]
        year_override=year_override,
        page_hint=parse_page_hint(page_hint),
        enable_llm_fallback=enable_llm_fallback,
        enable_ocr_fallback=enable_ocr_fallback,
        ocr_engine=ocr_engine.lower(),  # type: ignore[arg-type]
        ocr_render_scale=ocr_render_scale,
        statement_variant_preference=statement_variant_preference,  # type: ignore[arg-type]
        interim_period_rule=interim_period_rule,  # type: ignore[arg-type]
        ollama_model=ollama_model,
        log_level=log_level.upper(),  # type: ignore[arg-type]
    )

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise typer.BadParameter("Input file must be a PDF.")
        result = extract_income_statement(str(input_path), cfg)
        outputs = write_extraction_outputs(result, out)
        typer.echo(f"CSV:  {outputs['csv']}")
        typer.echo(f"XLSX: {outputs['xlsx']}")
        typer.echo(f"QA flags: {len(result.qa_flags)}")
        return

    results = run_batch(str(input_path), cfg)
    if not results:
        typer.echo("No PDFs found in the input folder.")
        return

    for result in results:
        outputs = write_extraction_outputs(result, out)
        LOGGER.info(
            "outputs_written",
            extra={
                "extra_data": {
                    "source_file": result.metadata.source_file,
                    "csv": str(outputs["csv"]),
                    "xlsx": str(outputs["xlsx"]),
                }
            },
        )
    summary_path = write_batch_summary(results, out)
    typer.echo(f"Processed {len(results)} PDFs.")
    typer.echo(f"Batch summary: {summary_path}")


@app.command("version")
def show_version() -> None:
    typer.echo(package_version("finstmt"))


def main() -> None:
    app()
