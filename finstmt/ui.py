from __future__ import annotations

from importlib.metadata import version as package_version
from pathlib import Path
import re
from tempfile import mkdtemp
import shutil
import time

import streamlit as st

from finstmt.extractor import extract_income_statement
from finstmt.models import ExtractionConfig, UnitScale
from finstmt.output import (
    build_csv_bytes,
    build_xlsx_bytes,
    metadata_to_dataframe,
    qa_flags_to_dataframe,
    records_to_dataframe,
)


def _parse_page_hint(value: str) -> tuple[int, int] | None:
    cleaned = value.strip()
    if not cleaned:
        return None
    match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", cleaned)
    if not match:
        raise ValueError("Page hint must be START-END, for example 45-60.")
    start = int(match.group(1))
    end = int(match.group(2))
    if start <= 0 or end <= 0 or end < start:
        raise ValueError("Page hint must be positive and END must be >= START.")
    return start, end


def _build_config(
    *,
    min_confidence: float,
    currency_override: str,
    unit_override: str,
    year_override: str,
    page_hint: str,
    enable_llm_fallback: bool,
    enable_ocr_fallback: bool,
    ocr_render_scale: float,
    statement_variant_preference: str,
    interim_period_rule: str,
    ollama_model: str,
    log_level: str,
) -> ExtractionConfig:
    parsed_year_override = int(year_override) if year_override.strip() else None
    parsed_page_hint = _parse_page_hint(page_hint)

    parsed_unit_override: UnitScale | None = None
    if unit_override and unit_override != "auto":
        parsed_unit_override = unit_override  # type: ignore[assignment]

    return ExtractionConfig(
        min_confidence=min_confidence,
        currency_override=currency_override.strip().upper() or None,
        unit_override=parsed_unit_override,
        year_override=parsed_year_override,
        page_hint=parsed_page_hint,
        enable_llm_fallback=enable_llm_fallback,
        enable_ocr_fallback=enable_ocr_fallback,
        ocr_engine="rapidocr",
        ocr_render_scale=ocr_render_scale,
        statement_variant_preference=statement_variant_preference,  # type: ignore[arg-type]
        interim_period_rule=interim_period_rule,  # type: ignore[arg-type]
        ollama_model=ollama_model.strip() or "qwen2.5:3b-instruct",
        log_level=log_level,  # type: ignore[arg-type]
    )


def _render_header() -> None:
    st.set_page_config(page_title="FinStmt Extractor", page_icon=":bar_chart:", layout="wide")
    st.markdown(
        """
        <style>
        .hero {
          background: linear-gradient(120deg, #fdf8e9 0%, #eef7ff 48%, #e8fbe8 100%);
          border: 1px solid #d9e8dd;
          border-radius: 14px;
          padding: 18px 20px;
          margin-bottom: 16px;
        }
        .hero h1 {
          margin: 0;
          color: #16324f;
          letter-spacing: 0.2px;
        }
        .hero p {
          margin: 4px 0 0 0;
          color: #2f4f4f;
        }
        </style>
        <div class="hero">
          <h1>Financial Statement Extractor</h1>
          <p>Upload one annual report PDF and download income statement output as CSV/XLSX.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"finstmt v{package_version('finstmt')}")


def _cleanup_temp_dir(path: Path, retries: int = 8, delay_seconds: float = 0.25) -> bool:
    for attempt in range(retries):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            if attempt == retries - 1:
                return False
            time.sleep(delay_seconds)
    return False


def run_app() -> None:
    _render_header()

    left, right = st.columns([1.1, 1.9], gap="large")

    with left:
        st.subheader("Inputs")
        uploaded_pdf = st.file_uploader("Annual report PDF", type=["pdf"])
        min_confidence = st.slider("Min confidence", min_value=0.0, max_value=1.0, value=0.8, step=0.01)

        with st.expander("Advanced options"):
            currency_override = st.text_input("Currency override (optional)", placeholder="USD")
            unit_override = st.selectbox(
                "Unit override",
                options=["auto", "ones", "thousands", "millions", "billions", "crores", "lakhs", "unknown"],
                index=0,
            )
            year_override = st.text_input("Year override (optional)", placeholder="2025")
            page_hint = st.text_input("Page hint (optional)", placeholder="45-60")
            enable_llm_fallback = st.checkbox("Enable local Ollama fallback")
            enable_ocr_fallback = st.checkbox("Enable OCR fallback (for scanned PDFs)", value=True)
            ocr_render_scale = st.slider("OCR render scale", min_value=1.0, max_value=4.0, value=2.0, step=0.1)
            statement_variant_preference = st.selectbox(
                "Statement preference",
                options=["consolidated_first", "standalone_first", "all"],
                index=0,
            )
            interim_period_rule = st.selectbox(
                "Interim period rule",
                options=["latest_quarter", "nine_months", "all_periods"],
                index=0,
            )
            ollama_model = st.text_input("Ollama model", value="qwen2.5:3b-instruct")
            log_level = st.selectbox("Log level", options=["INFO", "DEBUG"], index=0)

        extract_clicked = st.button("Extract to CSV/XLSX", type="primary", use_container_width=True)

    with right:
        st.subheader("Output")
        st.info("Upload a PDF and click Extract to generate downloadable files.")

    if not extract_clicked:
        return

    if uploaded_pdf is None:
        st.error("Please upload a PDF file first.")
        return

    try:
        cfg = _build_config(
            min_confidence=min_confidence,
            currency_override=currency_override,
            unit_override=unit_override,
            year_override=year_override,
            page_hint=page_hint,
            enable_llm_fallback=enable_llm_fallback,
            enable_ocr_fallback=enable_ocr_fallback,
            ocr_render_scale=ocr_render_scale,
            statement_variant_preference=statement_variant_preference,
            interim_period_rule=interim_period_rule,
            ollama_model=ollama_model,
            log_level=log_level,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    result = None
    cleanup_ok = True
    with st.spinner("Extracting income statement..."):
        tmpdir = Path(mkdtemp(prefix="finstmt_ui_"))
        try:
            pdf_path = tmpdir / uploaded_pdf.name
            pdf_path.write_bytes(uploaded_pdf.getbuffer())
            result = extract_income_statement(str(pdf_path), cfg)
        except Exception as exc:
            st.error(f"Extraction failed: {exc}")
            return
        finally:
            cleanup_ok = _cleanup_temp_dir(tmpdir)

    if result is None:
        st.error("Extraction did not produce a result.")
        return
    if not cleanup_ok:
        st.warning("Temporary files could not be removed immediately on Windows; they will be cleaned up later.")

    data_df = records_to_dataframe(result.data)
    flags_df = qa_flags_to_dataframe(result)
    metadata_df = metadata_to_dataframe(result)
    csv_bytes = build_csv_bytes(result)
    xlsx_bytes = build_xlsx_bytes(result)

    st.success(
        f"Extraction finished. Extracted rows: {(data_df['status'] == 'extracted').sum()} / {len(data_df)} | "
        f"QA flags: {len(flags_df)}"
    )
    st.info(
        "Parse mode: "
        f"`{result.metadata.parse_mode}` | "
        f"Statement pages: `{result.metadata.statement_pages}` | "
        f"Selected period: `{result.metadata.selected_period_label or 'n/a'}`"
    )

    dl_col1, dl_col2 = st.columns(2)
    stem = Path(uploaded_pdf.name).stem
    with dl_col1:
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name=f"{stem}_income_statement.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download XLSX",
            data=xlsx_bytes,
            file_name=f"{stem}_income_statement.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    tab_data, tab_flags, tab_meta = st.tabs(["Data", "QA Flags", "Metadata"])
    with tab_data:
        st.dataframe(data_df, use_container_width=True, hide_index=True)
    with tab_flags:
        if flags_df.empty:
            st.success("No QA flags.")
        else:
            st.dataframe(flags_df, use_container_width=True, hide_index=True)
    with tab_meta:
        st.dataframe(metadata_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    run_app()
