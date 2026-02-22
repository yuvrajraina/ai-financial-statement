from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

from rapidfuzz import fuzz, process


@dataclass(frozen=True)
class CanonicalItem:
    code: str
    label: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class MapResult:
    code: str | None
    confidence: float
    method: str


CORE_CANONICAL_ITEMS: tuple[CanonicalItem, ...] = (
    CanonicalItem(
        code="revenue",
        label="Revenue",
        aliases=(
            "revenue",
            "revenues",
            "net sales",
            "sales",
            "total revenue",
            "turnover",
            "revenue from operations",
        ),
    ),
    CanonicalItem(
        code="cost_of_revenue",
        label="Cost of Revenue",
        aliases=(
            "cost of revenue",
            "cost of goods sold",
            "cost of sales",
            "cost of products sold",
            "cost of services",
        ),
    ),
    CanonicalItem(
        code="gross_profit",
        label="Gross Profit",
        aliases=("gross profit",),
    ),
    CanonicalItem(
        code="research_and_development",
        label="Research and Development",
        aliases=("research and development", "research & development", "r&d", "research development"),
    ),
    CanonicalItem(
        code="selling_general_admin",
        label="Selling, General and Administrative",
        aliases=(
            "selling general and administrative",
            "selling general & administrative",
            "selling and administrative",
            "sg&a",
            "sga",
        ),
    ),
    CanonicalItem(
        code="operating_expenses",
        label="Operating Expenses",
        aliases=("operating expenses", "operating expense", "operating costs", "total operating expenses"),
    ),
    CanonicalItem(
        code="operating_income",
        label="Operating Income",
        aliases=("operating income", "income from operations", "operating profit", "income from operation"),
    ),
    CanonicalItem(
        code="interest_expense",
        label="Interest Expense",
        aliases=("interest expense", "finance costs", "finance cost", "finance expense"),
    ),
    CanonicalItem(
        code="other_income_expense_net",
        label="Other Income (Expense), Net",
        aliases=(
            "other income expense net",
            "other income (expense), net",
            "other income (expense)",
            "other income expense",
            "non-operating income expense",
        ),
    ),
    CanonicalItem(
        code="income_before_tax",
        label="Income Before Tax",
        aliases=(
            "income before tax",
            "profit before tax",
            "earnings before tax",
            "pre-tax income",
            "profit before exceptional items and tax",
        ),
    ),
    CanonicalItem(
        code="income_tax_expense",
        label="Income Tax Expense",
        aliases=("income tax expense", "tax expense", "income taxes", "income tax provision"),
    ),
    CanonicalItem(
        code="net_income",
        label="Net Income",
        aliases=(
            "net income",
            "net earnings",
            "profit for the year",
            "profit attributable to owners",
            "net profit for the period",
            "net profit for the period year",
            "net profit for the period/year",
            "net profit for the period year a",
        ),
    ),
    CanonicalItem(
        code="eps_basic",
        label="EPS Basic",
        aliases=(
            "basic earnings per share",
            "earnings per share basic",
            "basic eps",
            "eps basic",
            "earnings per share basic not annualised",
        ),
    ),
    CanonicalItem(
        code="eps_diluted",
        label="EPS Diluted",
        aliases=(
            "diluted earnings per share",
            "earnings per share diluted",
            "diluted eps",
            "eps diluted",
            "earnings per share diluted not annualised",
        ),
    ),
    CanonicalItem(
        code="weighted_avg_shares_basic",
        label="Weighted Average Shares Basic",
        aliases=(
            "weighted average shares basic",
            "weighted average common shares basic",
            "basic weighted average shares",
        ),
    ),
    CanonicalItem(
        code="weighted_avg_shares_diluted",
        label="Weighted Average Shares Diluted",
        aliases=(
            "weighted average shares diluted",
            "weighted average common shares diluted",
            "diluted weighted average shares",
        ),
    ),
)

# Optional item used for EBITDA formula readiness checks.
OPTIONAL_CANONICAL_CODES: tuple[str, ...] = ("depreciation_and_amortization",)

NO_SCALE_CODES: frozenset[str] = frozenset({"eps_basic", "eps_diluted"})


def normalize_label(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _alias_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in CORE_CANONICAL_ITEMS:
        mapping[normalize_label(item.label)] = item.code
        for alias in item.aliases:
            mapping[normalize_label(alias)] = item.code
    return mapping


ALIAS_TO_CODE: dict[str, str] = _alias_map()
CANONICAL_CODES: tuple[str, ...] = tuple(item.code for item in CORE_CANONICAL_ITEMS)
CODE_TO_LABEL: dict[str, str] = {item.code: item.label for item in CORE_CANONICAL_ITEMS}


def map_label_to_canonical(
    label: str,
    allow_fuzzy: bool = True,
    llm_mapper: Callable[[str], tuple[str | None, float] | None] | None = None,
) -> MapResult:
    normalized = normalize_label(label)
    if not normalized:
        return MapResult(code=None, confidence=0.0, method="none")

    if normalized in ALIAS_TO_CODE:
        return MapResult(code=ALIAS_TO_CODE[normalized], confidence=1.0, method="exact")

    # Try direct containment against aliases for forms like "total operating costs and expenses".
    for alias, code in ALIAS_TO_CODE.items():
        if alias and alias in normalized:
            return MapResult(code=code, confidence=0.92, method="normalized")

    if allow_fuzzy:
        match = process.extractOne(
            normalized,
            ALIAS_TO_CODE.keys(),
            scorer=fuzz.token_sort_ratio,
            score_cutoff=75,
        )
        if match is not None:
            alias = match[0]
            score = float(match[1])
            return MapResult(
                code=ALIAS_TO_CODE[alias],
                confidence=max(0.65, min(0.93, score / 100.0)),
                method="fuzzy",
            )

    if llm_mapper is not None:
        llm_result = llm_mapper(label)
        if llm_result is not None:
            code, confidence = llm_result
            if code in CANONICAL_CODES:
                return MapResult(code=code, confidence=max(0.6, min(0.8, confidence)), method="llm")

    return MapResult(code=None, confidence=0.0, method="none")
