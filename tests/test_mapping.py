from finstmt.schema import map_label_to_canonical


def test_exact_alias_mapping() -> None:
    result = map_label_to_canonical("Operating Costs")
    assert result.code == "operating_expenses"
    assert result.method in {"exact", "normalized"}
    assert result.confidence >= 0.9


def test_fuzzy_mapping_typo() -> None:
    result = map_label_to_canonical("Income from opreations")
    assert result.code == "operating_income"
    assert result.method == "fuzzy"


def test_llm_fallback_mapping() -> None:
    def fake_mapper(_: str) -> tuple[str | None, float] | None:
        return "net_income", 0.73

    result = map_label_to_canonical("Profit attributable to shareholders", allow_fuzzy=False, llm_mapper=fake_mapper)
    assert result.code == "net_income"
    assert result.method == "llm"
