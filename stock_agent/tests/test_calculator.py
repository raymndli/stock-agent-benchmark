from decimal import Decimal, ROUND_UP, localcontext

import pytest
from pydantic import ValidationError

from proxy_mcp.as_of_filter import filter_as_of
from proxy_mcp.calculator import calculate
from proxy_mcp.schemas import CalculateRequest


@pytest.mark.parametrize(("expression", "precision", "exact", "rounded"), [
    ("0.1 + 0.2", None, "0.3", 0.3),
    ("max(abs(-5), min(+6, 7)) * (3 - 1) / 4", 0, "3", 3.0),
    ("round(2.675, 2) + round(25, -1) + round(2.5)", 4, "24.68", 24.68),
    ("0.1234567890123456789", 10, "0.1234567890123456789", 0.1234567890),
    ("(10 ** 12) ** 20", 4, str(10 ** 240), 1e240),
    ("2 ** -3", 2, "0.125", 0.12),
])
def test_arithmetic_is_decimal_and_independent_of_ambient_context(expression, precision, exact, rounded):
    with localcontext(prec=2, rounding=ROUND_UP):
        record = calculate(expression, precision)
    assert record["expression"] == expression
    assert Decimal(record["exact"]) == Decimal(exact)
    assert record["rounded"] == rounded
    assert record["precision"] == (4 if precision is None else precision)


@pytest.mark.parametrize("expression", [
    "x + 1", "(1).real", "import sys", "__import__('os')", "sum(1, 2)", "abs(x=1)",
    "max(*[1, 2])", "1 // 2", "True", "1j", "NaN", "1e1000", "1e308 * 10", "0 ** -1",
    "1 / 0", "0 / 0", "2 ** 21", "2 ** -21", "(1e12 + 1) ** 2", "(-1e13) ** 2",
    "round(1, 1.2)", "round(1, 1e300)", "1+" * 250 + "1",
])
def test_calculator_rejects_unsafe_or_undefined_expressions(expression):
    with pytest.raises(ValueError):
        calculate(expression)


@pytest.mark.parametrize("extra", [{"symbol": "600519.SH"}, {"as_of": "2025-05-20"}, {"precision": -1},
                                  {"precision": 11}, {"precision": True}])
def test_calculator_schema_rejects_extra_fields_and_invalid_precision(extra):
    with pytest.raises(ValidationError):
        CalculateRequest(expression="2 + 2", **extra)


def test_calculator_records_skip_pit_filtering():
    request = CalculateRequest(expression="2 + 2").to_tool_request()
    records = [calculate("2 + 2")]
    filtered, warnings = filter_as_of("calculate", request, records)
    assert filtered is records
    assert warnings == []
