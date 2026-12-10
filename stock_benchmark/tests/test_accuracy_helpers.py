import asyncio
import json

import pytest

from eval_judge import (
    RunBundle,
    SessionCallRecord,
    SessionTrace,
    SessionTurnRecord,
    build_multi_symbol_fact_table,
    inspect_calculator_tool,
    resolve_metric_truth,
    run_rule_checks,
    safe_calculate,
)

A, B = "600519.SH", "000858.SZ"
AS_OF = "2026-11-29"
DAY = "2026-09-30"
TRADE_DAY = "2026-11-27"
START = "2026-08-27"


def stock_call(tool, symbol, *, summary=None, records=(), visible=None, **options):
    args = {"symbol": symbol, "as_of": AS_OF, **options}
    return SessionCallRecord(
        tool_name=tool, raw_arguments=args, status="ok", summary=summary, records=list(records),
        model_content=None if visible is None else json.dumps({"records": visible}, ensure_ascii=False),
    )


def income(day, profit, revenue, **fields):
    return {"statement": "income", "report_date": day, "period_type": "cumulative", "AMOUNT_UNIT": "亿元",
            "PARENT_NETPROFIT": profit, "OPERATE_INCOME": revenue, **fields}


@pytest.fixture
def trace():
    window = {"window_start_date": START, "actual_latest_trade_date": TRADE_DAY}
    calls = [
        stock_call("get_financials", A, records=[
            income(DAY, 50.005, 100.009, OPERATE_COST=60, NETPROFIT=60),
            income("2026-06-30", 20.004, 70), income("2025-09-30", 34, 82), income("2025-06-30", 19, 58),
            {"statement": "cashflow", "report_date": DAY, "period_type": "cumulative", "NETCASH_OPERATE": 5_000_500_000},
            {"statement": "balance", "report_date": DAY, "period_type": "cumulative",
             "TOTAL_ASSETS": 800_000_000, "TOTAL_LIABILITIES": 200_000_000},
        ]),
        stock_call("get_financials", B, records=[income(DAY, 20.004, 40.005)]),
        stock_call("get_prices", A, adjust="qfq", summary=window | {"latest_close": 1500, "period_change_pct": 2.005}),
        stock_call("get_prices", B, adjust="qfq", summary=window | {"latest_close": 100, "period_change_pct": -1.004}),
        stock_call("get_market_context", A, summary={
            "benchmarks": [window | {"index_code": "000300.SH", "period_change_pct": 1.25}],
        }),
        stock_call("get_valuation", A, summary={
            "actual_latest_trade_date": TRADE_DAY, "latest": {"pe_ttm": 20.005, "pb": 5},
            "history_percentiles": {"pe_ttm": {"1y": {"percentile_pct": 50}, "3y": {"status": "insufficient_sample"}}},
        }),
        stock_call("get_valuation", B, summary={"actual_latest_trade_date": TRADE_DAY, "latest": {"pe_ttm": 10.004, "pb": 3}}),
    ]
    return SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls)])


def test_multi_stock_isolation_and_decimal_cross_truth(trace):
    facts = build_multi_symbol_fact_table(trace, [A.lower(), B])
    assert facts["symbols"] == [A, B]
    first, second = facts["by_symbol"].values()
    assert first["prices_gt"]["latest_close"] == 1500
    assert second["prices_gt"]["latest_close"] == 100
    assert len(first["financials_gt"]["income"]) == 4
    assert len(second["financials_gt"]["income"]) == 1
    assert not second["market_context_gt"]["benchmarks"]
    assert first["calendar_gt"]["as_of_weekday"] == "周日"
    assert first["calendar_gt"]["actual_latest_trade_weekday"] == "周五"
    gt = facts["cross_stock_gt"]
    assert gt["pe_ttm_diff"]["value"] == 10.001
    assert gt["pe_ttm_diff"]["bounds"] == [10, 10.01]
    assert gt["parent_netprofit_ratio"]["value"] == pytest.approx(50.005 / 20.004)
    assert gt["operate_income_ratio"]["value"] == pytest.approx(100.009 / 40.005)
    assert gt["period_change_diff_pp"]["value"] == 3.009
    assert gt["period_change_diff_pp"]["bounds"] == [3.01, 3.01]
    assert gt["parent_netprofit_ratio"]["report_date"] == DAY
    assert resolve_metric_truth(facts, "cross:pe_ttm_diff") == gt["pe_ttm_diff"]
    reverse = build_multi_symbol_fact_table(trace, [B, A])
    assert resolve_metric_truth(reverse, "cross:pe_ttm_diff")["value"] == -10.001


def test_resolve_financial_market_and_valuation_truths(trace):
    facts = build_multi_symbol_fact_table(trace, [A])
    assert not facts["cross_stock_gt"]

    def truth(ref):
        return resolve_metric_truth(facts, f"{A}:{ref}")

    cumulative = truth(f"{DAY}:PARENT_NETPROFIT")
    assert (cumulative["value"], cumulative["unit"], cumulative["yuan"]) == (50.005, "亿元", 5_000_500_000)
    quarter = truth("2026Q3_single:PARENT_NETPROFIT")
    assert quarter["value"] == 30.001
    assert quarter["bounds"] == [30.0, 30.01]
    growth = truth("2026q3_single:PARENT_NETPROFIT_YOY")
    assert growth["value"] == pytest.approx((30.001 - 15) / 15 * 100)
    assert len(growth["bounds"]) == 2
    assert truth(f"{DAY}:cash_to_profit_ratio")["value"] == 1
    assert truth(f"{DAY}:debt_to_assets_pct")["value"] == 25
    assert truth(f"{DAY}:gross_margin_pct")["value"] == pytest.approx((100.009 - 60) / 100.009 * 100)
    assert truth(f"{DAY}:net_margin_pct")["value"] == pytest.approx(60 / 100.009 * 100)
    assert truth("prices:excess_pct_points_hs300")["value"] == pytest.approx(0.755)
    assert truth("prices:period_change_pct")["value"] == 2.005
    assert truth("prices:latest_close")["value"] == 1500
    assert truth("valuation:pe_ttm")["value"] == 20.005
    assert truth("valuation:pb")["value"] == 5
    assert truth("valuation:pe_ttm_percentiles")["value"]["1y"]["percentile_pct"] == 50
    assert truth("2026Q5_single:NETPROFIT") is None
    assert truth(f"{DAY}:UNKNOWN") is None
    assert resolve_metric_truth(facts, f"{B}:{DAY}:PARENT_NETPROFIT") is None


@pytest.mark.parametrize(("net_profit", "parent_profit", "derived_ratio", "metric_ratio"), [
    (-24, -20, None, None),
    (0, 0, None, None),
    (24, 20, 1.25, 1.5),
])
def test_cash_to_profit_ratio_requires_positive_profit(net_profit, parent_profit, derived_ratio, metric_ratio):
    calls = [stock_call("get_financials", A, records=[
        income(DAY, parent_profit, 100, NETPROFIT=net_profit),
        {"statement": "cashflow", "report_date": DAY, "period_type": "cumulative", "AMOUNT_UNIT": "亿元",
         "NETCASH_OPERATE": 30},
    ])]
    trace = SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls)])
    facts = build_multi_symbol_fact_table(trace, [A])

    period, = facts["by_symbol"][A]["derived_gt"]["period_metrics"]
    truth = resolve_metric_truth(facts, f"{A}:{DAY}:cash_to_profit_ratio")
    if derived_ratio is None:
        assert "cash_to_profit_ratio" not in period
        assert truth is None
    else:
        assert period["cash_to_profit_ratio"] == derived_ratio
        assert truth["value"] == metric_ratio and truth["unit"] == "倍"


@pytest.mark.parametrize(("symbol", "index_code", "board"), [
    ("688001.SH", "000688.SH", "star50"),
    ("688001.SH", "STAR50", "star50"),
    ("688001.SH", "kc50", "star50"),
    ("300750.SZ", "399006.SZ", "chinext"),
    ("300750.SZ", "CHINEXT", "chinext"),
])
def test_resolve_board_benchmark_excess_return(symbol, index_code, board):
    window = {"window_start_date": START, "window_end_date": TRADE_DAY}
    calls = [
        stock_call("get_prices", symbol, adjust="qfq", summary=window | {"period_change_pct": 4.5}),
        stock_call("get_market_context", symbol, summary={"benchmarks": [
            window | {"index_code": "000300.SH", "period_change_pct": 2},
            window | {"index_code": index_code, "period_change_pct": 5.75},
        ]}),
    ]
    trace = SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls)])
    facts = build_multi_symbol_fact_table(trace, [symbol])

    assert resolve_metric_truth(facts, f"{symbol}:prices:excess_pct_points_{board}") == {
        "value": -1.25, "unit": "百分点", "bounds": [], "adjust": "qfq", **window,
    }


@pytest.mark.parametrize(("fields", "financial", "gross_margin"), [
    ({"org_type": "Securities"}, True, None),
    ({"SECURITY_NAME_ABBR": "中国平安", "EARNED_PREMIUM": 80}, True, None),
    ({"FEE_COMMISSION_NI": 45}, True, None),
    ({"ORG_TYPE": "保险"}, True, None),
    ({}, False, None),
    ({"OPERATE_COST": 60, "FEE_COMMISSION_INCOME": 3}, False, 40),
])
def test_financial_sector_uses_company_type_or_industry_statement_fields(fields, financial, gross_margin):
    calls = [stock_call("get_financials", A, records=[income(DAY, 20, 100, **fields)])]
    trace = SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls)])
    facts = build_multi_symbol_fact_table(trace, [A])

    stock = facts["by_symbol"][A]
    assert stock["is_financial_sector"] is financial
    items = {row["item_id"] for row in stock["mandatory_items"]}
    assert ("financial_industry_metrics" in items) is financial
    assert ("operating_margins" in items) is (not financial)
    truth = resolve_metric_truth(facts, f"{A}:{DAY}:gross_margin_pct")
    assert (truth["value"] if truth else None) == gross_margin


def test_resolve_pb_percentiles_keeps_history_and_trade_date(trace):
    history = {"1y": {"percentile_pct": 0}, "3y": {"status": "insufficient_sample"}}
    trace.turns[0].calls[-2].summary["history_percentiles"]["pb"] = history
    facts = build_multi_symbol_fact_table(trace, [A, B])

    assert resolve_metric_truth(facts, f"{A}:valuation:PB_PERCENTILES") == {
        "value": history, "unit": "%", "bounds": [], "trade_date": TRADE_DAY,
    }
    assert resolve_metric_truth(facts, f"{B}:valuation:pb_percentiles") is None


def test_cross_metrics_require_comparable_periods_and_price_windows(trace):
    calls = trace.turns[0].calls
    calls[1].records[0]["report_date"] = "2026-03-31"
    calls[3].summary["window_start_date"] = "2026-08-28"
    calls[-1].summary["actual_latest_trade_date"] = "2026-11-26"
    assert build_multi_symbol_fact_table(trace, [A, B])["cross_stock_gt"] == {}


@pytest.mark.parametrize("use_mapping", [False, True])
def test_explicit_price_window_uses_aligned_daily_closes_from_a_wider_response(trace, use_mapping):
    start, end = "2026-08-29", AS_OF
    first, last = "2026-08-31", "2026-11-26"
    window = {"start_date": start, "end_date": end} if use_mapping else (start, end)
    wide = {"window_start_date": "2026-07-29", "window_end_date": TRADE_DAY, "period_change_pct": 99}

    def daily(*rows, **fields):
        return [{"trade_date": day, "close": close, **fields} for day, close in rows]

    calls = trace.turns[0].calls
    calls[2].summary = calls[3].summary = wide
    calls[2].records = daily((TRADE_DAY, 150), (first, 100), (last, 112), ("2026-07-29", 80))
    calls[3].records = daily((first, 200), (last, 194), ("2026-07-29", 100), ("2026-11-30", 999))
    calls[4].records = [
        *daily(("2026-07-29", 450), (first, 500), (last, 520), (TRADE_DAY, 530), index_code="000300.SH"),
        *daily((first, 400), (TRADE_DAY, 450), index_code="399006.SZ"),
    ]
    calls[4].summary = {"benchmarks": [wide | {"index_code": "000300.SH"}, wide | {"index_code": "399006.SZ"}]}
    calls.append(stock_call("get_prices", A, adjust="hfq", records=daily((first, 1), (last, 100))))

    facts = build_multi_symbol_fact_table(trace, [A, B], price_window=window)
    for ref, expected in [
        (f"{A}:prices:period_change_pct", 12), (f"{B}:prices:period_change_pct", -3),
        (f"{A}:prices:excess_pct_points_hs300", 8), ("cross:period_change_diff_pp", 15),
    ]:
        truth = resolve_metric_truth(facts, ref)
        assert (truth["value"], truth["window_start_date"], truth["window_end_date"], truth["adjust"]) == (
            expected, first, last, "qfq",
        )
    assert [row["index_code"] for row in facts["by_symbol"][A]["market_context_gt"]["benchmarks"]] == ["000300.SH"]

    single = build_multi_symbol_fact_table(trace, [A], price_window=window)
    assert resolve_metric_truth(single, f"{A}:prices:period_change_pct")["value"] == 50
    for call in calls:
        call.raw_arguments["as_of"] = last
    earlier = build_multi_symbol_fact_table(trace, [A], last, price_window=window)
    assert resolve_metric_truth(earlier, f"{A}:prices:period_change_pct")["value"] == 12


def test_explicit_price_window_preserves_summary_only_truths(trace):
    original = build_multi_symbol_fact_table(trace, [A, B])
    assert build_multi_symbol_fact_table(trace, [A, B], price_window=("2026-08-29", AS_OF)) == original


def test_scope_mixed_rows_visible_evidence_and_turn_selection():
    mixed = [
        {"trade_date": TRADE_DAY, "symbol": A, "close": 20},
        {"trade_date": TRADE_DAY, "symbol": B, "close": 40},
    ]
    calls = [stock_call("get_prices", A, adjust="qfq", records=mixed, visible=mixed, summary={"latest_close": 40}),
             stock_call("get_prices", None, adjust="qfq", records=[*mixed, {"trade_date": TRADE_DAY, "close": 999}],
                        visible=[mixed[0]])]
    trace = SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls), SessionTurnRecord(2, calls=[
        stock_call("get_prices", B, adjust="qfq", records=[mixed[1]]),
    ])])
    first = build_multi_symbol_fact_table(trace, [A, B], turn_idx=1)
    assert first["by_symbol"][A]["prices_gt"]["latest_close"] == 20
    assert "latest_close" not in first["by_symbol"][B]["prices_gt"]
    assert build_multi_symbol_fact_table(trace, [A, B])["by_symbol"][B]["prices_gt"]["latest_close"] == 40
    assert "latest_close" not in build_multi_symbol_fact_table(trace, [A], "2026-11-26")["by_symbol"][A]["prices_gt"]


def test_fact_table_excludes_future_rows_and_preserves_direct_single_quarter():
    quarter = income(DAY, 20, 50, period_type="single_quarter", PARENT_NETPROFIT_YOY=13.5)
    calls = [stock_call("get_financials", A, records=[quarter]), stock_call("get_announcements", A, records=[
        {"published_at": "2026-11-30", "title": "截止日后披露", "summary": "归母净利润300亿元。"},
        {"published_at": "2026-11-26", "title": "截止日前披露", "summary": "归母净利润20亿元。"},
    ])]
    facts = build_multi_symbol_fact_table(SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls)]), [A])
    assert resolve_metric_truth(facts, f"{A}:2026Q3_single:PARENT_NETPROFIT")["value"] == 20
    assert resolve_metric_truth(facts, f"{A}:2026Q3_single:PARENT_NETPROFIT_YOY")["value"] == 13.5
    assert [row["title"] for row in facts["by_symbol"][A]["visible_publications"]] == ["截止日前披露"]


@pytest.mark.parametrize("expression", [
    "1472.30 ÷ 1297.40 − 1 = +13.48%",
    "(192.2378 / 185.23) - 1 = +3.78%",
    "192.2378 / 185.23 - 1 = +3.78%",
    "3 × 40 - 20 = 100",
    "3 * 40 - 20 = 100",
    "100 - 20 = 40 × 2",
    "100 - 20 = 160 / 2",
])
def test_arithmetic_checks_skip_partial_equations(expression):
    result = run_rule_checks(RunBundle(report_text=expression), {})
    assert result["issues"] == []
    assert result["arithmetic_checks"] == 0


def test_arithmetic_checks_flag_incorrect_standalone_subtraction():
    result = run_rule_checks(RunBundle(report_text="100 - 20 = 70"), {})
    assert result["arithmetic_checks"] == 1
    issue, = result["issues"]
    assert issue["code"] == "ARITHMETIC_ERROR"
    assert issue["expected"] == 80


@pytest.mark.parametrize(("expression", "expected"), [
    ("0.1 + 0.2", "0.3"), ("-(2 + +3) * 4 / 2", "-10"), ("abs(-3) - 1", "2"),
    ("round(2.675, 2)", "2.68"), ("round(-2.5)", "-3"), ("round(125, -1)", "130"),
    ("yoy_pct(-9, -12)", "25.00"), ("ratio(3, 4)", "0.75"), ("margin_pct(1, 4)", "25.00"),
    ("diff_pp(-1.7, 2.05)", "-3.75"), ("1e-4 + 2e-4", "0.0003"),
])
def test_safe_calculator_decimal_arithmetic(expression, expected):
    assert safe_calculate(expression) == {"ok": True, "value": expected}


@pytest.mark.parametrize("expression", [
    "import math", "__import__('os')", "(1).__class__", "[1][0]", "2 ** 1000000", "1e999999", "0e999",
    "unknown(1)", "abs(x)", "True + 1", "round(1, ndigits=2)", "round(1, 100)", "ratio(2, 0)",
    "yoy_pct(3, 0)", "1 // 2", "[1 for x in (2,)]", "1 + " * 130 + "1", "1 + " * 50 + "1", "",
])
def test_safe_calculator_rejects_unsafe_or_invalid_expressions(expression):
    result = safe_calculate(expression)
    assert result["ok"] is False
    assert result["error"]


def test_inspect_tool_returns_json_result():
    calculate = inspect_calculator_tool()
    assert json.loads(asyncio.run(calculate("ratio(5, 2)"))) == {"ok": True, "value": "2.5"}
    assert json.loads(asyncio.run(calculate("1 / 0")))["ok"] is False
