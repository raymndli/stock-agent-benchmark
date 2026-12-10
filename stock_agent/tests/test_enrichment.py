import asyncio
import json
from copy import deepcopy
from datetime import date, timedelta

import pytest

from proxy_mcp.cache import JsonCache
from proxy_mcp.enrichment import compact_financials, enrich_financials, enrich_prices, enrich_publications
from proxy_mcp.providers.base import ProviderResponse, StubProvider
from proxy_mcp.schemas import ToolRequest
from proxy_mcp.server import Proxy
from proxy_mcp.trace_logger import TraceLogger


def price_records(closes):
    first = date(2025, 1, 1)
    return [
        {"trade_date": (first + timedelta(days=index)).isoformat(), "close": close, "adjust": "qfq"}
        for index, close in enumerate(closes)
    ]


def summarize(records, *, status="ok", as_of=None, end_date=None, indicator_records=None):
    request = ToolRequest(symbol="600519.SH", as_of=as_of or records[-1]["trade_date"], end_date=end_date)
    return enrich_prices(request, status, records, indicator_records=indicator_records)


@pytest.mark.parametrize(("as_of", "end_date", "requested_end_date", "aligned"), [
    ("2025-05-19", "2025-05-18", "2025-05-18", False),  # weekend
    ("2025-05-19", None, "2025-05-19", False),  # no row on the requested trading day
    ("2025-05-19T02:00Z", "2025-05-20", "2025-05-19", False),  # cutoff before the next available close
    ("2025-05-19", "2025-05-16", "2025-05-16", True),
    ("2025-05-16", "2025-05-19", "2025-05-16", True),
])
def test_requested_end_date_vs_latest_trade_date(as_of, end_date, requested_end_date, aligned):
    records = [{"trade_date": "2025-05-16", "close": 10}]
    summary, warnings = summarize(records, as_of=as_of, end_date=end_date)

    assert summary["requested_end_date"] == requested_end_date
    assert summary["actual_latest_trade_date"] == "2025-05-16"
    assert summary["date_aligned"] is aligned
    assert summary["adjust"] == "unknown"
    for metric in ("prev_close", "daily_change", "daily_change_pct", "period_change_pct"):
        assert summary[metric] is None
    if aligned:
        assert warnings == []
    else:
        warning, = warnings
        assert f"requested end date {requested_end_date}" in warning
        assert "actual latest trade date 2025-05-16" in warning
        assert "Prices and technical indicators are based on 2025-05-16" in warning


def test_65_day_rising_window_has_prices_extrema_and_all_moving_averages():
    records = price_records(range(100, 165))
    for row in records:
        row.update(open=row["close"], high=row["close"] + 3, low=row["close"] - 2, volume=100)
    original = deepcopy(records)
    summary, warnings = summarize(records)

    assert records == original
    assert warnings == []
    assert summary["window_start_date"] == records[0]["trade_date"]
    assert summary["window_end_date"] == records[-1]["trade_date"]
    assert summary["total_records"] == 65
    assert summary["adjust"] == "qfq"
    assert summary["latest_close"] == 164
    assert summary["prev_close"] == 163
    assert summary["daily_change"] == 1
    assert summary["daily_change_pct"] == pytest.approx(0.6135)
    assert summary["period_change_pct"] == 64
    assert summary["period_high"] == 167
    assert summary["period_low"] == 98
    for key, value in {"ma5": 162, "ma10": 159.5, "ma20": 154.5, "ma60": 134.5}.items():
        assert summary["ma"][key] == {
            "value": value, "price_vs_ma": "above", "slope_abs": 1,
            "slope_pct_per_day": 0.6098, "direction": "rising", "turning_signal": "continuing_up",
        }


@pytest.mark.parametrize(("closes", "price_vs_ma", "direction", "signal", "slope", "ma60"), [
    (range(164, 99, -1), "below", "falling", "continuing_down", -1, 129.5),
    ([100.1] * 65, "equal", "flat", "short_term_flat", 0, 100.1),
    ([1000] + [100] * 64, "equal", "flat", "short_term_flat", 0, 100),  # only the latest five MA points
    (range(4936, 5001), "above", "flat", "continuing_up", 1, 4970.5),  # slope is exactly 0.02% per day
    (range(5064, 4999, -1), "below", "flat", "continuing_down", -1, 5029.5),
])
def test_moving_average_direction_and_thresholds(closes, price_vs_ma, direction, signal, slope, ma60):
    summary, _ = summarize(price_records(closes))
    assert summary["ma"]["ma60"]["value"] == ma60
    for ma in summary["ma"].values():
        assert ma["price_vs_ma"] == price_vs_ma
        assert ma["direction"] == direction
        assert ma["slope_abs"] == slope
        assert ma["turning_signal"] == signal


@pytest.mark.parametrize(("tail", "signal", "slope", "direction"), [
    ([95, 95, 110], "turning_up", -0.1, "falling"),
    ([105, 105, 90], "turning_down", 0.1, "rising"),
    ([100, 100, 101], "turning_up", 0.06, "rising"),
])
def test_turning_signal_uses_the_two_latest_differences(tail, signal, slope, direction):
    summary, _ = summarize(price_records([100] * 5 + tail))
    ma5 = summary["ma"]["ma5"]
    assert ma5["turning_signal"] == signal
    assert ma5["direction"] == direction
    assert ma5["slope_abs"] == slope


@pytest.mark.parametrize("count", [3, 5, 6, 8])
def test_moving_average_sample_requirements(count):
    summary, _ = summarize(price_records(range(100, 100 + count)))
    for key, ma in summary["ma"].items():
        period = int(key[2:])
        assert ma["value"] == (100 + count - 3 if count >= period else None)
        assert ma["price_vs_ma"] == ("above" if count >= period else "insufficient_sample")
        assert ma["slope_abs"] == (1 if count > period else None)
        assert ma["direction"] == ("rising" if count > period else "insufficient_sample")
        assert ma["turning_signal"] == ("continuing_up" if count >= period + 2 else "insufficient_sample")


@pytest.mark.parametrize("count", [4, 14])
def test_technical_indicators_with_short_samples(count):
    records = price_records([100] * count)
    for index, record in enumerate(records, 1):
        record["volume"] = index
    summary, _ = summarize(records)

    assert summary["macd"] == {"dif": None, "dea": None, "hist": None, "signal": "insufficient_sample"}
    assert summary["rsi14"] == {"value": None, "status": "insufficient_sample"}
    assert summary["boll20"] == {
        "upper": None, "mid": None, "lower": None, "bandwidth_pct": None,
        "price_position": "insufficient_sample",
    }
    assert summary["volume"] == {
        "latest_volume": count, "ma5_volume": count - 2 if count >= 5 else None,
        "ma20_volume": None, "vol_ratio_vs_ma20": None, "vol_ratio_5_vs_20": None,
    }


@pytest.mark.parametrize(("closes", "dif", "dea", "hist", "signal"), [
    ([100] * 38 + [99, 110], 0.7361, 0.1345, 1.2033, "golden_cross"),
    ([100] * 38 + [101, 90], -0.7361, -0.1345, -1.2033, "death_cross"),
    ([100] * 38 + [99, 110, 110], 1.3670, 0.3810, 1.9720, "bullish"),
    ([100] * 38 + [101, 90, 90], -1.3670, -0.3810, -1.9720, "bearish"),
    ([115] + [100] * 37 + [99, 110], 0.5513, -0.1177, 1.3380, "bullish"),
    ([100.1] * 40, 0, 0, 0, "neutral"),
])
def test_macd_ema_values_and_signals(closes, dif, dea, hist, signal):
    summary, _ = summarize(price_records(closes))
    assert summary["macd"] == {"dif": dif, "dea": dea, "hist": hist, "signal": signal}


@pytest.mark.parametrize(("count", "signal"), [(34, "insufficient_sample"), (35, "golden_cross")])
def test_macd_requires_35_valid_closes_and_detects_cross_from_equality(count, signal):
    summary, _ = summarize(price_records([100] * (count - 1) + [None, "NaN", "110"]))
    assert summary["macd"]["signal"] == signal


@pytest.mark.parametrize(("closes", "value", "status"), [
    (range(100, 140), 100.0, "overbought"),
    (range(140, 100, -1), 0.0, "oversold"),
    ([100.1] * 40, 50.0, "neutral"),
    ([100, 101] * 20 + [117], 78.55, "overbought"),
    ([101, 100] * 20 + [84], 21.45, "oversold"),
    ([100, 101] * 20 + [108], 68.89, "neutral"),
    ([100, 107] + [104] * 13, 70.0, "neutral"),
    ([100, 103] + [96] * 13, 30.0, "neutral"),
])
def test_rsi14_wilder_smoothing_and_thresholds(closes, value, status):
    summary, _ = summarize(price_records(closes))
    assert summary["rsi14"] == {"value": value, "status": status}


@pytest.mark.parametrize(("closes", "upper", "mid", "lower", "bandwidth", "position"), [
    ([100] * 19 + [120], 109.7178, 101, 92.2822, 17.2630, "above_upper"),
    ([100] * 19 + [80], 107.7178, 99, 90.2822, 17.6117, "below_lower"),
    ([100, 101] * 10, 101.5, 100.5, 99.5, 1.9900, "upper_half"),
    ([101, 100] * 10, 101.5, 100.5, 99.5, 1.9900, "lower_half"),
    ([100.1] * 20, 100.1, 100.1, 100.1, 0, "at_mid"),
    ([-1, 1] * 10, 2, 0, -2, None, "upper_half"),
])
def test_boll20_uses_latest_20_valid_closes_and_population_deviation(closes, upper, mid, lower, bandwidth, position):
    summary, _ = summarize(price_records([500] * 20 + closes[:-1] + ["Infinity", closes[-1], None]))
    assert summary["boll20"] == {
        "upper": upper, "mid": mid, "lower": lower,
        "bandwidth_pct": bandwidth, "price_position": position,
    }


def test_volume_ratios_use_latest_positive_samples_and_round_to_four_places():
    volumes = [*range(1, 40), 0, "NaN", "40.123456", -1, None, "Infinity", True]
    records = price_records([100] * len(volumes))
    for record, volume in zip(records, volumes, strict=True):
        record["volume"] = volume
    summary, _ = summarize(records)

    assert summary["volume"] == {
        "latest_volume": 40.123456, "ma5_volume": pytest.approx(38.0246912),
        "ma20_volume": pytest.approx(30.5061728), "vol_ratio_vs_ma20": 1.3153, "vol_ratio_5_vs_20": 1.2465,
    }


def test_indicator_history_keeps_single_session_window_statistics():
    history = price_records(range(100, 165))
    for index, record in enumerate(history, 1):
        record["volume"] = index
    window = history[-1:]
    expected, _ = summarize(window)
    history_summary, _ = summarize(history)
    for field in ("ma", "macd", "rsi14", "boll20", "volume"):
        assert expected[field] != history_summary[field]
        expected[field] = history_summary[field]

    assert summarize(window, indicator_records=history) == (expected, [])


@pytest.mark.parametrize("invalid_history", ["empty", "duplicate", "latest_date", "adjust", "mixed"])
def test_invalid_indicator_history_uses_requested_window(invalid_history):
    history = price_records(range(100, 165))
    window = history[-59:]
    if invalid_history == "empty":
        history = []
    elif invalid_history == "duplicate":
        history = [history[0], *history]
    elif invalid_history == "latest_date":
        history = history[:-1]
    elif invalid_history == "adjust":
        history = [{**row, "adjust": "hfq"} for row in history]
    else:
        history[0]["adjust"] = "hfq"

    expected, _ = summarize(window)
    summary, warnings = summarize(window, indicator_records=history)
    assert summary == expected
    if invalid_history == "duplicate":
        warning, = warnings
        assert "duplicate trade_date" in warning and history[0]["trade_date"] in warning
    else:
        assert warnings == []


def test_get_prices_technicals_use_pit_history_before_detail_limit(tmp_path):
    records = price_records([200, *range(100, 140), 500])
    for index, record in enumerate(records, 1):
        record["volume"] = index
    filtered = records[1:-1]
    expected, _ = summarize(filtered)
    history_summary, _ = summarize(records[:-1])
    for field in ("ma", "macd", "rsi14", "boll20", "volume"):
        expected[field] = history_summary[field]

    class PriceProvider(StubProvider):
        async def get_prices(self, request):
            return ProviderResponse(raw_response=None, records=list(reversed(records)))

    proxy = Proxy(PriceProvider(), JsonCache(tmp_path / "cache"), TraceLogger(tmp_path / "trace.jsonl"), "test", {})
    request = ToolRequest(
        symbol="600519.SH", as_of=filtered[-1]["trade_date"], start_date=filtered[0]["trade_date"], limit=3,
    )
    response = asyncio.run(proxy.call("get_prices", request))

    assert response.status == "ok"
    assert response.records == filtered[-3:]
    assert response.summary == {**expected, "returned_records": 3}


def test_missing_or_invalid_prices_use_only_finite_samples_and_fallback_extrema():
    records = price_records([10, None, "NaN", 11, 12, "Infinity", 13])
    records[0].update(high=15, adjust="hfq")
    records[2]["low"] = 7
    summary, _ = summarize(records)

    assert summary["adjust"] == "mixed"
    assert summary["latest_close"] == 13
    assert summary["prev_close"] is None and summary["daily_change_pct"] is None
    assert summary["period_change_pct"] == 30
    assert summary["period_high"] == 15 and summary["period_low"] == 7
    assert summary["ma"]["ma5"]["value"] is None
    assert records[2]["close"] == "NaN" and records[5]["close"] == "Infinity"

    fallback, _ = summarize(price_records([0, 5]))
    assert fallback["period_high"] == 5 and fallback["period_low"] == 0
    assert fallback["daily_change"] == 5
    assert fallback["daily_change_pct"] is None and fallback["period_change_pct"] is None


def test_floating_point_overflow_does_not_escape_into_the_summary():
    summary, _ = summarize(price_records([-1e308] * 5 + [1e308]))
    assert summary["daily_change"] is None
    assert summary["daily_change_pct"] is None and summary["period_change_pct"] is None
    assert summary["ma"]["ma5"]["value"] == -6e307
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("closes", [[], [100, 101], range(100, 140)])
def test_upstream_conflict_with_no_duplicate_dates_withholds_conclusions(closes):
    summary, warnings = summarize(price_records(closes), status="conflict", as_of="2025-02-10")
    assert summary == {
        "requested_end_date": "2025-02-10", "total_records": len(closes),
        "conflict_detected": True, "conflict_dates": [],
    }
    assert len(warnings) == 1 and "conflict status" in warnings[0] and "withheld" in warnings[0]


def test_duplicate_price_dates_withhold_all_technical_indicators():
    records = price_records(range(100, 140))
    duplicate = {**records[-1], "close": 90}
    summary, warnings = summarize([*records, duplicate])

    assert summary == {
        "requested_end_date": duplicate["trade_date"], "total_records": 41,
        "conflict_detected": True, "conflict_dates": [duplicate["trade_date"]],
    }
    assert len(warnings) == 1 and "conflicting records" in warnings[0] and "withheld" in warnings[0]


@pytest.mark.parametrize("status", ["ok", "empty", "timeout", "error", "unavailable"])
def test_empty_window_produces_no_summary(status):
    assert summarize([], status=status, as_of="2025-05-16") == (None, [])


def check_financials(records, status="ok"):
    request = ToolRequest(symbol="600519.SH", as_of="2025-05-20")
    return enrich_financials(request, status, records)


@pytest.mark.parametrize("financials", [
    {"TOTAL_OPERATE_INCOME": 100, "PARENT_NETPROFIT": 20, "DEDUCT_PARENT_NETPROFIT": 15,
     "ROE_WAA": 200, "ROA": -100, "GROSSPROFIT_MARGIN": -100, "XSJLL": -500, "ZCFZL": 200},
    {"营业总收入": "0", "归属于母公司所有者的净利润": "20", "扣除非经常性损益后的净利润": 15,
     "加权净资产收益率": "-200%", "总资产净利率": "100%", "销售毛利率": "100%",
     "销售净利率": "100%", "资产负债率": "0%"},
])
def test_financials_accepts_akshare_and_eastmoney_records_at_valid_bounds(financials):
    source = {**financials, "REPORT_DATE": "2025-03-31", "statement": "income",
              "period_type": "cumulative", "details": {"currency": "CNY"}}
    original = deepcopy(source)
    (record,), summary, warnings = check_financials([source])

    assert record is not source and record["details"] is source["details"]
    assert source == original
    assert record == {**source, "quality_flags": {
        "skipped": False, "is_loss_making": False, "is_estimated": False, "estimate_signals": [], "anomalies": [],
    }}
    assert summary == {
        "total_records": 1, "returned_records": 1, "conflict_detected": False,
        "report_dates": ["2025-03-31"], "statements": ["income"],
        "period_type_counts": {"single_quarter": 0, "cumulative": 1, "unknown": 0},
        "withheld_count": 0, "anomaly_record_count": 0, "anomaly_count": 0,
        "estimated_record_count": 0, "loss_making_record_count": 0,
    }
    assert warnings == []


@pytest.mark.parametrize(("metric", "field", "raw", "rule"), [
    ("revenue", "营业收入", -10, "revenue_negative"),
    ("roe", "ROE", 350, "roe_out_of_range"),
    ("roe", "roe", "-201%", "roe_out_of_range"),
    ("roa", "总资产收益率", "-101％", "roa_out_of_range"),
    ("roa", "roa", 101, "roa_out_of_range"),
    ("gross_margin", "毛利率", " 120% ", "gross_margin_out_of_range"),
    ("gross_margin", "XSMLL", -101, "gross_margin_out_of_range"),
    ("net_margin", "净利率", "-501%", "net_margin_out_of_range"),
    ("net_margin", "NET_PROFIT_MARGIN", 101, "net_margin_out_of_range"),
    ("debt_ratio", "DEBT_ASSET_RATIO", -5, "debt_ratio_out_of_range"),
    ("debt_ratio", "debt_ratio", 250, "debt_ratio_out_of_range"),
])
def test_financial_anomalies_keep_original_value(metric, field, raw, rule):
    source = {"report_date": "2025-03-31", field: raw}
    (record,), summary, (warning,) = check_financials([source])

    assert source == {"report_date": "2025-03-31", field: raw}
    assert record[field] == raw
    assert record["quality_flags"]["anomalies"] == [{"metric": metric, "field": field, "value": raw, "rule": rule}]
    assert all(part in warning for part in ("record[0]", "2025-03-31", field, repr(raw), rule, "Original value retained"))
    assert summary["anomaly_record_count"] == summary["anomaly_count"] == 1


@pytest.mark.parametrize(("field", "raw"), [
    ("PARENT_NETPROFIT", -10), ("NETPROFIT", 0), ("归母净利润", "0"),
    ("DEDUCT_PARENT_NETPROFIT", -5), ("扣非归母净利润", "0"), ("deducted_net_profit", "-1"),
])
def test_nonpositive_profits_flag_loss_without_anomaly(field, raw):
    (record,), summary, warnings = check_financials([{field: raw}])
    assert record[field] == raw
    assert record["quality_flags"]["is_loss_making"] is True
    assert record["quality_flags"]["anomalies"] == []
    assert summary["loss_making_record_count"] == 1
    assert summary["anomaly_count"] == 0 and warnings == []


def test_financial_checks_ignore_non_numeric_values_and_estimate_metadata():
    source = {
        "PARENT_NETPROFIT": False, "deducted_net_profit": True,
        "ROE": "Infinity%", "ROA": "NaN", "debt_ratio": "250%%", "revenue": {"value": -10},
        "SYMBOL": "estimated", "SECUCODE": "forecast", "公告日期": "预告", "UPDATE_DATE": "preliminary",
        "quality_flags": "estimated", "is_estimated": "true", "source": "underestimated statistic",
    }
    (record,), summary, warnings = check_financials([source])
    assert record["quality_flags"] == {
        "skipped": False, "is_loss_making": False, "is_estimated": False, "estimate_signals": [], "anomalies": [],
    }
    assert record["PARENT_NETPROFIT"] is False and record["debt_ratio"] == "250%%"
    assert source["quality_flags"] == "estimated"
    assert summary["anomaly_count"] == summary["estimated_record_count"] == summary["loss_making_record_count"] == 0
    assert warnings == []


@pytest.mark.parametrize(("field", "value", "marker"), [
    ("revenue", "100（估算值）", "估算"), ("source", "业绩快报", "业绩快报"),
    ("公告类型", "业绩预告", "业绩预告"), ("附注", "机构预测", "预测"),
    ("报告类型", "预告", "预告"), ("说明", "快报", "快报"),
    ("note", "120 ESTIMATED", "estimated"), ("report_type", "FY25_Estimate", "estimate"),
    ("source", "Forecast", "forecast"), ("statement", "Preliminary income", "preliminary"),
    ("is_estimated", True, True),
])
def test_estimated_financials_record_the_field_and_marker(field, value, marker):
    (record,), summary, (warning,) = check_financials([{field: value}])
    assert record[field] == value
    assert record["quality_flags"]["is_estimated"] is True
    assert record["quality_flags"]["estimate_signals"] == [{"field": field, "marker": marker}]
    assert summary["estimated_record_count"] == 1
    assert "record[0]" in warning and f"{field}={marker}" in warning


def test_withheld_records_only_copy_safe_metadata_and_skip_checks():
    source = {
        "values_withheld": True, "REPORT_DATE": "2025-03-31", "statement": "income", "period_type": "cumulative",
        "ROE": 9876543, "net_profit": -1234567, "note": "estimated", "is_estimated": True,
        "quality_flags": {"anomalies": [{"value": 9876543}]},
    }
    original = deepcopy(source)
    (record,), summary, warnings = check_financials([source])

    assert source == original
    assert record == {
        "values_withheld": True, "REPORT_DATE": "2025-03-31", "statement": "income", "period_type": "cumulative",
        "quality_flags": {"skipped": True, "reason": "values_withheld", "is_loss_making": False,
                          "is_estimated": False, "estimate_signals": [], "anomalies": []},
    }
    assert summary["withheld_count"] == 1
    assert summary["anomaly_count"] == summary["estimated_record_count"] == summary["loss_making_record_count"] == 0
    assert warnings == []


def test_financial_conflict_preserves_all_records_and_counts_each_value():
    source = [
        {"report_date": "2024-09-30", "statement": "income", "period_type": "single_quarter", "revenue": 100},
        {"REPORT_DATE": "2024-09-30", "statement": "income", "period_type": "single_quarter", "revenue": -10,
         "营业收入": 110, "ROE": 350},
        {"REPORT_DATE": "2024-12-31", "报表类型": "资产负债表", "period_type": "cumulative", "ZCFZL": "70%"},
        {"REPORT_DATE": " ", "report_date": "", "statement": None, "period_type": "other"},
    ]
    records, summary, warnings = check_financials(source, status="conflict")

    assert [{key: value for key, value in row.items() if key != "quality_flags"} for row in records] == source
    assert summary == {
        "total_records": 4, "returned_records": 4, "conflict_detected": True,
        "report_dates": ["2024-12-31", "2024-09-30"], "statements": ["income", "资产负债表"],
        "period_type_counts": {"single_quarter": 2, "cumulative": 1, "unknown": 1},
        "withheld_count": 0, "anomaly_record_count": 1, "anomaly_count": 2,
        "estimated_record_count": 0, "loss_making_record_count": 0,
    }
    assert len(warnings) == 2


@pytest.mark.parametrize(("status", "records"), [
    ("ok", []), ("conflict", []), ("empty", [{"ROE": 350}]), ("timeout", [{"ROE": 350}]),
    ("error", [{"ROE": 350}]), ("unavailable", [{"ROE": 350}]),
])
def test_financial_checks_skip_empty_or_ineligible_responses(status, records):
    returned, summary, warnings = check_financials(records, status=status)
    assert returned is records and summary is None and warnings == []


def test_financial_compaction_preserves_metadata_core_items_and_quality_evidence():
    source = {
        "symbol": "600519.SH", "REPORT_DATE": "2025-03-31", "report_date": "2025-03-31",
        "statement": "income", "NOTICE_DATE": "2025-04-30", "UPDATE_DATE": None,
        "period_type": "cumulative", "update_status": "missing", "values_withheld": False,
        "CURRENCY": "CNY", "SECURITY_NAME_ABBR": "贵州茅台", "REPORT_DATE_NAME": "2025一季报",
        "TOTAL_OPERATE_INCOME": 1024, "TOTAL_OPERATE_INCOME_YOY": "20.5",
        "OPERATE_COST": 215, "RESEARCH_EXPENSE": 30, "OPERATE_PROFIT": 694, "BASIC_EPS": "3.05",
        "扣非归母净利润": "-98", "ROA": " 101% ", "资产负债率": "23%",
        "EARNINGS_NOTE": "  业绩快报数据  ", "is_estimated": True,
        "EXTRA_NULL": None, "EXTRA_EMPTY": "", **{f"LONG_TAIL_{i}": i for i in range(110)},
    }
    original = deepcopy(source)
    enriched, summary, _ = check_financials([source])

    (record,), (warning,) = compact_financials(enriched)

    assert source == original
    assert len(enriched[0]) == len(source) + 1
    assert record == {
        **{field: value for field, value in source.items() if not field.startswith(("LONG_TAIL_", "EXTRA_"))},
        "quality_flags": {
            "skipped": False, "is_loss_making": True, "is_estimated": True,
            "anomalies": [{"metric": "roa", "field": "ROA", "value": " 101% ", "rule": "roa_out_of_range"}],
            "estimate_signals": [
                {"field": "is_estimated", "marker": True}, {"field": "EARNINGS_NOTE", "marker": "业绩快报"},
            ],
        },
    }
    assert summary["anomaly_count"] == summary["estimated_record_count"] == summary["loss_making_record_count"] == 1
    assert "empty fields" in warning and "non-core" in warning and "raw_response" in warning


@pytest.mark.parametrize("fields", [
    (
        "INTEREST_NI", "INTEREST_INCOME", "INTEREST_EXPENSE", "FEE_COMMISSION_NI", "FEE_COMMISSION_INCOME",
        "INVEST_INCOME", "FAIRVALUE_CHANGE_INCOME", "CREDIT_IMPAIRMENT_INCOME", "ASSET_IMPAIRMENT_INCOME",
        "LOAN_ADVANCE", "ACCEPT_DEPOSIT", "CASH_DEPOSIT_PBC", "CENTRAL_BANK_FUNDS", "FIN_INVEST",
        "CREDITOR_INVEST", "OTHER_CREDITOR_INVEST", "EARNED_PREMIUM", "PREMIUM_INCOME", "NET_CAPITAL",
        "NIM", "NPL_RATIO", "CAPITAL_ADEQUACY_RATIO", "CORE_TIER1_CAR", "PROVISION_COVERAGE_RATIO",
    ),
    (
        "利息净收入", "利息收入", "利息支出", "手续费及佣金净收入", "手续费及佣金收入", "投资收益",
        "公允价值变动收益", "信用减值损失", "资产减值损失", "发放贷款和垫款", "吸收存款", "存放中央银行款项",
        "现金及存放中央银行款项", "向中央银行借款", "金融投资", "债权投资", "其他债权投资",
        "已赚保费", "保险业务收入", "净资本", "净息差", "不良贷款率", "资本充足率", "核心一级资本充足率", "拨备覆盖率",
    ),
], ids=["akshare_codes", "chinese_names"])
def test_wide_bank_financials_keep_core_items_and_yoy(fields):
    core_fields = {field: index for index, field in enumerate(fields, start=1)}
    yoy_fields = {f"{field}_YOY": value / 10 for field, value in core_fields.items()}
    expected = {"symbol": "601398.SH", "REPORT_DATE": "2025-03-31", **core_fields, **yoy_fields}
    source = {**expected, "NON_CORE": 100, "NON_CORE_YOY": 10}

    assert len(source) > 35
    records, warnings = compact_financials([source])

    assert records == [expected]
    assert len(warnings) == 1 and "non-core" in warnings[0]


def test_financial_compaction_removes_only_empty_cells_from_sparse_or_compact_records():
    # The upstream record has exactly 35 fields before adding proxy metadata.
    source = {
        "CURRENCY": "",
        "custom_zero": 0, "custom_false": False, "details": {"units": "CNY"},
        **{f"custom_{i}": i for i in range(31)},
    }
    sparse = {**source, **{f"null_{i}": None for i in range(100)}, "empty": ""}
    proxy_metadata = {"period_type": "cumulative", "UPDATE_DATE": None, "update_status": "missing",
                      "values_withheld": False}
    enriched, _, _ = check_financials([{**row, **proxy_metadata} for row in (sparse, source)])

    records, warnings = compact_financials(enriched)

    assert len(source) == 35
    assert records[0] == records[1] == {**source, **proxy_metadata, "quality_flags": enriched[0]["quality_flags"]}
    assert len(warnings) == 1
    assert compact_financials(enriched[1:]) == (records[1:], [])


@pytest.mark.parametrize(("query", "max_chars"), [(None, 360), ("股东大会", 700)])
def test_publication_html_is_cleaned_and_compacted_without_changing_metadata(query, max_chars):
    request = ToolRequest(symbol="600519.SH", as_of="2025-05-20", query=query)
    metadata = {
        "published_at": "2025-05-20T09:00:00+08:00",
        "title": "关于召开2024年年度股东大会的通知",
        "url": "https://example.com/notice?id=123&tab=detail",
        "source": "上海证券交易所",
        "event_id": "notice-123",
    }
    table = (
        '<table class="notice"><tr><th>议案</th><th>表决结果</th></tr>'
        '<tr><td>年度报告&nbsp;</td><td>审议<strong>通过</strong></td></tr></table>'
    )
    paragraph = "本次股东大会将审议2024年年度报告及利润分配预案，每10股派发现金红利23.50元。"
    records = [{
        **metadata,
        "summary": f"<div>{table}<p>日期&#58; 5月20日 &amp; 5月21日</p><br/>{paragraph * 25}</div>",
        "content": f"<div>{paragraph * 25}</div>",
        "snippet": "<p>至少提前&nbsp;15天<br>通知股东</p>",
    }]
    original = deepcopy(records)

    (cleaned,), (warning,) = enrich_publications(request, records)

    assert cleaned["summary"].startswith("议案 表决结果 年度报告 审议通过 日期: 5月20日 & 5月21日 本次股东大会")
    assert all(len(cleaned[key]) == max_chars and cleaned[key].endswith("…") for key in ("summary", "content"))
    assert cleaned["snippet"] == "至少提前 15天 通知股东"
    assert {key: cleaned[key] for key in metadata} == metadata
    assert str(max_chars) in warning and "compacted" in warning
    assert records == original


def test_short_publication_text_is_cleaned_without_compaction_warning():
    request = ToolRequest(symbol="600519.SH", as_of="2025-05-20")
    records = [{
        "summary": "<div>增长率 &lt; 5%\n\t<span>符合预期</span><!-- comment --><style>p{color:red}</style></div>",
        "content": None,
        "snippet": "  收入\n增加  ",
    }]

    assert enrich_publications(request, records) == ([
        {"summary": "增长率 < 5% 符合预期", "content": None, "snippet": "收入 增加"},
    ], [])


@pytest.mark.parametrize("header", [
    "证券代码：600519 证券简称：贵州茅台 公告编号：临 2026-023",
    "\ufeff\u3000证券 代码 : sh.600519｜证券 简称 : 贵州茅台｜公告 编号 : 临２０２６－０２３号",
    "证券代码600519.SH\n简称贵州茅台\n编号临〔2026〕023号",
    "<table><tr><td>股票代码&#58;</td><td>600519</td><td>股票简称：</td><td>*ST&nbsp;样例</td>"
    "<td>公告编号</td><td>2026年第023号</td></tr></table>",
])
def test_publication_removes_only_leading_security_header(header):
    request = ToolRequest(symbol="600519.SH", as_of="2026-05-20")
    body = "交易标的证券代码：000001，成交金额12,345.67万元。此前公告编号：2026-001。"

    assert enrich_publications(request, [{"content": f"{header}\n{body}"}]) == ([{"content": body}], [])
    assert enrich_publications(request, [{"content": body}]) == ([{"content": body}], [])


@pytest.mark.parametrize("guarantee", [
    "本公司及董事会全体成员保证公告内容不存在虚假记载、误导性陈述或者重大遗漏，"
    "并对其内容的真实性、准确性和完整性承担法律责任。",
    "本公司董事会及全体董事保证本公告内容不存在任何虚假记载、误导性陈述或者重大遗漏，"
    "并对其内容的真实性、准确性和完整性承担个别及连带法律责任。",
    "本公司及监事会全体成员保证本公告内容不存在虚假记载、误导性陈述或重大遗漏，"
    "并承担个别和连带的法律责任。",
    "本公司及董事会全体成员保证信息披露的内容真实、准确、完整，没有虚假记载、误导性陈述或重大遗漏",
    "公司董事会及全体董事保证公告内容的真实、准确和完整，并对公告中的虚假记载承担法律责任。",
    "本公司保证本公告内容不存在虚假记载、误导性陈述或者重大遗漏。",
])
def test_publication_removes_disclosure_guarantee_and_keeps_business_facts(guarantee):
    request = ToolRequest(symbol="600519.SH", as_of="2026-05-20")
    body = "2026年5月20日审议通过。<p>每10股派发23.50元，合计2,951,960,884.75元，增长12.5%。</p>"
    followup = "公司董事会及全体董事保证2026年投入1,200.50万元用于建设。"
    records = [{
        "summary": f"<h2>利润分配公告</h2><p>{guarantee}</p>{body}<p>{followup}</p>",
        "content": f"{guarantee}\n{followup}",
    }]

    assert enrich_publications(request, records) == ([{
        "summary": "利润分配公告 2026年5月20日审议通过。 每10股派发23.50元，合计2,951,960,884.75元，增长12.5%。 "
        + followup,
        "content": followup,
    }], [])


def test_publication_removes_inline_boilerplate_but_preserves_quoted_disclosure():
    request = ToolRequest(symbol="600519.SH", as_of="2026-05-20")
    guarantee = "本公司董事会及全体董事保证本公告内容不存在任何虚假记载、误导性陈述或重大遗漏。"
    quote = f"监管问询引用了原公告声明“{guarantee}”并要求公司在10个工作日内回复。"
    records = [{"content": f"回复问询公告 {guarantee} {quote}"}]

    assert enrich_publications(request, records) == ([{"content": f"回复问询公告 {quote}"}], [])


@pytest.mark.parametrize("query", [None, "股东大会"])
def test_publication_can_keep_full_cleaned_text(query):
    request = ToolRequest(symbol="600519.SH", as_of="2026-05-20", query=query)
    body = "2026年股东大会审议第1项议案，现金分红23.50元。" * 250 + "最后一项议案获128,560票通过。"
    records = [{
        "content": "证券代码：600519 证券简称：贵州茅台 公告编号：临 2026-023\n"
        "本公司及董事会全体成员保证公告内容不存在虚假记载、误导性陈述或者重大遗漏。"
        f"<p>{body}</p>",
    }]

    assert len(body) > 5_000
    assert enrich_publications(request, records, truncate_text=False) == ([{"content": body}], [])
