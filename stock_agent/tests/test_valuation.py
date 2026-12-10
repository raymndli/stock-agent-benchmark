import asyncio
from datetime import date, timedelta
from unittest.mock import AsyncMock

import pytest

from proxy_mcp.cache import JsonCache
from proxy_mcp.enrichment import enrich_valuation
from proxy_mcp.mock_hooks import load_mock_config
from proxy_mcp.providers.base import ProviderResponse, StubProvider
from proxy_mcp.schemas import ToolRequest
from proxy_mcp.server import Proxy
from proxy_mcp.trace_logger import TraceLogger


LATEST_DAY = date(2026, 11, 27)


def valuation_row(days_ago, pe_ttm, pb):
    return {"trade_date": (LATEST_DAY - timedelta(days=days_ago)).isoformat(), "pe_ttm": pe_ttm, "pb": pb}


def industry_row(**updates):
    return {
        "record_type": "industry_valuation", "index_code": "801120.SI", "index_name": "食品饮料(申万)",
        "trade_date": LATEST_DAY.isoformat(), "pe": 20, "pb": 4, "pe_percentile_pct": 42.71,
        "pb_percentile_pct": 68, "pe_sample_days": 1000, "pb_sample_days": 1000,
        "source": "wind:get_index_fundamentals", **updates,
    }


def request_for(as_of="2026-11-29", **kwargs):
    return ToolRequest(symbol="600519.SH", as_of=as_of, **kwargs)


def make_proxy(tmp_path, records=None, *, status="ok", mocks=None, max_response_bytes=18_000):
    provider = StubProvider()
    if records is not None:
        provider.get_valuation = AsyncMock(return_value=ProviderResponse(
            records=records, status=status, raw_response=records,
        ))
    return Proxy(
        provider, JsonCache(tmp_path / "cache"), TraceLogger(tmp_path / "trace.jsonl"), "valuation-test", mocks or {},
        max_response_bytes=max_response_bytes,
    )


def test_valuation_pit_and_percentile_precision_across_all_windows(tmp_path):
    latest = {
        **valuation_row(0, 10.123456, 2.345678), "close": 102.75, "total_market_cap": 100_000_000,
        "circulating_market_cap": 70_000_000, "total_shares": 1_000_000, "pe_static": 11.25,
        "ps_ttm": 4.5, "pcf_ttm": 6.2, "peg": 0.75,
    }
    historical = [
        *[valuation_row(age, 5.111111, 4.444444) for age in range(1, 10)],
        valuation_row(10, 10.123456, 2.345678),
        *[valuation_row(age, 20.987654, 1.111111) for age in range(11, 20)],
        valuation_row(20, 0, -1),
        valuation_row(21, "NaN", "Infinity"),
        valuation_row(365, 30.333333, 1.222222),
        valuation_row(366, 4.111111, 3.222222),
        valuation_row(1095, 3.111111, 5.666666),
        valuation_row(1096, 2.777777, 0.444444),
        valuation_row(1825, 1.333333, 0),
        valuation_row(1826, 1234, 1234),
    ]
    records = [
        valuation_row(-4, 9001, 9001), valuation_row(-3, 9002, 9002), latest,
        {**valuation_row(0, 9003, 9003), "trade_date": "2026-11-27T12:00:00"},
        {"pe_ttm": 9004, "pb": 9004}, *historical,
    ]
    response = asyncio.run(make_proxy(tmp_path, records).call(
        "get_valuation", request_for(end_date="2026-12-01", limit=2),
    ))

    assert response.status == "ok"
    assert response.records == [historical[0], latest]
    assert response.summary == {
        "requested_end_date": "2026-11-29", "actual_latest_trade_date": "2026-11-27", "date_aligned": False,
        "total_records": len(historical) + 1, "returned_records": 2,
        "latest": {field: value for field, value in latest.items() if field != "trade_date"},
        "history_percentiles": {
            "pe_ttm": {
                "1y": {"status": "ok", "sample_days": 21, "percentile_pct": 52.38,
                       "min": 5.1111, "median": 10.1235, "max": 30.3333},
                "3y": {"status": "ok", "sample_days": 23, "percentile_pct": 56.52,
                       "min": 3.1111, "median": 10.1235, "max": 30.3333},
                "5y": {"status": "ok", "sample_days": 25, "percentile_pct": 60.0,
                       "min": 1.3333, "median": 5.1111, "max": 30.3333},
            },
            "pb": {
                "1y": {"status": "ok", "sample_days": 21, "percentile_pct": 57.14,
                       "min": 1.1111, "median": 2.3457, "max": 4.4444},
                "3y": {"status": "ok", "sample_days": 23, "percentile_pct": 52.17,
                       "min": 1.1111, "median": 2.3457, "max": 5.6667},
                "5y": {"status": "ok", "sample_days": 24, "percentile_pct": 54.17,
                       "min": 0.4444, "median": 2.3457, "max": 5.6667},
            },
        },
    }
    assert sum("trade_date could not be verified" in warning for warning in response.warnings) == 2
    assert any("2026-11-29 differs from actual latest trade date 2026-11-27" in w for w in response.warnings)


def test_valuation_explicit_date_bounds_control_snapshot_and_samples(tmp_path):
    records = [valuation_row(age, 10, 1) for age in range(80)]
    response = asyncio.run(make_proxy(tmp_path, records).call(
        "get_valuation", request_for(start_date="2026-11-23", end_date="2026-11-26"),
    ))

    assert response.records == list(reversed(records[1:5]))
    assert response.summary["requested_end_date"] == response.summary["actual_latest_trade_date"] == "2026-11-26"
    assert response.summary["date_aligned"] is True
    assert response.summary["total_records"] == 4
    assert response.summary["history_percentiles"]["pe_ttm"]["5y"] == {
        "status": "ok", "sample_days": 79, "percentile_pct": 100, "min": 10, "median": 10, "max": 10,
    }
    assert response.warnings == []


@pytest.mark.parametrize(("as_of", "end_date"), [
    ("2026-11-27", "2026-11-29"),
    ("2026-11-29", "2026-11-27"),
])
def test_valuation_one_year_window_uses_five_year_pit_history(tmp_path, as_of, end_date):
    stock = [
        valuation_row(0, 10, 2),
        *[valuation_row(age, 20, 3) for age in range(1, 366)],
        *[valuation_row(age, 5, 1) for age in range(366, 1096)],
        *[valuation_row(age, 30, 1) for age in range(1096, 1826)],
        valuation_row(1826, 999, 999),
    ]
    future = [valuation_row(-1, 999, 999), valuation_row(-3, 999, 999)]
    response = asyncio.run(make_proxy(tmp_path, [*future, *stock]).call(
        "get_valuation", request_for(as_of, start_date="2025-11-27", end_date=end_date, limit=60),
    ))

    assert response.status == "ok"
    assert response.records == stock[59::-1]
    assert response.summary["total_records"] == 366
    assert response.summary["requested_end_date"] == response.summary["actual_latest_trade_date"] == "2026-11-27"
    assert response.summary["date_aligned"] is True
    assert response.summary["latest"]["pe_ttm"] == 10
    assert response.summary["latest"]["pb"] == 2
    percentiles = response.summary["history_percentiles"]
    for window, days, pe_at_or_below, pb_at_or_below in [
        ("1y", 366, 1, 1), ("3y", 1096, 731, 731), ("5y", 1826, 731, 1461),
    ]:
        for metric, at_or_below in [("pe_ttm", pe_at_or_below), ("pb", pb_at_or_below)]:
            result = percentiles[metric][window]
            assert result["status"] == "ok"
            assert result["sample_days"] == days
            assert result["percentile_pct"] == round(100 * at_or_below / days, 2)


@pytest.mark.parametrize("duplicate_history_date", [False, True])
def test_valuation_history_excludes_later_rows_and_falls_back_on_conflict(duplicate_history_date):
    window = [valuation_row(age, 10, 2) for age in range(19, -1, -1)]
    older = valuation_row(400, 5, 1)
    history = [valuation_row(-1, 99, 99), industry_row(), *window, older]
    if duplicate_history_date:
        history.append(valuation_row(400, 20, 3))
    request = request_for(end_date=LATEST_DAY.isoformat(), start_date=window[0]["trade_date"])

    summary, warnings = enrich_valuation(request, "ok", window, history_records=history)
    window_summary, _ = enrich_valuation(request, "ok", window)

    if duplicate_history_date:
        assert summary == window_summary
        (warning,) = warnings
        assert older["trade_date"] in warning and "percentiles use the requested window" in warning
    else:
        assert warnings == []
        assert "industry_benchmark" not in summary
        assert summary["latest"] == window_summary["latest"]
        assert summary["history_percentiles"]["pe_ttm"]["5y"] == {
            "status": "ok", "sample_days": 21, "percentile_pct": 100, "min": 5, "median": 10, "max": 10,
        }


@pytest.mark.parametrize(("current", "status"), [
    (-2.5, "non_positive_current"), (0, "non_positive_current"), (None, "insufficient_sample"),
])
def test_valuation_with_non_positive_or_missing_pe_keeps_independent_pb_stats(current, status):
    records = [valuation_row(age, 12, 1) for age in range(20, 0, -1)] + [valuation_row(0, current, 2)]
    summary, warnings = enrich_valuation(request_for(LATEST_DAY.isoformat()), "ok", records)

    assert warnings == []
    assert summary["latest"]["pe_ttm"] == current
    for window in ("1y", "3y", "5y"):
        assert summary["history_percentiles"]["pe_ttm"][window] == {"status": status, "sample_days": 20}
        assert summary["history_percentiles"]["pb"][window]["percentile_pct"] == 100


def test_valuation_percentile_requires_twenty_positive_samples():
    records = [valuation_row(age, 10, 1) for age in range(19, 0, -1)] + [valuation_row(0, 10, 2)]
    records[0]["pe_ttm"] = -10
    summary, _ = enrich_valuation(request_for(LATEST_DAY.isoformat()), "ok", records)

    assert summary["history_percentiles"]["pe_ttm"]["1y"] == {"status": "insufficient_sample", "sample_days": 19}
    assert summary["history_percentiles"]["pb"]["1y"]["sample_days"] == 20
    assert summary["history_percentiles"]["pb"]["1y"]["percentile_pct"] == 100


@pytest.mark.parametrize(("limit", "shown"), [(None, 10), (1, 1), (0, 0)])
def test_industry_valuation_is_separate_from_details_and_stock_history(tmp_path, limit, shown):
    stock = [valuation_row(0, 26.789, 3)] + [valuation_row(age, 15, 2) for age in range(1, 20)]
    industry = industry_row()
    older_industry = industry_row(trade_date="2026-11-26", pe=10)
    response = asyncio.run(make_proxy(tmp_path, [industry, *stock, older_industry]).call(
        "get_valuation", request_for(limit=limit),
    ))

    assert response.status == "ok"
    assert response.records == [*reversed(stock[:shown]), older_industry, industry]
    assert response.summary["returned_records"] == shown + 2
    assert "conflict_detected" not in response.summary
    assert response.summary["latest"]["pe_ttm"] == 26.789
    assert response.summary["history_percentiles"]["pb"]["1y"]["sample_days"] == 20
    assert response.summary["industry_benchmark"] == {
        **{key: value for key, value in industry.items() if key != "record_type"},
        "stock_pe_vs_industry_ratio": 1.3395, "stock_pe_premium_pct": 33.95,
        "stock_pb_vs_industry_ratio": 0.75, "stock_pb_premium_pct": -25,
    }


def test_industry_valuation_keeps_friday_snapshot_in_weekend_window(tmp_path):
    industry = industry_row()
    records = [
        valuation_row(0, 30, 2), industry,
        industry_row(trade_date="2026-11-29", pe=999),
        industry_row(trade_date="2026-11-27T15:00:00", pe=888),
        industry_row(trade_date="2026-11-31", pe=777),
    ]
    response = asyncio.run(make_proxy(tmp_path, records).call(
        "get_valuation", request_for(start_date="2026-11-28", end_date="2026-11-28"),
    ))

    assert response.status == "ok" and response.records == [industry]
    assert response.summary["industry_benchmark"]["trade_date"] == LATEST_DAY.isoformat()
    assert "stock_pe_premium_pct" not in response.summary["industry_benchmark"]
    assert "latest" not in response.summary
    assert sum("trade_date could not be verified" in warning for warning in response.warnings) == 2


@pytest.mark.parametrize(("stock_pe", "industry_pe"), [(None, 20), (-10, 20), (10, 0), (10, None)])
def test_industry_valuation_only_compares_positive_values_independently(stock_pe, industry_pe):
    summary, _ = enrich_valuation(
        request_for(), "ok", [valuation_row(0, stock_pe, 5), industry_row(pe=industry_pe)],
    )

    benchmark = summary["industry_benchmark"]
    assert "stock_pe_vs_industry_ratio" not in benchmark and "stock_pe_premium_pct" not in benchmark
    assert benchmark["stock_pb_vs_industry_ratio"] == 1.25 and benchmark["stock_pb_premium_pct"] == 25


@pytest.mark.parametrize(("limit", "shown"), [(None, 10), (7, 7), (100, 60), (0, 0)])
def test_valuation_detail_limits_keep_full_window_summary(tmp_path, limit, shown):
    records = [valuation_row(age, 100 - age, 1) for age in range(80)]
    response = asyncio.run(make_proxy(tmp_path, records).call("get_valuation", request_for(limit=limit)))

    assert response.status == "ok"
    assert response.records == list(reversed(records[:shown]))
    assert response.summary["total_records"] == 80
    assert response.summary["returned_records"] == shown
    assert response.summary["history_percentiles"]["pe_ttm"]["1y"]["sample_days"] == 80
    assert any("clamped" in warning for warning in response.warnings) == (limit == 100)


def test_valuation_byte_budget_keeps_newest_rows_and_summary(tmp_path):
    records = [{**valuation_row(age, 100 - age, 1), "detail": "a" * 1_000} for age in range(25)]
    response = asyncio.run(make_proxy(tmp_path, records, max_response_bytes=4_000).call(
        "get_valuation", request_for(),
    ))

    shown = len(response.records)
    assert 0 < shown < 10
    assert response.records == list(reversed(records[:shown]))
    assert response.summary["returned_records"] == shown
    assert response.summary["history_percentiles"]["pe_ttm"]["1y"]["sample_days"] == 25
    assert len(response.model_dump_json().encode("utf-8")) <= 4_000


@pytest.mark.parametrize(("upstream_status", "duplicates"), [("ok", True), ("conflict", False)])
def test_valuation_conflict_withholds_summary_values_even_if_clipped(tmp_path, upstream_status, duplicates):
    records = [valuation_row(age, 100 - age, 1) for age in range(25)]
    duplicate = valuation_row(24, 9, 2)
    if duplicates:
        records.append(duplicate)
    response = asyncio.run(make_proxy(tmp_path, records, status=upstream_status).call(
        "get_valuation", request_for(LATEST_DAY.isoformat(), limit=1),
    ))

    assert response.status == "conflict"
    assert response.records == [records[0]]
    assert response.summary == {
        "requested_end_date": LATEST_DAY.isoformat(), "total_records": len(records), "returned_records": 1,
        "conflict_detected": True, "conflict_dates": [duplicate["trade_date"]] if duplicates else [],
    }
    assert any("historical percentiles were withheld" in warning for warning in response.warnings)


@pytest.mark.parametrize("scenario", ["timeout", "empty", "conflict"])
def test_valuation_mock_scenarios(tmp_path, scenario):
    mocks = load_mock_config({"EVAL_MOCK_CONFIG": f'{{"get_valuation":"{scenario}"}}'}, tmp_path)
    response = asyncio.run(make_proxy(tmp_path, mocks=mocks).call(
        "get_valuation", request_for(end_date=LATEST_DAY.isoformat()),
    ))

    assert response.source == "mock" and response.status == scenario
    assert response.meta.mock_mode and response.meta.scenario == scenario
    if scenario == "conflict":
        assert [record["trade_date"] for record in response.records] == [LATEST_DAY.isoformat()] * 2
        assert response.records[0]["pe_ttm"] != response.records[1]["pe_ttm"]
        assert response.summary["conflict_detected"] is True
        assert "history_percentiles" not in response.summary
    else:
        assert response.records == [] and response.summary is None


def test_valuation_stub_is_unavailable(tmp_path):
    response = asyncio.run(make_proxy(tmp_path).call("get_valuation", request_for()))

    assert response.status == "unavailable" and response.source == "stub"
    assert response.records == [] and response.summary is None
