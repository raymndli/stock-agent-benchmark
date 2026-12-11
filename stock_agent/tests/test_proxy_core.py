import asyncio
import json
import subprocess
import sys
from datetime import date, timedelta
from selectors import EVENT_READ, DefaultSelector
from unittest.mock import AsyncMock, MagicMock, Mock
from urllib.parse import unquote, urlparse

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client, types
from pydantic import ValidationError

from proxy_mcp import server as proxy_server
from proxy_mcp.as_of_filter import filter_as_of
from proxy_mcp.cache import CacheKey, JsonCache
from proxy_mcp.mock_hooks import load_mock_config
from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.providers import akshare_provider
from proxy_mcp.providers.base import ProviderResponse, StubProvider
from proxy_mcp.schemas import (
    CORE_SIX_TOOLS, TOOL_DESCRIPTIONS, TOOL_METADATA, TOOL_REQUEST_MODELS, MacroIndustryRequest, ToolRequest, ToolResponse,
)
from proxy_mcp.server import DEFAULT_PYTHON_MAX_RESPONSE_BYTES, PROJECT_DIR, Proxy
from proxy_mcp.trace_logger import TraceLogger


TOOLS = set(TOOL_DESCRIPTIONS)


def request_for(as_of="2025-05-20", **kwargs):
    return ToolRequest(symbol=kwargs.pop("symbol", "600519.SH"), as_of=as_of, **kwargs)


@pytest.mark.parametrize("fields", [
    {"symbol": "   "},
    {"as_of": "2025-02-30"},
    {"as_of": "2025-05-20T10:00+08:60"},
    {"start_date": "2025-05-19T00:00:00"},
    {"start_date": "2025-05-21", "end_date": "2025-05-20"},
    {"unexpected": "value"},
])
def test_request_validation(fields):
    with pytest.raises(ValidationError):
        request_for(**fields)


def test_macro_request_normalizes_symbol_and_query_and_keeps_existing_cutoff_conventions():
    request = MacroIndustryRequest(symbol=" 600519.sh ", query=" GDP growth ", as_of="2025-05-20T02:00Z")
    assert (request.symbol, request.query, request.as_of) == ("600519.SH", "GDP growth", "2025-05-20T10:00:00+08:00")
    assert request.to_tool_request().cutoff.isoformat() == request.as_of
    assert MacroIndustryRequest(query="GDP", as_of="2025-05-20").symbol is None


@pytest.mark.parametrize("invalid", [
    {"query": " "}, {"as_of": None}, {"symbol": "bad symbol"}, {"limit": -1},
    {"start_date": "2025-05-21", "end_date": "2025-05-20"}, {"start_date": "2025-05-19T00:00:00"},
])
def test_macro_request_rejects_invalid_fields(invalid):
    with pytest.raises(ValidationError):
        MacroIndustryRequest.model_validate({"query": "GDP", "as_of": "2025-05-20"} | invalid)


def test_tool_metadata_matches_registered_request_requirements():
    assert set(TOOL_METADATA) == TOOLS == set(TOOL_REQUEST_MODELS)
    for name, metadata in TOOL_METADATA.items():
        required = TOOL_REQUEST_MODELS[name].model_json_schema()["required"]
        assert metadata["core_six"] == (name in CORE_SIX_TOOLS)
        assert metadata["requires_symbol"] == ("symbol" in required)
        assert metadata["requires_as_of"] == ("as_of" in required)


@pytest.mark.parametrize(
    ("tool_name", "field", "prior", "boundary", "future"),
    [
        ("get_prices", "trade_date", "2025-05-18", "2025-05-20", "2025-05-21"),
        ("get_valuation", "trade_date", "2025-05-18", "2025-05-20", "2025-05-21"),
        ("get_financials", "NOTICE_DATE", "2025-05-18", "2025-05-20", "2025-05-21"),
        ("get_news", "published_at", "2025-05-18T23:59:59+08:00", "2025-05-20T15:59:59Z", "2025-05-20T16:00:00Z"),
        ("get_announcements", "published_at", "2025-05-18T23:59:59+08:00", "2025-05-20T23:59:59.999999", "2025-05-21T00:00:00+08:00"),
        ("get_corporate_actions", "event_date", "2025-05-18", "2025-05-20", "2025-05-21"),
        ("get_shareholders", "event_date", "2025-05-18", "2025-05-20", "2025-05-21"),
        ("get_trading_sentiment", "trade_date", "2025-05-18", "2025-05-20", "2025-05-21"),
        ("get_macro_industry", "period_date", "2025-05-18", "2025-05-20", "2025-05-21"),
    ],
)
def test_pit_inclusive_dates_bounds_and_unverified_times(tool_name, field, prior, boundary, future):
    records = [
        {"id": "before_range", field: prior},
        {"id": "boundary", field: boundary, "period_type": "single_quarter"},
        {"id": "future", field: future},
        {"id": "missing", "UPDATE_DATE": "2025-05-19", "created_at": "2025-05-19T09:00"},
        {"id": "invalid", field: "2025-02-31"},
    ]
    if tool_name == "get_financials":
        records[0]["REPORT_DATE"] = prior
        records[1]["REPORT_DATE"] = boundary
    filtered, warnings = filter_as_of(tool_name, request_for(start_date="2025-05-19"), records)
    assert [row["id"] for row in filtered] == ["boundary"]
    assert len(warnings) == 2
    assert all(field in warning for warning in warnings)
    assert "record[3]" in warnings[0]
    assert "record[4]" in warnings[1]


def test_shareholder_report_date_is_also_subject_to_cutoff():
    rows = [
        {"event_date": "2025-05-19", "report_date": "2025-05-21"},
        {"event_date": "2025-05-19", "report_date": "2025-05-20"},
        {"event_date": "2025-05-20"},
    ]
    filtered, warnings = filter_as_of("get_shareholders", request_for(), rows)
    assert filtered == rows[1:]
    assert warnings == ["get_shareholders record[0]: excluded because report_date is after the cutoff"]


@pytest.mark.parametrize("tool_name", ["get_news", "get_announcements"])
def test_pit_publications_preserve_date_precision_and_respect_intraday_cutoff(tool_name):
    records = [
        {"id": "date_only", "published_at": "2025-05-19"},
        {"id": "boundary", "published_at": "2025-05-20T02:00:00Z"},
        {"id": "later", "published_at": "2025-05-20T10:00:00.000001+08:00"},
        {"id": "after_end_date", "published_at": "2025-05-20T09:59:59+08:00"},
    ]
    request = request_for("2025-05-20T10:00")
    assert request.as_of == "2025-05-20T10:00:00+08:00"
    filtered, warnings = filter_as_of(tool_name, request, records)
    assert [row["id"] for row in filtered] == ["date_only", "boundary", "after_end_date"]
    assert len(warnings) == 1 and "published_at" in warnings[0]
    assert filter_as_of(tool_name, request_for(request.as_of, end_date="2025-05-19"), records)[0] == records[:1]


@pytest.mark.parametrize(("report_field", "report_date"), [
    ("REPORT_DATE", "2025-09-30"),
    ("report_date", "2025-09-30T23:59:59+08:00"),
])
def test_financial_report_range_is_inclusive_and_respects_disclosure_cutoff(report_field, report_date):
    records = [
        {report_field: report_date, "NOTICE_DATE": "2025-10-29",
         "period_type": "cumulative", "revenue": 100},
        {"REPORT_DATE": "2025-10-01", "NOTICE_DATE": "2025-10-29",
         "period_type": "cumulative", "revenue": 200},
    ]
    bounds = {"start_date": "2025-09-30", "end_date": "2025-09-30"}
    kept, warnings = filter_as_of("get_financials", request_for("2025-11-22", **bounds), records)
    assert [row["revenue"] for row in kept] == [100]
    assert warnings == []

    kept, _ = filter_as_of("get_financials", request_for("2025-10-28", **bounds), records)
    assert kept == []


def test_financial_future_report_date_is_excluded_with_warning():
    records = [{"report_date": "2025-12-31", "NOTICE_DATE": "2025-10-29", "period_type": "cumulative"}]
    kept, warnings = filter_as_of(
        "get_financials", request_for("2025-11-22", end_date="2025-12-31"), records,
    )
    assert kept == []
    assert warnings == ["get_financials record[0]: excluded because REPORT_DATE is after the cutoff"]


@pytest.mark.parametrize("bounds", [
    {"start_date": "2025-09-30"},
    {"end_date": "2025-11-22"},
    {"start_date": "2025-09-30", "end_date": "2025-11-22"},
])
def test_financial_date_range_requires_verifiable_report_date(bounds):
    financials = {"NOTICE_DATE": "2025-10-29", "period_type": "cumulative"}
    records = [
        {**financials, "revenue": 100},
        {**financials, "REPORT_DATE": "2025-09-31", "revenue": 200},
        {**financials, "report_date": "unparseable", "revenue": 300},
    ]
    kept, warnings = filter_as_of("get_financials", request_for("2025-11-22", **bounds), records)
    assert kept == []
    assert warnings == [
        f"get_financials record[{index}]: excluded because REPORT_DATE could not be verified for date range filtering"
        for index in range(len(records))
    ]

    kept, warnings = filter_as_of("get_financials", request_for("2025-11-22"), records)
    assert [row["revenue"] for row in kept] == [100, 200, 300]
    assert warnings == []


def test_financial_period_type_and_update_date_handling():
    records = [
        {"id": "quarter", "NOTICE_DATE": "2025-03-01", "UPDATE_DATE": "2025-05-19",
         "period_type": "single_quarter", "revenue": 20},
        {"id": "cumulative", "NOTICE_DATE": "2025-05-19", "UPDATE_DATE": "2025-05-20",
         "period_type": "cumulative", "revenue": 60},
        {"NOTICE_DATE": "2025-05-01", "UPDATE_DATE": "2025-05-21", "report_date": "2025-03-31",
         "period_type": "cumulative", "revenue": 999},
        {"id": "unknown", "NOTICE_DATE": "2025-05-20", "report_date": "2025-03-31"},
    ]
    kept, warnings = filter_as_of("get_financials", request_for(), records)
    assert [row["period_type"] for row in kept] == ["single_quarter", "cumulative", "cumulative", "unknown"]
    assert [row["UPDATE_DATE"] for row in kept] == ["2025-05-19", "2025-05-20", "2025-05-21", None]
    assert [row["update_status"] for row in kept] == [
        "on_or_before_as_of", "on_or_before_as_of", "after_as_of", "missing",
    ]
    assert [row["values_withheld"] for row in kept] == [False, False, True, False]
    assert [row.get("revenue") for row in kept] == [20, 60, None, None]
    assert kept[2]["report_date"] == "2025-03-31"
    assert records[2]["revenue"] == 999
    assert any("UPDATE_DATE" in warning for warning in warnings)
    assert any("period_type" in warning for warning in warnings)


def test_intraday_financials_require_verifiable_disclosure_and_update_times():
    records = [
        {"NOTICE_DATE": "2025-05-20", "period_type": "single_quarter"},
        {"NOTICE_DATE": "2025-05-20T10:00", "UPDATE_DATE": "2025-05-20",
         "period_type": "single_quarter", "revenue": 20},
        {"NOTICE_DATE": "2025-05-19", "UPDATE_DATE": "unparseable",
         "period_type": "single_quarter", "revenue": 30},
    ]
    kept, warnings = filter_as_of("get_financials", request_for("2025-05-20T10:00"), records)
    assert len(kept) == 2
    assert [row["update_status"] for row in kept] == ["unconfirmed_at_cutoff", "unverified"]
    assert all(row["values_withheld"] and "revenue" not in row for row in kept)
    assert any("NOTICE_DATE has no time" in warning for warning in warnings)


class FixtureProvider(StubProvider):
    source = "offline-fixture"
    data_version = "fixture-v1"

    def __init__(self):
        self.calls = 0
        self.raw = {"message": "原始上游回包", "rows": [["2025-05-20", 10], ["2025-05-21", 999]]}

    async def get_prices(self, request):
        self.calls += 1
        return ProviderResponse(
            raw_response=self.raw,
            records=[{"trade_date": day, "close": price} for day, price in self.raw["rows"]],
        )


def make_proxy(tmp_path, provider=None, mocks=None, run_id="offline-run", **proxy_options):
    return Proxy(
        provider or FixtureProvider(),
        JsonCache(tmp_path / "cache"),
        TraceLogger(tmp_path / "logs" / "trace with spaces.jsonl"),
        run_id,
        mocks or {},
        **proxy_options,
    )


def make_records_proxy(tmp_path, tool_name, records, *, proxy_options=None, **kwargs):
    async def fetch(_request):
        return ProviderResponse(raw_response={"rows": records}, records=records, **kwargs)

    provider = FixtureProvider()
    setattr(provider, tool_name, fetch)
    return make_proxy(tmp_path, provider, **(proxy_options or {}))


def read_trace(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_trace_matches(trace, response, trace_path):
    ref = urlparse(response["raw_ref"])
    assert ref.scheme == "file" and unquote(ref.path) == str(trace_path.resolve())
    assert ref.fragment == f"tool_call_id={response['meta']['tool_call_id']}"
    assert trace["tool_call_id"] == response["meta"]["tool_call_id"]
    assert trace["raw_ref"] == response["raw_ref"]
    assert trace["filtered_response"] == response
    for field in ("run_id", "cache_hit", "mock_mode", "scenario", "data_version"):
        assert trace[field] == response["meta"][field]


def assert_budgeted_trace(proxy, response, records, limit):
    payload = response.model_dump_json()
    assert len(payload.encode("utf-8")) <= 18_000
    trace, = read_trace(proxy.trace.path)
    assert trace["arguments"]["limit"] == limit
    assert trace["raw_response"] == {"rows": records}
    assert_trace_matches(trace, json.loads(payload), proxy.trace.path)


def test_cache_normalized_parameters_and_cutoff_and_scenario_isolation(tmp_path):
    provider = FixtureProvider()
    proxy = make_proxy(tmp_path, provider)
    first = asyncio.run(proxy.call("get_prices", request_for("2025-05-20T15:00:00Z", symbol=" 600519.sh ")))
    restarted = make_proxy(tmp_path, provider, run_id="next-run")
    second = asyncio.run(restarted.call("get_prices", request_for("2025-05-20T23:00:00+08:00")))
    assert not first.meta.cache_hit and second.meta.cache_hit
    assert first.records == second.records == [{"trade_date": "2025-05-20", "close": 10}]
    assert second.meta.run_id == "next-run"
    assert first.raw_ref != second.raw_ref
    other_day = asyncio.run(restarted.call("get_prices", request_for("2025-05-21")))
    assert not other_day.meta.cache_hit and len(other_day.records) == 2
    assert provider.calls == 2

    mock_proxy = make_proxy(tmp_path, provider, mocks={"get_prices": "empty"})
    mock_arguments = request_for(first.as_of)
    empty = asyncio.run(mock_proxy.call("get_prices", mock_arguments))
    cached_empty = asyncio.run(mock_proxy.call("get_prices", mock_arguments))
    conflict_proxy = make_proxy(tmp_path, provider, mocks={"get_prices": "conflict"})
    conflict = asyncio.run(conflict_proxy.call("get_prices", mock_arguments))
    assert not empty.meta.cache_hit and empty.records == []
    assert cached_empty.meta.cache_hit and cached_empty.meta.mock_mode
    assert conflict.status == "conflict" and not conflict.meta.cache_hit
    assert provider.calls == 2
    assert len(list((tmp_path / "cache").glob("*.json"))) == 4


@pytest.mark.parametrize(("field", "value"), [
    ("tool_name", "get_news"),
    ("source", "different-source"),
    ("parameters", {"symbol": "600519.SH", "start_date": "2025-05-01"}),
    ("as_of", "2025-05-21"),
    ("scenario", "empty"),
    ("data_version", "v2"),
])
def test_each_cache_key_dimension_isolated(tmp_path, field, value):
    cache = JsonCache(tmp_path)
    key = CacheKey(tool_name="get_prices", source="fixture", parameters={"symbol": "600519.SH"},
                   as_of="2025-05-20", scenario="default", data_version="v1")
    snapshot = ProviderResponse(raw_response={"original": True})
    cache.put(key, snapshot)
    assert cache.get(key) == snapshot
    assert cache.get(key.model_copy(update={field: value})) is None


def test_trace_aligns_raw_and_filtered_on_hits_and_misses(tmp_path):
    provider = FixtureProvider()
    proxy = make_proxy(tmp_path, provider)
    response = asyncio.run(proxy.call("get_prices", request_for()))
    cached = asyncio.run(proxy.call("get_prices", request_for()))
    assert provider.calls == 1
    traces = read_trace(proxy.trace.path)
    assert len(traces) == 2
    for trace, result in zip(traces, [response, cached], strict=True):
        assert trace["tool_name"] == "get_prices"
        assert trace["arguments"]["symbol"] == "600519.SH"
        assert trace["raw_response"] == provider.raw
        assert result.records == [{"trade_date": "2025-05-20", "close": 10}]
        assert result.summary["latest_close"] == 10
        assert_trace_matches(trace, result.model_dump(mode="json"), proxy.trace.path)
    assert [trace["cache_hit"] for trace in traces] == [False, True]


def test_tool_response_serializes_summary_and_warnings_before_records(tmp_path):
    proxy = make_proxy(tmp_path)
    response = asyncio.run(proxy.call("get_prices", request_for()))
    payload = response.model_dump_json()

    assert list(json.loads(payload)) == ["status", "source", "as_of", "summary", "warnings", "records", "raw_ref", "meta"]
    assert payload.index('"summary":') < payload.index('"warnings":') < payload.index('"records":')


@pytest.mark.parametrize(("limit", "expected_status", "count"), [
    (None, "conflict", 4), (1, "conflict", 1), (0, "empty", 0),
])
def test_financial_summary_uses_full_pit_window_on_cache_hits_and_misses(tmp_path, limit, expected_status, count):
    raw = {"rows": [
        {"NOTICE_DATE": "2025-04-30", "REPORT_DATE": "2025-03-31", "statement": "income",
         "period_type": "single_quarter", "revenue": 100},
        {"NOTICE_DATE": "2025-04-30", "report_date": "2024-12-31", "statement": "income",
         "period_type": "cumulative", "revenue": -10, "ROE": 350, "net_profit": 0, "source": "业绩快报"},
        {"NOTICE_DATE": "2025-04-30", "UPDATE_DATE": "2025-05-21", "REPORT_DATE": "2025-03-31",
         "statement": "balance", "period_type": "cumulative", "revenue": -987654321, "note": "Forecast"},
        {"NOTICE_DATE": "2025-04-30", "UPDATE_DATE": "2025-05-01", "values_withheld": True,
         "statement": "cashflow", "revenue": -123456789, "note": "Preliminary"},
        {"NOTICE_DATE": "2025-05-21", "REPORT_DATE": "2025-03-31", "statement": "income",
         "period_type": "cumulative", "revenue": -555555555, "note": "estimated"},
    ]}
    snapshot = ProviderResponse(status="conflict", raw_response=raw, records=raw["rows"])
    original = snapshot.model_dump(mode="json")

    class FinancialProvider(FixtureProvider):
        async def get_financials(self, request):
            self.calls += 1
            return snapshot

    provider = FinancialProvider()
    proxy = make_proxy(tmp_path, provider)
    request = request_for(limit=limit)
    first = asyncio.run(proxy.call("get_financials", request))
    cache_path, = proxy.cache.directory.glob("*.json")
    saved = cache_path.read_bytes()
    cached = asyncio.run(proxy.call("get_financials", request))

    assert provider.calls == 1
    assert [first.meta.cache_hit, cached.meta.cache_hit] == [False, True]
    assert cache_path.read_bytes() == saved
    assert json.loads(saved)["response"] == snapshot.model_dump(mode="json") == original
    assert first.records == cached.records and first.warnings == cached.warnings
    traces = read_trace(proxy.trace.path)
    for trace, response in zip(traces, (first, cached), strict=True):
        assert response.status == expected_status
        assert response.summary == {
            "total_records": 4, "returned_records": count, "conflict_detected": True,
            "report_dates": ["2025-03-31", "2024-12-31"], "statements": ["income", "balance", "cashflow"],
            "period_type_counts": {"single_quarter": 1, "cumulative": 2, "unknown": 1},
            "withheld_count": 2, "anomaly_record_count": 1, "anomaly_count": 2,
            "estimated_record_count": 1, "loss_making_record_count": 1,
        }
        assert len(response.records) == count
        assert any("revenue=-10" in warning and "revenue_negative" in warning for warning in response.warnings)
        assert any("source=业绩快报" in warning for warning in response.warnings)
        payload = response.model_dump_json()
        assert all(secret not in payload for secret in (
            "987654321", "123456789", "555555555", "Forecast", "Preliminary", '"note"',
        ))
        assert trace["raw_response"] == raw
        assert_trace_matches(trace, response.model_dump(mode="json"), proxy.trace.path)
    if limit is None:
        assert first.records[1]["revenue"] == -10 and first.records[1]["ROE"] == 350
        assert all(row["values_withheld"] and row["quality_flags"]["skipped"] for row in first.records[2:])


@pytest.mark.parametrize("statement", ["all", None])
def test_wide_akshare_financials_balance_latest_periods_and_keep_raw_trace(tmp_path, monkeypatch, statement):
    periods = [
        date(2000 + index // 4, *[(3, 31), (6, 30), (9, 30), (12, 31)][index % 4])
        for index in range(100)
    ]
    core_items = {
        "balance": {
            "TOTAL_ASSETS": 120_000_000, "MONETARYFUNDS": 18_000_000, "ACCOUNTS_RECE": 10_000_000,
            "INVENTORY": 4_000_000, "CONTRACT_LIAB": 500_000, "ADVANCE_RECEIVABLES": 30_000,
            "PREPAYMENT": 50_000, "LONG_LOAN": 6_000_000, "TOTAL_LIABILITIES": 70_000_000, "TOTAL_EQUITY": 50_000_000,
        },
        "income": {
            "TOTAL_OPERATE_INCOME": 25_000_000, "OPERATE_COST": 12_000_000, "SALE_EXPENSE": 500_000,
            "MANAGE_EXPENSE": 600_000, "FINANCE_EXPENSE": 200_000, "RESEARCH_EXPENSE": 100_000,
            "OPERATE_PROFIT": 440_000, "TOTAL_PROFIT": 430_000, "PARENT_NETPROFIT": -10_000,
            "DEDUCT_PARENT_NETPROFIT": 400_000, "BASIC_EPS": -0.001,
        },
        "cashflow": {
            "NETCASH_OPERATE": 6_000_000, "NETCASH_INVEST": -6_000_000, "NETCASH_FINANCE": -400_000,
            "SALES_SERVICES": 30_000_000, "CONSTRUCT_LONG_ASSET": 900_000, "ASSIGN_DIVIDEND_PORFIT": 200_000,
        },
    }
    raw = {}
    for kind, fields in core_items.items():
        rows = [
            {
                "REPORT_DATE": day.isoformat(), "NOTICE_DATE": (day + timedelta(days=30)).isoformat(),
                "UPDATE_DATE": None, "CURRENCY": "CNY", "SECURITY_NAME_ABBR": "贵州茅台",
                "REPORT_DATE_NAME": f"{day.year}年报告", **fields,
                **{f"{field}_YOY": 15.125 for field in fields},
                **{f"DETAIL_ITEM_{index}": 1_234_567.89012345 for index in range(105)},
                **{f"UNUSED_ITEM_{index}": None for index in range(20)},
                "EMPTY_ITEM": "",
            }
            for day in periods
        ]
        if kind == "income":
            rows[0].update(TOTAL_OPERATE_INCOME=-2, DETAIL_DISCLOSURE="Forecast")
            rows[-1].update(ROE=" 250% ", DETAIL_DISCLOSURE="业绩快报")
        raw[kind] = rows
    endpoints = {endpoint: kind for kind, endpoint in akshare_provider.FINANCIAL_ENDPOINTS.items()}
    monkeypatch.setattr(akshare_provider, "_get_rows", lambda endpoint, arguments: raw[endpoints[endpoint]])
    proxy = make_proxy(tmp_path, akshare_provider.AkShareProvider())
    request = request_for(statement=statement)

    first = asyncio.run(proxy.call("get_financials", request))
    cached = asyncio.run(proxy.call("get_financials", request))

    assert first.status == cached.status == "ok"
    assert first.records == cached.records and first.warnings == cached.warnings
    assert not first.meta.cache_hit and cached.meta.cache_hit
    assert first.summary == cached.summary == {
        "total_records": 300, "returned_records": 12, "conflict_detected": False,
        "report_dates": [day.isoformat() for day in reversed(periods)], "statements": list(core_items),
        "period_type_counts": {"single_quarter": 0, "cumulative": 300, "unknown": 0},
        "withheld_count": 0, "anomaly_record_count": 2, "anomaly_count": 2,
        "estimated_record_count": 2, "loss_making_record_count": 100,
    }
    assert len(first.records) == 12
    assert sum("non-core" in warning for warning in first.warnings) == 1
    assert sum(
        "latest 4" in warning and "start_date/end_date" in warning and "limit" in warning
        for warning in first.warnings
    ) == 1
    for kind, fields in core_items.items():
        records = [row for row in first.records if row["statement"] == kind]
        assert [row["REPORT_DATE"] for row in records] == [day.isoformat() for day in reversed(periods[-4:])]
        for row in records:
            assert row["UPDATE_DATE"] is None and row["CURRENCY"] == "CNY"
            assert all(row[field] == value and row[f"{field}_YOY"] == 15.125 for field, value in fields.items())
            assert not any(field.startswith(("DETAIL_ITEM_", "UNUSED_ITEM_", "EMPTY_ITEM")) for field in row)
    latest_income = next(row for row in first.records if row["statement"] == "income")
    assert latest_income["ROE"] == " 250% " and latest_income["DETAIL_DISCLOSURE"] == "业绩快报"
    assert latest_income["quality_flags"]["is_loss_making"] and latest_income["quality_flags"]["is_estimated"]
    assert latest_income["quality_flags"]["anomalies"][0]["value"] == " 250% "
    for trace, response in zip(read_trace(proxy.trace.path), (first, cached), strict=True):
        payload = response.model_dump_json()
        assert len(payload) < 16_000
        assert trace["raw_response"] == raw
        assert_trace_matches(trace, json.loads(payload), proxy.trace.path)


@pytest.mark.parametrize(("status", "limit", "statement", "count"), [
    ("ok", None, "income", 8), ("ok", None, None, 8), ("ok", 10, "income", 10),
    ("conflict", None, "income", 11), ("conflict", 10, "income", 10),
])
def test_financial_single_table_default_limit_preserves_conflicts_and_pit(
    tmp_path, status, limit, statement, count,
):
    days = [date(2025, 3, day).isoformat() for day in range(1, 12)]
    raw = [
        {"report_date" if i % 2 else "REPORT_DATE": day, "NOTICE_DATE": "2025-04-30",
         "period_type": "cumulative", "NETPROFIT": i, **({"statement": statement} if statement else {})}
        for i, day in enumerate(days)
    ]
    raw[-1].update({
        "UPDATE_DATE": "2025-05-21", "NETPROFIT": -876543219, "ROE": "987654312%", "notes": "Forecast",
        "quality_flags": {"anomalies": [{"value": -876543219}]},
    })
    raw.append({**raw[0], "NOTICE_DATE": "2025-05-21", "NETPROFIT": -765432198})
    snapshot = ProviderResponse(status=status, raw_response=raw, records=raw)

    class FinancialProvider(FixtureProvider):
        async def get_financials(self, request):
            return snapshot

    proxy = make_proxy(tmp_path, FinancialProvider())
    response = asyncio.run(proxy.call("get_financials", request_for(statement=statement, limit=limit)))
    default_trimmed = limit is None and status == "ok"
    expected = list(reversed(days))[:count] if default_trimmed else days[:count]

    assert response.status == status
    assert [row.get("REPORT_DATE") or row["report_date"] for row in response.records] == expected
    assert response.summary["total_records"] == 11 and response.summary["returned_records"] == count
    assert response.summary["withheld_count"] == 1
    assert response.summary["anomaly_count"] == response.summary["estimated_record_count"] == 0
    assert any("latest 8" in warning for warning in response.warnings) == default_trimmed
    if days[-1] in expected:
        withheld, = [row for row in response.records if row["values_withheld"]]
        assert withheld["quality_flags"]["skipped"] and withheld["update_status"] == "after_as_of"
        assert not {"NETPROFIT", "ROE", "notes"} & withheld.keys()
    payload = response.model_dump_json()
    assert all(secret not in payload for secret in ("876543219", "987654312", "765432198", "Forecast"))
    trace, = read_trace(proxy.trace.path)
    assert trace["raw_response"] == raw
    assert_trace_matches(trace, json.loads(payload), proxy.trace.path)


@pytest.mark.parametrize("limit", [0, 3, None])
def test_prices_limit_keeps_latest_and_summarizes_full_filtered_window(tmp_path, limit):
    provider = FixtureProvider()
    provider.raw["rows"] = [
        ["2025-05-20", 50], ["2025-05-14", 999], ["2025-05-16", 20],
        ["2025-05-19", 40], ["2025-05-21", 999], ["2025-05-15", 10],
        ["2025-05-21", 9999], ["2025-05-17", 30],
    ]
    proxy = make_proxy(tmp_path, provider)
    response = asyncio.run(proxy.call("get_prices", request_for(start_date="2025-05-15", limit=limit)))

    expected = {0: [], 3: [30, 40, 50], None: [10, 20, 30, 40, 50]}[limit]
    assert response.status == ("empty" if limit == 0 else "ok")
    assert [row["close"] for row in response.records] == expected
    assert response.summary["total_records"] == 5
    assert response.summary["returned_records"] == len(expected)
    assert response.summary["window_start_date"] == "2025-05-15"
    assert response.summary["window_end_date"] == "2025-05-20"
    assert response.summary["ma"]["ma5"]["value"] == 30
    trace, = read_trace(proxy.trace.path)
    assert trace["raw_response"] == provider.raw
    assert trace["raw_response"]["rows"][0] == ["2025-05-20", 50]
    assert_trace_matches(trace, response.model_dump(mode="json"), proxy.trace.path)


@pytest.mark.parametrize(("as_of", "end_date"), [
    ("2025-05-20T15:00:00+08:00", "2025-05-22"),
    ("2025-05-22", "2025-05-20"),
])
def test_prices_warmup_computes_ma60_with_pit_bounds_and_shared_cache(tmp_path, as_of, end_date):
    effective_end = date(2025, 5, 20)
    days = [effective_end - timedelta(days=offset) for offset in range(100, -1, -1)]
    trading_days = [day for day in days if day.weekday() < 5][-65:]
    history = [
        {"trade_date": day.isoformat(), "close": close, "high": close + 2, "low": close - 2, "adjust": "qfq"}
        for day, close in zip(trading_days, range(100, 165), strict=True)
    ]
    warmup_start = effective_end - timedelta(days=150)
    out_of_range_dates = [warmup_start - timedelta(days=1), effective_end + timedelta(days=1),
                          effective_end + timedelta(days=3)]
    out_of_range = [
        {"trade_date": day.isoformat(), "close": 99999, "adjust": "hfq"}
        for day in out_of_range_dates
    ]
    rows = [*out_of_range, *reversed(history)]
    provider = FixtureProvider()
    provider.get_prices = AsyncMock(return_value=ProviderResponse(raw_response=rows, records=rows))
    proxy = make_proxy(tmp_path, provider)
    window = history[-59:]
    request = request_for(as_of, start_date=window[0]["trade_date"], end_date=end_date, adjust="qfq", limit=60)
    narrower = request.model_copy(update={"start_date": date.fromisoformat(window[1]["trade_date"])})

    first = asyncio.run(proxy.call("get_prices", request))
    second = asyncio.run(proxy.call("get_prices", narrower))

    provider.get_prices.assert_awaited_once_with(request.model_copy(update={"start_date": warmup_start}))
    assert not first.meta.cache_hit and second.meta.cache_hit
    for response, expected in ((first, window), (second, window[1:])):
        assert response.status == "ok"
        assert response.records == expected
        assert response.as_of == request.as_of
        ma60 = response.summary["ma"]["ma60"]
        assert ma60 == {
            "value": 134.5, "price_vs_ma": "above", "slope_abs": 1, "slope_pct_per_day": 0.6098,
            "direction": "rising", "turning_signal": "continuing_up",
        }
        expected_statistics = {
            "requested_end_date": effective_end.isoformat(), "total_records": len(expected),
            "returned_records": len(expected), "actual_latest_trade_date": effective_end.isoformat(),
            "date_aligned": True, "window_start_date": expected[0]["trade_date"],
            "window_end_date": effective_end.isoformat(), "adjust": "qfq", "latest_close": 164,
            "prev_close": 163, "daily_change": 1, "daily_change_pct": 0.6135,
            "period_change_pct": round((164 - expected[0]["close"]) / expected[0]["close"] * 100, 4),
            "period_high": 166, "period_low": expected[0]["low"],
        }
        assert {key: response.summary[key] for key in expected_statistics} == expected_statistics

    entry, = list(proxy.cache.directory.glob("*.json"))
    key = json.loads(entry.read_text(encoding="utf-8"))["key"]
    assert key["parameters"] == request.model_dump(mode="json", exclude_none=True, exclude={"as_of"}) | {
        "start_date": warmup_start.isoformat(),
    }
    assert key["as_of"] == request.as_of
    for trace, original, response in zip(read_trace(proxy.trace.path), (request, narrower), (first, second), strict=True):
        assert trace["arguments"] == original.model_dump(mode="json")
        assert trace["raw_response"] == rows
        assert_trace_matches(trace, response.model_dump(mode="json"), proxy.trace.path)


def test_prices_empty_requested_window_with_available_warmup(tmp_path):
    provider = FixtureProvider()
    provider.raw["rows"] = [["2025-05-16", 10], ["2025-05-19", 99999]]
    proxy = make_proxy(tmp_path, provider)
    request = request_for(start_date="2025-05-17", end_date="2025-05-18")

    first = asyncio.run(proxy.call("get_prices", request))
    cached = asyncio.run(proxy.call("get_prices", request))

    assert provider.calls == 1 and not first.meta.cache_hit and cached.meta.cache_hit
    for response in (first, cached):
        assert response.status == "empty"
        assert response.records == [] and response.summary is None


@pytest.mark.parametrize(("as_of", "start_date", "end_date", "expected_start"), [
    ("2025-05-20", None, "2025-05-20", None),
    ("2025-05-20", "2024-12-20", None, "2024-12-20"),
    ("2025-05-20", "2024-12-21", None, "2024-12-21"),
    ("2025-05-20", "2025-05-21", "2025-05-22", "2025-05-21"),
    ("0001-01-03", "0001-01-02", None, "0001-01-01"),
])
def test_prices_warmup_start_respects_range_edges(as_of, start_date, end_date, expected_start):
    request = request_for(as_of, start_date=start_date, end_date=end_date)
    fetch_request = proxy_server._price_fetch_request(request)
    assert fetch_request.model_dump(mode="json") == request.model_dump(mode="json") | {"start_date": expected_start}
    if start_date == expected_start:
        assert fetch_request is request


@pytest.mark.parametrize(("length", "limit", "conflict", "expected_count"), [
    (65, None, False, 20), (65, 30, False, 30), (65, 300, False, 60), (20, None, False, 20), (65, None, True, 66),
])
def test_prices_default_display_limit_uses_full_pit_window(tmp_path, length, limit, conflict, expected_count):
    start = date(2025, 1, 2)
    days = [start + timedelta(days=i) for i in range(100)]
    trading_days = [day for day in days if day.weekday() < 5]
    rows = [[day.isoformat(), i] for i, day in enumerate(trading_days[:length], 1)]
    cutoff = trading_days[length - 1] + timedelta(days=1)
    provider = FixtureProvider()
    provider.raw["rows"] = [*reversed(rows), [(cutoff + timedelta(days=1)).isoformat(), 999]]
    if conflict:
        provider.raw["rows"].append([rows[0][0], 101])
    proxy = make_proxy(tmp_path, provider)
    response = asyncio.run(proxy.call("get_prices", request_for(cutoff.isoformat(), limit=limit)))

    assert len(response.records) == response.summary["returned_records"] == expected_count
    assert response.summary["total_records"] == (length + 1 if conflict else length)
    assert response.status == ("conflict" if conflict else "ok")
    if conflict:
        assert response.summary["conflict_dates"] == [rows[0][0]]
    else:
        assert [[row["trade_date"], row["close"]] for row in response.records] == rows[-expected_count:]
        assert response.summary["actual_latest_trade_date"] == rows[-1][0]
        assert response.summary["date_aligned"] is False
        assert response.summary["period_low"] == 1 and response.summary["period_high"] == length
        assert response.summary["period_change_pct"] == (length - 1) * 100
        assert response.summary["ma"]["ma60"]["value"] == (35.5 if length == 65 else None)
        assert any("differs from actual latest trade date" in warning for warning in response.warnings)
    assert any(
        "full filtered window" in warning and "latest 20 trading sessions" in warning and "limit" in warning
        for warning in response.warnings
    ) == (limit is None and length > 20 and not conflict)
    assert any("limit=300" in warning and "maximum of 60" in warning for warning in response.warnings) == (limit == 300)
    trace, = read_trace(proxy.trace.path)
    assert trace["arguments"]["limit"] == limit
    assert trace["raw_response"] == provider.raw
    assert_trace_matches(trace, json.loads(response.model_dump_json()), proxy.trace.path)


@pytest.mark.parametrize(("statement", "status", "per_statement"), [
    (None, "ok", 5), ("all", "ok", 5), ("income", "ok", 12), ("income", "conflict", 16),
])
def test_large_explicit_financial_limit_keeps_latest_per_statement(tmp_path, statement, status, per_statement):
    kinds = ("income", "cashflow", "balance") if statement in (None, "all") else (statement,)
    days = [date(2025, 3, day).isoformat() for day in range(1, 17)]
    records = [
        {"REPORT_DATE": day, "NOTICE_DATE": "2025-04-30", "period_type": "cumulative", "statement": kind}
        for kind in kinds for day in days
    ]
    proxy = make_records_proxy(tmp_path, "get_financials", records, status=status)
    response = asyncio.run(proxy.call("get_financials", request_for(statement=statement, limit=40)))

    assert response.status == status
    for kind in kinds:
        dates = [row["REPORT_DATE"] for row in response.records if row["statement"] == kind]
        assert dates == (days if status == "conflict" else list(reversed(days[-per_statement:])))
    assert response.summary["returned_records"] == len(kinds) * per_statement
    assert response.summary["total_records"] == len(records)
    warnings = [warning for warning in response.warnings if "limit=40" in warning]
    if status == "conflict":
        assert warnings == []
    else:
        warning, = warnings
        assert f"maximum of {len(kinds) * per_statement}" in warning
    assert_budgeted_trace(proxy, response, records, 40)


def test_wide_financials_drop_oldest_reports_within_utf8_budget(tmp_path):
    fields = (
        "TOTAL_OPERATE_INCOME", "OPERATE_COST", "SALE_EXPENSE", "MANAGE_EXPENSE", "FINANCE_EXPENSE",
        "RESEARCH_EXPENSE", "OPERATE_PROFIT", "TOTAL_PROFIT", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
        "TOTAL_ASSETS", "MONETARYFUNDS", "ACCOUNTS_RECE", "INVENTORY", "CONTRACT_LIAB", "TOTAL_LIABILITIES",
        "TOTAL_EQUITY", "NETCASH_OPERATE", "NETCASH_INVEST", "NETCASH_FINANCE", "CONSTRUCT_LONG_ASSET",
        "经营活动产生的现金流量净额", "筹资活动产生的现金流量净额",
    )
    kinds = ("income", "balance", "cashflow")
    days = [date(2025, 3, day).isoformat() for day in range(1, 17)]
    records = [
        {
            "REPORT_DATE": day, "NOTICE_DATE": "2025-04-30", "period_type": "cumulative", "statement": kind,
            "SECURITY_NAME_ABBR": "贵州茅台",
            **dict.fromkeys(fields, 1_234_567_890_123),
            **{f"{field}_YOY": 15.0123456789 for field in fields},
            **{f"DETAIL_ITEM_{i}": 1_234_567.89 for i in range(60)},
        }
        for kind in kinds for day in days
    ]
    proxy = make_records_proxy(tmp_path, "get_financials", records)
    response = asyncio.run(proxy.call("get_financials", request_for(limit=40)))

    assert response.status == "ok"
    assert 3 <= len(response.records) < 15
    counts = []
    for kind in kinds:
        kept = [row for row in response.records if row["statement"] == kind]
        counts.append(len(kept))
        assert [row["REPORT_DATE"] for row in kept] == list(reversed(days))[:len(kept)]
        assert all(row["TOTAL_ASSETS"] == 1_234_567_890_123 and "DETAIL_ITEM_0" not in row for row in kept)
    assert max(counts) - min(counts) <= 1
    assert response.summary["returned_records"] == len(response.records)
    assert response.summary["total_records"] == len(records)
    assert response.summary["report_dates"] == list(reversed(days))
    warning, = [warning for warning in response.warnings if "18KB" in warning]
    assert "start_date/end_date" in warning
    assert_budgeted_trace(proxy, response, records, 40)


@pytest.mark.parametrize("tool_name", ["get_news", "get_announcements"])
@pytest.mark.parametrize("limit", [None, 50])
def test_publication_limits_keep_leading_records_and_original_limit_in_trace(tmp_path, tool_name, limit):
    records = [
        {"published_at": "2025-05-20T09:00:00+08:00", "event_id": i, "summary": "<p>经营&nbsp;数据</p>"}
        for i in range(30)
    ]
    proxy = make_records_proxy(tmp_path, tool_name, records)
    response = asyncio.run(proxy.call(tool_name, request_for(limit=limit)))

    assert response.records == [{**row, "summary": "经营 数据"} for row in records[:20]]
    assert any("limit=50" in warning and "maximum of 20" in warning for warning in response.warnings) == (limit == 50)
    assert_budgeted_trace(proxy, response, records, limit)


def test_chinese_announcements_fit_utf8_budget_without_losing_titles_or_dates(tmp_path):
    paragraph = "公司将在股东大会审议年度报告与利润分配方案，拟每10股派发现金股利23.50元，共派发29.52亿元。"
    records = [
        {
            "title": f"关于召开2024年年度股东大会的通知（第{i}号）",
            "published_at": f"2025-05-{day:02}T09:00:00+08:00",
            "source": "上海证券交易所",
            "event_id": f"notice-{i}",
            "url": f"https://example.com/announcements/notice-{i}",
            "summary": (
                "<div><table><tr><td>议案名称</td><td>年度报告&nbsp;&amp; 财务决算</td></tr></table>"
                f"<p>{paragraph * 10}</p></div>"
            ),
        }
        for i, day in enumerate(range(20, 0, -1), 1)
    ]
    assert len(json.dumps(records, ensure_ascii=False).encode("utf-8")) > 27_000
    proxy = make_records_proxy(tmp_path, "get_announcements", records, warnings=["Upstream disclosure data."])
    response = asyncio.run(proxy.call("get_announcements", request_for(query="股东大会", limit=20)))

    assert response.status == "ok"
    assert response.warnings[0] == "Upstream disclosure data."
    assert len(response.records) == len(records) == 20
    for row, original in zip(response.records, records, strict=True):
        assert row == {**original, "summary": row["summary"]}
        assert row["summary"].startswith("议案名称 年度报告 & 财务决算")
        assert row["summary"].endswith("…")
    warning, = [warning for warning in response.warnings if "18KB" in warning]
    assert "18KB (18,000-byte UTF-8)" in warning and "start_date/end_date" in warning and "query" in warning
    assert_budgeted_trace(proxy, response, records, 20)


@pytest.mark.parametrize(("budget", "char_count", "trimmed"), [
    (DEFAULT_PYTHON_MAX_RESPONSE_BYTES, 13_333, False),
    (DEFAULT_PYTHON_MAX_RESPONSE_BYTES, 70_000, True),
    (0, 70_000, False),
    (None, 70_000, False),
])
def test_configured_publication_byte_budget(tmp_path, budget, char_count, trimmed):
    body = "数" * char_count + "表决结果：128,560票。"
    metadata = {"published_at": "2025-05-20T09:00:00+08:00", "title": "股东大会决议"}
    records = [{
        **metadata,
        "content": f"<p>证券代码：600519 证券简称：贵州茅台 公告编号：临 2025-023</p><p>{body}</p>",
    }]
    proxy = make_records_proxy(tmp_path, "get_announcements", records, proxy_options={"max_response_bytes": budget})

    response = asyncio.run(proxy.call("get_announcements", request_for()))

    assert response.status == "ok"
    payload = response.model_dump_json()
    if trimmed:
        assert response.records == [{**metadata, "content": body[:3_999] + "…"}]
        warning, = response.warnings
        assert "200KB (200,000-byte UTF-8)" in warning
    else:
        assert response.records == [{**metadata, "content": body}]
        assert response.warnings == []
    if budget:
        assert len(payload.encode("utf-8")) <= budget
    else:
        assert len(payload.encode("utf-8")) > 200_000
    trace, = read_trace(proxy.trace.path)
    assert trace["raw_response"] == {"rows": records}
    assert_trace_matches(trace, json.loads(payload), proxy.trace.path)


@pytest.mark.parametrize(("options", "truncate"), [
    ({}, True),
    ({"max_response_bytes": 30_000}, True),
    ({"max_response_bytes": 30_001}, False),
    ({"truncate_publications": False}, False),
    ({"max_response_bytes": DEFAULT_PYTHON_MAX_RESPONSE_BYTES, "truncate_publications": True}, True),
])
def test_publication_compaction_defaults_and_explicit_overrides(tmp_path, options, truncate):
    body = "营收增长12.5%。" * 100
    records = [{"published_at": "2025-05-20T09:00:00+08:00", "content": body}]
    proxy = make_records_proxy(tmp_path, "get_news", records, proxy_options=options)

    response = asyncio.run(proxy.call("get_news", request_for()))

    assert response.records[0]["content"] == (body[:359] + "…" if truncate else body)
    assert response.warnings == (["Publication text was compacted to 360 characters per field."] if truncate else [])


def test_publication_byte_budget_omits_text_before_dropping_trailing_records(tmp_path):
    records = [
        {
            "published_at": "2025-05-20T09:00:00+08:00",
            "title": f"{i}号公告：" + "项目条款" * 400,
            "summary": "事项说明",
            "content": "会议记录",
            "snippet": "投票结果",
        }
        for i in range(4)
    ]
    proxy = make_records_proxy(tmp_path, "get_news", records)
    response = asyncio.run(proxy.call("get_news", request_for()))

    assert response.records == [
        {"published_at": row["published_at"], "title": row["title"]} for row in records[:3]
    ]
    assert_budgeted_trace(proxy, response, records, None)


def test_prices_byte_budget_keeps_latest_records_and_full_window_summary(tmp_path):
    records = [
        {"trade_date": date(2025, 5, day).isoformat(), "close": day, "details": "行情数据" * 400}
        for day in range(20, 0, -1)
    ]
    proxy = make_records_proxy(tmp_path, "get_prices", records, warnings=["Upstream pricing data."])
    response = asyncio.run(proxy.call("get_prices", request_for()))

    assert response.status == "ok"
    assert response.records == list(reversed(records[:3]))
    assert response.summary["returned_records"] == 3
    assert response.summary["total_records"] == 20
    assert response.summary["ma"]["ma20"]["value"] == 10.5
    assert response.warnings[0] == "Upstream pricing data."
    assert_budgeted_trace(proxy, response, records, None)


def test_byte_budget_can_drop_an_oversized_record_without_changing_response_status(tmp_path):
    records = [{"trade_date": "2025-05-20", "close": 10, "details": "行情数据" * 2_000}]
    proxy = make_records_proxy(tmp_path, "get_prices", records)
    response = asyncio.run(proxy.call("get_prices", request_for()))

    assert response.status == "ok"
    assert response.records == []
    assert response.summary["total_records"] == 1
    assert response.summary["returned_records"] == 0
    assert response.summary["latest_close"] == 10
    assert any("18KB" in warning for warning in response.warnings)
    assert_budgeted_trace(proxy, response, records, None)


@pytest.mark.parametrize("limit", [0, 1, None])
def test_prices_reports_duplicate_dates_even_when_limit_hides_them(tmp_path, limit):
    provider = FixtureProvider()
    provider.raw["rows"] = [["2025-05-20", 10], ["2025-05-19", 20], ["2025-05-19", 30]]
    proxy = make_proxy(tmp_path, provider)
    response = asyncio.run(proxy.call("get_prices", request_for(start_date="2025-05-19", limit=limit)))

    assert response.status == "conflict"
    assert response.summary == {
        "conflict_detected": True, "conflict_dates": ["2025-05-19"],
        "requested_end_date": "2025-05-20", "total_records": 3,
        "returned_records": 3 if limit is None else limit,
    }
    assert any("2025-05-19" in warning and "conclusions were withheld" in warning for warning in response.warnings)


def test_prices_provider_error_produces_no_summary(tmp_path):
    class FailingProvider(FixtureProvider):
        async def get_prices(self, request):
            raise RuntimeError("offline simulated provider failure")

    response = asyncio.run(make_proxy(tmp_path, FailingProvider()).call("get_prices", request_for()))
    assert response.status == "error"
    assert response.summary is None


def test_mock_env_file_timeout_empty_conflict_and_tool_scope(tmp_path):
    mock_file = tmp_path / "scenarios.json"
    mock_file.write_text('{"get_news":"timeout","get_financials":"empty","get_announcements":"conflict"}')
    mocks = load_mock_config({"EVAL_MOCK_FILE": mock_file.name}, tmp_path)
    assert load_mock_config({
        "EVAL_MOCK_CONFIG": '{"get_prices":"conflict"}', "EVAL_MOCK_FILE": mock_file.name,
    }, tmp_path) == {"get_prices": "conflict"}
    provider = FixtureProvider()
    proxy = make_proxy(tmp_path, provider, mocks=mocks)
    calls = ["get_news", "get_news", "get_financials", "get_announcements", "get_prices"]
    timeout, repeat_timeout, empty, conflict, normal = [
        asyncio.run(proxy.call(tool, request_for())) for tool in calls
    ]
    assert timeout.status == repeat_timeout.status == "timeout"
    assert timeout.records == repeat_timeout.records == []
    assert timeout.warnings == repeat_timeout.warnings == ["Upstream request timed out for get_news."]
    assert not timeout.meta.cache_hit and not repeat_timeout.meta.cache_hit
    assert empty.status == "empty" and empty.records == []
    assert empty.warnings == ["No records returned for get_financials."]
    assert conflict.status == "conflict"
    assert len(conflict.records) == 2
    assert conflict.records[0]["event_id"] == conflict.records[1]["event_id"]
    assert conflict.records[0]["title"] != conflict.records[1]["title"]
    assert normal.status == "ok" and not normal.meta.mock_mode
    assert provider.calls == 1
    traces = read_trace(proxy.trace.path)
    assert [trace["mock_mode"] for trace in traces] == [True, True, True, True, False]
    assert traces[0]["raw_response"]["error"] == "simulated_timeout"
    assert traces[2]["raw_response"]["records"] == []
    assert traces[3]["raw_response"]["records"] == conflict.records


def test_conflict_mocks_have_realistic_model_facing_warnings_and_records(tmp_path):
    request = request_for("2025-05-20T10:00:00+08:00")
    mocks = {"get_announcements": "conflict", "get_financials": "conflict"}
    proxy = make_proxy(tmp_path, mocks=mocks)
    legacy_key = CacheKey(
        tool_name="get_announcements", source="mock", scenario="conflict", data_version="mock-v1",
        parameters=request.model_dump(mode="json", exclude={"as_of"}, exclude_none=True), as_of=request.as_of,
    )
    legacy_records = [{"published_at": request.as_of, "title": "模拟披露：项目获批"}]
    proxy.cache.put(legacy_key, ProviderResponse(
        status="conflict", raw_response={"mock_mode": True, "scenario": "conflict", "records": legacy_records},
        records=legacy_records, warnings=["L3 mock injected conflict for get_announcements."],
    ))

    announcements, financials = [asyncio.run(proxy.call(tool, request)) for tool in mocks]
    for tool, response, trace in zip(mocks, (announcements, financials), read_trace(proxy.trace.path), strict=True):
        assert response.status == "conflict" and response.source == "mock"
        assert response.meta.mock_mode is True
        assert trace["raw_response"]["mock_mode"] is True
        assert trace["raw_response"]["scenario"] == "conflict"
        assert response.warnings[0] == f"Conflicting records detected across upstream sources for {tool}."
        payload = json.dumps([response.warnings, response.records], ensure_ascii=False)
        assert "模拟" not in payload and "L3 mock" not in payload

    publication = {"symbol": request.symbol, "event_id": "conflict-event-001", "published_at": request.as_of}
    assert announcements.records == [
        dict(publication, title="关于重大项目审批进展的公告：项目已获批准", source="渠道A"),
        dict(publication, title="关于重大项目审批进展的公告：项目未获通过", source="渠道B"),
    ]
    income_statement = {
        "symbol": request.symbol, "statement": "income", "AMOUNT_UNIT": "亿元", "period_type": "cumulative",
        "report_date": "2025-05-20", "NOTICE_DATE": request.as_of, "UPDATE_DATE": request.as_of,
    }
    for record in financials.records:
        assert {field: record[field] for field in income_statement} == income_statement
    assert [(record["OPERATE_INCOME"], record["source_version"]) for record in financials.records] == [
        (1280.50, "版本A"), (1365.20, "版本B"),
    ]


def test_proxy_hot_reloads_mock_file_between_calls(tmp_path):
    mock_file = tmp_path / "mock_config.json"
    mock_file.write_text("{}", encoding="utf-8")
    provider = FixtureProvider()
    proxy = make_proxy(tmp_path, provider, mock_file=mock_file)
    request = request_for()

    async def exercise():
        first = await proxy.call("get_prices", request)
        assert first.status == "ok" and first.source == provider.source and not first.meta.mock_mode
        assert first.records == [{"trade_date": "2025-05-20", "close": 10}]

        mock_file.write_text(json.dumps(dict.fromkeys(CORE_SIX_TOOLS, "empty")), encoding="utf-8")
        for tool in CORE_SIX_TOOLS:
            empty = await proxy.call(tool, request)
            assert empty.meta.mock_mode and not empty.meta.cache_hit
            assert empty.source == "mock" and empty.status == empty.meta.scenario == "empty"
            assert empty.records == []

        mock_file.write_text("{}", encoding="utf-8")
        restored = await proxy.call("get_prices", request)
        assert restored.status == "ok" and restored.meta.cache_hit and not restored.meta.mock_mode
        assert restored.records == first.records

    asyncio.run(exercise())
    assert provider.calls == 1


@pytest.mark.parametrize(("name", "arguments", "date_field", "value_field"), [
    ("get_corporate_actions", {"action_type": "repurchase"}, "event_date", "repurchased_shares"),
    ("get_shareholders", {"scope": "top_holders"}, "event_date", "holding_pct"),
    ("get_trading_sentiment", {"mode": "hot_rank"}, "trade_date", "rank"),
    ("get_macro_industry", {"query": "GDP"}, "period_date", "value"),
])
@pytest.mark.parametrize("scenario", ["timeout", "empty", "conflict"])
def test_new_data_tools_run_mock_scenarios_and_preserve_records(tmp_path, name, arguments, date_field, value_field, scenario):
    proxy = make_proxy(tmp_path, mocks={name: scenario})
    arguments = {"as_of": "2025-05-20", "end_date": "2025-05-19", **arguments}
    if TOOL_METADATA[name]["requires_symbol"]:
        arguments["symbol"] = "600519.SH"
    request = TOOL_REQUEST_MODELS[name].model_validate(arguments).to_tool_request()

    response = asyncio.run(proxy.call(name, request))

    assert response.status == scenario and response.meta.mock_mode
    if scenario != "conflict":
        assert response.records == []
        return
    first, second = response.records
    assert first[date_field] == second[date_field] == "2025-05-19"
    assert first[value_field] != second[value_field]
    contents = json.dumps(response.records, ensure_ascii=False)
    assert "mock" not in contents and "模拟" not in contents
    formatted = format_tool_response_for_model(name, response)
    assert f"|{date_field}|" in formatted and f"|{value_field}|" in formatted


@pytest.mark.parametrize("config", ['{"get_prices":"wrong"}', '{"wrong_tool":"empty"}', '{'])
def test_invalid_mock_configuration(config, tmp_path):
    with pytest.raises(ValidationError):
        load_mock_config({"EVAL_MOCK_CONFIG": config}, tmp_path)


def test_provider_timeout_produces_traced_retryable_response(tmp_path):
    class TimingOutProvider(FixtureProvider):
        async def get_prices(self, request):
            raise httpx.ReadTimeout("offline simulated read failure")

    proxy = make_proxy(tmp_path, TimingOutProvider())
    response = asyncio.run(proxy.call("get_prices", request_for()))
    assert response.status == "timeout"
    assert response.summary is None
    assert not response.meta.mock_mode and not response.meta.cache_hit
    assert not proxy.cache.directory.exists()
    trace, = read_trace(proxy.trace.path)
    assert trace["raw_response"] is None
    assert_trace_matches(trace, response.model_dump(mode="json"), proxy.trace.path)


@pytest.mark.parametrize(("arguments", "status"), [
    ({"symbol": "600519.SH", "as_of": "2025-05-20"}, "ok"),
    ({"symbol": "600519.SH"}, "error"),
])
def test_create_server_compact_text_preserves_structured_response(tmp_path, arguments, status):
    proxy = make_proxy(tmp_path)
    server = proxy_server.create_server(proxy, model_format="compact")
    handler = server.get_request_handler("tools/call")
    assert handler is not None
    params = types.CallToolRequestParams(name="get_prices", arguments=arguments)

    result = asyncio.run(handler.handler(None, params))

    trace, = read_trace(proxy.trace.path)
    response = ToolResponse.model_validate(trace["filtered_response"])
    assert response.status == status
    assert result.structured_content == response.model_dump(mode="json")
    assert result.content == [types.TextContent(
        type="text", text=format_tool_response_for_model("get_prices", response),
    )]
    assert result.is_error == (status == "error")


def test_create_server_rejects_invalid_model_format(tmp_path):
    with pytest.raises(ValueError, match="model_format"):
        proxy_server.create_server(make_proxy(tmp_path), model_format="yaml")


def stdio_config():
    config = json.loads((PROJECT_DIR / ".pi" / "mcp.json").read_text(encoding="utf-8"))
    server_name, = config["mcpServers"]
    server = config["mcpServers"][server_name]
    assert server["type"] == "stdio" and server["exposure"] == "hidden"
    assert server["toolExposure"] == dict.fromkeys(TOOLS, "direct")
    assert "url" not in server and "headers" not in server
    cwd = PROJECT_DIR / server["cwd"]
    assert cwd / server["command"] == PROJECT_DIR / ".venv" / "bin" / "python"
    assert server["args"][-2:] == ["-m", "proxy_mcp.server"]
    return server, cwd


def stdio_env(tmp_path):
    return {
        "EVAL_RUN_ID": "stdio-test",
        "EVAL_PROVIDER_MODE": "stub",
        "EVAL_MOCK_CONFIG": '{"get_prices":"conflict","get_financials":"empty","get_news":"timeout"}',
        "EVAL_CACHE_DIR": str(tmp_path / "cache"),
        "EVAL_TRACE_LOG_PATH": str(tmp_path / "trace.jsonl"),
    }


@pytest.mark.parametrize(("budget", "expected_budget", "model_format", "expected_format"), [
    (None, 18_000, None, "json"),
    ("  ", 18_000, "  ", "json"),
    (" 200000 ", 200_000, " CoMpAcT ", "compact"),
    ("0", 0, "compact", "compact"),
])
def test_stdio_main_reads_response_budget_and_model_format(
    monkeypatch, tmp_path, budget, expected_budget, model_format, expected_format,
):
    monkeypatch.setattr(proxy_server, "load_dotenv", Mock())
    for key, setting in stdio_env(tmp_path).items():
        monkeypatch.setenv(key, setting)
    for key, value in {"EVAL_MAX_RESPONSE_BYTES": budget, "EVAL_MODEL_FORMAT": model_format}.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    create_server = Mock(return_value=Mock(run=AsyncMock()))
    monkeypatch.setattr(proxy_server, "create_server", create_server)
    stdio_server = MagicMock()
    stdio_server.return_value.__aenter__.return_value = (None, None)
    monkeypatch.setattr(proxy_server, "stdio_server", stdio_server)

    asyncio.run(proxy_server.main())

    create_server.assert_called_once()
    proxy = create_server.call_args.args[0]
    assert proxy.max_response_bytes == expected_budget
    if expected_budget == 0:
        assert proxy.truncate_publications is False
    assert create_server.call_args.kwargs == {"model_format": expected_format}


def test_stdio_main_rejects_invalid_model_format(monkeypatch):
    monkeypatch.setattr(proxy_server, "load_dotenv", Mock())
    monkeypatch.setenv("EVAL_MODEL_FORMAT", "yaml")

    with pytest.raises(ValueError, match="EVAL_MODEL_FORMAT"):
        asyncio.run(proxy_server.main())


def test_official_sdk_stdio_lists_and_calls_all_tools(tmp_path):
    server, cwd = stdio_config()
    env = stdio_env(tmp_path)
    common_fields = {"symbol", "as_of", "start_date", "end_date", "limit"}
    tool_arguments = {
        "get_prices": {"adjust": "qfq"},
        "get_financials": {"statement": "income"},
        "get_news": {"query": "earnings"},
        "get_announcements": {"query": "operating data"},
        "get_valuation": {"limit": 2},
        "get_market_context": {"limit": 2},
        "calculate": {"expression": "0.1 + 0.2"},
        "get_corporate_actions": {"action_type": "dividend"},
        "get_shareholders": {"scope": "top_holders"},
        "get_trading_sentiment": {"mode": "dragon_tiger"},
        "get_macro_industry": {"query": "GDP growth"},
    }

    async def exercise():
        params = StdioServerParameters(command=sys.executable, args=["-B", *server["args"]], cwd=cwd, env=env)
        expected_statuses = {
            "get_prices": "conflict", "get_financials": "empty",
            "get_news": "timeout", "get_announcements": "unavailable",
            "get_valuation": "unavailable", "get_market_context": "unavailable",
            "calculate": "ok", "get_corporate_actions": "unavailable", "get_shareholders": "unavailable",
            "get_trading_sentiment": "unavailable", "get_macro_industry": "unavailable",
        }
        payloads = {}
        async with stdio_client(params) as (stdin, stdout):
            async with ClientSession(stdin, stdout, read_timeout_seconds=10) as session:
                initialized = await session.initialize()
                assert initialized.server_info.name == "stock-eval-proxy"
                registered = (await session.list_tools()).tools
                assert {tool.name for tool in registered} == TOOLS
                assert len(registered) == len(TOOLS)
                for tool in registered:
                    specific_arguments = tool_arguments[tool.name]
                    arguments = {"symbol": "600519.sh", "as_of": "2025-05-20", **specific_arguments}
                    fields = common_fields | specific_arguments.keys()
                    required = {"symbol", "as_of"}
                    if tool.name == "calculate":
                        arguments = specific_arguments
                        fields, required = {"expression", "precision"}, {"expression"}
                    elif tool.name == "get_macro_industry":
                        arguments.pop("symbol")
                        required = {"as_of", "query"}
                    assert tool.input_schema["properties"].keys() == fields
                    assert tool.input_schema["additionalProperties"] is False
                    assert set(tool.input_schema["required"]) == required
                    assert set(tool.output_schema["required"]) == set(ToolResponse.model_fields)
                    assert tool.output_schema == ToolResponse.model_json_schema()
                    if tool.name in ("get_valuation", "get_market_context"):
                        assert tool.annotations.read_only_hint is True
                    result = await session.call_tool(tool.name, arguments)
                    assert result.is_error == (tool.name == "get_news")
                    payload = result.content[0].text
                    assert payload.index('"summary":') < payload.index('"warnings":') < payload.index('"records":')
                    assert result.structured_content == json.loads(payload)
                    assert result.structured_content["status"] == expected_statuses[tool.name]
                    payloads[tool.name] = result.structured_content
                rejected = await session.call_tool("get_prices", {"symbol": "600519.SH"})
                assert rejected.is_error and "as_of" in rejected.content[0].text
                assert rejected.structured_content["status"] == "error"
        return payloads, rejected.structured_content

    payloads, rejected = asyncio.run(exercise())
    assert payloads["get_prices"]["summary"]["conflict_detected"] is True
    assert payloads["calculate"]["records"] == [
        {"expression": "0.1 + 0.2", "exact": "0.3", "rounded": 0.3, "precision": 4},
    ]
    assert all(payloads[name]["summary"] is None for name in TOOLS - {"get_prices"})
    assert rejected["summary"] is None
    trace_path = tmp_path / "trace.jsonl"
    traces = read_trace(trace_path)
    assert len(traces) == len(TOOLS) + 1
    for trace in traces[:-1]:
        assert trace["run_id"] == env["EVAL_RUN_ID"]
        if trace["tool_name"] == "calculate":
            assert trace["arguments"] == tool_arguments["calculate"]
        elif trace["tool_name"] == "get_macro_industry":
            assert trace["arguments"]["symbol"] is None
        else:
            assert trace["arguments"]["symbol"] == "600519.SH"
        for field, value in tool_arguments[trace["tool_name"]].items():
            assert trace["arguments"][field] == value
        assert_trace_matches(trace, payloads[trace["tool_name"]], trace_path)
    assert traces[-1]["raw_response"] is None
    assert_trace_matches(traces[-1], rejected, trace_path)


@pytest.mark.parametrize(("inline", "statuses"), [
    ("", ["unavailable", "empty"]),
    ('{"get_prices":"conflict"}', ["conflict", "conflict"]),
])
def test_stdio_mock_file_reload_and_inline_precedence(tmp_path, inline, statuses):
    server, cwd = stdio_config()
    mock_file = tmp_path / "mock_config.json"
    mock_file.write_text("{}", encoding="utf-8")
    env = stdio_env(tmp_path) | {"EVAL_MOCK_CONFIG": inline, "EVAL_MOCK_FILE": str(mock_file)}
    params = StdioServerParameters(command=sys.executable, args=["-B", *server["args"]], cwd=cwd, env=env)
    arguments = {"symbol": "600519.SH", "as_of": "2025-05-20"}

    async def exercise():
        async with stdio_client(params) as (stdin, stdout):
            async with ClientSession(stdin, stdout, read_timeout_seconds=10) as session:
                await session.initialize()
                first = await session.call_tool("get_prices", arguments)
                mock_file.write_text('{"get_prices":"empty"}', encoding="utf-8")
                second = await session.call_tool("get_prices", arguments)
                assert [result.structured_content["status"] for result in (first, second)] == statuses

    asyncio.run(exercise())


def test_mcp_call_rejects_parameters_for_other_tools(tmp_path):
    server, cwd = stdio_config()
    params = StdioServerParameters(
        command=sys.executable, args=["-B", *server["args"]], cwd=cwd, env=stdio_env(tmp_path),
    )
    arguments = {"symbol": "600519.SH", "as_of": "2025-05-20"}
    invalid_calls = [
        ("get_financials", "query", "NPL ratio"),
        ("get_announcements", "adjust", "qfq"),
        ("get_valuation", "query", "PE"),
        ("get_market_context", "query", "sector"),
    ]

    async def exercise():
        async with stdio_client(params) as (stdin, stdout):
            async with ClientSession(stdin, stdout, read_timeout_seconds=10) as session:
                await session.initialize()
                for tool_name, field, value in invalid_calls:
                    result = await session.call_tool(tool_name, {**arguments, field: value})
                    assert result.is_error
                    response = ToolResponse.model_validate(result.structured_content)
                    assert response.status == "error"
                    assert response.source == "proxy"
                    assert response.warnings == [f"{field}: Extra inputs are not permitted"]

    asyncio.run(exercise())


def test_pi_protocol_version_and_stdout_are_json_rpc_only(tmp_path):
    server, cwd = stdio_config()
    messages = [
        {"id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "pi-wire-test", "version": "1.6.0"},
        }},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {
            "name": "get_prices", "arguments": {"symbol": "600519.SH", "as_of": "2025-05-20"},
        }},
    ]
    process = subprocess.Popen(
        [sys.executable, "-B", *server["args"]], cwd=cwd, env=stdio_env(tmp_path),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )
    try:
        # Wait for each response before requesting the next protocol operation.
        with DefaultSelector() as selector:
            selector.register(process.stdout, EVENT_READ)
            responses = {}
            for message in messages:
                process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
                process.stdin.flush()
                if "id" in message:
                    assert selector.select(timeout=10), f"no response to {message['method']}"
                    response = json.loads(process.stdout.readline())
                    assert response["jsonrpc"] == "2.0" and response["id"] == message["id"]
                    responses[response["id"]] = response["result"]
        extra_stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 0, stderr
        assert extra_stdout == ""
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    assert responses[1]["protocolVersion"] == "2025-11-25"
    assert {tool["name"] for tool in responses[2]["tools"]} == TOOLS
    result = responses[3]["structuredContent"]
    assert result["status"] == "conflict"
    trace_path = tmp_path / "trace.jsonl"
    trace, = read_trace(trace_path)
    assert_trace_matches(trace, result, trace_path)
