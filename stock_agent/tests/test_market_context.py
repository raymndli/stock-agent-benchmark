import asyncio
from datetime import date, timedelta
from unittest.mock import AsyncMock, Mock, call

import akshare as ak
import pandas as pd
import pytest

from proxy_mcp.as_of_filter import filter_as_of
from proxy_mcp.cache import JsonCache
from proxy_mcp.mock_hooks import load_mock_config
from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.providers import router as provider_router
from proxy_mcp.providers.akshare_provider import AkShareProvider
from proxy_mcp.providers.base import ProviderResponse, StubProvider
from proxy_mcp.providers.router import RoutedProvider
from proxy_mcp.schemas import MarketContextRequest
from proxy_mcp.server import Proxy
from proxy_mcp.trace_logger import TraceLogger

TOOL = "get_market_context"
WIDE = ("000300.SH", "沪深300")
BOARD = ("000001.SH", "上证指数")
DAY = "2026-11-27"


def request_for(as_of="2026-11-29", symbol="600519.SH", **kwargs):
    return MarketContextRequest(symbol=symbol, as_of=as_of, **kwargs).to_tool_request()


def index_row(day=DAY, close=100, index=WIDE):
    return {
        "record_type": "benchmark_index", "index_code": index[0], "index_name": index[1],
        "trade_date": day, "open": close - 1, "high": close + 2, "low": close - 2, "close": close,
        "volume": 2000, "amount": 4000,
    }


def sector_row(**kwargs):
    return {
        "record_type": "sector_context", "sector_name": "白酒", "period_change_pct": 2.5,
        "window_start": "2026-11-23", "window_end": DAY, **kwargs,
    }


def sessions(count):
    last = date.fromisoformat(DAY)
    days = []
    for offset in range(count * 2):
        day = last - timedelta(days=offset)
        if day.weekday() < 5:
            days.append(day.isoformat())
    return list(reversed(days[:count]))


def snapshot(records, status="ok"):
    return ProviderResponse(records=records, raw_response=records, status=status)


def proxy_for(tmp_path, provider=None, records=None, status="ok", mocks=None, max_bytes=None):
    if provider is None:
        provider = StubProvider()
        if records is not None:
            provider.get_market_context = AsyncMock(return_value=snapshot(records, status))
    return Proxy(provider, JsonCache(tmp_path / "cache"), TraceLogger(tmp_path / "trace.jsonl"), "market-test",
                 mocks or {}, max_response_bytes=max_bytes)


def ak_rows(*days, amount=True):
    return pd.DataFrame([
        {"date": pd.Timestamp(day), "open": "99", "high": "101", "low": "98", "close": "100", "volume": "9",
         **({"amount": "700"} if amount else {})}
        for day in days
    ])


@pytest.mark.parametrize(("symbol", "index_code", "ak_symbol", "name"), [
    ("600519.sh", "000001.SH", "sh000001", "上证指数"),
    ("sz000001", "399001.SZ", "sz399001", "深证成指"),
    ("300750.SZ", "399006.SZ", "sz399006", "创业板指"),
    ("301001", "399006.SZ", "sz399006", "创业板指"),
    ("688981.SH", "000688.SH", "sh000688", "科创50"),
    ("689009.SH", "000688.SH", "sh000688", "科创50"),
    ("920002.BJ", "899050.BJ", "bj899050", "北证50"),
])
def test_akshare_matches_listing_board(monkeypatch, symbol, index_code, ak_symbol, name):
    tx = Mock(return_value=ak_rows(DAY))
    sina = Mock()
    monkeypatch.setattr(ak, "index_zh_daily_tx", tx)
    monkeypatch.setattr(ak, "index_zh_daily_sina", sina)

    response = asyncio.run(AkShareProvider().get_market_context(request_for(symbol=symbol)))

    tx.assert_has_calls([call(symbol="sh000300"), call(symbol=ak_symbol)], any_order=True)
    sina.assert_not_called()
    assert response.status == "ok"
    assert [(row["index_code"], row["index_name"]) for row in response.records] == [WIDE, (index_code, name)]
    assert response.records[0] == {
        "record_type": "benchmark_index", "index_code": WIDE[0], "index_name": WIDE[1],
        "trade_date": DAY, "open": 99, "high": 101, "low": 98, "close": 100, "volume": 9, "amount": 700,
    }


@pytest.mark.parametrize("board_available", [True, False])
def test_akshare_falls_back_per_index_when_primary_has_no_visible_rows(monkeypatch, board_available):
    tx = Mock(side_effect=lambda symbol: ak_rows(DAY if symbol == "sh000300" else "2026-11-30"))
    sina = Mock(return_value=ak_rows(DAY, amount=False)) if board_available else Mock(side_effect=ValueError)
    monkeypatch.setattr(ak, "index_zh_daily_tx", tx)
    monkeypatch.setattr(ak, "index_zh_daily_sina", sina)

    response = asyncio.run(AkShareProvider().get_market_context(request_for(symbol="688981.SH")))

    sina.assert_called_once_with(symbol="sh000688")
    assert response.status == "ok" and response.records[0]["index_code"] == WIDE[0]
    assert all(row["trade_date"] == DAY for row in response.records)
    assert any("科创50" in warning and "index_zh_daily_tx" in warning for warning in response.warnings)
    if board_available:
        assert len(response.records) == 2 and response.records[1]["amount"] is None
    else:
        assert len(response.records) == 1
        assert any("科创50" in warning and "missing" in warning for warning in response.warnings)


def test_market_pit_checks_dates_and_keeps_90_calendar_days():
    cutoff = date.fromisoformat("2026-11-29")
    lower = (cutoff - timedelta(days=89)).isoformat()
    before = (cutoff - timedelta(days=90)).isoformat()
    good_sector = sector_row()
    records = [
        index_row(before), index_row(lower), index_row(DAY), index_row("2026-11-29"),
        index_row("2026-11-30"), index_row(f"{DAY}T00:00:00"), good_sector,
        sector_row(window_end="2026-11-30"), sector_row(window_end=None),
        sector_row(window_start="2026-11-28"), sector_row(window_start=before),
    ]
    visible, notes = filter_as_of(TOOL, request_for(), records)
    assert visible == [records[1], records[2], records[3], good_sector]
    assert len(notes) == 5
    visible, _ = filter_as_of(TOOL, request_for(start_date="2026-11-25", end_date="2026-11-28"), records)
    assert visible == [records[2]]


@pytest.mark.parametrize(("limit", "count"), [(None, 5), (2, 2), (100, 60), (0, 0)])
def test_market_summary_uses_full_window_before_per_index_limit(tmp_path, limit, count):
    days = sessions(65)
    rows = [
        row for i, day in enumerate(days)
        for row in (index_row(day, 100 + i), index_row(day, 200 - i, BOARD))
    ]
    proxy = proxy_for(tmp_path, records=list(reversed(rows)))
    response = asyncio.run(proxy.call(TOOL, request_for(
        start_date=days[0], end_date="2026-12-01", limit=limit,
    )))

    assert response.status == "ok"
    assert response.summary["returned_records"] == count * 2
    assert response.summary["total_records"] == 130
    by_index = {item["index_code"]: item for item in response.summary["benchmarks"]}
    assert by_index[WIDE[0]] == {
        "index_code": WIDE[0], "index_name": WIDE[1], "total_records": 65,
        "actual_latest_trade_date": DAY, "date_aligned": False,
        "window_start_date": days[0], "window_end_date": DAY, "latest_close": 164, "prev_close": 163,
        "daily_change_pct": 0.6135, "period_change_pct": 64.0, "period_high": 166, "period_low": 98,
        "ma20": {"value": 154.5, "price_vs_ma": "above", "direction": "rising"},
    }
    assert by_index[BOARD[0]]["period_change_pct"] == -32
    assert by_index[BOARD[0]]["ma20"] == {"value": 145.5, "price_vs_ma": "below", "direction": "falling"}
    for index in (WIDE, BOARD):
        detail_days = [row["trade_date"] for row in response.records if row["index_code"] == index[0]]
        assert detail_days == list(reversed(days))[:count]
    assert sum("actual latest trade date" in warning for warning in response.warnings) == 2
    assert any("maximum of 60" in warning for warning in response.warnings) == (limit == 100)


def test_response_budget_keeps_recent_details_from_both_indices(tmp_path):
    rows = [index_row(day, index=index) for day in sessions(60) for index in (WIDE, BOARD)]
    proxy = proxy_for(tmp_path, records=rows, max_bytes=3000)
    response = asyncio.run(proxy.call(TOOL, request_for(start_date=rows[0]["trade_date"], limit=60)))
    assert len(response.model_dump_json().encode()) <= 3000
    wide_days, board_days = [
        [row["trade_date"] for row in response.records if row["index_code"] == index[0]]
        for index in (WIDE, BOARD)
    ]
    assert wide_days[0] == board_days[0] == DAY
    assert 0 <= len(wide_days) - len(board_days) <= 1
    assert response.summary["total_records"] == 120
    assert response.summary["returned_records"] == len(response.records)


@pytest.mark.parametrize("upstream_status", ["ok", "conflict"])
def test_market_conflict_withholds_summary_even_if_conflict_rows_are_trimmed(tmp_path, upstream_status):
    old = index_row("2026-11-20")
    rows = [old, index_row(), index_row(index=BOARD)]
    if upstream_status == "ok":
        rows.append({**old, "close": 999})
    response = asyncio.run(proxy_for(tmp_path, records=rows, status=upstream_status).call(
        TOOL, request_for(limit=1),
    ))
    assert response.status == "conflict" and len(response.records) == 2
    assert response.summary["conflict_detected"] is True
    assert "benchmarks" not in response.summary
    assert bool(response.summary["conflicts"]) == (upstream_status == "ok")
    assert any("withheld" in warning for warning in response.warnings)


def test_eastmoney_adds_verified_sector_rows_and_formatter_shows_them(tmp_path, monkeypatch):
    monkeypatch.setenv("EASTMONEY_API_KEY", "offline-key")
    router = RoutedProvider()
    main = [index_row(), index_row(index=BOARD)]
    router.akshare.get_market_context = AsyncMock(return_value=snapshot(main))
    router.eastmoney.client.call_tool = AsyncMock(return_value={"structuredContent": {"data": [{
        "columns": ["板块名称", "区间起始日", "区间截止日", "区间涨跌幅（%）"],
        "items": [
            ["白酒", "2026-11-23", DAY, "2.5%"],
            ["未来板块", "2026-11-23", "2026-11-30", 9999],
            ["未核实板块", "2026-11-23", None, 8888],
        ],
    }]}})
    response = asyncio.run(proxy_for(tmp_path, router).call(
        TOOL, request_for(DAY, start_date="2026-11-23", end_date="2026-12-01"),
    ))
    name, arguments = router.eastmoney.client.call_tool.call_args.args
    assert name == "mx_index_block_finance_data"
    assert "600519.SH" in arguments["query"]
    assert f"从 2026-11-23 到 {DAY}" in arguments["query"] and "2026-12-01" not in arguments["query"]
    assert response.status == "ok" and response.source == "akshare"
    assert response.records == [*main, sector_row()]
    assert response.summary["sector_context"] == [sector_row()]
    assert all(item["date_aligned"] for item in response.summary["benchmarks"])
    assert response.summary["benchmarks"][0]["ma20"]["direction"] == "insufficient_sample"
    assert len(response.warnings) == 2
    text = format_tool_response_for_model(TOOL, response)
    header = "|index_code|index_name|trade_date|close|open|high|low|volume|amount|"
    assert text.index(header) < text.index("|000300.SH|沪深300|") < text.index("### sector_context")
    assert f"- 白酒 (2026-11-23 to {DAY}) | period_change_pct=2.5%" in text
    assert "9999" not in text and "8888" not in text


@pytest.mark.parametrize("scenario", ["unconfigured", "error", "timeout"])
def test_eastmoney_failure_leaves_akshare_result_intact(tmp_path, monkeypatch, scenario):
    if scenario == "unconfigured":
        monkeypatch.delenv("EASTMONEY_API_KEY", raising=False)
    else:
        monkeypatch.setenv("EASTMONEY_API_KEY", "offline-key")
    main = [index_row()]
    router = RoutedProvider()
    router.akshare.get_market_context = AsyncMock(return_value=snapshot(main))

    async def sector(*_):
        if scenario == "error":
            raise ValueError("offline failure")
        assert router.akshare.get_market_context.await_count == 1
        await asyncio.Event().wait()

    router.eastmoney.get_market_context = AsyncMock(side_effect=sector)
    monkeypatch.setattr(provider_router, "MARKET_SECTOR_TIMEOUT_SECONDS", 0.01)
    response = asyncio.run(proxy_for(tmp_path, router).call(TOOL, request_for(DAY)))

    assert response.status == "ok" and response.records == main
    assert "sector_context" not in response.summary
    if scenario == "unconfigured":
        router.eastmoney.get_market_context.assert_not_awaited()
        assert response.warnings == []
    else:
        router.eastmoney.get_market_context.assert_awaited_once()
        message = "timed out" if scenario == "timeout" else "failed"
        assert any("Eastmoney" in warning and message in warning for warning in response.warnings)


@pytest.mark.parametrize("scenario", ["timeout", "empty", "conflict", "unavailable"])
def test_market_mock_and_stub(tmp_path, scenario):
    env = {} if scenario == "unavailable" else {"EVAL_MOCK_CONFIG": f'{{"{TOOL}":"{scenario}"}}'}
    mocks = load_mock_config(env, tmp_path)
    response = asyncio.run(proxy_for(tmp_path, mocks=mocks).call(TOOL, request_for(end_date=DAY)))
    assert response.status == scenario
    assert response.meta.mock_mode == bool(mocks)
    if scenario == "conflict":
        assert response.summary["conflict_detected"] is True
        assert [row["trade_date"] for row in response.records] == [DAY, DAY]
    else:
        assert response.summary is None and response.records == []
