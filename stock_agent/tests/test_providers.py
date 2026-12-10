import asyncio
import json
import sys
from datetime import date
from unittest.mock import AsyncMock, Mock, call

import akshare as ak
import httpx
import pandas as pd
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from pydantic import ValidationError

from proxy_mcp.cache import JsonCache
from proxy_mcp.providers import router as provider_router
from proxy_mcp.providers.akshare_provider import AkShareProvider
from proxy_mcp.providers.base import ProviderResponse
from proxy_mcp.providers.eastmoney_provider import EASTMONEY_URL, EastmoneyProvider
from proxy_mcp.providers.hithink_provider import HITHINK_URL, HithinkProvider
from proxy_mcp.providers.mcp_http import McpHttpClient
from proxy_mcp.providers.router import RoutedProvider
from proxy_mcp.providers.wind_provider import WIND_URL, WindProvider
from proxy_mcp.schemas import ToolRequest
from proxy_mcp.server import PROJECT_DIR, Proxy
from proxy_mcp.trace_logger import TraceLogger

DAY = "2026-11-20"
SYMBOL = "600519.SH"

# Trimmed to one row from the captured structuredContent, preserving its field names and units.
HITHINK_PRICES = {
    "code": 0, "message": "success", "data": {
        "thscode": SYMBOL, "timestamp": 1795104000000, "adjust": "none", "interval": "1d",
        "item": [{
            "date_ms": 1795104000000, "volume": 6722940, "turnover": 9796311852.38,
            "open_price": 1450.89, "high_price": 1489.09, "low_price": 1423.9, "close_price": 1485.75,
        }],
    },
}
ARTICLE_COLUMNS = ["标题", "摘要", "发布时间", "来源", "跳转链接", "代码", "信息类型", "权威度"]
# The capture contains this announcement table shape. News and finance below use mock rows.
NOTICE = [
    "贵州茅台:贵州茅台关于召开2026年第三季度业绩说明会的公告", "会议通知", "2026-11-03 00:16:59", "",
    "https://pdf.dfcfw.com/pdf/H2_AN202611021831320924_1.pdf", "AN202611021831320924", "NOTICE", "",
]
NEWS = ["新闻", "摘要", "2026-11-20 09:30:00", "媒体", "https://example.test/news", "news-id", "NEWS", ""]
FINANCE = {
    "data": [{
        "columns": ["证券代码", "报表类型", "报告期", "公告日期", "更新日期", "报告口径", "营业收入"],
        "items": [
            [SYMBOL, "利润表", "2026-09-30", "2026-10-31", "2026-11-01", "单季度", 100],
            [SYMBOL, "利润表", "2026-06-30", None, "2026-09-01", "累计", 200],
            ["000001.SZ", "利润表", "2026-09-30", "2026-10-31", "2026-11-01", "单季度", 999],
        ],
    }],
}


@pytest.fixture(autouse=True)
def clear_credentials(monkeypatch):
    for variable in ("HITHINK_API_KEY", "EASTMONEY_API_KEY", "WIND_API_TOKEN"):
        monkeypatch.delenv(variable, raising=False)


def request_for(as_of=DAY, **kwargs):
    return ToolRequest(symbol=kwargs.pop("symbol", SYMBOL), as_of=as_of, **kwargs)


def proxy_for(tmp_path, provider, mocks=None):
    return Proxy(provider, JsonCache(tmp_path / "cache"), TraceLogger(tmp_path / "trace.jsonl"),
                 "provider-test", mocks or {})


def text_result(payload):
    return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], "isError": False}


def articles(*items):
    return text_result({"data": [{"columns": ARTICLE_COLUMNS, "items": list(items)}]})


def mocked_mcp(monkeypatch, service, reply, *, use_sse=False, wind_auth=None):
    token = authorization = f"mock-{service}-key"
    auth_prefix = ""
    if service == "hithink":
        url, header, env, version = HITHINK_URL, "X-api-key", "HITHINK_API_KEY", "2025-06-18"
    elif service == "wind":
        url, header, env, version = WIND_URL, "Authorization", "WIND_API_TOKEN", "2025-11-25"
        token, authorization = wind_auth or ("mock-wind-key", "Bearer mock-wind-key")
        auth_prefix = "Bearer "
    else:
        url, header, env, version = EASTMONEY_URL, "em_api_key", "EASTMONEY_API_KEY", "2025-11-25"
    monkeypatch.setenv(env, token)
    methods, calls = [], []

    def respond(request):
        assert str(request.url) == url
        assert request.headers[header] == authorization
        assert request.headers["accept"] == "application/json, text/event-stream"
        if request.method == "DELETE":
            assert request.headers["Mcp-Session-Id"] == "offline-session"
            methods.append("DELETE")
            return httpx.Response(204)

        body = json.loads(request.content)
        method = body["method"]
        methods.append(method)
        assert body["jsonrpc"] == "2.0"
        if method == "initialize":
            assert "Mcp-Session-Id" not in request.headers
            assert "MCP-Protocol-Version" not in request.headers
            assert body["params"]["protocolVersion"] == "2025-11-25"
            return httpx.Response(200, headers={"Mcp-Session-Id": "offline-session"}, json={
                "jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": version},
            })

        assert request.headers["Mcp-Session-Id"] == "offline-session"
        assert request.headers["MCP-Protocol-Version"] == version
        if method == "notifications/initialized":
            assert "id" not in body
            if service == "hithink":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": None,
                                                "result": {"_notification_handled": True}})
            return httpx.Response(202)

        assert method == "tools/call"
        calls.append(body["params"])
        result = reply(body["params"])
        if isinstance(result, httpx.Response):
            return result
        envelope = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        if not use_sse:
            return httpx.Response(200, json=envelope)
        event = json.dumps(envelope, ensure_ascii=False)
        return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, text=(
            ": keepalive\n\nid: priming\ndata:\n\n"
            'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
            f"event: message\ndata: {{\ndata: {event[1:]}\n\n"
        ))

    transport = httpx.MockTransport(respond)
    return McpHttpClient(url, header, env, auth_prefix=auth_prefix, transport=transport), methods, calls


def test_optional_request_fields_and_extra_forbid():
    request = request_for(adjust="qfq", statement="income", query="分红", limit=2)
    assert (request.adjust, request.statement, request.query, request.limit) == ("qfq", "income", "分红", 2)
    assert request_for().limit is None
    for values in ({"adjust": "forward"}, {"statement": "quarterly"}, {"limit": -1}, {"extra_field": 1}):
        with pytest.raises(ValidationError):
            request_for(**values)


@pytest.mark.parametrize("adjust,upstream_adjust", [("none", "none"), ("qfq", "forward"), ("hfq", "backward")])
def test_hithink_real_price_shape_and_mcp_session(monkeypatch, adjust, upstream_adjust):
    payload = {**HITHINK_PRICES, "data": {**HITHINK_PRICES["data"], "adjust": upstream_adjust}}
    client, methods, calls = mocked_mcp(
        monkeypatch, "hithink", lambda _: {**text_result(payload), "structuredContent": payload},
    )
    response = asyncio.run(HithinkProvider(client).get_prices(
        request_for(symbol="sh600519", start_date=DAY, end_date="2026-11-21", adjust=adjust),
    ))
    assert methods == ["initialize", "notifications/initialized", "tools/call", "DELETE"]
    assert calls == [{"name": "get_a_share_prices_historical", "arguments": {
        "thscode": SYMBOL, "start": 1795104000000, "end": 1795190399999, "interval": "1d", "adjust": upstream_adjust,
    }}]
    assert response.status == "ok" and response.source == "hithink"
    assert response.raw_response["structuredContent"] == payload
    assert response.records == [{
        "trade_date": DAY, "open": 1450.89, "high": 1489.09, "low": 1423.9, "close": 1485.75,
        "volume": 6722940, "amount": 9796311852.38, "adjust": adjust,
    }]


def test_expired_mcp_session_reinitializes_once(monkeypatch):
    upstream = Mock(side_effect=[httpx.Response(404), text_result(HITHINK_PRICES)])
    client, methods, calls = mocked_mcp(monkeypatch, "hithink", upstream)
    response = asyncio.run(HithinkProvider(client).get_prices(request_for()))
    assert response.status == "ok" and response.source == "hithink"
    assert calls[0] == calls[1]
    assert methods == ["initialize", "notifications/initialized", "tools/call"] * 2 + ["DELETE"]


def test_eastmoney_notice_date_precision_and_limit(monkeypatch, tmp_path):
    same_day = ["仅日期", "摘要", DAY, "", None, "same-day", "NOTICE", ""]
    earlier = ["早一日", "摘要", "2026-11-19", "", None, "earlier", "NOTICE", ""]
    invalid = ["日期错误", "", "2026-02-31", "", None, "invalid", "NOTICE", ""]
    missing = ["缺时间", "", None, "", None, "missing", "NOTICE", ""]
    client, methods, calls = mocked_mcp(
        monkeypatch, "eastmoney", lambda _: articles(same_day, earlier, NOTICE, invalid, missing), use_sse=True,
    )
    proxy = proxy_for(tmp_path, RoutedProvider(eastmoney=EastmoneyProvider(client)))
    full_day = asyncio.run(proxy.call("get_announcements", request_for(query="业绩说明会")))
    intraday = asyncio.run(proxy.call("get_announcements", request_for(f"{DAY}T10:00:00", limit=1)))
    assert full_day.status == intraday.status == "ok"
    assert full_day.source == intraday.source == "eastmoney"
    assert [row["event_id"] for row in full_day.records] == ["same-day", "earlier", NOTICE[5]]
    assert full_day.records[2]["published_at"] == "2026-11-03T00:16:59+08:00"
    assert full_day.records[2]["url"] == NOTICE[4]
    assert [row["event_id"] for row in intraday.records] == ["earlier"]
    assert sum("date-only" in warning for warning in full_day.warnings) == 2
    assert sum("could not be verified" in warning for warning in full_day.warnings) == 2
    assert any("has no time to verify the cutoff" in warning for warning in intraday.warnings)
    assert methods == ["initialize", "notifications/initialized", "tools/call", "DELETE"] * 2
    assert calls[0]["name"] == "mx_finance_search_notice"
    assert set(calls[0]["arguments"]) == {"query"}
    assert "业绩说明会" in calls[0]["arguments"]["query"] and SYMBOL in calls[0]["arguments"]["query"]


def test_eastmoney_news_precedes_akshare(monkeypatch, tmp_path):
    def mock_news(_):
        return articles(NEWS)

    client, _, calls = mocked_mcp(monkeypatch, "eastmoney", mock_news)
    sdk = Mock(side_effect=AssertionError("AkShare must not run with usable Eastmoney news"))
    monkeypatch.setattr(ak, "stock_news_em", sdk)
    proxy = proxy_for(tmp_path, RoutedProvider(eastmoney=EastmoneyProvider(client)))
    response = asyncio.run(proxy.call("get_news", request_for()))
    assert response.source == "eastmoney" and response.status == "ok"
    assert response.records[0]["published_at"] == "2026-11-20T09:30:00+08:00"
    assert response.records[0]["source"] == "媒体"
    assert calls[0]["name"] == "mx_finance_search_news"
    sdk.assert_not_called()


def test_eastmoney_financial_fallback_after_akshare_empty(monkeypatch, tmp_path):
    sdk = Mock(return_value=pd.DataFrame())
    monkeypatch.setattr(ak, "stock_profit_sheet_by_report_em", sdk)
    client, _, calls = mocked_mcp(monkeypatch, "eastmoney", lambda _: text_result(FINANCE))
    proxy = proxy_for(tmp_path, RoutedProvider(eastmoney=EastmoneyProvider(client)))
    response = asyncio.run(proxy.call("get_financials", request_for(statement="income")))
    sdk.assert_called_once_with(symbol="SH600519")
    assert response.status == "ok" and response.source == "eastmoney"
    row, = response.records
    assert row["REPORT_DATE"] == "2026-09-30" and row["NOTICE_DATE"] == "2026-10-31"
    assert row["UPDATE_DATE"] == "2026-11-01" and row["period_type"] == "single_quarter"
    assert row["营业收入"] == 100
    assert any("NOTICE_DATE could not be verified" in warning for warning in response.warnings)
    assert calls[0]["name"] == "mx_ashare_finance_data"
    query = calls[0]["arguments"]["query"]
    assert f"{SYMBOL} 截至 {DAY} 已披露的利润表。" in query
    assert "报告期不早于" not in query and "报告期不晚于" not in query


@pytest.mark.parametrize(("bounds", "report_range"), [
    ({"start_date": "2026-06-30"}, "报告期不早于 2026-06-30。"),
    ({"end_date": "2026-09-30"}, "报告期不晚于 2026-09-30。"),
    ({"start_date": "2026-06-30", "end_date": "2026-09-30"}, "报告期不早于 2026-06-30 且不晚于 2026-09-30。"),
])
def test_eastmoney_financial_query_separates_report_range_and_disclosure_cutoff(monkeypatch, bounds, report_range):
    client, _, calls = mocked_mcp(monkeypatch, "eastmoney", lambda _: text_result(FINANCE))
    request = request_for(f"{DAY}T10:30", statement="income", **bounds)
    response = asyncio.run(EastmoneyProvider(client).get_financials(request))

    assert response.status == "ok"
    call, = calls
    assert call["name"] == "mx_ashare_finance_data"
    query = call["arguments"]["query"]
    assert f"{SYMBOL} 截至 {request.as_of} 已披露的利润表。{report_range}" in query


@pytest.mark.parametrize("feed", ["em", "tx", "sina"])
def test_akshare_prices_units_adjust_and_fallback(monkeypatch, feed):
    em = pd.DataFrame({"日期": [date.fromisoformat(DAY)], "开盘": [10], "最高": [12], "最低": [8], "收盘": [9],
                       "成交量": [120], "成交额": [100_000]})
    generic = pd.DataFrame({"date": [date.fromisoformat(DAY)], "open": [10], "high": [12], "low": [8],
                            "close": [9], "volume": [12_000], "amount": [100_000]})
    endpoints = {
        "em": Mock(return_value=em) if feed == "em" else Mock(side_effect=ConnectionError("test")),
        "tx": Mock(return_value=generic if feed == "tx" else pd.DataFrame()),
        "sina": Mock(return_value=generic),
    }
    for key, sdk in endpoints.items():
        monkeypatch.setattr(ak, f"stock_zh_a_hist_{key}", sdk)
    response = asyncio.run(AkShareProvider().get_prices(
        request_for(symbol="000001.sz", end_date="2026-11-21", start_date=DAY, adjust="hfq"),
    ))
    dates = {"start_date": "20261120", "end_date": "20261120", "adjust": "hfq"}
    endpoints["em"].assert_called_once_with(symbol="000001", period="daily", **dates)
    if feed != "em":
        endpoints["tx"].assert_called_once_with(symbol="sz000001", **dates)
    else:
        endpoints["tx"].assert_not_called()
    if feed == "sina":
        endpoints["sina"].assert_called_once_with(symbol="sz000001", period="daily", **dates)
        assert any("hist_tx" in warning for warning in response.warnings)
    else:
        endpoints["sina"].assert_not_called()
    assert response.status == "ok" and response.source == f"akshare:stock_zh_a_hist_{feed}"
    assert response.records == [{"trade_date": DAY, "open": 10, "high": 12, "low": 8, "close": 9,
                                 "volume": 12_000, "amount": 100_000, "adjust": "hfq"}]


def test_akshare_financials_three_reports_and_as_of_metadata(monkeypatch, tmp_path):
    frame = pd.DataFrame([
        {"REPORT_DATE": "2026-09-30 00:00:00", "NOTICE_DATE": "2026-10-31 00:00:00",
         "UPDATE_DATE": f"{DAY} 00:00:00", "value": 123},
        {"REPORT_DATE": "2026-06-30 00:00:00", "NOTICE_DATE": "2026-08-15 00:00:00",
         "UPDATE_DATE": None, "value": 456},
    ])
    sources = ("stock_balance_sheet_by_report_em", "stock_profit_sheet_by_report_em",
               "stock_cash_flow_sheet_by_report_em")
    for endpoint in sources:
        monkeypatch.setattr(ak, endpoint, Mock(return_value=frame))
    proxy = proxy_for(tmp_path, RoutedProvider())
    response = asyncio.run(proxy.call("get_financials", request_for(f"{DAY}T12:00:00", symbol="SZ000001")))
    assert response.status == "ok"
    assert response.source == "akshare:financials"
    assert {row["statement"] for row in response.records} == {"balance", "income", "cashflow"}
    for endpoint in sources:
        getattr(ak, endpoint).assert_called_once_with(symbol="SZ000001")
    for row in response.records:
        assert row["period_type"] == "cumulative" and row["symbol"] == "000001.SZ"
        if row["REPORT_DATE"] == "2026-09-30":
            assert row["NOTICE_DATE"] == "2026-10-31" and row["UPDATE_DATE"] == DAY
            assert row["values_withheld"] and "value" not in row
        else:
            assert row["UPDATE_DATE"] is None and row["value"] == 456


@pytest.mark.parametrize("eastmoney_status", ["missing-key", "http-error", "business-error", "only-future"])
def test_news_falls_back_to_normalized_akshare(monkeypatch, tmp_path, eastmoney_status):
    sdk_news = Mock(return_value=pd.DataFrame([{
        "新闻标题": "AkShare 新闻", "发布时间": f"{DAY} 09:15:00",
        "新闻链接": "https://example.test/akshare", "文章来源": "资讯社",
    }]))
    monkeypatch.setattr(ak, "stock_news_em", sdk_news)
    eastmoney = EastmoneyProvider()
    if eastmoney_status != "missing-key":
        def reply(_):
            if eastmoney_status == "http-error":
                return httpx.Response(503)
            if eastmoney_status == "business-error":
                return text_result({"data": [], "message": "请求失败：服务异常"})
            return articles([*NEWS[:2], "2026-11-21 09:00:00", *NEWS[3:]])

        client, _, _ = mocked_mcp(monkeypatch, "eastmoney", reply)
        eastmoney = EastmoneyProvider(client)
    proxy = proxy_for(tmp_path, RoutedProvider(eastmoney=eastmoney))
    response = asyncio.run(proxy.call("get_news", request_for()))
    sdk_news.assert_called_once_with(symbol="600519")
    assert response.status == "ok" and response.source == "akshare:stock_news_em"
    assert response.records == [{"title": "AkShare 新闻", "published_at": f"{DAY}T09:15:00+08:00",
                                 "url": "https://example.test/akshare", "source": "资讯社"}]
    expected = {
        "missing-key": "EASTMONEY_API_KEY", "http-error": "HTTP 503",
        "business-error": "could not complete the query", "only-future": "no complete usable",
    }
    assert any(expected[eastmoney_status] in warning for warning in response.warnings)


@pytest.mark.parametrize("hithink_failure", ["error", "empty"])
def test_hithink_fallback_source_survives_cache_and_mock_isolation(monkeypatch, tmp_path, hithink_failure):
    payload = {"code": 5} if hithink_failure == "error" else {"code": 0, "data": {"item": []}}
    client, _, calls = mocked_mcp(monkeypatch, "hithink", lambda _: text_result(payload))
    sdk = Mock(return_value=pd.DataFrame([{
        "日期": DAY, "开盘": 10, "最高": 12, "最低": 8, "收盘": 9, "成交量": 1, "成交额": 1000,
    }]))
    monkeypatch.setattr(ak, "stock_zh_a_hist_em", sdk)
    router = RoutedProvider(hithink=HithinkProvider(client))
    proxy = proxy_for(tmp_path, router)
    mocked_proxy = proxy_for(tmp_path, router, mocks={"get_prices": "conflict"})
    first = asyncio.run(proxy.call("get_prices", request_for()))
    cached = asyncio.run(proxy.call("get_prices", request_for()))
    mocked = asyncio.run(mocked_proxy.call("get_prices", request_for()))
    assert first.source == cached.source == "akshare:stock_zh_a_hist_em"
    assert first.status == cached.status == "ok"
    assert not first.meta.cache_hit and cached.meta.cache_hit
    assert mocked.source == "mock" and mocked.status == "conflict"
    assert len(calls) == 1 and sdk.call_count == 1
    traces = [json.loads(line) for line in proxy.trace.path.read_text(encoding="utf-8").splitlines()]
    assert traces[1]["filtered_response"]["source"] == cached.source
    assert traces[1]["raw_response"][0]["成交量"] == 1


def test_hithink_wins_and_missing_key_skips_remote(monkeypatch, tmp_path):
    client, _, calls = mocked_mcp(monkeypatch, "hithink", lambda _: text_result(HITHINK_PRICES))
    sdk = Mock(return_value=pd.DataFrame([{
        "日期": DAY, "开盘": 10, "最高": 12, "最低": 8, "收盘": 9, "成交量": 1, "成交额": 1000,
    }]))
    monkeypatch.setattr(ak, "stock_zh_a_hist_em", sdk)
    proxy = proxy_for(tmp_path, RoutedProvider(hithink=HithinkProvider(client)))
    keyed = asyncio.run(proxy.call("get_prices", request_for()))
    assert keyed.status == "ok" and keyed.source == "hithink"
    sdk.assert_not_called()
    monkeypatch.delenv("HITHINK_API_KEY")
    no_key = asyncio.run(proxy.call("get_prices", request_for()))
    assert no_key.status == "ok" and no_key.source == "akshare:stock_zh_a_hist_em"
    assert not no_key.meta.cache_hit and len(calls) == 1 and sdk.call_count == 1


def test_akshare_valuation_primary_normalizes_all_fields_and_routes_only_to_akshare(monkeypatch, tmp_path):
    dated = {
        "数据日期": date.fromisoformat(DAY), "当日收盘价": "90.25", "当日涨跌幅": -1.25, "总市值": 9_025_000,
        "流通市值": 7_220_000, "总股本": 100_000, "流通股本": 80_000, "PE(TTM)": -15,
        "PE(静)": 18.25, "市净率": 1.25, "市销率": 2.75, "市现率": 6.5, "PEG值": float("nan"),
    }
    primary = Mock(return_value=pd.DataFrame([dated, {**dated, "数据日期": "2026-11-23", "PE(TTM)": 999}]))
    baidu = Mock(side_effect=AssertionError("unexpected fallback"))
    monkeypatch.setattr(ak, "stock_value_em", primary)
    monkeypatch.setattr(ak, "stock_zh_valuation_baidu", baidu)
    router = RoutedProvider()
    monkeypatch.setenv("HITHINK_API_KEY", "test-key")
    monkeypatch.setenv("EASTMONEY_API_KEY", "test-key")
    hithink = AsyncMock(side_effect=AssertionError("unexpected Hithink route"))
    eastmoney = AsyncMock(side_effect=AssertionError("unexpected Eastmoney MCP route"))
    wind = AsyncMock(side_effect=AssertionError("unexpected Wind MCP route"))
    monkeypatch.setattr(router.hithink, "get_valuation", hithink)
    monkeypatch.setattr(router.eastmoney, "get_valuation", eastmoney)
    monkeypatch.setattr(router.wind, "get_valuation", wind)

    proxy = proxy_for(tmp_path, router)
    response = asyncio.run(proxy.call("get_valuation", request_for()))

    assert response.status == "ok" and response.source == "akshare:stock_value_em"
    assert response.meta.data_version.endswith("/wind-0")
    assert response.records == [{
        "trade_date": DAY, "close": 90.25, "daily_change_pct": -1.25, "total_market_cap": 9_025_000,
        "circulating_market_cap": 7_220_000, "total_shares": 100_000, "circulating_shares": 80_000,
        "pe_ttm": -15, "pe_static": 18.25, "pb": 1.25, "ps_ttm": 2.75, "pcf_ttm": 6.5, "peg": None,
    }]
    trace = json.loads(proxy.trace.path.read_text(encoding="utf-8"))
    assert trace["raw_response"][1]["PE(TTM)"] == 999
    primary.assert_called_once_with(symbol="600519")
    baidu.assert_not_called()
    hithink.assert_not_awaited()
    eastmoney.assert_not_awaited()
    wind.assert_not_awaited()


@pytest.mark.parametrize("failure", ["timeout", "empty", "undated"])
def test_akshare_valuation_falls_back_to_dated_baidu_series(monkeypatch, tmp_path, failure):
    primary = {
        "timeout": Mock(side_effect=TimeoutError),
        "empty": Mock(return_value=pd.DataFrame()),
        "undated": Mock(return_value=pd.DataFrame([{"PE(TTM)": 999, "市净率": 999}])),
    }[failure]
    feeds = {
        "市盈率(TTM)": pd.DataFrame([
            {"date": DAY, "value": 12}, {"date": "2026-11-18", "value": "10.5"}, {"date": None, "value": 99},
        ]),
        "市净率": pd.DataFrame([
            {"date": date(2026, 11, 19), "value": 1.1}, {"date": date.fromisoformat(DAY), "value": 1.2},
            {"date": date(2026, 11, 23), "value": 999}, {"date": "2026-02-30", "value": 999},
        ]),
    }
    baidu = Mock(side_effect=lambda *, symbol, indicator, period: feeds[indicator])
    monkeypatch.setattr(ak, "stock_value_em", primary)
    monkeypatch.setattr(ak, "stock_zh_valuation_baidu", baidu)

    response = asyncio.run(proxy_for(tmp_path, RoutedProvider()).call("get_valuation", request_for()))

    primary.assert_called_once_with(symbol="600519")
    baidu.assert_has_calls([
        call(symbol="600519", indicator="市盈率(TTM)", period="全部"),
        call(symbol="600519", indicator="市净率", period="全部"),
    ], any_order=True)
    assert baidu.call_count == 2
    assert response.status == "ok" and response.source == "akshare:stock_zh_valuation_baidu"
    assert response.records == [
        {"trade_date": "2026-11-18", "pe_ttm": 10.5, "pb": None},
        {"trade_date": "2026-11-19", "pe_ttm": None, "pb": 1.1},
        {"trade_date": DAY, "pe_ttm": 12, "pb": 1.2},
    ]
    assert response.summary["latest"]["close"] is None
    assert any("stock_value_em" in warning for warning in response.warnings)
    assert any("PE-TTM and PB only" in warning for warning in response.warnings)


def test_akshare_valuation_baidu_preserves_duplicate_dates_for_conflict_detection(monkeypatch, tmp_path):
    monkeypatch.setattr(ak, "stock_value_em", Mock(side_effect=RuntimeError))

    def baidu(*, symbol, indicator, period):
        values = [11, 18] if indicator == "市盈率(TTM)" else [1.5]
        return pd.DataFrame({"date": [DAY] * len(values), "value": values})

    monkeypatch.setattr(ak, "stock_zh_valuation_baidu", baidu)
    response = asyncio.run(proxy_for(tmp_path, RoutedProvider()).call("get_valuation", request_for()))

    assert response.status == "conflict"
    assert response.summary["conflict_dates"] == [DAY]
    assert "history_percentiles" not in response.summary


def test_akshare_valuation_can_return_one_dated_ratio_when_other_fails(monkeypatch):
    monkeypatch.setattr(ak, "stock_value_em", Mock(side_effect=RuntimeError))

    def baidu(*, symbol, indicator, period):
        if indicator == "市盈率(TTM)":
            raise TimeoutError
        return pd.DataFrame({"date": [DAY], "value": [1.5]})

    monkeypatch.setattr(ak, "stock_zh_valuation_baidu", baidu)
    response = asyncio.run(AkShareProvider().get_valuation(request_for()))

    assert response.status == "ok"
    assert response.records == [{"trade_date": DAY, "pe_ttm": None, "pb": 1.5}]
    assert any("TimeoutError" in warning for warning in response.warnings)


def test_routed_valuation_keeps_explicit_conflict_without_visible_records(monkeypatch, tmp_path):
    router = RoutedProvider()
    monkeypatch.setattr(router.akshare, "get_valuation", AsyncMock(return_value=ProviderResponse(
        status="conflict", raw_response=None,
    )))
    response = asyncio.run(proxy_for(tmp_path, router).call("get_valuation", request_for()))

    assert response.status == "conflict" and response.records == []
    assert response.summary["conflict_detected"] is True
    assert "history_percentiles" not in response.summary


@pytest.mark.parametrize(("token", "authorization", "end_date", "target_date"), [
    ("mock-wind-key", "Bearer mock-wind-key", "2026-11-30", DAY),
    ("Bearer mock-wind-key", "Bearer mock-wind-key", "2026-11-19", "2026-11-19"),
    ("bEaReR mock-wind-key", "bEaReR mock-wind-key", None, DAY),
])
def test_wind_valuation_merges_tables_and_uses_bearer(monkeypatch, token, authorization, end_date, target_date):
    payload = {"data": {"data": [
        {
            "columns": ["Wind代码", "证券简称", "日期", "市盈率（PE，TTM）", "分位数", "排名", "最大排名"],
            "rows": [
                ["801120.SI", "食品饮料(申万)", target_date, "20.5", 0.4271, 427, 1000],
                ["801120.SI", "食品饮料(申万)", "2026-11-18", 19, None, None, None],
                ["801120.SI", "食品饮料(申万)", "2026-11-31", 111, None, None, None],
                ["801120.SI", "食品饮料(申万)", f"{target_date}T12:00:00", 222, None, None, None],
            ],
        },
        {
            "columns": ["Wind代码", "日期", "PB(LF)", "PB历史分位数", "PB排名", "PB样本天数"],
            "rows": [
                ["801780.SI", target_date, 1, 1, 1000, 1000],
                ["801120.SI", target_date, 3.2, "64.987", "650", 1000],
                ["801120.SI", "2026-11-18", 3.1, "0.5%", 5, 1000],
            ],
        },
    ]}}
    raw = text_result(payload)
    client, methods, calls = mocked_mcp(monkeypatch, "wind", lambda _: raw, wind_auth=(token, authorization))

    wind = WindProvider(client)
    response = asyncio.run(wind.get_valuation(request_for(symbol="sh600519", end_date=end_date)))

    assert methods == ["initialize", "notifications/initialized", "tools/call", "DELETE"]
    assert calls == [{"name": "market_call_tool", "arguments": {
        "toolName": "get_index_fundamentals",
        "arguments": json.dumps({
            "question": f"查询{SYMBOL}所属申万一级行业指数截至{target_date}的PE、PB及其历史分位",
        }, ensure_ascii=False),
    }}]
    assert response.status == "ok" and response.source == "wind:get_index_fundamentals"
    assert response.raw_response == raw and len(response.records) == 3
    assert response.records[0] == {
        "record_type": "industry_valuation", "index_code": "801120.SI", "index_name": "食品饮料(申万)",
        "trade_date": target_date, "pe": 20.5, "pb": 3.2, "pe_percentile_pct": 42.71, "pb_percentile_pct": 64.99,
        "pe_rank": 427, "pe_sample_days": 1000, "pb_rank": 650, "pb_sample_days": 1000,
        "source": "wind:get_index_fundamentals",
    }
    assert response.records[1]["trade_date"] == "2026-11-18" and response.records[1]["pb_percentile_pct"] == 0.5
    assert response.records[2]["index_code"] == "801780.SI" and response.records[2]["pb_percentile_pct"] == 100
    assert response.records[2]["pe"] is None


def test_wind_valuation_merges_tables_with_column_objects(monkeypatch):
    trade_date = "2026-11-29"
    payload = {"data": {"data": [
        {
            "columns": [
                {"name": "Wind代码", "type": "string"},
                {"name": "证券简称", "type": "string"},
                {"name": "交易日期", "type": "date"},
                {"name": "截止2026年11月29日的PE", "type": "number", "unit": "倍"},
                {"name": "分位数", "type": "number", "unit": "%"},
            ],
            "rows": [["801120.SI", "食品饮料(申万)", trade_date, 20.5, 42.71]],
        },
        {
            "columns": [
                {"name": "Wind代码", "type": "string"},
                {"name": "交易日期", "type": "date"},
                {"name": "截止2026年11月29日的PB", "type": "number", "unit": "倍"},
                {"name": "PB历史分位数", "type": "number", "unit": "%"},
            ],
            "rows": [["801120.SI", trade_date, 3.2, 64.99]],
        },
    ]}}
    client, _, _ = mocked_mcp(monkeypatch, "wind", lambda _: text_result(payload))

    response = asyncio.run(WindProvider(client).get_valuation(request_for(as_of=trade_date)))

    assert response.status == "ok"
    assert response.records == [{
        "record_type": "industry_valuation", "index_code": "801120.SI", "index_name": "食品饮料(申万)",
        "trade_date": trade_date, "pe": 20.5, "pb": 3.2, "pe_percentile_pct": 42.71, "pb_percentile_pct": 64.99,
        "pe_rank": None, "pe_sample_days": None, "pb_rank": None, "pb_sample_days": None,
        "source": "wind:get_index_fundamentals",
    }]


@pytest.mark.parametrize(("as_of", "end_date"), [("2026-11-22", "2026-11-30"), ("2026-11-30", "2026-11-22")])
def test_routed_valuation_filters_wind_before_appending_and_preserves_raw(monkeypatch, as_of, end_date):
    monkeypatch.setenv("WIND_API_TOKEN", "mock-wind-key")
    router = RoutedProvider()
    stock = {"trade_date": DAY, "pe_ttm": 30}
    industry = {"record_type": "industry_valuation", "trade_date": DAY, "pe": 20}
    future = {**industry, "trade_date": "2026-11-23"}
    malformed = {**industry, "trade_date": f"{DAY}T10:00:00"}
    wind_records = [industry, future, malformed, stock]
    monkeypatch.setattr(router.akshare, "get_valuation", AsyncMock(return_value=ProviderResponse(
        source="akshare:stock_value_em", status="ok", records=[stock], raw_response=[stock],
    )))
    monkeypatch.setattr(router.wind, "get_valuation", AsyncMock(return_value=ProviderResponse(
        status="ok", records=wind_records, raw_response=wind_records,
    )))

    response = asyncio.run(router.get_valuation(request_for(as_of, start_date="2026-11-21", end_date=end_date)))

    assert router.data_version.endswith("/wind-1")
    assert response.source == "akshare:stock_value_em"
    assert response.records == [stock, industry]
    assert response.raw_response == {"akshare": [stock], "wind": wind_records}
    assert any("trade_date could not be verified" in warning for warning in response.warnings)


@pytest.mark.parametrize("scenario", ["error", "timeout"])
def test_wind_failure_preserves_akshare_valuation(monkeypatch, scenario):
    monkeypatch.setenv("WIND_API_TOKEN", "mock-wind-key")
    monkeypatch.setattr(provider_router, "WIND_VALUATION_TIMEOUT_SECONDS", 0.02)
    router = RoutedProvider()
    stock = {"trade_date": DAY, "pe_ttm": 30}

    async def exercise():
        primary_started, wind_started = asyncio.Event(), asyncio.Event()

        async def primary(_request):
            primary_started.set()
            await wind_started.wait()
            return ProviderResponse(records=[stock], raw_response=[stock])

        async def wind(_request):
            wind_started.set()
            await primary_started.wait()
            if scenario == "error":
                raise ValueError("mock-wind-key")
            await asyncio.Event().wait()

        monkeypatch.setattr(router.akshare, "get_valuation", AsyncMock(side_effect=primary))
        monkeypatch.setattr(router.wind, "get_valuation", AsyncMock(side_effect=wind))
        return await asyncio.wait_for(router.get_valuation(request_for()), timeout=1)

    response = asyncio.run(exercise())

    assert response.status == "ok" and response.source == "akshare"
    assert response.records == [stock]
    assert response.raw_response == {"akshare": [stock], "wind": None}
    warning = "timed out" if scenario == "timeout" else "failed"
    assert any("Wind" in message and warning in message for message in response.warnings)
    assert all("mock-wind-key" not in message for message in response.warnings)


def test_missing_eastmoney_key_and_reserved_wind_methods(monkeypatch):
    mock_transport = Mock(side_effect=AssertionError("no request without an API key"))
    client = McpHttpClient(EASTMONEY_URL, "em_api_key", "EASTMONEY_API_KEY",
                           transport=httpx.MockTransport(mock_transport))
    announcement = asyncio.run(RoutedProvider(eastmoney=EastmoneyProvider(client)).get_announcements(request_for()))
    assert announcement.status == "unavailable" and announcement.source == "eastmoney"
    assert any("EASTMONEY_API_KEY" in warning for warning in announcement.warnings)
    mock_transport.assert_not_called()
    wind = WindProvider()
    assert wind.source == "wind" and wind.data_version == "wind-mcp-v1"
    assert (wind.client.url, wind.client.auth_header, wind.client.auth_prefix, wind.client.timeout) == (
        WIND_URL, "Authorization", "Bearer ", 25,
    )
    unconfigured_valuation = asyncio.run(wind.get_valuation(request_for()))
    assert unconfigured_valuation.status == "unavailable" and "unset" in unconfigured_valuation.warnings[0]
    assert "unset" in asyncio.run(wind.get_news(request_for())).warnings[0]
    monkeypatch.setenv("WIND_API_TOKEN", "mock-wind-key")
    for tool in ("get_prices", "get_news", "get_announcements", "get_financials", "get_market_context"):
        response = asyncio.run(getattr(wind, tool)(request_for()))
        assert response.status == "unavailable" and response.source == "wind"
        assert "reserved" in response.warnings[0] and "configured" in response.warnings[0]
        assert "mock-wind-key" not in response.warnings[0]


@pytest.mark.parametrize("mode,source", [("", "eastmoney"), ("stub", "stub")])
def test_stdio_provider_mode(tmp_path, mode, source):
    async def exercise():
        parameters = StdioServerParameters(
            command=sys.executable, args=["-B", "-m", "proxy_mcp.server"], cwd=PROJECT_DIR,
            env={
                "EVAL_PROVIDER_MODE": mode, "EASTMONEY_API_KEY": "", "EVAL_MOCK_CONFIG": "{}",
                "EVAL_CACHE_DIR": str(tmp_path / "cache"), "EVAL_TRACE_LOG_PATH": str(tmp_path / "trace.jsonl"),
            },
        )
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                await client.initialize()
                result = await client.call_tool("get_announcements", {"symbol": SYMBOL, "as_of": DAY})
                assert result.structured_content["status"] == "unavailable"
                assert result.structured_content["source"] == source

    asyncio.run(exercise())
