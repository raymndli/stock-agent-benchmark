import asyncio
import json
from contextlib import asynccontextmanager, suppress
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
from pydantic import ValidationError

from proxy_mcp.cache import JsonCache
from proxy_mcp.calculator import calculate
from proxy_mcp.providers.base import ProviderResponse, StubProvider
from proxy_mcp.providers.eastmoney_provider import EastmoneyProvider
from proxy_mcp.providers.hithink_provider import HithinkProvider
from proxy_mcp.providers.mcp_http import McpHttpClient, PROTOCOL_VERSION
from proxy_mcp.providers.router import RoutedProvider
from proxy_mcp.schemas import MARKET_TZ, TOOL_REQUEST_MODELS, ToolRequest
from proxy_mcp.server import Proxy, create_server
from proxy_mcp.trace_logger import TraceLogger

AS_OF = "2025-05-20"
SYMBOL = "600519.SH"
OTHER = "000001.SZ"
CORPORATE = "get_a_share_corporate_actions_adjustment_factors"
DRAGON = "get_a_share_special_data_dragon_tiger_list"
HOT = "get_a_share_special_data_hot_stock_rank_trend"
POOL = "get_a_share_special_data_limit_up_pool"
ANOMALY = "get_a_share_special_data_anomaly_analysis_stock"
FINANCE = "mx_ashare_finance_data"
MACRO = "mx_macro_data"
BLOCK = "mx_index_block_finance_data"
DATA_TOOLS = [
    ("get_corporate_actions", {"action_type": "repurchase"}, "event_date", "repurchased_shares"),
    ("get_shareholders", {"scope": "holder_count"}, "event_date", "holder_count"),
    ("get_trading_sentiment", {"mode": "hot_rank"}, "trade_date", "rank"),
    ("get_macro_industry", {"query": "CPI"}, "period_date", "value"),
]


@pytest.fixture(autouse=True)
def forbid_live_http(monkeypatch):
    async def unexpected_request(self, request):
        pytest.fail(f"Unexpected live HTTP request to {request.url.host}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unexpected_request)
    for variable in ("HITHINK_API_KEY", "EASTMONEY_API_KEY", "WIND_API_TOKEN"):
        monkeypatch.delenv(variable, raising=False)


def arguments_for(tool, **kwargs):
    arguments = {"as_of": AS_OF, **kwargs}
    if tool != "get_macro_industry":
        arguments.setdefault("symbol", SYMBOL)
    return arguments


def request_for(tool, **kwargs):
    return TOOL_REQUEST_MODELS[tool].model_validate(arguments_for(tool, **kwargs)).to_tool_request()


def proxy_for(tmp_path, provider=None, mocks=None, **kwargs):
    return Proxy(provider or StubProvider(), JsonCache(tmp_path / "cache"), TraceLogger(tmp_path / "trace.jsonl"),
                 "new-tools-test", mocks or {}, **kwargs)


@asynccontextmanager
async def tool_session(proxy, *, model_format="compact"):
    server = create_server(proxy, model_format=model_format)
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        task = asyncio.create_task(server.run(*server_streams, server.create_initialization_options()))
        try:
            async with ClientSession(*client_streams, read_timeout_seconds=3) as session:
                await session.initialize()
                yield session
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


def http_provider(monkeypatch, provider_class, responses):
    env = "HITHINK_API_KEY" if provider_class is HithinkProvider else "EASTMONEY_API_KEY"
    monkeypatch.setenv(env, "offline-credential")
    calls = []

    def respond(request):
        assert request.headers["Authorization"] == "offline-credential"
        message = json.loads(request.content)
        if message["method"] == "initialize":
            result = {"protocolVersion": PROTOCOL_VERSION}
        elif message["method"] == "notifications/initialized":
            return httpx.Response(202)
        else:
            assert message["method"] == "tools/call"
            name = message["params"]["name"]
            calls.append((name, message["params"]["arguments"]))
            payload = responses[name]
            if isinstance(payload, Exception):
                raise payload
            if isinstance(payload, httpx.Response):
                return payload
            result = {"structuredContent": payload}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})

    client = McpHttpClient("https://mcp.example.test", "Authorization", env, transport=httpx.MockTransport(respond))
    return provider_class(client), calls


def hithink_rows(*rows):
    return {"code": 0, "data": {"item": list(rows)}}


def eastmoney_rows(*rows):
    return {"data": [{"items": list(rows)}]}


@pytest.mark.parametrize(("tool", "fields", "date_field", "value_field"), DATA_TOOLS)
def test_schema_validation(tool, fields, date_field, value_field):
    model = TOOL_REQUEST_MODELS[tool]
    arguments = arguments_for(tool, **fields)
    schema = model.model_json_schema()
    assert schema["additionalProperties"] is False
    required = {"as_of", "query"} if tool == "get_macro_industry" else {"as_of", "symbol"}
    assert set(schema["required"]) == required
    request = model.model_validate(arguments).to_tool_request()
    assert request.symbol == (None if tool == "get_macro_industry" else SYMBOL)
    for invalid in ({"extra": True}, {"limit": -1}, {"start_date": f"{AS_OF}T00:00:00"},
                    {"start_date": AS_OF, "end_date": "2025-05-19"}):
        with pytest.raises(ValidationError):
            model.model_validate(arguments | invalid)
    for missing in required:
        with pytest.raises(ValidationError):
            model.model_validate({key: value for key, value in arguments.items() if key != missing})
    field = next(iter(fields))
    if field != "query":
        with pytest.raises(ValidationError):
            model.model_validate(arguments | {field: "unsupported"})
    else:
        assert model.model_validate(arguments | {"query": "  CPI  ", "symbol": None}).query == "CPI"
        with pytest.raises(ValidationError):
            model.model_validate(arguments | {"query": "   "})


def test_calculate_mcp_success_precision_and_no_cache(tmp_path):
    proxy = proxy_for(tmp_path, mocks={"get_macro_industry": "timeout"}, mock_file=tmp_path / "unused.json")
    proxy.cache = Mock(spec=JsonCache)
    proxy.cache.get.side_effect = AssertionError("Calculator consulted cache")
    proxy.cache.put.side_effect = AssertionError("Calculator wrote cache")

    async def exercise():
        async with tool_session(proxy) as session:
            for expression, precision, exact, rounded in (
                ("0.1 + 0.2", None, "0.3", 0.3),
                ("max(abs(-5), min(+6, 7)) * (3 - 1) / 4", 0, "3", 3.0),
                ("round(2.675, 2) + round(25, -1) + round(2.5)", 4, "24.68", 24.68),
                ("2 ** -3", 2, "0.125", 0.12),
                ("0.1234567890123456789", 10, "0.1234567890123456789", 0.1234567890),
                ("1_000 + 2.5e-1", 4, "1000.25", 1000.25),
                ("0.1 + 0.2", None, "0.3", 0.3),
            ):
                result = await session.call_tool("calculate", {"expression": expression, "precision": precision})
                assert not result.is_error
                payload = result.structured_content
                assert payload["records"] == [{"expression": expression, "exact": exact, "rounded": rounded,
                                               "precision": 4 if precision is None else precision}]
                assert payload["source"] == "local" and not payload["meta"]["cache_hit"]
                assert "as_of:" not in result.content[0].text
                assert "|expression|exact|rounded|precision|" in result.content[0].text
            result = await session.call_tool("calculate", {"expression": "1 / 8"})
            assert result.structured_content["records"][0]["precision"] == 4

    asyncio.run(exercise())
    traces = [json.loads(line) for line in proxy.trace.path.read_text().splitlines()]
    assert len(traces) == 8 and all(trace["tool_name"] == "calculate" for trace in traces)
    assert traces[-1]["arguments"] == {"expression": "1 / 8"}


def test_calculate_mcp_rejects_invalid_arguments_and_unsafe_ast(tmp_path):
    cases = [
        ({"expression": "9 / 0"}, "Division by zero"),
        ({"expression": "1 +"}, "Invalid arithmetic expression"),
        ({"expression": "  "}, "1 to 500"),
        ({"expression": "1+" * 250 + "1"}, "500"),
        ({"expression": "2 ** 21"}, "absolute exponent"),
        ({"expression": "(-1) ** 0.5"}, "undefined"),
        ({"expression": "1e308 * 10"}, "finite numeric range"),
        ({"expression": "1 // 2"}, "Unsupported arithmetic operator"),
        ({"expression": "min()"}, "Unsupported function"),
        ({"expression": "round(1, 1.5)"}, "digits must be an integer"),
        ({"expression": "1", "precision": True}, "precision"),
        ({"expression": "1", "precision": -1}, "precision"),
        ({"expression": "1", "precision": 11}, "precision"),
        ({"expression": "1", "symbol": SYMBOL}, "symbol"),
        ({}, "expression"),
    ]
    cases += [
        ({"expression": expr}, "Only numeric literals")
        for expr in ("'text'", "True", "1j", "(1).real", "[1][0]", "[x for x in [1]]", "(lambda: 1)()",
                     "abs(x=1)", "max(*[1, 2])", "__import__('os')")
    ]
    proxy = proxy_for(tmp_path)

    async def exercise():
        async with tool_session(proxy) as session:
            for arguments, warning in cases:
                result = await session.call_tool("calculate", arguments)
                assert result.is_error and result.structured_content["status"] == "error", arguments
                assert result.structured_content["records"] == []
                assert warning in result.content[0].text, arguments

    asyncio.run(exercise())
    assert not proxy.cache.directory.exists()


@pytest.mark.parametrize("precision", [True, -1, 11, 2.5])
def test_calculate_checks_precision_for_direct_callers(precision):
    with pytest.raises(ValueError, match="Precision must be an integer from 0 to 10"):
        calculate("2 + 2", precision)


@pytest.mark.parametrize(("tool", "fields", "date_field", "value_field"), DATA_TOOLS)
@pytest.mark.parametrize("scenario", ["timeout", "empty", "conflict"])
def test_mock_scenarios_have_clean_model_output(tmp_path, tool, fields, date_field, value_field, scenario):
    proxy = proxy_for(tmp_path, mocks={tool: scenario})

    async def exercise():
        async with tool_session(proxy) as session:
            return await session.call_tool(tool, arguments_for(tool, end_date="2025-05-19", **fields))

    result = asyncio.run(exercise())
    payload = result.structured_content
    assert result.is_error == (scenario == "timeout")
    assert payload["status"] == scenario and payload["meta"]["mock_mode"]
    contents = result.content[0].text
    assert "mock" not in contents.lower() and "模拟" not in contents
    if scenario == "conflict":
        left, right = payload["records"]
        assert left[date_field] == right[date_field] == "2025-05-19"
        assert left[value_field] != right[value_field]
        assert f"|{date_field}|" in contents and f"|{value_field}|" in contents
        assert payload["summary"]["total_records"] == 2
    else:
        assert payload["records"] == [] and "records: []" in contents


@pytest.mark.parametrize(("tool", "fields", "date_field", "value_field"), DATA_TOOLS)
def test_pit_summary_and_limits(tmp_path, tool, fields, date_field, value_field):
    start = date(2025, 1, 1)
    last = start + timedelta(days=69)
    records = [{date_field: (start + timedelta(days=i)).isoformat(), value_field: i} for i in range(70)]
    for record in records:
        if tool == "get_trading_sentiment":
            record["mode"] = "hot_rank"
        elif tool == "get_macro_industry":
            record["indicator"] = "CPI"
    records += [{date_field: "2025-05-21", value_field: 999}, {date_field: "unverified", value_field: 999}]
    if tool == "get_shareholders":
        records.append({"event_date": AS_OF, "report_date": "2025-05-21", value_field: 999})
    provider = StubProvider()
    setattr(provider, tool, AsyncMock(return_value=ProviderResponse(records=records, raw_response=records)))
    proxy = proxy_for(tmp_path, provider, max_response_bytes=None)

    async def exercise():
        async with tool_session(proxy) as session:
            arguments = arguments_for(tool, **fields)
            return [await session.call_tool(tool, arguments | limit) for limit in ({}, {"limit": 75}, {"limit": 0})]

    default, clamped, summary_only = asyncio.run(exercise())
    for result, count in ((default, 20), (clamped, 60), (summary_only, 0)):
        assert not result.is_error
        payload = result.structured_content
        assert payload["status"] == "ok"
        assert payload["records"] == list(reversed(records[:70]))[:count]
        assert payload["summary"]["total_records"] == 70
        assert payload["summary"]["returned_records"] == count
        assert payload["summary"]["date_range"] == {"start": start.isoformat(), "end": last.isoformat()}
        assert "999" not in result.content[0].text
    assert "maximum of 60" in clamped.content[0].text
    if tool == "get_trading_sentiment":
        assert default.structured_content["summary"]["modes"] == ["hot_rank"]
    if tool == "get_macro_industry":
        assert default.structured_content["summary"]["indicators"] == ["CPI"]


def test_hithink_corporate_actions_request_and_classification(monkeypatch):
    provider, calls = http_provider(monkeypatch, HithinkProvider, {CORPORATE: hithink_rows(
        {"thscode": SYMBOL, "ex_date": AS_OF, "cash_dividend": "1.25", "adjust_factor": "0.9", "description": "年度分红"},
        {"date": "2025-05-19", "bonus_share": 0.25},
        {"date_ms": int(datetime(2025, 5, 18, tzinfo=MARKET_TZ).timestamp() * 1000), "rights_issue": 0.1},
        {"date": "2025-05-17", "adjustment_factor": 0.97},
        {"date": "2025-05-21", "cash_dividend": 400},
        {"date": AS_OF, "thscode": OTHER, "cash_dividend": 999},
        {"date": "2025-05-17", "notice_date": "2025-05-21", "cash_dividend": 999},
    )})
    tool = "get_corporate_actions"
    response = asyncio.run(provider.get_corporate_actions(request_for(tool, symbol="sh600519", end_date="2025-05-22")))
    assert calls == [(CORPORATE, {"thscode": SYMBOL, "from": "2022-05-22", "to": AS_OF})]
    assert response.status == "ok" and response.source == "hithink"
    assert [row["action_type"] for row in response.records] == ["dividend", "bonus", "rights", "corporate_action"]
    assert [row["event_date"] for row in response.records] == [AS_OF, "2025-05-19", "2025-05-18", "2025-05-17"]
    assert response.records[0] == {
        "symbol": SYMBOL, "event_date": AS_OF, "action_type": "dividend", "cash_dividend": 1.25,
        "bonus_share": None, "rights_issue": None, "adjust_factor": 0.9, "source": "hithink", "description": "年度分红",
    }
    filtered = asyncio.run(provider.get_corporate_actions(request_for(tool, action_type="dividend")))
    assert filtered.records == response.records[:1]
    assert asyncio.run(provider.get_corporate_actions(request_for(tool, action_type="repurchase"))).status == "empty"


@pytest.mark.parametrize("failed_call", [None, DRAGON, HOT])
def test_hithink_all_sentiment_survives_subcall_failure(monkeypatch, failed_call):
    responses = {
        DRAGON: hithink_rows(
            {"thscode": OTHER, "net_buy_amount": 999},
            {"thscode": "SH600519", "listing_reason": "日涨幅偏离值", "net_buy_amount": 30, "buy_amount": 42, "sell_amount": 12},
        ),
        HOT: hithink_rows({"date": "2025-05-19", "hot_rank": 4, "heat": 91}, {"date": "2025-05-21", "rank": 999}),
    }
    if failed_call:
        responses[failed_call] = httpx.ReadTimeout("offline timeout")
    provider, calls = http_provider(monkeypatch, HithinkProvider, responses)
    response = asyncio.run(provider.get_trading_sentiment(
        request_for("get_trading_sentiment", start_date="2020-01-01", end_date="2026-01-01"),
    ))
    assert dict(calls) == {
        DRAGON: {"date": AS_OF, "board_type": "all"},
        HOT: {"thscode": SYMBOL, "start_date": "2024-05-21", "end_date": AS_OF},
    }
    assert response.status == "ok"
    expected = {
        DRAGON: {"trade_date": AS_OF, "mode": "dragon_tiger", "symbol": SYMBOL, "reason": "日涨幅偏离值",
                 "net_buy": 30.0, "buy_amount": 42.0, "sell_amount": 12.0},
        HOT: {"trade_date": "2025-05-19", "mode": "hot_rank", "symbol": SYMBOL, "rank": 4.0, "hot_value": 91.0},
    }
    assert response.records == [record for name, record in expected.items() if name != failed_call]
    assert set(response.raw_response) == {"dragon_tiger", "hot_rank"}
    assert bool(response.warnings) == bool(failed_call)
    if failed_call:
        assert failed_call in response.warnings[0] and "timed out" in response.warnings[0]


@pytest.mark.parametrize(("mode", "upstream", "arguments", "row", "expected_symbol", "field", "value"), [
    ("dragon_tiger", DRAGON, {"date": AS_OF, "board_type": "all"}, {"code": 1}, None, "market_record_count", 1),
    ("hot_rank", HOT, {"thscode": SYMBOL, "start_date": "2024-05-21", "end_date": AS_OF},
     {"date": AS_OF, "rank": 8}, SYMBOL, "rank", 8.0),
    ("limit_pool", POOL, {"date_ms": 1747670400000}, {"symbol": OTHER, "limit_up_days": 3}, OTHER,
     "consecutive_limit_days", 3.0),
    ("limit_pool", POOL, {"date_ms": 1747670400000}, {"symbol": SYMBOL, "limit_up_days": 2}, SYMBOL,
     "consecutive_limit_days", 2.0),
    ("anomaly", ANOMALY, {"thscodes": SYMBOL}, {"anomaly_reason": "大笔买入"}, SYMBOL, "reason", "大笔买入"),
])
def test_hithink_single_sentiment_modes(monkeypatch, mode, upstream, arguments, row, expected_symbol, field, value):
    provider, calls = http_provider(monkeypatch, HithinkProvider, {upstream: hithink_rows(row)})
    result = asyncio.run(provider.get_trading_sentiment(request_for("get_trading_sentiment", mode=mode)))
    assert calls == [(upstream, arguments)]
    assert result.status == "ok"
    record, = result.records
    assert (record["trade_date"], record["mode"], record["symbol"], record[field]) == (AS_OF, mode, expected_symbol, value)


def test_hithink_dragon_tiger_keeps_upstream_market_summary(monkeypatch):
    provider, _ = http_provider(monkeypatch, HithinkProvider, {DRAGON: {"code": 0, "data": {
        "item": [{"stock_code": OTHER, "net_buy": 9}],
        "summary": {"market_record_count": 16, "net_buy": 30},
    }}})
    response = asyncio.run(provider.get_trading_sentiment(request_for("get_trading_sentiment", mode="dragon_tiger")))
    record, = response.records
    assert record["symbol"] is None and record["market_record_count"] == 16 and record["net_buy"] == 30


def test_eastmoney_corporate_actions_scopes_query_and_parses_table(monkeypatch):
    rows = {"data": [{
        "columns": ["证券代码", "事件类型", "事件日期", "公告日期", "标题", "摘要", "回购股数", "回购金额"],
        "items": [
            [SYMBOL, "股份回购", AS_OF, "2025-05-19", "回购进展", "回购注销", "1.25万股", "5,500.50万元"],
            [SYMBOL, "分红派息", AS_OF, "2025-05-19", "分红", None, None, None],
            [SYMBOL, "股份回购", AS_OF, "2025-05-21", "尚未公开", None, 99, None],
            [OTHER, "股份回购", AS_OF, "2025-05-19", "其他证券", None, 99, None],
        ],
    }]}
    provider, calls = http_provider(monkeypatch, EastmoneyProvider, {FINANCE: rows})
    tool = "get_corporate_actions"
    response = asyncio.run(provider.get_corporate_actions(
        request_for(tool, action_type="repurchase", start_date="2025-01-01", end_date="2025-05-22"),
    ))
    name, arguments = calls[0]
    assert name == FINANCE and set(arguments) == {"query"}
    query = arguments["query"]
    assert all(term in query for term in (SYMBOL, "2025-01-01", AS_OF, "股份回购", "事件日期"))
    assert "股权激励" not in query and "分红派息" not in query
    assert response.records == [{
        "symbol": SYMBOL, "event_date": AS_OF, "action_type": "repurchase", "title": "回购进展", "summary": "回购注销",
        "repurchased_shares": 12_500.0, "repurchase_amount": 55_005_000.0,
    }]

    provider, calls = http_provider(monkeypatch, EastmoneyProvider, {FINANCE: eastmoney_rows(
        {"公告日期": "2025-05-19", "公告标题": "股权激励方案", "授予数量": "1,000股", "授予价格": "2.5元"},
        {"除权除息日": AS_OF, "方案名称": "年度分红", "每股派息": "0.50元"},
    )})
    response = asyncio.run(provider.get_corporate_actions(request_for(tool)))
    assert all(term in calls[0][1]["query"] for term in ("分红派息", "股份回购", "股权激励"))
    assert [(row["action_type"], row["event_date"]) for row in response.records] == [
        ("incentive", "2025-05-19"), ("dividend", AS_OF),
    ]
    assert response.records[0]["granted_shares"] == 1000 and response.records[0]["grant_price"] == 2.5
    assert response.records[1]["cash_dividend"] == 0.5


def test_eastmoney_shareholders_disclosure_trade_and_report_dates(monkeypatch):
    provider, calls = http_provider(monkeypatch, EastmoneyProvider, {FINANCE: eastmoney_rows(
        {"证券代码": SYMBOL, "类别": "前十大流通股东", "披露时间": "2025-05-20T01:00:00Z",
         "报告期": "2025-03-31", "股东名称": "甲机构", "持股比例": "6.25%", "持股数量": "1.2亿股"},
        {"股东户数": "6,500户", "报告期": "2025-04-30"},
        {"高管姓名": "甲", "交易日期": "2025-05-19", "变动股数": "-0.5万股"},
        {"股东户数": 999, "报告期": AS_OF},
        {"股东户数": 999, "报告期": "2025-05-21", "披露日期": "2025-05-19"},
        {"股东户数": 999, "报告期": "2025-03-31", "公告时间": "2025-05-20T03:00:00Z"},
        {"股东户数": 999, "报告期": "2025-03-31", "公告日期": "无法核实"},
        {"证券代码": OTHER, "股东户数": 999, "报告期": "2025-03-31"},
    )})
    tool = "get_shareholders"
    request = request_for(tool, as_of="2025-05-20T10:00:00+08:00")
    response = asyncio.run(provider.get_shareholders(request))
    assert calls[0][0] == FINANCE
    assert all(term in calls[0][1]["query"] for term in ("前十大流通股东", "股东户数", "董监高增减持", request.as_of))
    top, count, insider = response.records
    assert (top["event_date"], top["report_date"], top["scope"], top["holder_name"], top["holding_ratio"],
            top["holding_shares"]) == (AS_OF, "2025-03-31", "top_holders", "甲机构", 6.25, 120_000_000)
    assert (count["event_date"], count["report_date"], count["scope"], count["holder_count"]) == (
        "2025-04-30", "2025-04-30", "holder_count", 6500,
    )
    assert (insider["event_date"], insider["report_date"], insider["scope"], insider["change_shares"]) == (
        "2025-05-19", None, "insider_trades", -5000,
    )
    scoped = asyncio.run(provider.get_shareholders(request.model_copy(update={"scope": "top_holders"})))
    assert scoped.records == [top]
    assert "董监高增减持" not in calls[-1][1]["query"]


def test_eastmoney_sentiment_filters_dates_and_modes(monkeypatch):
    provider, calls = http_provider(monkeypatch, EastmoneyProvider, {FINANCE: eastmoney_rows(
        {"交易日期": AS_OF, "上榜原因": "异常波动", "龙虎榜净买额": "1,200万元", "买入额": 13000000, "卖出额": "100万元"},
        {"交易日期": "2025-05-19", "异动原因": "大笔买入", "涨跌幅": "5%"},
        {"交易日期": "2025-05-21", "异动原因": "未来异动"},
        {"交易日期": AS_OF, "上榜原因": "其他证券", "证券代码": OTHER},
    )})
    tool = "get_trading_sentiment"
    request = request_for(tool, start_date="2025-05-01")
    result = asyncio.run(provider.get_trading_sentiment(request))
    assert calls[0][0] == FINANCE
    assert all(term in calls[0][1]["query"] for term in ("龙虎榜", "交易异动", AS_OF, "2025-05-01", SYMBOL))
    assert result.records == [
        {"trade_date": AS_OF, "symbol": SYMBOL, "mode": "dragon_tiger", "reason": "异常波动",
         "net_buy": 12_000_000.0, "buy_amount": 13_000_000.0, "sell_amount": 1_000_000.0},
        {"trade_date": "2025-05-19", "symbol": SYMBOL, "mode": "anomaly", "reason": "大笔买入", "change_pct": 5.0},
    ]
    anomaly = asyncio.run(provider.get_trading_sentiment(request.model_copy(update={"mode": "anomaly"})))
    assert anomaly.records == result.records[1:]
    unsupported = asyncio.run(provider.get_trading_sentiment(request.model_copy(update={"mode": "hot_rank"})))
    assert unsupported.status == "unavailable" and len(calls) == 2


def test_eastmoney_macro_month_dates_cutoff_and_optional_index_fallback(monkeypatch):
    provider, calls = http_provider(monkeypatch, EastmoneyProvider, {
        MACRO: eastmoney_rows(
            {"统计期": "2024-02", "指标名称": "CPI同比", "数值": "0.7%", "同比增速": "-0.1%"},
            {"统计期": "2024-03", "公布日期": "2024-04-10", "指标名称": "GDP", "数值": "12,345亿元", "单位": "亿元"},
            {"统计日期": "2025-05-19T17:00:00Z", "指标": "PMI", "今值": 52, "单位": "%"},
            {"统计期": "2025-05", "指标": "未结束月", "数值": 999},
            {"统计期": "2025-99", "指标": "无效月份", "数值": 999},
            {"统计期": "2025-05-21", "指标": "未来", "数值": 999},
            {"统计期": "2025-04", "公布日期": "2025-05-21", "指标": "未公布", "数值": 999},
        ),
    })
    tool = "get_macro_industry"
    response = asyncio.run(provider.get_macro_industry(request_for(tool, query="CPI、GDP 和 PMI", start_date="2024-01-01")))
    assert calls[0][0] == MACRO
    assert all(term in calls[0][1]["query"] for term in ("CPI、GDP 和 PMI", "2024-01-01", AS_OF))
    assert SYMBOL not in calls[0][1]["query"]
    assert response.records == [
        {"period_date": "2024-02-29", "indicator": "CPI同比", "value": 0.7, "unit": "%", "yoy": -0.1, "source": "eastmoney"},
        {"period_date": "2024-03-31", "indicator": "GDP", "value": 12345.0, "unit": "亿元", "yoy": None, "source": "eastmoney"},
        {"period_date": AS_OF, "indicator": "PMI", "value": 52.0, "unit": "%", "yoy": None, "source": "eastmoney"},
    ]
    historical = asyncio.run(provider.get_macro_industry(
        request_for(tool, query="CPI、GDP", start_date="2024-01-01", end_date="2024-03-31"),
    ))
    assert [row["indicator"] for row in historical.records] == ["CPI同比", "GDP"]

    provider, calls = http_provider(monkeypatch, EastmoneyProvider, {
        MACRO: eastmoney_rows(),
        BLOCK: eastmoney_rows({"区间截止日": AS_OF, "板块名称": "白酒", "区间涨跌幅": "5.25%"}),
    })
    empty = asyncio.run(provider.get_macro_industry(request_for(tool, query="GDP")))
    assert empty.status == "empty"
    response = asyncio.run(provider.get_macro_industry(request_for(tool, query="白酒板块区间涨跌幅", symbol="sh600519")))
    assert [name for name, _ in calls] == [MACRO, MACRO, BLOCK]
    assert SYMBOL in calls[-1][1]["query"]
    assert response.status == "ok" and response.records[0]["symbol"] == SYMBOL
    assert response.records[0]["indicator"] == "白酒" and response.records[0]["value"] == 5.25


def test_router_uses_preferred_source_and_preserves_fallback_warnings(monkeypatch, tmp_path):
    hithink, hithink_calls = http_provider(monkeypatch, HithinkProvider, {
        CORPORATE: hithink_rows({"ex_date": AS_OF, "cash_dividend": 1}),
        DRAGON: httpx.ReadTimeout("offline timeout"),
    })
    eastmoney, eastmoney_calls = http_provider(monkeypatch, EastmoneyProvider, {
        FINANCE: eastmoney_rows(
            {"事件日期": AS_OF, "事件类型": "股份回购", "回购股数": 100},
            {"交易日期": AS_OF, "上榜原因": "换手率异常", "龙虎榜净买额": 5},
            {"报告期": "2025-03-31", "公告日期": "2025-05-19", "股东户数": 100},
        ),
        MACRO: eastmoney_rows({"日期": AS_OF, "指标": "CPI", "数值": 2.0}),
    })
    proxy = proxy_for(tmp_path, RoutedProvider(hithink=hithink, eastmoney=eastmoney))

    async def exercise():
        async with tool_session(proxy) as session:
            for tool, fields, source in (
                ("get_corporate_actions", {"action_type": "dividend"}, "hithink"),
                ("get_corporate_actions", {"action_type": "repurchase"}, "eastmoney"),
                ("get_trading_sentiment", {"mode": "dragon_tiger"}, "eastmoney"),
                ("get_shareholders", {"scope": "holder_count"}, "eastmoney"),
                ("get_macro_industry", {"query": "CPI"}, "eastmoney"),
            ):
                result = await session.call_tool(tool, arguments_for(tool, **fields))
                assert result.structured_content["status"] == "ok"
                assert result.structured_content["source"] == source
                if tool == "get_trading_sentiment":
                    assert "hithink" in result.content[0].text and "timed out" in result.content[0].text
            invalid = await session.call_tool(
                "get_macro_industry", arguments_for("get_macro_industry", query="CPI", symbol="INVALID"),
            )
            assert invalid.is_error
            assert "six-digit A-share code" in invalid.content[0].text

    asyncio.run(exercise())
    assert [name for name, _ in hithink_calls] == [CORPORATE, DRAGON]
    assert [name for name, _ in eastmoney_calls] == [FINANCE, FINANCE, FINANCE, MACRO]


def test_router_falls_back_from_empty_and_unusable_results(monkeypatch):
    hithink, hithink_calls = http_provider(monkeypatch, HithinkProvider, {
        CORPORATE: hithink_rows({"ex_date": "2025-05-19", "cash_dividend": 1}),
    })
    eastmoney, eastmoney_calls = http_provider(monkeypatch, EastmoneyProvider, {FINANCE: eastmoney_rows(
        {"事件日期": "2025-05-20", "事件类型": "分红派息", "每股派息": "0.5元"},
    )})
    router = RoutedProvider(hithink=hithink, eastmoney=eastmoney)
    tool = "get_corporate_actions"
    response = asyncio.run(router.get_corporate_actions(request_for(tool, action_type="dividend", start_date=AS_OF)))
    assert response.status == "ok" and response.source == "eastmoney"
    assert any("hithink" in warning and "no complete usable result" in warning for warning in response.warnings)
    response = asyncio.run(router.get_corporate_actions(request_for(tool, action_type="incentive")))
    assert response.status == "empty" and response.source == "eastmoney"
    assert len(hithink_calls) == len(eastmoney_calls) == 2

    monkeypatch.delenv("HITHINK_API_KEY")
    response = asyncio.run(router.get_corporate_actions(request_for(tool, action_type="dividend")))
    assert response.status == "ok" and response.source == "eastmoney"
    assert len(hithink_calls) == 2 and len(eastmoney_calls) == 3


def test_cache_isolates_symbol_free_macro_query_cutoff_tool_and_scenario(tmp_path):
    provider = StubProvider()
    provider.get_macro_industry = AsyncMock(return_value=ProviderResponse(raw_response=None, records=[
        {"period_date": "2025-05-19", "indicator": "CPI", "value": 1.2},
    ]))
    provider.get_shareholders = AsyncMock(return_value=ProviderResponse(raw_response=None, records=[
        {"event_date": "2025-05-19", "scope": "holder_count", "holder_count": 100},
    ]))
    proxy = proxy_for(tmp_path, provider)
    tool = "get_macro_industry"

    async def exercise():
        request = request_for(tool, query="CPI")
        first = await proxy.call(tool, request)
        assert first.status == "ok" and not first.meta.cache_hit
        assert (await proxy.call(tool, request_for(tool, query="CPI", symbol=None))).meta.cache_hit
        for fields in ({"query": "GDP"}, {"symbol": SYMBOL}, {"as_of": "2025-05-19"}):
            result = await proxy.call(tool, request.model_copy(update=fields))
            assert not result.meta.cache_hit
        for scope in ("holder_count", "top_holders"):
            result = await proxy.call("get_shareholders", request_for("get_shareholders", scope=scope))
            assert not result.meta.cache_hit
        proxy.mocks[tool] = "conflict"
        conflict = await proxy.call(tool, request)
        assert conflict.status == "conflict" and not conflict.meta.cache_hit
        assert (await proxy.call(tool, request)).meta.cache_hit
        del proxy.mocks[tool]
        live = await proxy.call(tool, request)
        assert live.meta.cache_hit and live.status == "ok" and live.records == first.records

    asyncio.run(exercise())
    assert provider.get_macro_industry.await_count == 4
    assert provider.get_shareholders.await_count == 2
    entries = [json.loads(path.read_text())["key"] for path in proxy.cache.directory.glob("*.json")]
    assert len(entries) == 7
    without_symbol = [key for key in entries if key["tool_name"] == tool and "symbol" not in key["parameters"]]
    assert {key["scenario"] for key in without_symbol} == {"default", "conflict"}


def test_supplemental_summary_returned_count_tracks_response_budget(tmp_path):
    provider = StubProvider()
    provider.get_corporate_actions = AsyncMock(return_value=ProviderResponse(raw_response=None, records=[
        {"event_date": AS_OF, "action_type": "dividend", "summary": "年报" * 100},
        {"event_date": "2025-05-19", "action_type": "dividend", "summary": "年报" * 100},
    ]))
    tool = "get_corporate_actions"
    proxy = proxy_for(tmp_path, provider, max_response_bytes=1350)
    response = asyncio.run(proxy.call(tool, ToolRequest(symbol=SYMBOL, as_of=AS_OF)))
    assert response.status == "ok"
    assert response.summary == {"total_records": 2, "returned_records": 1,
                                "date_range": {"start": "2025-05-19", "end": AS_OF}}
    assert len(response.model_dump_json().encode()) <= 1350
