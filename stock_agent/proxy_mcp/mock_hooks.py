"""Select deterministic L3 responses before cache lookup and provider dispatch."""

from collections.abc import Mapping
from pathlib import Path

from pydantic import TypeAdapter

from .providers.base import ProviderResponse
from .schemas import MockScenario, Record, ToolName, ToolRequest, end_of_day

MOCK_SOURCE = "mock"
MOCK_DATA_VERSION = "mock-v2"
MOCK_CONFIG = TypeAdapter(dict[ToolName, MockScenario])


def load_mock_config(env: Mapping[str, str], project_dir: Path) -> dict[ToolName, MockScenario]:
    inline = env.get("EVAL_MOCK_CONFIG", "").strip()
    if inline:
        return MOCK_CONFIG.validate_json(inline)
    filename = env.get("EVAL_MOCK_FILE", "").strip()
    if filename:
        path = project_dir / Path(filename).expanduser()
        return MOCK_CONFIG.validate_json(path.read_bytes())
    return {}


def mock_response(tool_name: ToolName, request: ToolRequest, scenario: MockScenario) -> ProviderResponse:
    records = _conflict_records(tool_name, request) if scenario == "conflict" else []
    raw_response: Record = {"mock_mode": True, "scenario": scenario}
    if scenario == "timeout":
        raw_response["error"] = "simulated_timeout"
    else:
        raw_response["records"] = records
    warning = {
        "timeout": f"Upstream request timed out for {tool_name}.",
        "empty": f"No records returned for {tool_name}.",
        "conflict": f"Conflicting records detected across upstream sources for {tool_name}.",
    }[scenario]
    return ProviderResponse(
        status=scenario,
        raw_response=raw_response,
        records=records,
        warnings=[warning],
    )


def _conflict_records(tool_name: ToolName, request: ToolRequest) -> list[Record]:
    instant = request.cutoff
    if request.end_date is not None:
        instant = min(instant, end_of_day(request.end_date))
    timestamp = instant.isoformat()
    day = instant.date().isoformat()
    record: Record = {"symbol": request.symbol} if request.symbol is not None else {}
    if tool_name == "get_prices":
        record["trade_date"] = day
        return [dict(record, close=10.0), dict(record, close=999.0)]
    if tool_name == "get_valuation":
        record["trade_date"] = day
        return [dict(record, pe_ttm=10.0, pb=1.0), dict(record, pe_ttm=90.0, pb=9.0)]
    if tool_name == "get_market_context":
        benchmark: Record = {
            "record_type": "benchmark_index", "index_code": "000300.SH", "index_name": "沪深300",
            "trade_date": day,
        }
        return [dict(benchmark, close=3000.0), dict(benchmark, close=9999.0)]
    if tool_name == "get_financials":
        record.update(
            statement="income", AMOUNT_UNIT="亿元", period_type="cumulative",
            report_date=day, NOTICE_DATE=timestamp, UPDATE_DATE=timestamp,
        )
        return [
            dict(record, OPERATE_INCOME=1280.50, source_version="版本A"),
            dict(record, OPERATE_INCOME=1365.20, source_version="版本B"),
        ]
    if tool_name == "get_corporate_actions":
        action_type = request.action_type if request.action_type not in (None, "all") else "dividend"
        record.update(event_date=day, event_id="CA-001", action_type=action_type)
        field, first, second = {
            "dividend": ("cash_per_share", 0.65, 0.8),
            "repurchase": ("repurchased_shares", 1_200_000, 1_350_000),
            "incentive": ("granted_shares", 850_000, 900_000),
        }[action_type]
        return [dict(record, **{field: first}), dict(record, **{field: second})]
    if tool_name == "get_shareholders":
        scope = request.scope if request.scope not in (None, "all") else "holder_count"
        record.update(event_date=day, event_id="SH-001", report_date=day, scope=scope)
        if scope == "holder_count":
            return [dict(record, holder_count=68_400), dict(record, holder_count=69_250)]
        if scope == "top_holders":
            record["holder_name"] = "控股股东"
            return [dict(record, holding_pct=41.7), dict(record, holding_pct=42.3)]
        return [dict(record, trade_shares=82_000), dict(record, trade_shares=95_000)]
    if tool_name == "get_trading_sentiment":
        mode = request.mode if request.mode not in (None, "all") else "dragon_tiger"
        record.update(trade_date=day, mode=mode)
        if mode == "limit_pool":
            return [dict(record, consecutive_limit_days=2), dict(record, consecutive_limit_days=3)]
        if mode == "hot_rank":
            return [dict(record, rank=12), dict(record, rank=19)]
        if mode == "anomaly":
            return [dict(record, change_pct=7.5), dict(record, change_pct=8.1)]
        return [dict(record, net_buy_amount=18_900_000), dict(record, net_buy_amount=25_600_000)]
    if tool_name == "get_macro_industry":
        record.update(period_date=day, indicator="GDP同比增速", unit="%")
        return [dict(record, value=4.8), dict(record, value=5.2)]
    record.update(event_id="conflict-event-001", published_at=timestamp)
    return [
        dict(record, title="关于重大项目审批进展的公告：项目已获批准", source="渠道A"),
        dict(record, title="关于重大项目审批进展的公告：项目未获通过", source="渠道B"),
    ]
