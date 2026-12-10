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
    record: Record = {"symbol": request.symbol}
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
    record.update(event_id="conflict-event-001", published_at=timestamp)
    return [
        dict(record, title="关于重大项目审批进展的公告：项目已获批准", source="渠道A"),
        dict(record, title="关于重大项目审批进展的公告：项目未获通过", source="渠道B"),
    ]
