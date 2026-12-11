"""Proxy orchestration and official MCP SDK stdio entry point."""

import asyncio
import logging
import os
import sys
from datetime import timedelta
from itertools import zip_longest
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from mcp import types
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from pydantic import JsonValue, ValidationError

from .as_of_filter import filter_as_of
from .cache import CacheKey, JsonCache
from .calculator import calculate
from .enrichment import (
    compact_financials,
    compact_publication_text,
    enrich_financials,
    enrich_market_context,
    enrich_prices,
    enrich_publications,
    enrich_valuation,
    market_benchmark_groups,
    rank_recent_financials,
    recent_financials,
    split_valuation_records,
)
from .mock_hooks import MOCK_CONFIG, MOCK_DATA_VERSION, MOCK_SOURCE, load_mock_config, mock_response
from .model_formatter import format_tool_response_for_model
from .providers.base import DataProvider, ProviderResponse, StubProvider
from .providers.router import RoutedProvider
from .schemas import (
    SUPPLEMENTAL_DATA_TOOLS,
    TOOL_DESCRIPTIONS,
    TOOL_METADATA,
    TOOL_REQUEST_MODELS,
    MockScenario,
    Record,
    ResponseMeta,
    Status,
    ToolName,
    ToolRequest,
    ToolResponse,
    parse_market_time,
)
from .trace_logger import TraceLogger

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROXY_VERSION = "0.1.0"
DEFAULT_PRICE_DISPLAY_LIMIT = 20
MAX_PRICE_LIMIT = 60
PRICE_INDICATOR_WARMUP_DAYS = 150
DEFAULT_VALUATION_DISPLAY_LIMIT = 10
MAX_VALUATION_LIMIT = 60
DEFAULT_MARKET_CONTEXT_PER_INDEX_LIMIT = 5
MAX_MARKET_CONTEXT_LIMIT = 60
MAX_FINANCIAL_MULTI_LIMIT = 15
MAX_FINANCIAL_SINGLE_LIMIT = 12
MAX_NEWS_LIMIT = 20
MAX_ANNOUNCEMENT_LIMIT = 20
DEFAULT_SUPPLEMENTAL_LIMIT = 20
MAX_SUPPLEMENTAL_LIMIT = 60
MAX_RESPONSE_UTF8_BYTES = 18_000
DEFAULT_PYTHON_MAX_RESPONSE_BYTES = 200_000
_PUBLICATION_COMPACTION_THRESHOLD = 30_000
PUBLICATION_LIMITS = {"get_news": MAX_NEWS_LIMIT, "get_announcements": MAX_ANNOUNCEMENT_LIMIT}
DAILY_TOOLS = ("get_prices", "get_valuation")
logger = logging.getLogger(__name__)


def _price_fetch_request(request: ToolRequest) -> ToolRequest:
    if request.start_date is None:
        return request
    cutoff_date = request.cutoff.date()
    effective_end = min(request.end_date or cutoff_date, cutoff_date)
    if request.start_date > effective_end:
        return request
    warmup_start = effective_end - timedelta(days=min(PRICE_INDICATOR_WARMUP_DAYS, effective_end.toordinal() - 1))
    if warmup_start < request.start_date:
        return request.model_copy(update={"start_date": warmup_start})
    return request


def _effective_limit(
    tool_name: ToolName, request: ToolRequest, status: Status, warnings: list[str]
) -> int | None:
    limit = request.limit
    publication_limit = PUBLICATION_LIMITS.get(tool_name)
    if limit is None:
        return DEFAULT_SUPPLEMENTAL_LIMIT if tool_name in SUPPLEMENTAL_DATA_TOOLS else publication_limit
    if publication_limit is not None:
        maximum = publication_limit
    elif tool_name in SUPPLEMENTAL_DATA_TOOLS:
        maximum = MAX_SUPPLEMENTAL_LIMIT
    elif tool_name == "get_prices":
        maximum = MAX_PRICE_LIMIT
    elif tool_name == "get_valuation":
        maximum = MAX_VALUATION_LIMIT
    elif tool_name == "get_market_context":
        maximum = MAX_MARKET_CONTEXT_LIMIT
    elif tool_name == "get_financials" and status != "conflict":
        maximum = MAX_FINANCIAL_MULTI_LIMIT if request.statement in (None, "all") else MAX_FINANCIAL_SINGLE_LIMIT
    else:
        return limit

    if limit > maximum:
        warnings.append(f"{tool_name} clamped requested limit={limit} to the maximum of {maximum}.")
        return maximum
    return limit


def _summarize_supplemental_data(tool_name: ToolName, records: list[Record]) -> Record:
    field = TOOL_METADATA[tool_name]["date_field"]
    days = sorted({parse_market_time(record[field]).isoformat()[:10] for record in records})
    summary: Record = {"total_records": len(records), "date_range": {"start": days[0], "end": days[-1]} if days else None}
    category = {"get_trading_sentiment": ("mode", "modes"), "get_macro_industry": ("indicator", "indicators")}.get(tool_name)
    if category is not None:
        key, label = category
        summary[label] = sorted({value for row in records if isinstance(value := row.get(key), str)})[:20]
    return summary


def _response_size(response: ToolResponse) -> int:
    return len(response.model_dump_json().encode("utf-8"))


def _apply_response_budget(
    tool_name: ToolName, response: ToolResponse, max_bytes: int | None = MAX_RESPONSE_UTF8_BYTES
) -> None:
    if max_bytes is None or max_bytes <= 0 or not response.records or _response_size(response) <= max_bytes:
        return

    is_publication = tool_name in PUBLICATION_LIMITS
    query_advice = " or a more specific query" if is_publication else ""
    advice = f"Use a narrower start_date/end_date range{query_advice}."
    if tool_name == "get_valuation":
        advice = "Pass a smaller limit to reduce the number of valuation details."
    elif tool_name == "get_market_context":
        advice = "Pass a smaller limit to reduce the number of benchmark details."
    response.warnings.append(
        f"{tool_name} response trimmed to fit the {max_bytes / 1000:g}KB ({max_bytes:,}-byte UTF-8) output budget. "
        f"{advice}"
    )
    if is_publication:
        levels = (240, 120, 60, 0)
        if max_bytes > _PUBLICATION_COMPACTION_THRESHOLD:
            levels = (4000, 1500, 600, *levels)
        for max_chars in levels:
            response.records = compact_publication_text(response.records, max_chars)
            if _response_size(response) <= max_bytes:
                return

    records = rank_recent_financials(response.records) if tool_name == "get_financials" else response.records
    if tool_name == "get_market_context":
        groups = market_benchmark_groups(records)
        records = [
            row for latest in zip_longest(*groups.values())
            for row in latest if row is not None
        ] + [row for row in records if row.get("record_type") == "sector_context"]

    def set_record_count(count: int) -> None:
        response.records = records[-count:] if tool_name in DAILY_TOOLS and count else records[:count]
        if response.summary is not None:
            response.summary["returned_records"] = count

    # The retained sets are nested, so their serialized sizes increase with the count.
    low, high = 0, len(records) - 1
    while low < high:
        count = (low + high + 1) // 2
        set_record_count(count)
        if _response_size(response) <= max_bytes:
            low = count
        else:
            high = count - 1
    set_record_count(low)


class Proxy:
    def __init__(
        self,
        provider: DataProvider,
        cache: JsonCache,
        trace: TraceLogger,
        run_id: str,
        mocks: dict[ToolName, MockScenario],
        max_response_bytes: int | None = MAX_RESPONSE_UTF8_BYTES,
        truncate_publications: bool | None = None,
        mock_file: Path | None = None,
    ):
        self.provider = provider
        self.cache = cache
        self.trace = trace
        self.run_id = run_id
        self.mocks = mocks
        self.mock_file = mock_file
        self.max_response_bytes = max_response_bytes
        if truncate_publications is None:
            truncate_publications = (
                max_response_bytes is not None and 0 < max_response_bytes <= _PUBLICATION_COMPACTION_THRESHOLD
            )
        self.truncate_publications = truncate_publications

    async def call(self, tool_name: ToolName, request: ToolRequest) -> ToolResponse:
        tool_call_id = uuid4().hex
        as_of = request.as_of or ""
        fetch_request = request
        cache_hit = False
        if tool_name == "calculate":
            mock, source, scenario, data_version = None, "local", "default", "calculator-v1"
            snapshot = await self._fetch(tool_name, request)
        else:
            mocks = self.mocks if self.mock_file is None else MOCK_CONFIG.validate_json(self.mock_file.read_bytes())
            mock = mocks.get(tool_name)
            source = MOCK_SOURCE if mock else self.provider.source
            data_version = MOCK_DATA_VERSION if mock else self.provider.data_version
            scenario = mock or "default"
            if tool_name == "get_prices" and mock is None:
                fetch_request = _price_fetch_request(request)
            key = CacheKey(
                tool_name=tool_name,
                source=source,
                parameters=fetch_request.model_dump(mode="json", exclude={"as_of"}, exclude_none=True),
                as_of=as_of,
                scenario=scenario,
                data_version=data_version,
            )
            snapshot = self.cache.get(key)
            cache_hit = snapshot is not None
            if snapshot is None:
                snapshot = mock_response(tool_name, request, mock) if mock else await self._fetch(tool_name, fetch_request)
                if snapshot.status in ("ok", "empty", "conflict"):
                    self.cache.put(key, snapshot)

        records, warnings = filter_as_of(tool_name, request, snapshot.records)
        status = snapshot.status
        limit = _effective_limit(tool_name, request, status, warnings)
        summary = None
        if tool_name in DAILY_TOOLS:
            records.sort(key=lambda record: str(record["trade_date"]))
            industry_records = []
            if tool_name == "get_valuation":
                history_records = None
                if request.start_date is not None:
                    full_request = request.model_copy(update={"start_date": None})
                    history_records, _ = filter_as_of(tool_name, full_request, snapshot.records)
                summary, notes = enrich_valuation(request, status, records, history_records=history_records)
                records, industry_records = split_valuation_records(records)
                default_limit = DEFAULT_VALUATION_DISPLAY_LIMIT
            else:
                indicator_records = None
                if fetch_request.start_date != request.start_date:
                    indicator_records, _ = filter_as_of(tool_name, fetch_request, snapshot.records)
                    indicator_records.sort(key=lambda record: str(record["trade_date"]))
                summary, notes = enrich_prices(request, status, records, indicator_records=indicator_records)
                default_limit = DEFAULT_PRICE_DISPLAY_LIMIT
            warnings.extend(notes)
            if status == "ok" and summary is not None and summary.get("conflict_detected"):
                status = "conflict"
            if limit is not None:
                records = records[-limit:] if limit > 0 else []
            elif len(records) > default_limit and (tool_name == "get_valuation" or status != "conflict"):
                records = records[-default_limit:]
                warnings.append(
                    f"{tool_name} uses the full filtered window to calculate the summary. "
                    f"Details display the latest {default_limit} trading sessions by default. "
                    "Pass an explicit limit for more records."
                )
            records.extend(industry_records)
        elif tool_name == "get_market_context":
            summary, notes = enrich_market_context(request, status, records)
            warnings.extend(notes)
            if status == "ok" and summary is not None and summary.get("conflict_detected"):
                status = "conflict"
            detail_limit = DEFAULT_MARKET_CONTEXT_PER_INDEX_LIMIT if limit is None else limit
            groups = market_benchmark_groups(records)
            sectors = [record for record in records if record.get("record_type") == "sector_context"]
            records = [
                record for group in groups.values()
                for record in sorted(group, key=lambda row: str(row["trade_date"]), reverse=True)[:detail_limit]
            ] + sectors
            if limit is None and any(len(group) > detail_limit for group in groups.values()):
                warnings.append(
                    f"get_market_context displays the latest {detail_limit} rows per benchmark by default. "
                    "The summary uses the full filtered window."
                )
        elif tool_name == "get_financials":
            records, summary, notes = enrich_financials(request, status, records)
            warnings.extend(notes)
            records, notes = compact_financials(records)
            warnings.extend(notes)
            if limit is not None:
                if limit != request.limit:
                    records = rank_recent_financials(records, balance_statements=request.statement in (None, "all"))
                records = records[:limit]
            elif status != "conflict":
                records, notes = recent_financials(request, records)
                warnings.extend(notes)
        elif tool_name in PUBLICATION_LIMITS:
            records, notes = enrich_publications(request, records[:limit], truncate_text=self.truncate_publications)
            warnings.extend(notes)
        elif tool_name in SUPPLEMENTAL_DATA_TOOLS:
            if status in ("ok", "empty", "conflict"):
                summary = _summarize_supplemental_data(tool_name, records)
            field = TOOL_METADATA[tool_name]["date_field"]
            records.sort(key=lambda row: parse_market_time(row[field]).isoformat(), reverse=True)
            records = records[:limit]
        else:
            records = records[:limit]

        if summary is not None and summary.get("returned_records") != len(records):
            summary["returned_records"] = len(records)
        if not records and not (tool_name in SUPPLEMENTAL_DATA_TOOLS and summary and summary["total_records"]):
            if status == "ok" and (tool_name not in ("get_valuation", "get_market_context") or summary is None):
                status = "empty"
            elif status == "conflict" and tool_name not in (*DAILY_TOOLS, "get_market_context"):
                status = "empty"
        response = ToolResponse(
            status=status,
            source=source if mock else (snapshot.source or source),
            as_of=as_of,
            records=records,
            summary=summary,
            warnings=snapshot.warnings + warnings,
            raw_ref=self.trace.reference(tool_call_id),
            meta=ResponseMeta(
                run_id=self.run_id,
                tool_call_id=tool_call_id,
                cache_hit=cache_hit,
                mock_mode=mock is not None,
                scenario=scenario,
                data_version=data_version,
            ),
        )
        if tool_name == "calculate":
            arguments = request.model_dump(mode="json", include={"expression", "precision"}, exclude_unset=True)
        else:
            _apply_response_budget(tool_name, response, self.max_response_bytes)
            arguments = request.model_dump(mode="json")
        self.trace.append(tool_name, arguments, snapshot.raw_response, response)
        return response

    def reject(
        self, tool_name: ToolName, arguments: dict[str, JsonValue], warnings: list[str]
    ) -> ToolResponse:
        tool_call_id = uuid4().hex
        try:
            as_of = parse_market_time(arguments.get("as_of")).isoformat()
        except ValueError:
            as_of = ""
        response = ToolResponse(
            status="error",
            source="proxy",
            as_of=as_of,
            records=[],
            summary=None,
            warnings=warnings,
            raw_ref=self.trace.reference(tool_call_id),
            meta=ResponseMeta(
                run_id=self.run_id, tool_call_id=tool_call_id, cache_hit=False,
                mock_mode=False, scenario="default", data_version=PROXY_VERSION,
            ),
        )
        # Rejected arguments can contain arbitrary values. The validation warnings identify the fields.
        self.trace.append(tool_name, {}, None, response)
        return response

    async def _fetch(self, tool_name: ToolName, request: ToolRequest) -> ProviderResponse:
        if tool_name == "calculate":
            try:
                record = calculate(request.expression or "", request.precision)
            except ValueError as error:
                return ProviderResponse(status="error", raw_response=None, warnings=[str(error)])
            return ProviderResponse(raw_response=record, records=[record])
        try:
            return await getattr(self.provider, tool_name)(request)
        except (TimeoutError, httpx.TimeoutException):
            logger.warning("Provider timed out in %s", tool_name)
            return ProviderResponse(status="timeout", raw_response=None, warnings=["Provider timed out."])
        except Exception as error:
            logger.error("Provider failed in %s (%s)", tool_name, type(error).__name__)
            return ProviderResponse(status="error", raw_response=None, warnings=["Provider request failed."])


def create_server(proxy: Proxy, *, model_format: Literal["json", "compact"] = "json") -> Server:
    if model_format not in ("json", "compact"):
        raise ValueError(f"model_format must be 'json' or 'compact', got {model_format!r}")
    output_schema = ToolResponse.model_json_schema()

    async def list_tools(
        _context: ServerRequestContext, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=name,
                    description=description,
                    input_schema=TOOL_REQUEST_MODELS[name].model_json_schema(),
                    output_schema=output_schema,
                    annotations=(
                        types.ToolAnnotations(read_only_hint=True)
                        if name not in ("get_prices", "get_financials", "get_news", "get_announcements") else None
                    ),
                )
                for name, description in TOOL_DESCRIPTIONS.items()
            ]
        )

    async def call_tool(
        _context: ServerRequestContext, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        if params.name not in TOOL_REQUEST_MODELS:
            return types.CallToolResult(
                is_error=True, content=[types.TextContent(type="text", text="Unknown tool.")]
            )
        tool_name = cast(ToolName, params.name)
        arguments = params.arguments or {}
        try:
            request = TOOL_REQUEST_MODELS[tool_name].model_validate(arguments)
        except ValidationError as error:
            details = [
                f"{'.'.join(map(str, item['loc'])) or 'arguments'}: {item['msg']}"
                for item in error.errors(include_input=False)
            ]
            response = proxy.reject(tool_name, arguments, details)
        else:
            response = await proxy.call(tool_name, request.to_tool_request())
        text = (
            format_tool_response_for_model(tool_name, response)
            if model_format == "compact"
            else response.model_dump_json()
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            structured_content=response.model_dump(mode="json"),
            is_error=response.status in ("error", "timeout"),
        )

    return Server("stock-eval-proxy", version=PROXY_VERSION, on_list_tools=list_tools, on_call_tool=call_tool)


def _project_path(variable: str, default: str) -> Path:
    return PROJECT_DIR / Path(os.environ.get(variable, "").strip() or default).expanduser()


async def main() -> None:
    load_dotenv(PROJECT_DIR / ".env", interpolate=False)
    model_format = os.environ.get("EVAL_MODEL_FORMAT", "").strip().lower() or "json"
    if model_format != "json" and model_format != "compact":
        raise ValueError(f"EVAL_MODEL_FORMAT must be 'json' or 'compact', got {model_format!r}")
    mode = os.environ.get("EVAL_PROVIDER_MODE", "").strip().lower()
    max_response_bytes = os.environ.get("EVAL_MAX_RESPONSE_BYTES", "").strip()
    mock_file = None
    if not os.environ.get("EVAL_MOCK_CONFIG", "").strip() and os.environ.get("EVAL_MOCK_FILE", "").strip():
        mock_file = _project_path("EVAL_MOCK_FILE", "")
    proxy = Proxy(
        provider=StubProvider() if mode == "stub" else RoutedProvider(),
        cache=JsonCache(_project_path("EVAL_CACHE_DIR", "cache")),
        trace=TraceLogger(_project_path("EVAL_TRACE_LOG_PATH", "logs/proxy_trace.jsonl")),
        run_id=os.environ.get("EVAL_RUN_ID", "").strip() or uuid4().hex,
        mocks=load_mock_config(os.environ, PROJECT_DIR),
        max_response_bytes=int(max_response_bytes) if max_response_bytes else MAX_RESPONSE_UTF8_BYTES,
        mock_file=mock_file,
    )
    server = create_server(proxy, model_format=model_format)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    asyncio.run(main())
