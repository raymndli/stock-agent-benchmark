"""Render tool responses as compact text for the model."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator

from pydantic import JsonValue

from .as_of_filter import WITHHELD_FINANCIAL_FIELDS
from .enrichment import INDUSTRY_BENCHMARK_FIELDS, split_valuation_records
from .schemas import Record, ToolName, ToolResponse

_STATEMENTS = ("income", "balance", "cashflow", "other")
_FINANCIAL_METADATA = (
    "REPORT_DATE", "report_date", "REPORT_TYPE", "REPORT_DATE_NAME", "NOTICE_DATE", "UPDATE_DATE",
    "CURRENCY", "period_type", "update_status", "values_withheld", "quality_flags", "symbol", "statement",
    "SECUCODE", "SECURITY_CODE", "SECURITY_NAME_ABBR", "UNIT", "AMOUNT_UNIT", "REPORT_SCOPE",
    "CONSOLIDATION_SCOPE", "currency", "unit", "report_scope", "consolidation_scope", "source",
)
_WITHHELD_METADATA = {*WITHHELD_FINANCIAL_FIELDS, *_FINANCIAL_METADATA}
_PRICE_FIELDS = ("trade_date", "open", "high", "low", "close", "volume", "amount", "adjust")
_VALUATION_FIELDS = (
    "trade_date", "close", "total_market_cap", "pe_ttm", "pe_static", "pb", "ps_ttm", "pcf_ttm", "peg",
    "total_shares", "circulating_market_cap", "circulating_shares",
)
_BENCHMARK_FIELDS = ["index_code", "index_name", "trade_date", "close", "open", "high", "low", "volume", "amount"]
_PUBLICATION_BODY_FIELDS = ("summary", "content", "snippet")


def format_tool_response_for_model(tool_name: ToolName, response: ToolResponse) -> str:
    """Show warnings and summary first, followed by the tool's record view."""
    lines = [f"status: {response.status}", f"source: {response.source}", f"as_of: {response.as_of}"]
    if response.warnings:
        lines.append("warnings:")
        lines.extend(f"- {warning}" for warning in response.warnings)
    if response.summary:
        lines.append(f"summary: {_compact_json(response.summary)}")
    if not response.records:
        lines.append("records: []")
        return "\n".join(lines)

    lines.extend(("records:", ""))
    if tool_name == "get_financials":
        lines.extend(_financial_tables(response.records))
    elif tool_name == "get_market_context":
        lines.extend(_market_context_entries(response.records))
    elif tool_name == "get_valuation":
        lines.extend(_valuation_entries(response.records))
    elif tool_name == "get_prices":
        lines.extend(_daily_table(response.records, _PRICE_FIELDS))
    else:
        lines.extend(_publication_entries(response.records))
    return "\n".join(lines)


def _compact_json(value: JsonValue) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _display(value: JsonValue) -> str:
    if value is None or value == "":
        return "-"
    return value if isinstance(value, str) else _compact_json(value)


def _table_row(cells: Iterable[JsonValue]) -> str:
    escaped = (
        _display(cell).replace("\\", "\\\\").replace("|", r"\|")
        .replace("\r\n", "<br>").replace("\r", "<br>").replace("\n", "<br>")
        for cell in cells
    )
    return "|" + "|".join(escaped) + "|"


def _table(headers: list[str], rows: Iterable[Iterable[JsonValue]]) -> Iterator[str]:
    yield _table_row(headers)
    yield "|" + "---|" * len(headers)
    yield from map(_table_row, rows)


def _ordered_fields(fields: dict[str, None], priority: tuple[str, ...]) -> list[str]:
    return [field for field in priority if field in fields] + [field for field in fields if field not in priority]


def _daily_table(records: list[Record], priority: tuple[str, ...]) -> Iterator[str]:
    fields = _ordered_fields(dict.fromkeys(field for record in records for field in record), priority)
    if fields:
        yield from _table(fields, ([record.get(field) for field in fields] for record in records))
    else:
        yield from _table(["record"], ([record] for record in records))


def _valuation_entries(records: list[Record]) -> Iterator[str]:
    stock_records, industry_records = split_valuation_records(records)
    if stock_records:
        yield from _daily_table(stock_records, _VALUATION_FIELDS)
    if industry_records:
        if stock_records:
            yield ""
        yield "### industry_benchmark"
    for row in industry_records:
        yield "- " + " | ".join(
            f"{field}={_display(row[field])}{'%' if field.endswith('_pct') else ''}"
            for field in INDUSTRY_BENCHMARK_FIELDS if row.get(field) is not None
        )


def _market_context_entries(records: list[Record]) -> Iterator[str]:
    benchmarks = [row for row in records if row.get("record_type") == "benchmark_index"]
    sectors = [row for row in records if row.get("record_type") == "sector_context"]
    if benchmarks:
        yield from _table(_BENCHMARK_FIELDS, ([row.get(field) for field in _BENCHMARK_FIELDS] for row in benchmarks))
    if sectors:
        if benchmarks:
            yield ""
        yield "### sector_context"
    for row in sectors:
        name = _display(row.get("sector_name"))
        parts = [f"{name} ({_display(row.get('window_start'))} to {_display(row.get('window_end'))})"]
        if row.get("period_change_pct") is not None:
            parts.append(f"period_change_pct={_display(row['period_change_pct'])}%")
        if row.get("text"):
            parts.append(_display(row["text"]))
        yield "- " + " | ".join(parts)


def _financial_tables(records: list[Record]) -> Iterator[str]:
    groups: dict[str, list[Record]] = {statement: [] for statement in _STATEMENTS}
    for record in records:
        statement = record.get("statement")
        group = statement if isinstance(statement, str) and statement in groups else "other"
        if record.get("values_withheld") is True:
            record = {field: value for field, value in record.items() if field in _WITHHELD_METADATA}
            flags = record.get("quality_flags")
            if isinstance(flags, dict):
                # Diagnostics in an older record can still carry the original amounts.
                record["quality_flags"] = {
                    field: value for field, value in flags.items()
                    if field not in ("anomalies", "estimate_signals") or value == []
                }
        groups[group].append(record)

    first = True
    for statement, group_records in groups.items():
        if not group_records:
            continue
        if not first:
            yield ""
        first = False
        yield f"### {statement}"
        yield ""
        yield from _financial_table(group_records)


def _financial_table(records: list[Record]) -> Iterator[str]:
    dates = [_display(record.get("report_date") or record.get("REPORT_DATE") or "unknown") for record in records]
    totals = Counter(dates)
    seen: Counter[str] = Counter()
    headers = ["field"]
    for date in dates:
        seen[date] += 1
        headers.append(f"{date} (#{seen[date]})" if totals[date] > 1 else date)

    present = dict.fromkeys(
        field for record in records for field, value in record.items()
        if field in _FINANCIAL_METADATA or (value is not None and value != "")
    )
    fields = _ordered_fields(present, _FINANCIAL_METADATA)
    yield from _table(headers, ([field, *(record.get(field) for record in records)] for field in fields))


def _publication_entries(records: list[Record]) -> Iterator[str]:
    """Lay out publication text already cleaned by the proxy."""
    for index, record in enumerate(records, 1):
        if index > 1:
            yield ""
        header = [f"[{index}] {_display(record.get('published_at'))}", _display(record.get("title"))]
        for field in ("source", "event_id"):
            value = record.get(field)
            if value is not None and value != "":
                header.append(f"{field}={_display(value)}")
        yield " | ".join(header)
        for field in (*_PUBLICATION_BODY_FIELDS, "url"):
            value = record.get(field)
            if value is not None and value != "":
                yield _display(value)
