"""Apply the cutoff to provider-normalized records, leaving the raw payload intact."""

from datetime import date, datetime, timedelta

from .schemas import TOOL_METADATA, Record, ToolName, ToolRequest, end_of_day, parse_market_time

TIME_FIELDS: dict[ToolName, str] = {
    name: field for name, metadata in TOOL_METADATA.items()
    if name != "get_market_context" and (field := metadata["date_field"]) is not None
}
WITHHELD_FINANCIAL_FIELDS = (
    "symbol", "report_date", "REPORT_DATE", "statement", "period_type", "NOTICE_DATE", "UPDATE_DATE",
    "update_status", "values_withheld",
)


def filter_as_of(
    tool_name: ToolName, request: ToolRequest, records: list[Record]
) -> tuple[list[Record], list[str]]:
    if tool_name == "calculate":
        return records, []
    if tool_name == "get_market_context":
        return _filter_market_context(request, records)
    kept: list[Record] = []
    warnings: list[str] = []
    cutoff = request.cutoff
    field = TIME_FIELDS[tool_name]
    for index, record in enumerate(records):
        label = f"{tool_name} record[{index}]"
        if tool_name == "get_shareholders":
            report = _parse_time(record.get("report_date"))
            report_cutoff = cutoff if isinstance(report, datetime) else cutoff.date()
            if report is not None and report > report_cutoff:
                warnings.append(f"{label}: excluded because report_date is after the cutoff")
                continue
        value = _parse_time(record.get(field))
        if value is None or (field == "trade_date" and isinstance(value, datetime)):
            warnings.append(f"{label}: excluded because {field} could not be verified")
            continue

        day = value.date() if isinstance(value, datetime) else value
        if day > cutoff.date():
            continue
        if isinstance(value, datetime) and value > cutoff:
            continue

        if tool_name == "get_valuation" and record.get("record_type") == "industry_valuation":
            # A snapshot as of the end date may precede the start of a weekend window.
            if request.end_date is None or day <= request.end_date:
                kept.append(record)
            continue

        range_day: date | None = day
        if tool_name == "get_financials":
            if not isinstance(value, datetime) and end_of_day(value) > cutoff:
                warnings.append(f"{label}: NOTICE_DATE has no time to verify availability at the cutoff")
                continue
            report = _parse_time(record.get("REPORT_DATE") or record.get("report_date"))
            range_day = report.date() if isinstance(report, datetime) else report
            if range_day is not None and range_day > cutoff.date():
                warnings.append(f"{label}: excluded because REPORT_DATE is after the cutoff")
                continue

        if request.start_date is not None or request.end_date is not None:
            if range_day is None:
                warnings.append(f"{label}: excluded because REPORT_DATE could not be verified for date range filtering")
                continue
            if request.start_date is not None and range_day < request.start_date:
                continue
            if request.end_date is not None and range_day > request.end_date:
                continue
        if field == "published_at" and not isinstance(value, datetime):
            if end_of_day(value) > cutoff:
                warnings.append(f"{label}: excluded because published_at has no time to verify the cutoff")
                continue
            warnings.append(f"{label}: published_at has date-only precision; verified through end of day")
        if tool_name == "get_financials":
            record = _financial_record(record, cutoff, label, warnings)
        kept.append(record)
    return kept, warnings


def market_context_window(request: ToolRequest) -> tuple[date, date]:
    cutoff = request.cutoff.date()
    start = request.start_date or cutoff - timedelta(days=min(89, cutoff.toordinal() - 1))
    return start, min(request.end_date or cutoff, cutoff)


def _filter_market_context(request: ToolRequest, records: list[Record]) -> tuple[list[Record], list[str]]:
    start, end = market_context_window(request)
    kept: list[Record] = []
    warnings: list[str] = []
    for index, record in enumerate(records):
        label = f"get_market_context record[{index}]"
        if record.get("record_type") == "benchmark_index":
            day = _parse_time(record.get("trade_date"))
            if type(day) is not date:
                warnings.append(f"{label}: excluded because trade_date could not be verified")
            elif start <= day <= end:
                kept.append(record)
        elif record.get("record_type") == "sector_context":
            window_start = _parse_time(record.get("window_start"))
            window_end = _parse_time(record.get("window_end"))
            if type(window_start) is not date or type(window_end) is not date:
                warnings.append(f"{label}: excluded because sector window_start or window_end could not be verified")
            elif start <= window_start <= window_end <= end:
                kept.append(record)
            else:
                warnings.append(f"{label}: excluded because the sector window is outside the requested range")
    return kept, warnings


def _parse_time(value: object) -> date | datetime | None:
    try:
        return parse_market_time(value)
    except ValueError:
        return None


def _financial_record(record: Record, cutoff: datetime, label: str, warnings: list[str]) -> Record:
    period_type = record.get("period_type")
    if period_type not in ("single_quarter", "cumulative"):
        period_type = "unknown"
        warnings.append(f"{label}: period_type could not be verified")

    update_value = record.get("UPDATE_DATE")
    update_time = _parse_time(update_value)
    if update_time is None:
        update_status = "missing" if update_value in (None, "") else "unverified"
    elif isinstance(update_time, datetime):
        update_status = "after_as_of" if update_time > cutoff else "on_or_before_as_of"
    elif update_time > cutoff.date():
        update_status = "after_as_of"
    elif end_of_day(update_time) > cutoff:
        update_status = "unconfirmed_at_cutoff"
    else:
        update_status = "on_or_before_as_of"

    withhold_for_update = update_status in ("after_as_of", "unconfirmed_at_cutoff", "unverified")
    if withhold_for_update:
        warnings.append(f"{label}: financial values withheld because UPDATE_DATE is {update_status}")
    withhold = withhold_for_update or record.get("values_withheld") is True
    result = withheld_financial_metadata(record) if withhold else dict(record)
    result.update(
        period_type=period_type, UPDATE_DATE=update_value, update_status=update_status, values_withheld=withhold,
    )
    return result


def withheld_financial_metadata(record: Record) -> Record:
    return {field: record[field] for field in WITHHELD_FINANCIAL_FIELDS if field in record}
