"""Normalize fields shared by the A-share adapters."""

import re
from datetime import date, datetime, timedelta
from math import isfinite

from pydantic import JsonValue

from ..schemas import Record, ToolRequest, parse_market_time


def ashare_symbol(symbol: str) -> tuple[str, str]:
    match = re.fullmatch(r"(?:(SH|SZ|BJ))?(\d{6})(?:\.(SH|SZ|BJ))?", symbol)
    if not match or (match[1] and match[3] and match[1] != match[3]):
        raise ValueError("expected a six-digit A-share code")
    code = match[2]
    exchange = match[1] or match[3] or (
        "SH" if code.startswith("6") else "BJ" if code.startswith(("4", "8", "9")) else "SZ"
    )
    return code, exchange


def date_window(request: ToolRequest, days: int) -> tuple[date, date]:
    end = min(request.end_date or request.cutoff.date(), request.cutoff.date())
    start = request.start_date or end - timedelta(days=min(days - 1, end.toordinal() - 1))
    return start, end


def first_value(row: Record, *fields: str) -> JsonValue:
    for field in fields:
        value = row.get(field)
        if value is not None and value != "":
            return value
    return None


def row_symbol(value: object) -> str | None:
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        value = str(value).strip().upper()
        if value.isascii() and value.isdigit():
            value = value.zfill(6)
        try:
            code, exchange = ashare_symbol(value)
            return f"{code}.{exchange}"
        except ValueError:
            pass
    return None


def market_time(value: object) -> str | None:
    if isinstance(value, (date, datetime)):
        value = value.isoformat()
    if isinstance(value, str):
        value = value.strip()
        try:
            return parse_market_time(value).isoformat()
        except ValueError:
            return value or None
    return None


def market_date(value: object, cutoff: datetime) -> date | None:
    """Normalize an upstream date while checking any time precision before discarding it."""
    try:
        instant = parse_market_time(market_time(value))
    except ValueError:
        return None
    if isinstance(instant, datetime):
        return instant.date() if instant <= cutoff else None
    return instant if instant <= cutoff.date() else None


def number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        result = float(value)
    except (ValueError, OverflowError):
        return None
    return result if isfinite(result) else None


def price_record(
    row: Record, day: str, fields: dict[str, str], adjust: str, volume_multiplier: int = 1
) -> Record | None:
    record: Record = {field: number(row.get(column)) for field, column in fields.items()}
    if any(record.get(field) is None for field in ("open", "high", "low", "close")):
        return None
    volume = number(record.get("volume"))
    record["volume"] = volume * volume_multiplier if volume is not None else None
    record.update(trade_date=day, adjust=adjust)
    return record
