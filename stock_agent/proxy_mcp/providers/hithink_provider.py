"""Hithink MCP prices, corporate actions and trading sentiment."""

import asyncio
from datetime import UTC, date, datetime, time, timedelta

from ..schemas import MARKET_TZ, Record, ToolRequest, end_of_day
from .base import ProviderResponse
from .mcp_http import McpError, McpHttpClient, McpProvider
from .normalization import ashare_symbol, date_window, first_value, market_date, number, price_record, row_symbol

HITHINK_URL = "https://fuyao.aicubes.cn/mcp/a-share"
ADJUSTMENTS = {"none": "none", "qfq": "forward", "hfq": "backward"}
PRICE_FIELDS = {
    "open": "open_price", "high": "high_price", "low": "low_price", "close": "close_price",
    "volume": "volume", "amount": "turnover",
}
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
MILLISECOND = timedelta(milliseconds=1)
SENTIMENT_TOOLS = {
    "dragon_tiger": "get_a_share_special_data_dragon_tiger_list",
    "hot_rank": "get_a_share_special_data_hot_stock_rank_trend",
    "limit_pool": "get_a_share_special_data_limit_up_pool",
    "anomaly": "get_a_share_special_data_anomaly_analysis_stock",
}
ACTION_FIELDS = {
    "cash_dividend": ("cash_dividend", "cash_dividend_per_share", "cash_per_share", "dividend_cash", "dividend", "cash"),
    "bonus_share": ("bonus_share", "bonus_shares", "bonus_share_ratio", "bonus_ratio", "stock_dividend", "send_share"),
    "rights_issue": ("rights_issue", "rights_issue_ratio", "rights_ratio", "rights_share", "rights_shares", "allotment_ratio"),
    "adjust_factor": ("adjust_factor", "adjustment_factor", "adj_factor", "factor"),
}
SENTIMENT_FIELDS = {
    "dragon_tiger": {
        "net_buy": ("net_buy", "net_buy_amount", "net_amount"),
        "buy_amount": ("buy_amount", "total_buy_amount", "buy"),
        "sell_amount": ("sell_amount", "total_sell_amount", "sell"),
    },
    "hot_rank": {
        "rank": ("rank", "hot_rank", "hot_stock_rank", "ranking"),
        "hot_value": ("hot_value", "hot_stock_value", "heat", "hot", "score"),
    },
    "limit_pool": {
        "consecutive_limit_days": ("consecutive_limit_days", "limit_up_days", "limit_days"),
        "change_pct": ("change_pct", "pct_chg", "change_ratio"), "amount": ("amount", "turnover"),
    },
    "anomaly": {"change_pct": ("change_pct", "pct_chg", "change_ratio")},
}


def _rows(payload: Record) -> list[Record]:
    if payload.get("code") not in (0, "0"):
        raise McpError("Hithink rejected the query.")
    data = payload.get("data")
    if data is None or data == {}:
        return []
    if isinstance(data, dict):
        rows = first_value(data, "item", "items", "rows", "records", "list")
        if rows is None and first_value(data, "thscode", "symbol", "stock_code", "code") is not None:
            return [data]
        if rows is None and isinstance(data.get("summary"), dict):
            return []
    else:
        rows = data
    if not isinstance(rows, list):
        raise McpError("Hithink returned an unrecognized table.")
    return [row for row in rows if isinstance(row, dict)]


def _day(row: Record, cutoff: datetime, *fields: str, default: date | None = None) -> date | None:
    value = first_value(row, *fields)
    if value is not None:
        return market_date(value, cutoff)
    millis = first_value(row, "date_ms", "trade_date_ms", "ex_date_ms", "timestamp")
    if millis is None:
        return default
    numeric = number(millis)
    if numeric is None:
        return market_date(millis, cutoff)
    try:
        instant = EPOCH + timedelta(milliseconds=numeric)
        return market_date(instant, cutoff)
    except OverflowError:
        return None


def _security(row: Record) -> str | None:
    return row_symbol(first_value(row, "thscode", "ths_code", "symbol", "stock_code", "security_code", "code"))


def _corporate_actions(payload: Record, request: ToolRequest, symbol: str) -> list[Record]:
    records: list[Record] = []
    for row in _rows(payload):
        if _security(row) not in (None, symbol):
            continue
        disclosure = first_value(row, "announcement_date", "disclosure_date", "notice_date")
        if disclosure is not None and market_date(disclosure, request.cutoff) is None:
            continue
        day = _day(row, request.cutoff, "ex_date", "event_date", "date")
        if day is None:
            continue
        amounts = {field: number(first_value(row, *aliases)) for field, aliases in ACTION_FIELDS.items()}
        label = str(first_value(row, "action_type", "event_type", "type") or "").strip().lower()
        kind = label
        if kind not in ("dividend", "bonus", "rights"):
            kind = "corporate_action"
            for field, action, markers in (
                ("cash_dividend", "dividend", ("分红", "派息", "派现")),
                ("bonus_share", "bonus", ("送股", "转增")),
                ("rights_issue", "rights", ("配股",)),
            ):
                if amounts[field] or any(marker in label for marker in markers):
                    kind = action
                    break
        if request.action_type not in (None, "all", kind):
            continue
        record: Record = {"symbol": symbol, "event_date": day.isoformat(), "action_type": kind,
                          **amounts, "source": "hithink"}
        for field in ("event_id", "title", "summary", "description", "reason", "record_date", "announcement_date"):
            if field in row:
                record[field] = row[field]
        records.append(record)
    return records


def _sentiment(payload: Record, cutoff: datetime, mode: str, symbol: str, start: date, end: date) -> list[Record]:
    records: list[Record] = []
    rows = _rows(payload)
    data = payload.get("data")
    if mode == "dragon_tiger" and isinstance(data, dict) and isinstance(data.get("summary"), dict):
        rows.append(data["summary"])
    for row in rows:
        day = _day(row, cutoff, "trade_date", "date", "event_date", default=None if mode == "hot_rank" else end)
        if day is None or not start <= day <= end or (mode in ("dragon_tiger", "limit_pool") and day != end):
            continue
        security = _security(row)
        if mode in ("hot_rank", "anomaly"):
            if security not in (None, symbol):
                continue
            security = symbol
        record: Record = {"trade_date": (end if mode == "anomaly" else day).isoformat(),
                          "mode": mode, "symbol": security}
        record.update({field: number(first_value(row, *aliases)) for field, aliases in SENTIMENT_FIELDS[mode].items()})
        reason = first_value(row, "reason", "on_list_reason", "listing_reason", "anomaly_reason", "description", "type")
        if mode in ("dragon_tiger", "anomaly") or reason is not None:
            record["reason"] = reason
        if (name := first_value(row, "stock_name", "security_name", "name")) is not None:
            record["name"] = name
        for field in ("summary", "market_record_count"):
            if field in row:
                record[field] = row[field]
        records.append(record)

    if mode in ("hot_rank", "anomaly"):
        return records
    matching = [record for record in records if record["symbol"] == symbol]
    if matching:
        return matching
    if mode == "limit_pool":
        return records[:20]
    if market_summary := [record for record in records if record["symbol"] is None]:
        return market_summary
    if records:
        return [{"trade_date": end.isoformat(), "mode": mode, "symbol": None, "market_record_count": len(records)}]
    return []


class HithinkProvider(McpProvider):
    source = "hithink"
    data_version = "hithink-mcp-v1"

    def __init__(self, client: McpHttpClient | None = None):
        super().__init__(client or McpHttpClient(HITHINK_URL, "X-api-key", "HITHINK_API_KEY"))

    async def get_corporate_actions(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        start, end = date_window(request, 365 * 3)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        return await self._call_tool(
            "get_a_share_corporate_actions_adjustment_factors",
            {"thscode": symbol, "from": start.isoformat(), "to": end.isoformat()},
            lambda payload: _corporate_actions(payload, request, symbol),
        )

    async def get_trading_sentiment(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        start, end = date_window(request, 365)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        start = max(start, end - timedelta(days=min(364, end.toordinal() - 1)))
        end_iso = end.isoformat()
        arguments: dict[str, Record] = {
            "dragon_tiger": {"date": end_iso, "board_type": "all"},
            "hot_rank": {"thscode": symbol, "start_date": start.isoformat(), "end_date": end_iso},
            "limit_pool": {"date_ms": (datetime.combine(end, time.min, tzinfo=MARKET_TZ) - EPOCH) // MILLISECOND},
            "anomaly": {"thscodes": symbol},
        }

        async def fetch(mode: str) -> ProviderResponse:
            return await self._call_tool(
                SENTIMENT_TOOLS[mode], arguments[mode],
                lambda payload: _sentiment(payload, request.cutoff, mode, symbol, start, end),
            )

        mode = request.mode or "all"
        if mode != "all":
            return await fetch(mode)
        modes = ("dragon_tiger", "hot_rank")
        responses = await asyncio.gather(*(fetch(mode) for mode in modes))
        records = [record for response in responses for record in response.records]
        status = "ok" if records else next(
            (status for status in ("timeout", "error", "unavailable") if any(r.status == status for r in responses)),
            "empty",
        )
        return ProviderResponse(
            source=self.source, status=status, records=records,
            raw_response={mode: response.raw_response for mode, response in zip(modes, responses, strict=True)},
            warnings=[warning for response in responses for warning in response.warnings],
        )

    async def get_prices(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        start, end = date_window(request, 120)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        if (end - start).days >= 3653:
            return ProviderResponse(source=self.source, status="unavailable", raw_response=None,
                                    warnings=["Hithink supports price windows up to ten years."])
        adjust = request.adjust or "none"
        symbol = f"{code}.{exchange}"
        arguments: Record = {
            "thscode": symbol,
            "start": (datetime.combine(start, time.min, tzinfo=MARKET_TZ) - EPOCH) // MILLISECOND,
            "end": (min(end_of_day(end), request.cutoff) - EPOCH) // MILLISECOND,
            "interval": "1d",
            "adjust": ADJUSTMENTS[adjust],
        }
        return await self._call_tool(
            "get_a_share_prices_historical", arguments,
            lambda payload: self._prices(payload, adjust, symbol),
        )

    @staticmethod
    def _prices(payload: Record, adjust: str, symbol: str) -> list[Record]:
        if payload.get("code") != 0:
            raise McpError("Hithink rejected the historical prices query.")
        data = payload.get("data")
        if data is None:
            return []
        if not isinstance(data, dict) or not isinstance(data.get("item"), list):
            raise McpError("Hithink returned an unrecognized price table.")
        if data.get("adjust") not in (None, ADJUSTMENTS[adjust]) or data.get("thscode") not in (None, symbol):
            raise McpError("Hithink returned a different symbol or price adjustment.")
        records = []
        for row in data["item"]:
            millis = number(row.get("date_ms")) if isinstance(row, dict) else None
            if millis is None:
                continue
            try:
                day = datetime.fromtimestamp(millis / 1000, tz=MARKET_TZ).date().isoformat()
            except (OSError, OverflowError, ValueError):
                continue
            record = price_record(row, day, PRICE_FIELDS, adjust)
            if record is not None:
                records.append(record)
        return sorted(records, key=lambda row: str(row["trade_date"]))
