"""Hithink MCP daily A-share prices."""

from datetime import UTC, datetime, time, timedelta

from ..schemas import MARKET_TZ, Record, ToolRequest, end_of_day
from .base import ProviderResponse
from .mcp_http import McpError, McpHttpClient, McpProvider
from .normalization import ashare_symbol, date_window, number, price_record

HITHINK_URL = "https://fuyao.aicubes.cn/mcp/a-share"
ADJUSTMENTS = {"none": "none", "qfq": "forward", "hfq": "backward"}
PRICE_FIELDS = {
    "open": "open_price", "high": "high_price", "low": "low_price", "close": "close_price",
    "volume": "volume", "amount": "turnover",
}
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
MILLISECOND = timedelta(milliseconds=1)


class HithinkProvider(McpProvider):
    source = "hithink"
    data_version = "hithink-mcp-v1"

    def __init__(self, client: McpHttpClient | None = None):
        super().__init__(client or McpHttpClient(HITHINK_URL, "X-api-key", "HITHINK_API_KEY"))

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
