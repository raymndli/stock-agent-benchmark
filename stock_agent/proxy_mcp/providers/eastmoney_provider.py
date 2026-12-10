"""Eastmoney MCP disclosures, news and financial statements."""

from pydantic import JsonValue

from ..as_of_filter import market_context_window
from ..schemas import Record, ToolRequest, parse_market_time
from .base import ProviderResponse
from .mcp_http import McpError, McpHttpClient, McpProvider
from .normalization import ashare_symbol, date_window, market_time, number

EASTMONEY_URL = "https://mxapi.eastmoney.com/mxds/mcp"
STATEMENT_NAMES = {"income": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}
PERIOD_TYPES = {
    "cumulative": "cumulative", "累计": "cumulative", "年初至报告期末": "cumulative",
    "single_quarter": "single_quarter", "单季度": "single_quarter", "单季": "single_quarter",
}


def _value(row: Record, *fields: str) -> JsonValue:
    for field in fields:
        value = row.get(field)
        if value is not None and value != "":
            return value
    return None


def _tables(payload: Record) -> list[Record]:
    if payload.get("code") not in (None, 0, "0", 200, "200") or payload.get("success") is False:
        raise McpError("Eastmoney rejected the query.")
    data = payload.get("data")
    message = payload.get("message")
    if not data and isinstance(message, str) and any(
        marker in message for marker in ("失败", "异常", "限流", "未授权", "超时")
    ):
        raise McpError("Eastmoney could not complete the query.")
    if data is None and "data" in payload:
        return []
    tables = data if isinstance(data, list) else [data]
    records: list[Record] = []
    for table in tables:
        if not isinstance(table, dict) or not isinstance(table.get("items"), list):
            raise McpError("Eastmoney returned an unrecognized table.")
        columns = table.get("columns")
        for item in table["items"]:
            if isinstance(item, dict):
                records.append(item)
            elif (isinstance(item, list) and isinstance(columns, list) and len(item) == len(columns)
                  and all(isinstance(column, str) for column in columns)):
                records.append(dict(zip(columns, item, strict=True)))
            else:
                raise McpError("Eastmoney returned an unrecognized table row.")
    return records


def _articles(payload: Record) -> list[Record]:
    return [
        {"published_at": market_time(_value(row, "发布时间", "公告日期", "published_at")),
         "title": _value(row, "标题", "title"),
         "url": _value(row, "跳转链接", "链接", "url"),
         "source": _value(row, "来源", "source") or "东方财富",
         "summary": _value(row, "摘要", "summary"),
         "event_id": _value(row, "代码", "event_id")}
        for row in _tables(payload)
    ]


def _financials(payload: Record, symbol: str, statement: str) -> list[Record]:
    records: list[Record] = []
    for row in _tables(payload):
        security = _value(row, "SECUCODE", "SECURITY_CODE", "证券代码", "股票代码", "symbol")
        if security is not None:
            try:
                code, exchange = ashare_symbol(str(security).upper())
            except ValueError:
                continue
            if f"{code}.{exchange}" != symbol:
                continue
        report_date = market_time(_value(row, "REPORT_DATE", "报告期", "报告日期", "report_date"))
        try:
            parse_market_time(report_date)
        except ValueError:
            continue
        statement_value = _value(row, "statement", "报表类型", "报表")
        if statement_value is None:
            kind = statement if statement != "all" else None
        else:
            kind = next((key for key, name in STATEMENT_NAMES.items() if statement_value in (key, name)), None)
            if statement != "all" and kind != statement:
                continue
        period = _value(row, "period_type", "报告口径", "期间口径", "统计口径")
        records.append({
            **row, "symbol": symbol, "statement": kind, "REPORT_DATE": report_date, "report_date": report_date,
            "NOTICE_DATE": market_time(_value(row, "NOTICE_DATE", "公告日期", "披露日期", "公告时间", "披露时间")),
            "UPDATE_DATE": market_time(_value(row, "UPDATE_DATE", "更新日期", "更新日期时间", "更新时间")),
            "period_type": PERIOD_TYPES.get(str(period)),
        })
    return records


def _sectors(payload: Record) -> list[Record]:
    records: list[Record] = []
    for row in _tables(payload):
        name = _value(row, "sector_name", "板块名称", "板块简称", "行业名称", "行业")
        change = _value(row, "period_change_pct", "区间涨跌幅", "区间涨跌幅(%)", "区间涨跌幅（%）")
        if isinstance(change, str):
            change = change.strip().rstrip("%％")
        change_pct = number(change)
        text = _value(row, "text", "summary", "板块表现")
        text = " ".join(text.split())[:240] if isinstance(text, str) else ""
        if change_pct is None and not text:
            continue
        record: Record = {
            "record_type": "sector_context",
            # The response must attest to its own dates. A query window alone does not verify the data.
            "window_start": market_time(_value(row, "window_start", "start_date", "区间起始日", "开始日期", "起始日期")),
            "window_end": market_time(_value(row, "window_end", "end_date", "区间截止日", "结束日期", "截止日期")),
        }
        if isinstance(name, str) and name.strip():
            record["sector_name"] = name.strip()
        if change_pct is not None:
            record["period_change_pct"] = change_pct
        if text:
            record["text"] = text
        records.append(record)
    return records


class EastmoneyProvider(McpProvider):
    source = "eastmoney"
    data_version = "eastmoney-mcp-v1"

    def __init__(self, client: McpHttpClient | None = None):
        super().__init__(client or McpHttpClient(EASTMONEY_URL, "em_api_key", "EASTMONEY_API_KEY"))

    async def get_announcements(self, request: ToolRequest) -> ProviderResponse:
        return await self._get_articles(request, "mx_finance_search_notice", "上市公司公告", 30)

    async def get_news(self, request: ToolRequest) -> ProviderResponse:
        return await self._get_articles(request, "mx_finance_search_news", "个股新闻资讯", 7)

    async def get_market_context(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        start, end = market_context_window(request)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        query = (
            f"查询 {code}.{exchange} 截至 {end} 当时所属的行业板块，从 {start} 到 {end} 的区间涨跌幅（%）。"
            "按板块返回表格，包含板块名称、区间起始日、区间截止日（YYYY-MM-DD）和区间涨跌幅。"
            "仅使用区间内的实际历史数据，无法核实当时所属行业或统计区间时返回空结果。"
        )
        return await self._call_tool("mx_index_block_finance_data", {"query": query}, _sectors)

    async def _get_articles(
        self, request: ToolRequest, tool: str, subject: str, lookback_days: int
    ) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        start, end = date_window(request, lookback_days)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        query = f"{code}.{exchange} {subject}，发布时间从 {start} 到 {end}，截至 {request.as_of}。"
        if request.query:
            query += f"关注内容：{request.query}。"
        return await self._call_tool(tool, {"query": query}, _articles)

    async def get_financials(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        statement = request.statement or "all"
        name = STATEMENT_NAMES.get(statement, "资产负债表、利润表和现金流量表")
        query = f"{symbol} 截至 {request.as_of} 已披露的{name}。"
        report_bounds = []
        if request.start_date is not None:
            report_bounds.append(f"不早于 {request.start_date}")
        if request.end_date is not None:
            report_bounds.append(f"不晚于 {request.end_date}")
        if report_bounds:
            query += f"报告期{' 且'.join(report_bounds)}。"
        query += "按报告期返回，包含证券代码、报表类型、报告期、实际公告日期、数据更新日期及累计或单季度口径。"
        if request.query:
            query += f"关注内容：{request.query}。"
        return await self._call_tool(
            "mx_ashare_finance_data", {"query": query},
            lambda payload: _financials(payload, symbol, statement),
        )
