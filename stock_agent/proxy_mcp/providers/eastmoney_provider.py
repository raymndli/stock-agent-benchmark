"""Eastmoney MCP disclosures, finance and macroeconomic data."""

import re
from calendar import monthrange
from datetime import date, datetime

from pydantic import JsonValue

from ..as_of_filter import market_context_window
from ..schemas import Record, ToolRequest, end_of_day, parse_market_time
from .base import ProviderResponse
from .mcp_http import McpError, McpHttpClient, McpProvider
from .normalization import ashare_symbol, date_window, first_value as _value, market_date, market_time, number, row_symbol

EASTMONEY_URL = "https://mxapi.eastmoney.com/mxds/mcp"
STATEMENT_NAMES = {"income": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}
PERIOD_TYPES = {
    "cumulative": "cumulative", "累计": "cumulative", "年初至报告期末": "cumulative",
    "single_quarter": "single_quarter", "单季度": "single_quarter", "单季": "single_quarter",
}
ACTION_NAMES = {"dividend": "分红派息", "repurchase": "股份回购", "incentive": "股权激励"}
SCOPE_NAMES = {"top_holders": "前十大股东及前十大流通股东", "holder_count": "股东户数", "insider_trades": "董监高增减持"}
SENTIMENT_NAMES = {"dragon_tiger": "龙虎榜", "anomaly": "交易异动"}
SECURITY_FIELDS = ("symbol", "SECUCODE", "SECURITY_CODE", "证券代码", "股票代码", "代码")
DISCLOSURE_FIELDS = (
    "disclosed_at", "disclosure_date", "notice_date", "NOTICE_DATE", "披露时间", "公告时间", "披露日期", "公告日期", "公告日",
)
REPORT_FIELDS = ("report_date", "REPORT_DATE", "报告期", "报告日期", "报告期末", "统计截止日", "股东户数截止日期", "截止日期")
EVENT_ID_FIELDS = ("event_id", "公告编号", "公告代码")
ACTION_NUMBERS = {
    "cash_dividend": ("cash_dividend", "cash_per_share", "每股派息", "每股派现", "每股现金红利", "每股现金分红"),
    "cash_per_ten_shares": ("cash_per_ten_shares", "每10股派息", "每10股派现", "每10股派息(元)"),
    "bonus_share": ("bonus_share", "每股送股", "每股送转比例"),
    "repurchased_shares": ("repurchased_shares", "回购股数", "已回购股份数量", "回购数量"),
    "repurchase_amount": ("repurchase_amount", "已回购金额", "回购金额"),
    "granted_shares": ("granted_shares", "授予股数", "授予数量", "激励数量"),
    "grant_price": ("grant_price", "授予价格", "行权价格"),
}
HOLDER_NUMBERS = {
    "holder_count": ("holder_count", "股东户数", "股东总户数", "股东人数", "期末股东户数"),
    "change_shares": ("change_shares", "trade_shares", "变动股数", "增减持股数", "交易股数", "变动数量"),
    "holding_ratio": ("holding_ratio", "holding_pct", "持股比例", "占总股本比例", "占流通股比例"),
    "holding_shares": ("holding_shares", "持股数", "持股数量"),
}
SENTIMENT_NUMBERS = {
    "net_buy": ("net_buy", "net_buy_amount", "净买入额", "龙虎榜净买额", "净买额", "净买入金额"),
    "buy_amount": ("buy_amount", "买入额", "龙虎榜买入额", "买入金额"),
    "sell_amount": ("sell_amount", "卖出额", "龙虎榜卖出额", "卖出金额"),
    "change_pct": ("change_pct", "涨跌幅", "区间涨跌幅"),
}
_MEASURE = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")
_AMOUNT_UNITS = {"", "%", "％", "元", "股", "份", "人", "户", "家"}
_SCALES = {"万亿": 1e12, "亿": 1e8, "万": 1e4}


def _measure(value: JsonValue) -> tuple[str, str] | None:
    if isinstance(value, str):
        match = _MEASURE.fullmatch(value.strip().replace(",", "").replace("，", ""))
        if match:
            return match[1], match[2]
    return None


def _amount(value: JsonValue) -> float | None:
    measure = _measure(value)
    if measure is None:
        return number(value)
    digits, unit = measure
    for prefix, multiplier in _SCALES.items():
        if unit.startswith(prefix) and unit.removeprefix(prefix) in _AMOUNT_UNITS:
            amount = number(digits)
            return number(amount * multiplier) if amount is not None else None
    return number(digits) if unit in _AMOUNT_UNITS else None


def _numbers(row: Record, fields: dict[str, tuple[str, ...]]) -> Record:
    return {name: amount for name, aliases in fields.items() if (amount := _amount(_value(row, *aliases))) is not None}


def _matches_security(row: Record, symbol: str) -> bool:
    raw = _value(row, *SECURITY_FIELDS)
    return raw is None or row_symbol(raw) == symbol


def _classify(value: JsonValue, markers: dict[str, tuple[str, ...]]) -> str | None:
    if not isinstance(value, str):
        return None
    label = value.strip().casefold()
    if label in markers:
        return label
    return next((kind for kind, words in markers.items() if any(word in label for word in words)), None)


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


def _corporate_actions(payload: Record, symbol: str, action: str, cutoff: datetime) -> list[Record]:
    markers = {"repurchase": ("回购",), "incentive": ("激励", "期权", "限制性股票"),
               "dividend": ("分红", "派息", "分配", "派现", "送转", "送股")}
    records: list[Record] = []
    for row in _tables(payload):
        if not _matches_security(row, symbol):
            continue
        disclosure = _value(row, *DISCLOSURE_FIELDS)
        if disclosure is not None and market_date(disclosure, cutoff) is None:
            continue
        raw_date = _value(row, "event_date", "事件日期", "实施日期", "除权除息日", "除息日", "回购日期", "授予日", "日期")
        day = market_date(disclosure if raw_date is None else raw_date, cutoff)
        if day is None:
            continue
        title = _value(row, "title", "标题", "公告标题", "方案名称")
        amounts = _numbers(row, ACTION_NUMBERS)
        raw_kind = _value(row, "action_type", "事件类型", "事项类型", "类型")
        kind = _classify(raw_kind, markers) or _classify(title, markers)
        if kind is None and raw_kind is None:
            for field, candidate in (("repurchased_shares", "repurchase"), ("repurchase_amount", "repurchase"),
                                     ("granted_shares", "incentive"), ("grant_price", "incentive"),
                                     ("cash_dividend", "dividend"), ("cash_per_ten_shares", "dividend"),
                                     ("bonus_share", "dividend")):
                if field in amounts:
                    kind = candidate
                    break
            kind = kind or (action if action != "all" else None)
        if kind is None or action not in ("all", kind):
            continue
        record: Record = {"symbol": symbol, "event_date": day.isoformat(), "action_type": kind, "title": title,
                          "summary": _value(row, "summary", "摘要", "公告摘要", "方案说明"), **amounts}
        if (event_id := _value(row, *EVENT_ID_FIELDS)) is not None:
            record["event_id"] = event_id
        records.append(record)
    return records


def _shareholders(payload: Record, request: ToolRequest, symbol: str, scope: str, cutoff: datetime) -> list[Record]:
    markers = {"top_holders": ("十大", "前十", "主要股东"), "holder_count": ("户数", "人数"),
               "insider_trades": ("董监高", "增持", "减持", "增减持", "交易")}
    records: list[Record] = []
    for row in _tables(payload):
        if not _matches_security(row, symbol):
            continue
        raw_report = _value(row, *REPORT_FIELDS)
        report = market_date(raw_report, request.cutoff)
        if raw_report is not None and report is None:
            continue
        disclosure = _value(row, *DISCLOSURE_FIELDS)
        raw_event = _value(row, "event_date", "trade_date", "TRADE_DATE", "交易日期", "成交日期", "变动日期", "交易日", "事件日期")
        if disclosure is not None and market_date(disclosure, cutoff) is None:
            continue
        if raw_event is not None and market_date(raw_event, cutoff) is None:
            continue
        day = market_date(disclosure if disclosure is not None else raw_event, cutoff)
        if disclosure is None and raw_event is None and report is not None:
            normalized = parse_market_time(market_time(raw_report))
            if (normalized if isinstance(normalized, datetime) else end_of_day(report)) <= cutoff:
                day = report
        if day is None:
            continue
        holder = _value(row, "holder_name", "股东名称", "股东姓名", "董监高姓名", "高管姓名", "变动人")
        amounts = _numbers(row, HOLDER_NUMBERS)
        raw_kind = _value(row, "scope", "类别", "股东类型", "数据类型", "类型")
        kind = _classify(raw_kind, markers) or _classify(_value(row, "title", "标题"), markers)
        if kind is None and raw_kind is None:
            if "holder_count" in amounts:
                kind = "holder_count"
            elif "change_shares" in amounts and raw_event is not None:
                kind = "insider_trades"
            elif holder is not None:
                kind = "top_holders"
            elif "change_shares" in amounts and scope == "insider_trades":
                kind = scope
        if kind is None or scope not in ("all", kind):
            continue
        record: Record = {
            "symbol": symbol, "event_date": day.isoformat(), "report_date": report.isoformat() if report else None,
            "scope": kind, "holder_name": holder, **amounts,
        }
        if (event_id := _value(row, *EVENT_ID_FIELDS)) is not None:
            record["event_id"] = event_id
        records.append(record)
    return records


def _trading_sentiment(payload: Record, symbol: str, mode: str, cutoff: datetime) -> list[Record]:
    markers = {"dragon_tiger": ("龙虎榜",), "anomaly": ("异动", "异常波动")}
    records: list[Record] = []
    for row in _tables(payload):
        if not _matches_security(row, symbol):
            continue
        day = market_date(_value(row, "trade_date", "TRADE_DATE", "交易时间", "交易日期", "交易日", "上榜日期", "异动日期", "日期"), cutoff)
        if day is None:
            continue
        amounts = _numbers(row, SENTIMENT_NUMBERS)
        raw_mode = _value(row, "mode", "数据类型", "类型")
        reason = _value(row, "reason", "上榜原因", "异动原因", "异动类型", "异常波动原因", "原因")
        kind = _classify(raw_mode, markers)
        if kind is None and raw_mode is None:
            if any(field in amounts for field in ("net_buy", "buy_amount", "sell_amount")) or _value(row, "上榜原因"):
                kind = "dragon_tiger"
            elif _value(row, "异动原因", "异动类型", "异常波动原因"):
                kind = "anomaly"
            else:
                kind = _classify(reason, markers) or (mode if mode != "all" else None)
        if kind is not None and mode in ("all", kind):
            records.append({"trade_date": day.isoformat(), "mode": kind, "symbol": symbol, "reason": reason, **amounts})
    return records


def _macro_industry(payload: Record, symbol: str | None, cutoff: datetime, end: date) -> list[Record]:
    records: list[Record] = []
    for row in _tables(payload):
        published = _value(row, "published_at", "release_date", "发布日期", "公布日期", "发布时间")
        if published is not None and market_date(published, cutoff) is None:
            continue
        raw_period = _value(row, "period_date", "period", "REPORT_DATE", "统计期", "统计周期", "报告期", "统计日期",
                            "数据日期", "月份", "日期", "交易日期", "区间截止日")
        if isinstance(raw_period, str) and (month := re.fullmatch(r"(\d{4})-(\d{2})", raw_period.strip())):
            year, month_number = map(int, month.groups())
            if not (year >= 1 and 1 <= month_number <= 12):
                continue
            raw_period = date(year, month_number, monthrange(year, month_number)[1]).isoformat()
        day = market_date(raw_period, cutoff)
        indicator = _value(row, "indicator", "indicator_name", "指标名称", "指标", "数据名称", "板块名称", "指数名称", "name")
        if day is None or day > end or not isinstance(indicator, str) or not indicator.strip():
            continue
        unit = _value(row, "unit", "单位", "指标单位")
        raw_value = _value(row, "value", "指标值", "数值", "今值", "当期值", "区间涨跌幅", "收盘价", "涨跌幅")
        if (measure := _measure(raw_value)) is not None:
            digits, suffix = measure
            if not unit or unit == suffix or not suffix:
                value = number(digits)
                unit = unit or suffix or None
            else:
                value = _amount(raw_value)
        else:
            value = number(raw_value)
        if value is None:
            continue
        record: Record = {"period_date": day.isoformat(), "indicator": indicator.strip(), "value": value, "unit": unit,
                          "yoy": _amount(_value(row, "yoy", "同比", "同比增长", "同比增速", "同比增长率")), "source": "eastmoney"}
        if symbol is not None:
            record["symbol"] = symbol
        records.append(record)
    return records


class EastmoneyProvider(McpProvider):
    source = "eastmoney"
    data_version = "eastmoney-mcp-v1"

    def __init__(self, client: McpHttpClient | None = None):
        super().__init__(client or McpHttpClient(EASTMONEY_URL, "em_api_key", "EASTMONEY_API_KEY"))

    async def get_corporate_actions(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        start, end = date_window(request, 365 * 3)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        action = request.action_type or "all"
        subject = ACTION_NAMES.get(action, "、".join(ACTION_NAMES.values()))
        query = (
            f"查询A股 {symbol} 从 {start} 到 {end} 的{subject}，只使用截至 {request.as_of} 已披露的信息。"
            "每个事项一行，返回证券代码、事件类型、事件日期、公告日期、公告编号、标题、摘要。"
            "按事项提供每股派息、送股比例、回购股数及金额，或授予股数及价格，并注明单位。"
        )
        cutoff = min(request.cutoff, end_of_day(end))
        return await self._call_tool(
            "mx_ashare_finance_data", {"query": query}, lambda payload: _corporate_actions(payload, symbol, action, cutoff),
        )

    async def get_shareholders(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        start, end = date_window(request, 365)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        scope = request.scope or "all"
        subject = SCOPE_NAMES.get(scope, "、".join(SCOPE_NAMES.values()))
        query = (
            f"查询A股 {symbol} 从 {start} 到 {end} 的{subject}，只使用截至 {request.as_of} 已披露的信息。"
            "返回证券代码、类别、报告期、实际披露日期、交易日期、股东名称、股东户数、变动股数和持股比例，"
            "保留日期字段原意，缺失时留空。"
        )
        cutoff = min(request.cutoff, end_of_day(end))
        return await self._call_tool(
            "mx_ashare_finance_data", {"query": query},
            lambda payload: _shareholders(payload, request, symbol, scope, cutoff),
        )

    async def get_trading_sentiment(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        mode = request.mode or "all"
        if mode not in ("all", *SENTIMENT_NAMES):
            return ProviderResponse(source=self.source, status="unavailable", raw_response=None,
                                    warnings=[f"Eastmoney does not support trading sentiment mode {mode}."])
        start, end = date_window(request, 30)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        subject = SENTIMENT_NAMES.get(mode, "、".join(SENTIMENT_NAMES.values()))
        query = (
            f"查询A股 {symbol} 从 {start} 到 {end} 的{subject}，只使用截至 {request.as_of} 的历史记录。"
            "返回证券代码、数据类型、交易日期、上榜或异动原因、净买入额、买入额、卖出额及涨跌幅。"
        )
        cutoff = min(request.cutoff, end_of_day(end))
        return await self._call_tool(
            "mx_ashare_finance_data", {"query": query}, lambda payload: _trading_sentiment(payload, symbol, mode, cutoff),
        )

    async def get_macro_industry(self, request: ToolRequest) -> ProviderResponse:
        symbol = None
        if request.symbol is not None:
            code, exchange = ashare_symbol(request.symbol)
            symbol = f"{code}.{exchange}"
        start, end = date_window(request, 365)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response=None)
        context = f"相关A股为 {symbol}。" if symbol is not None else ""
        query = (
            f"查询：{request.query}。{context}统计期从 {start} 到 {end}，只使用截至 {request.as_of} 已公布的数据。"
            "逐期返回统计期（YYYY-MM-DD或YYYY-MM）、公布日期、指标名称、数值、单位及同比增速。"
        )
        def normalize(payload: Record) -> list[Record]:
            return _macro_industry(payload, symbol, request.cutoff, end)

        response = await self._call_tool("mx_macro_data", {"query": query}, normalize)
        if (response.status == "empty" and request.query
                and re.search(r"指数|板块|\b(?:index|sector)\b", request.query, re.IGNORECASE)
                and re.search(r"涨跌|收益|行情|市盈|市净|收盘|估值|成交|\b(?:return|price|valuation|volume)\b",
                              request.query, re.IGNORECASE)):
            fallback = await self._call_tool("mx_index_block_finance_data", {"query": query}, normalize)
            return (fallback if fallback.status == "ok" else response).model_copy(update={
                "raw_response": {"mx_macro_data": response.raw_response,
                                 "mx_index_block_finance_data": fallback.raw_response},
                "warnings": response.warnings + fallback.warnings,
            })
        return response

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
