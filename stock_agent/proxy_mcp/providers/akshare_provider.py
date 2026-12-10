"""A-share data backed by AkShare 1.20.70."""

import asyncio
import json
import re
from collections import defaultdict
from datetime import datetime
from itertools import zip_longest

from requests.exceptions import Timeout as RequestsTimeout

from ..as_of_filter import filter_as_of, market_context_window
from ..schemas import Record, Status, ToolRequest, parse_market_time
from .base import ProviderResponse, StubProvider
from .normalization import ashare_symbol, date_window, market_time, number, price_record

EM_PRICE_FIELDS = {
    "open": "开盘", "high": "最高", "low": "最低", "close": "收盘", "volume": "成交量", "amount": "成交额",
}
PRICE_FIELDS = {field: field for field in EM_PRICE_FIELDS}
CSI_300 = ("000300.SH", "sh000300", "沪深300")
BOARD_BENCHMARKS = {
    "SH": ("000001.SH", "sh000001", "上证指数"),
    "SZ": ("399001.SZ", "sz399001", "深证成指"),
    "BJ": ("899050.BJ", "bj899050", "北证50"),
}
EM_VALUATION_FIELDS = {
    "close": "当日收盘价",
    "daily_change_pct": "当日涨跌幅",
    "total_market_cap": "总市值",
    "circulating_market_cap": "流通市值",
    "total_shares": "总股本",
    "circulating_shares": "流通股本",
    "pe_ttm": "PE(TTM)",
    "pe_static": "PE(静)",
    "pb": "市净率",
    "ps_ttm": "市销率",
    "pcf_ttm": "市现率",
    "peg": "PEG值",
}
FINANCIAL_ENDPOINTS = {
    "balance": "stock_balance_sheet_by_report_em",
    "income": "stock_profit_sheet_by_report_em",
    "cashflow": "stock_cash_flow_sheet_by_report_em",
}
FINANCIAL_DATE_FIELDS = ("NOTICE_DATE", "UPDATE_DATE", "REPORT_DATE")


def _get_rows(endpoint: str, arguments: dict[str, str]) -> list[Record]:
    import akshare

    frame = getattr(akshare, endpoint)(**arguments)
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15))


def _strip_sdk_midnight(value: object) -> object:
    # Pandas can encode date columns as naive ISO timestamps at midnight.
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]00:00:00(?:\.0+)?", value):
        return value[:10]
    return value


def _report_time(value: object) -> str | None:
    return market_time(_strip_sdk_midnight(value))


def _daily_date(value: object) -> str | None:
    try:
        day = parse_market_time(_strip_sdk_midnight(value))
    except ValueError:
        return None
    return None if isinstance(day, datetime) else day.isoformat()


def _board_benchmark(code: str, exchange: str) -> tuple[str, str, str]:
    if exchange == "SZ" and code.startswith(("300", "301")):
        return "399006.SZ", "sz399006", "创业板指"
    if exchange == "SH" and code.startswith(("688", "689")):
        return "000688.SH", "sh000688", "科创50"
    return BOARD_BENCHMARKS[exchange]


class AkShareProvider(StubProvider):
    source = "akshare"
    data_version = "akshare-1.20.70"

    async def _fetch(self, endpoint: str, **arguments: str) -> ProviderResponse:
        source = f"{self.source}:{endpoint}"
        try:
            rows = await asyncio.to_thread(_get_rows, endpoint, arguments)
        except Exception as error:
            return ProviderResponse(
                source=source, status="timeout" if isinstance(error, (TimeoutError, RequestsTimeout)) else "error",
                raw_response=None, warnings=[f"{source}: request failed ({type(error).__name__})."],
            )
        return ProviderResponse(source=source, status="ok" if rows else "empty", raw_response=rows, records=rows)

    async def get_prices(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        source = f"{self.source}:stock_zh_a_hist_em"
        start, end = date_window(request, 120)
        if start > end:
            return ProviderResponse(source=source, status="empty", raw_response=[])
        adjust = request.adjust or "none"
        arguments = {
            "start_date": start.isoformat().replace("-", ""), "end_date": end.isoformat().replace("-", ""),
            "adjust": "" if adjust == "none" else adjust,
        }
        prefixed = exchange.lower() + code
        warnings: list[str] = []
        for feed, symbol, date_field, fields, volume_multiplier in (
            ("em", code, "日期", EM_PRICE_FIELDS, 100),
            ("tx", prefixed, "date", PRICE_FIELDS, 1),
            ("sina", prefixed, "date", PRICE_FIELDS, 1),
        ):
            options = {} if feed == "tx" else {"period": "daily"}
            response = await self._fetch(f"stock_zh_a_hist_{feed}", symbol=symbol, **arguments, **options)
            if response.status == "ok":
                records = []
                for row in response.records:
                    try:
                        value = parse_market_time(market_time(row.get(date_field)))
                    except ValueError:
                        continue
                    day = value.date() if isinstance(value, datetime) else value
                    if start <= day <= end:
                        record = price_record(row, day.isoformat(), fields, adjust, volume_multiplier)
                        if record is not None:
                            records.append(record)
                if records:
                    records.sort(key=lambda row: str(row["trade_date"]))
                    return response.model_copy(update={"records": records, "warnings": warnings})
                response = response.model_copy(update={"status": "empty", "records": []})
            warnings.extend(response.warnings or [f"{response.source}: no usable price records."])
        return response.model_copy(update={"warnings": warnings})

    async def get_market_context(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        start, end = market_context_window(request)
        if start > end:
            return ProviderResponse(source=self.source, status="empty", raw_response={})

        benchmarks = (CSI_300, _board_benchmark(code, exchange))
        snapshots = await asyncio.gather(*(self._get_benchmark(request, *benchmark) for benchmark in benchmarks))
        records = [record for snapshot in snapshots for record in snapshot.records]
        statuses = {snapshot.status for snapshot in snapshots}
        status: Status = "ok"
        if not records:
            status = "error" if "error" in statuses else "timeout" if "timeout" in statuses else "empty"
        return ProviderResponse(
            source=self.source, status=status, records=records,
            raw_response={
                benchmark[0]: snapshot.raw_response for benchmark, snapshot in zip(benchmarks, snapshots, strict=True)
            },
            warnings=[warning for snapshot in snapshots for warning in snapshot.warnings],
        )

    async def _get_benchmark(
        self, request: ToolRequest, index_code: str, ak_symbol: str, index_name: str
    ) -> ProviderResponse:
        attempts: Record = {}
        warnings: list[str] = []
        statuses: set[Status] = set()
        for endpoint in ("index_zh_daily_tx", "index_zh_daily_sina"):
            snapshot = await self._fetch(endpoint, symbol=ak_symbol)
            attempts[endpoint] = snapshot.raw_response
            statuses.add(snapshot.status)
            if snapshot.status == "ok":
                records = []
                for row in snapshot.records:
                    day = _daily_date(row.get("date"))
                    fields = {field: number(row.get(column)) for field, column in PRICE_FIELDS.items()}
                    if day is not None and all(fields[field] is not None for field in ("open", "high", "low", "close")):
                        records.append({
                            "record_type": "benchmark_index", "index_code": index_code, "index_name": index_name,
                            "trade_date": day, **fields,
                        })
                visible, _ = filter_as_of("get_market_context", request, records)
                if visible:
                    return ProviderResponse(raw_response=attempts, records=visible, warnings=warnings)
            warnings.extend(snapshot.warnings)
            warnings.append(f"{index_name} ({index_code}): {endpoint} returned no usable rows in the requested window.")
        warnings.append(f"Benchmark {index_name} ({index_code}) is missing from the requested window.")
        status: Status = "error" if "error" in statuses else "timeout" if "timeout" in statuses else "empty"
        return ProviderResponse(status=status, raw_response=attempts, warnings=warnings)

    async def get_valuation(self, request: ToolRequest) -> ProviderResponse:
        code, _ = ashare_symbol(request.symbol)
        primary = await self._fetch("stock_value_em", symbol=code)
        records = []
        for row in primary.records:
            day = _daily_date(row.get("数据日期"))
            if day is None:
                continue
            fields = {field: number(row.get(column)) for field, column in EM_VALUATION_FIELDS.items()}
            records.append({"trade_date": day, **fields})
        if primary.status == "ok" and any(
            row[field] is not None for row in records for field in EM_VALUATION_FIELDS
        ):
            return primary.model_copy(update={"records": records})

        endpoint = "stock_zh_valuation_baidu"
        pe_response, pb_response = await asyncio.gather(
            self._fetch(endpoint, symbol=code, indicator="市盈率(TTM)", period="全部"),
            self._fetch(endpoint, symbol=code, indicator="市净率", period="全部"),
        )
        warnings = primary.warnings or [f"{primary.source}: no usable dated valuation records."]
        warnings = [*warnings, "The Baidu historical valuation fallback provides PE-TTM and PB only."]
        series: dict[str, dict[str, list[float | None]]] = {}
        for field, response in (("pe_ttm", pe_response), ("pb", pb_response)):
            by_date: dict[str, list[float | None]] = defaultdict(list)
            for row in response.records:
                if (day := _daily_date(row.get("date"))) is not None:
                    by_date[day].append(number(row.get("value")))
            series[field] = by_date
            warnings.extend(response.warnings)
            if not any(value is not None for values in by_date.values() for value in values):
                warnings.append(f"{response.source}: no usable dated {field} values.")

        pe_by_date, pb_by_date = series["pe_ttm"], series["pb"]
        # Pair the two series by date, retaining repeated dates for conflict detection.
        records = [
            {"trade_date": day, "pe_ttm": pe, "pb": pb}
            for day in sorted(pe_by_date.keys() | pb_by_date.keys())
            for pe, pb in zip_longest(pe_by_date.get(day, []), pb_by_date.get(day, []))
        ]
        status = "ok"
        if not any(row["pe_ttm"] is not None or row["pb"] is not None for row in records):
            records = []
            statuses = (pe_response.status, pb_response.status)
            status = "error" if "error" in statuses else "timeout" if "timeout" in statuses else "empty"
        return ProviderResponse(
            source=f"{self.source}:{endpoint}", status=status, records=records, warnings=warnings,
            raw_response={"pe_ttm": pe_response.raw_response, "pb": pb_response.raw_response},
        )

    async def get_financials(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        statement = request.statement or "all"
        selected = FINANCIAL_ENDPOINTS if statement == "all" else {statement: FINANCIAL_ENDPOINTS[statement]}
        raw = {}
        records = []
        warnings = []
        missing = []
        failed = []
        for kind, endpoint in selected.items():
            response = await self._fetch(endpoint, symbol=exchange + code)
            raw[kind] = response.raw_response
            warnings.extend(response.warnings)
            normalized = [
                {**row, **{field: _report_time(row.get(field)) for field in FINANCIAL_DATE_FIELDS},
                 "report_date": _report_time(row.get("REPORT_DATE")), "symbol": f"{code}.{exchange}",
                 "statement": kind, "period_type": "cumulative"}
                for row in response.records
            ]
            visible, _ = filter_as_of("get_financials", request, normalized)
            if not any(not row["values_withheld"] for row in visible):
                missing.append(kind)
                if response.status in ("error", "timeout"):
                    failed.append(response.status)
                warnings.append(f"{response.source}: no usable {kind} statement at the cutoff.")
            records.extend(normalized)

        status = "ok"
        if missing:
            status = "error" if "error" in failed or len(missing) < len(selected) else "timeout" if failed else "empty"
        source = self.source + (":financials" if statement == "all" else f":{selected[statement]}")
        return ProviderResponse(source=source, status=status, raw_response=raw, records=records, warnings=warnings)

    async def get_news(self, request: ToolRequest) -> ProviderResponse:
        code, _ = ashare_symbol(request.symbol)
        response = await self._fetch("stock_news_em", symbol=code)
        records = [
            {"published_at": market_time(row.get("发布时间")), "title": row.get("新闻标题"),
             "url": row.get("新闻链接"), "source": row.get("文章来源") or "东方财富"}
            for row in response.records
        ]
        warnings = response.warnings
        if request.query and records:
            warnings = [*warnings, "AkShare stock_news_em retrieves recent news by stock code only."]
        return response.model_copy(update={"records": records, "warnings": warnings})
