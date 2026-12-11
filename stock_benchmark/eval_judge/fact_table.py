"""Build point-in-time facts and deterministic report review inputs."""

import json
import re
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from proxy_mcp.enrichment import enrich_publications
from proxy_mcp.schemas import ToolRequest

from .loader import PUBLICATION_TOOLS, STATEMENTS, CallRecord, Record, RunBundle, is_extra_data_tool, visible_records
from .session_trace import SessionTrace
from .tool_judge import (
    _AMOUNT_SCALE, _METRIC_LABELS, _NUMBER, _RATIO_FIELDS, _UNIT, _SYMBOL_TOKEN, _UPSTREAM_FAILURES,
    _day, _decimal, _extra_row_after, _market_time, _numeric_tokens, _pit_errors, _range_day, _rounds_to,
    _time_mentioned, record_key,
)

_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
_QUARTERS = {"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}
_YI = Decimal(10**8)
_REVENUE_ALIASES = {"OPERATE_INCOME": "TOTAL_OPERATE_INCOME", "TOTAL_OPERATE_INCOME": "OPERATE_INCOME"}
_MARKET_TOOLS = {"get_prices", "get_valuation", "get_market_context"}
_STALE_WINDOW_DAYS = 15
_FINANCIAL_METADATA = {
    "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "SECURITY_CODE", "SECURITY_TYPE_CODE", "SECUCODE",
    "ORG_CODE", "ORG_TYPE", "REPORT_TYPE", "REPORT_DATE_NAME", "SECURITY_NAME_ABBR", "CURRENCY",
    "AMOUNT_UNIT", "UNIT", "REPORT_SCOPE", "CONSOLIDATION_SCOPE", "SYMBOL", "STATEMENT", "PERIOD_TYPE",
    "UPDATE_STATUS", "VALUES_WITHHELD", "QUALITY_FLAGS", "SOURCE", "RECORD_TYPE", "ID",
}
_FINANCIAL_SECTOR = re.compile(
    r"银行|保险|券商|证券|金融|bank|insurance|insurer|broker|securities|financial", re.I,
)
_FINANCIAL_INCOME_FIELDS = (
    "INTEREST_NI", "FEE_COMMISSION_NI", "FEE_COMMISSION_INCOME", "EARNED_PREMIUM", "PREMIUM_INCOME",
    "利息净收入", "净利息收入", "手续费及佣金净收入", "手续费及佣金收入", "已赚保费", "保费收入", "保险业务收入",
)
_EXCESS_RETURN_INDEX_CODES = {
    "excess_pct_points_hs300": {"000300", "HS300"},
    "excess_pct_points_star50": {"000688", "STAR50", "KC50"},
    "excess_pct_points_chinext": {"399006", "CHINEXT"},
}
_DATE_PATTERN = re.compile(
    r"(?<!\d)(?P<year>\d{4})(?:[-/.](?P<month>\d{1,2})[-/.](?P<day>\d{1,2})(?!\d)"
    r"|\s*年\s*(?P<cn_month>\d{1,2})\s*月\s*(?P<cn_day>\d{1,2})\s*[日号])"
)
_WEEKDAY_TOKEN = r"(?:周|星期|礼拜)\s*([一二三四五六日天1-7])"
_TRADING_DATE_RE = re.compile(
    r"(?:实际)?(?:最新|最近|最后)(?:一个)?(?:可用)?(?:行情|股票|股价|估值|指数)?交易日|"
    r"(?:行情|估值|股价|收盘)(?:数据)?(?:实际)?(?:最[新近])?(?:截至|截止(?:日期|日)?|日期)|"
    r"实际(?:最新)?(?:行情|股价|估值)(?:数据)?日期|(?:实际|最新)收盘(?:日|日期)"
)
_LATER_THAN_CUTOFF = re.compile(r"(?:晚于|迟于|超过|在.{0,5}之后)\s*(?:研究|数据|设定的)?\s*截止(?:日期|日|时间)?")
_SECTION_PREFIX = re.compile(
    r"^\s*(?:(?:#{1,6}|>|[-*+•])\s+)*(?:\*\*)?"
    r"(?:(?:\d+(?:\.\d+)+(?:[、.．)）:]\s*|\s+))|(?:\(?\d+[、.．)）:]\s*))"
)
_TABLE_RULE = re.compile(r"^\s*\|?[:\-\s]+(?:\|[:\-\s]+)+\|?\s*$")
_EQUATION = re.compile(
    rf"(?<![\d.])(?P<left>{_NUMBER})[ \t]*(?P<left_unit>{_UNIT})?[ \t]*"
    rf"(?P<operator>[+\-−])[ \t]*(?P<right>{_NUMBER})[ \t]*(?P<right_unit>{_UNIT})?"
    rf"[ \t]*(?:=|≈|约等于)[ \t]*约?[ \t]*(?P<result>{_NUMBER})[ \t]*(?P<result_unit>{_UNIT})?"
)
_TWO_PLACES = Decimal("0.01")
_RELATIVE_TOLERANCE = Decimal("0.02")
_ABSOLUTE_TOLERANCES = {"amount": 1, "percent": Decimal("0.5"), "number": Decimal("0.5")}


def _args(call: CallRecord) -> Record:
    if call.trace_arguments is not None:
        return call.trace_arguments
    return call.raw_arguments if isinstance(call.raw_arguments, dict) else {}


def _trusted(bundle: RunBundle, call: CallRecord) -> bool:
    args = _args(call)
    cutoff, case_cutoff = _market_time(args.get("as_of")), _market_time(bundle.as_of)
    return (
        call.proxy_alignment not in {"missing_proxy_trace", "missing_proxy_response", "mismatch"}
        and call.source != "proxy"
        and not (args.get("symbol") and bundle.symbol and str(args["symbol"]).upper() != bundle.symbol.upper())
        and not (args.get("as_of") and not cutoff)
        and not (cutoff and case_cutoff and (cutoff > case_cutoff or cutoff.date() < case_cutoff.date()))
    )


def _weekday(value: object) -> str | None:
    day = _day(value)
    return _WEEKDAYS[day.weekday()] if day else None


def _date_order(value: object) -> str:
    day = _day(value)
    return day.isoformat() if day else ""


def _window(row: Record) -> tuple:
    return row.get("window_start_date"), row.get("window_end_date") or row.get("actual_latest_trade_date")


def _within(value: object, cutoff: date | None) -> bool:
    day = _day(value)
    return not day or not cutoff or day <= cutoff


def _period_change(closes: dict[str, Decimal], start: str, end: str) -> Decimal | None:
    first, last = closes.get(start), closes.get(end)
    return (last - first) / first * 100 if first and last is not None else None


def _evidence_records(call: CallRecord) -> list[Record]:
    return visible_records(call) if call.model_content is not None else call.records


def _market_facts(bundle: RunBundle, calls: list[CallRecord]) -> tuple[Record, Record, Record]:
    cutoff = _day(bundle.as_of)
    price_summaries, market_summaries, valuation_summaries = [], [], []
    price_rows: dict[tuple, Record] = {}
    valuation_rows: dict[tuple, Record] = {}
    market_rows: dict[tuple, Record] = {}
    for call in calls:
        tool = call.tool_name
        if tool not in _MARKET_TOOLS or call.status not in (None, "ok"):
            continue
        args = _args(call)
        targets, summaries = {
            "get_prices": (price_rows, price_summaries),
            "get_valuation": (valuation_rows, valuation_summaries),
            "get_market_context": (market_rows, market_summaries),
        }[tool]
        for row in _evidence_records(call):
            if _within(row.get("trade_date") or row.get("window_end"), cutoff):
                key = record_key(tool, row, args)
                if key is not None:
                    targets[key] = ({"adjust": args.get("adjust"), **row} if tool == "get_prices" else row)
        summary = call.summary
        if summary and _within(summary.get("actual_latest_trade_date") or summary.get("window_end_date"), cutoff):
            if tool == "get_prices":
                summary = {"adjust": args.get("adjust"), **summary}
            summaries.append(summary)

    # Prefer the requested adjustment, then the latest and longest comparable window.
    price_summaries.sort(key=lambda row: (row.get("adjust") == "qfq", _window(row)[1] or "",
                                         -(_day(_window(row)[0]) or date.max).toordinal()), reverse=True)
    prices = dict(price_summaries[0]) if price_summaries else {}
    all_prices = sorted(price_rows.values(), key=lambda row: _date_order(row.get("trade_date")), reverse=True)
    selected_adjust = prices.get("adjust") or ("qfq" if any(row.get("adjust") == "qfq" for row in all_prices) else None)
    selected_rows = [row for row in all_prices if selected_adjust is None or row.get("adjust") == selected_adjust]
    latest_date = prices.get("actual_latest_trade_date") or (selected_rows[0].get("trade_date") if selected_rows else None)
    if selected_rows and "latest_close" not in prices:
        prices.update(adjust=selected_adjust, latest_close=selected_rows[0].get("close"))
    prices.update(as_of=bundle.as_of, as_of_weekday=_weekday(bundle.as_of),
                  actual_latest_trade_date=latest_date, actual_latest_trade_weekday=_weekday(latest_date),
                  records=all_prices, windows=price_summaries)

    benchmarks: dict[tuple, Record] = {}
    sectors: dict[tuple, Record] = {}
    for summary in market_summaries:
        for row in summary.get("benchmarks", []):
            if row.get("index_code") and _within(_window(row)[1], cutoff):
                benchmarks[(row["index_code"], *_window(row))] = row
        for row in summary.get("sector_context", []):
            if _within(row.get("window_end"), cutoff) and (key := record_key("get_market_context", row)):
                sectors[key] = row
    for key, row in market_rows.items():
        if key[0] == "sector_context":
            sectors[key] = row
    qfq_closes = {day: close for (day, adjust), row in price_rows.items()
                  if adjust == "qfq" and (close := _decimal(row.get("close"))) is not None}
    market = {"benchmarks": [], "sector_context": list(sectors.values()), "records": list(market_rows.values())}
    for row in benchmarks.values():
        benchmark = dict(row)
        start, end = _window(row)
        same_window = next((stock for stock in price_summaries if _window(stock) == (start, end)
                            and start and end and stock.get("adjust") == "qfq"), {})
        index_return = _decimal(row.get("period_change_pct"))
        stock_return = _decimal(same_window.get("period_change_pct"))
        if stock_return is None and start and end and start != end:
            stock_return = _period_change(qfq_closes, start, end)
        benchmark["stock_period_change_pct"] = float(stock_return) if stock_return is not None else None
        benchmark["excess_pct_points"] = float(stock_return - index_return) if (
            stock_return is not None and index_return is not None
        ) else None
        market["benchmarks"].append(benchmark)

    valuation_summaries.sort(
        key=lambda row: (row.get("actual_latest_trade_date") or "", row.get("total_records") or 0),
        reverse=True,
    )
    valuation = dict(valuation_summaries[0]) if valuation_summaries else {}
    valuation_records = sorted(valuation_rows.values(), key=lambda row: _date_order(row.get("trade_date")), reverse=True)
    latest = valuation.get("latest") or next((row for row in valuation_records
                                              if row.get("record_type") != "industry_valuation"), {})
    industry = valuation.get("industry_benchmark") or next((row for row in valuation_records
                                                            if row.get("record_type") == "industry_valuation"), None)
    valuation.update(snapshot=latest, history_percentiles=valuation.get("history_percentiles", {}),
                     industry_benchmark=industry, records=valuation_records, windows=valuation_summaries)
    valuation.setdefault("actual_latest_trade_date", latest.get("trade_date"))
    return prices, market, valuation


def _currency(row: Record) -> str:
    currency = str(row.get("CURRENCY") or row.get("currency") or "CNY").strip().upper()
    return "CNY" if currency in {"CNY", "RMB", "人民币", "人民币元", "元"} else currency


def _basis(row: Record) -> tuple:
    return (
        _currency(row),
        row.get("REPORT_SCOPE") or row.get("report_scope"),
        row.get("CONSOLIDATION_SCOPE") or row.get("consolidation_scope"),
    )


def _amount(row: Record, field: str, number: Decimal) -> Decimal | None:
    if _currency(row) != "CNY" or _RATIO_FIELDS.search(field):
        return None
    unit = row.get("AMOUNT_UNIT") or row.get("amount_unit") or row.get("UNIT") or row.get("unit") or "元"
    unit = str(unit).removeprefix("人民币").strip()
    if unit not in {"元", "CNY", "RMB"} and unit not in _AMOUNT_SCALE:
        return None
    return number * _AMOUNT_SCALE.get(unit, 1)


def _json_number(value: Decimal) -> int | float:
    return int(value) if value == value.to_integral_value() else float(value)


def _financial_facts(bundle: RunBundle, calls: list[CallRecord]) -> tuple[Record, bool]:
    records: dict[tuple, Record] = {}
    cutoff = _market_time(bundle.as_of)
    organization_labels = []
    for call in calls:
        if call.tool_name != "get_financials" or call.status == "conflict":
            continue
        args = _args(call)
        for row in _evidence_records(call):
            key = record_key(call.tool_name, row, args)
            if not key or row.get("values_withheld"):
                continue
            symbol = row.get("symbol") or row.get("SECUCODE")
            if symbol and str(symbol).upper() != bundle.symbol.upper():
                continue
            notice, update = (_market_time(row.get(field)) for field in ("NOTICE_DATE", "UPDATE_DATE"))
            if cutoff and (not _within(key[1], cutoff.date()) or any(day and day > cutoff for day in (notice, update))):
                continue
            organization_labels.extend(str(row[field]) for field in ("ORG_TYPE", "org_type", "SECURITY_NAME_ABBR")
                                       if row.get(field))
            period_type = row.get("period_type") or "unknown"
            identity = (*key, period_type, *_basis(row))
            existing = records.get(identity)
            new_stamp = _market_time(row.get("UPDATE_DATE") or row.get("NOTICE_DATE"))
            old_stamp = _market_time(existing.get("UPDATE_DATE") or existing.get("NOTICE_DATE")) if existing else None
            if old_stamp is not None and (new_stamp is None or new_stamp < old_stamp):
                continue
            if existing and new_stamp == old_stamp:
                row = existing | {field: value for field, value in row.items() if value is not None and value != ""}
            records[identity] = row

    metadata_fields = ("industry", "sector", "name", "company_name", "org_type", "industry_type")
    organization_labels.extend(str(bundle.metadata[field]) for field in metadata_fields if bundle.metadata.get(field))
    is_financial = bool(
        _FINANCIAL_SECTOR.search(" ".join(organization_labels)) or bundle.metadata.get("is_financial") is True
    )
    if not is_financial:
        income_rows = [row for identity, row in records.items() if identity[0] == "income"]
        # A missing cost line can also come from an incomplete industrial-company report.
        has_operating_cost = any(
            _decimal(row.get(field)) is not None for row in income_rows for field in ("OPERATE_COST", "营业成本")
        )
        is_financial = not has_operating_cost and any(
            _decimal(row.get(field)) is not None for row in income_rows for field in _FINANCIAL_INCOME_FIELDS
        )
    result: Record = {statement: [] for statement in STATEMENTS}
    for identity, row in sorted(records.items(), key=lambda item: (item[0][1], item[0][2]), reverse=True):
        statement, day, period_type, *_ = identity
        fields = {}
        for field, raw in row.items():
            if (field.upper() in _FINANCIAL_METADATA or field.upper().endswith("_YOY")
                    or (value := _decimal(raw)) is None):
                continue
            yuan = _amount(row, field, value)
            yoy = _decimal(row.get(f"{field}_YOY", row.get(f"{field}_yoy")))
            fields[field] = {
                "value": raw if type(raw) in (int, float) else _json_number(value),
                "yuan": _json_number(yuan) if yuan is not None else None,
                "yi": float(yuan / _YI) if yuan is not None else None,
                "yoy_pct": float(yoy) if yoy is not None else None,
            }
        # Preserve reported growth even when the corresponding absolute value is absent.
        for field, raw in row.items():
            if field.upper().endswith("_YOY") and field[:-4] not in fields and (value := _decimal(raw)) is not None:
                fields[field[:-4]] = {"value": None, "yuan": None, "yi": None, "yoy_pct": float(value)}
        if fields:
            result[statement].append({
                "statement": statement, "report_date": day, "period_type": period_type,
                "notice_date": row.get("NOTICE_DATE"), "update_date": row.get("UPDATE_DATE"),
                "currency": _currency(row), "report_scope": _basis(row)[1], "consolidation_scope": _basis(row)[2],
                "fields": fields,
            })
    for statement_rows in result.values():
        comparable = {(row["report_date"], row["period_type"], _comparable(row)): row["fields"]
                      for row in statement_rows}
        for row in statement_rows:
            day = row["report_date"]
            prior = comparable.get((f"{int(day[:4]) - 1:04d}-{day[5:]}", row["period_type"], _comparable(row)), {})
            for field, values in row["fields"].items():
                if values["yoy_pct"] is not None or values["value"] is None:
                    continue
                value_key = "yuan" if values["yuan"] is not None else "value"
                current, previous = (_decimal(data.get(value_key)) for data in (values, prior.get(field, {})))
                if current is not None and previous:
                    growth = _yoy(current, previous)
                    if growth is not None:
                        values["yoy_pct"] = float(growth)
    return result, is_financial


def _q2(value: Decimal) -> Decimal:
    return value.quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)


def _yoy(current: Decimal, prior: Decimal) -> Decimal | None:
    return (current - prior) / abs(prior) * 100 if prior else None


def _comparable(row: Record) -> tuple:
    return row["currency"], row["report_scope"], row["consolidation_scope"]


def _monetary(row: Record, field: str) -> Decimal | None:
    return _decimal(row.get("fields", {}).get(field, {}).get("yuan"))


def _period_metrics(rows: Record, financial_sector: bool) -> list[Record]:
    def index(statement: str) -> dict[tuple, Record]:
        return {(row["report_date"], _comparable(row)): row for row in rows[statement]
                if row["period_type"] == "cumulative"}

    income, balance, cashflow = (index(statement) for statement in ("income", "balance", "cashflow"))
    metrics = []
    for (day, basis), row in income.items():
        revenue = _monetary(row, "OPERATE_INCOME")
        if revenue is None:
            revenue = _monetary(row, "TOTAL_OPERATE_INCOME")
        profit = _monetary(row, "NETPROFIT")
        parent = _monetary(row, "PARENT_NETPROFIT")
        cost = _monetary(row, "OPERATE_COST")
        cash = _monetary(cashflow.get((day, basis), {}), "NETCASH_OPERATE")
        assets = _monetary(balance.get((day, basis), {}), "TOTAL_ASSETS")
        liabilities = _monetary(balance.get((day, basis), {}), "TOTAL_LIABILITIES")
        record = {"report_date": day, "currency": basis[0], "report_scope": basis[1], "consolidation_scope": basis[2]}
        if revenue and profit is not None:
            record["net_margin_pct"] = float(profit / revenue * 100)
        if not financial_sector and revenue and cost is not None:
            record["gross_margin_pct"] = float((revenue - cost) / revenue * 100)
        if profit is not None and profit > 0 and cash is not None:
            record["cash_to_profit_ratio"] = float(cash / profit)
        if assets and liabilities is not None:
            record["debt_to_assets_pct"] = float(liabilities / assets * 100)
        if parent is not None:
            year, month_day = int(day[:4]), day[5:]
            ttm = parent
            if month_day != "12-31":
                annual = _monetary(income.get((f"{year - 1}-12-31", basis), {}), "PARENT_NETPROFIT")
                prior = _monetary(income.get((f"{year - 1}-{month_day}", basis), {}), "PARENT_NETPROFIT")
                ttm = parent + annual - prior if annual is not None and prior is not None else None
            if ttm is not None:
                record.update(ttm_parent_netprofit_yuan=float(ttm), ttm_parent_netprofit_yi=float(ttm / _YI))
        if len(record) > 4:
            metrics.append(record)
    return metrics


def _derived_facts(rows: Record, financial_sector: bool) -> Record:
    quarters = []
    for statement in ("income", "cashflow"):
        cumulative = {(row["report_date"], _comparable(row)): row for row in rows[statement]
                      if row["period_type"] == "cumulative"}
        amounts: dict[tuple, dict[str, tuple[Decimal, Decimal]]] = {}
        for (day, basis), row in cumulative.items():
            quarter = _QUARTERS.get(day[5:])
            if not quarter:
                continue
            prior_day = f"{day[:4]}-{list(_QUARTERS)[quarter - 2]}" if quarter > 1 else None
            previous = cumulative.get((prior_day, basis)) if prior_day else None
            if prior_day and not previous:
                continue
            fields = {}
            for field in row["fields"]:
                current = _monetary(row, field)
                before = _monetary(previous, field) if previous is not None else Decimal(0)
                if current is not None and before is not None:
                    fields[field] = current - before, _q2(current / _YI) - _q2(before / _YI)
            if fields:
                amounts[(day, basis)] = fields
        for (day, basis), fields in amounts.items():
            prior = (f"{int(day[:4]) - 1}-{day[5:]}", basis)
            values = {}
            for field, (yuan, display_difference) in fields.items():
                exact_yi = yuan / _YI
                exact_display = _q2(exact_yi)
                prior_amount = amounts.get(prior, {}).get(field)
                yoy = _yoy(yuan, prior_amount[0]) if prior_amount else None
                rounded_yoy = _yoy(display_difference, prior_amount[1]) if prior_amount else None
                values[field] = {
                    "yuan": _json_number(yuan), "yi": float(exact_yi),
                    "yi_round_after_subtraction": float(exact_display),
                    "yi_subtract_after_rounding": float(display_difference),
                    "yi_bounds": sorted((float(exact_display), float(display_difference))),
                    "yoy_pct": float(yoy) if yoy is not None else None,
                    "yoy_pct_after_rounding_yi": float(rounded_yoy) if rounded_yoy is not None else None,
                    "yoy_pct_bounds": sorted(float(value) for value in (yoy, rounded_yoy) if value is not None),
                }
            quarter = _QUARTERS[day[5:]]
            quarters.append({
                "statement": statement, "report_date": day, "quarter": quarter,
                "period_type": "single_quarter", "currency": basis[0],
                "report_scope": basis[1], "consolidation_scope": basis[2],
                "input_report_dates": [day] + ([f"{day[:4]}-{list(_QUARTERS)[quarter - 2]}"] if quarter > 1 else []),
                "fields": values,
            })
    return {"single_quarters": quarters, "period_metrics": _period_metrics(rows, financial_sector)}


def _publications(calls: list[CallRecord]) -> list[Record]:
    publications: dict[tuple, Record] = {}
    for call in calls:
        if call.tool_name not in PUBLICATION_TOOLS:
            continue
        for row in _evidence_records(call):
            key = record_key(call.tool_name, row)
            if key is None:
                continue
            # Keep the most informative actually visible version of a repeated article.
            item = {**row, "tool_name": call.tool_name, "call_idx": call.call_idx}
            identity = (call.tool_name, *key)
            size = sum(len(str(row.get(field) or "")) for field in ("summary", "content", "snippet"))
            previous = publications.get(identity, {})
            prior_size = sum(len(str(previous.get(field) or "")) for field in ("summary", "content", "snippet"))
            if not previous or size > prior_size:
                publications[identity] = item
    cleaned, _ = enrich_publications(ToolRequest.model_construct(), list(publications.values()), truncate_text=False)
    return cleaned


def _mandatory_items(tool_mode: str, financial_sector: bool) -> list[Record]:
    common = [
        ("dates_and_weekdays", "研究截止日与实际最新交易日，解释日期差异"),
        ("price_qfq", "前复权收盘价、日涨跌和报告窗口区间涨跌"),
        ("technicals", "均线排列与斜率、MACD、RSI、布林带及量能"),
        ("financial_period_and_disclosure", "财报报告期、披露与修订日期、累计或单季口径"),
        ("revenue_and_profit", "营业收入与营业总收入口径、归母及扣非净利润的累计值和同比"),
        ("single_quarter", "最新单季营收、归母及扣非净利润及同比，说明相邻累计值相减"),
        ("cash_flow", "经营现金流及同比，结合净利润解释净现比"),
        ("capital_structure", "总资产、总负债与资产负债率，结合行业解释"),
        ("ttm_profit", "TTM 归母净利润及其累计口径"),
        ("announcements_and_news", "重点公告与新闻的日期、来源及报导或披露口径"),
    ]
    if financial_sector:
        common.append(("financial_industry_metrics", "按金融子行业选择 ROE、净息差、不良率、资本充足率等可核指标"))
    else:
        common.append(("operating_margins", "毛利率和净利率及其计算口径"))
    if tool_mode == "6tools":
        common.extend([
            ("dual_benchmark_alpha", "同起止交易日对比沪深300与上市板块指数，给出各自超额百分点"),
            ("valuation_snapshot", "估值快照日期、市值、PE-TTM 与 PB"),
            ("valuation_percentiles", "PE-TTM 与 PB 的 1/3/5 年分位及样本不足说明"),
            ("industry_valuation_benchmark", "可用时对比申万行业估值基准及相对溢折价"),
        ])
    return [{"item_id": key, "description": label} for key, label in common]


def _extra_visible_records(call: CallRecord) -> list[Record]:
    visible = _evidence_records(call)
    empty = re.search(r'(?:"records"\s*:|^records:)\s*\[\s*\]', call.model_content or "", re.M)
    if not visible and not empty and not call.truncated and call.proxy_alignment == "aligned":
        return call.records
    return visible


def _filter_extra_evidence(value, cutoff):
    if isinstance(value, dict):
        if _extra_row_after(value, cutoff):
            return None
        return {key: kept for key, child in value.items()
                if (kept := _filter_extra_evidence(child, cutoff)) is not None or child is None}
    if isinstance(value, list):
        return [kept for child in value
                if (kept := _filter_extra_evidence(child, cutoff)) is not None or child is None]
    return value


def _extra_tool_call(bundle: RunBundle, call: CallRecord) -> tuple[Record, str | None]:
    cutoffs = [_market_time(value) for value in (bundle.as_of, _args(call).get("as_of"))]
    cutoff = min((instant for instant in cutoffs if instant is not None), default=None)
    visible = _extra_visible_records(call)
    records = _filter_extra_evidence(visible, cutoff)
    summary = _filter_extra_evidence(call.summary, cutoff)
    content = call.model_content
    if records != visible or summary != call.summary or _filter_extra_evidence(call.records, cutoff) != call.records:
        content = None
    return {"call_idx": call.call_idx, "records": records, "summary": summary}, content


def _extra_tools_gt(bundle: RunBundle, calls: Sequence[CallRecord]) -> dict[str, list[Record]]:
    extras: dict[str, list[Record]] = {}
    for call in calls:
        if is_extra_data_tool(call.tool_name):
            facts, _ = _extra_tool_call(bundle, call)
            extras.setdefault(call.tool_name, []).append(facts)
    return extras


def build_fact_table(bundle: RunBundle) -> Record:
    """Build facts from the tool evidence available to the report writer."""
    calls = [call for call in bundle.calls if _trusted(bundle, call)]
    prices, market, valuation = _market_facts(bundle, calls)
    financials, financial_sector = _financial_facts(bundle, calls)
    facts = {
        "case_id": bundle.case_id, "symbol": bundle.symbol, "as_of": bundle.as_of, "tool_mode": bundle.tool_mode,
        "is_financial_sector": financial_sector, "prices_gt": prices, "market_context_gt": market,
        "valuation_gt": valuation, "financials_gt": financials, "derived_gt": _derived_facts(financials, financial_sector),
        "visible_publications": _publications(calls), "mandatory_items": _mandatory_items(bundle.tool_mode, financial_sector),
    }
    if extras := _extra_tools_gt(bundle, calls):
        facts["extra_tools_gt"] = extras
    return facts


def _stock_code(value: object) -> str:
    return value.strip().upper() if isinstance(value, str) else ""


def _row_stock(row: Record) -> str:
    return _stock_code(row.get("symbol") or row.get("SYMBOL") or row.get("SECUCODE") or row.get("SECURITY_CODE"))


def _same_stock(code: str, symbol: str) -> bool:
    return code in {symbol, symbol.partition(".")[0]}


def _future_evidence(row: Record, cutoff) -> bool:
    if not cutoff or row.get("values_withheld"):
        return False
    dates = ("trade_date", "window_start", "window_end", "window_start_date", "window_end_date",
             "actual_latest_trade_date", "REPORT_DATE", "report_date")
    timestamps = ("published_at", "NOTICE_DATE", "UPDATE_DATE")
    return (any((day := _day(row.get(key))) is not None and day > cutoff.date() for key in dates)
            or any((instant := _market_time(row.get(key))) is not None and instant > cutoff for key in timestamps))


def _summary_rows(summary: Record) -> list[Record]:
    return [summary, *(row for key in ("benchmarks", "sector_context") for row in (summary.get(key) or ())),
            *(row for key in ("latest", "industry_benchmark") if isinstance(row := summary.get(key), dict))]


def _symbol_bundle(bundle: RunBundle, symbol: str, *, fallback: str = "") -> RunBundle:
    calls = []
    cutoff = _market_time(bundle.as_of)
    for call in bundle.calls:
        args = _args(call)
        raw_symbol = _stock_code(call.raw_arguments.get("symbol")) if isinstance(call.raw_arguments, dict) else ""
        requested = [_stock_code(args.get("symbol")), raw_symbol]
        explicit = [code for code in requested if code]
        if any(not _same_stock(code, symbol) for code in explicit):
            continue
        if call.tool_name == "get_macro_industry" and not explicit:
            calls.append(call)
            continue
        extra = is_extra_data_tool(call.tool_name)
        visible = _extra_visible_records(call) if extra else _evidence_records(call)
        summary = call.summary or {}
        summary_rows = [summary] if extra else _summary_rows(summary)
        codes = {_row_stock(row) for row in (*call.records, *visible, *summary_rows)} - {""}
        owns_call = bool(explicit) or (bool(codes) and all(_same_stock(code, symbol) for code in codes))
        owns_call |= not codes and (extra or fallback == symbol)
        mixed = any(not _same_stock(code, symbol) for code in codes)
        if mixed or not owns_call:
            visible = [row for row in visible if _same_stock(_row_stock(row), symbol)]
            if not visible:
                continue
            # Rebuild evidence from the visible rows only. The original text and
            # summary could still contain data belonging to the other stock.
            call = replace(call, records=visible, summary=None, model_content=None)
        if not extra and any(_future_evidence(row, cutoff) for row in (*visible, *summary_rows)):
            visible = [row for row in visible if not _future_evidence(row, cutoff)]
            call = replace(call, records=visible, summary=None, model_content=None)
        if call.tool_name == "get_financials" and any(
            _row_stock(row) and (row.get("symbol") or row.get("SECUCODE")) != symbol for row in visible
        ):
            rows = [{**row, "symbol": symbol} if _row_stock(row) else row for row in visible]
            content = json.dumps({"records": rows}, ensure_ascii=False) if call.model_content is not None else None
            call = replace(call, records=rows, model_content=content)
        calls.append(replace(call, trace_arguments={**args, "symbol": symbol}))
    metadata = bundle.metadata.get("by_symbol", {}).get(symbol)
    if metadata is None:
        metadata = bundle.metadata if symbol == (bundle.symbol or fallback) else {}
    return replace(bundle, symbol=symbol, calls=calls, metadata=metadata)


def _truth(value: object, unit: str, *, bounds: Sequence = (), **context) -> Record | None:
    number = _decimal(value)
    if number is None:
        return None
    return {"value": _json_number(number), "unit": unit, "bounds": list(bounds), **context}


def _financial_context(row: Record) -> Record:
    return {key: row[key] for key in ("report_date", "period_type", "currency", "report_scope", "consolidation_scope")
            if key in row}


def _financial_truth(rows: Sequence[Record], day: str, field: str) -> Record | None:
    yoy = field.endswith("_YOY")
    field_name = field.removesuffix("_YOY")
    dated_rows = [row for row in rows if row["report_date"] == day]
    if field_name in _REVENUE_ALIASES:
        value_keys = ("yoy_pct",) if yoy else ("value", "yuan")
        exact_values = (row["fields"].get(field_name) or {} for row in dated_rows)
        if not any(values.get(key) is not None for values in exact_values for key in value_keys):
            field_name = _REVENUE_ALIASES[field_name]

    values_by_scope = []
    for row in dated_rows:
        if (values := row["fields"].get(field_name)) is None:
            continue
        context = _financial_context(row)
        if yoy:
            truth = _truth(values.get("yoy_pct"), "%", bounds=values.get("yoy_pct_bounds", ()), **context)
        elif values.get("yuan") is not None:
            truth = _truth(values["yi"], "亿元", bounds=values.get("yi_bounds", ()), yuan=values["yuan"], **context)
        else:
            unit = "%" if _RATIO_FIELDS.search(field) and not re.search(r"EPS|PER_SHARE|BPS", field) else ""
            truth = _truth(values.get("value"), unit, **context)
        if truth is not None:
            values_by_scope.append(truth)
    if values_by_scope:
        preferred = [row for row in values_by_scope if row.get("period_type") == "cumulative"] or values_by_scope
        if all(row["value"] == preferred[0]["value"] for row in preferred):
            return preferred[0]
    return None


def _period_ratio(facts: Record, day: str, field: str) -> Record | None:
    rows = facts["financials_gt"]
    cumulative = {name: {_comparable(row): row for row in data
                         if row["report_date"] == day and row["period_type"] == "cumulative"}
                  for name, data in rows.items()}
    variants = []
    if field == "gross_margin_pct" and facts["is_financial_sector"]:
        return None
    primary = "balance" if field == "debt_to_assets_pct" else "income"
    for basis, row in cumulative[primary].items():
        if field == "cash_to_profit_ratio":
            bottom = _monetary(row, "PARENT_NETPROFIT")
            if bottom is None or bottom <= 0:
                continue
            top = _monetary(cumulative["cashflow"].get(basis, {}), "NETCASH_OPERATE")
        elif field == "debt_to_assets_pct":
            bottom, top = (_monetary(row, name) for name in ("TOTAL_ASSETS", "TOTAL_LIABILITIES"))
        else:
            bottom = _monetary(row, "OPERATE_INCOME")
            if bottom is None and field != "parent_net_margin_pct":
                bottom = _monetary(row, "TOTAL_OPERATE_INCOME")
            numerator = {"gross_margin_pct": "OPERATE_COST", "parent_net_margin_pct": "PARENT_NETPROFIT"}
            top = _monetary(row, numerator.get(field, "NETPROFIT"))
        if not bottom or top is None:
            continue
        scale = 1 if field == "cash_to_profit_ratio" else 100
        base = Decimal(1) if field == "gross_margin_pct" else Decimal(0)
        fraction = top / bottom
        exact = base - fraction if field == "gross_margin_pct" else fraction
        rounded_bottom = _q2(bottom / _YI)
        bounds = []
        if rounded_bottom:
            fraction = _q2(top / _YI) / rounded_bottom
            rounded = (base - fraction if field == "gross_margin_pct" else fraction) * scale
            bounds = sorted(map(_json_number, (exact * scale, rounded)))
        variants.append(_truth(exact * scale, "倍" if scale == 1 else "%", bounds=bounds,
                               **_financial_context(row)))
    if variants and all(row["value"] == variants[0]["value"] for row in variants):
        return variants[0]
    return None


def _cross_calculation(left: Decimal, right: Decimal, unit: str, *, ratio: bool = False, **context) -> Record | None:
    if ratio and not right:
        return None
    value = left / right if ratio else left - right
    rounded_left, rounded_right = _q2(left), _q2(right)
    displays = [_q2(value)]
    if not ratio or rounded_right:
        displays.append(_q2(rounded_left / rounded_right) if ratio else rounded_left - rounded_right)
    return _truth(value, unit, bounds=sorted(_json_number(number) for number in displays),
                  inputs=[_json_number(left), _json_number(right)], **context)


def _cross_stock_facts(left: Record, right: Record, price_changes: Mapping[str, Decimal]) -> Record:
    comparison = {}
    order = [left["symbol"], right["symbol"]]
    first, second = (facts["valuation_gt"] for facts in (left, right))
    left_date, right_date = (item.get("actual_latest_trade_date") for item in (first, second))
    if left_date and left_date == right_date:
        a, b = (_decimal(item["snapshot"].get("pe_ttm")) for item in (first, second))
        if a is not None and b is not None:
            comparison["pe_ttm_diff"] = _cross_calculation(a, b, "倍", symbols=order, trade_date=left_date)
    first, second = (facts["prices_gt"] for facts in (left, right))
    right_windows = {_window(row): row for row in reversed(second["windows"]) if row.get("adjust") == "qfq"}
    for row in first["windows"]:
        start, end = _window(row)
        other = right_windows.get((start, end))
        if row.get("adjust") != "qfq" or not (start and end and other):
            continue
        a, b = (_decimal(price_changes.get(symbol, item.get("period_change_pct")))
                for symbol, item in zip(order, (row, other), strict=True))
        if a is not None and b is not None:
            comparison["period_change_diff_pp"] = _cross_calculation(
                a, b, "百分点", symbols=order, window_start_date=start, window_end_date=end, adjust="qfq",
            )
            break
    income = [{(row["report_date"], _comparable(row)): row for row in facts["financials_gt"]["income"]
               if row["period_type"] == "cumulative"} for facts in (left, right)]
    for field in ("PARENT_NETPROFIT", "OPERATE_INCOME"):
        for key, row in income[0].items():
            other = income[1].get(key, {})
            a, b = (_monetary(item, field) for item in (row, other))
            if field == "OPERATE_INCOME":
                if a is None:
                    a = _monetary(row, "TOTAL_OPERATE_INCOME")
                if b is None:
                    b = _monetary(other, "TOTAL_OPERATE_INCOME")
            if a is not None and b:
                comparison[field.lower() + "_ratio"] = _cross_calculation(
                    a / _YI, b / _YI, "倍", ratio=True, symbols=order, input_unit="亿元", **_financial_context(row),
                )
                break
    return comparison


def _window_closes(rows: Sequence[Record], start: date, end: date) -> dict[str, Decimal]:
    return {day.isoformat(): close for row in rows
            if (day := _day(row.get("trade_date"))) is not None and start <= day <= end
            and (close := _decimal(row.get("close"))) is not None}


def _align_price_windows(by_symbol: Record, start: date, end: date) -> dict[str, Decimal]:
    stock_closes = {
        symbol: _window_closes([row for row in facts["prices_gt"]["records"] if row.get("adjust") == "qfq"], start, end)
        for symbol, facts in by_symbol.items()
    }
    common_days = set.intersection(*(set(closes) for closes in stock_closes.values())) if stock_closes else set()
    changes = {}
    for symbol, facts in by_symbol.items():
        closes = stock_closes[symbol]
        days = common_days if len(common_days) >= 2 else closes.keys()
        if len(days) < 2:
            # Keep the original summary for traces without enough daily evidence.
            continue
        first, last = min(days), max(days)
        change = _period_change(closes, first, last)
        if change is None:
            continue
        changes[symbol] = change
        dates = {"window_start_date": first, "window_end_date": last}
        window = {**dates, "adjust": "qfq", "period_change_pct": float(change)}
        facts["prices_gt"].update(window, windows=[window])

        market = facts["market_context_gt"]
        benchmarks = {row["index_code"]: row for row in market["benchmarks"]
                      if _window(row) == (first, last)}
        daily = defaultdict(list)
        for row in market["records"]:
            if row.get("index_code"):
                daily[row["index_code"]].append(row)
        market["benchmarks"] = []
        for code in dict.fromkeys((*benchmarks, *daily)):
            summary = benchmarks.get(code, {})
            index_change = _period_change(_window_closes(daily.get(code, []), start, end), first, last)
            if index_change is None:
                index_change = _decimal(summary.get("period_change_pct"))
            if index_change is not None:
                market["benchmarks"].append({
                    **summary, **dates, "index_code": code, "period_change_pct": float(index_change),
                    "stock_period_change_pct": float(change), "excess_pct_points": float(change - index_change),
                })
    return changes


def build_multi_symbol_fact_table(
    trace: SessionTrace, symbols: Sequence[str], as_of: str | None = None, *, turn_idx: int | None = None,
    price_window: Mapping[str, str] | tuple[str, str] | None = None,
) -> Record:
    """Build isolated stock facts and comparisons in symbol order, aligning daily returns if requested."""
    bundle = trace.to_run_bundle(turn_idx=turn_idx)
    if as_of is not None:
        bundle = replace(bundle, as_of=as_of)
    ordered = list(dict.fromkeys(_stock_code(symbol) for symbol in symbols))
    fallback = ordered[0] if len(ordered) == 1 and (not bundle.symbol or bundle.symbol == ordered[0]) else ""
    by_symbol = {}
    calendar = {"as_of": bundle.as_of, "as_of_weekday": _weekday(bundle.as_of)}
    for symbol in ordered:
        facts = build_fact_table(_symbol_bundle(bundle, symbol, fallback=fallback))
        prices = facts["prices_gt"]
        facts["calendar_gt"] = {**calendar, **{key: prices[key] for key in (
            "actual_latest_trade_date", "actual_latest_trade_weekday",
        )}}
        by_symbol[symbol] = facts
    price_changes = {}
    if price_window is not None:
        bounds = ((price_window["start_date"], price_window["end_date"])
                  if isinstance(price_window, Mapping) else price_window)
        start, end = map(_range_day, bounds)
        if start is None or end is None or start > end:
            raise ValueError("price_window requires ordered ISO dates")
        cutoff = _day(bundle.as_of)
        price_changes = _align_price_windows(by_symbol, start, min(end, cutoff) if cutoff else end)
    facts = {"case_id": bundle.case_id, "as_of": bundle.as_of, "symbols": ordered, "by_symbol": by_symbol,
             "cross_stock_gt": _cross_stock_facts(*by_symbol.values(), price_changes) if len(ordered) == 2 else {}}
    extra_tools_gt: dict[str, list[Record]] = {}
    for stock in by_symbol.values():
        for tool, calls in stock.get("extra_tools_gt", {}).items():
            collected = extra_tools_gt.setdefault(tool, [])
            collected.extend(call for call in calls if call not in collected)
    if extra_tools_gt:
        facts["extra_tools_gt"] = extra_tools_gt
    return facts


def resolve_metric_truth(multi_facts: Record, metric_ref: str) -> Record | None:
    """Resolve a metric reference to a value, display unit, and valid rounding bounds."""
    parts = metric_ref.strip().split(":")
    if len(parts) == 2 and parts[0].lower() == "cross":
        return multi_facts.get("cross_stock_gt", {}).get(parts[1].lower())
    if len(parts) != 3 or not (facts := multi_facts.get("by_symbol", {}).get(_stock_code(parts[0]))):
        return None
    _, period, field = parts
    if period.lower() == "valuation":
        valuation = facts["valuation_gt"]
        day = valuation.get("actual_latest_trade_date")
        field = field.lower()
        if field in {"pe_ttm_percentiles", "pb_percentiles"}:
            history = valuation["history_percentiles"].get(field.removesuffix("_percentiles"))
            return {"value": history, "unit": "%", "bounds": [], "trade_date": day} if history else None
        if field in {"pe_ttm", "pb"}:
            return _truth(valuation["snapshot"].get(field), "倍", trade_date=day)
        return None
    if period.lower() == "prices":
        prices = facts["prices_gt"]
        field = field.lower()
        start, end = _window(prices)
        context = {"window_start_date": start, "window_end_date": end, "adjust": prices.get("adjust")}
        if index_codes := _EXCESS_RETURN_INDEX_CODES.get(field):
            benchmarks = [row for row in facts["market_context_gt"]["benchmarks"]
                          if row["index_code"].upper().split(".")[0] in index_codes
                          and row.get("excess_pct_points") is not None]
            if benchmarks:
                benchmark = next((row for row in benchmarks if _window(row) == (start, end)), None)
                benchmark = benchmark or max(benchmarks, key=lambda row: (_window(row)[1] or "",
                                                                         -(_day(_window(row)[0]) or date.max).toordinal()))
                start, end = _window(benchmark)
                return _truth(benchmark["excess_pct_points"], "百分点", window_start_date=start, window_end_date=end,
                              adjust="qfq")
        elif field in {"period_change_pct", "latest_close"}:
            return _truth(prices.get(field), "%" if field == "period_change_pct" else "元", **context)
        return None
    if quarter := re.fullmatch(r"(\d{4})Q([1-4])_single", period, re.I):
        day = f"{quarter[1]}-{list(_QUARTERS)[int(quarter[2]) - 1]}"
        direct = [row for rows in facts["financials_gt"].values() for row in rows if row["period_type"] == "single_quarter"]
        return (_financial_truth(facts["derived_gt"]["single_quarters"], day, field.upper())
                or _financial_truth(direct, day, field.upper()))
    if _range_day(period) is None:
        return None
    if field.lower() in {
        "cash_to_profit_ratio", "gross_margin_pct", "debt_to_assets_pct", "net_margin_pct", "parent_net_margin_pct",
    }:
        return _period_ratio(facts, period, field.lower())
    return _financial_truth([row for rows in facts["financials_gt"].values() for row in rows], period, field.upper())


def _sentences(report: str):
    for line_number, line in enumerate(report.splitlines(), 1):
        line = line.strip()
        if not line or _TABLE_RULE.fullmatch(line) or line.startswith("```"):
            continue
        if line.startswith("|"):
            yield line_number, line
        else:
            for sentence in re.split(r"(?<=[。！？；!?;])\s*|(?<=\.)\s+(?=[A-Z])", line):
                if sentence.strip():
                    yield line_number, sentence.strip()


def _report_date(match: re.Match) -> date | None:
    try:
        return date(int(match["year"]), int(match["month"] or match["cn_month"]),
                    int(match["day"] or match["cn_day"]))
    except ValueError:
        return None


def _weekday_claims(segment: str, dates: list[re.Match]):
    for match in dates:
        after = segment[match.end():match.end() + 36]
        before = segment[max(0, match.start() - 28):match.start()]
        trailing = re.match(rf"[\s*_`(（【\[、,:，：]*(?:(?:当日|当天)\s*)?(?:为|是)?\s*{_WEEKDAY_TOKEN}", after)
        leading = re.search(rf"{_WEEKDAY_TOKEN}[\s*_`(（【\[、,:，：]*(?:为|是)?\s*$", before)
        if trailing or leading:
            yield match, (trailing or leading).group(1)


def _equations(segment: str):
    text = _DATE_PATTERN.sub(lambda date_match: " " * len(date_match.group()), segment).replace("**", "").replace("`", "")
    for match in _EQUATION.finditer(text):
        if re.search(r"\d\s*[+\-−×*÷/]\s*$", text[:match.start()]):
            continue
        if re.match(r"\s*[+\-−×*÷/]\s*\d", text[match.end():]):
            continue
        yield match


def _equation_value(match: re.Match) -> tuple[Decimal, Decimal] | None:
    left, right, result = (_decimal(match[field]) for field in ("left", "right", "result"))
    units = [match[field + "_unit"] for field in ("left", "right", "result")]
    fallback = next((unit for unit in reversed(units) if unit), "")
    units = [unit or fallback for unit in units]
    categories = {
        "percent" if unit in ("%", "％", "百分点") else "shares" if unit.endswith("股") and "/" not in unit
        else "per_share" if unit == "元/股" else "multiple" if unit == "倍" else "amount"
        for unit in units
    }
    if len(categories) > 1 or left is None or right is None or result is None:
        return None
    left *= _AMOUNT_SCALE.get(units[0], 1)
    right *= _AMOUNT_SCALE.get(units[1], 1)
    expected = left + right if match["operator"] == "+" else left - right
    return expected / _AMOUNT_SCALE.get(units[2], 1), result


def _stale_window_issues(bundle: RunBundle) -> list[Record]:
    case_day = _day(bundle.as_of)
    if not case_day:
        return []

    stale: dict[str, tuple[CallRecord, str, date]] = {}
    anchored: set[str] = set()
    for call in bundle.calls:
        tool = call.tool_name
        if tool not in _MARKET_TOOLS or call.status in _UPSTREAM_FAILURES:
            continue
        args = _args(call)
        as_of = _day(args.get("as_of"))
        end_date = _range_day(args.get("end_date"))
        end = end_date or as_of
        if as_of and as_of < case_day:
            stale.setdefault(tool, (call, "as_of", as_of))
        elif end_date and (case_day - end_date).days > _STALE_WINDOW_DAYS:
            stale.setdefault(tool, (call, "end_date", end_date))
        elif (end and 0 <= (case_day - end).days <= _STALE_WINDOW_DAYS
              and call.status in (None, "ok") and _trusted(bundle, call)
              and not _pit_errors(call, bundle, args=args)):
            anchored.add(tool)

    return [
        {
            "code": "STALE_DATA_WINDOW", "tool_name": tool, "call_idx": call.call_idx,
            "field": field, "reported": day.isoformat(), "as_of": case_day.isoformat(),
            "message": f"⚠️ {tool} 第 {call.call_idx} 次工具调用的 {field} 为 {day.isoformat()}，"
                       f"且该工具没有锚定在研究截止日 {case_day.isoformat()} 前 {_STALE_WINDOW_DAYS} 天内的有效调用。",
        }
        for tool, (call, field, day) in stale.items() if tool not in anchored
    ]


def run_rule_checks(bundle: RunBundle, fact_table: Record) -> Record:
    """Check market data freshness, weekday claims, trade dates, and arithmetic."""
    prices = fact_table.get("prices_gt", {})
    cutoff = _day(prices.get("as_of") or fact_table.get("as_of") or bundle.as_of)
    issues = _stale_window_issues(bundle)
    weekday_count = trade_date_count = equation_count = 0
    for line, original in _sentences(bundle.report_text):
        segment = unicodedata.normalize("NFKC", original)
        dates = list(_DATE_PATTERN.finditer(segment))
        for match, claimed in _weekday_claims(segment, dates):
            day = _report_date(match)
            if day is None:
                continue
            weekday_count += 1
            index = int(claimed) - 1 if claimed.isascii() and claimed.isdigit() else "一二三四五六日".index(
                claimed.replace("天", "日")
            )
            if index != day.weekday():
                issues.append({
                    "code": "WEEKDAY_MISMATCH", "line": line, "text": original, "date": day.isoformat(),
                    "reported": _WEEKDAYS[index], "expected": _WEEKDAYS[day.weekday()],
                    "message": f"⚠️ {day.isoformat()} 应为{_WEEKDAYS[day.weekday()]}，报告写成{_WEEKDAYS[index]}。",
                })
        for label in _TRADING_DATE_RE.finditer(segment):
            match = next((candidate for candidate in dates if 0 <= candidate.start() - label.end() <= 38
                          and not re.search(r"[,，;；。]", segment[label.end():candidate.start()])), None)
            if match is None or (day := _report_date(match)) is None:
                continue
            trade_date_count += 1
            if cutoff and day > cutoff:
                issues.append({
                    "code": "TRADE_DATE_AFTER_AS_OF", "line": line, "text": original,
                    "reported": day.isoformat(), "as_of": cutoff.isoformat(),
                    "message": f"⚠️ 报告声称的实际交易日 {day.isoformat()} 晚于研究截止日 {cutoff.isoformat()}。",
                })
            elif cutoff and _LATER_THAN_CUTOFF.match(segment[match.end():].lstrip(" )）]】*_`、，：")):
                issues.append({
                    "code": "DATE_ORDER_MISMATCH", "line": line, "text": original,
                    "reported": day.isoformat(), "as_of": cutoff.isoformat(),
                    "message": f"⚠️ {day.isoformat()} 未晚于研究截止日 {cutoff.isoformat()}。",
                })
        for match in _equations(segment):
            check = _equation_value(match)
            if check is None:
                continue
            equation_count += 1
            expected, displayed = check
            if not _rounds_to(expected, displayed):
                issues.append({
                    "code": "ARITHMETIC_ERROR", "line": line, "text": original, "expression": match.group().strip(),
                    "reported": float(displayed), "expected": float(expected),
                    "message": f"⚠️ {match.group().strip()} 验算结果应为 {expected:f}。",
                })
    return {
        "passed": not issues, "issues": issues, "weekday_checks": weekday_count,
        "trade_date_checks": trade_date_count, "arithmetic_checks": equation_count,
    }


@dataclass(frozen=True)
class _FactNumber:
    label: str
    value: Decimal
    kind: str
    day: str = ""
    period_type: str = ""


def _fact_numbers(table: Record) -> list[_FactNumber]:
    facts: dict[_FactNumber, None] = {}

    def add(label: str, value: object, kind: str, day: str = "", period: str = "") -> None:
        number = _decimal(value)
        if number is not None:
            facts[_FactNumber(label, number, kind, day, period)] = None

    def walk(row: Record, day: str = "") -> None:
        day = row.get("trade_date") or row.get("actual_latest_trade_date") or row.get("window_end_date") or day
        for key, value in row.items():
            if isinstance(value, dict):
                walk(value, day)
            elif isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict):
                        walk(entry, day)
            else:
                if key in {"index_code", "adjust", "total_records", "returned_records", "sample_days", "count"}:
                    continue
                kind = (
                    "percent" if key.endswith(("_pct", "_pct_points")) else
                    "amount" if key in {"total_market_cap", "circulating_market_cap", "amount"} else
                    "shares" if key in {"total_shares", "circulating_shares", "volume"} else "number"
                )
                add(key, value, kind, day)

    for key in ("prices_gt", "market_context_gt", "valuation_gt"):
        walk(table.get(key, {}))
    derived = table.get("derived_gt", {})
    financial_groups = table.get("financials_gt", {}).values()
    for rows in (*financial_groups, derived.get("single_quarters", [])):
        for row in rows:
            day, period = row["report_date"], row["period_type"]
            for field, values in row["fields"].items():
                yuan = values.get("yuan")
                if yuan is not None:
                    add(field, yuan, "amount", day, period)
                    for name in ("yi_round_after_subtraction", "yi_subtract_after_rounding"):
                        if (value := _decimal(values.get(name))) is not None:
                            add(field, value * _YI, "amount", day, period)
                else:
                    add(field, values.get("value"), "percent" if _RATIO_FIELDS.search(field) and not re.search(
                        r"EPS|PER_SHARE|每股", field, re.I
                    ) else "number", day, period)
                for name in ("yoy_pct", "yoy_pct_after_rounding_yi"):
                    add(f"{field}_YOY", values.get(name), "percent", day, period)
    for row in derived.get("period_metrics", []):
        for key, value in row.items():
            if key in {"report_date", "currency", "report_scope", "consolidation_scope", "ttm_parent_netprofit_yi"}:
                continue
            kind = "percent" if key.endswith("_pct") else "amount" if key.endswith("_yuan") else "number"
            add(key.removesuffix("_yuan"), value, kind, row["report_date"], "cumulative")
    return list(facts)


_ALIASES = defaultdict(set)
for _field, _names in _METRIC_LABELS.items():
    for _alias in (_field, *_names):
        _ALIASES[_alias.lower()].add(_field.lower())
_ALIAS_RE = re.compile("|".join(re.escape(alias) for alias in sorted(_ALIASES, key=len, reverse=True)), re.I)
_PERIOD_RE = re.compile(
    r"(?<!\d)(?:20\d{2}|\d{2})(?:\s*年)?\s*"
    r"(?:Q[1-4]|H[12]|上半年|中报|全年|年[报末]|前三季|第?[一二三四]季)", re.I,
)
_TABLE_PIPE = re.compile(r"(?<!\\)\|")
_HEADER_UNIT = re.compile(rf"\(\s*(?:单位\s*[:：]?\s*)?({_UNIT})\s*\)")
_ORDINAL_RE = re.compile(r"(?<!\d)(?:第\s*)?\d+\s*(?=(?:年|月|日|季|周|天|个?交易日))")
_NON_BUSINESS_NUMBERS = (
    _DATE_PATTERN,
    _PERIOD_RE,
    _ORDINAL_RE,
    re.compile(
        r"(?<![\d.,])(?:19|20)\d{2}"
        r"(?:\s*[-–—]\s*(?:(?:19|20)\d{2}|\d{3})(?![\d.])|(?=\s*(?:年|中报|全年|[-–—])))"
    ),
    re.compile(r"(?<![\d.,])(?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])(?![\d.])"),
    re.compile(r"(?<![a-z0-9])(?:Q[1-4]|[1-4]Q\d{2}|(?:3|6|9|12)M\d{2}|H[12]|MA\d+)(?![a-z0-9])", re.I),
    re.compile(r"(?<![\d.,])(?:\d+\s*[/、]\s*)+\d+(?=\s*日均线)"),
    re.compile(r"https?://[^\s|)]+"),
)


def _numeric_text(segment: str, symbol: str) -> str:
    text = unicodedata.normalize("NFKC", segment).replace("**", "").replace("`", "")
    text = _SECTION_PREFIX.sub("", text)
    text = _SYMBOL_TOKEN.sub("", text)
    if symbol and (code := symbol.split(".")[0]).isdigit():
        text = re.sub(rf"(?<![\d.]){code}(?![\d.])(?!(?:\s*{_UNIT}))", "", text)
    return re.sub(r"(?:证券|股票)代码\s*[:：]?\s*\d{6}\b", "", text)


def _business_numeric_tokens(text: str):
    exclusions = [span.span() for pattern in _NON_BUSINESS_NUMBERS for span in pattern.finditer(text)]
    for match, shown, unit in _numeric_tokens(text):
        number_start = match.start("number") + (match["number"][0] in "+-−")
        if not any(start <= number_start < end for start, end in exclusions):
            yield match, shown, unit


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in _TABLE_PIPE.split(line.removeprefix("|").removesuffix("|"))]


def _table_contexts(report: str, symbol: str) -> dict[int, tuple[list[str], str]]:
    contexts = {}
    headings: dict[int, str] = {}
    headers = []
    previous = ""
    for line_number, raw in enumerate(report.splitlines(), 1):
        line = raw.strip()
        if heading := re.match(r"^(#{1,6})\s+(.+)", line):
            level = len(heading[1])
            headings = {depth: text for depth, text in headings.items() if depth < level}
            normalized = _numeric_text(heading[2], symbol)
            if _DATE_PATTERN.search(normalized) or _PERIOD_RE.search(normalized):
                headings[level] = normalized
        if _TABLE_RULE.fullmatch(line) and _TABLE_PIPE.search(previous):
            headers = _table_cells(_numeric_text(previous, symbol))
        elif headers and _TABLE_PIPE.search(line):
            section = next(reversed(headings.values()), "")
            contexts[line_number] = headers, section
        else:
            headers = []
        previous = line
    return contexts


def _numeric_kind(unit: str) -> str:
    if unit in ("%", "％", "百分点"):
        return "percent"
    if unit.endswith("股") and "/" not in unit:
        return "shares"
    if unit in _AMOUNT_SCALE or unit == "元":
        return "amount"
    return "number" if unit else ""


def _display_scales(kind: str, unit: str) -> tuple[int, ...]:
    # Unitless prose may use the raw number or the SOP's default 亿 display.
    if not unit and kind in {"amount", "shares"}:
        return 1, 10**8
    return (_AMOUNT_SCALE.get(unit, 1),)


def _has_rounded_value(values: list[Decimal], shown: Decimal, scale: int = 1) -> bool:
    index = bisect_left(values, shown * scale)
    return any(_rounds_to(value / scale, shown) for value in values[max(0, index - 1):index + 1])


class _NumericFacts:
    def __init__(self, facts: list[_FactNumber], publication_numbers: dict[str, set[Decimal]]):
        self.groups: dict[tuple[str, str], list[_FactNumber]] = defaultdict(list)
        for fact in facts:
            self.groups[fact.kind, fact.label.lower().removesuffix("_yoy")].append(fact)
        self.publication_numbers = {kind: sorted(values) for kind, values in publication_numbers.items()}
        self.exact_values: dict[str, list[Decimal]] = {}
        self.cache: dict[tuple, list[_FactNumber]] = {}

    def has_exact_match(self, shown: Decimal, unit: str, kinds: set[str]) -> bool:
        # Consider all compatible facts before narrowing warning candidates by label and period.
        if unit not in self.exact_values:
            self.exact_values[unit] = sorted({
                fact.value / scale
                for (kind, _), group in self.groups.items() if not kinds or kind in kinds
                for scale in _display_scales(kind, unit)
                for fact in group
            })
        return _has_rounded_value(self.exact_values[unit], shown)

    def has_publication_match(self, shown: Decimal, unit: str, kinds: set[str]) -> bool:
        return any(
            _has_rounded_value(self.publication_numbers[kind], shown, scale)
            for kind in kinds if kind in self.publication_numbers
            for scale in _display_scales(kind, unit)
        )

    def select(self, labels: set[str], kinds: set[str], yoy: bool | None,
               single: bool, dated_text: str) -> list[_FactNumber]:
        key = (tuple(sorted(labels)), tuple(sorted(kinds)), yoy, single, dated_text)
        if key in self.cache:
            return self.cache[key]
        compatible = [
            fact for (kind, label), group in self.groups.items()
            if (not kinds or kind in kinds) and (not labels or label in labels)
            for fact in group
            if (yoy is None or yoy == fact.label.lower().endswith("_yoy"))
            and (not single or fact.period_type != "cumulative")
        ]
        if dated_text:
            matched_dates = {
                (stamp, financials)
                for stamp, financials in {(fact.day, bool(fact.period_type)) for fact in compatible}
                if stamp and (day := _day(stamp)) and _time_mentioned(day, dated_text, financials)
            }
            if matched_dates:
                compatible = [fact for fact in compatible if (fact.day, bool(fact.period_type)) in matched_dates]
        self.cache[key] = compatible
        return compatible


def _facts_for_token(
    facts: _NumericFacts, segment: str, match: re.Match, unit: str, kinds: set[str],
    header: str, row_label: str, section: str,
) -> tuple[set[str], list[_FactNumber]]:
    before = segment[:match.start()]
    previous = list(_ALIAS_RE.finditer(before))
    alias = previous[-1] if previous and len(before) - previous[-1].end() <= 30 else None
    local = before[alias.end():] + segment[match.end():match.end() + 5] if alias else segment
    alias = alias or _ALIAS_RE.search(header) or _ALIAS_RE.search(row_label)
    labels = _ALIASES[alias.group().lower()] if alias else set()
    context = " ".join((local, header, row_label))
    has_yoy = "同比" in context or "yoy" in context.lower()
    yoy = has_yoy if labels and (_numeric_kind(unit) == "percent" or (not unit and has_yoy)) else None
    dated_text = next((text for text in (segment, header, row_label, section)
                       if _DATE_PATTERN.search(text) or _PERIOD_RE.search(text)), "")
    single = bool(re.search(r"单季|第[一二三四]季度", f"{context} {dated_text}")
                  or re.search(r"(?<!\w)Q[1-4]\b", local, re.I))
    return labels, facts.select(labels, kinds, yoy, single, dated_text.replace("前三季", "三季"))


def _magnitude_error(ratio: Decimal, kind: str, unit: str) -> tuple[Decimal, int] | None:
    factors = []
    if kind == "amount" and unit in {"亿元", "万元"}:
        factors.append(10)
    if kind in {"amount", "percent"}:
        factors.append(100)
    if kind == "amount" and unit in {"亿元", "万元", "元"}:
        factors.append(10_000)
    for factor in factors:
        distance = min(abs(ratio / factor - 1), abs(ratio * factor - 1))
        if distance <= Decimal("0.1"):
            return distance, factor
    return None


def _numeric_warning(
    facts: _NumericFacts, segment: str, match: re.Match, shown: Decimal, unit: str,
    *, header: str = "", row_label: str = "", section: str = "",
) -> Record | None:
    if not unit and (header_unit := _HEADER_UNIT.search(header)):
        unit = header_unit[1]
    kind = _numeric_kind(unit)
    kinds = {kind} if kind else set()
    if unit == "元":
        kinds.add("number")
    if facts.has_exact_match(shown, unit, kinds):
        return None
    labels, candidates = _facts_for_token(facts, segment, match, unit, kinds, header, row_label, section)
    publication_kinds = {kind} if unit else {fact.kind for fact in candidates}
    if not labels and not unit:
        # Bare small integers can support other untyped mentions, such as counts.
        publication_kinds.add("")
    if facts.has_publication_match(shown, unit, publication_kinds):
        return None
    possible = []
    for fact in candidates:
        for scale in _display_scales(fact.kind, unit):
            expected = fact.value / scale
            delta = abs(expected - shown)
            relative = delta / abs(expected) if expected else Decimal("Infinity")
            ratio = shown / expected if expected else Decimal(0)
            absolute_tolerance = _ABSOLUTE_TOLERANCES.get(fact.kind, 0)
            if ratio < 0 and (sign_error := abs(ratio + 1)) <= _RELATIVE_TOLERANCE:
                priority, distance = 0, sign_error
                warning_kind, detail = "SIGN_REVERSAL", "疑似正负号反转"
            elif ratio > 0 and (magnitude := _magnitude_error(ratio, fact.kind, unit)):
                distance, factor = magnitude
                priority = 1
                warning_kind, detail = "ORDER_OF_MAGNITUDE", f"疑似约 {factor} 倍量级差"
            elif relative <= _RELATIVE_TOLERANCE or (labels and delta <= absolute_tolerance):
                priority, distance = (2 if relative <= _RELATIVE_TOLERANCE else 3), relative
                warning_kind, detail = "NEAR_VALUE_MISMATCH", "接近真值但超出显示精度"
            else:
                continue
            possible.append(((priority, distance, delta), expected, fact, warning_kind, detail))
    if not possible:
        return None
    _, expected, fact, warning_kind, detail = min(possible, key=lambda item: item[0])
    label = next(iter(_METRIC_LABELS.get(fact.label.removesuffix("_YOY"), ())), fact.label)
    if fact.label.lower().endswith("_yoy"):
        label += "同比"
    reference = format(expected, ".12g")
    return {
        "reported": match.group().strip(), "expected": float(expected), "unit": unit,
        "field": fact.label, "reference_date": fact.day or None,
        "kind": warning_kind,
        "message": f"⚠️ {match.group().strip()} {detail}，{label}参考值为 {reference}{unit}。",
    }


def extract_numeric_sentences(report_text: str, fact_table: Record) -> list[Record]:
    """Return stable sentence IDs and approximate-match warnings for the LLM review."""
    symbol = fact_table.get("symbol") or ""
    publication_numbers: dict[str, set[Decimal]] = defaultdict(set)
    for publication in fact_table.get("visible_publications", []):
        for field in ("title", "summary", "content", "snippet"):
            if isinstance(text := publication.get(field), str):
                normalized = _SYMBOL_TOKEN.sub("", unicodedata.normalize("NFKC", text))
                for _, shown, unit in _business_numeric_tokens(normalized):
                    kind = _numeric_kind(unit)
                    if not unit and (abs(shown) > 100 or shown != shown.to_integral_value()):
                        kind = "number"
                    publication_numbers[kind].add(shown * _AMOUNT_SCALE.get(unit, 1))
    facts = _NumericFacts(_fact_numbers(fact_table), publication_numbers)
    table_contexts = _table_contexts(report_text, symbol)
    results = []
    for line, sentence in _sentences(report_text):
        normalized = _numeric_text(sentence, symbol)
        heading = normalized.lstrip("#> -*•").strip()
        if not re.search(r"\d", normalized) or (
            re.fullmatch(r"\d+(?:\.\d+)*[.、)）:：]*", heading) and not _DATE_PATTERN.fullmatch(heading)
        ):
            continue
        warnings = []
        seen = set()
        headers, section = table_contexts.get(line, ([], ""))
        cells = _table_cells(normalized) if headers else [normalized]
        for index, cell in enumerate(cells):
            header = headers[index] if index < len(headers) else ""
            for match, shown, unit in _business_numeric_tokens(cell):
                warning = _numeric_warning(
                    facts, cell, match, shown, unit, header=header, section=section,
                    row_label=cells[0] if headers and index else "",
                )
                if warning and (identity := (warning["reported"], warning["field"], warning["expected"])) not in seen:
                    warnings.append(warning)
                    seen.add(identity)
        identifier = f"[S{len(results) + 1}]"
        results.append({
            "id": identifier, "line": line, "text": sentence, "warnings": warnings,
            "annotated_text": " ".join((identifier, sentence, *(warning["message"] for warning in warnings))),
        })
    return results
