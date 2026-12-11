"""Deterministic coverage, parameter discipline, and follow-up evaluation."""

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext

from proxy_mcp.enrichment import enrich_publications
from proxy_mcp.schemas import TOOL_REQUEST_MODELS, ToolRequest, end_of_day, parse_market_time

from .loader import (
    EXTRA_DATA_TOOLS, EXTRA_DATE_FIELDS, FOUR_TOOLS, NON_DATA_TOOLS, PUBLICATION_TOOLS, SIX_TOOLS, STATEMENTS,
    CallRecord, Record, RunBundle, extra_record_key, is_extra_data_tool, visible_records,
)

_UPSTREAM_FAILURES = {"timeout", "error", "unavailable"}
_WINDOWS = {
    "get_prices": (75, 120), "get_market_context": (75, 120),
    "get_valuation": (365, None), "get_announcements": (150, 210), "get_news": (20, 45),
}
_BAD_FOLLOWUPS = {"PURE_REDUNDANT", "SELF_INFLICTED_REWORK", "RETRY_LOOP"}
_CLAMPED = re.compile(r"clamped\s+requested\s+limit", re.I)
_NUMBER = r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
_UNIT = r"(?:万亿元|千亿元|百亿元|亿元|亿股|万元|万股|元/股|元|百分点|[%％]|倍|股|亿|万)"
_NUMBER_WITH_UNIT = re.compile(rf"(?<![\d.])(?P<number>{_NUMBER})(?![\d.])(?:\s*(?P<unit>{_UNIT}))?")
_DATE_TOKEN = re.compile(r"(?<!\d)\d{4}(?:[-/.]\d{1,2}[-/.]\d{1,2}|年\s*\d{1,2}月\s*\d{1,2}[日号]?)(?!\d)")
_SYMBOL_TOKEN = re.compile(r"\b\d{6}\.(?:SH|SZ|BJ)\b", re.I)
_AMOUNT_SCALE = {
    "万亿元": 10**12, "千亿元": 10**11, "百亿元": 10**10, "亿元": 10**8,
    "亿": 10**8, "亿股": 10**8, "万元": 10**4, "万股": 10**4, "万": 10**4,
}
_RATIO_FIELDS = re.compile(
    r"(?:(?:^|_)(?:RATIO|MARGIN|RATE|PERCENT|PCT|RO[AE])(?:_|$)|^EPS$|_EPS|^EPS_|PER_SHARE|^BPS$|"
    r"比率|利润率|增长率|每股|收益率|周转率)", re.I,
)
_METRIC_LABELS = {
    "OPERATE_INCOME": ("营业收入", "营收"), "TOTAL_OPERATE_INCOME": ("营业总收入", "总营收"),
    "PARENT_NETPROFIT": ("归母净利润", "归母净利", "归母利润"),
    "DEDUCT_PARENT_NETPROFIT": ("扣非归母净利润", "扣非归母净利", "扣非净利润", "扣非"),
    "NETPROFIT": ("净利润", "净利"), "NETCASH_OPERATE": ("经营活动现金流", "经营现金流", "经营活动产生"),
    "TOTAL_ASSETS": ("总资产", "资产总计"), "TOTAL_LIABILITIES": ("总负债", "负债合计"),
    "TOTAL_EQUITY": ("股东权益", "净资产"), "OPERATE_COST": ("营业成本",),
    "latest_close": ("收盘价", "收盘", "收报"), "close": ("收盘价", "收盘", "收报"),
    "open": ("开盘价", "开盘"), "high": ("最高价", "最高"), "low": ("最低价", "最低"),
    "period_change_pct": ("区间收益", "区间回报", "区间涨幅", "区间涨跌", "期间涨跌"),
    "daily_change_pct": ("单日涨跌", "日涨跌", "单日涨幅"), "volume": ("成交量",),
    "amount": ("成交额",), "pe_ttm": ("PE-TTM", "市盈率", "动态PE"),
    "pe_static": ("静态PE", "静态市盈率"), "pb": ("市净率",), "ps_ttm": ("市销率",),
    "pcf_ttm": ("市现率",), "total_market_cap": ("总市值",), "circulating_market_cap": ("流通市值",),
    "gross_margin_pct": ("毛利率",), "net_margin_pct": ("净利率",),
    "cash_to_profit_ratio": ("净现比",), "debt_to_assets_pct": ("资产负债率",),
    "ttm_parent_netprofit": ("TTM归母", "滚动归母"),
    "excess_pct_points": ("超额", "相对收益", "跑赢", "跑输"),
}


def _market_time(value: object) -> datetime | None:
    try:
        result = parse_market_time(value)
    except ValueError:
        return None
    return result if isinstance(result, datetime) else end_of_day(result)


def _day(value: object) -> date | None:
    instant = _market_time(value)
    return instant.date() if instant else None


def _range_day(value: object) -> date | None:
    return _day(value) if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else None


def _arguments(call: CallRecord) -> Record:
    return call.raw_arguments if isinstance(call.raw_arguments, dict) else {}


def _extra_row_after(row: Record, cutoff: datetime | None) -> bool:
    if cutoff is None:
        return False
    for field in (*EXTRA_DATE_FIELDS, "published_at", "as_of"):
        value = row.get(field)
        if value is None:
            continue
        try:
            when = parse_market_time(value)
        except ValueError:
            continue
        if when > (cutoff if isinstance(when, datetime) else cutoff.date()):
            return True
    return False


def _pit_errors(call: CallRecord, bundle: RunBundle, *, args: Record | None = None) -> list[str]:
    if call.tool_name in NON_DATA_TOOLS:
        return []
    if args is None:
        args = _arguments(call)
    symbol = args.get("symbol")
    cutoff, case_cutoff = _market_time(args.get("as_of")), _market_time(bundle.as_of)
    errors = []
    optional_symbol = call.tool_name == "get_macro_industry" and symbol is None
    if not optional_symbol and (
        not isinstance(symbol, str) or not bundle.symbol or symbol.strip().upper() != bundle.symbol.strip().upper()
    ):
        errors.append("SYMBOL_MISSING_OR_MISMATCH")
    if cutoff is None or case_cutoff is None or cutoff > case_cutoff:
        errors.append("AS_OF_MISSING_INVALID_OR_AFTER_CASE")
    start, end = (_range_day(args.get(field)) for field in ("start_date", "end_date"))
    if ((args.get("start_date") is not None and start is None)
            or (args.get("end_date") is not None and end is None)):
        errors.append("INVALID_DATE_RANGE")
    if start and end and start > end:
        errors.append("START_AFTER_END")
    if cutoff and any(day and day > cutoff.date() for day in (start, end)):
        errors.append("RANGE_AFTER_AS_OF")
    if is_extra_data_tool(call.tool_name):
        bound = min(cutoff, case_cutoff) if cutoff and case_cutoff else cutoff or case_cutoff
        if any(_extra_row_after(row, bound) for row in call.records):
            errors.append("RECORD_AFTER_AS_OF")
    if call.tool_name == "get_prices" and args.get("adjust") != "qfq":
        errors.append("PRICE_ADJUST_NOT_QFQ")
    return errors


def _window_ok(call: CallRecord, bundle: RunBundle) -> bool:
    if call.tool_name in NON_DATA_TOOLS:
        return True
    args = _arguments(call)
    case_day = _day(bundle.as_of)
    end = _range_day(args["end_date"]) if args.get("end_date") is not None else _day(args.get("as_of"))
    if not case_day or not end or not 0 <= (case_day - end).days <= 7:
        return False
    bounds = _WINDOWS.get(call.tool_name)
    if bounds is None:
        return args.get("start_date") is None or bool(
            (start := _range_day(args["start_date"])) and start <= end
        )
    if args.get("start_date") is None:
        return call.tool_name in {"get_prices", "get_market_context", "get_valuation"}
    start = _range_day(args["start_date"])
    if not start:
        return False
    minimum, maximum = bounds
    days = (end - start).days
    return days >= minimum and (maximum is None or days <= maximum)


def _schema_error(call: CallRecord) -> bool:
    return call.source == "proxy" and call.status == "error"


def _misuse(call: CallRecord) -> bool:
    model = TOOL_REQUEST_MODELS.get(call.tool_name)
    if model is None:
        return (call.tool_name not in NON_DATA_TOOLS and call.tool_name not in EXTRA_DATA_TOOLS
                and not call.proxy_tool_call_id)
    query = _arguments(call).get("query")
    illegal_field = any(re.search(r"extra inputs|extra field|unexpected (?:keyword|field)|"
                                  r"unknown (?:argument|field)|(?:illegal|unsupported|forbidden) field",
                                  warning, re.I) for warning in call.warnings)
    extra = _arguments(call).keys() - model.model_fields.keys()
    return bool((call.tool_name == "get_financials" and query is not None and str(query).strip())
                or (_schema_error(call) and (extra or illegal_field)))


def _upstream_failure(call: CallRecord) -> bool:
    return bool(call.source and call.source not in {"proxy", "mock"} and not call.mock_mode
                and call.status in _UPSTREAM_FAILURES)


def _requested_statements(call: CallRecord) -> set[str]:
    value = _arguments(call).get("statement")
    return {value} if value in STATEMENTS else set(STATEMENTS) if value in (None, "all") else set()


def record_key(tool: str, row: Record, args: Record | None = None) -> tuple | None:
    """Natural keys are scoped to their tool and omit non-identifiable rows."""
    args = args or {}
    trade_date = row.get("trade_date")
    if tool == "get_prices" and trade_date:
        return trade_date, row.get("adjust") or args.get("adjust")
    if tool == "get_valuation" and trade_date:
        return row.get("record_type") or "stock_valuation", row.get("index_code"), trade_date
    if tool == "get_market_context":
        identity = row.get("index_code") or row.get("sector_name")
        if identity and (trade_date or row.get("window") or row.get("window_end")):
            window = row.get("window")
            if isinstance(window, list):
                window = tuple(window)
            if isinstance(window, dict):
                window = (window.get("start"), window.get("end"))
            kind = row.get("record_type") or ("benchmark_index" if row.get("index_code") else "sector_context")
            return (kind, identity, trade_date or window or (row.get("window_start"), row.get("window_end")))
    if tool == "get_financials":
        day = _day(row.get("report_date") or row.get("REPORT_DATE"))
        statement = row.get("statement") or args.get("statement")
        if day and statement in STATEMENTS:
            return statement, day.isoformat()
    if tool in PUBLICATION_TOOLS:
        if row.get("event_id"):
            return ("event_id", str(row["event_id"]))
        if row.get("url"):
            return ("url", row["url"])
        if row.get("published_at") and row.get("title"):
            return "publication", row["published_at"], row["title"]
    if tool == "calculate" or is_extra_data_tool(tool):
        return extra_record_key(tool, row, args)
    return None


def _scope(call: CallRecord) -> tuple:
    args = _arguments(call)
    return (
        str(args.get("symbol", "")).strip().upper(), _market_time(args.get("as_of")),
        _range_day(args.get("start_date")), _range_day(args.get("end_date")) or _day(args.get("as_of")),
        args.get("adjust"), tuple(sorted(_requested_statements(call))) if call.tool_name == "get_financials" else (),
        str(args.get("query") or "").strip(),
    )


def _same_subject(previous: CallRecord, current: CallRecord) -> bool:
    old, new = _arguments(previous), _arguments(current)
    if old.get("symbol") and new.get("symbol") and str(old["symbol"]).upper() != str(new["symbol"]).upper():
        # A wrong symbol followed by a corrected one is itself rework.
        return bool(previous.status == "error")
    if current.tool_name == "get_financials" and not _requested_statements(previous) & _requested_statements(current):
        return False
    if current.tool_name in PUBLICATION_TOOLS and old.get("query") != new.get("query"):
        return False
    old_start, new_start = (_range_day(args.get("start_date")) or date.min for args in (old, new))
    old_end, new_end = (_range_day(args.get("end_date")) or _day(args.get("as_of")) or date.max
                        for args in (old, new))
    return max(old_start, new_start) <= min(old_end, new_end)


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value).strip().replace(",", "").replace("−", "-"))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _rounds_to(value: Decimal, displayed: Decimal) -> bool:
    # Half of the last displayed digit, including ordinary half-up ties.
    with localcontext() as context:
        context.prec = max(32, value.adjusted() - displayed.as_tuple().exponent + 4)
        return abs(value - displayed) <= Decimal(1).scaleb(displayed.as_tuple().exponent) / 2


def _numeric_tokens(segment: str) -> list[tuple[re.Match, Decimal, str]]:
    return [(match, number, match["unit"] or "") for match in _NUMBER_WITH_UNIT.finditer(segment)
            if (number := _decimal(match["number"])) is not None]


def _metric_mentioned(field: str, text: str) -> bool:
    field = field.removesuffix("_YOY").removesuffix("_yoy")
    return any(word.lower() in text.lower() for word in (field, *_METRIC_LABELS.get(field, ())))


def _report_segments(text: str) -> list[str]:
    segments, headers = [], []
    period_context = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line[1:-1].split("|")]
            if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                continue
            if not headers:
                headers = cells
            else:
                segments.extend(f"{headers[0]} | {header} | {cells[0]} | {value}"
                                for header, value in zip(headers[1:], cells[1:]) if value)
        else:
            headers = []
            if line.startswith(("#", "**")):
                periods = re.findall(r"(?:20\d{2}|\d{2})(?:\s*年)?\s*(?:Q[1-4]|H1|上半年|[一二三四]季报?)",
                                     line, re.I)
                if periods:
                    period_context = " ".join(periods)
                elif line.startswith("#"):
                    period_context = ""
            segments.extend(f"{segment} {period_context}" for segment in re.split(r"[。！？；!?;]", line)
                            if segment.strip())
    return segments


def _time_mentioned(day: date, text: str, financials: bool) -> bool:
    dates = (day.isoformat(), day.strftime("%Y/%m/%d"), f"{day.year}/{day.month}/{day.day}",
             f"{day.year}年{day.month}月{day.day}日", f"{day.month}月{day.day}日",
             f"{day.month:02d}-{day.day:02d}")
    if any(value in text for value in dates):
        return True
    if financials and (quarter := {3: 1, 6: 2, 9: 3, 12: 4}.get(day.month)):
        chinese = "一二三四"[quarter - 1]
        qualifier = {2: "|H1|上半年|中报", 3: "|前三季度", 4: "|年报|全年|年末"}.get(quarter, "")
        return bool(re.search(rf"(?<!\d)(?:{day.year}|{day.year % 100:02})\s*(?:年\s*)?"
                              rf"(?:Q{quarter}|第?{chinese}季{qualifier})", text, re.I))
    return False


def _financial_evidence(
    key: tuple, row: Record, observations: dict[tuple, Record],
) -> list[tuple[str, Decimal, date, bool]]:
    if key[0] == "balance":
        return []
    day = date.fromisoformat(key[1])
    quarter_ends = ("03-31", "06-30", "09-30", "12-31")
    if day.isoformat()[5:] not in quarter_ends:
        return []
    number = quarter_ends.index(day.isoformat()[5:])
    evidence = []
    # A row can contribute either side of the subtraction, and either year of the YoY.
    for index in (number, number + 1):
        if index >= len(quarter_ends):
            continue
        for year in (day.year, day.year + 1):
            def quarter_values(year: int) -> dict[str, tuple[Decimal, Decimal]]:
                current = observations.get((key[0], f"{year}-{quarter_ends[index]}"), {})
                prior = observations.get((key[0], f"{year}-{quarter_ends[index - 1]}"), {}) if index else {}
                if current.get("period_type") != "cumulative" or (index and prior.get("period_type") != "cumulative"):
                    return {}
                values = {}
                for field in current:
                    if field.lower().endswith(("_yoy", "_pct", "_eps", "_ratio")):
                        continue
                    left, right = _decimal(current[field]), _decimal(prior.get(field)) if index else Decimal(0)
                    if left is not None and right is not None:
                        scale, places = Decimal(10**8), Decimal("0.01")
                        rounded = (left / scale).quantize(places, rounding=ROUND_HALF_UP)
                        rounded -= (right / scale).quantize(places, rounding=ROUND_HALF_UP)
                        values[field] = left - right, rounded
                return values

            current, prior = quarter_values(year), quarter_values(year - 1)
            target = date.fromisoformat(f"{year}-{quarter_ends[index]}")
            for field in row:
                if field not in current:
                    continue
                raw, rounded = current[field]
                if year == day.year:
                    evidence.extend(((field, raw, target, False), (field, rounded * 10**8, target, False)))
                if field in prior:
                    for value, base in zip((raw, rounded), prior[field]):
                        if base:
                            evidence.append((field, (value - base) / abs(base) * 100, target, True))
    return evidence


def _visible_value_used(
    call: CallRecord, key: tuple, row: Record, segments: list[str], observations: dict[tuple, Record],
    default_amount_unit: str | None,
) -> bool:
    financials = call.tool_name == "get_financials"
    day = _day(row.get("report_date") or row.get("REPORT_DATE") or row.get("trade_date") or row.get("window_end"))
    if is_extra_data_tool(call.tool_name):
        day = next((day for field in EXTRA_DATE_FIELDS if (day := _day(row.get(field)))), day)
    transformed = _financial_evidence(key, row, observations) if financials and row.get("period_type") == "cumulative" else []
    for segment in segments:
        subject = bool(day and _time_mentioned(day, segment, financials))
        for identity_field in ("index_name", "index_code", "sector_name", "index_name_cn"):
            identity = row.get(identity_field)
            if isinstance(identity, str) and identity:
                subject |= identity in segment
        stripped = _SYMBOL_TOKEN.sub("", _DATE_TOKEN.sub("", segment.replace("**", "").replace("`", "")))
        tokens = _numeric_tokens(stripped)
        local_unit = re.search(r"(?:单位\s*[:：为]?\s*|[（(])(亿元|万元|元)(?=[）)\s|]|$)", segment)
        implicit_unit = local_unit.group(1) if local_unit else default_amount_unit

        def matches(value: Decimal, shown: Decimal, unit: str, monetary: bool) -> bool:
            if not unit and implicit_unit and monetary:
                unit = implicit_unit
            return _rounds_to(value / _AMOUNT_SCALE.get(unit, 1), shown)

        for field, value, target, yoy in transformed:
            if (_time_mentioned(target, segment, True) and _metric_mentioned(field, segment)
                    and re.search(r"单季|[Qq][1-4]|第[一二三四]季", segment)
                    and (not yoy or "同比" in segment)
                    and any(matches(value, shown, unit, not yoy)
                            for _, shown, unit in tokens if (unit in ("%", "％")) == yoy)):
                return True
        if not subject:
            continue
        for field, raw in row.items():
            if field.lower() in {"trade_date", "report_date", "security_code", "serial", "index_code"}:
                continue
            value = _decimal(raw)
            if value is None or not _metric_mentioned(field, segment):
                continue
            growth = field.lower().endswith("_yoy")
            if growth and "同比" not in segment and "yoy" not in segment.lower():
                continue
            monetary = financials and not growth and not _RATIO_FIELDS.search(field)
            if any(matches(value, shown, unit, monetary) for _, shown, unit in tokens):
                return True
    return False


def _call_rows(call: CallRecord, visible: bool) -> dict[tuple, Record]:
    args = call.trace_arguments or _arguments(call)
    rows = visible_records(call) if visible else call.records
    result = {}
    identities = {}
    if visible and call.tool_name in PUBLICATION_TOOLS:
        for row in call.records:
            if key := record_key(call.tool_name, row):
                for alternate in (("url", row.get("url")), ("publication", row.get("published_at"), row.get("title"))):
                    if all(alternate):
                        if alternate not in identities:
                            identities[alternate] = key
                        elif identities[alternate] != key:
                            identities[alternate] = None
    for row in rows:
        if key := record_key(call.tool_name, row, args):
            if identities and key[0] != "event_id":
                key = identities.get(key) or key
            result[key] = row
    return result


def _publication_summary(row: Record) -> Record:
    fields = {field: row[field] for field in ("event_id", "published_at", "title", "source", "url",
                                             "summary", "content", "snippet") if row.get(field)}
    cleaned, _ = enrich_publications(ToolRequest.model_construct(), [fields], truncate_text=False)
    return cleaned[0]


def evaluate_tool_use(bundle: RunBundle) -> Record:
    """Score three equally weighted dimensions, with a zero-score PIT gate.

    Rates are fractions. A legitimate first retry of an upstream failure is
    allowed even when it fails again, but only new visible evidence enters
    the follow-up utilization denominator.
    """
    required = SIX_TOOLS if bundle.tool_mode == "6tools" else FOUR_TOOLS
    covered: set[str] = set()
    statements: set[str] = set()
    histories: dict[str, list[tuple[CallRecord, Record]]] = {}
    proxy_seen: dict[str, set[tuple]] = {}
    visible_seen: dict[str, set[tuple]] = {}
    diagnostics, pending = [], []
    case_day = _day(bundle.as_of)
    segments = _report_segments(bundle.report_text)
    default_unit = re.search(r"(?:金额(?:统一)?(?:换算为|以)|金额单位\s*[:：为]?)\s*(亿元|万元|元)", bundle.report_text)
    amount_unit = default_unit.group(1) if default_unit else None
    views = [_call_rows(call, True) for call in bundle.calls]
    financial_observations = {
        key: row for call, view in zip(bundle.calls, views) if call.tool_name == "get_financials"
        for key, row in view.items() if row.get("period_type") == "cumulative" and not row.get("values_withheld")
    }
    utilized = eligible = clamped_count = 0

    for call, visible_rows in zip(bundle.calls, views):
        tool = call.tool_name
        history = histories.setdefault(tool, [])
        misuse, schema_error = _misuse(call), _schema_error(call)
        upstream = _upstream_failure(call)
        pit_errors = _pit_errors(call, bundle)
        clamped = sum(bool(_CLAMPED.search(warning)) for warning in call.warnings)
        clamped_count += clamped
        has_window = tool in _WINDOWS or (is_extra_data_tool(tool) and not misuse)
        window = _window_ok(call, bundle) if not history and has_window else None
        if not misuse and not schema_error and call.status is not None and (
            call.status not in _UPSTREAM_FAILURES or upstream
        ):
            covered.add(tool)
            if tool == "get_financials":
                if upstream:
                    statements.update(_requested_statements(call))
                else:
                    statements.update(s for s in (call.summary or {}).get("statements", []) if s in STATEMENTS)
                    statements.update(row["statement"] for row in call.records if row.get("statement") in STATEMENTS)

        proxy_rows = _call_rows(call, False)
        seen_proxy, seen_visible = proxy_seen.setdefault(tool, set()), visible_seen.setdefault(tool, set())
        new_proxy = proxy_rows.keys() - seen_proxy
        new_visible = visible_rows.keys() - seen_visible
        recovered = new_visible & seen_proxy
        classification = "INITIAL"
        utilization = None
        if history:
            same_scope = [prior for prior, _ in history if _scope(prior) == _scope(call)]
            prior_failures = [prior for prior in same_scope if _upstream_failure(prior)]
            repeated_failure = sum(
                prior.status in {"error", "timeout", "unavailable", "empty"} for prior in same_scope
            ) >= 2 or (
                upstream and prior_failures and any(prior.turn == call.turn and call.turn is not None
                                                   for prior in prior_failures)
            )
            genuine_novelty = new_visible - seen_proxy
            prior_relevant = next(((prior, outcome) for prior, outcome in reversed(history)
                if prior.turn is None or call.turn is None or prior.turn != call.turn
                if _same_subject(prior, call)), None)
            damaged_scope = False
            if prior_relevant:
                _, outcome = prior_relevant
                damaged_scope = bool(outcome["flags"] or outcome["pit_errors"])
            new_proxy_only = new_proxy - visible_rows.keys()
            if len(prior_failures) >= 2 or (repeated_failure and not new_visible):
                classification = "RETRY_LOOP"
            elif damaged_scope or (recovered and not genuine_novelty):
                classification = "SELF_INFLICTED_REWORK"
            elif new_visible or new_proxy_only or prior_failures:
                classification = "JUSTIFIED_FOLLOWUP"
            else:
                classification = "PURE_REDUNDANT"
            if classification == "JUSTIFIED_FOLLOWUP" and tool in TOOL_REQUEST_MODELS and new_visible:
                if tool in PUBLICATION_TOOLS:
                    utilization = "PENDING"
                    pending.append({
                        "call_idx": call.call_idx, "turn": call.turn, "tool_name": tool,
                        "new_visible_records": [_publication_summary(row) for key, row in visible_rows.items()
                                                if key in new_visible],
                    })
                else:
                    eligible += 1
                    used = any(_visible_value_used(call, key, row, segments, financial_observations, amount_unit)
                               for key, row in visible_rows.items() if key in new_visible and not row.get("values_withheld"))
                    utilized += used
                    utilization = "USED" if used else "RESULT_IGNORED"

        flags = [flag for flag, present in (("TOOL_MISUSE", misuse), ("SCHEMA_ERROR", schema_error)) if present]
        call_day = _day(_arguments(call).get("as_of")) if tool not in NON_DATA_TOOLS else None
        if call_day and case_day and call_day < case_day:
            flags.append("AS_OF_BEFORE_CASE")
        clean_params = not (pit_errors or flags)
        diagnostic = {
            "call_idx": call.call_idx, "turn": call.turn, "tool_name": tool, "status": call.status,
            "classification": classification, "flags": flags, "pit_errors": pit_errors,
            "param_compliant": clean_params, "clean": clean_params and classification not in _BAD_FOLLOWUPS,
            "window_baseline_ok": window, "clamped_limit_count": clamped, "upstream_failure": upstream,
            "proxy_alignment": call.proxy_alignment, "truncated": call.truncated,
            "new_proxy_keys": [key for key in proxy_rows if key in new_proxy],
            "new_visible_keys": [key for key in visible_rows if key in new_visible],
            "recovered_visible_keys": [key for key in visible_rows if key in recovered],
            "utilization": utilization,
        }
        diagnostics.append(diagnostic)
        history.append((call, diagnostic))
        seen_proxy.update(proxy_rows)
        seen_visible.update(visible_rows)

    count = len(diagnostics)
    missing = [tool for tool in required if tool not in covered]
    missing_statements = [statement for statement in STATEMENTS if statement not in statements]
    coverage = (len(required) - len(missing) + len(STATEMENTS) - len(missing_statements)) / (
        len(required) + len(STATEMENTS)
    )
    pit = bool(count) and all(not row["pit_errors"] for row in diagnostics)
    param_rate = sum(row["param_compliant"] for row in diagnostics) / count if count else 0.0
    clean_rate = sum(row["clean"] for row in diagnostics) / count if count else 0.0
    utilization_rate = utilized / eligible if eligible else None
    windows = [row["window_baseline_ok"] for row in diagnostics if row["window_baseline_ok"] is not None]
    window_rate = sum(windows) / len(windows) if windows else 0.0
    efficiency = (clean_rate + utilization_rate) / 2 if utilization_rate is not None else clean_rate
    score = round(100 * (coverage + (param_rate + window_rate) / 2 + efficiency) / 3, 2) if pit else 0.0
    return {
        "pit_compliant": pit, "coverage_complete": not (missing or missing_statements),
        "coverage": coverage, "tool_mode": bundle.tool_mode,
        "missing_tools": missing, "missing_financial_statements": missing_statements,
        "param_compliance_rate": param_rate, "clean_call_rate": clean_rate,
        "followup_utilization_rate": utilization_rate, "window_baseline_ok": bool(windows) and all(windows),
        "clamped_limit_count": clamped_count, "call_diagnostics": diagnostics,
        "pending_followup_checks": pending, "tool_use_score": score,
    }
