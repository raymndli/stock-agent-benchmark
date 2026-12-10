"""Summarize point-in-time records and prepare details for display."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import date, datetime
from html.parser import HTMLParser
from itertools import islice, pairwise, zip_longest
from math import isfinite
from statistics import mean, median, pstdev

from .as_of_filter import WITHHELD_FINANCIAL_FIELDS, market_context_window, withheld_financial_metadata
from .providers.normalization import number
from .schemas import Record, Status, ToolRequest, parse_market_time

MA_PERIODS = (5, 10, 20, 60)
INSUFFICIENT_SAMPLE = "insufficient_sample"
SLOPE_THRESHOLD = 0.02
VALUATION_SNAPSHOT_FIELDS = (
    "close", "total_market_cap", "circulating_market_cap", "total_shares", "pe_ttm", "pe_static", "pb",
    "ps_ttm", "pcf_ttm", "peg",
)
INDUSTRY_BENCHMARK_FIELDS = (
    "index_code", "index_name", "trade_date", "pe", "pb", "pe_percentile_pct", "pb_percentile_pct",
    "pe_sample_days", "pb_sample_days", "source",
)
VALUATION_WINDOWS = {"1y": 365, "3y": 1095, "5y": 1825}
MIN_VALUATION_SAMPLE_DAYS = 20
PUBLICATION_TEXT_FIELDS = {"summary", "content", "snippet"}
PUBLICATION_BLOCK_TAGS = {
    "br", "div", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "section",
    "table", "tbody", "td", "th", "thead", "tr", "ul",
}
_PUBLICATION_HEADER = re.compile(r"""
    \A\s*(?:\ufeff\s*)?
    (?:(?:证券|股票)\s*)?代码\s*(?:[:：]\s*)?
    (?:(?:SH|SZ|BJ|ＳＨ|ＳＺ|ＢＪ)[.．\-－]?\s*)?\d{6}
    (?:\s*[.．]\s*(?:SH|SZ|BJ|SS|ＳＨ|ＳＺ|ＢＪ|ＳＳ))?
    \s*(?:[|｜,，;；]\s*)?
    (?:(?:证券|股票)\s*)?简称\s*(?:[:：]\s*)?
    (?:[A-Za-zＡ-Ｚａ-ｚ*＊]{1,4}\s+)?[\w*＊·.\-]{1,16}
    \s*(?:[|｜,，;；]\s*)?
    (?:公告\s*号|(?:公告\s*)?编号)\s*(?:[:：]\s*)?(?:临时?\s*)?(?:第\s*)?
    (?:\d{4}\s*(?:[-－–—﹣−/]\s*|年\s*第?\s*)|[〔\[（(【]\s*\d{4}\s*[〕\]）)】]\s*第?\s*)
    \d{1,6}(?!\d)(?:\s*号)?\s*(?:[|｜]\s*)?
""", re.VERBOSE | re.IGNORECASE)

_DISCLOSURE_ACCURACY = r"真实(?:性)?\s*[、，,]\s*准确(?:性)?\s*[、，,和及与]\s*完整(?:性)?"
_DISCLOSURE_MISSTATEMENTS = r"虚假记载\s*[、，,]\s*误导性陈述\s*(?:、|或(?:者)?|和|及)\s*重大遗漏"
_DISCLOSURE_NO_MISSTATEMENTS = rf"(?:不存在|没有)\s*(?:任何\s*)?{_DISCLOSURE_MISSTATEMENTS}"
_PUBLICATION_GUARANTEE = re.compile(rf"""
    (?:\A|(?<=[\s。！？!?；;]))
    (?:
        (?:本?公司\s*(?:及\s*)?)?
        (?:董事会|监事会)(?:\s*(?:及\s*)?全体\s*(?:成员|董事|监事))?
        |本?公司\s*(?:(?:及\s*)?全体\s*(?:董事|监事))?
    )\s*保证\s*
    (?:本?公告|(?:本次)?信息披露|本?报告)\s*(?:的\s*)?内容\s*(?:的\s*)?
    (?:
        {_DISCLOSURE_NO_MISSTATEMENTS}
        |{_DISCLOSURE_ACCURACY}(?:\s*[，,]\s*{_DISCLOSURE_NO_MISSTATEMENTS})?
    )
    (?:\s*[，,]\s*(?:并\s*)?
        (?:对\s*(?:
            (?:其|上述|本公告|公告|披露)\s*(?:的\s*)?内容(?:\s*(?:的\s*)?{_DISCLOSURE_ACCURACY})?
            |其\s*{_DISCLOSURE_ACCURACY}
            |(?:本公告|公告)\s*中\s*(?:的\s*)?(?:{_DISCLOSURE_MISSTATEMENTS}|虚假记载)
        )\s*)?
        (?:依法\s*)?承担\s*(?:相应\s*|个别\s*(?:及|和|与)\s*连带\s*(?:的\s*)?)?(?:法律)?责任
    )?
    (?:\s*[。.；;](?![”’」』"])|(?=\n|\Z))
""", re.VERBOSE)


class _PublicationHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden = True
        if tag in PUBLICATION_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden = False
        if tag in PUBLICATION_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _publication_plain_text(value: str) -> str:
    parser = _PublicationHTMLParser()
    parser.feed(value)
    parser.close()
    # Keep line breaks for disclosure clauses without a final period.
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = _PUBLICATION_HEADER.sub("", "\n".join(filter(None, lines)))
    text = _PUBLICATION_GUARANTEE.sub("", text)
    return " ".join(text.split())


def compact_publication_text(records: list[Record], max_chars: int) -> list[Record]:
    """Shorten plain text or omit the text fields when max_chars is zero."""
    return [
        {
            field: value[:max_chars - 1].rstrip() + "…"
            if field in PUBLICATION_TEXT_FIELDS and isinstance(value, str) and len(value) > max_chars
            else value
            for field, value in record.items()
            if max_chars or field not in PUBLICATION_TEXT_FIELDS
        }
        for record in records
    ]


def enrich_publications(
    request: ToolRequest, records: list[Record], *, truncate_text: bool = True
) -> tuple[list[Record], list[str]]:
    cleaned = [
        {
            field: _publication_plain_text(value)
            if field in PUBLICATION_TEXT_FIELDS and isinstance(value, str) else value
            for field, value in record.items()
        }
        for record in records
    ]
    if not truncate_text:
        return cleaned, []
    max_chars = 360 if request.query is None else 700
    compacted = compact_publication_text(cleaned, max_chars)
    warnings = [f"Publication text was compacted to {max_chars} characters per field."] if compacted != cleaned else []
    return compacted, warnings


def enrich_prices(
    request: ToolRequest, status: Status, records: list[Record], *, indicator_records: list[Record] | None = None
) -> tuple[Record | None, list[str]]:
    """Summarize the filtered window and optionally use earlier sessions for technical indicators.

    Both record lists are in ascending trade-date order, before applying the response limit.
    """
    cutoff_date = request.cutoff.date()
    requested_end_date = min(request.end_date or cutoff_date, cutoff_date).isoformat()
    dates = [str(record["trade_date"]) for record in records]
    conflict_dates = [day for day, count in Counter(dates).items() if count > 1]
    summary: Record = {"requested_end_date": requested_end_date, "total_records": len(records)}
    if status == "conflict" or conflict_dates:
        summary.update(conflict_detected=True, conflict_dates=conflict_dates)
        if conflict_dates:
            cause = f"get_prices detected conflicting records for trade_date {', '.join(conflict_dates)}."
        else:
            cause = "get_prices received a conflict status from the provider."
        return summary, [f"{cause} Price and moving-average conclusions were withheld."]
    if status != "ok" or not records:
        return None, []

    latest_date = dates[-1]
    date_aligned = latest_date == requested_end_date
    warnings = []
    if not date_aligned:
        warnings.append(
            f"get_prices requested end date {requested_end_date} differs from actual latest trade date "
            f"{latest_date}. Prices and technical indicators are based on {latest_date}."
        )

    closes = [number(record.get("close")) for record in records]
    latest_close = closes[-1]
    prev_close = closes[-2] if len(closes) >= 2 else None
    daily_change = _change(latest_close, prev_close)
    period_change = _change(latest_close, closes[0]) if len(closes) >= 2 else None
    adjustments = _price_adjustments(records)
    summary.update(
        actual_latest_trade_date=latest_date,
        date_aligned=date_aligned,
        window_start_date=dates[0],
        window_end_date=latest_date,
        adjust=next(iter(adjustments)) if len(adjustments) == 1 else "mixed",
        latest_close=latest_close,
        prev_close=prev_close,
        daily_change=_rounded(daily_change),
        daily_change_pct=_rounded(_percent(daily_change, prev_close)),
        period_change_pct=_rounded(_percent(period_change, closes[0])),
        period_high=max(_prices_with_close_fallback(records, closes, "high"), default=None),
        period_low=min(_prices_with_close_fallback(records, closes, "low"), default=None),
    )

    technical_records, technical_closes = records, closes
    if indicator_records:
        indicator_dates = [str(record["trade_date"]) for record in indicator_records]
        duplicate_dates = [day for day, count in Counter(indicator_dates).items() if count > 1]
        if duplicate_dates:
            warnings.append(
                f"get_prices detected duplicate trade_date values in indicator warmup: {', '.join(duplicate_dates)}. "
                "Technical indicators use the requested window."
            )
        elif (
            indicator_dates[-1] == latest_date
            and len(adjustments) == 1
            and _price_adjustments(indicator_records) == adjustments
        ):
            technical_records = indicator_records
            technical_closes = [number(record.get("close")) for record in technical_records]

    valid_closes = [close for close in technical_closes if close is not None]
    summary.update(
        ma={f"ma{period}": _moving_average(valid_closes, technical_closes[-1], period) for period in MA_PERIODS},
        macd=_macd(valid_closes),
        rsi14=_rsi14(valid_closes),
        boll20=_boll20(valid_closes),
        volume=_volume_summary(technical_records),
    )
    return summary, warnings


def _price_adjustments(records: list[Record]) -> set[str]:
    return {
        value if value in ("none", "qfq", "hfq") else "unknown"
        for value in (record.get("adjust") for record in records)
    }


def split_valuation_records(records: list[Record]) -> tuple[list[Record], list[Record]]:
    stock_records: list[Record] = []
    industry_records: list[Record] = []
    for record in records:
        if record.get("record_type") == "industry_valuation":
            industry_records.append(record)
        else:
            stock_records.append(record)
    return stock_records, industry_records


def enrich_valuation(
    request: ToolRequest, status: Status, records: list[Record], *, history_records: list[Record] | None = None
) -> tuple[Record | None, list[str]]:
    """Summarize the sorted request window and calculate percentiles from PIT history."""
    cutoff_date = request.cutoff.date()
    requested_end_date = min(request.end_date or cutoff_date, cutoff_date).isoformat()
    stock_records, industry_records = split_valuation_records(records)
    dates = [str(record["trade_date"]) for record in stock_records]
    conflict_dates = [day for day, count in Counter(dates).items() if count > 1]
    summary: Record = {"requested_end_date": requested_end_date, "total_records": len(records)}
    if status == "conflict" or conflict_dates:
        summary.update(conflict_detected=True, conflict_dates=conflict_dates)
        if conflict_dates:
            cause = f"get_valuation detected conflicting records for trade_date {', '.join(conflict_dates)}."
        else:
            cause = "get_valuation received a conflict status from the provider."
        return summary, [f"{cause} The latest valuation snapshot and historical percentiles were withheld."]
    if status != "ok" or not records:
        return None, []

    latest = {field: number(stock_records[-1].get(field)) for field in VALUATION_SNAPSHOT_FIELDS} if stock_records else {}
    if industry_records:
        benchmark = max(industry_records, key=lambda row: (str(row["trade_date"]), str(row.get("index_code"))))
        summary["industry_benchmark"] = _industry_benchmark(benchmark, latest)
    if not stock_records:
        return summary, []

    latest_date = dates[-1]
    latest_day = date.fromisoformat(latest_date)
    date_aligned = latest_date == requested_end_date
    warnings = []
    if not date_aligned:
        warnings.append(
            f"get_valuation requested end date {requested_end_date} differs from actual latest trade date "
            f"{latest_date}. The valuation snapshot and historical percentiles are based on {latest_date}."
        )

    percentile_records = stock_records
    if history_records is not None:
        history_stock_records, _ = split_valuation_records(history_records)
        history_date_counts = Counter(str(record["trade_date"]) for record in history_stock_records)
        duplicate_dates = sorted(day for day, count in history_date_counts.items() if count > 1)
        if duplicate_dates:
            warnings.append(
                f"get_valuation detected duplicate trade_date values in valuation history: "
                f"{', '.join(duplicate_dates)}. Historical percentiles use the requested window."
            )
        else:
            percentile_records = [
                record for record in history_stock_records if str(record["trade_date"]) <= latest_date
            ]

    days_ago = [(latest_day - date.fromisoformat(str(record["trade_date"]))).days for record in percentile_records]
    history = {}
    for field in ("pe_ttm", "pb"):
        positive_samples = [
            (age, value) for age, record in zip(days_ago, percentile_records, strict=True)
            if (value := number(record.get(field))) is not None and value > 0
        ]
        history[field] = {
            window: _valuation_percentile(latest[field], [value for age, value in positive_samples if age <= days])
            for window, days in VALUATION_WINDOWS.items()
        }
    summary.update(
        actual_latest_trade_date=latest_date, date_aligned=date_aligned, latest=latest, history_percentiles=history,
    )
    return summary, warnings


def _industry_benchmark(record: Record, stock: dict[str, float | None]) -> Record:
    benchmark = {field: record.get(field) for field in INDUSTRY_BENCHMARK_FIELDS}
    for metric, stock_field in (("pe", "pe_ttm"), ("pb", "pb")):
        stock_value, industry_value = stock.get(stock_field), number(benchmark[metric])
        if stock_value is None or stock_value <= 0 or industry_value is None or industry_value <= 0:
            continue
        ratio = _rounded(stock_value / industry_value)
        premium_pct = _percent(stock_value - industry_value, industry_value)
        if ratio is not None and premium_pct is not None:
            benchmark[f"stock_{metric}_vs_industry_ratio"] = ratio
            benchmark[f"stock_{metric}_premium_pct"] = round(premium_pct, 2)
    return benchmark


def _valuation_percentile(current: float | None, samples: list[float]) -> Record:
    count = len(samples)
    if current is not None and current <= 0:
        return {"status": "non_positive_current", "sample_days": count}
    if current is None or count < MIN_VALUATION_SAMPLE_DAYS:
        return {"status": INSUFFICIENT_SAMPLE, "sample_days": count}
    return {
        "status": "ok",
        "sample_days": count,
        "percentile_pct": round(100 * sum(value <= current for value in samples) / count, 2),
        "min": _rounded(min(samples)),
        "median": _rounded(median(samples)),
        "max": _rounded(max(samples)),
    }


def market_benchmark_groups(records: list[Record]) -> dict[str, list[Record]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if record.get("record_type") == "benchmark_index" and isinstance(code := record.get("index_code"), str):
            groups[code].append(record)
    return groups


def enrich_market_context(
    request: ToolRequest, status: Status, records: list[Record]
) -> tuple[Record | None, list[str]]:
    """Summarize per-index returns and technicals over the full PIT window."""
    _, end = market_context_window(request)
    requested_end_date = end.isoformat()
    groups = market_benchmark_groups(records)
    conflicts: list[Record] = [
        {"index_code": code, "trade_date": day}
        for code, group in groups.items()
        for day, count in sorted(Counter(str(row["trade_date"]) for row in group).items())
        if count > 1
    ]
    summary: Record = {"requested_end_date": requested_end_date, "total_records": len(records)}
    if status == "conflict" or conflicts:
        summary.update(conflict_detected=True, conflicts=conflicts)
        pairs = ", ".join(f"{row['index_code']} on {row['trade_date']}" for row in conflicts)
        cause = f"duplicate benchmark records for {pairs}" if pairs else "a provider conflict"
        return summary, [f"get_market_context detected {cause}. Market context summaries were withheld."]
    if status != "ok" or not records:
        return None, []

    benchmarks: list[Record] = []
    warnings: list[str] = []
    for code, group in groups.items():
        group.sort(key=lambda row: str(row["trade_date"]))
        earliest, latest = group[0], group[-1]
        latest_date = str(latest["trade_date"])
        date_aligned = latest_date == requested_end_date
        if not date_aligned:
            warnings.append(
                f"get_market_context {code} requested end date {requested_end_date} differs from "
                f"actual latest trade date {latest_date}."
            )
        closes = [number(row.get("close")) for row in group]
        latest_close = closes[-1]
        prev_close = closes[-2] if len(closes) >= 2 else None
        period_change = _change(latest_close, closes[0]) if len(closes) >= 2 else None
        ma20 = _moving_average([close for close in closes if close is not None], latest_close, 20)
        benchmarks.append({
            "index_code": code, "index_name": latest.get("index_name"), "total_records": len(group),
            "actual_latest_trade_date": latest_date, "date_aligned": date_aligned,
            "window_start_date": earliest["trade_date"], "window_end_date": latest_date,
            "latest_close": latest_close, "prev_close": prev_close,
            "daily_change_pct": _rounded(_percent(_change(latest_close, prev_close), prev_close)),
            "period_change_pct": _rounded(_percent(period_change, closes[0])),
            "period_high": max(_prices_with_close_fallback(group, closes, "high"), default=None),
            "period_low": min(_prices_with_close_fallback(group, closes, "low"), default=None),
            "ma20": {field: ma20[field] for field in ("value", "price_vs_ma", "direction")},
        })
    summary["benchmarks"] = benchmarks
    sectors = [record for record in records if record.get("record_type") == "sector_context"]
    if sectors:
        summary["sector_context"] = sectors
    return summary, warnings


def _prices_with_close_fallback(
    records: list[Record], closes: list[float | None], field: str
) -> Iterator[float]:
    for record, close in zip(records, closes, strict=True):
        price = number(record.get(field))
        if price is not None:
            yield price
        elif close is not None:
            yield close


def _change(current: float | None, prior: float | None) -> float | None:
    return current - prior if current is not None and prior is not None else None


def _percent(change: float | None, base: float | None) -> float | None:
    if change is None or base is None or base == 0:
        return None
    result = change / base * 100
    return result if isfinite(result) else None


def _rounded(value: float | None) -> float | None:
    return round(value, 4) if value is not None and isfinite(value) else None


def _moving_average(closes: list[float], latest_close: float | None, period: int) -> Record:
    result: Record = {
        "value": None,
        "price_vs_ma": INSUFFICIENT_SAMPLE,
        "slope_abs": None,
        "slope_pct_per_day": None,
        "direction": INSUFFICIENT_SAMPLE,
        "turning_signal": INSUFFICIENT_SAMPLE,
    }
    count = len(closes)
    if count < period:
        return result

    points = [mean(closes[end - period:end]) for end in range(max(period, count - 4), count + 1)]
    value = points[-1]
    result["value"] = _rounded(value)
    if latest_close is not None:
        result["price_vs_ma"] = "above" if latest_close > value else "below" if latest_close < value else "equal"
    if len(points) >= 2:
        slope = _slope(points)
        slope_pct = _percent(slope, latest_close)
        result["slope_abs"] = _rounded(slope)
        result["slope_pct_per_day"] = _rounded(slope_pct)
        if slope_pct is not None:
            result["direction"] = (
                "rising" if slope_pct > SLOPE_THRESHOLD else "falling" if slope_pct < -SLOPE_THRESHOLD else "flat"
            )
    if len(points) >= 3:
        result["turning_signal"] = _turning_signal(points)
    return result


def _slope(points: list[float]) -> float:
    # The OLS slope uses centered trading-session indices. Pair opposite weights so constant values cancel.
    midpoint = (len(points) - 1) / 2
    denominator = sum((index - midpoint) ** 2 for index in range(len(points)))
    weights = [(midpoint - index) / denominator for index in range(len(points) // 2)]
    return sum(weight * points[-1 - index] - weight * points[index] for index, weight in enumerate(weights))


def _turning_signal(points: list[float]) -> str:
    latest_delta = points[-1] - points[-2]
    previous_delta = points[-2] - points[-3]
    if latest_delta > 0:
        return "continuing_up" if previous_delta > 0 else "turning_up"
    if latest_delta < 0:
        return "continuing_down" if previous_delta < 0 else "turning_down"
    return "short_term_flat"


def _ema(values: list[float], period: int) -> Iterator[float]:
    # Seed with the first full period's SMA, then use the standard EMA weight.
    value = mean(values[:period])
    weight = 2 / (period + 1)
    yield value
    for sample in values[period:]:
        value += weight * sample - weight * value
        yield value


def _macd(closes: list[float]) -> Record:
    fast_period, slow_period, signal_period = 12, 26, 9
    # Require two full DEA points to classify today's crossover against yesterday's.
    if len(closes) < slow_period + signal_period:
        return {"dif": None, "dea": None, "hist": None, "signal": INSUFFICIENT_SAMPLE}

    fast = islice(_ema(closes, fast_period), slow_period - fast_period, None)
    slow = _ema(closes, slow_period)
    dif_values = [short - long for short, long in zip(fast, slow, strict=True)]
    dea_values = list(_ema(dif_values, signal_period))
    dif, dea = dif_values[-1], dea_values[-1]
    spread = dif - dea
    previous_spread = dif_values[-2] - dea_values[-2]
    signal = "neutral"
    if spread > 0:
        signal = "golden_cross" if previous_spread <= 0 else "bullish"
    elif spread < 0:
        signal = "death_cross" if previous_spread >= 0 else "bearish"
    # A-share convention doubles the spread for the histogram.
    return {"dif": _rounded(dif), "dea": _rounded(dea), "hist": _rounded(2 * spread), "signal": signal}


def _rsi14(closes: list[float]) -> Record:
    period = 14
    if len(closes) <= period:
        return {"value": None, "status": INSUFFICIENT_SAMPLE}

    changes = [current - previous for previous, current in pairwise(closes)]
    if any(not isfinite(change) for change in changes):
        # RSI is scale invariant. Halving prices keeps extreme deltas finite.
        changes = [current / 2 - previous / 2 for previous, current in pairwise(closes)]
    initial = changes[:period]
    avg_gain = mean(max(change, 0) for change in initial)
    avg_loss = mean(max(-change, 0) for change in initial)
    for change in changes[period:]:
        avg_gain += (max(change, 0) - avg_gain) / period
        avg_loss += (max(-change, 0) - avg_loss) / period

    if avg_loss == 0:
        value = 100.0 if avg_gain > 0 else 50.0
    else:
        value = 100 - 100 / (1 + avg_gain / avg_loss)
    status = "overbought" if value > 70 else "oversold" if value < 30 else "neutral"
    return {"value": round(value, 2), "status": status}


def _boll20(closes: list[float]) -> Record:
    if len(closes) < 20:
        return {
            "upper": None, "mid": None, "lower": None, "bandwidth_pct": None,
            "price_position": INSUFFICIENT_SAMPLE,
        }

    window = closes[-20:]
    mid = mean(window)
    half_width = 2 * pstdev(window)
    upper, lower = mid + half_width, mid - half_width
    close = window[-1]
    if close > upper:
        position = "above_upper"
    elif close < lower:
        position = "below_lower"
    elif close > mid:
        position = "upper_half"
    elif close < mid:
        position = "lower_half"
    else:
        position = "at_mid"
    return {
        "upper": _rounded(upper), "mid": _rounded(mid), "lower": _rounded(lower),
        "bandwidth_pct": _rounded(_percent(upper - lower, mid)), "price_position": position,
    }


def _volume_summary(records: list[Record]) -> Record:
    volumes = [volume for record in records if (volume := number(record.get("volume"))) is not None and volume > 0]
    latest = volumes[-1] if volumes else None
    ma5 = mean(volumes[-5:]) if len(volumes) >= 5 else None
    ma20 = mean(volumes[-20:]) if len(volumes) >= 20 else None
    return {
        "latest_volume": latest,
        "ma5_volume": ma5,
        "ma20_volume": ma20,
        "vol_ratio_vs_ma20": _rounded(latest / ma20) if latest is not None and ma20 is not None else None,
        "vol_ratio_5_vs_20": _rounded(ma5 / ma20) if ma5 is not None and ma20 is not None else None,
    }


FINANCIAL_RANGES = (
    ("revenue", ("TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "营业总收入", "营业收入", "revenue"),
     0, None, "revenue_negative"),
    ("roe", ("ROE", "ROEJQ", "ROE_WAA", "净资产收益率", "加权净资产收益率", "roe"),
     -200, 200, "roe_out_of_range"),
    ("roa", ("ROA", "总资产收益率", "总资产净利率", "roa"), -100, 100, "roa_out_of_range"),
    ("gross_margin", ("GROSS_PROFIT_MARGIN", "GROSSPROFIT_MARGIN", "XSMLL", "销售毛利率", "毛利率", "gross_margin"),
     -100, 100, "gross_margin_out_of_range"),
    ("net_margin", ("NET_PROFIT_MARGIN", "XSJLL", "销售净利率", "净利率", "net_margin"),
     -500, 100, "net_margin_out_of_range"),
    ("debt_ratio", ("DEBT_ASSET_RATIO", "ZCFZL", "资产负债率", "debt_ratio"), 0, 200, "debt_ratio_out_of_range"),
)
PROFIT_FIELDS = (
    "PARENT_NETPROFIT", "NETPROFIT", "归属于母公司所有者的净利润", "归母净利润", "净利润", "net_profit",
    "DEDUCT_PARENT_NETPROFIT", "扣除非经常性损益后的净利润", "扣非归母净利润", "扣非净利润", "deducted_net_profit",
)
ESTIMATE_MARKERS = re.compile(
    r"业绩预告|业绩快报|估算|预测|预告|快报|(?<![a-z])(?:estimated|estimate|forecast|preliminary)(?![a-z])",
    re.IGNORECASE | re.ASCII,
)
ESTIMATE_METADATA_FIELDS = {
    "quality_flags", "symbol", "secucode", "ticker", "code", "date", "time", "report_period", "报告期",
}
ESTIMATE_METADATA_SUFFIXES = ("_date", "_time", "_at", "_code", "_id", "日期", "时间", "代码")

FINANCIAL_WIDE_RECORD_THRESHOLD = 35
DEFAULT_FINANCIAL_STATEMENT_LIMIT = 4
DEFAULT_FINANCIAL_SINGLE_TABLE_LIMIT = 8

FINANCIAL_PROXY_METADATA = {"period_type", "UPDATE_DATE", "update_status", "values_withheld", "quality_flags"}
FINANCIAL_DISPLAY_METADATA = {
    *WITHHELD_FINANCIAL_FIELDS,
    "SECUCODE", "SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORT_TYPE", "REPORT_DATE_NAME",
    "CURRENCY", "UNIT", "AMOUNT_UNIT", "REPORT_SCOPE", "CONSOLIDATION_SCOPE",
    "currency", "unit", "report_scope", "consolidation_scope", "source",
    "证券代码", "股票代码", "报表类型", "报表", "报告期", "报告日期", "报告口径", "期间口径",
    "统计口径", "币种", "单位", "公告日期", "披露日期", "公告时间", "披露时间", "更新日期", "更新日期时间", "更新时间",
    "quality_flags", "anomalies", "is_loss_making", "is_estimated", "estimate_signals",
}
FINANCIAL_CORE_FIELDS = {
    *PROFIT_FIELDS,
    *(field for _, fields, *_ in FINANCIAL_RANGES for field in fields),
    # Income statement
    "TOTAL_OPERATE_COST", "OPERATE_COST", "SALE_EXPENSE", "MANAGE_EXPENSE", "RESEARCH_EXPENSE", "FINANCE_EXPENSE",
    "GROSS_PROFIT", "OPERATE_PROFIT", "TOTAL_PROFIT", "BASIC_EPS", "DILUTED_EPS", "DEDUCT_BASIC_EPS", "EPS",
    "营业总成本", "营业成本", "销售费用", "管理费用", "研发费用", "财务费用",
    "毛利润", "营业利润", "利润总额", "基本每股收益", "稀释每股收益", "每股收益",
    # Balance sheet
    "TOTAL_ASSETS", "MONETARYFUNDS",
    "ACCOUNTS_RECE", "NOTE_RECE", "NOTE_ACCOUNTS_RECE", "INVENTORY", "PREPAYMENT",
    "CONTRACT_LIAB", "ADVANCE_RECEIVABLES",
    "SHORT_LOAN", "LONG_LOAN", "BOND_PAYABLE", "SHORT_BOND_PAYABLE", "SHORT_FIN_PAYABLE", "LEASE_LIAB",
    "BORROW_FUND", "LOAN_PBC", "NONCURRENT_LIAB_1YEAR", "TOTAL_LIABILITIES",
    "TOTAL_EQUITY", "TOTAL_PARENT_EQUITY", "DIVIDEND_PAYABLE",
    "资产总计", "总资产", "货币资金", "应收账款", "应收票据",
    "存货", "预付款项", "合同负债", "预收款项", "短期借款", "长期借款", "应付债券",
    "有息负债", "租赁负债", "一年内到期的非流动负债", "负债合计", "总负债", "净资产",
    "所有者权益合计", "归属于母公司股东权益合计",
    # Cash flow statement
    "NETCASH_OPERATE", "NETCASH_INVEST", "NETCASH_FINANCE", "SALES_SERVICES", "CONSTRUCT_LONG_ASSET",
    "ASSIGN_DIVIDEND_PORFIT", "CASH_DIVIDEND", "PAY_CASH_DIVIDEND",
    "经营活动产生的现金流量净额", "投资活动产生的现金流量净额", "筹资活动产生的现金流量净额",
    "销售商品、提供劳务收到的现金", "购建固定资产、无形资产和其他长期资产支付的现金",
    "资本开支", "分配股利、利润或偿付利息支付的现金", "现金分红",
    # Bank, insurance, and securities income and balance sheet items
    "INTEREST_NI", "INTEREST_INCOME", "INTEREST_EXPENSE", "FEE_COMMISSION_NI", "FEE_COMMISSION_INCOME",
    "INVEST_INCOME", "FAIRVALUE_CHANGE_INCOME", "CREDIT_IMPAIRMENT_INCOME", "ASSET_IMPAIRMENT_INCOME",
    "LOAN_ADVANCE", "ACCEPT_DEPOSIT", "CASH_DEPOSIT_PBC", "CENTRAL_BANK_FUNDS",
    "FIN_INVEST", "CREDITOR_INVEST", "OTHER_CREDITOR_INVEST", "EARNED_PREMIUM", "PREMIUM_INCOME",
    "利息净收入", "净利息收入", "利息收入", "利息支出", "手续费及佣金净收入", "手续费及佣金收入",
    "投资收益", "公允价值变动收益", "公允价值变动损益", "信用减值损失", "资产减值损失",
    "发放贷款和垫款", "吸收存款", "现金及存放中央银行款项", "存放中央银行款项", "向中央银行借款",
    "金融投资", "债权投资", "其他债权投资", "已赚保费", "保费收入", "保险业务收入",
    # Financial-sector capital and operating ratios
    "NET_CAPITAL", "NIM", "NPL_RATIO", "CAPITAL_ADEQUACY_RATIO", "CORE_TIER1_CAR", "PROVISION_COVERAGE_RATIO",
    "净资本", "净息差", "不良贷款率", "资本充足率", "核心一级资本充足率", "拨备覆盖率",
}


def compact_financials(records: list[Record]) -> tuple[list[Record], list[str]]:
    compacted = [_compact_financial_record(record) for record in records]
    if any(len(before) != len(after) for before, after in zip(records, compacted, strict=True)):
        return compacted, [
            "get_financials omitted empty fields and, in wide records, non-core financial items. "
            "The trace's raw_response retains the complete upstream payload."
        ]
    return compacted, []


def _compact_financial_record(record: Record) -> Record:
    if record.get("values_withheld") is True:
        return record
    nonempty = {
        field: value for field, value in record.items()
        if field in FINANCIAL_DISPLAY_METADATA or (value is not None and value != "")
    }
    if len(nonempty.keys() - FINANCIAL_PROXY_METADATA) <= FINANCIAL_WIDE_RECORD_THRESHOLD:
        return nonempty

    protected = set(FINANCIAL_DISPLAY_METADATA)
    flags = record.get("quality_flags")
    if isinstance(flags, dict):
        for check in ("anomalies", "estimate_signals"):
            matches = flags.get(check)
            if isinstance(matches, list):
                protected.update(
                    field for match in matches if isinstance(match, dict)
                    and isinstance(field := match.get("field"), str)
                )
    return {
        field: value for field, value in nonempty.items()
        if field in protected or field.removesuffix("_YOY") in FINANCIAL_CORE_FIELDS
    }


def _financials_by_statement(records: list[Record]) -> dict[str, list[Record]]:
    by_statement: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_statement[_financial_text(record, "statement", "报表类型", "报表")].append(record)
    return by_statement


def rank_recent_financials(records: list[Record], *, balance_statements: bool = True) -> list[Record]:
    """Rank newest reports first, taking one from each statement per round when balanced."""
    if not balance_statements:
        return sorted(records, key=_report_day, reverse=True)

    groups = [
        sorted(group, key=_report_day, reverse=True)
        for group in _financials_by_statement(records).values()
    ]
    return [
        record
        for round_records in zip_longest(*groups)
        for record in sorted(
            (record for record in round_records if record is not None), key=_report_day, reverse=True
        )
    ]


def recent_financials(request: ToolRequest, records: list[Record]) -> tuple[list[Record], list[str]]:
    by_statement = _financials_by_statement(records)
    if request.statement == "all" or len(by_statement.keys() - {""}) > 1:
        limit = DEFAULT_FINANCIAL_STATEMENT_LIMIT
        groups = by_statement.values()
        scope = "per statement"
    else:
        limit = DEFAULT_FINANCIAL_SINGLE_TABLE_LIMIT
        groups = [records]
        scope = "for the table"
    selected = [
        record for group in groups for record in sorted(group, key=_report_day, reverse=True)[:limit]
    ]
    if len(selected) < len(records):
        return selected, [
            f"get_financials displays the latest {limit} reports {scope} by default. "
            "The summary uses the full filtered window. "
            "Specify start_date/end_date or an explicit limit for earlier history."
        ]
    return selected, []


def _report_day(record: Record) -> date:
    for field in ("REPORT_DATE", "report_date"):
        try:
            value = parse_market_time(record.get(field))
        except ValueError:
            continue
        return value.date() if isinstance(value, datetime) else value
    return date.min


def enrich_financials(
    request: ToolRequest, status: Status, records: list[Record]
) -> tuple[list[Record], Record | None, list[str]]:
    """Flag individual values and count all records visible at the cutoff."""
    if status not in ("ok", "conflict") or not records:
        return records, None, []

    enriched: list[Record] = []
    warnings: list[str] = []
    report_dates: set[str] = set()
    statements: dict[str, None] = {}
    period_type_counts = {"single_quarter": 0, "cumulative": 0, "unknown": 0}
    withheld_count = anomaly_record_count = anomaly_count = estimated_record_count = loss_making_record_count = 0

    for index, original in enumerate(records):
        withheld = original.get("values_withheld") is True
        record = withheld_financial_metadata(original) if withheld else dict(original)
        dates = [day for field in ("REPORT_DATE", "report_date") if (day := _financial_text(record, field))]
        report_dates.update(dates)
        statement = _financial_text(record, "statement", "报表类型", "报表")
        if statement:
            statements.setdefault(statement, None)
        period_type = record.get("period_type")
        period_type_counts[period_type if period_type in ("single_quarter", "cumulative") else "unknown"] += 1

        quality_flags: Record = {
            "skipped": withheld, "is_loss_making": False, "is_estimated": False,
            "estimate_signals": [], "anomalies": [],
        }
        if withheld:
            withheld_count += 1
            quality_flags["reason"] = "values_withheld"
        else:
            label = f"get_financials {request.symbol} record[{index}]"
            if dates:
                label += f" (report date {dates[0]})"
            anomalies = _financial_anomalies(record)
            for anomaly in anomalies:
                warnings.append(
                    f"{label}: {anomaly['field']}={anomaly['value']!r} triggered {anomaly['rule']}. "
                    "Original value retained."
                )
            estimate_signals = _estimate_signals(record)
            if estimate_signals:
                signals = ", ".join(f"{signal['field']}={signal['marker']}" for signal in estimate_signals)
                warnings.append(f"{label}: estimated or preliminary financial data ({signals}).")
            is_loss_making = any(
                (profit := number(record.get(field))) is not None and profit <= 0 for field in PROFIT_FIELDS
            )
            quality_flags.update(
                anomalies=anomalies, estimate_signals=estimate_signals,
                is_estimated=bool(estimate_signals), is_loss_making=is_loss_making,
            )
            anomaly_record_count += bool(anomalies)
            anomaly_count += len(anomalies)
            estimated_record_count += bool(estimate_signals)
            loss_making_record_count += is_loss_making
        record["quality_flags"] = quality_flags
        enriched.append(record)

    summary: Record = {
        "total_records": len(records),
        "returned_records": len(enriched),
        "conflict_detected": status == "conflict",
        "report_dates": sorted(report_dates, reverse=True),
        "statements": list(statements),
        "period_type_counts": period_type_counts,
        "withheld_count": withheld_count,
        "anomaly_record_count": anomaly_record_count,
        "anomaly_count": anomaly_count,
        "estimated_record_count": estimated_record_count,
        "loss_making_record_count": loss_making_record_count,
    }
    return enriched, summary, warnings


def _financial_text(record: Record, *fields: str) -> str:
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and (text := value.strip()):
            return text
    return ""


def _financial_anomalies(record: Record) -> list[Record]:
    anomalies: list[Record] = []
    for metric, fields, minimum, maximum, rule in FINANCIAL_RANGES:
        for field in fields:
            raw = record.get(field)
            value = raw
            if metric != "revenue" and isinstance(value, str):
                value = value.strip()
                if value.endswith(("%", "％")):
                    value = value[:-1]
            parsed = number(value)
            if parsed is not None and (parsed < minimum or (maximum is not None and parsed > maximum)):
                anomalies.append({"metric": metric, "field": field, "value": raw, "rule": rule})
    return anomalies


def _estimate_signals(record: Record) -> list[Record]:
    signals: list[Record] = []
    if record.get("is_estimated") is True:
        signals.append({"field": "is_estimated", "marker": True})
    for field, value in record.items():
        name = field.casefold()
        if not isinstance(value, str) or name in ESTIMATE_METADATA_FIELDS or name.endswith(ESTIMATE_METADATA_SUFFIXES):
            continue
        markers = dict.fromkeys(match.group().lower() for match in ESTIMATE_MARKERS.finditer(value))
        signals.extend({"field": field, "marker": marker} for marker in markers)
    return signals
