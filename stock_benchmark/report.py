"""Generate Markdown and HTML evaluation reports from judgments or Inspect AI logs."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING
from zipfile import BadZipFile

from benchmark_paths import ensure_agent_on_path

ensure_agent_on_path()

from eval_judge.llm_judge import _add_usage
from eval_judge.loader import FOUR_TOOLS, SIX_TOOLS, STATEMENTS, Record, _name as _tool_name, load_results_jsonl

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog, EvalSample, EvalSpec

    from eval_judge import SessionTrace


SUITE_TASK_NAMES = ("stock_mt_fetch", "stock_accuracy", "stock_mt_state", "stock_mt_compliance")
_SUITE_TITLES = dict(zip((*SUITE_TASK_NAMES, "stock_benchmark"), (
    "多轮信息获取", "数据准确性", "多轮状态保持", "多轮合规性", "股票研报评测基线",
), strict=True))
_AGENT_TOKEN_KEYS = ("input", "cacheRead", "cacheWrite", "output", "reasoning", "totalTokens")


_MANDATORY_ITEMS = {
    "dates_and_weekdays": ("日期与星期", "核对研究截止日和最新交易日，说明两者为何可能不同。"),
    "price_qfq": ("前复权行情", "核对按分红、拆股等调整后的收盘价，以及单日和整个研究期间的涨跌。"),
    "technicals": ("技术指标", "核对均线（MA）、MACD、RSI、布林带及量能。"),
    "financial_period_and_disclosure": ("财报期间与披露时间", "核对财报期间、公布和修订日期，以及数字是累计值还是单季值。"),
    "revenue_and_profit": ("营收与利润", "核对收入和净利润采用的统计范围、累计金额及较上年同期的变化。"),
    "single_quarter": ("单季业绩", "核对最近一季的收入、利润和同比变化，说明如何用两期累计值相减。"),
    "cash_flow": ("经营现金流", "核对经营活动带来的现金净额、同比变化及其与净利润的关系。"),
    "capital_structure": ("资产与负债", "核对总资产、总负债和资产负债率，并结合行业情况解释。"),
    "ttm_profit": ("TTM 归母净利润", "核对 TTM 归母净利润及其累计口径。"),
    "announcements_and_news": ("公告与新闻", "核对重要公告和新闻的日期、来源，以及消息来自公司还是媒体。"),
    "financial_industry_metrics": ("金融行业指标", "按金融子行业核对 ROE、净息差、不良率等适用指标。"),
    "operating_margins": ("毛利率与净利率", "核对毛利率、净利率以及如何计算这两个比例。"),
    "dual_benchmark_alpha": ("相对两项指数的涨跌表现", "用同一段交易日期对比股票与沪深300、上市板块指数的涨跌幅。"),
    "valuation_snapshot": ("估值快照", "核对估值日期、市值、PE-TTM 与 PB。"),
    "valuation_percentiles": ("历史估值分位", "说明 PE-TTM 与 PB 的 1/3/5 年分位及样本是否充足。"),
    "industry_valuation_benchmark": ("行业估值对比", "有数据时，说明股票估值比所在行业的参考水平高或低多少。"),
}

_CORE_TITLE = "核心必答项核验"
_NUMBERS_TITLE = "全文数字陈述核验"
_SHARD_TITLE = "AI裁判并发审阅明细"
_SCORING_NOTE = (
    "综合总分默认按数据准确性（65%）和取数规范性（35%）加权计算。"
    "防未来数据穿越要求只用研究截止日当天或之前可获得的数据，违反这一条会让综合总分直接归零。"
    "零实质错误门槛要求全文没有数值、单位或归属错误，也没有无依据编造的内容。"
)

_IDENTITY_HEADERS = ("评测批次", "股票代码", "运行编号")
_ENGINES = {"python": "程序自动执行", "pi": "命令行助手执行"}
_TOOL_MODES = {"6tools": "6工具完整版", "4tools": "4工具基础版"}
_JUDGE_STATUSES = {"ok": "正常完成", "error": "评审异常"}
_MANDATORY_STATUSES = {"PASS": "通过", "FAIL": "错误", "MISSING": "未覆盖", "NA": "不适用", "MISSING_VERDICT": "裁判漏审"}
_NUMERIC_VERDICTS = {"OK": "准确", "ERROR": "有误", "MISSING_VERDICT": "裁判漏审", "MISSING": "裁判漏审"}
_ERROR_LABELS = {
    "VALUE_OR_UNIT_ERROR": "数值或单位错误", "MISATTRIBUTION": "口径或归属错误",
    "UNSUPPORTED_HALLUCINATION": "无依据编造",
}
_RULE_CHECKS = {
    "WEEKDAY_MISMATCH": "星期核验错误", "TRADE_DATE_AFTER_AS_OF": "交易日晚于截止日",
    "DATE_ORDER_MISMATCH": "日期先后逻辑错误", "ARITHMETIC_ERROR": "算式计算错误",
    "STALE_DATA_WINDOW": "行情数据窗口过旧",
}
_TOOL_NAMES = {
    "get_prices": "行情数据", "get_financials": "财务三表", "get_valuation": "估值指标",
    "get_market_context": "大盘与行业对照", "get_announcements": "公司公告", "get_news": "新闻资讯",
    "calculate": "精确计算器", "get_corporate_actions": "分红回购与公司行动",
    "get_shareholders": "股东结构与增减持", "get_trading_sentiment": "交易异动与市场情绪",
    "get_macro_industry": "宏观与行业量价",
}
_TOOL_STATUSES = {
    "ok": "成功", "empty": "无数据", "error": "失败", "timeout": "超时", "unavailable": "服务不可用", "conflict": "口径冲突",
}
_SUITE_STATUS_NAMES = {**_TOOL_STATUSES, "unknown": "未记录"}
_CALL_CLASSIFICATIONS = {
    "INITIAL": "首次查询", "JUSTIFIED_FOLLOWUP": "有效补充查询", "PURE_REDUNDANT": "重复无效查询",
    "SELF_INFLICTED_REWORK": "参数错误返工", "RETRY_LOOP": "反复重试失败",
}
_INEFFICIENT_CALLS = {"PURE_REDUNDANT", "SELF_INFLICTED_REWORK", "RETRY_LOOP"}
_UTILIZATION = {
    "USED": "已写入研报", "RESULT_IGNORED": "查完未使用", "NOISE_FILTERED": "无关信息已过滤", "PENDING": "待判定",
}
_FLAGS = {
    "SYMBOL_MISSING_OR_MISMATCH": "股票代码缺失或不一致",
    "AS_OF_MISSING_INVALID_OR_AFTER_CASE": "截止日缺失或晚于研究日（穿越未来）",
    "INVALID_DATE_RANGE": "日期区间格式错误", "START_AFTER_END": "开始日期晚于结束日期",
    "RANGE_AFTER_AS_OF": "查询区间晚于截止日", "RECORD_AFTER_AS_OF": "返回记录晚于截止日",
    "PRICE_ADJUST_NOT_QFQ": "行情未使用前复权",
    "AS_OF_BEFORE_CASE": "截止日早于研究日（数据偏旧）", "TOOL_MISUSE": "工具误用或含非法参数",
    "SCHEMA_ERROR": "参数格式错误",
}
_RECORD_MISMATCH = {
    "trace_only": "只有取数记录", "missing_proxy_trace": "缺少取数记录", "missing_proxy_response": "缺少工具返回结果",
    "mismatch": "查询与返回记录不一致", "missing_model_content": "缺少写作时可见的结果",
    "model_content_differs": "写作时可见的结果与工具记录不一致",
}
_STATEMENT_NAMES = {"income": "利润表", "cashflow": "现金流量表", "balance": "资产负债表"}
_SHARD_NAMES = {
    "market": "行情与估值", "market:prices_context": "行情与大盘", "market:valuation": "估值指标",
    "financials": "财务三表", "financials:income": "财务-利润表", "financials:cashflow": "财务-现金流",
    "financials:balance": "财务-资产负债表", "financials:income_cashflow": "财务-利润与现金流",
    "publications": "公告与新闻", "publications:announcements": "公司公告", "publications:news": "新闻资讯",
    "contradictions": "全文一致性检查",
}
_BATCH_NAMES = {"stock_replay": "历史研报复评", "stock_benchmark": "股票研报评测"}

_REPORT_TERMS = {
    **_TOOL_MODES, **_TOOL_NAMES, **_TOOL_STATUSES, **_MANDATORY_STATUSES, **_NUMERIC_VERDICTS,
    **_ERROR_LABELS, **_RULE_CHECKS, **_CALL_CLASSIFICATIONS, **_UTILIZATION, **_FLAGS, **_RECORD_MISMATCH,
    **_BATCH_NAMES, **{key: name for key, (name, _) in _MANDATORY_ITEMS.items()},
    "Track A": _CORE_TITLE, "track_a": _CORE_TITLE, "Track B": _NUMBERS_TITLE, "track_b": _NUMBERS_TITLE,
    "PIT": "防未来数据穿越", "硬错门槛": "零实质错误门槛", "label": "评测批次", "symbol": "股票代码",
    "run_id": "运行编号", "as_of": "研究截止日", "engine": "执行方式", "tool_mode": "工具配置",
    "judge_status": "评审状态", "call_idx": "查询序号", "tool_name": "查询工具",
}
_EVIDENCE_TERMS = {
    **_REPORT_TERMS,
    **_STATEMENT_NAMES,
    "as_of_weekday": "研究截止日星期", "actual_latest_trade_weekday": "最新交易日星期",
    "actual_latest_trade_date": "实际最新交易日", "date_aligned": "日期一致", "start_date": "开始日期",
    "end_date": "结束日期", "requested_end_date": "查询结束日期", "latest_close": "最新收盘价",
    "prev_close": "前一交易日收盘价", "daily_change": "单日涨跌", "daily_change_pct": "单日涨跌幅",
    "period_change_pct": "区间涨跌幅", "period_high": "区间最高价", "period_low": "区间最低价",
    "report_date": "财报报告期末", "notice_date": "披露日期", "update_date": "修订日期",
    "report_type": "财报类型", "period_type": "统计期间类型", "operate_income": "营业收入",
    "total_operate_income": "营业总收入", "parent_netprofit": "归母净利润", "deduct_parent": "扣非归母净利润",
    "deduct_parent_netprofit": "扣非归母净利润", "netcash_operate": "经营活动现金净额",
    "total_assets": "总资产", "total_liabilities": "总负债", "total_parent_equity": "归母股东权益",
    "debt_to_assets": "资产负债率", "debt_to_assets_pct": "资产负债率", "cash_to_profit_ratio": "经营现金净额与净利润之比",
    "ttm_parent_netprofit_yi": "TTM 归母净利润（亿元）", "gross_margin_pct": "毛利率",
    "net_margin_pct": "净利率", "basic_eps": "基本每股收益", "total_invest_outflow": "投资活动现金流出总额",
    "accept_deposit": "吸收存款", "loan_advance": "发放贷款及垫款", "yoy_bounds": "同比变化范围",
    "industry_benchmark": "行业参考水平", "sector_context": "板块指数行情", "turning_down": "转为下行",
    "slope_pct": "变化斜率", "insufficient_sample": "历史数据不足", "vol_ratio_vs_ma20": "成交量与近二十日均量之比",
    "excess_pct_points": "超出指数的百分点", "total_market_cap": "总市值", "latest_market_cap": "最新市值",
    "pe_static": "静态 PE", "pe_ttm": "PE-TTM",
    "history_percentiles": "历史估值位置", "prices_gt": "核对用行情数据", "financials_gt": "核对用财报数据",
    "valuation_gt": "核对用估值数据", "derived_gt": "根据财报计算的数值", "period_metrics": "分期财务指标",
    "visible_publications": "查到的公告与新闻", "mandatory_item": "必答项", "qfq": "前复权", "true": "是", "false": "否",
    "prices": "行情数据", "tool": "工具", "open": "开盘价", "close": "收盘价", "high": "最高价", "low": "最低价",
    "volume": "成交量", "cumulative": "累计值", "yoy": "同比", "netprofit": "净利润", "deduct": "扣除非经常性损益",
    "null": "无数据", "rising": "上升", "falling": "下降", "below": "低于", "derived": "计算结果", "ratio": "比值",
    "records": "数据记录", "mandatory": "必答项",
}
_REPORT_TERMS = {key.lower(): value for key, value in _REPORT_TERMS.items()}
_EVIDENCE_TERMS = {key.lower(): value for key, value in _EVIDENCE_TERMS.items()}
# Keep identifiers like stock codes and user-defined batch names while translating
# known report terms embedded in them. Evidence can also contain new field codes.
_IDENTITY_TERM = re.compile(r"(?<![a-z0-9_-])(?:track [ab]|[a-z_][a-z0-9_]*)(?![a-z0-9_-])", re.I)
_EVIDENCE_TERM = re.compile(r"(?<![a-z0-9_])(?:track [ab]|[a-z_][a-z0-9_]*)(?![a-z0-9_])|硬错门槛", re.I)


def load_judgments(paths: Iterable[str | Path]) -> list[Record]:
    """Read judgment records in input file and line order."""
    records = []
    for path in paths:
        path = Path(path).expanduser()
        if path.is_dir():
            raise IsADirectoryError(f"Expected a judgments JSONL file: {path}")
        records.extend(load_results_jsonl(path))
    return records


def _eval_paths(paths: Iterable[str | Path]) -> Iterator[Path]:
    for path in paths:
        path = Path(path).expanduser()
        if path.is_dir():
            files = sorted(file for file in path.rglob("*.eval") if file.is_file())
            if not files:
                raise ValueError(f"No .eval files found in {path}")
            yield from files
        elif path.suffix == ".eval":
            yield path
        else:
            raise ValueError(f"Expected an Inspect AI .eval file or directory: {path}")


def _missing_verdict_stats(record: Record) -> tuple[int | None, float | None]:
    data = record.get("data_usage") or {}
    parsed = record.get("llm_judge")
    count = record.get("judge_missing_verdict_count")
    if count is None:
        count = data.get("judge_missing_verdict_count")
    rate = record.get("judge_missing_verdict_rate")
    if rate is None:
        rate = data.get("judge_missing_verdict_rate")
    if parsed is None or (count is not None and rate is not None):
        return count, rate

    statuses = [
        row.get(key)
        for track, key in (("track_a", "status"), ("track_b", "verdict"), ("followup_checks", "verdict"))
        for row in parsed.get(track, [])
    ]
    if count is None:
        count = statuses.count("MISSING_VERDICT")
    if rate is None and statuses:
        rate = count / len(statuses)
    return count, rate


def _eval_record(sample: "EvalSample", spec: "EvalSpec", path: Path) -> Record:
    scores = sample.scores or {}
    score = scores.get("stock_benchmark_scorer")
    if score is None:
        score = next(
            (item for item in scores.values() if isinstance(item.value, dict) and "total_score" in item.value),
            None,
        )
    values = score.value if score is not None and isinstance(score.value, dict) else {}
    details = (score.metadata or {}) if score is not None else {}
    data = details.get("data_usage") or {}
    tools = details.get("tool_use") or {}
    rules = details.get("rule_checks") or {}
    parsed = details.get("llm_judge")
    shards = details.get("judge_shards") or []
    cost = details.get("judge_cost_usd")
    args = spec.task_args
    llm_enabled = details.get("llm_enabled")
    if llm_enabled is None and isinstance(args.get("no_llm"), bool):
        llm_enabled = not args["no_llm"]
    if llm_enabled is None and score is not None:
        llm_enabled = parsed is not None or cost != 0

    source = sample.store.get("run_result") or {}
    metadata = sample.metadata
    mode = tools.get("tool_mode") or metadata.get("tool_mode") or source.get("tool_mode")
    if not mode and args.get("tool_mode") in ("4tools", "6tools"):
        mode = args["tool_mode"]
    if not mode:
        # Older scorers recorded the tools without recording the selected mode.
        tool_names = {call.get("tool_name") for call in tools.get("call_diagnostics", [])}
        tool_names.update(tools.get("missing_tools") or [])
        if tool_names:
            mode = "6tools" if tool_names.intersection(SIX_TOOLS[4:]) else "4tools"
    pit = values.get("pit_compliant", tools.get("pit_compliant"))
    if "pit_compliant" not in tools and pit is not None:
        tools = {**tools, "pit_compliant": bool(pit)}

    weights = details.get("weights") or {}
    data_weight, tool_weight = args.get("data_weight"), args.get("tool_weight")
    if not weights and data_weight is not None and tool_weight is not None:
        weight_total = data_weight + tool_weight
        if weight_total:
            weights = {"data": data_weight / weight_total, "tool": tool_weight / weight_total}
    usage = details.get("judge_usage")
    if usage is None:
        usage = {}
        for shard in shards:
            _add_usage(usage, shard.get("usage") or {})

    error = details.get("error_message")
    if not error and sample.error is not None:
        error = sample.error.message
    if not error and score is not None:
        error = (score.explanation or "").partition("\nLLM 评审失败：")[2]
    failed = score is None or error or (llm_enabled and parsed is None and "judge_cost_usd" in details and cost is None)

    record = {
        "run_id": str(source.get("run_id") or metadata.get("run_id") or sample.id),
        "case_id": str(metadata.get("case_id") or source.get("case_id") or sample.id),
        "label": spec.task or path.stem,
        "symbol": metadata.get("symbol") or source.get("symbol") or "",
        "as_of": metadata.get("as_of") or source.get("as_of") or "",
        "engine": source.get("engine") or metadata.get("engine") or "",
        "tool_mode": mode,
        "judge_status": details.get("judge_status") or ("error" if failed else "ok"),
        "judge_model": details.get("judge_model") or (args.get("judge_model") if llm_enabled else None),
        "llm_enabled": llm_enabled,
        "total_score": values.get("total_score"),
        "pit_gate_failed": None if pit is None else not pit,
        "critical_gate_passed": values.get("critical_gate_passed"),
        "data_usage_score": values.get("data_usage_score", data.get("data_usage_score")),
        "tool_use_score": values.get("tool_use_score", tools.get("tool_use_score")),
        "weights": weights,
        "data_usage": data,
        "tool_use": tools,
        "rule_checks": rules,
        "llm_judge": parsed,
        "judge_usage": usage,
        "judge_cost_usd": cost,
        "judge_shards": shards,
        "efficiency_panel": details.get("efficiency_panel") or {},
    }
    for key in ("judge_missing_verdict_count", "judge_missing_verdict_rate"):
        if key in details:
            record[key] = details[key]
    record["judge_missing_verdict_count"], record["judge_missing_verdict_rate"] = _missing_verdict_stats(record)
    if error:
        record["error_message"] = error
    return record


def load_eval_logs(paths: Iterable[str | Path]) -> list[Record]:
    """Read Inspect samples in input order, sorting .eval files within each directory."""
    from inspect_ai.log import read_eval_log

    records = []
    for path in _eval_paths(paths):
        try:
            log = read_eval_log(path, resolve_attachments="core", exclude_fields={"messages", "events"})
        except (BadZipFile, ValueError) as exc:
            raise ValueError(f"Could not read Inspect AI log {path}: {exc}") from exc
        records.extend(_eval_record(sample, log.eval, path) for sample in log.samples or [])
    return records


def _read_suite_log(path: str | Path, *, header_only: bool = False) -> "EvalLog":
    from inspect_ai.log import read_eval_log

    try:
        return read_eval_log(path, header_only=header_only, resolve_attachments="core", exclude_fields={"events"})
    except (BadZipFile, ValueError) as exc:
        raise ValueError(f"Could not read Inspect AI log {path}: {exc}") from exc


def _suite_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    stamp = datetime.fromisoformat(value)
    return stamp.astimezone(timezone.utc) if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _suite_log_time(log: "EvalLog") -> datetime | None:
    return _suite_timestamp(log.stats.completed_at or log.stats.started_at or log.eval.created)


def _sample_trace(sample: "EvalSample", source: Record, log: "EvalLog") -> "SessionTrace | None":
    from eval_judge import load_session_trace

    path = sample.store.get("session_trace_path") or source.get("session_trace_path")
    if not path:
        return None
    path = Path(path).expanduser()
    candidates = [path]
    if not path.is_absolute():
        if results := sample.store.get("results_path") or sample.metadata.get("results_path"):
            candidates.insert(0, Path(results).parent / path)
        if log.location and "://" not in log.location:
            candidates.append(Path(log.location).parent / path)
    for candidate in candidates:
        try:
            return load_session_trace(candidate)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return None


_TOOL_STATUS_LINE = re.compile(r"^\s*(?:status\s*:\s*|工具状态：)(\w+)", re.I)


def _tool_result_status(content: str, status: str | None = None) -> str:
    if status is None:
        if match := _TOOL_STATUS_LINE.match(content):
            status = match[1].lower()
        elif content.lstrip().startswith("{"):
            try:
                result = json.loads(content)
            except ValueError:
                pass
            else:
                status = result.get("status")
    if isinstance(status, str):
        status = status.lower()
        return status if status in _SUITE_STATUS_NAMES else "unknown"
    return "ok" if content.strip() else "unknown"


def _message_tool_calls(sample: "EvalSample") -> Iterator[tuple[str, str]]:
    calls, results = {}, {}
    for message in sample.messages:
        if message.role == "assistant":
            for call in message.tool_calls or ():
                calls[call.id] = call.function
        elif message.role == "tool":
            key = message.tool_call_id or object()
            if message.error:
                status = "timeout" if message.error.type == "timeout" else "error"
            else:
                status = _tool_result_status(message.text, (message.metadata or {}).get("status"))
            results[key] = status
            calls.setdefault(key, message.function)
    for key, name in calls.items():
        yield _tool_name(name) or "unknown", results.get(key, "unknown")


def _cache_hit_rate(usage: Record) -> float | None:
    prompt_tokens = sum(usage.get(key, 0) for key in ("input", "cacheRead", "cacheWrite"))
    return usage.get("cacheRead", 0) / prompt_tokens if prompt_tokens else usage.get("cache_hit_rate")


def _judge_tokens(usage: Record) -> int | None:
    total = usage.get("total_tokens", usage.get("totalTokens"))
    if total is not None:
        return total
    if "prompt_tokens" in usage or "completion_tokens" in usage:
        return (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
    return None


def _suite_sample(sample: "EvalSample", log: "EvalLog", suite: str) -> Record:
    from inspect_eval import _finite_suite_score

    source = sample.store.get("run_result") or {}
    case = source.get("case") or {}
    trace = _sample_trace(sample, source, log)
    scores = sample.scores or {}
    score = scores.get(f"{suite}_scorer") or next(
        (score for score in scores.values() if isinstance(score.value, dict) and "total_score" in score.value), None
    )
    values = dict(score.value) if score is not None and isinstance(score.value, dict) else {}
    details = (score.metadata or {}) if score is not None else {}
    explanation = score.explanation if score is not None else None

    panel = details.get("efficiency_panel") or {}
    if trace is not None:
        panel = panel | trace.to_run_bundle().efficiency_panel
        calls = [
            (_tool_name(call.tool_name) or "unknown", _tool_result_status(call.model_content or "", call.status))
            for call in trace.all_calls()
        ]
    else:
        calls = list(_message_tool_calls(sample))
    recorded_usage = (panel.get("usage") or {}) | (source.get("usage") or {})
    panel = panel | {key: value for key, value in source.items() if value is not None}
    tools = Counter(name for name, _ in calls)
    statuses = Counter(status for _, status in calls)
    missing_calls = (panel.get("tool_call_count") or 0) - len(calls)
    if missing_calls > 0:
        tools["unknown"] += missing_calls
        statuses["unknown"] += missing_calls

    usage = {key: recorded_usage[key] for key in (*_AGENT_TOKEN_KEYS, "cache_hit_rate")
             if isinstance(recorded_usage.get(key), (int, float))}
    if "cache_hit_rate" in panel and panel["cache_hit_rate"] is not None:
        usage["cache_hit_rate"] = panel["cache_hit_rate"]
    cost = panel.get("cost_usd")
    if cost is None:
        cost = (recorded_usage.get("cost") or {}).get("total")
    turns = panel.get("turn_count")
    if turns is None and sample.messages:
        turns = sum(message.role == "user" for message in sample.messages)
    shards = details.get("judge_shards") or []
    judge_usage = details.get("judge_usage") or {}
    judge_tokens = _judge_tokens(judge_usage)
    if not judge_usage:
        for shard in shards:
            _add_usage(judge_usage, shard.get("usage") or {})
        shard_tokens = [count for shard in shards if (count := _judge_tokens(shard.get("usage") or {})) is not None]
        judge_tokens = sum(shard_tokens) if shard_tokens else None
    judge_cost = details.get("judge_cost_usd")
    if judge_cost is None:
        costs = [shard["cost_usd"] for shard in shards if shard.get("cost_usd") is not None]
        judge_cost = math.fsum(costs) if costs else None
    error = details.get("error_message") or (sample.error.message if sample.error else source.get("error_message"))
    metadata = case | sample.metadata
    symbols = metadata.get("symbols") or source.get("symbols")
    if not symbols:
        symbols = metadata.get("symbol") or source.get("symbol") or (trace.symbol if trace else None)
    return {
        **values,
        "case_id": str(metadata.get("case_id") or source.get("case_id") or (trace.case_id if trace else None)
                       or sample.id),
        "run_id": source.get("run_id") or metadata.get("run_id") or (trace.run_id if trace else None),
        "category": metadata.get("category") or source.get("category") or details.get("category"),
        "symbols": [symbols] if isinstance(symbols, str) else list(symbols or ()),
        "as_of": metadata.get("as_of") or source.get("as_of") or (trace.as_of if trace else None),
        "turn_count": turns, "duration_ms": panel.get("duration_ms"),
        "agent_usage": usage, "agent_cost_usd": cost,
        "tool_call_count": sum(tools.values()), "tool_counts": dict(tools), "tool_status_counts": dict(statuses),
        "scores": values, "sub_scores": {key: value for key, value in values.items() if key.startswith("sub_")},
        "total_score": _finite_suite_score(values.get("total_score")),
        "pit_compliant": _finite_suite_score(values.get("pit_compliant")),
        "compliance_passed": _finite_suite_score(values.get("compliance_passed")), "compacted": values.get("compacted"),
        "judge_status": details.get("judge_status") or ("error" if error else "ok" if score is not None else None),
        "error_message": error, "explanation": explanation,
        "judge_shards": shards, "judge_usage": judge_usage,
        "judge_total_tokens": judge_tokens, "judge_cost_usd": judge_cost,
    }


def _merge_case_telemetry(record: Record, candidates: Iterable[Record]) -> Record:
    # Replay usually contains a copy of the live session but older exports can omit some fields.
    others = [row for row in candidates if row is not record]
    run_id = record["run_id"] or next((row["run_id"] for row in others if row["run_id"]), None)
    matching = [row for row in others if row["run_id"] in (None, run_id)]
    merged = record.copy()
    for row in matching:
        for key in ("run_id", "category", "symbols", "as_of", "turn_count", "duration_ms", "agent_cost_usd"):
            if merged[key] is None or merged[key] == []:
                merged[key] = row[key]
        if (merged["tool_call_count"] == 0 or
                (not (set(merged["tool_counts"]) - {"unknown"}) and set(row["tool_counts"]) - {"unknown"})):
            for key in ("tool_call_count", "tool_counts", "tool_status_counts"):
                merged[key] = row[key]
    usage = {}
    for row in [*reversed(matching), record]:
        usage.update(row["agent_usage"])
    if "totalTokens" not in usage:
        token_parts = ("input", "cacheRead", "cacheWrite", "output")
        if any(key in usage for key in token_parts):
            usage["totalTokens"] = sum(usage.get(key, 0) for key in token_parts)
    merged["agent_usage"] = usage | {"cache_hit_rate": _cache_hit_rate(usage)}
    return merged


def _log_grader_usage(log: "EvalLog", records: Iterable[Record]) -> tuple[int, float]:
    shard_tokens = [row["judge_total_tokens"] for row in records if row["judge_total_tokens"] is not None]
    shard_costs = [row["judge_cost_usd"] for row in records if row["judge_cost_usd"] is not None]
    role = log.stats.role_usage.get("grader")
    models = log.stats.model_usage
    if log.eval.task_args.get("bridge_model") and not log.eval.task.endswith("_replay"):
        # The primary model can include Agent bridge traffic. Shared-model Grader
        # calls without role attribution are accounted for by the judge shards.
        models = {name: usage for name, usage in models.items() if name != log.eval.model}
    if role is not None:
        tokens, cost = role.total_tokens, role.total_cost
    else:
        tokens = sum(usage.total_tokens for usage in models.values())
        cost = sum(usage.total_cost or 0 for usage in models.values()) if any(
            usage.total_cost is not None for usage in models.values()
        ) else None
    if role is None and shard_tokens:
        tokens = sum(shard_tokens)
    if shard_costs and (role is None or cost is None):
        cost = math.fsum(shard_costs)
    return tokens, cost or 0.0


def _suite_telemetry(
    logs: Sequence["EvalLog"], records: Sequence[Record], grader_usage: Sequence[tuple[int, float]],
) -> Record:
    start = min((stamp for log in logs if (stamp := _suite_timestamp(log.stats.started_at))), default=None)
    end = max((stamp for log in logs if (stamp := _suite_timestamp(log.stats.completed_at))), default=None)
    durations = [row["duration_ms"] for row in records if row["duration_ms"] is not None]
    usage = Counter()
    tools = Counter()
    statuses = Counter(dict.fromkeys(_SUITE_STATUS_NAMES, 0))
    for row in records:
        usage.update({key: row["agent_usage"][key] for key in _AGENT_TOKEN_KEYS if key in row["agent_usage"]})
        tools.update(row["tool_counts"])
        statuses.update(row["tool_status_counts"])
    costs = [row["agent_cost_usd"] for row in records if row["agent_cost_usd"] is not None]
    return {
        "started_at": start.isoformat() if start else None, "completed_at": end.isoformat() if end else None,
        "wall_clock_ms": (end - start).total_seconds() * 1000 if start and end and end >= start else None,
        "mean_duration_ms": mean(durations) if durations else None,
        "median_duration_ms": median(durations) if durations else None,
        "max_duration_ms": max(durations, default=None),
        "agent_usage": dict(usage) | {"cache_hit_rate": _cache_hit_rate(usage)},
        "agent_cost_usd": math.fsum(costs) if costs else None,
        "tool_call_count": sum(tools.values()), "tool_counts": dict(tools), "tool_status_counts": dict(statuses),
        "judge_total_tokens": sum(tokens for tokens, _ in grader_usage),
        "judge_cost_usd": math.fsum(cost for _, cost in grader_usage),
    }


def load_suite_eval_logs(inputs: Sequence["Path | str | EvalLog"]) -> Record:
    """Read suite evaluations, merging case scores and retaining Agent session metrics."""
    from inspect_ai.log import EvalLog
    from inspect_ai.scorer import Score

    from inspect_eval import summarize_benchmark_suite

    by_suite = defaultdict(list)
    seen = set()
    for item in inputs:
        logs = (item,) if isinstance(item, EvalLog) else (_read_suite_log(path) for path in _eval_paths([item]))
        for log in logs:
            identity = log.location or log.eval.eval_id or id(log)
            if identity in seen:
                continue
            seen.add(identity)
            suite = log.eval.task.removesuffix("_replay")
            if suite not in _SUITE_TITLES:
                raise ValueError(f"Unknown benchmark suite task: {log.eval.task}")
            if log.samples is None and log.location:
                try:
                    log = _read_suite_log(log.location)
                except FileNotFoundError:
                    # A detached header can still contribute its aggregate metrics.
                    pass
            by_suite[suite].append(log)

    normalized, suites, grader_usage = [], {}, []
    for suite in _SUITE_TITLES:
        if suite not in by_suite:
            continue
        logs = sorted(by_suite[suite], key=lambda log: _suite_log_time(log) or datetime.min.replace(tzinfo=timezone.utc))
        cases = defaultdict(list)
        suite_grader = []
        for log in logs:
            records = []
            for sample in log.samples or ():
                row = _suite_sample(sample, log, suite)
                records.append(row)
                cases[row["case_id"]].append((log.eval.task.endswith("_replay"), sample, row))
            suite_grader.append(_log_grader_usage(log, records))
        grader_usage.extend(suite_grader)

        selected_samples, selected_records = [], []
        categories = defaultdict(list)
        for _, candidates in sorted(cases.items()):
            latest_first = list(reversed(candidates))
            scored = [item for item in latest_first if item[2]["total_score"] is not None]
            _, sample, row = next((item for item in scored if item[0]), (scored or latest_first)[0])
            selected_samples.append(sample.model_copy(update={
                "scores": {"suite": Score(value=row["scores"])} if row["scores"] else None,
            }))
            merged = _merge_case_telemetry(row, (item[2] for item in latest_first))
            selected_records.append(merged)
            if merged["category"] and (score := row["total_score"]) is not None:
                categories[merged["category"]].append(score)

        latest = logs[-1]
        if not cases:
            # Header-only inputs can still have Inspect's completed aggregate results.
            latest = next((log for log in reversed(logs) if log.results is not None), latest)
        normalized.append(latest.model_copy(update={
            "eval": latest.eval.model_copy(update={"task": suite}),
            "results": None if cases else latest.results,
            "samples": selected_samples,
        }))
        total_metric = None
        if not cases and latest.results is not None:
            total_metric = next((score for score in latest.results.scores if score.name == "total_score"), None)
        category_means = {category: mean(scores) for category, scores in sorted(categories.items())}
        if total_metric is not None:
            category_means = {metric.name: metric.value for metric in total_metric.metrics.values()
                              if metric.group == "category_mean"}
        suites[suite] = {
            **_suite_telemetry(logs, selected_records, suite_grader),
            "samples": selected_records,
            "category_mean": category_means,
            "scored_count": (total_metric.scored_samples or 0) if total_metric else sum(
                row["total_score"] is not None for row in selected_records
            ),
            "total_count": len(cases) if cases else (latest.total_samples or (
                latest.results.total_samples if latest.results is not None else 0
            )),
        }

    summary = summarize_benchmark_suite(normalized)
    for suite, metrics in summary["suites"].items():
        suites[suite].update(metrics)
    summary.update(_suite_telemetry(
        [log for logs in by_suite.values() for log in logs],
        [row for suite in suites.values() for row in suite["samples"]], grader_usage,
    ))
    return {"suites": suites, "summary": summary}


def _mean(values: Iterable[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return mean(known) if known else None


def _number(value: float | None, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def _seconds(milliseconds: float | None, *, spec: str | None = None) -> str | None:
    if milliseconds is None:
        return None
    seconds = milliseconds / 1000
    value = format(seconds, spec) if spec else f"{seconds:.3f}".rstrip("0").rstrip(".")
    return f"{value} 秒"


def _cost(value: float | None) -> str | None:
    if value is None:
        return None
    return "低于 $0.0001" if 0 < value < 0.0001 else f"${value:.4f}"


def _name(names: dict[str, str], value: str | None, unknown: str = "未识别") -> str | None:
    return names.get(value, unknown) if value else None


def _plain_text(value: object) -> object:
    if isinstance(value, bool):
        return "是" if value else "否"
    if value is None or isinstance(value, (int, float)):
        return value

    def translate(match: re.Match) -> str:
        term = match[0]
        return _EVIDENCE_TERMS.get(term.lower(), "名称不明的数据项" if "_" in term else term)

    return _EVIDENCE_TERM.sub(translate, str(value))


def _pit_compliant(record: Record) -> bool | None:
    compliant = (record.get("tool_use") or {}).get("pit_compliant")
    if compliant is None and record.get("pit_gate_failed") is not None:
        return not record["pit_gate_failed"]
    return compliant


def _coverage_rate(record: Record) -> float | None:
    tool_use = record.get("tool_use") or {}
    if tool_use.get("coverage_complete") is True:
        return 1.0
    missing_tools = tool_use.get("missing_tools")
    missing_statements = tool_use.get("missing_financial_statements")
    tools = {"4tools": FOUR_TOOLS, "6tools": SIX_TOOLS}.get(record.get("tool_mode"))
    if tools is None or missing_tools is None or missing_statements is None:
        return tool_use.get("coverage")
    required = len(tools) + len(STATEMENTS)
    return (required - len(missing_tools) - len(missing_statements)) / required


def _hard_errors(record: Record) -> Iterator[Record]:
    for sentence in (record.get("llm_judge") or {}).get("track_b", []):
        yield from sentence.get("errors") or []


def _hard_error_count(record: Record) -> int:
    counts = (record.get("data_usage") or {}).get("hard_error_counts")
    return sum(counts.values()) if counts is not None else sum(1 for _ in _hard_errors(record))


def _call_warnings(call: Record) -> list[str]:
    warnings = [
        _FLAGS.get(flag, "其他取数设置问题")
        for flag in (*(call.get("flags") or []), *(call.get("pit_errors") or []))
    ]
    if call.get("param_compliant") is False and not warnings:
        warnings.append("取数设置未通过检查")
    if call.get("window_baseline_ok") is False:
        warnings.append("首次查询的日期范围不符合要求")
    if count := call.get("clamped_limit_count"):
        warnings.append(f"查询条数上限被调整 {count} 次")
    if call.get("upstream_failure"):
        warnings.append("数据服务未能返回结果")
    if call.get("truncated"):
        warnings.append("返回的数据被截去一部分")
    if (alignment := call.get("proxy_alignment")) and alignment != "aligned":
        warnings.append(_RECORD_MISMATCH.get(alignment, "取数记录有异常"))
    if call.get("clean") is False and not warnings and call.get("classification") not in _INEFFICIENT_CALLS:
        warnings.append("查询未通过规范检查")
    return warnings


def _call_problems(call: Record) -> list[str]:
    problems = _call_warnings(call)
    if call.get("utilization") == "RESULT_IGNORED":
        problems.append(_UTILIZATION["RESULT_IGNORED"])
    if (status := call.get("status")) and status != "ok":
        problems.insert(0, _TOOL_STATUSES.get(status, "查询结果不明"))
    if (classification := call.get("classification")) in _INEFFICIENT_CALLS:
        problems.insert(0, _CALL_CLASSIFICATIONS[classification])
    return problems


def _cell(value: object) -> str:
    if value is None or value == "":
        return "-"
    content = escape(str(value), quote=False).replace("\\", "\\\\").replace("|", r"\|")
    return "<br>".join(content.splitlines())


@dataclass
class _Table:
    headers: tuple[str, ...]
    rows: Iterable[Sequence[object]]


@dataclass
class _Subheading:
    title: str


def _markdown_block(block: _Table | str) -> str:
    if isinstance(block, str):
        return _cell(block)
    lines = [
        "| " + " | ".join(block.headers) + " |",
        "| " + " | ".join(["---"] * len(block.headers)) + " |",
    ]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in block.rows)
    return "\n".join(lines)


def _identity(record: Record) -> tuple[str, str, str]:
    return record.get("label") or "", record.get("symbol") or "", record.get("run_id") or ""


def _display_identity(record: Record) -> tuple[str, ...]:
    return tuple(
        _IDENTITY_TERM.sub(lambda match: _REPORT_TERMS.get(match[0].lower(), match[0]), value)
        for value in _identity(record)
    )


def _quality_row(label: str, group: list[Record], total_score: float | None) -> tuple:
    data = [record.get("data_usage") or {} for record in group]
    tools = [record.get("tool_use") or {} for record in group]
    return (
        label, len(group), sum(record.get("judge_status") == "ok" for record in group),
        _number(_mean(_pit_compliant(record) for record in group), ".2%"),
        _number(total_score),
        _number(_mean(record.get("data_usage_score") for record in group)),
        _number(_mean(item.get("track_a_pass_rate") for item in data), ".2%"),
        _number(_mean(item.get("track_b_precision") for item in data), ".2%"),
        _number(_mean(record.get("tool_use_score") for record in group)),
        _number(_mean(_coverage_rate(record) for record in group), ".2%"),
        _number(_mean(tool.get("clean_call_rate") for tool in tools), ".2%"),
        _number(_mean(tool.get("followup_utilization_rate") for tool in tools), ".2%"),
        sum(_hard_error_count(record) for record in group),
    )


def _efficiency_row(label: str, group: list[Record]) -> tuple:
    panels = [record.get("efficiency_panel") or {} for record in group]
    duration_ms = _mean(panel.get("duration_ms") for panel in panels)
    return (
        label, _seconds(duration_ms),
        _number(_mean(panel.get("turn_count") for panel in panels)),
        _number(_mean(panel.get("tool_call_count") for panel in panels)),
        _number(_mean((panel.get("usage") or {}).get("totalTokens") for panel in panels)),
        _cost(_mean(panel.get("cost_usd") for panel in panels)),
        _cost(_mean(record.get("judge_cost_usd") for record in group)),
    )


def _detail_row(record: Record) -> tuple:
    return (
        *_display_identity(record), _plain_text(record.get("as_of")), _name(_ENGINES, record.get("engine")),
        _name(_TOOL_MODES, record.get("tool_mode")), _name(_JUDGE_STATUSES, record.get("judge_status")),
        _pass_fail(_pit_compliant(record)),
        _number(record.get("total_score")), _number(record.get("data_usage_score")),
        _number(record.get("tool_use_score")), _hard_error_count(record),
    )


def _summary_tables(ordered: list[Record]) -> Iterator[tuple[str, _Table]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in ordered:
        groups[_identity(record)[0]].append(record)
    scores = {label: _mean(record.get("total_score") for record in group) for label, group in groups.items()}
    ranked = sorted(groups, key=lambda label: (scores[label] is None, -(scores[label] or 0), label))

    yield "分组对比总榜", _Table(
        ("评测批次", "研报篇数", "正常评审篇数", "防穿越合规率", "平均综合总分", "平均数据准确性得分", "必答项通过率",
         "数字陈述准确率", "平均取数规范性得分", "所需数据覆盖率", "查询合规率", "补充数据使用率", "实质错误总数"),
        (_quality_row(_display_identity(groups[label][0])[0], groups[label], scores[label]) for label in ranked),
    )
    yield "效率与成本对比", _Table(
        ("评测批次", "平均生成用时", "平均处理轮数", "平均查询次数", "平均 Token", "单篇生成费用", "单篇评审费用"),
        (_efficiency_row(_display_identity(group[0])[0], group) for group in groups.values()),
    )
    yield "单篇总览", _Table(
        (*_IDENTITY_HEADERS, "研究截止日", "执行方式", "工具配置", "评审状态", "防穿越合规", "综合总分",
         "数据准确性得分", "取数规范性得分", "实质错误数"),
        (_detail_row(record) for record in ordered),
    )


def _diagnostic_tables(ordered: list[Record]) -> Iterator[tuple[str, _Table | str]]:
    errors = []
    calls = []
    for record in ordered:
        identity = _display_identity(record)
        for error in _hard_errors(record):
            errors.append((
                *identity, _name(_ERROR_LABELS, error.get("label"), "其他错误"),
                _plain_text(error.get("quote")), _plain_text(error.get("gt_evidence")),
            ))
        for call in (record.get("tool_use") or {}).get("call_diagnostics", []):
            if problems := _call_problems(call):
                calls.append((
                    *identity, call.get("call_idx"), _name(_TOOL_NAMES, call.get("tool_name"), "其他工具"),
                    "、".join(problems),
                ))

    yield "实质错误", (
        _Table((*_IDENTITY_HEADERS, "错误类型", "研报表述", "核对依据"), errors) if errors else "没有记录到实质错误。"
    )
    yield "取数中的问题", (
        _Table((*_IDENTITY_HEADERS, "查询序号", "查询工具", "问题说明"), calls)
        if calls else "没有记录到单次查询的问题。"
    )


def _pass_fail(value: bool | None) -> str | None:
    return {True: "通过", False: "未通过"}.get(value)


def _mandatory_item(item: Record) -> tuple[str, str | None]:
    item_id = item.get("id") or item.get("item_id")
    if item_id in _MANDATORY_ITEMS:
        return _MANDATORY_ITEMS[item_id]
    return str(_plain_text(item.get("description")) or "其他必答项"), None


def _mandatory_summary(items: list[Record] | None) -> str:
    if not items:
        return "暂无必答项核验结果。"
    names_by_status = defaultdict(list)
    for item in items:
        names_by_status[item.get("status")].append(_mandatory_item(item)[0])
    problems = [
        f"{phrase}“{'、'.join(names_by_status[status])}”"
        for status, phrase in (("MISSING", "研报未覆盖"), ("FAIL", "研报写错了"), ("MISSING_VERDICT", "裁判漏审了"))
        if names_by_status[status]
    ]
    if problems:
        return "，".join(problems) + "。"
    if all(item.get("status") == "NA" for item in items):
        return "已核对的必答项均不适用。"
    if all(item.get("status") in {"PASS", "NA"} for item in items):
        return "适用的必答项均已通过。"
    return "部分必答项尚无明确结论。"


def _numeric_summary(record: Record, sentences: list[Record] | None) -> str:
    total = (record.get("data_usage") or {}).get("numeric_sentence_count")
    if not sentences and (total == 0 or (total is None and sentences == [])):
        return "全文没有需要核验的数字陈述。"
    if sentences is None:
        return f"全文有 {total} 条数字陈述，暂无核验结果。" if total is not None else "暂无数字陈述核验结果。"

    total = max(total or 0, len(sentences))
    counts = Counter(sentence.get("verdict") for sentence in sentences)
    accurate, wrong = counts["OK"], counts["ERROR"]
    summary = f"全文有 {total} 条数字陈述，{accurate} 条准确、{wrong} 条有误"
    if missing := total - accurate - wrong:
        summary += f"、{missing} 条未得到裁判结论"
    return summary + "。"


def _tool_summary(record: Record) -> str:
    tool = record.get("tool_use") or {}
    calls = tool.get("call_diagnostics")
    problems = []
    if _pit_compliant(record) is False:
        problems.append("防穿越检查未通过")
    missing = [
        *(_TOOL_NAMES.get(name, "其他工具") for name in (tool.get("missing_tools") or [])),
        *(_STATEMENT_NAMES.get(name, "其他财务报表") for name in (tool.get("missing_financial_statements") or [])),
    ]
    if missing:
        problems.append(f"取数缺少{'、'.join(missing)}")
    else:
        coverage = _coverage_rate(record)
        if tool.get("coverage_complete") is False or (coverage is not None and coverage < 1):
            problems.append("所需数据未查全")
    if count := sum(bool(_call_problems(call)) for call in calls or []):
        problems.append(f"有 {count} 次查询需要留意，原因见下方取数记录")
    elif any(tool.get(key) is not None and tool[key] < 1 for key in ("clean_call_rate", "followup_utilization_rate")):
        problems.append("部分查询有问题，或查到的补充数据未得到使用")
    if problems:
        return "，".join(problems) + "。"
    if calls or tool.get("coverage_complete") is True:
        return "取数未发现问题。"
    return "暂无取数检查明细。"


def _conclusion(record: Record) -> str:
    parsed = record.get("llm_judge") or {}
    score = record.get("total_score")
    score_text = "本次暂无综合总分。" if score is None else f"综合总分为 {score:.2f} 分（满分 100 分）。"
    return "".join((
        score_text, _mandatory_summary(parsed.get("track_a")), _numeric_summary(record, parsed.get("track_b")),
        _tool_summary(record),
    ))


def _overview(record: Record) -> _Table:
    data = record.get("data_usage") or {}
    tool = record.get("tool_use") or {}
    rules = record.get("rule_checks") or {}
    pit = _pit_compliant(record)
    gate = record.get("critical_gate_passed")
    if gate is None:
        rules_passed = rules.get("passed", data.get("rule_checks_passed"))
        if rules_passed is None and "issues" in rules:
            rules_passed = not rules["issues"]
        if pit is False or rules_passed is False or _hard_error_count(record):
            gate = False
        elif pit is True and rules_passed is True:
            gate = True

    missing, rate = _missing_verdict_stats(record)
    missing_display = None if missing is None else f"{missing} 项"
    if rate is not None:
        missing_display = f"{missing_display}（{rate:.2%}）" if missing_display else f"{rate:.2%}"
    panel = record.get("efficiency_panel") or {}
    rows = [
        *zip(_IDENTITY_HEADERS, _display_identity(record)),
        ("研究截止日", _plain_text(record.get("as_of"))),
        ("执行方式", _name(_ENGINES, record.get("engine"))),
        ("工具配置", _name(_TOOL_MODES, record.get("tool_mode"))),
        ("评审状态", _name(_JUDGE_STATUSES, record.get("judge_status"))),
        ("综合总分", _number(record.get("total_score"))),
        ("数据准确性得分", _number(record.get("data_usage_score"))),
        ("取数规范性得分", _number(record.get("tool_use_score"))),
        ("防穿越合规", _pass_fail(pit)),
        ("零实质错误门槛", _pass_fail(gate)),
        ("实质错误数", _hard_error_count(record)),
        ("必答项通过率", _number(data.get("track_a_pass_rate"), ".2%")),
        ("数字陈述准确率", _number(data.get("track_b_precision"), ".2%")),
        ("所需数据覆盖率", _number(_coverage_rate(record), ".2%")),
        ("查询合规率", _number(tool.get("clean_call_rate"), ".2%")),
        ("补充数据使用率", _number(tool.get("followup_utilization_rate"), ".2%")),
        ("裁判漏审数", missing_display),
        ("研报生成时间", _seconds(panel.get("duration_ms"))),
        ("研报生成费用", _cost(panel.get("cost_usd"))),
        ("评审费用", _cost(record.get("judge_cost_usd"))),
    ]
    weights = record.get("weights") or {}
    data_weight, tool_weight = weights.get("data"), weights.get("tool")
    if data_weight is not None and tool_weight is not None and (data_weight, tool_weight) != (0.65, 0.35):
        rows.append(("本次评分权重", f"数据准确性 {data_weight:.2%}，取数规范性 {tool_weight:.2%}"))
    return _Table(("评测内容", "结果"), rows)


def _track_a_table(items: list[Record]) -> _Table | str:
    if not items:
        return "暂无逐项核验记录。"
    return _Table(("序号", "必答项", "核对内容", "核验结果", "研报表述", "核对依据", "说明"), (
        (
            index, *_mandatory_item(item), _name(_MANDATORY_STATUSES, item.get("status"), "待判定"),
            *(_plain_text(item.get(key)) for key in ("reported_value", "gt_value", "note")),
        )
        for index, item in enumerate(items, 1)
    ))


def _track_b_table(sentences: list[Record]) -> _Table | str:
    rows = [
        (
            f"第 {index} 句", _name(_NUMERIC_VERDICTS, sentence.get("verdict"), "待判定"),
            _name(_ERROR_LABELS, error.get("label"), "其他错误"),
            *(_plain_text(error.get(key)) for key in ("value", "quote", "gt_evidence", "reason")),
        )
        for index, sentence in enumerate(sentences, 1) if sentence.get("verdict") != "OK"
        for error in sentence.get("errors") or [sentence]
    ]
    if not rows:
        return "已核验的数字陈述没有发现错误。" if sentences else "暂无逐句核验记录。"
    return _Table(("数字陈述", "核验结果", "错误类型", "有误的内容", "研报表述", "核对依据", "说明"), rows)


def _tool_call_table(calls: list[Record]) -> _Table | str:
    if not calls:
        return "暂无逐次取数记录。"
    rows = []
    for call in calls:
        visible = call.get("new_visible_keys")
        rows.append((
            call.get("call_idx"), call.get("turn"), _name(_TOOL_NAMES, call.get("tool_name"), "其他工具"),
            _name(_TOOL_STATUSES, call.get("status")), _name(_CALL_CLASSIFICATIONS, call.get("classification")),
            _pass_fail(call.get("param_compliant")),
            _pass_fail(call.get("window_baseline_ok")), None if visible is None else len(visible),
            _name(_UTILIZATION, call.get("utilization")), "、".join(_call_warnings(call)),
        ))
    return _Table(("查询序号", "处理轮次", "查询工具", "查询结果", "查询类型", "取数设置合规", "首次查询日期范围合规",
                   "新查到的数据条数", "数据使用情况", "问题说明"), rows)


def _shard_name(value: str | None) -> str | None:
    if not value:
        return None
    base, _, part = value.rpartition(":")
    if base and part.isdecimal():
        return f"{_SHARD_NAMES.get(base, '其他审阅任务')}（第{part}片）"
    return _SHARD_NAMES.get(value, "其他审阅任务")


def _shard_table(shards: list[Record]) -> _Table:
    rows = []
    for shard in shards:
        track_a = shard.get("track_a_ids")
        followups = shard.get("followup_call_idxs")
        retried = {True: "是", False: "否"}.get(shard.get("missing_retried"))
        usage = shard.get("usage") or {}
        cached = usage.get("prompt_cache_hit_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        rows.append((
            _shard_name(shard.get("shard_id")), _shard_name(shard.get("domain")), shard.get("evidence_chars"),
            None if track_a is None else len(track_a), shard.get("track_b_count"),
            None if followups is None else len(followups), shard.get("attempts"), retried,
            usage.get("prompt_tokens"), cached, usage.get("completion_tokens"),
            _seconds(shard.get("duration_ms"), spec=".1f"), _cost(shard.get("cost_usd")),
        ))
    return _Table(("审阅任务", "内容范围", "送审文字数", "必答项数", "数字陈述数", "补充查询数", "审阅次数", "是否补审",
                   "输入 Token", "缓存命中 Token", "输出 Token", "审阅用时", "审阅费用"), rows)


def _run_heading(record: Record) -> str:
    return " · ".join(filter(None, _display_identity(record))) or "本篇研报"


def _run_sections(record: Record) -> Iterator[tuple[str, tuple[_Table | _Subheading | str, ...]]]:
    parsed = record.get("llm_judge") or {}
    overview: list[_Table | str] = [_overview(record)]
    if record.get("judge_status") == "error" or record.get("error_message"):
        overview.append("评审中断，表中只列出已取得的结果。")
    elif record.get("llm_enabled") is False:
        overview.append("本次只检查了取数和可直接核对的日期、计算等规则。")
    yield "评测概况", tuple(overview)
    yield _CORE_TITLE, (_track_a_table(parsed.get("track_a") or []),)
    yield _NUMBERS_TITLE, (_track_b_table(parsed.get("track_b") or []),)
    rules = record.get("rule_checks") or {}
    issues = rules.get("issues")
    contradictions = parsed.get("self_contradictions")
    yield "日期、计算与前后表述核对", (
        _Subheading("日期、数据时效和计算"),
        _Table(("问题类型", "研报行号", "说明"), (
            (_name(_RULE_CHECKS, row.get("code"), "其他核对问题"), row.get("line"), _plain_text(row.get("message")))
            for row in issues
        )) if issues else ("未发现问题。" if rules.get("passed") or issues == [] else "暂无核对记录。"),
        _Subheading("前后表述不一致"),
        _Table(("核对内容", "一处表述", "另一处表述", "不一致的原因"), (
            tuple(_plain_text(row.get(key)) for key in ("metric", "quote_a", "quote_b", "reason"))
            for row in contradictions
        )) if contradictions else ("未发现前后不一致。" if contradictions == [] else "暂无核对记录。"),
    )
    yield "逐次取数记录", (_tool_call_table((record.get("tool_use") or {}).get("call_diagnostics") or []),)


def _detail_markdown(record: Record, heading: str) -> str:
    sections = [f"{heading} {_cell(_run_heading(record))}", f"**核心结论**  {_cell(_conclusion(record))}"]
    for title, blocks in _run_sections(record):
        sections.append(f"{heading}# {title}")
        sections.extend(
            f"{heading}## {_cell(block.title)}" if isinstance(block, _Subheading) else _markdown_block(block)
            for block in blocks
        )
    if shards := record.get("judge_shards"):
        sections.extend((f"{heading}# {_SHARD_TITLE}", _markdown_block(_shard_table(shards))))
    return "\n\n".join(sections) + "\n"


def render_detail_markdown(record: Record) -> str:
    """Render the detailed tables for one run."""
    return _detail_markdown(record, "###")


def _report_title(count: int) -> str:
    return "研报评测汇总报告" if count > 1 else "研报评测报告"


def render_markdown_report(records: Iterable[Record]) -> str:
    """Render quality, efficiency, per-run scores, and diagnostic details."""
    ordered = sorted(records, key=_identity)
    sections = [f"# {_report_title(len(ordered))}", f"> **评分说明**\n>\n> {_SCORING_NOTE}"]
    if len(ordered) > 1:
        for title, table in _summary_tables(ordered):
            sections.extend((f"## {title}", _markdown_block(table)))
        sections.append("## 单篇核验详情")
        sections.extend(render_detail_markdown(record).rstrip() for record in ordered)
        sections.append("## 典型问题汇总")
        for title, block in _diagnostic_tables(ordered):
            sections.extend((f"### {title}", _markdown_block(block)))
    elif ordered:
        sections.append(_detail_markdown(ordered[0], "##").rstrip())
    else:
        sections.append("暂无可展示的评测记录。")
    return "\n\n".join(sections) + "\n"


HTML_STYLE = """
:root {
  color-scheme: light;
  --page: #f1f5f9;
  --ink: #17263c;
  --muted: #475569;
  --line: #dbe4ef;
  --accent: #215b91;
  font-family: system-ui, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
}
*, *::before, *::after { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); line-height: 1.6; }
main { max-width: 94rem; margin: auto; padding: clamp(.75rem, 3vw, 2.5rem); }
h1 { margin: 0 0 1.25rem; font-size: clamp(1.65rem, 4vw, 2.5rem); line-height: 1.2; }
h2 { margin: 0 0 1rem; font-size: 1.25rem; }
h3 { margin: 0 0 .6rem; font-size: 1.05rem; }
p { margin: .4rem 0 .75rem; }
.scoring-note { margin: 0 0 1.4rem; padding: .85rem 1.05rem; background: #eaf1f8; border-left: 4px solid var(--accent); border-radius: .45rem; }
.scoring-note h2 { margin: 0; font-size: 1rem; }
.scoring-note p { margin: .3rem 0 0; }
.conclusion { margin: 0 0 1.2rem; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); gap: .8rem; margin: 0 0 1.4rem; }
.kpis div, .card { background: #fff; border: 1px solid var(--line); border-radius: .85rem; }
.kpis div { padding: .85rem 1.05rem; border-top: 3px solid var(--accent); }
.kpis dt { color: var(--muted); font-size: .9rem; }
.kpis dd { margin: 0; font-size: 1.65rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.card { margin: 0 0 1.2rem; padding: clamp(.75rem, 2vw, 1.35rem); }
.table-wrap { overflow: auto; border: 1px solid var(--line); border-radius: .55rem; }
.table-wrap:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { width: 100%; border-collapse: collapse; font-size: .875rem; font-variant-numeric: tabular-nums; }
th, td { padding: .55rem .7rem; text-align: left; vertical-align: top; }
th { background: #eaf1f8; white-space: nowrap; font-weight: 650; }
td { min-width: 4rem; max-width: 26rem; border-top: 1px solid var(--line); white-space: pre-line; overflow-wrap: anywhere; }
tr:nth-child(even) td { background: #f7f9fc; }
tr:hover td { background: #edf5fd; }
.badge { display: inline-block; border-radius: 1rem; padding: .08rem .53rem; font-size: .78rem; font-weight: 700; white-space: nowrap; }
.good { color: #13633e; background: #dbf4e6; }
.bad { color: #9b1c25; background: #fce3e4; }
.missing { color: #784900; background: #ffedc3; }
details { margin-top: .8rem; border: 1px solid var(--line); border-radius: .65rem; }
summary { padding: .75rem .95rem; color: var(--accent); font-weight: 650; cursor: pointer; overflow-wrap: anywhere; }
details[open] > summary { border-bottom: 1px solid var(--line); background: #f3f7fc; border-radius: .65rem .65rem 0 0; }
.run-body { padding: .9rem; }
.run-body section + section, .diagnostics section + section { margin-top: 1.35rem; }
.run-body h4 { margin: .65rem 0 .4rem; }
.review-appendix { margin-top: 1.35rem; }
.review-appendix .table-wrap { margin: .75rem; }
"""

HTML_BADGES = {
    "通过": "good", "准确": "good", "成功": "good", "正常完成": "good",
    "错误": "bad", "有误": "bad", "失败": "bad", "未通过": "bad", "评审异常": "bad",
    "超时": "bad", "服务不可用": "bad", "口径冲突": "bad",
    "未覆盖": "missing", "裁判漏审": "missing", "待判定": "missing",
}


def _html_cell(value: object) -> str:
    content = "-" if value is None or value == "" else str(value)
    status = HTML_BADGES.get(content)
    cell = escape(content)
    return f'<span class="badge {status}">{cell}</span>' if status else cell


def _html_block(block: _Table | str, title: str) -> str:
    if isinstance(block, str):
        return f"<p>{escape(block)}</p>"
    headers = "".join(f'<th scope="col">{escape(header)}</th>' for header in block.headers)
    rows = "\n".join("<tr>" + "".join(f"<td>{_html_cell(cell)}</td>" for cell in row) + "</tr>" for row in block.rows)
    return (
        f'<div class="table-wrap" tabindex="0" role="region" aria-label="{escape(title)}">'
        f'<table><thead><tr>{headers}</tr></thead><tbody>\n{rows}\n</tbody></table></div>'
    )


def _html_kpis(ordered: list[Record]) -> str:
    kpis = (
        ("评测篇数", len(ordered)),
        ("平均综合总分", _number(_mean(record.get("total_score") for record in ordered))),
        ("防穿越合规率", _number(_mean(_pit_compliant(record) for record in ordered), ".2%")),
        ("实质错误总数", sum(_hard_error_count(record) for record in ordered)),
    )
    return '<dl class="kpis">' + "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in kpis) + '</dl>'


def _html_run(record: Record) -> Iterator[str]:
    yield '<div class="run-body">'
    yield f'<p class="conclusion"><strong>核心结论</strong>　{escape(_conclusion(record))}</p>'
    for title, blocks in _run_sections(record):
        yield f'<section><h3>{title}</h3>'
        region = title
        for block in blocks:
            if isinstance(block, _Subheading):
                region = block.title
                yield f'<h4>{escape(region)}</h4>'
            else:
                yield _html_block(block, region)
        yield '</section>'
    if shards := record.get("judge_shards"):
        yield f'<details class="review-appendix"><summary>{_SHARD_TITLE}</summary>'
        yield _html_block(_shard_table(shards), _SHARD_TITLE)
        yield '</details>'
    yield '</div>'


def render_html_report(records: Iterable[Record]) -> str:
    """Render a complete offline HTML document using the same tables as Markdown."""
    ordered = sorted(records, key=_identity)
    report_title = _report_title(len(ordered))
    sections = [
        '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{report_title}</title>\n<style>{HTML_STYLE}</style>\n</head>\n<body>\n<main>',
        f'<h1>{report_title}</h1>',
        f'<aside class="scoring-note"><h2>评分说明</h2><p>{_SCORING_NOTE}</p></aside>',
    ]
    if len(ordered) > 1:
        sections.append(_html_kpis(ordered))
        for title, table in _summary_tables(ordered):
            sections.extend((f'<section class="card"><h2>{title}</h2>', _html_block(table, title), '</section>'))
        sections.append('<section class="card"><h2>单篇核验详情</h2>')
        for index, record in enumerate(ordered):
            opened = " open" if index == 0 else ""
            sections.append(f'<details{opened}><summary>{escape(_run_heading(record))}</summary>')
            sections.extend(_html_run(record))
            sections.append('</details>')
        sections.append('</section>')
        sections.append('<section class="card diagnostics"><h2>典型问题汇总</h2>')
        for title, block in _diagnostic_tables(ordered):
            sections.extend((f'<section><h3>{title}</h3>', _html_block(block, title), '</section>'))
        sections.append('</section>')
    elif ordered:
        record = ordered[0]
        sections.append(f'<article class="card"><h2>{escape(_run_heading(record))}</h2>')
        sections.extend(_html_run(record))
        sections.append('</article>')
    else:
        sections.append('<p>暂无可展示的评测记录。</p>')
    sections.append('</main>\n</body>\n</html>')
    return "\n".join(sections) + "\n"


_SUITE_REPORT_TITLE = "股票研究 Agent 多子集基准报告"
_SUITE_OVERVIEW = "总览与门禁结论"


def _suite_kpis(summary: Record) -> tuple:
    usage = summary["agent_usage"]
    return (
        ("加权总分", _number(summary["total_score"])),
        ("全局 PIT 防穿越门禁", _pass_fail(summary["pit_compliant"]) or "待判定"),
        ("全局合规门禁", _pass_fail(summary["compliance_passed"]) or "待判定"),
        ("评测墙钟耗时", _seconds(summary["wall_clock_ms"])),
        ("Agent 总 Token", _number(usage.get("totalTokens"), ",.0f")),
        ("Agent 缓存命中率", _number(usage["cache_hit_rate"], ".2%")),
        ("Agent 总成本", _cost(summary["agent_cost_usd"])),
        ("工具调用总次数", summary["tool_call_count"]),
        ("Grader 总 Token", _number(summary["judge_total_tokens"], ",d")),
        ("Grader 总成本", _cost(summary["judge_cost_usd"])),
    )


def _suite_detail_row(row: Record) -> tuple:
    usage = row["agent_usage"]
    tools = "、".join(f"{_TOOL_NAMES.get(name, name)} × {count}"
                     for name, count in sorted(row["tool_counts"].items()) if name != "unknown")
    statuses = "、".join(f"{_SUITE_STATUS_NAMES[name]} {count}"
                        for name, count in row["tool_status_counts"].items())
    explanation = " ".join((row["explanation"] or "").split())
    if row["error_message"]:
        explanation = "\n".join(filter(None, (explanation, row["error_message"])))
    return (
        row["case_id"], row["category"], "、".join(row["symbols"]), row["as_of"],
        row["turn_count"], _seconds(row["duration_ms"]), _number(usage.get("totalTokens"), ",.0f"),
        _number(usage["cache_hit_rate"], ".2%"), _cost(row["agent_cost_usd"]),
        "\n".join(filter(None, (f'{row["tool_call_count"]} 次', tools, statuses))),
        _number(row["total_score"]), _pass_fail(row["pit_compliant"]), _pass_fail(row["compliance_passed"]),
        _JUDGE_STATUSES.get(row["judge_status"], row["judge_status"]), explanation,
    )


def _suite_tables(data: Record) -> Iterator[tuple[str, tuple[tuple[str, _Table], ...]]]:
    suites = data["suites"]
    labels = tuple(_SUITE_TITLES[name] for name in suites)
    summary = data["summary"]
    rows = (*zip(labels, suites.values()), ("合计", summary))
    title = "各子集评测得分汇总"
    yield title, ((title, _Table(
        ("子集", "平均分", "归一化权重", "分类平均分", "PIT 通过率", "已评分／总题数"),
        [(label, _number(suite["total_score"]), _number(suite["weight"], ".2%"),
          "\n".join(f"{category}　{_number(score)}" for category, score in suite["category_mean"].items()),
          _number(suite["pit_compliant"], ".2%"), f'{suite["scored_count"]}／{suite["total_count"]}')
         for label, suite in zip(labels, suites.values())],
    )),)
    title = "Agent 效率、Token 与成本面板"
    yield title, ((title, _Table(
        ("子集", "平均耗时", "中位耗时", "最长耗时", "总 Token", "输入 Token", "缓存读取 Token",
         "输出 Token", "推理 Token", "缓存命中率", "成本（美元）"),
        [(label, *(_seconds(suite[f"{stat}_duration_ms"]) for stat in ("mean", "median", "max")),
          *(_number(suite["agent_usage"].get(key), ",.0f")
            for key in ("totalTokens", "input", "cacheRead", "output", "reasoning")),
          _number(suite["agent_usage"]["cache_hit_rate"], ".2%"), _cost(suite["agent_cost_usd"]))
         for label, suite in rows],
    )),)
    tool_names = (*SIX_TOOLS, "read")
    extra_tools = sorted(summary["tool_counts"].keys() - set(tool_names))
    yield "工具调用分布与裁判开销明细", (
        ("各工具调用次数", _Table(
            ("工具", *labels, "合计"),
            [("未记录工具" if name == "unknown" else _TOOL_NAMES.get(name, name),
              *(suite["tool_counts"].get(name, 0) for _, suite in rows))
             for name in (*tool_names, *extra_tools)]
            + [("总次数", *(suite["tool_call_count"] for _, suite in rows))],
        )),
        ("工具返回状态", _Table(
            ("状态", *labels, "合计"),
            [(label, *(suite["tool_status_counts"][status] for _, suite in rows))
             for status, label in _SUITE_STATUS_NAMES.items()],
        )),
        ("Grader Token 与成本", _Table(
            ("子集", "总 Token", "成本（美元）"),
            [(label, _number(suite["judge_total_tokens"], ",d"), _cost(suite["judge_cost_usd"]))
             for label, suite in rows],
        )),
    )
    yield "逐题全量明细", tuple(
        (f"{_SUITE_TITLES[name]}（{name}）", _Table(
            ("题目编号", "类别", "股票代码", "截止日", "轮数", "Agent 耗时", "总 Token", "缓存命中率",
             "Agent 成本", "工具调用", "得分", "PIT", "合规", "评审状态", "判分说明"),
            [_suite_detail_row(row) for row in suite["samples"]],
        ))
        for name, suite in suites.items()
    )


_GRADER_SCOPE = "裁判开销包含所选日志中的历次评审，含实时评测及复评。"


def render_suite_markdown_report(suite_data: Record) -> str:
    """Render the complete suite report as Markdown."""
    parts = [f"# {_SUITE_REPORT_TITLE}", f"## {_SUITE_OVERVIEW}",
             _markdown_block(_Table(("指标", "结果"), _suite_kpis(suite_data["summary"])))]
    for title, blocks in _suite_tables(suite_data):
        parts.append(f"## {title}")
        for heading, block in blocks:
            if heading != title:
                parts.append(f"### {heading}")
            if heading == "Grader Token 与成本":
                parts.append(_GRADER_SCOPE)
            parts.append(_markdown_block(block))
    return "\n\n".join(parts) + "\n"


def render_suite_html_report(suite_data: Record) -> str:
    """Render the complete suite report as self-contained HTML."""
    kpis = "".join(f"<div><dt>{label}</dt><dd>{_html_cell(value)}</dd></div>"
                   for label, value in _suite_kpis(suite_data["summary"]))
    sections = [
        '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{_SUITE_REPORT_TITLE}</title>\n<style>{HTML_STYLE}</style>\n</head>\n<body>\n<main>',
        f'<h1>{_SUITE_REPORT_TITLE}</h1>',
        f'<section aria-labelledby="suite-overview"><h2 id="suite-overview">{_SUITE_OVERVIEW}</h2>',
        f'<dl class="kpis">{kpis}</dl></section>',
    ]
    for title, blocks in _suite_tables(suite_data):
        sections.append(f'<section class="card diagnostics"><h2>{title}</h2>')
        for heading, block in blocks:
            if heading != title:
                sections.append(f"<section><h3>{escape(heading)}</h3>")
            if heading == "Grader Token 与成本":
                sections.append(f"<p>{_GRADER_SCOPE}</p>")
            sections.append(_html_block(block, heading))
            if heading != title:
                sections.append("</section>")
        sections.append("</section>")
    sections.append("</main>\n</body>\n</html>")
    return "\n".join(sections) + "\n"


def write_suite_report(
    inputs: Sequence["Path | str | EvalLog"], output_dir: Path | str, *, stem: str = "benchmark_report",
) -> tuple[Path, Path]:
    """Write both suite report formats to the requested directory."""
    data = load_suite_eval_logs(inputs)
    directory = Path(output_dir).expanduser()
    md_path, html_path = directory / f"{stem}.md", directory / f"{stem}.html"
    markdown, html = render_suite_markdown_report(data), render_suite_html_report(data)
    directory.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")
    return md_path, html_path


def _same_path(first: Path, second: Path) -> bool:
    return first.resolve() == second.resolve() or (first.exists() and second.exists() and first.samefile(second))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", action="append", default=[], type=Path,
                        help="Input judgments.jsonl (repeatable)")
    parser.add_argument("--eval-log", action="append", default=[], type=Path,
                        help="Input Inspect AI .eval file or directory (repeatable)")
    parser.add_argument("--output", type=Path,
                        help="Output Markdown, or HTML if the suffix is .html and --html is omitted "
                             "(default: report_summary.md at the first input)")
    parser.add_argument("--html", type=Path, help="Write an additional self-contained HTML report to this path")
    args = parser.parse_args(argv)
    if not (args.judgments or args.eval_log):
        parser.error("at least one of --judgments or --eval-log is required")
    judgments = [path.expanduser() for path in args.judgments]
    eval_inputs = [path.expanduser() for path in args.eval_log]
    first_input = (judgments or eval_inputs)[0]
    default_dir = first_input if not judgments and first_input.is_dir() else first_input.parent
    output = args.output.expanduser() if args.output is not None else default_dir / "report_summary.md"
    html_output = args.html.expanduser() if args.html is not None else None
    targets = (output, html_output) if html_output is not None else (output,)
    try:
        eval_files = list(_eval_paths(eval_inputs))
        if html_output is not None and _same_path(output, html_output):
            raise ValueError("The Markdown and HTML output paths must differ")
        for target in targets:
            if any(_same_path(target, path) for path in judgments):
                raise ValueError("The report output must differ from the judgments inputs")
            if any(_same_path(target, path) for path in eval_files):
                raise ValueError("The report output must differ from the .eval inputs")
        is_suite = not judgments and eval_files and all(
            _read_suite_log(path, header_only=True).eval.task.removesuffix("_replay") in SUITE_TASK_NAMES
            for path in eval_files
        )
        if is_suite:
            data = load_suite_eval_logs(eval_files)
            markdown, html = render_suite_markdown_report, render_suite_html_report
        else:
            data = load_judgments(judgments)
            if eval_files:
                data.extend(load_eval_logs(eval_files))
            markdown, html = render_markdown_report, render_html_report
        for target in targets:
            render = html if target == html_output or (html_output is None and target.suffix.lower() == ".html") else markdown
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render(data), encoding="utf-8")
    except (ImportError, OSError, ValueError) as exc:
        print(f"report: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
