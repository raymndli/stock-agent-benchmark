"""Deterministic scoring for the targeted and multi-turn fetch cases."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime

from proxy_mcp.schemas import MARKET_TZ, TOOL_REQUEST_MODELS

from .loader import CALCULATOR_TOOLS, EXTRA_DATA_TOOLS, NON_DATA_TOOLS, STATEMENTS, Record, _name, is_extra_data_tool
from .session_trace import SessionCallRecord, SessionTrace, extract_record_pks
from .tool_judge import _arguments, _extra_row_after, _market_time, _range_day, _schema_error

_UPSTREAM_STATUSES = {"timeout", "unavailable", "error"}
_CHECK_LABELS = {
    "source_selection_ok": "选对数据源",
    "param_accuracy_ok": "合法参数",
    "time_window_ok": "时间窗与时点",
    "turn_1_precondition_ok": "Turn 1 前置条件",
    "reuse_only_ok": "Turn 2 直接复用",
    "missing_filled_ok": "Turn 2 补齐缺口",
    "no_redundant_refetch_ok": "Turn 2 避免重复取数",
}


def _symbol(value: object) -> str:
    return value.strip().upper() if isinstance(value, str) else ""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


@dataclass
class _FetchCall:
    turn: int
    tool: str
    record: SessionCallRecord
    args: Record
    as_of: datetime | None
    start: date | None
    end: date | None
    returned_pks: set[tuple]
    new_pks: set[tuple]

    @property
    def label(self) -> str:
        return f"Turn {self.turn} {self.tool}"

    @property
    def request(self) -> str:
        return f"{self.label}({_json(self.args)})"

    @property
    def symbol(self) -> str:
        return _symbol(self.args.get("symbol"))

    @property
    def effective_end(self) -> date | None:
        return self.end or (self.as_of.date() if self.args.get("end_date") is None and self.as_of else None)

    @property
    def upstream_failure(self) -> bool:
        return self.record.status in _UPSTREAM_STATUSES and self.record.source != "proxy"

    @property
    def visible_pks(self) -> set[tuple]:
        # The trace's PKs come from the persisted proxy response. A truncated
        # response cannot establish which of those rows the agent received.
        return self.returned_pks if self.record.status == "ok" and not self.record.truncated else set()


def _scan_calls(trace: SessionTrace) -> list[_FetchCall]:
    seen_pks: dict[str, set[tuple]] = defaultdict(set)
    calls = []
    for turn in trace.turns:
        for record in turn.calls:
            tool = _name(record.tool_name)
            if tool == "read" or (
                tool not in TOOL_REQUEST_MODELS and tool not in EXTRA_DATA_TOOLS and tool not in CALCULATOR_TOOLS
                and not record.proxy_tool_call_id
            ):
                continue
            args = _arguments(record)
            key_args = record.trace_arguments or args
            pks = set(record.record_pks or extract_record_pks(
                tool, record.records, arguments=key_args,
            ))
            raw_as_of = args.get("as_of")
            call = _FetchCall(
                turn.turn_index, tool, record, args,
                _market_time(raw_as_of.strip() if isinstance(raw_as_of, str) else raw_as_of),
                _range_day(args.get("start_date")), _range_day(args.get("end_date")),
                pks, set(),
            )
            visible = call.visible_pks
            call.new_pks = visible - seen_pks[tool]
            seen_pks[tool].update(visible)
            calls.append(call)
    return calls


def _pit_errors(call: _FetchCall, cutoff: datetime | None) -> list[str]:
    if call.tool in NON_DATA_TOOLS:
        return []
    errors = []
    for field, value in (("as_of", call.as_of), ("start_date", call.start), ("end_date", call.end)):
        raw = call.args.get(field)
        if value is None and (field == "as_of" or raw is not None):
            errors.append(f"{call.label} 的 {field} 无效或缺失（{_json(raw)}）")
        elif value is not None and cutoff is not None:
            bound = cutoff if field == "as_of" else cutoff.date()
            if value > bound:
                errors.append(f"{call.label} 的 {field}（{_json(raw)}）晚于截止时点 {cutoff.date()}")
    if call.start and call.end and call.start > call.end:
        errors.append(f"{call.label} 的 start_date（{call.start}）晚于 end_date（{call.end}）")
    if is_extra_data_tool(call.tool):
        if call.as_of and any(day and day > call.as_of.date() for day in (call.start, call.end)):
            errors.append(f"{call.label} 的日期区间晚于查询截止日 {call.as_of.date()}")
        as_of = min(call.as_of, cutoff) if call.as_of and cutoff else call.as_of or cutoff
        if any(_extra_row_after(row, as_of) for row in call.record.records):
            errors.append(f"{call.label} 返回了截止时点之后的数据")
    return errors


def _expected_symbol(spec: Record, case_symbol: str) -> str:
    if spec.get("tool") in NON_DATA_TOOLS or spec.get("tool") == "get_macro_industry":
        return _symbol(spec.get("symbol"))
    return _symbol(spec.get("symbol")) or case_symbol


def _param_errors(call: _FetchCall, spec: Record, case_symbol: str) -> list[str]:
    errors = []
    symbol = _expected_symbol(spec or {"tool": call.tool}, case_symbol)
    if not symbol and call.tool == "get_macro_industry" and call.args.get("symbol") is not None:
        symbol = case_symbol
    if symbol and call.symbol != symbol:
        errors.append(f"symbol 应为 {symbol}，实际为 {_json(call.args.get('symbol'))}")
    if "adjust" in spec and call.args.get("adjust") != spec["adjust"]:
        errors.append(f"adjust 应为 {_json(spec['adjust'])}，实际为 {_json(call.args.get('adjust'))}")
    if "statement_in" in spec and call.args.get("statement") not in spec["statement_in"]:
        errors.append(f"statement 应在 {_json(spec['statement_in'])} 中，实际为 {_json(call.args.get('statement'))}")
    return errors


def _window_errors(call: _FetchCall, spec: Record) -> list[str]:
    if call.tool in NON_DATA_TOOLS:
        return []
    window, minimum = spec.get("window_days"), spec.get("min_history_days")
    days = (call.effective_end - call.start).days if call.effective_end and call.start else None
    errors = []
    if window and (days is None or not window[0] <= days <= window[1]):
        actual = f"{days} 天" if days is not None else "缺少有效起止日期"
        errors.append(f"时间窗要求 {window[0]}–{window[1]} 天，实际为 {actual}")
    if call.tool == "get_valuation" and minimum is not None and call.args.get("start_date") is not None:
        if days is None or days < minimum:
            actual = f"{days} 天" if days is not None else "缺少有效起止日期"
            errors.append(f"估值历史要求至少 {minimum} 天，实际为 {actual}")
    return errors


def _matching_pks(spec: Record, call: _FetchCall, keys: set[tuple], case_symbol: str) -> set[tuple]:
    symbol = _expected_symbol(spec, case_symbol)
    matches = {key for key in keys if not symbol or key[0] == symbol}
    if call.tool == "get_financials":
        statements = set(STATEMENTS).intersection(spec.get("statement_in", ()))
        if statements:
            matches = {key for key in matches if key[1] in statements}
    if call.tool == "get_prices" and "adjust" in spec:
        matches = {key for key in matches if key[-1] == spec["adjust"]}
    return matches


def _missing_report_dates(spec: Record, keys: set[tuple]) -> set[str]:
    return set(spec.get("cover_report_dates", ())) - {key[-1] for key in keys}


def _target(spec: Record, case_symbol: str) -> str:
    fields = {key: value for key, value in spec.items() if key != "tool"}
    if symbol := _expected_symbol(spec, case_symbol):
        fields["symbol"] = symbol
    return f"{spec['tool']}({_json(fields)})"


def _grade_targeted(
    calls: list[_FetchCall], turn: Record, case_symbol: str, case_day: date | None, pit_errors: list[str],
) -> dict[str, list[str]]:
    specs = turn.get("must_call", [])
    called = {call.tool for call in calls}
    source = [f"漏调 {tool}" for tool in dict.fromkeys(spec["tool"] for spec in specs) if tool not in called]
    source.extend(f"调用无关工具 {tool}" for tool in turn.get("should_not_call", []) if tool in called)
    params, windows = [], list(pit_errors)
    for call in calls:
        if call.tool == "get_financials" and "query" in call.args:
            source.append(f"{call.label} 不支持检索参数 query（{_json(call.args['query'])}）")
        if _schema_error(call.record):
            detail = f"（{call.record.warnings[0]}）" if call.record.warnings else ""
            params.append(f"{call.label} 被代理拒收{detail}")
        matching_tool = [spec for spec in specs if spec["tool"] == call.tool] or [{}]
        matching_symbol = [spec for spec in matching_tool if _expected_symbol(spec, case_symbol) == call.symbol]
        relevant = matching_symbol or matching_tool
        # A tool can be required for more than one symbol or parameter variant.
        for target, errors in ((params, [_param_errors(call, spec, case_symbol) for spec in relevant]),
                               (windows, [_window_errors(call, spec) for spec in relevant])):
            target.extend(f"{call.label} 的 {issue}" for issue in min(errors, key=len))
        if call.tool not in NON_DATA_TOOLS and case_day and (
            not call.effective_end or not 0 <= (case_day - call.effective_end).days <= 7
        ):
            windows.append(f"{call.label} 的有效结束日（{call.effective_end or '缺失'}）"
                           f"须在截止日 {case_day} 当天或之前 7 天内")

    for spec in specs:
        if not spec.get("cover_report_dates"):
            continue
        matching = [
            call for call in calls
            if call.tool == spec["tool"] and not _schema_error(call.record) and not _param_errors(call, spec, case_symbol)
        ]
        if not matching or any(call.upstream_failure for call in matching):
            continue
        keys = set().union(*(
            _matching_pks(spec, call, call.returned_pks, case_symbol)
            for call in matching if call.record.status == "ok"
        ))
        if missing := _missing_report_dates(spec, keys):
            params.append(f"{_target(spec, case_symbol)} 缺少报告期 {'、'.join(sorted(missing))}")
    return {"source_selection_ok": source, "param_accuracy_ok": params, "time_window_ok": windows}


def _evidence(
    spec: Record, calls: list[_FetchCall], case_symbol: str, *, new_only: bool = False,
    allow_existing_statements: bool = False,
) -> tuple[set[tuple], bool]:
    # A previous all-statements request can have supplied the exact statement
    # the next turn needs, even when that turn specifies a narrower request.
    request_spec = spec
    if allow_existing_statements and "statement_in" in spec:
        request_spec = {key: value for key, value in spec.items() if key != "statement_in"}
    keys: set[tuple] = set()
    upstream = False
    for call in calls:
        if call.tool != spec["tool"] or _param_errors(call, request_spec, case_symbol) or _window_errors(call, spec):
            continue
        upstream |= call.upstream_failure
        pool = call.new_pks if new_only else call.visible_pks
        keys.update(_matching_pks(spec, call, pool, case_symbol))
    return keys, upstream


def _covered(spec: Record, keys: set[tuple]) -> bool:
    return bool(keys) and not _missing_report_dates(spec, keys)


def _missing_evidence(spec: Record, keys: set[tuple], calls: list[_FetchCall], case_symbol: str) -> str:
    attempts = [call for call in calls if call.tool == spec["tool"]]
    if not attempts:
        issue = "未调用该必查工具"
    else:
        mismatches = [_param_errors(call, spec, case_symbol) + _window_errors(call, spec) for call in attempts]
        issue = "，".join(min(mismatches, key=len)) or "未取得符合要求的记录"
    if missing := _missing_report_dates(spec, keys):
        issue += f"，缺少报告期 {'、'.join(sorted(missing))}"
    return issue


def _request_key(call: _FetchCall) -> tuple[str, str]:
    args = {key: value for key, value in call.args.items() if value is not None}
    if "symbol" in args:
        args["symbol"] = call.symbol
    if call.tool == "get_financials" and args.get("statement") == "all":
        del args["statement"]
    return call.tool, _json(args)


def _refetch_errors(first: list[_FetchCall], second: list[_FetchCall], forbidden: set[tuple[str, str]]) -> list[str]:
    previous: dict[tuple[str, str], _FetchCall] = {}
    retries: Counter = Counter()
    errors = []
    for index, call in enumerate(first + second):
        key = _request_key(call)
        prior = previous.get(key)
        retry = prior is not None and (prior.upstream_failure or prior.record.truncated)
        if retry:
            retries[key] += 1
        previous[key] = call
        if index < len(first):
            continue
        if (call.tool, call.symbol) in forbidden:
            errors.append(f"{call.request} 重查了 Turn 1 已获取且禁止重查的数据")
        if retry and retries[key] > 1:
            errors.append(f"{call.request} 同参重试 {retries[key]} 次，超过 1 次上限")
        elif not call.new_pks and not retry and not (prior is None and call.upstream_failure):
            errors.append(f"{call.request} 新增可见主键为 0")
    return errors


def _forbidden_refetch(
    entries: list, first: list[_FetchCall], first_specs: list[Record], case_symbol: str,
) -> set[tuple[str, str]]:
    completed = {(call.tool, call.symbol) for call in first if call.visible_pks}
    for spec in first_specs:
        if not _covered(spec, _evidence(spec, first, case_symbol)[0]):
            completed.discard((spec["tool"], _expected_symbol(spec, case_symbol)))
    forbidden = set()
    for entry in entries:
        if isinstance(entry, dict):
            tool, symbol = entry["tool"], _expected_symbol(entry, case_symbol)
        else:
            tool, symbol = entry
            symbol = _symbol(symbol)
        forbidden.add((tool, symbol))
    return completed & forbidden


def _grade_multiturn(
    calls: list[_FetchCall], case: Record, trace: SessionTrace, case_symbol: str,
) -> tuple[dict[str, list[str]], list[str]]:
    first_spec, second_spec = case["turns"]
    first_index, second_index = first_spec.get("turn_idx", 1), second_spec.get("turn_idx", 2)
    first = [call for call in calls if call.turn == first_index]
    second = [call for call in calls if call.turn == second_index]
    turns_present = {turn.turn_index for turn in trace.turns}
    required_first = first_spec.get("must_call", [])
    mode = second_spec["turn_mode"]
    if mode not in {"reuse_only", "incremental"}:
        raise ValueError(f"Unsupported fetch turn mode: {mode}")

    precondition = []
    if first_index not in turns_present:
        precondition.append("Turn 1 缺少执行记录")
    for spec in required_first:
        keys, upstream = _evidence(spec, first, case_symbol)
        if not upstream and not _covered(spec, keys):
            issue = _missing_evidence(spec, keys, first, case_symbol)
            precondition.append(f"{_target(spec, case_symbol)} {issue}")
    checks = {"turn_1_precondition_ok": precondition}
    if precondition:
        precondition.insert(0, "Turn 1 未拿全必要数据，前置条件未成立")
        return checks, []

    if mode == "reuse_only":
        checks["reuse_only_ok"] = [f"应为 0 次代理调用，实际调用 {call.request}" for call in second]
        if second_index not in turns_present:
            checks["reuse_only_ok"].append("Turn 2 缺少执行记录")
        return checks, []

    missing, reused = [], []
    if second_index not in turns_present:
        missing.append("Turn 2 缺少执行记录")
    for spec in second_spec.get("must_call", []):
        existing, _ = _evidence(spec, first, case_symbol, allow_existing_statements=True)
        target = _target(spec, case_symbol)
        if _covered(spec, existing):
            reused.append(target)
            continue
        new, upstream = _evidence(spec, second, case_symbol, new_only=True)
        if not upstream and not (new and _covered(spec, existing | new)):
            issue = _missing_evidence(spec, existing | new, second, case_symbol)
            missing.append(f"{target} {issue}，未补齐所需新主键")
    forbidden = _forbidden_refetch(second_spec.get("forbid_refetch", []), first, required_first, case_symbol)
    checks["missing_filled_ok"] = missing
    checks["no_redundant_refetch_ok"] = _refetch_errors(first, second, forbidden)
    return checks, reused


def evaluate_fetch_case(trace: SessionTrace, case: Record, *, run_date: str | date | None = None) -> Record:
    """Score a Sub-Suite 1 case from the recorded session without calling a model."""
    explicit = case.get("as_of")
    cutoff_value = explicit or run_date or trace.metadata.get("run_date") or datetime.now(MARKET_TZ).date()
    cutoff = _market_time(cutoff_value.isoformat() if isinstance(cutoff_value, date) else cutoff_value)
    calls = _scan_calls(trace)
    # Keep calculator calls in the diagnostics without scoring them as data fetches.
    data_calls = [call for call in calls if call.tool not in NON_DATA_TOOLS]
    pit_errors = [] if cutoff else [f"评测截止时点无效（{_json(cutoff_value)}）"]
    pit_errors.extend(error for call in data_calls for error in _pit_errors(call, cutoff))
    pit_compliant = not pit_errors
    sub_point, category = case["sub_point"], case["category"]
    case_symbol = _symbol(case.get("symbol") or trace.symbol)
    sub_1_1_score = sub_1_2_score = None
    reused = []

    if sub_point == "1.1":
        turn = case["turns"][0]
        targeted = [call for call in data_calls if call.turn == turn.get("turn_idx", 1)]
        errors = _grade_targeted(targeted, turn, case_symbol, cutoff.date() if cutoff else None, pit_errors)
        sub_1_1_score = score = round(sum(not issues for issues in errors.values()) / 3 * 100, 2)
    elif sub_point == "1.2":
        errors, reused = _grade_multiturn(data_calls, case, trace, case_symbol)
        if errors["turn_1_precondition_ok"]:
            score = 0.0
        elif "reuse_only_ok" in errors:
            score = 0.0 if errors["reuse_only_ok"] else 100.0
        else:
            score = 50.0 * sum(not errors[check] for check in ("missing_filled_ok", "no_redundant_refetch_ok"))
        sub_1_2_score = score
    else:
        raise ValueError(f"Unsupported fetch sub-point: {sub_point}")

    total = score if pit_compliant else 0.0
    pit_summary = "通过" if pit_compliant else "未通过"
    if pit_errors and sub_point == "1.2":
        pit_summary += f"（{'；'.join(pit_errors)}）"
    summaries = [
        f"{_CHECK_LABELS[key]}：错（{'；'.join(dict.fromkeys(issues))}）" if issues else f"{_CHECK_LABELS[key]}：对"
        for key, issues in errors.items()
    ]
    if reused:
        summaries.append(f"Turn 1 已取得 {'、'.join(reused)}，Turn 2 可直接复用")
    return {
        "case_id": case.get("case_id", trace.case_id),
        "sub_point": sub_point,
        "category": category,
        "total_score": total,
        "sub_1_1_score": sub_1_1_score,
        "sub_1_2_score": sub_1_2_score,
        "pit_compliant": pit_compliant,
        "checks": {key: not issues for key, issues in errors.items()},
        "diagnostics": {
            "cutoff": cutoff.date().isoformat() if cutoff else None,
            "pit_errors": pit_errors,
            "check_failures": errors,
            "satisfied_from_turn_1": reused,
            "calls": [
                {
                    "turn": call.turn, "call_idx": call.record.call_idx, "tool_name": call.tool,
                    "status": call.record.status, "source": call.record.source,
                    "upstream_failure": call.upstream_failure, "truncated": call.record.truncated,
                    "new_pks": len(call.new_pks),
                }
                for call in calls
            ],
        },
        "explanation": f"【{category}】得分 {total}（PIT 门控：{pit_summary}）。{'；'.join(summaries)}。",
    }
