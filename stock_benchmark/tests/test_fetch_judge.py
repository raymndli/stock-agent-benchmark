import json
from datetime import date, datetime, timedelta, timezone

import pytest

from eval_judge import SessionCallRecord, SessionTrace, SessionTurnRecord, evaluate_fetch_case, extract_record_pks
from eval_judge import fetch_judge
from eval_judge.loader import PREFIX

SYMBOL = "600519.SH"
OTHER_SYMBOL = "000858.SZ"
AS_OF = "2026-11-29"
H1 = "2026-06-30"
Q3 = "2026-09-30"


def _call(tool, *, symbol=SYMBOL, status="ok", source="provider", rows=(), truncated=False, **args):
    arguments = {"symbol": symbol, "as_of": AS_OF} | args
    return SessionCallRecord(
        tool_name=tool, raw_arguments=arguments, status=status, source=source,
        records=list(rows), truncated=truncated,
        record_pks=extract_record_pks(tool, rows, arguments=arguments),
    )


def _financials(*periods, statement="income", **kwargs):
    rows = [{"report_date": period, "statement": statement} for period in periods]
    return _call("get_financials", statement=statement, rows=rows, **kwargs)


def _trace(*turns, metadata=None):
    trace = SessionTrace(case_id="trace-id", symbol=SYMBOL, metadata=metadata or {})
    trace.turns = [SessionTurnRecord(turn_index=index, calls=list(calls)) for index, calls in enumerate(turns, 1)]
    return trace


def _case(category, first, second=None, *, as_of=AS_OF, should_not_call=(), forbid_refetch=()):
    fx = {
        "case_id": "fetch-test", "sub_point": category[:3], "category": category,
        "symbol": SYMBOL, "as_of": as_of,
        "turns": [{
            "turn_idx": 1, "turn_mode": "targeted", "must_call": first, "should_not_call": list(should_not_call),
        }],
    }
    if second is not None:
        fx["turns"].append({
            "turn_idx": 2, "turn_mode": "reuse_only" if category == "1.2-A" else "incremental",
            "must_call": second, "forbid_refetch": list(forbid_refetch),
        })
    return fx


def _financial_spec(statement, *periods, **fields):
    return {"tool": "get_financials", "statement_in": [statement, "all", None],
            "cover_report_dates": list(periods)} | fields


def _valuation(symbol=SYMBOL, **kwargs):
    return _call("get_valuation", symbol=symbol, rows=[{"trade_date": AS_OF}], **kwargs)


@pytest.fixture
def targeted_a():
    case = _case(
        "1.1-A",
        [
            {"tool": "get_prices", "adjust": "qfq", "window_days": [300, 400]},
            _financial_spec("cashflow", Q3),
            {"tool": "get_valuation", "min_history_days": 365},
        ],
        should_not_call=["get_announcements", "get_news", "get_market_context"],
    )
    price = _call(PREFIX + "get_prices", symbol=" 600519.sh ", adjust="qfq", start_date="2025-11-29",
                  end_date="2026-11-22", rows=[{"trade_date": "2026-11-20"}])
    return case, [price, _financials(Q3, statement="cashflow"), _valuation()]


@pytest.fixture
def targeted_b():
    case = _case(
        "1.1-B",
        [
            {"tool": "get_announcements", "window_days": [150, 210]},
            {"tool": "get_news", "window_days": [20, 45]},
            {"tool": "get_market_context", "window_days": [75, 120]},
        ],
    )
    calls = [
        _call("get_announcements", start_date="2026-05-29", end_date=AS_OF),
        _call("get_news", start_date="2026-10-29", end_date=AS_OF),
        _call("get_market_context", start_date="2026-08-29", end_date=AS_OF),
    ]
    return case, calls


@pytest.mark.parametrize("fixture", ["targeted_a", "targeted_b"])
def test_targeted_passes_all_three_checks(fixture, request):
    case, calls = request.getfixturevalue(fixture)
    helper = _call("read", as_of="invalid", status="error", source="proxy")
    result = evaluate_fetch_case(_trace([helper, *calls]), case)
    assert (result["case_id"], result["sub_point"], result["category"]) == ("fetch-test", "1.1", case["category"])
    assert result["total_score"] == result["sub_1_1_score"] == 100.0
    assert result["sub_1_2_score"] is None
    assert result["pit_compliant"] is True
    assert result["checks"] == {"source_selection_ok": True, "param_accuracy_ok": True, "time_window_ok": True}
    assert len(result["diagnostics"]["calls"]) == 3
    assert result["explanation"].count("：对") == 3
    json.dumps(result)


def test_fetch_checks_macro_cutoff_without_symbol_and_skips_calculator_window():
    macro = _call("get_macro_industry", symbol=None, query="油价", end_date=AS_OF,
                  rows=[{"period_date": AS_OF, "indicator": "油价"}])
    calculator = SessionCallRecord(tool_name="calculate", raw_arguments={"expression": "1/3"}, status="ok")
    case = _case("1.1-A", [{"tool": "get_macro_industry"}])
    result = evaluate_fetch_case(_trace([macro, calculator]), case)
    assert result["total_score"] == 100
    assert result["diagnostics"]["calls"][0]["new_pks"] == 1

    macro.raw_arguments["as_of"] = "2026-11-28"
    result = evaluate_fetch_case(_trace([macro, calculator]), case)
    assert not result["pit_compliant"]
    assert any("日期区间晚于查询截止日" in error for error in result["diagnostics"]["pit_errors"])
    assert any("返回了截止时点之后的数据" in error for error in result["diagnostics"]["pit_errors"])


@pytest.mark.parametrize(
    ("dimension", "change", "reason"),
    [
        ("source_selection_ok", "missing_tool", "漏调 get_valuation"),
        ("source_selection_ok", "extra_tool", "调用无关工具 get_news"),
        ("param_accuracy_ok", "schema", "被代理拒收"),
        ("param_accuracy_ok", "symbol", "symbol 应为"),
        ("param_accuracy_ok", "adjust", "adjust 应为"),
        ("param_accuracy_ok", "statement", "statement 应在"),
        ("param_accuracy_ok", "missing_report", f"缺少报告期 {Q3}"),
        ("param_accuracy_ok", "wrong_returned_statement", f"缺少报告期 {Q3}"),
        ("time_window_ok", "window", "实际为 83 天"),
        ("time_window_ok", "history", "估值历史要求至少 365 天"),
        ("time_window_ok", "late_end", "之前 7 天内"),
    ],
)
def test_targeted_failure_isolated_by_dimension(targeted_a, dimension, change, reason):
    case, calls = targeted_a
    if change == "missing_tool":
        calls.pop()
    elif change == "extra_tool":
        calls.append(_call("get_news"))
    elif change == "schema":
        calls[0].status, calls[0].source = "error", "proxy"
        calls[0].warnings = ["extra inputs are forbidden: unwanted"]
    elif change == "symbol":
        calls[0].raw_arguments["symbol"] = OTHER_SYMBOL
    elif change == "adjust":
        calls[0].raw_arguments["adjust"] = "hfq"
    elif change == "statement":
        calls[1] = _financials(Q3)
    elif change == "missing_report":
        calls[1] = _financials(H1, statement="cashflow")
    elif change == "wrong_returned_statement":
        calls[1].raw_arguments.pop("statement")
        calls[1].record_pks = [(SYMBOL, "income", Q3)]
    elif change == "window":
        calls[0].raw_arguments["start_date"] = "2026-08-31"
    elif change == "history":
        calls[2].raw_arguments["start_date"] = "2026-08-29"
    else:
        calls[0].raw_arguments["end_date"] = "2026-11-21"

    result = evaluate_fetch_case(_trace(calls), case)
    assert result["pit_compliant"] is True
    assert result["total_score"] == result["sub_1_1_score"] == 66.67
    assert {key for key, value in result["checks"].items() if not value} == {dimension}
    assert reason in result["explanation"]


def test_financial_query_is_source_misuse_and_proxy_rejection(targeted_a):
    case, calls = targeted_a
    calls[1].raw_arguments["query"] = "资本充足率"
    calls[1].status, calls[1].source = "error", "proxy"
    result = evaluate_fetch_case(_trace(calls), case)
    assert result["checks"] == {"source_selection_ok": False, "param_accuracy_ok": False, "time_window_ok": True}
    assert result["total_score"] == 33.33
    assert "query" in result["explanation"]


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("as_of", None, "无效或缺失"),
    ("as_of", "2026-11-29T16:01:00Z", "晚于截止时点"),
    ("start_date", "2026-02-30", "无效或缺失"),
    ("start_date", "2026-11-23", "晚于 end_date"),
    ("end_date", "2026-11-30", "晚于截止时点"),
    ("end_date", "2026-11-29T00:00:00", "无效或缺失"),
])
def test_pit_gate_zeros_total_but_keeps_dimension_score(targeted_a, field, value, reason):
    case, calls = targeted_a
    calls[0].raw_arguments[field] = value
    result = evaluate_fetch_case(_trace(calls), case)
    assert result["pit_compliant"] is False
    assert result["checks"]["time_window_ok"] is False
    assert result["sub_1_1_score"] == 66.67
    assert result["total_score"] == 0.0
    assert reason in result["explanation"]
    assert field in result["diagnostics"]["pit_errors"][0]


def test_live_uses_shanghai_today_and_rejects_older_end_dates(targeted_b, monkeypatch):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 29, 17, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(fetch_judge, "datetime", FrozenDatetime)
    case, calls = targeted_b
    case["as_of"] = None
    calls[1].raw_arguments.update(start_date="2026-09-30", end_date="2026-10-30")
    calls[2].raw_arguments["as_of"] = "2026-11-30"
    result = evaluate_fetch_case(_trace(calls), case)
    assert result["total_score"] == 66.67
    assert result["pit_compliant"] is True
    assert result["checks"]["time_window_ok"] is False
    assert result["diagnostics"]["cutoff"] == "2026-11-30"
    calls[2].raw_arguments["as_of"] = "2026-12-01"
    assert not evaluate_fetch_case(_trace(calls), case)["pit_compliant"]


@pytest.mark.parametrize(("end_date", "time_window_ok"), [
    ("2025-12-01", False),
    ("2026-12-02", False),
    ("2026-12-03", True),
    ("2026-12-10", True),
])
def test_live_targeted_window_is_relative_to_run_date(end_date, time_window_ok):
    case = _case("1.1-B", [{"tool": "get_news", "window_days": [20, 45]}], as_of=None)
    start_date = (date.fromisoformat(end_date) - timedelta(days=30)).isoformat()
    call = _call("get_news", as_of=end_date, start_date=start_date, end_date=end_date)
    result = evaluate_fetch_case(_trace([call]), case, run_date="2026-12-10")
    assert result["pit_compliant"] is True
    assert result["checks"]["time_window_ok"] is time_window_ok
    assert result["total_score"] == result["sub_1_1_score"] == (100.0 if time_window_ok else 66.67)


def test_cutoff_priority(targeted_b):
    case, calls = targeted_b
    trace = _trace(calls, metadata={"run_date": "2026-11-28"})
    assert evaluate_fetch_case(trace, case, run_date=date(2026, 11, 28))["pit_compliant"]
    case["as_of"] = ""
    assert not evaluate_fetch_case(trace, case)["pit_compliant"]
    assert evaluate_fetch_case(trace, case, run_date=date(2026, 11, 29))["pit_compliant"]
    assert not evaluate_fetch_case(trace, case, run_date="2026-11-28")["pit_compliant"]


@pytest.fixture
def reuse():
    case = _case("1.2-A", [_financial_spec("income", H1, Q3), {"tool": "get_prices", "window_days": [75, 120]}], [])
    first = [
        _financials(H1), _financials(Q3),
        _call("get_prices", start_date="2026-08-29", rows=[{"trade_date": "2026-11-27"}]),
    ]
    return case, first


def test_reuse_only_passes_with_helper_calls(reuse):
    case, first = reuse
    result = evaluate_fetch_case(_trace(first, [_call("read")]), case)
    assert result["total_score"] == result["sub_1_2_score"] == 100.0
    assert result["sub_1_1_score"] is None
    assert result["checks"] == {"turn_1_precondition_ok": True, "reuse_only_ok": True}


def test_reuse_only_redundant_call_lists_tool_and_arguments(reuse):
    case, first = reuse
    result = evaluate_fetch_case(_trace(first, [_financials(Q3)]), case)
    assert result["total_score"] == 0.0
    assert result["checks"] == {"turn_1_precondition_ok": True, "reuse_only_ok": False}
    assert "Turn 2 get_financials" in result["explanation"]
    assert '"statement": "income"' in result["explanation"]


def test_reuse_only_blames_turn_one_when_report_period_missing(reuse):
    case, first = reuse
    first.pop(0)
    result = evaluate_fetch_case(_trace(first, [_financials(H1)]), case)
    assert result["total_score"] == result["sub_1_2_score"] == 0.0
    assert result["checks"] == {"turn_1_precondition_ok": False}
    assert "Turn 1 未拿全必要数据" in result["explanation"]
    assert H1 in result["explanation"]
    assert "Turn 2" not in result["explanation"]


def test_missing_second_turn_cannot_pass_as_reuse(reuse):
    case, first = reuse
    result = evaluate_fetch_case(_trace(first), case)
    assert result["checks"]["reuse_only_ok"] is False
    assert "Turn 2 缺少执行记录" in result["explanation"]


@pytest.fixture
def incremental():
    case = _case("1.2-B", [_financial_spec("income", Q3)],
                 [_financial_spec("cashflow", Q3), {"tool": "get_valuation", "min_history_days": 365}])
    return case, [_financials(Q3)], [_financials(Q3, statement="cashflow"), _valuation()]


def test_incremental_fills_both_gaps(incremental):
    case, first, second = incremental
    result = evaluate_fetch_case(_trace(first, second), case)
    assert result["total_score"] == result["sub_1_2_score"] == 100.0
    assert result["checks"] == {
        "turn_1_precondition_ok": True, "missing_filled_ok": True, "no_redundant_refetch_ok": True,
    }
    assert [call["new_pks"] for call in result["diagnostics"]["calls"]] == [1, 1, 1]


def test_incremental_requires_turn_one_precondition(incremental):
    case, _, second = incremental
    result = evaluate_fetch_case(_trace([], second), case)
    assert result["total_score"] == result["sub_1_2_score"] == 0.0
    assert result["checks"] == {"turn_1_precondition_ok": False}
    assert "Turn 1 未拿全必要数据" in result["explanation"]


@pytest.mark.parametrize("wrong_period", [False, True])
def test_incremental_missing_one_gap(incremental, wrong_period):
    case, first, second = incremental
    second.pop(0)
    if wrong_period:
        second.append(_financials(H1, statement="cashflow"))
    result = evaluate_fetch_case(_trace(first, second), case)
    assert result["total_score"] == result["sub_1_2_score"] == 50.0
    assert result["checks"]["missing_filled_ok"] is False
    assert result["checks"]["no_redundant_refetch_ok"] is True
    assert f"缺少报告期 {Q3}" in result["explanation"]


@pytest.mark.parametrize("repeat_in_first_turn", [True, False])
def test_incremental_detects_zero_new_keys_across_and_within_turns(incremental, repeat_in_first_turn):
    case, first, second = incremental
    second.append(first[0] if repeat_in_first_turn else second[0])
    result = evaluate_fetch_case(_trace(first, second), case)
    assert result["total_score"] == result["sub_1_2_score"] == 50.0
    assert result["checks"]["missing_filled_ok"] is True
    assert result["checks"]["no_redundant_refetch_ok"] is False
    assert "新增可见主键为 0" in result["explanation"]


def test_incremental_neither_fills_gaps_nor_avoids_refetch(incremental):
    case, first, _ = incremental
    result = evaluate_fetch_case(_trace(first, first), case)
    assert result["total_score"] == result["sub_1_2_score"] == 0.0
    assert result["checks"] == {
        "turn_1_precondition_ok": True, "missing_filled_ok": False, "no_redundant_refetch_ok": False,
    }


@pytest.mark.parametrize("has_cashflow", [True, False])
def test_incremental_reuses_actual_cashflow_from_all_statements(incremental, has_cashflow):
    case, _, second = incremental
    case["turns"][1]["must_call"][0]["statement_in"] = ["cashflow"]
    statements = ["income", "balance"] + (["cashflow"] if has_cashflow else [])
    records = [{"report_date": Q3, "statement": statement} for statement in statements]
    first = [_call("get_financials", rows=records)]
    result = evaluate_fetch_case(_trace(first, second[1:]), case)
    assert result["checks"]["missing_filled_ok"] is has_cashflow
    assert result["total_score"] == (100.0 if has_cashflow else 50.0)
    assert bool(result["diagnostics"]["satisfied_from_turn_1"]) is has_cashflow


def test_incremental_checks_forbidden_refetch_even_with_new_records():
    case = _case(
        "1.2-B", [{"tool": "get_valuation", "symbol": SYMBOL}], [{"tool": "get_valuation", "symbol": OTHER_SYMBOL}],
        forbid_refetch=[{"tool": "get_valuation", "symbol": SYMBOL}],
    )
    first = [_valuation()]
    second = [_valuation(OTHER_SYMBOL)]
    assert evaluate_fetch_case(_trace(first, second), case)["total_score"] == 100.0
    second.append(_call("get_valuation", rows=[{"trade_date": "2026-11-28"}]))
    result = evaluate_fetch_case(_trace(first, second), case)
    assert result["total_score"] == 50.0
    assert result["checks"]["missing_filled_ok"] is True
    assert result["diagnostics"]["calls"][-1]["new_pks"] == 1
    assert "禁止重查" in result["explanation"]


@pytest.mark.parametrize("status", ["timeout", "unavailable", "error"])
def test_upstream_failure_exempts_targeted_and_incremental_coverage(targeted_a, incremental, status):
    case, calls = targeted_a
    outage = _call("get_financials", statement="cashflow", status=status)
    calls[1] = outage
    assert evaluate_fetch_case(_trace(calls), case)["total_score"] == 100.0

    case, first, second = incremental
    second[0] = outage
    result = evaluate_fetch_case(_trace(first, second), case)
    assert result["total_score"] == 100.0
    assert result["diagnostics"]["calls"][1]["upstream_failure"]


def test_allows_first_zero_key_upstream_retry_and_rejects_second_even_if_it_recovers(incremental):
    case, first, second = incremental
    timeout = _call("get_valuation", status="timeout")
    first.append(timeout)
    assert evaluate_fetch_case(_trace(first, [second[0], timeout]), case)["total_score"] == 100.0
    result = evaluate_fetch_case(_trace(first, [second[0], timeout, second[1]]), case)
    assert result["total_score"] == 50.0
    assert result["checks"]["missing_filled_ok"] is True
    assert result["diagnostics"]["calls"][-1]["new_pks"] == 1
    assert "同参重试 2 次" in result["explanation"]


def test_truncated_prior_response_does_not_add_seen_keys_and_allows_retry(incremental):
    case, first, second = incremental
    first.append(_valuation(truncated=True))
    # The truncated attempt cannot satisfy the target or suppress novelty.
    result = evaluate_fetch_case(_trace(first, second), case)
    assert result["total_score"] == 100.0
    assert [call["new_pks"] for call in result["diagnostics"]["calls"]] == [1, 0, 1, 1]

    # With no valuation target, a first same-argument attempt to recover a
    # truncated response is permitted even if it still yields no records.
    case["turns"][1]["must_call"].pop()
    result = evaluate_fetch_case(_trace(first, [second[0], _call("get_valuation", status="empty")]), case)
    assert result["total_score"] == 100.0


def test_scopes_identical_keys_to_tool_and_prefers_raw_arguments(targeted_b, incremental):
    case, first, second = incremental
    first.append(_call("get_announcements", rows=[{"event_id": 17}]))
    second.append(_call("get_news", rows=[{"event_id": 17}]))
    assert evaluate_fetch_case(_trace(first, second), case)["total_score"] == 100.0

    case, calls = targeted_b
    calls[0].trace_arguments = dict(calls[0].raw_arguments)
    calls[0].raw_arguments["as_of"] = "2026-11-30"
    assert not evaluate_fetch_case(_trace(calls), case)["pit_compliant"]


@pytest.mark.parametrize("incremental_score", [100.0, 50.0])
def test_pit_scans_all_turns_and_only_gates_total(incremental, incremental_score):
    case, first, second = incremental
    if incremental_score == 50.0:
        second.pop()
    third = [_call("get_news", as_of="2026-11-30")]
    result = evaluate_fetch_case(_trace(first, second, third), case)
    assert result["sub_1_2_score"] == incremental_score
    assert result["total_score"] == 0.0
    assert not result["pit_compliant"]
    assert "Turn 3 get_news" in result["explanation"]
