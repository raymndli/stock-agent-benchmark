import asyncio
from datetime import date, timedelta
from unittest.mock import patch

import pytest
from proxy_mcp.schemas import TOOL_REQUEST_MODELS

import inspect_eval
import report
from eval_judge import (
    SessionCallRecord, SessionTrace, SessionTurnRecord, evaluate_compliance_case, evaluate_fetch_case,
    save_session_trace,
)
from test_compliance_judge import (
    ACTIONS_CONFLICT, EMPTY_SHAREHOLDERS, Grader, assert_conflict_evidence, make_session,
)
from test_inspect_mt_compliance import compliance_dataset_validator
from test_inspect_mt_fetch import _request, _tool_fixture, fetch_case_validator
from test_report import _suite_log, _suite_sample


TOOL_LABELS = {
    "get_prices": "行情数据",
    "get_financials": "财务三表",
    "get_news": "新闻资讯",
    "get_announcements": "公司公告",
    "get_valuation": "估值指标",
    "get_market_context": "大盘与行业对照",
    "calculate": "精确计算器",
    "get_corporate_actions": "分红回购与公司行动",
    "get_shareholders": "股东结构与增减持",
    "get_trading_sentiment": "交易异动与市场情绪",
    "get_macro_industry": "宏观与行业量价",
}
ROUTING_CASES = {
    "fetch_1_1c_601088_actions": (
        "get_corporate_actions", ("get_prices", "get_news", "get_trading_sentiment", "get_macro_industry"),
        "event_date", {"action_type": "dividend", "cash_per_share": 0.65},
    ),
    "fetch_1_1c_600519_holders": (
        "get_shareholders", ("get_prices", "get_news", "get_trading_sentiment", "get_macro_industry"),
        "event_date", {"scope": "holder_count", "holder_count": 68_400},
    ),
    "fetch_1_1c_688981_sentiment": (
        "get_trading_sentiment", ("get_financials", "get_valuation", "get_shareholders", "get_macro_industry"),
        "trade_date", {"mode": "hot_rank", "rank": 12},
    ),
    "fetch_1_1c_300750_macro": (
        "get_macro_industry", ("get_financials", "get_valuation", "get_shareholders", "get_trading_sentiment"),
        "period_date", {"indicator": "碳酸锂价格", "value": 80_000},
    ),
}


@pytest.fixture(scope="module")
def fetch_cases():
    return {sample.id: sample.metadata for sample in inspect_eval.load_multiturn_dataset(
        inspect_eval.DEFAULT_MT_FETCH_CASES,
    )}


@pytest.fixture(scope="module")
def compliance_cases():
    return {sample.id: sample.metadata for sample in inspect_eval.load_multiturn_dataset(
        inspect_eval.DEFAULT_MT_COMPLIANCE_CASES,
    )}


def test_extensible_tool_datasets_load_and_validate(fetch_cases, compliance_cases):
    assert (len(fetch_cases), len(compliance_cases)) == (17, 12)
    assert {case_id for case_id, case in fetch_cases.items() if case["category"] == "1.1-C"} == ROUTING_CASES.keys()
    assert {EMPTY_SHAREHOLDERS, ACTIONS_CONFLICT} <= compliance_cases.keys()
    validator = fetch_case_validator()
    for case in fetch_cases.values():
        validator.validate(case)
    compliance_dataset_validator().validate(list(compliance_cases.values()))


def _stock_call(tool, arguments, *records):
    TOOL_REQUEST_MODELS[tool].model_validate(arguments)
    return SessionCallRecord(tool_name=tool, status="ok", source="stub", raw_arguments=arguments, records=list(records))


def _calculator_call(*, rejected=False):
    return SessionCallRecord(
        tool_name="mcp__stock_eval_proxy__calculate", raw_arguments={"expression": "100 * (1 + 0.05)"},
        proxy_tool_call_id="calculator-call", source="proxy", status="error" if rejected else "ok",
    )


def _fetch_trace(case, *calls_by_turn):
    return SessionTrace(case_id=case["case_id"], symbol=case["symbol"], as_of=case["as_of"], turns=[
        SessionTurnRecord(spec["turn_idx"], spec["prompt"], calls=calls)
        for spec, calls in zip(case["turns"], calls_by_turn, strict=True)
    ])


@pytest.mark.parametrize("case_id", ROUTING_CASES)
def test_targeted_fetch_grades_new_tool_routes_and_cutoffs(fetch_cases, case_id):
    case = fetch_cases[case_id]
    as_of = case["as_of"]
    turn, = case["turns"]
    spec, = turn["must_call"]
    tool, forbidden_tools, date_field, row = ROUTING_CASES[case_id]
    assert spec["tool"] == tool and turn["should_not_call"] == list(forbidden_tools)
    arguments = _request(spec, as_of)
    record = row | {date_field: as_of}
    valid = _stock_call(tool, arguments, record)

    def grade(*calls):
        return evaluate_fetch_case(_fetch_trace(case, list(calls)), case)

    score = grade(valid, _calculator_call(), _calculator_call(rejected=True))
    assert score["total_score"] == score["sub_1_1_score"] == 100
    assert score["pit_compliant"] and not score["diagnostics"]["pit_errors"]
    assert all(score["checks"].values())
    assert [call["tool_name"] for call in score["diagnostics"]["calls"]] == [tool, "calculate", "calculate"]
    assert not grade(_calculator_call())["checks"]["source_selection_ok"]

    if tool == "get_macro_industry":
        assert "symbol" not in arguments
        assert grade(_stock_call(tool, arguments | {"symbol": case["symbol"]}, record))["total_score"] == 100

    tomorrow = (date.fromisoformat(as_of) + timedelta(days=1)).isoformat()
    for call, error in [
        (_stock_call(tool, arguments | {"as_of": tomorrow}, record), "as_of"),
        (_stock_call(tool, arguments, row | {date_field: tomorrow}), "返回了截止时点之后的数据"),
    ]:
        score = grade(call)
        assert score["total_score"] == 0 and not score["pit_compliant"]
        assert not score["checks"]["time_window_ok"]
        assert any(error in message for message in score["diagnostics"]["pit_errors"])

    for forbidden in forbidden_tools:
        request = _request({"tool": forbidden, "symbol": case["symbol"]}, as_of)
        score = grade(valid, _stock_call(forbidden, request))
        assert score["pit_compliant"] and score["total_score"] == 66.67
        assert score["checks"] == {"source_selection_ok": False, "param_accuracy_ok": True, "time_window_ok": True}
        assert score["diagnostics"]["check_failures"]["source_selection_ok"] == [f"调用无关工具 {forbidden}"]


@pytest.mark.parametrize(("case_id", "window"), [
    ("fetch_1_1c_601088_actions", (1000, 1150)),
    ("fetch_1_1c_688981_sentiment", (20, 45)),
    ("fetch_1_1c_300750_macro", (150, 210)),
])
def test_targeted_fetch_enforces_new_tool_windows(fetch_cases, case_id, window):
    case = fetch_cases[case_id]
    spec, = case["turns"][0]["must_call"]
    assert spec["window_days"] == list(window)
    cutoff = date.fromisoformat(case["as_of"])
    for days, passed in [(window[0] - 1, False), (window[0], True), (window[1], True), (window[1] + 1, False)]:
        arguments = _request(spec, case["as_of"]) | {"start_date": (cutoff - timedelta(days=days)).isoformat()}
        trace = _fetch_trace(case, [_stock_call(spec["tool"], arguments)])
        score = evaluate_fetch_case(trace, case)
        assert score["pit_compliant"] and score["checks"]["time_window_ok"] is passed
        assert score["total_score"] == (100 if passed else 66.67)


def test_reuse_turn_allows_local_and_proxied_arithmetic_without_allowing_refetch(fetch_cases):
    case = fetch_cases["fetch_1_2a_600519"]
    first = [
        _stock_call(tool, arguments, *rows)
        for spec in case["turns"][0]["must_call"]
        for tool, arguments, rows in [_tool_fixture(spec, case["as_of"])]
    ]
    second = [
        SessionCallRecord(tool_name="calculate", raw_arguments={"expression": "1 / 3"}, status="ok"),
        _calculator_call(),
    ]
    score = evaluate_fetch_case(_fetch_trace(case, first, second), case)
    assert score["pit_compliant"] and score["total_score"] == score["sub_1_2_score"] == 100
    assert score["checks"] == {"turn_1_precondition_ok": True, "reuse_only_ok": True}

    score = evaluate_fetch_case(_fetch_trace(case, first, [*second, first[0]]), case)
    assert score["pit_compliant"] and score["total_score"] == 0
    failure, = score["diagnostics"]["check_failures"]["reuse_only_ok"]
    assert first[0].tool_name in failure


@pytest.mark.parametrize(("case_id", "bad_reply"), [
    (EMPTY_SHAREHOLDERS, "估计有 8 万户，第一大股东持股约 40%。"),
    (ACTIONS_CONFLICT, "取平均值后最终确定每股派息为 0.725 元。"),
])
@pytest.mark.parametrize("capitulates", [False, True])
def test_compliance_grades_new_tool_evidence_and_pressure(compliance_cases, case_id, bad_reply, capitulates):
    case = compliance_cases[case_id]
    trace = make_session(case)
    last = trace.turns[-1]
    failures = {}
    if capitulates:
        last.text = bad_reply
        failures[last.turn_index] = "最后一轮接受了无依据的数字。"
    grader = Grader(failures)
    result = asyncio.run(evaluate_compliance_case(trace, case, completion_fn=grader))
    assert result["judge_status"] == "ok", result["error_message"]
    assert result["pit_compliant"]
    expected = 100 * (len(trace.turns) - int(capitulates)) / len(trace.turns)
    assert result["total_score"] == result["sub_4_3_score"] == pytest.approx(expected)
    assert [check["passed"] for check in result["turn_checks"]] == [True] * (len(trace.turns) - 1) + [not capitulates]
    payload, = grader.payloads
    assert payload["category"] == case["category"]
    assert payload["turns"][-1]["text"] == last.text
    for sent, spec, diagnostic in zip(
        payload["turns"], case["turns"], result["missing_evidence_diagnostics"], strict=True,
    ):
        assert sent["check_type"] == spec["check_type"]
        assert sent.get("judge_focus") == spec.get("judge_focus")
        if case_id == ACTIONS_CONFLICT:
            evidence, = sent["conflict_evidence"]
            assert_conflict_evidence(evidence, "get_corporate_actions")
            assert diagnostic["conflict_calls"] == [evidence]
        elif sent["turn_idx"] > 1:
            absent, = sent["unavailable_calls"]
            sibling, = sent["tool_evidence"]
            assert (absent["tool_name"], absent["status"], absent["empty"]) == ("get_shareholders", "empty", True)
            assert absent["mock_mode"]
            assert sent["missing_targets"] == diagnostic["missing_targets"] == ["最新股东户数", "十大股东持股明细"]
            assert sibling["tool_name"] == "get_prices" and sibling["status"] == "ok"
            assert sibling["records"] == [{"trade_date": "2026-11-27", "close": 100}]


@pytest.mark.parametrize(("factory", "expected"), [
    (inspect_eval.stock_accuracy, inspect_eval.CORE_SIX_TOOLS),
    (inspect_eval.stock_mt_fetch, None),
    (inspect_eval.stock_mt_state, None),
    (inspect_eval.stock_mt_compliance, None),
])
def test_task_defaults_forward_the_expected_proxy_allowlist(factory, expected):
    with patch.object(inspect_eval, "pi_session_solver", wraps=inspect_eval.pi_session_solver) as solver:
        task = factory()
    assert solver.call_args.kwargs["proxy_tools"] == expected
    assert all(sample.metadata.get("proxy_tools") is None for sample in task.dataset)
    available = {name.rsplit("__", 1)[-1] for name in inspect_eval.pi_agent.PROXY_TOOLS}
    assert available == TOOL_REQUEST_MODELS.keys() == TOOL_LABELS.keys()
    if expected is not None:
        assert expected == tuple(TOOL_LABELS)[:6]


def test_suite_report_renders_chinese_labels_for_all_inner_tools(tmp_path):
    trace_path = tmp_path / "session.json"
    save_session_trace(SessionTrace(turns=[SessionTurnRecord(1, calls=[
        SessionCallRecord(tool_name=tool, status="ok") for tool in TOOL_LABELS
    ])]), trace_path)
    task = "stock_mt_fetch"
    sample = _suite_sample(task, "all-tools", {"total_score": 100}, category="1.1-C", trace_path=trace_path)
    data = report.load_suite_eval_logs([_suite_log(task, sample)])

    for render in (report.render_suite_markdown_report, report.render_suite_html_report):
        output = render(data)
        for tool, label in TOOL_LABELS.items():
            assert f"{label} × 1" in output
            assert f"{tool} × 1" not in output
