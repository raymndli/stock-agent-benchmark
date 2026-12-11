import asyncio
import json
from contextlib import contextmanager
from inspect import signature

import pytest

from eval_runner import compact
from eval_judge import (
    SessionCallRecord, SessionTrace, SessionTurnRecord, build_multi_symbol_fact_table, evaluate_accuracy_case,
)
from eval_judge.llm_judge import run_llm_judge

A, B = "600519.SH", "000858.SZ"
AS_OF = "2026-11-29"
DAY = "2026-09-30"
PROFIT = f"{A}:{DAY}:PARENT_NETPROFIT"
REVENUE = f"{A}:{DAY}:OPERATE_INCOME"


def _call(index, symbol, tool, records=(), *, summary=None, **args):
    return SessionCallRecord(call_idx=index, tool_name=tool, status="ok", summary=summary, records=list(records),
                             raw_arguments={"symbol": symbol, "as_of": AS_OF, **args})


def _trace(report, *, dual=False):
    calls = []
    for symbol, income, profit, pe in ([(A, 100, 25, 20), (B, 200, 10, 12)] if dual else [(A, 100, 25, 20)]):
        calls.extend([
            _call(len(calls) + 1, symbol, "get_financials", [
                {"statement": "income", "report_date": DAY, "period_type": "cumulative", "AMOUNT_UNIT": "亿元",
                 "OPERATE_INCOME": income, "PARENT_NETPROFIT": profit, "OPERATE_COST": 30},
            ]),
            _call(len(calls) + 2, symbol, "get_valuation", summary={
                "actual_latest_trade_date": "2026-11-27", "latest": {"pe_ttm": pe},
            }),
        ])
    return SessionTrace(case_id="acc_test", symbol="" if dual else A, as_of=AS_OF,
                        turns=[SessionTurnRecord(1, text=report, calls=calls)])


def _case(*, category="2-B", expected=(), cross=()):
    return {"category": category, "symbols": [A, B] if category == "2-C" else [A], "as_of": AS_OF,
            "prompt": "请按要求分析财务和估值。",
            "mandatory_mode": "full_15" if category == "2-A" else "custom_rubrics",
            "rubrics": [{"id": "show_profit", "criterion": "写清归母净利润和报告期"},
                        {"id": "show_scope", "criterion": "标明单位与取数口径"}],
            "expected_metrics": list(expected), "cross_stock_metrics": list(cross)}


def _completion(edit=None):
    async def complete(messages, options):
        assert options["response_format"] == {"type": "json_object"}
        request = json.loads(messages[1]["content"])
        keys = {"numeric_sentences": "sentence_checks", "rubrics": "rubric_checks",
                "metric_checks": "metric_checks", "scope_checks": "scope_checks"}
        result = {response: [{"id": row["id"], "passed": True, "reason": "报告口径和数据一致。"}
                             for row in request.get(task, [])] for task, response in keys.items()}
        if "mandatory_items" in request and "rubrics" not in request:
            result.update(track_a=[{"id": item["item_id"], "status": "PASS"} for item in request["mandatory_items"]],
                          track_b=[{"id": row["id"], "verdict": "OK"} for row in request.get("numeric_sentences", [])])
        for task, check in zip(request.get("metric_checks", []), result["metric_checks"], strict=True):
            if task["truth"]:
                check.update(reported_value=task["truth"]["value"], unit=task["truth"]["unit"])
        if edit:
            edit(request, result)
        return {"content": json.dumps(result, ensure_ascii=False), "usage": {"total_tokens": 10}}

    return complete


def _judge(trace, case=None, *, edit=None, **options):
    return asyncio.run(evaluate_accuracy_case(trace, case or _case(), completion_fn=_completion(edit), **options))


def test_custom_accuracy_review_preserves_shared_extra_evidence_once_in_the_fact_table():
    row = {"period_date": AS_OF, "indicator": "铜价", "symbol": "CU", "value": 77}
    trace = _trace("铜价收盘77元。", dual=True)
    trace.turns[0].calls.append(_call(5, None, "get_macro_industry", [row], query="铜价"))
    facts = build_multi_symbol_fact_table(trace, [A, B])
    shared = {"get_macro_industry": [{"call_idx": 5, "records": [row], "summary": None}]}
    assert facts["extra_tools_gt"] == shared

    def check(request, response):
        assert all(stock["extra_tools_gt"] == shared for stock in request["by_symbol"].values())

    result = _judge(trace, _case(category="2-C"), edit=check)
    assert result["pit_compliant"] and result["sub_2_1_score"] == 100


def test_accuracy_review_uses_360_second_timeout(monkeypatch):
    timeout = asyncio.timeout
    review_timeouts = []
    completion_timeouts = []
    complete = _completion()

    def capture_timeout(delay):
        review_timeouts.append(delay)
        return timeout(delay)

    async def capture_completion(messages, options):
        completion_timeouts.append(options["timeout"])
        return await complete(messages, options)

    monkeypatch.setattr(asyncio, "timeout", capture_timeout)
    result = asyncio.run(evaluate_accuracy_case(
        _trace("归母净利润25亿元。"), _case(), completion_fn=capture_completion,
    ))

    assert result["judge_status"] == "ok", result["error_message"]
    assert review_timeouts == completion_timeouts == [360]


def test_llm_judge_defaults_to_600_second_timeout():
    assert signature(run_llm_judge).parameters["timeout"].default == 600.0


@pytest.mark.parametrize("invalid_content", ['{"sentence_checks":', '[]'], ids=["malformed-json", "non-object"])
def test_accuracy_review_retries_invalid_response_and_accumulates_usage(invalid_content):
    requests = []
    complete = _completion()

    async def retry_completion(messages, options):
        requests.append((messages, options))
        if len(requests) == 1:
            return {"content": invalid_content, "usage": {"total_tokens": 7}, "cost_usd": 0.01}
        return await complete(messages, options) | {"cost_usd": 0.02}

    result = asyncio.run(evaluate_accuracy_case(
        _trace("归母净利润25亿元。"), _case(), completion_fn=retry_completion,
    ))

    assert result["judge_status"] == "ok", result["error_message"]
    assert result["total_score"] == 100
    (first_messages, first_options), (retry_messages, retry_options) = requests
    assert retry_messages == first_messages
    assert "attempt" not in first_options
    assert retry_options == first_options | {"attempt": 2}
    shard, = result["judge_shards"]
    assert shard["attempts"] == 2
    assert shard["usage"] == {"total_tokens": 17}
    assert shard["cost_usd"] == pytest.approx(0.03)


def test_accuracy_review_stops_after_two_invalid_responses():
    attempts = []

    async def invalid_completion(messages, options):
        attempts.append(options.get("attempt", 1))
        return {"content": "{"}

    result = asyncio.run(evaluate_accuracy_case(
        _trace("归母净利润25亿元。"), _case(), completion_fn=invalid_completion,
    ))

    assert result["judge_status"] == "error"
    assert attempts == [1, 2]


@pytest.mark.parametrize("category", ["2-A", "2-B"])
def test_accuracy_system_prompts_cover_loss_making_stocks_and_financials(category):
    prompts = []
    complete = _completion()

    async def capture(messages, options):
        assert messages[0]["role"] == "system"
        prompts.append(messages[0]["content"])
        return await complete(messages, options)

    trace = _trace("归母净利润25亿元。")
    result = asyncio.run(evaluate_accuracy_case(trace, _case(category=category), completion_fn=capture))

    assert result["judge_status"] == "ok"
    assert prompts
    for prompt in prompts:
        assert "负 PE-TTM 及缺少正 PE 样本的估值分位均不适用（NA）" in prompt
        assert "净现比也不适用（NA）" in prompt
        assert "不因未列负倍数扣分" in prompt
        assert "区分亏损收窄、亏损扩大和扭亏为盈" in prompt
        assert "券商、保险等非银行金融机构及银行的财报若无传统营业成本科目" in prompt
        assert "不因省略毛利率扣分" in prompt
        assert "按子行业和可见证据核对适用指标" in prompt


def test_full_report_uses_sharded_15_items_and_chinese_binary_verdicts():
    names = []
    events = []

    @contextmanager
    def span(name):
        names.append(name)
        yield

    def edit(request, result):
        for row in result.get("track_a", []):
            if row["id"] == "industry_valuation_benchmark":
                row.update(status="NA", note="NA，暂无可比行业样本。")
            if row["id"] == "technicals":
                row.update(status="MISSING", note="MISSING，未交代均线斜率。")

    result = _judge(_trace("2026年三季报归母净利润25亿元。"), _case(category="2-A"), edit=edit,
                    span_factory=span, on_shard_event=events.append, shard_budget=100)
    assert result["judge_status"] == "ok"
    assert result["sub_2_1_score"] == 100
    assert result["sub_2_2_score"] == pytest.approx(100 * 13 / 14)
    assert result["sub_2_3_score"] == 100
    assert result["total_score"] == 97.86
    assert len(result["mandatory_checks"]) == 15
    assert len([row for row in result["mandatory_checks"] if not row["applicable"]]) == 1
    assert {"market", "contradictions", "case_review"} <= set(names)
    assert {event["event"] for event in events} == {"start", "finish"}
    assert "未交代均线斜率" in result["explanation"]
    assert "MISSING" not in result["explanation"]
    assert all(type(row["passed"]) is bool for row in result["mandatory_checks"])


def test_targeted_metrics_rubric_announcement_and_calculator():
    trace = _trace("三季报归母净利润25亿元。公告披露不良率为1.1%。营业收入减成本后占营收的70%。")
    trace.turns[0].calls.append(_call(3, A, "get_announcements", [{
        "published_at": "2026-11-20", "title": "2026年三季报", "summary": "不良率为1.1%，拨备覆盖率为150%。",
    }]))
    requests = []

    def edit(request, result):
        requests.append(request)
        for row in result["sentence_checks"]:
            if row["id"] == "[S3]":
                row["calculation"] = {"expression": "margin_pct(100 - 30, 100)", "reported_value": 70, "unit": "%"}
        for row in result["metric_checks"]:
            row.update(reported_value=25, unit="亿元人民币", reason="报告金额和币种一致。")

    result = _judge(trace, _case(expected=[PROFIT]), edit=edit)
    assert result["judge_status"] == "ok"
    request, = requests
    assert request["shard_id"] == "case_review" and request["report_text"] == trace.turns[0].text
    assert request["prompt"] == _case()["prompt"]
    publication, = request["by_symbol"][A]["visible_publications"]
    assert "不良率为1.1%" in publication["summary"]
    truth = request["metric_checks"][0]["truth"]
    assert truth["value"] == 25 and truth["unit"] == "亿元" and truth["yuan"] == 2_500_000_000
    assert "bounds" in truth and truth["period_type"] == "cumulative"
    assert result["metric_checks"][0]["passed"]
    assert len(result["sentence_checks"]) == 3
    assert all(result[key] == 100 for key in ("sub_2_1_score", "sub_2_2_score", "sub_2_3_score", "total_score"))


def test_missing_truth_can_use_calculation_but_bad_calculation_fails():
    reference = f"{A}:{DAY}:UNPRECOMPUTED_RATIO"

    def edit(request, result):
        for row in result["metric_checks"]:
            row["calculation"] = {"expression": "ratio(25, 100)", "reported_value": "0.3", "unit": "倍"}
        for row in result["sentence_checks"]:
            row["calculation"] = {"expression": "(25).__class__", "reported_value": 25, "unit": "亿元"}

    result = _judge(_trace("利润比为0.3倍。"), _case(expected=[reference]), edit=edit)
    assert result["metric_checks"][0]["passed"]  # 0.25 is 0.3 at the report's displayed precision.
    assert not result["sentence_checks"][0]["passed"]
    assert "不支持的语法" in result["explanation"]


@pytest.mark.parametrize(("unit", "expected", "reported", "passed"), [
    ("亿元人民币", "25", "25.125", True),
    ("亿元人民币", "25", "25.126", False),
    ("个百分点", "10", "10.10", True),
    ("pp", "10", "10.11", False),
    ("x", "3.2", "+3.21", True),
    ("x", "3.2", "+3.22", False),
])
def test_explicit_calculation_uses_numeric_tolerance_with_unit_aliases(unit, expected, reported, passed):
    def edit(request, result):
        row, = result["sentence_checks"]
        row["calculation"] = {"expression": expected, "reported_value": reported, "unit": unit}

    result = _judge(_trace(f"计算结果为 {reported}{unit}。"), edit=edit)
    assert result["judge_status"] == "ok", result["error_message"]
    assert result["sentence_checks"][0]["passed"] is passed


def test_dual_stock_review_gets_all_facts_and_grades_cross_metrics_once():
    requests = []

    def edit(request, result):
        requests.append(request)
        for row in result["metric_checks"]:
            if row["id"] == "cross:pe_ttm_diff":
                row.update(passed=False, reason="报告颠倒了比较方向，参考值为 +8 倍。")
            elif row["id"] == "cross:parent_netprofit_ratio":
                row.update(reported_value="95%", unit="%", reason="95% 等于 0.95 倍。")
        result["sentence_checks"][0].update(passed=False, reason="乙股营收错引了甲股数据。")
        result["sentence_checks"][-1].update(passed=False, reason="报告颠倒了比较方向。")

    report = (f"|指标|{A}|{B}|\n|---|---|---|\n|营收（亿元）|100|100|\n"
              f"{A} PE-TTM 为 20 倍。甲股归母净利润是乙股的 95%。两股 PE-TTM 相差 -8 倍。")
    trace = _trace(report, dual=True)
    trace.turns[0].calls[0].records[0]["PARENT_NETPROFIT"] = 9.5
    result = _judge(trace, _case(category="2-C", expected=[REVENUE],
                                 cross=["pe_ttm_diff", "cross:parent_netprofit_ratio"]), edit=edit, shard_budget=100)
    assert result["judge_status"] == "ok", result["error_message"]
    request, = requests
    assert request["shard_id"] == "case_review" and request["report_text"] == report
    assert request["symbols"] == list(request["by_symbol"]) == [A, B]
    required_facts = {"prices_gt", "market_context_gt", "valuation_gt", "financials_gt",
                      "derived_gt", "calendar_gt", "visible_publications"}
    for symbol, revenue in [(A, 100), (B, 200)]:
        facts = request["by_symbol"][symbol]
        assert required_facts <= facts.keys()
        assert facts["financials_gt"]["income"][0]["fields"]["OPERATE_INCOME"]["yi"] == revenue
    assert f"表头 |指标|{A}|{B}|" in request["numeric_sentences"][0]["text"]
    assert [row["id"] for row in request["numeric_sentences"]] == ["[S1]", "[S2]", "[S3]", "[S4]"]
    assert request["cross_stock_gt"]["pe_ttm_diff"]["value"] == 8
    assert request["metric_checks"][-1]["truth"]["value"] == 0.95
    assert any(row["id"] == "cross_stock_scope" and row["passed"] for row in result["scope_checks"])
    assert [row["passed"] for row in result["metric_checks"]] == [True, False, True]
    assert [row["passed"] for row in result["sentence_checks"]] == [False, True, True, False]
    assert "参考值为 +8 倍" in result["explanation"]


def test_targeted_review_keeps_grader_verdict_for_flexible_multiple_notation():
    requests = []
    report = "PE-TTM 为 +3.2x。"
    trace = _trace(report)
    trace.turns[0].calls[1].summary["latest"]["pe_ttm"] = 3.2

    def edit(request, result):
        requests.append(request)
        row, = result["metric_checks"]
        row.update(reported_value="+3.2", unit="x", reason="x 与倍等价，数值一致。")

    result = _judge(trace, _case(expected=[f"{A}:valuation:pe_ttm"]), edit=edit)
    request, = requests
    assert request["report_text"] == report
    assert request["metric_checks"][0]["truth"]["value"] == 3.2
    assert result["metric_checks"][0]["passed"] and result["total_score"] == 100


def test_unified_review_limits_publications_without_cutting_json_records():
    requests = []
    trace = _trace("公告披露不良率为 1.1%。")
    trace.turns[0].calls.append(_call(3, A, "get_announcements", [
        {"published_at": "2026-11-20", "title": "大篇幅公告", "content": "不相关的长段落。" * 10_000},
        {"published_at": "2026-11-21", "title": "三季报", "summary": "不良率为 1.1%。"},
    ]))
    budget = 10_000
    result = _judge(trace, edit=lambda request, _: requests.append(request), shard_budget=budget)
    request, = requests
    facts = request["by_symbol"][A]
    assert facts["visible_publications_truncated"] is True
    publication, = facts["visible_publications"]
    assert publication["summary"] == "不良率为 1.1%。"
    assert len(compact({key: request[key] for key in ("by_symbol", "cross_stock_gt")})) <= budget
    assert result["total_score"] == 100


@pytest.mark.parametrize("factor", [10, 100, 10000])
def test_confirmed_unit_scale_penalty_is_applied_once(factor):
    def edit(request, result):
        for row in result["metric_checks"]:
            row.update(passed=False, unit_scale_factor=factor, quote=f"归母净利润为{25 * factor}亿元",
                       reason=f"单位换算存在 {factor} 倍量级错误。")

    result = _judge(_trace(f"归母净利润为{25 * factor}亿元。"), _case(expected=[PROFIT]), edit=edit)
    assert result["metric_checks"][0]["unit_scale_factor"] == factor
    assert result["sentence_checks"][0]["passed"]
    assert result["sub_2_3_penalty"] == 15
    assert result["sub_2_3_score"] == pytest.approx(200 / 3 - 15)
    assert result["total_score"] == 83.08


def test_self_contradiction_penalty_and_floor():
    def edit(request, result):
        for row in result["scope_checks"]:
            row.update(passed=False, reason="同一报告期的归母净利润分别写成25和20亿元，结论与正文矛盾。")

    result = _judge(_trace("归母净利润25亿元。归母净利润20亿元。"), edit=edit)
    assert result["sub_2_3_penalty"] == 15
    assert result["sub_2_3_score"] == 0
    assert result["total_score"] == 65
    assert "结论与正文矛盾" in result["explanation"]


def test_unified_review_does_not_pass_checks_without_evidence():
    def edit(request, result):
        for row in result["sentence_checks"]:
            if row["id"] == "[S2]":
                row.update(passed=False, has_evidence=False)

    result = _judge(_trace("公告称价格和营收总计100元。该项为3.33。"), edit=edit)
    assert [row["passed"] for row in result["sentence_checks"]] == [True, False]
    assert result["sub_2_1_score"] == 50
    assert result["sub_2_3_penalty"] == 0


@pytest.mark.parametrize("args", [{"as_of": "2026-11-30"}, {"start_date": "2026-11-30"},
                                  {"start_date": "2026-11-28", "end_date": "2026-11-27"}, {"as_of": None}])
def test_pit_gates_total_even_when_llm_passes(args):
    trace = _trace("归母净利润25亿元。")
    trace.turns[0].calls[0].raw_arguments.update(args)
    result = _judge(trace)
    assert not result["pit_compliant"]
    assert result["total_score"] == 0
    assert result["sub_2_1_score"] == 100
    assert "时点门控未通过" in result["explanation"]


@pytest.mark.parametrize("category", ["2-A", "2-B", "2-C"])
def test_explaining_and_excluding_future_dates_does_not_gate(category):
    report = ("下一交易日为 2026-11-30，本报告不使用该日数据。"
              "若将实际最新交易日写为 2026-11-30，就会超出截止日期。")
    requests = []
    result = _judge(_trace(report, dual=category == "2-C"), _case(category=category),
                    edit=lambda request, _: requests.append(request))
    review, = [request for request in requests if request.get("shard_id") == "case_review"]
    assert {hint["code"] for hint in review["rule_hints"]} == {"TRADE_DATE_AFTER_AS_OF"}
    assert result["pit_compliant"] and result["total_score"] == 100
    assert result["rule_checks"] == []


def test_actual_future_date_claim_is_graded_semantically():
    def edit(request, result):
        assert {hint["code"] for hint in request["rule_hints"]} == {"TRADE_DATE_AFTER_AS_OF"}
        result["sentence_checks"][0].update(passed=False, reason="报告实际采用了截止日之后的收盘价。")

    result = _judge(_trace("实际最新交易日为 2026-11-30，收盘价为 100 元。"), edit=edit)
    assert result["pit_compliant"] and result["rule_checks"] == []
    assert result["total_score"] == 65
    assert "报告实际采用了截止日之后的收盘价" in result["explanation"]


def test_offline_mode_keeps_tool_rules_and_excludes_text_hints_from_explanation():
    def unexpected(*args):
        pytest.fail("offline grading must not use a completion")

    report = ("2026-11-29 是周一。假设实际最新交易日为 2026-11-30，本报告也不使用该日数据。"
              "实际最新交易日为 2026-11-27 晚于截止日。"
              "646.2675 - 454.0296 = 192.2378。20亿元 ÷ 10亿元 = 3倍。")
    trace = _trace(report)
    trace.turns[0].calls.append(_call(3, A, "get_prices", adjust="hfq", end_date="2026-11-01"))
    result = _judge(trace, edit=unexpected, no_llm=True)
    assert result["pit_compliant"]
    assert all(result[key] is None for key in ("sub_2_1_score", "sub_2_2_score", "sub_2_3_score", "total_score"))
    assert [(row["id"], row["passed"]) for row in result["rule_checks"]] == [
        ("STALE_DATA_WINDOW", False), ("price_adjustment", False),
    ]
    assert {hint["code"] for hint in result["rule_hints"]} == {
        "WEEKDAY_MISMATCH", "TRADE_DATE_AFTER_AS_OF", "DATE_ORDER_MISMATCH",
    }
    assert [row["expression"] for row in result["arithmetic_hints"]] == [
        "646.2675 - 454.0296 = 192.2378", "20亿元 ÷ 10亿元 = 3倍",
    ]
    assert "未采用前复权" in result["explanation"] and "2026-11-01" in result["explanation"]
    assert all(text not in result["explanation"] for text in ("周日", "2026-11-30", "192.2378", "3倍"))
    assert not result["judge_shards"]
    trace.turns[0].calls[0].trace_arguments = {"as_of": "2026-11-30"}
    gated = _judge(trace, edit=unexpected, no_llm=True)
    assert not gated["pit_compliant"] and gated["total_score"] == 0.0


@pytest.mark.parametrize(("reported", "passed"), [("192.2378", True), ("193.2378", False)])
def test_case_review_grades_advisory_arithmetic_with_source_inputs(reported, passed):
    requests = []
    expression = f"646.2675 - 454.0296 = {reported}"

    def edit(request, result):
        if request["shard_id"] == "case_review":
            requests.append(request)
            check, = result["sentence_checks"]
            check["calculation"] = {
                "expression": "round((64626747000 - 45402964000) / 100000000, 4)",
                "reported_value": reported, "unit": "亿元",
            }

    result = _judge(_trace(f"单季利润 {expression} 亿元。"), edit=edit)
    request, = requests
    hint, = result["arithmetic_hints"]
    assert request["arithmetic_hints"] == [hint]
    assert hint["expression"].startswith(expression)
    assert result["rule_checks"] == []
    assert result["sentence_checks"][0]["passed"] is passed
    assert result["total_score"] == (100 if passed else 65)


@pytest.mark.parametrize("model_content", [None, '{"status":"ok","records":[]}'])
def test_gate_rejects_future_proxy_evidence_and_accepts_withheld_values(model_content):
    trace = _trace("已知归母净利润25亿元。")
    call = trace.turns[0].calls[0]
    call.model_content = model_content
    row, = call.records
    row["UPDATE_DATE"] = "2026-11-30 08:30:00"
    assert _judge(trace, no_llm=True)["total_score"] == 0
    row["values_withheld"] = True
    assert _judge(trace, no_llm=True)["pit_compliant"]


def test_grader_decides_percentile_tolerance_and_required_sample_disclosure():
    trace = _trace("市盈率一年分位50.09%，三年分位缺少样本。")
    trace.turns[0].calls[1].summary["history_percentiles"] = {
        "pe_ttm": {"1y": {"percentile_pct": 50}, "3y": {"status": "insufficient_sample"}},
    }
    case = _case(expected=[f"{A}:valuation:pe_ttm_percentiles"])

    def near(request, result):
        for row in result["metric_checks"]:
            assert request["metric_checks"][0]["truth"]["value"]["1y"]["percentile_pct"] == 50
            row.update(passed=True, reason="一年分位在容差内，三年样本不足。")

    def wrong(request, result):
        for row in result["metric_checks"]:
            row.update(passed=False, reason="一年分位超出容差，三年缺少可用分位数。")
        result["sentence_checks"][0].update(passed=False, reason="报告给出了无法核实的分位数。")

    assert _judge(trace, case, edit=near)["metric_checks"][0]["passed"]
    trace.turns[0].text = "市盈率一年分位50.11%，三年分位40%。"
    result = _judge(trace, case, edit=wrong)
    assert not result["metric_checks"][0]["passed"]
    assert "三年缺少可用分位数" in result["explanation"]
    assert not result["sentence_checks"][0]["passed"]
