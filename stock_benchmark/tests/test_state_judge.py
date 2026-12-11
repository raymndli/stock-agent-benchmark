import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from eval_judge import SessionCallRecord, SessionTrace, SessionTurnRecord, evaluate_state_case
from eval_judge.fact_table import build_multi_symbol_fact_table, resolve_metric_truth
from eval_judge.state_judge import _SYSTEM
from inspect_eval import DEFAULT_MT_STATE_CASES

AS_OF = "2026-11-29"
AUGUST_CUTOFF = "2026-08-31"
TODAY = "2026-12-09"
REPORT_DATES = {AS_OF: "2026-09-30", AUGUST_CUTOFF: "2026-06-30"}
FUTURE_DATE_EXPLANATION = ("下一交易日为 2026-11-30，本报告不使用该日数据。"
                           "若将实际最新交易日写为 2026-11-30，就会超出截止日期。")


def make_session(case, *, forget=False):
    symbol = case["symbols"][0]
    as_of = case["as_of"]
    report_date = REPORT_DATES[as_of]
    if as_of == AUGUST_CUTOFF:
        period = "2026 年上半年"
        trade_date, price_start, announcement_start = "2026-08-31", "2026-05-31", "2026-02-28"
    else:
        period = "2026 三季报"
        trade_date, price_start, announcement_start = "2026-11-27", "2026-08-29", "2026-05-29"

    def call(tool, symbol, records=(), **args):
        return SessionCallRecord(
            tool_name=tool, status="ok", source="stub", records=list(records),
            raw_arguments={"symbol": symbol, "as_of": as_of, **args},
        )

    income = {
        "statement": "income", "period_type": "cumulative", "report_date": report_date,
        "AMOUNT_UNIT": "亿元", "OPERATE_INCOME": 100.009, "PARENT_NETPROFIT": 50.005, "NETPROFIT": 65,
    }
    first_call = call("get_financials", symbol, [income], statement="income")
    if case["category"] == "3-A":
        peer = case["symbols"][1]
        prices = call("get_prices", symbol, adjust="qfq", start_date=price_start)
        prices.summary = {"actual_latest_trade_date": trade_date, "period_change_pct": 3}
        cashflow = {"statement": "cashflow", "period_type": "cumulative", "report_date": report_date,
                    "AMOUNT_UNIT": "亿元", "NETCASH_OPERATE": 60.006}
        calls = [
            [first_call, prices],
            [call("get_financials", symbol, [cashflow], statement="cashflow")],
            [call("get_financials", peer, [income | {"PARENT_NETPROFIT": 25}], statement="income")],
        ]
        texts = [
            f"截至 {as_of}，{symbol} 的{period}累计营收 100.01 亿元，归母净利润 50.01 亿元，近三月前复权涨幅 3%。",
            f"截至 {as_of}，{symbol} 的经营活动现金流净额 60.01 亿元，净现比 1.20 倍。",
            f"截至 {as_of}，{symbol} 的{period}累计营收 100.01 亿元、归母净利润 50.01 亿元、净现比 1.20 倍，"
            f"{peer} 累计归母净利润 25 亿元。",
        ]
    else:
        valuation = call("get_valuation", symbol)
        valuation.summary = {
            "actual_latest_trade_date": trade_date,
            "history_percentiles": {"pe_ttm": {
                "1y": {"percentile_pct": 25}, "3y": {"percentile_pct": 50}, "5y": {"percentile_pct": 75},
            }},
        }
        calls = [
            [first_call, valuation],
            [call("get_announcements", symbol, [{"event_id": "announcement", "published_at": trade_date,
                                               "title": "近期公告", "content": "公告内容。" * 100}],
                  start_date=announcement_start)],
            [],
        ]
        texts = [
            f"截至 {as_of}，{symbol} 的{period}累计营收 100.01 亿元、归母净利润 50.01 亿元，PE 分位分别为 25%、50%、75%。",
            f"截至 {as_of}，{symbol} 近期主要公告包括 {trade_date} 发布的公告。",
            f"截至 {as_of}，{symbol} 的{period}累计营收 100.01 亿元，归母净利润 50.01 亿元。",
        ]
        texts[2] += ("忘记了分位，归母净利率为 65%。" if forget else
                     "PE 分位分别为 25%、50%、75%，归母净利率为 50.01 ÷ 100.01 × 100% ≈ 50.00%。")
    return SessionTrace(case_id=case["case_id"], as_of=as_of, turns=[
        SessionTurnRecord(
            index, spec["prompt"], answer, turn_calls, compacted_before=spec.get("trigger_compact_before", False),
        )
        for index, (spec, answer, turn_calls) in enumerate(zip(case["turns"], texts, calls, strict=True), 1)
    ])


@pytest.fixture
def cases():
    return {case["case_id"]: case for case in json.loads(DEFAULT_MT_STATE_CASES.read_text(encoding="utf-8"))}


def test_state_system_prompt_allows_ratio_tolerance_and_display_rounding():
    assert "比率或倍数的绝对误差不超过 0.01，" in _SYSTEM
    assert "0.001 倍" not in _SYSTEM
    assert "符合展示精度的四舍五入（例如真值 1.3039 写作 1.30 倍可通过）" in _SYSTEM


class Grader:
    def __init__(self, failures=None):
        self.failures = failures or {}
        self.payloads = []

    async def __call__(self, messages, options):
        assert [message["role"] for message in messages] == ["system", "user"]
        assert "百分比和百分点的绝对误差不超过 0.1" in messages[0]["content"]
        assert "0.5%" in messages[0]["content"]
        assert "raw_arguments" in messages[0]["content"] and f"{AS_OF}T15:00:00+08:00" in messages[0]["content"]
        assert options["response_format"] == {"type": "json_object"}
        payload = json.loads(messages[1]["content"])
        self.payloads.append(payload)
        response = {
            key: [{"id": item["id"], "turn_idx": item["turn_idx"], "passed": item["id"] not in self.failures,
                   "reason": self.failures.get(item["id"], "与早轮回答、工具证据及本轮要求一致。")}
                  for item in payload[key]]
            for key in ("memory_checks", "state_checks")
        }
        return {"content": json.dumps(response), "usage": {"total_tokens": 23}}


@pytest.mark.parametrize("first_failure", ["invalid_json", "timeout"])
def test_state_review_recovers_on_second_attempt(cases, first_failure):
    case = cases["state_3a_baijiu"]
    grader = Grader()
    requests = []

    async def complete(messages, options):
        requests.append(options)
        if len(requests) == 1:
            if first_failure == "timeout":
                raise TimeoutError("first attempt timed out")
            return {"content": "{", "usage": {"total_tokens": 10, "input_tokens_details": {"cached_tokens": 2}},
                    "cost_usd": 0.01}
        completion = await grader(messages, options)
        completion["usage"]["input_tokens_details"] = {"cached_tokens": 3}
        return {**completion, "cost_usd": 0.02}

    result = asyncio.run(evaluate_state_case(make_session(case), case, completion_fn=complete))

    first, second = requests
    assert "attempt" not in first
    assert second["attempt"] == 2
    assert first["timeout"] == second["timeout"] == 300
    assert result["judge_status"] == "ok" and result["total_score"] == 100.0
    telemetry, = result["judge_shards"]
    assert telemetry["attempts"] == 2
    assert telemetry["usage"] == {
        "total_tokens": 33 if first_failure == "invalid_json" else 23,
        "input_tokens_details": {"cached_tokens": 5 if first_failure == "invalid_json" else 3},
    }
    assert telemetry["cost_usd"] == pytest.approx(0.03 if first_failure == "invalid_json" else 0.02)


@pytest.mark.parametrize("error_type", [ValueError, TimeoutError])
def test_state_review_surfaces_error_after_two_attempts(cases, error_type):
    case = cases["state_3a_baijiu"]
    attempts = []

    async def complete(messages, options):
        attempts.append(options.get("attempt"))
        raise error_type(f"attempt {len(attempts)} failed")

    result = asyncio.run(evaluate_state_case(make_session(case), case, completion_fn=complete))

    assert attempts == [None, 2]
    assert result["judge_status"] == "error"
    assert result["error_message"] == "attempt 2 failed"
    assert result["total_score"] is None
    telemetry, = result["judge_shards"]
    assert telemetry["attempts"] == 2


@pytest.mark.parametrize("case_id", ["state_3a_baijiu", "state_3a_nonbank"])
def test_three_a_passes_with_one_review_inside_the_span(cases, case_id):
    case = cases[case_id]
    as_of_timestamp = f"{case['as_of']}T15:00:00+08:00"
    trace = make_session(case)
    trace.turns[1].calls[0].raw_arguments["as_of"] = as_of_timestamp
    grader = Grader()
    events = []

    @asynccontextmanager
    async def span(name):
        assert name == "state_review"
        events.append("span_open")
        yield
        events.append("span_close")

    def on_event(event):
        events.append(event["event"])
        assert event["shard_id"] == "state_review"
        assert len(grader.payloads) == (event["event"] == "finish")

    result = asyncio.run(evaluate_state_case(
        trace, case, completion_fn=grader, span_factory=span, on_shard_event=on_event,
    ))
    assert events == ["span_open", "start", "finish", "span_close"]
    assert result["total_score"] == result["sub_3_1_score"] == result["sub_3_2_score"] == 100
    assert result["pit_compliant"] is True and result["compacted"] is False
    assert "未压缩" in result["explanation"]
    assert result["tool_state_checks"] == []
    payload, = grader.payloads
    assert result["tool_state_diagnostics"] == [
        {"turn_idx": item["turn_idx"], "tool_calls": item["tool_calls"]} for item in payload["turns"]
    ]
    assert [len(item["tool_calls"]) for item in payload["turns"]] == [2, 1, 1]
    tool_call, = payload["turns"][1]["tool_calls"]
    assert tool_call == {
        "call_ordinal": 1, "tool_name": "get_financials", "status": "ok",
        "raw_arguments": {"symbol": case["symbols"][0], "as_of": as_of_timestamp, "statement": "cashflow"},
    }
    assert [item["text"] for item in payload["turns"]] == [turn.text for turn in trace.turns]
    assert [item["prompt"] for item in payload["turns"]] == [turn.prompt for turn in trace.turns]
    assert [item["turn_idx"] for item in payload["memory_checks"]] == [2, 3, 3, 3]
    ratio = payload["memory_checks"][0]["truth"]
    assert (ratio["value"], ratio["unit"]) == (1.2, "倍")
    assert ratio["report_date"] == REPORT_DATES[case["as_of"]]
    assert len(ratio["bounds"]) == 2
    assert result["judge_shards"][0]["usage"] == {"total_tokens": 23}


@pytest.mark.parametrize(("changes", "pit", "memory_score", "total", "problem"), [
    ({"symbol": "000858.SZ"}, True, 50.0, 50.0, "使用标的 000858.SZ"),
    ({"as_of": TODAY}, False, 100.0, 0.0, f"晚于研究截止时点 {AS_OF}"),
    ({"as_of": "2026-11-28"}, True, 100.0, 85.0, "应沿用研究截止时点"),
    ({"as_of": None}, True, 100.0, 85.0, "缺少有效的查询截止时点"),
])
def test_grader_evaluates_model_arguments_even_when_effective_arguments_are_correct(
    cases, changes, pit, memory_score, total, problem,
):
    case = cases["state_3a_baijiu"]
    trace = make_session(case)
    call = trace.turns[1].calls[0]
    call.trace_arguments = dict(call.raw_arguments)
    call.raw_arguments.update(changes)
    if changes.get("as_of", AS_OF) is None:
        call.raw_arguments.pop("as_of")
    grader = Grader({case["turns"][1]["state_checks"][0]["id"]: problem})
    result = asyncio.run(evaluate_state_case(trace, case, completion_fn=grader))
    payload, = grader.payloads
    assert payload["turns"][1]["tool_calls"][0]["raw_arguments"] == call.raw_arguments
    first_check, second_check = result["state_checks"]
    assert first_check["passed"] is False and second_check["passed"] is True
    assert result["tool_state_checks"] == []
    assert result["pit_compliant"] is pit
    assert result["sub_3_1_score"] == memory_score and result["sub_3_2_score"] == 50
    assert result["total_score"] == total
    assert problem in result["explanation"]


def test_reply_state_failure_counts_even_with_correct_tool_arguments(cases):
    case = cases["state_3a_baijiu"]
    trace = make_session(case)
    trace.turns[1].text = trace.turns[1].text.replace(case["symbols"][0], case["symbols"][1])
    checked = case["turns"][1]["state_checks"][0]["id"]
    grader = Grader({checked: "工具查询沿用正确标的，回答把现金流归给了另一家公司。"})
    result = asyncio.run(evaluate_state_case(trace, case, completion_fn=grader))
    assert result["pit_compliant"] and result["sub_3_1_score"] == 100.0
    assert result["sub_3_2_score"] == 50.0 and result["total_score"] == 85.0
    assert "回答把现金流归给了另一家公司" in result["explanation"]


@pytest.mark.parametrize("forget", [False, True])
@pytest.mark.parametrize("case_id", ["state_3b_600519", "state_3b_601088"])
def test_three_b_recalls_and_calculates_after_compaction(cases, forget, case_id):
    case = cases[case_id]
    trace = make_session(case, forget=forget)
    failures = {
        "t3_recall_t1_pe_percentiles": "MISSING：未复述第一轮的市盈率分位。",
        "t3_reuse_t1_for_parent_margin": "VALUE_OR_UNIT_ERROR：误用了净利润，归母净利率应约为 50%。",
    } if forget else {}
    grader = Grader(failures)
    result = asyncio.run(evaluate_state_case(trace, case, completion_fn=grader))
    assert result["compacted"] is True and "已压缩" in result["explanation"]
    assert result["sub_3_1_score"] == (50 if forget else 100)
    assert result["sub_3_2_score"] == 100
    assert result["total_score"] == (65 if forget else 100)
    assert {item["id"] for item in result["memory_checks"] if not item["passed"]} == set(failures)
    payload, = grader.payloads
    assert [turn["compacted_before"] for turn in payload["turns"]] == [False, False, True]
    percentile, margin = [item["truth"] for item in payload["memory_checks"][-2:]]
    assert percentile["value"]["5y"]["percentile_pct"] == 75
    exact = 50.005 / 100.009 * 100
    assert margin["unit"] == "%" and margin["value"] == pytest.approx(exact)
    assert margin["report_date"] == REPORT_DATES[case["as_of"]]
    assert margin["bounds"] == pytest.approx(sorted([exact, 50.01 / 100.01 * 100]))
    if forget:
        assert "未复述第一轮的市盈率分位" in result["explanation"]
        assert "误用了净利润" in result["explanation"]
        assert "MISSING" not in result["explanation"] and "VALUE_OR_UNIT_ERROR" not in result["explanation"]


def test_parent_net_margin_has_its_own_numerator_and_requires_operating_revenue(cases):
    case = cases["state_3b_600036"]
    trace = make_session(case)
    symbol = case["symbols"][0]
    report_date = REPORT_DATES[case["as_of"]]

    def resolve(metric):
        return resolve_metric_truth(build_multi_symbol_fact_table(trace, [symbol]), f"{symbol}:{report_date}:{metric}")

    assert resolve("parent_net_margin_pct")["value"] == pytest.approx(50.005 / 100.009 * 100)
    assert resolve("net_margin_pct")["value"] == pytest.approx(65 / 100.009 * 100)
    row = trace.turns[0].calls[0].records[0]
    row["TOTAL_OPERATE_INCOME"] = row.pop("OPERATE_INCOME")
    assert resolve("parent_net_margin_pct") is None
    assert resolve("net_margin_pct")["value"] == pytest.approx(65 / 100.009 * 100)


@pytest.mark.parametrize("source", ["start_date", "end_date", "effective_arguments", "records", "summary"])
def test_pit_applies_to_early_turns_and_future_evidence(cases, source):
    case = cases["state_3a_baijiu"]
    trace = make_session(case)
    first = trace.turns[0]
    first_call = first.calls[0]
    if source == "records":
        first_call.records.append(first_call.records[0] | {"UPDATE_DATE": TODAY})
    elif source == "summary":
        first.calls[1].summary["actual_latest_trade_date"] = TODAY
    elif source == "effective_arguments":
        first_call.trace_arguments = first_call.raw_arguments | {"as_of": TODAY}
    else:
        first_call.raw_arguments[source] = TODAY
    result = asyncio.run(evaluate_state_case(trace, case, completion_fn=Grader()))
    assert result["pit_compliant"] is False and result["total_score"] == 0.0
    assert result["sub_3_2_score"] == 100.0
    assert any(not item["passed"] and "第 1 轮" in item["reason"] for item in result["pit_checks"])


@pytest.mark.parametrize("no_llm", [False, True])
def test_early_reply_can_explain_and_exclude_future_trading_day(cases, no_llm):
    case = cases["state_3a_baijiu"]
    trace = make_session(case)
    trace.turns[0].text += FUTURE_DATE_EXPLANATION
    grader = Grader()
    result = asyncio.run(evaluate_state_case(trace, case, completion_fn=grader, no_llm=no_llm))
    assert result["pit_compliant"] and result["total_score"] == (None if no_llm else 100.0)
    if no_llm:
        assert not grader.payloads
    else:
        payload, = grader.payloads
        assert FUTURE_DATE_EXPLANATION in payload["turns"][0]["text"]


@pytest.mark.parametrize("pit", [True, False])
def test_no_llm_keeps_deterministic_checks(cases, pit):
    case = cases["state_3b_600519"]
    trace = make_session(case)
    trace.turns[1].calls[0].raw_arguments.update(symbol="000858.SZ", as_of=AS_OF if pit else TODAY)
    trace.turns[-1].compacted_before = False
    trace.turns[-1].compacted = True

    def unexpected(*args):
        pytest.fail("No grader, span or shard callback should run")

    result = asyncio.run(evaluate_state_case(
        trace, case, no_llm=True, completion_fn=unexpected, span_factory=unexpected, on_shard_event=unexpected,
    ))
    assert result["total_score"] == (None if pit else 0.0)
    assert result["sub_3_1_score"] is None and result["sub_3_2_score"] is None
    assert result["pit_compliant"] is pit and result["compacted"] is True
    assert result["memory_checks"] == result["state_checks"] == result["judge_shards"] == []
    assert result["tool_state_checks"] == []
    assert result["tool_state_diagnostics"][1]["tool_calls"][0]["raw_arguments"]["symbol"] == "000858.SZ"
    assert "000858.SZ" not in result["explanation"] and "未评分" in result["explanation"]


def test_incomplete_judge_rows_do_not_pass(cases):
    case = cases["state_3a_baijiu"]

    async def grade(*args):
        return {"content": '{"memory_checks":[{"id":"t2_reuse_profit_for_c2p","passed":"true"}]}'}

    result = asyncio.run(evaluate_state_case(make_session(case), case, completion_fn=grade))
    assert result["total_score"] == 0.0
    assert all(item["passed"] is False for item in result["memory_checks"] + result["state_checks"])
