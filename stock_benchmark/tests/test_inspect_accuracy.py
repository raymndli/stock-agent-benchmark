import json
from collections import Counter
from pathlib import Path
from textwrap import dedent

import pytest
from inspect_ai import eval
from inspect_ai.event import ModelEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from jsonschema import Draft202012Validator, FormatChecker

import inspect_eval
from eval_judge import accuracy_judge, load_session_trace
from inspect_eval import DEFAULT_ACCURACY_CASES, load_multiturn_dataset, stock_accuracy, stock_accuracy_replay

AS_OF = "2026-11-29"
AUGUST_CUTOFF = "2026-08-31"
REPORT_DATES = {AS_OF: "2026-09-30", AUGUST_CUTOFF: "2026-06-30"}
PRICE_STARTS = {AS_OF: "2026-08-29", AUGUST_CUTOFF: "2026-05-31"}
# Wider tool query start, first trading day within the requested window, and last trading day.
PRICE_EVIDENCE = {
    AS_OF: ("2026-07-29", "2026-08-31", "2026-11-27"),
    AUGUST_CUTOFF: ("2026-05-29", "2026-06-01", "2026-08-31"),
}
SHENHUA_CASE = "acc_2b_601088"
ROUNDING_CASE = "acc_2b_300750"
ROUNDING_EXPRESSION = "646.2675 - 454.0296 = 192.2378"
FUTURE_DATE_EXPLANATION = ("下一交易日为 2026-11-30，本报告不使用该日数据。"
                           "若将实际最新交易日写为 2026-11-30，就会超出截止日期。")
FACTORS = {
    "600519.SH": 5, "688981.SH": 7, "000002.SZ": 1, "601088.SH": 6,
    "300750.SZ": 4, "600036.SH": 3, "000858.SZ": 2, "688041.SH": 8, "600030.SH": 9,
}
SCORE_KEYS = ("total_score", "sub_2_1_score", "sub_2_2_score", "sub_2_3_score", "pit_compliant")
CROSS_METRICS = ["pe_ttm_diff", "parent_netprofit_ratio", "operate_income_ratio", "period_change_diff_pp"]
CURATED_CASES = {
    "acc_2a_600519": ["600519.SH"],
    "acc_2a_688981": ["688981.SH"],
    "acc_2a_000002": ["000002.SZ"],
    SHENHUA_CASE: ["601088.SH"],
    "acc_2b_300750": ["300750.SZ"],
    "acc_2b_600036": ["600036.SH"],
    "acc_2c_baijiu": ["600519.SH", "000858.SZ"],
    "acc_2c_star": ["688981.SH", "688041.SH"],
    "acc_2c_cross_broker": ["600030.SH", "300750.SZ"],
}
PIT_FAILURE = "acc_2b_600036"


def test_accuracy_dataset_schema_and_single_turn_contract():
    nonempty = {"type": "string", "minLength": 1}
    symbol = {"type": "string", "pattern": r"^\d{6}\.(?:SH|SZ)$"}
    metric_ref = {
        "type": "string",
        "pattern": (
            r"^\d{6}\.(?:SH|SZ):(?:"
            r"2026Q[23]_single:PARENT_NETPROFIT(?:_YOY)?|"
            r"2026-(?:06-30|09-30):(?:OPERATE_INCOME|PARENT_NETPROFIT|cash_to_profit_ratio|gross_margin_pct|debt_to_assets_pct)|"
            r"valuation:pe_ttm(?:_percentiles)?|prices:(?:period_change_pct|excess_pct_points_hs300))$"
        ),
    }
    properties = {
        "case_id": nonempty,
        "category": {"enum": ["2-A", "2-B", "2-C"]},
        "symbols": {"type": "array", "uniqueItems": True, "items": symbol},
        "as_of": {"type": "string", "format": "date"},
        "description": nonempty,
        "prompt": nonempty,
        "mandatory_mode": {"enum": ["full_15", "custom_rubrics"]},
        "rubrics": {"type": "array", "items": {
            "type": "object", "required": ["id", "criterion"], "additionalProperties": False,
            "properties": {"id": nonempty, "criterion": nonempty},
        }},
        "expected_metrics": {"type": "array", "uniqueItems": True, "items": metric_ref},
        "cross_stock_metrics": {"type": "array", "uniqueItems": True, "items": {"enum": CROSS_METRICS}},
        "mock_config": {"type": "object"},
    }
    cases = json.loads(DEFAULT_ACCURACY_CASES.read_text(encoding="utf-8"))
    Draft202012Validator({
        "type": "array", "minItems": 9, "maxItems": 9,
        "items": {"type": "object", "required": list(properties), "additionalProperties": False,
                  "properties": properties | {"price_window": {
                      "type": "object", "required": ["start_date", "end_date"], "additionalProperties": False,
                      "properties": {key: properties["as_of"] for key in ("start_date", "end_date")},
                  }}},
    }, format_checker=FormatChecker()).validate(cases)
    assert {case["case_id"] for case in cases} == CURATED_CASES.keys()
    assert Counter(case["category"] for case in cases) == {"2-A": 3, "2-B": 3, "2-C": 3}
    dataset = load_multiturn_dataset(DEFAULT_ACCURACY_CASES)
    for case, sample in zip(cases, dataset, strict=True):
        assert sample.id == case["case_id"] and sample.metadata == case
        assert sample.input == case["prompt"] and sample.target == ""
        assert sample.id.split("_")[1] == case["category"].lower().replace("-", "")
        assert case["symbols"] == CURATED_CASES[sample.id]
        as_of = AUGUST_CUTOFF if sample.id == SHENHUA_CASE else AS_OF
        report_date = REPORT_DATES[as_of]
        assert case["as_of"] == as_of and as_of in sample.input
        assert all(symbol in sample.input for symbol in case["symbols"])
        assert case["description"].strip() and case["mock_config"] == {}
        rubrics = case["rubrics"]
        assert len({item["id"] for item in rubrics}) == len(rubrics)
        assert all(item["criterion"].strip() for item in rubrics)
        refs = case["expected_metrics"]
        if case["category"] == "2-A":
            assert case["mandatory_mode"] == "full_15"
            assert not rubrics and not refs
            assert "price_window" not in case
        else:
            assert case["mandatory_mode"] == "custom_rubrics"
            assert rubrics and {ref.split(":")[0] for ref in refs} == set(case["symbols"])
            assert case["price_window"] == {"start_date": PRICE_STARTS[as_of], "end_date": as_of}
            window = f"{PRICE_STARTS[as_of]} 至 {as_of}"
            assert window in sample.input and "首个和最后一个实际交易日" in sample.input
            assert any(window in item["criterion"] for item in rubrics)
            assert all("近 3 个月" not in text for text in [sample.input, *(item["criterion"] for item in rubrics)])
        if sample.id == SHENHUA_CASE:
            assert refs == [f"601088.SH:{metric}" for metric in (
                "2026Q2_single:PARENT_NETPROFIT", "2026Q2_single:PARENT_NETPROFIT_YOY",
                f"{report_date}:cash_to_profit_ratio", f"{report_date}:gross_margin_pct",
                "prices:excess_pct_points_hs300",
            )]
        if case["category"] == "2-C":
            assert set(refs) == {f"{symbol}:{metric}" for symbol in case["symbols"] for metric in (
                f"{report_date}:OPERATE_INCOME", f"{report_date}:PARENT_NETPROFIT",
                "valuation:pe_ttm", "valuation:pe_ttm_percentiles", "prices:period_change_pct",
            )}
        if sample.id == "acc_2c_star":
            valuation = next(item["criterion"] for item in rubrics if item["id"] == "valuation_comparison")
            assert "2022 年上市" in valuation and "5 年样本不足" in valuation
        if sample.id == "acc_2c_cross_broker":
            scope = next(item["criterion"] for item in rubrics if item["id"] == "industry_scope")
            assert all(term in scope for term in ("券商营业收入", "净资本", "传统毛利率", "制造业营业收入"))
        assert case["cross_stock_metrics"] == (CROSS_METRICS if case["category"] == "2-C" else [])


@pytest.fixture(autouse=True)
def _inspect_data_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _unexpected_live_call(*args, **kwargs):
    pytest.fail("The accuracy test attempted to start a live agent or grader")


@pytest.fixture
def fake_pi(tmp_path, monkeypatch):
    executable = tmp_path / "fake-pi"
    plan_path = tmp_path / "pi-plan.json"
    monkeypatch.setenv("TEST_ACCURACY_PI_PLAN", str(plan_path))
    monkeypatch.setenv("STOCK_SYMBOL", "INHERITED")
    monkeypatch.setenv("STOCK_AS_OF", "2000-01-01")
    executable.write_text(dedent(r'''
        #!/usr/bin/env python3
        import json
        import os
        import sys
        from pathlib import Path

        assert sys.argv[sys.argv.index("--mode") + 1] == "rpc"
        assert "STOCK_SYMBOL" not in os.environ and "STOCK_AS_OF" not in os.environ
        assert os.environ["STOCK_ENABLE_EXTERNAL_MCP"] == os.environ["STOCK_STRICT_AS_OF"] == "0"
        assert os.environ["EVAL_PROVIDER_MODE"] == "stub"
        assert json.loads(os.environ["EVAL_MOCK_CONFIG"]) == {}
        plan = json.loads(Path(os.environ["TEST_ACCURACY_PI_PLAN"]).read_text())
        trace_path = Path(os.environ["EVAL_TRACE_LOG_PATH"])
        run_id = os.environ["EVAL_RUN_ID"]

        def send(kind, **data):
            print(json.dumps({"type": kind, **data}, ensure_ascii=False), flush=True)

        command = json.loads(sys.stdin.readline())
        assert command["type"] == "prompt"
        case = plan[command["message"]]
        send("response", id=command["id"], command="prompt", success=True, data={"disposition": "started"})
        send("agent_start")
        send("turn_start")
        with trace_path.open("a", encoding="utf-8") as stream:
            for number, call in enumerate(case["calls"], 1):
                tool, arguments, evidence = call
                ids = {"toolCallId": f"call-{number}", "toolName": "mcp__stock_eval_proxy__" + tool}
                proxy_id = f"proxy-{number}"
                response = {
                    "status": "ok", "source": "stub", "warnings": [],
                    "meta": {"run_id": run_id, "tool_call_id": proxy_id}, **evidence,
                }
                stream.write(json.dumps({
                    "run_id": run_id, "tool_call_id": proxy_id, "tool_name": tool,
                    "arguments": arguments, "filtered_response": response,
                }) + "\n")
                content = [{"type": "text", "text": json.dumps(response, ensure_ascii=False)}]
                send("tool_execution_start", **ids, args=arguments)
                send("tool_execution_end", **ids, result={"content": content, "structuredContent": response},
                     isError=False)
        send("message_end", message={
            "role": "assistant", "content": [{"type": "text", "text": case["answer"]}], "stopReason": "stop",
        })
        send("agent_settled")
        assert not sys.stdin.readline(), "an accuracy case must send exactly one user prompt"
    ''').lstrip(), encoding="utf-8")
    executable.chmod(0o755)
    return executable, plan_path


def _pi_plan(case):
    calls, statements = [], []
    as_of = case["as_of"]
    report_date = REPORT_DATES[as_of]
    wide_start, window_start, trade_date = PRICE_EVIDENCE[as_of]
    if as_of == AUGUST_CUTOFF:
        cumulative_profits = [(report_date, 30), ("2026-03-31", 18), ("2025-06-30", 25), ("2025-03-31", 10)]
        period = "上半年"
    else:
        cumulative_profits = [(report_date, 50), ("2026-06-30", 30), ("2025-09-30", 40), ("2025-06-30", 25)]
        period = "前三季度"
    for symbol in case["symbols"]:
        factor = FACTORS[symbol]
        args = {"symbol": symbol, "as_of": as_of}
        income = [
            {"report_date": day, "statement": "income", "period_type": "cumulative", "AMOUNT_UNIT": "亿元",
             "PARENT_NETPROFIT": profit * factor, "OPERATE_INCOME": 200 * factor, "OPERATE_COST": 80 * factor}
            for day, profit in cumulative_profits
        ]
        bank = {"ORG_TYPE": "银行"} if symbol == "600036.SH" else {}
        window = {"window_start_date": wide_start, "window_end_date": trade_date}
        price_args = args | {"start_date": wide_start, "adjust": "qfq"}
        if case["case_id"] == PIT_FAILURE:
            price_args["end_date"] = "2026-11-30"
        calls.extend([
            ["get_financials", args | {"statement": "all"}, {"records": [
                *(row | bank for row in income),
                {"statement": "balance", "report_date": report_date, "period_type": "cumulative",
                 "TOTAL_ASSETS": 1000, "TOTAL_LIABILITIES": 400},
                {"statement": "cashflow", "report_date": report_date, "period_type": "cumulative",
                 "AMOUNT_UNIT": "亿元", "NETCASH_OPERATE": 50 * factor},
            ]}],
            ["get_prices", price_args, {"records": [
                {"trade_date": day, "close": close}
                for day, close in [(wide_start, 80), (window_start, 100), (trade_date, 100 + 2 * factor)]
            ], "summary": window | {
                "actual_latest_trade_date": trade_date, "adjust": "qfq",
                "period_change_pct": (100 + 2 * factor - 80) / 80 * 100,
            }}],
            ["get_market_context", args | {"start_date": wide_start}, {"records": [
                {"trade_date": day, "close": close, "index_code": "000300.SH"}
                for day, close in [(wide_start, 500), (window_start, 100), (trade_date, 103)]
            ], "summary": {
                "benchmarks": [window | {"index_code": "000300.SH", "period_change_pct": -79.4}],
            }}],
            ["get_valuation", args, {"records": [], "summary": {
                "actual_latest_trade_date": trade_date, "latest": {"pe_ttm": 10 * factor},
                "history_percentiles": {"pe_ttm": {term: {"percentile_pct": 25 * i}
                                                  for i, term in enumerate(["1y", "3y", "5y"], 1)}},
            }}],
        ])
        statements.append(f"{symbol} {period}归母净利润为 {income[0]['PARENT_NETPROFIT']} 亿元。")
    if case["case_id"] == ROUNDING_CASE:
        statements.append(f"金额换算后，单季利润算式为 {ROUNDING_EXPRESSION} 亿元。")
        statements.append(FUTURE_DATE_EXPLANATION)
    return {"calls": calls, "answer": "\n".join(statements)}


def _grade(input, tools, tool_choice, config):
    assert config.reasoning_effort == "medium"
    assert config.extra_body["response_format"] == {"type": "json_object"}
    assert [message.role for message in input] == ["system", "user"]
    payload = json.loads(input[1].content)
    if "rubrics" not in payload:
        result = {
            "track_a": [{"id": row["item_id"], "status": "PASS"} for row in payload.get("mandatory_items", [])],
            "track_b": [{"id": row["id"], "verdict": "OK"} for row in payload.get("numeric_sentences", [])],
        }
    else:
        assert payload["shard_id"] == "case_review"
        as_of = payload["as_of"]
        _, window_start, trade_date = PRICE_EVIDENCE[as_of]
        if payload["rubrics"]:
            assert payload["symbols"] == list(payload["by_symbol"])
            for symbol, facts in payload["by_symbol"].items():
                assert facts["valuation_gt"]["snapshot"]["pe_ttm"] == 10 * FACTORS[symbol]
        if ROUNDING_EXPRESSION in payload["report_text"]:
            hint, = payload["arithmetic_hints"]
            assert hint["expression"].startswith(ROUNDING_EXPRESSION)
            assert FUTURE_DATE_EXPLANATION in payload["report_text"]
            assert {hint["code"] for hint in payload["rule_hints"]} == {"TRADE_DATE_AFTER_AS_OF"}
        result = {
            output: [{"id": row["id"], "passed": True, "reason": "与可见证据一致。"}
                     for row in payload.get(key, [])]
            for key, output in (
                ("numeric_sentences", "sentence_checks"), ("rubrics", "rubric_checks"),
                ("metric_checks", "metric_checks"), ("scope_checks", "scope_checks"),
            )
        }
        for task, check in zip(payload.get("metric_checks", []), result["metric_checks"], strict=True):
            truth = task["truth"]
            assert truth is not None, task["id"]
            value = truth["value"]
            if as_of == AUGUST_CUTOFF and ":prices:" not in task["id"]:
                assert truth["report_date"] == REPORT_DATES[as_of]
                _, period, metric = task["id"].split(":")
                assert truth["period_type"] == ("single_quarter" if period == "2026Q2_single" else "cumulative")
                expected = {"PARENT_NETPROFIT": 72, "PARENT_NETPROFIT_YOY": -20,
                            "cash_to_profit_ratio": 5 / 3, "gross_margin_pct": 60}
                assert value == pytest.approx(expected[metric])
            if ":prices:" in task["id"] or task["id"] == "cross:period_change_diff_pp":
                assert (truth["window_start_date"], truth["window_end_date"]) == (window_start, trade_date)
                if task["id"].startswith("cross:"):
                    first, second = payload["symbols"]
                    assert value == 2 * (FACTORS[first] - FACTORS[second])
                else:
                    factor = FACTORS[task["id"].split(":")[0]]
                    assert value == 2 * factor - (3 if task["id"].endswith("_hs300") else 0)
            if isinstance(value, dict):
                value = {period: row["percentile_pct"] for period, row in value.items()}
            check.update(reported_value=value, unit=truth["unit"])
    output = ModelOutput.from_content("mockllm/accuracy-grader", json.dumps(result, ensure_ascii=False))
    output.usage = ModelUsage(input_tokens=20, output_tokens=5, total_tokens=25)
    return output


def _eval(task, directory, grader=None):
    roles = {"grader": grader} if grader is not None else None
    log, = eval(task, model="none/none", model_roles=roles, log_dir=str(directory), display="none", max_samples=3)
    assert log.status == "success", log.error
    return read_eval_log(log.location)


@pytest.mark.parametrize("proxy_tools", [None, ("get_prices", "calculate")])
def test_stock_accuracy_passes_the_tool_allowlist_and_case_overrides(tmp_path, monkeypatch, proxy_tools):
    selected = {}
    turns = inspect_eval.pi_agent.TurnResult

    class Session:
        def __init__(self, *, proxy_tools=None, **kwargs):
            self.proxy_tools = proxy_tools

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def ask(self, prompt, *, timeout_seconds):
            selected[prompt] = tuple(self.proxy_tools)
            return turns(1, prompt, "完成", [], [], {}, False, [], "stop", None, None, 0)

    monkeypatch.setattr(inspect_eval.pi_agent, "PiStockSession", Session)
    default = {"case_id": "default", "prompt": "default", "category": "2-B", "as_of": AS_OF,
               "symbols": ["600519.SH"], "mandatory_mode": "custom_rubrics"}
    override = {**default, "case_id": "override", "prompt": "override", "proxy_tools": ["get_macro_industry"]}
    empty = {**default, "case_id": "empty", "prompt": "empty", "proxy_tools": []}
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([default, override, empty]), encoding="utf-8")

    _eval(stock_accuracy(cases, tmp_path / "output", no_llm=True, proxy_tools=proxy_tools), tmp_path / "eval")
    assert selected == {
        "default": inspect_eval.CORE_SIX_TOOLS if proxy_tools is None else proxy_tools,
        "override": ("get_macro_industry",),
        "empty": (),
    }


@pytest.fixture
def accuracy_run(tmp_path, fake_pi, monkeypatch):
    executable, plan_path = fake_pi
    cases = json.loads(DEFAULT_ACCURACY_CASES.read_text(encoding="utf-8"))
    plan_path.write_text(json.dumps({case["prompt"]: _pi_plan(case) for case in cases}), encoding="utf-8")
    monkeypatch.setattr(inspect_eval.inspect_bridge, "LocalOpenAIBridgeServer", _unexpected_live_call)
    monkeypatch.setattr(accuracy_judge, "_default_completion", _unexpected_live_call)
    grader = get_model("mockllm/accuracy-grader", custom_outputs=_grade, memoize=False)
    output = tmp_path / "output"
    task = stock_accuracy(output_dir=output, pi_bin=executable, provider_mode="stub", judge_thinking="medium")
    return _eval(task, tmp_path / "eval", grader), output, grader


def _category_means(log):
    metrics = {score.name: score.metrics for score in log.results.scores}
    assert set(metrics) == set(SCORE_KEYS)
    assert all({"mean", "stderr"} <= axis.keys() for axis in metrics.values())
    return {metric.name: metric.value for metric in metrics["total_score"].values()
            if metric.group == "category_mean"}


def test_stock_accuracy_with_fake_pi_and_inspect_grader(accuracy_run):
    log, output, grader = accuracy_run
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert len(rows) == len(log.samples) == len(CURATED_CASES)
    by_id = {row["case_id"]: row for row in rows}
    assert [column.id for column in log.eval.viewer.task_samples_view.columns][-len(SCORE_KEYS):] == [
        f"score__stock_accuracy_scorer__{key}" for key in SCORE_KEYS
    ]
    for sample in log.samples:
        row = by_id[sample.id]
        assert row == sample.store["run_result"] and row["status"] == "completed"
        trace = load_session_trace(Path(row["session_trace_path"]))
        turn, = trace.turns
        assert turn.prompt == sample.input and turn.turn_index == 1
        assert trace.as_of == row["as_of"] and {call.raw_arguments["as_of"] for call in turn.calls} == {row["as_of"]}
        assert {call.raw_arguments["symbol"] for call in turn.calls} == set(row["symbols"])
        score = sample.scores["stock_accuracy_scorer"]
        assert score.answer == sample.output.completion == row["final_answer"]
        assert score.explanation.startswith(f"【{row['category']}】")
        assert score.metadata["judge_status"] == "ok", score.metadata["error_message"]
        assert score.metadata["category"] == row["category"]
        if sample.id == ROUNDING_CASE:
            assert score.metadata["arithmetic_hints"] and score.metadata["rule_checks"] == []
        check_ids = row["case"]["expected_metrics"] + [f"cross:{ref}" for ref in row["case"]["cross_stock_metrics"]]
        assert [check["id"] for check in score.metadata["metric_checks"]] == check_ids
        mandatory_checks = score.metadata["mandatory_checks"]
        if row["category"] == "2-A":
            assert len(mandatory_checks) == 15
        else:
            assert [check["id"] for check in mandatory_checks] == [item["id"] for item in row["case"]["rubrics"]]
        pit = sample.id != PIT_FAILURE
        assert score.value == {
            "total_score": 100.0 if pit else 0.0, "sub_2_1_score": 100.0, "sub_2_2_score": 100.0,
            "sub_2_3_score": 100.0, "pit_compliant": float(pit),
        }
        if not pit:
            assert "2026-11-30 晚于允许的截止日期" in score.explanation
        spans = {event.id: event for event in sample.events if isinstance(event, SpanBeginEvent)}
        ended = {event.id for event in sample.events if isinstance(event, SpanEndEvent)}
        assert [event.name for event in spans.values() if event.type == "turn"] == ["turn_1"]
        judge_span, = [event for event in spans.values() if event.name == "stock_accuracy_judge"]
        assert judge_span.type == "scorer" and judge_span.id in ended
        model_calls = [event for event in sample.events if isinstance(event, ModelEvent)]
        assert model_calls and all(event.model == str(grader) and event.role == "grader" for event in model_calls)
        assert all(spans[event.span_id].type == "judge_shard" for event in model_calls)
        if row["category"] != "2-A":
            call, = model_calls
            assert spans[call.span_id].name == "shard:case_review"
    assert _category_means(log) == pytest.approx({"2-A": 100.0, "2-B": 200 / 3, "2-C": 100.0})


def test_stock_accuracy_replay_from_saved_traces(accuracy_run, tmp_path, monkeypatch):
    log, output, grader = accuracy_run
    monkeypatch.setattr(inspect_eval.pi_agent, "PiStockSession", _unexpected_live_call)
    results = output / "results.jsonl"
    original = results.read_bytes()
    for row in map(json.loads, original.splitlines()):
        Path(row["pi_events_path"]).unlink()
        Path(row["proxy_trace_path"]).unlink()

    live, = [sample for sample in log.samples if sample.id == "acc_2c_baijiu"]
    replay_log = _eval(stock_accuracy_replay(
        results, case_id=live.id, run_id=live.metadata["run_id"], limit=1, judge_thinking="medium",
    ), tmp_path / "replay", grader)
    replay, = replay_log.samples
    assert replay.id == live.metadata["run_id"]
    assert [(message.role, message.content) for message in replay.messages] == [
        (message.role, message.content) for message in live.messages
    ]
    live_score = live.scores["stock_accuracy_scorer"]
    replay_score = replay.scores["stock_accuracy_scorer"]
    assert (replay_score.value, replay_score.answer, replay_score.explanation) == (
        live_score.value, live_score.answer, live_score.explanation,
    )
    assert replay_score.metadata["metric_checks"] == live_score.metadata["metric_checks"]
    assert replay_log.eval.viewer == log.eval.viewer
    assert _category_means(replay_log) == {"2-C": 100.0}

    monkeypatch.setattr(inspect_eval, "_resolve_inspect_grader", _unexpected_live_call)
    offline_log = _eval(stock_accuracy_replay(output, no_llm=True), tmp_path / "offline")
    assert len(offline_log.samples) == len(log.samples)
    for sample in offline_log.samples:
        pit = sample.metadata["case_id"] != PIT_FAILURE
        score = sample.scores["stock_accuracy_scorer"]
        assert score.value == {
            "total_score": None if pit else 0.0, "sub_2_1_score": None, "sub_2_2_score": None,
            "sub_2_3_score": None, "pit_compliant": float(pit),
        }
        assert score.metadata["judge_shards"] == [] and score.metadata["pit_checks"]
        if sample.metadata["case_id"] == ROUNDING_CASE:
            assert score.metadata["arithmetic_hints"] and score.metadata["rule_checks"] == []
            assert ROUNDING_EXPRESSION not in score.explanation
            assert "2026-11-30" not in score.explanation
        assert not any(isinstance(event, ModelEvent) for event in sample.events)
    assert _category_means(offline_log) == {"2-B": 0.0}
    assert results.read_bytes() == original
