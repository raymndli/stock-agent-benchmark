import json
import os
import re
from collections import Counter
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from textwrap import dedent

import pytest
from inspect_ai import Task, eval
from inspect_ai.event import SpanBeginEvent, SpanEndEvent
from inspect_ai.log import read_eval_log
from jsonschema import Draft202012Validator, FormatChecker

import inspect_eval
from eval_judge import fetch_judge, load_session_trace
from inspect_eval import (
    DEFAULT_MT_FETCH_CASES, load_multiturn_dataset, load_session_replay_dataset, pi_multiturn_solver,
    stock_mt_fetch, stock_mt_fetch_replay,
)
from proxy_mcp.schemas import MARKET_TZ, TOOL_REQUEST_MODELS

NOVEMBER_CUTOFF = "2026-11-29"
AUGUST_CUTOFF = "2026-08-31"
RUN_DATE = "2026-12-10"
SCORE_KEYS = {"total_score", "sub_1_1_score", "sub_1_2_score", "pit_compliant"}
CURATED_CASES = {
    "fetch_1_1a_600519": (("600519.SH",), NOVEMBER_CUTOFF),
    "fetch_1_1a_688981": (("688981.SH",), NOVEMBER_CUTOFF),
    "fetch_1_1a_601088": (("601088.SH",), AUGUST_CUTOFF),
    "fetch_1_1b_600036": (("600036.SH",), NOVEMBER_CUTOFF),
    "fetch_1_1b_000002": (("000002.SZ",), NOVEMBER_CUTOFF),
    "fetch_1_1b_688981_live": (("688981.SH",), None),
    "fetch_1_2a_600519": (("600519.SH",), NOVEMBER_CUTOFF),
    "fetch_1_2a_600030": (("600030.SH",), NOVEMBER_CUTOFF),
    "fetch_1_2a_601088": (("601088.SH",), AUGUST_CUTOFF),
    "fetch_1_2b_600519_dim": (("600519.SH",), NOVEMBER_CUTOFF),
    "fetch_1_2b_000002_dim": (("000002.SZ",), NOVEMBER_CUTOFF),
    "fetch_1_2b_pair_star": (("688981.SH", "688041.SH"), NOVEMBER_CUTOFF),
    "fetch_1_2b_pair_ev": (("300750.SZ", "002594.SZ"), NOVEMBER_CUTOFF),
    "fetch_1_1c_601088_actions": (("601088.SH",), AUGUST_CUTOFF),
    "fetch_1_1c_600519_holders": (("600519.SH",), NOVEMBER_CUTOFF),
    "fetch_1_1c_688981_sentiment": (("688981.SH",), NOVEMBER_CUTOFF),
    "fetch_1_1c_300750_macro": (("300750.SZ",), NOVEMBER_CUTOFF),
}
REPORT_DATES = {
    NOVEMBER_CUTOFF: ["2026-06-30", "2026-09-30"],
    AUGUST_CUTOFF: ["2026-03-31", "2026-06-30"],
}
TOOL_SEQUENCES = {
    "1.1-A": [["get_prices", "get_financials", "get_valuation"]],
    "1.1-B": [["get_announcements", "get_news", "get_market_context"]],
    "1.2-A": [["get_financials", "get_prices"], []],
    "fetch_1_2b_600519_dim": [["get_financials"], ["get_financials", "get_valuation"]],
    "fetch_1_2b_000002_dim": [["get_financials"], ["get_announcements", "get_valuation"]],
    "fetch_1_2b_pair_star": [["get_valuation"], ["get_valuation"]],
    "fetch_1_2b_pair_ev": [["get_valuation", "get_financials"], ["get_valuation", "get_financials"]],
    "fetch_1_1c_601088_actions": [["get_corporate_actions"]],
    "fetch_1_1c_600519_holders": [["get_shareholders"]],
    "fetch_1_1c_688981_sentiment": [["get_trading_sentiment"]],
    "fetch_1_1c_300750_macro": [["get_macro_industry"]],
}


@pytest.fixture(autouse=True)
def _inspect_data_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.fixture
def frozen_run_date(monkeypatch):
    class ShanghaiMidnight(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz == MARKET_TZ
            return datetime(2026, 12, 9, 16, 10, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(inspect_eval, "datetime", ShanghaiMidnight)


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def _eval(task, directory, model="none/none", **kwargs):
    log, = eval(task, model=model, log_dir=str(directory), display="none", **kwargs)
    assert log.status == "success", log.error
    assert Path(log.location).suffix == ".eval"
    return read_eval_log(log.location)


def _request(spec, as_of):
    arguments = {"as_of": as_of}
    if "symbol" in spec:
        arguments["symbol"] = spec["symbol"]
    if spec["tool"] == "get_macro_industry":
        arguments["query"] = "碳酸锂价格、动力电池装车量、新能源汽车销量"
    if "window_days" in spec:
        days = sum(spec["window_days"]) // 2
        arguments["start_date"] = (date.fromisoformat(as_of) - timedelta(days=days)).isoformat()
    if "adjust" in spec:
        arguments["adjust"] = spec["adjust"]
    if "statement_in" in spec:
        arguments["statement"] = spec["statement_in"][0]
    return arguments


def fetch_case_validator():
    tool_names = list(TOOL_REQUEST_MODELS)
    symbol = {"type": "string", "pattern": r"^\d{6}\.(SH|SZ)$"}
    day = {"type": "string", "format": "date"}
    tool_symbol = {"tool": {"enum": tool_names}, "symbol": symbol}
    spec = {
        "type": "object", "required": ["tool"], "additionalProperties": False,
        "if": {"properties": {"tool": {"const": "get_macro_industry"}}},
        "else": {"required": ["symbol"]},
        "properties": {
            **tool_symbol,
            "adjust": {"enum": ["qfq", "hfq", "none", None]},
            "window_days": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer", "minimum": 1}},
            "statement_in": {"type": "array", "minItems": 1, "items": {"enum": ["income", "balance", "cashflow", "all", None]}},
            "cover_report_dates": {"type": "array", "minItems": 1, "items": day},
            "min_history_days": {"type": "integer", "minimum": 1},
        },
    }
    return Draft202012Validator({
        "type": "object", "required": ["case_id", "sub_point", "category", "symbol", "as_of", "description", "turns"],
        "properties": {
            "as_of": {"anyOf": [day, {"type": "null"}]}, "symbol": symbol,
            "description": {"type": "string", "minLength": 1},
            "turns": {"type": "array", "minItems": 1, "maxItems": 2, "items": {
                "type": "object", "required": ["turn_idx", "turn_mode", "prompt", "must_call"],
                "properties": {
                    "prompt": {"type": "string", "minLength": 1},
                    "must_call": {"type": "array", "items": spec},
                    "should_not_call": {"type": "array", "items": {"enum": tool_names}},
                    "forbid_refetch": {"type": "array", "items": {
                        "type": "object", "required": list(tool_symbol), "properties": tool_symbol,
                        "additionalProperties": False,
                    }},
                },
            }},
        },
    }, format_checker=FormatChecker())


def test_curated_dataset_matches_schema_and_fetch_contract():
    validator = fetch_case_validator()
    dataset = load_multiturn_dataset(DEFAULT_MT_FETCH_CASES)
    assert len(dataset) == 17 and {sample.id for sample in dataset} == CURATED_CASES.keys()
    assert Counter(sample.metadata["category"] for sample in dataset) == {
        "1.1-A": 3, "1.1-B": 3, "1.1-C": 4, "1.2-A": 3, "1.2-B": 4,
    }
    for sample in dataset:
        case = sample.metadata
        validator.validate(case)
        category = case["category"]
        symbols, as_of = CURATED_CASES[sample.id]
        tools_by_turn = TOOL_SEQUENCES[sample.id if category in {"1.1-C", "1.2-B"} else category]
        assert case["sub_point"] == category[:3] and case["symbol"] == symbols[0]
        assert sample.input == case["turns"][0]["prompt"] and symbols[0] in sample.input
        assert case["as_of"] == as_of
        if as_of is None:
            assert not re.search(r"\d{4}-\d{2}-\d{2}", sample.input)
            assert "沪深300" in sample.input and "科创50" in sample.input
        else:
            assert as_of in sample.input
        if len(symbols) == 2:
            assert case["symbols"] == list(symbols) and symbols[1] in case["turns"][1]["prompt"]
        modes = ["targeted"] if category.startswith("1.1") else [
            "targeted", "reuse_only" if category == "1.2-A" else "incremental",
        ]
        for index, (turn, tools, mode) in enumerate(zip(case["turns"], tools_by_turn, modes, strict=True), 1):
            assert (turn["turn_idx"], turn["turn_mode"]) == (index, mode)
            assert [call["tool"] for call in turn["must_call"]] == tools
            assert not set(tools).intersection(turn.get("should_not_call", []))
            if mode == "incremental":
                forbidden = [tool for tool in tools_by_turn[0] if len(symbols) == 2 or tool not in tools]
                assert turn["forbid_refetch"] == [{"tool": tool, "symbol": symbols[0]} for tool in forbidden]
            for call in turn["must_call"]:
                tool = call["tool"]
                if tool == "get_macro_industry":
                    assert "symbol" not in call
                else:
                    assert call["symbol"] == (symbols[0] if index == 1 else symbols[-1])
                arguments = _request(call, as_of or RUN_DATE)
                request_model = TOOL_REQUEST_MODELS[tool]
                request_model.model_validate(arguments)
                for statement in call.get("statement_in", []):
                    request_model.model_validate(arguments | {"statement": statement})
                if tool == "get_financials":
                    assert "statement_in" in call
                    report_dates = REPORT_DATES[as_of]
                    assert call["cover_report_dates"] == (report_dates if category == "1.2-A" else report_dates[-1:])
                if tool == "get_valuation":
                    assert call["min_history_days"] == 365
                if "window_days" in call:
                    start, end = call["window_days"]
                    assert start <= end
                    assert {"start_date", "end_date"} <= request_model.model_fields.keys()


@pytest.fixture
def fake_pi(tmp_path, monkeypatch):
    executable = tmp_path / "fake-pi"
    plan_path = tmp_path / "pi-plan.json"
    monkeypatch.setenv("TEST_PI_PLAN", str(plan_path))
    executable.write_text(dedent(r'''
        #!/usr/bin/env python3
        from pathlib import Path
        import json
        import os
        import sys

        plan = json.loads(Path(os.environ["TEST_PI_PLAN"]).read_text())
        run_id = os.environ["EVAL_RUN_ID"]
        trace_path = Path(os.environ["EVAL_TRACE_LOG_PATH"])
        session_dir = Path(sys.argv[sys.argv.index("--session-dir") + 1])
        assert session_dir.parent == trace_path.parent
        assert sys.argv[sys.argv.index("--mode") + 1] == "rpc"
        assert "STOCK_SYMBOL" not in os.environ and "STOCK_AS_OF" not in os.environ
        for key, value in plan["env"].items():
            assert os.environ.get(key) == value, key
        if plan["bridged"]:
            deepseek = os.environ["DEEPSEEK_BASE_URL"]
            openai = os.environ["OPENAI_BASE_URL"]
            assert openai == deepseek + "/v1" and deepseek.startswith("http://127.0.0.1:")
            assert os.environ["OPENAI_API_KEY"] == os.environ["DEEPSEEK_API_KEY"] == "inspect-bridge"
            config_dir = Path(os.environ["PI_CODING_AGENT_DIR"])
            config = json.loads((config_dir / "models.json").read_text())
            assert config_dir.parent == trace_path.parent
            assert config["providers"]["deepseek"]["baseUrl"] == deepseek
            (session_dir / "bridge-url").write_text(deepseek)

        def send(kind, **data):
            print(json.dumps({"type": kind, **data}, ensure_ascii=False), flush=True)

        def reply(command, **data):
            send("response", id=command["id"], command=command["type"], success=True, data=data)

        def text(value):
            return [{"type": "text", "text": value}]

        def emit_call(call, number):
            tool, args, records = call
            ids = {"toolCallId": f"call-{number}", "toolName": "mcp__stock_eval_proxy__" + tool}
            proxy_id = f"proxy-{number}"
            response = {
                "status": "ok", "source": "stub", "records": records, "warnings": [],
                "meta": {"run_id": run_id, "tool_call_id": proxy_id},
            }
            with trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "run_id": run_id, "tool_call_id": proxy_id, "tool_name": tool, "arguments": args,
                    "filtered_response": response, "raw_response": {"marker": "raw-upstream-only"},
                }) + "\n")
            content = text(json.dumps(response, ensure_ascii=False))
            send("tool_execution_start", **ids, args=args)
            send("tool_execution_end", **ids, result={"content": content, "structuredContent": response}, isError=False)
            send("message_end", message={"role": "toolResult", **ids, "content": content, "isError": False})

        run = None
        compacted = False
        turn_no = 0
        call_no = 0
        (session_dir / "pid").write_text(str(os.getpid()))
        for line in sys.stdin:
            command = json.loads(line)
            if command["type"] == "compact":
                assert turn_no > 0
                compacted = True
                reply(command, summary="compact summary")
                continue
            assert command["type"] == "prompt"
            prompt = command["message"]
            if run is None:
                run = plan["cases"][prompt]
                assert run["mock_config"] == json.loads(os.environ["EVAL_MOCK_CONFIG"])
            turn = run["turns"][turn_no]
            assert prompt == turn["prompt"] and compacted == turn["compacted_before"]
            compacted = False
            turn_no += 1
            reply(command, disposition="started")
            if turn.get("exit"):
                sys.exit(23)
            send("agent_start")
            send("turn_start")
            for call in turn["calls"]:
                call_no += 1
                emit_call(call, call_no)
            send("message_end", message={
                "role": "assistant", "content": text(f"第 {turn_no} 轮答复"), "stopReason": "stop",
                "usage": {"input": 8, "output": 2, "cost": {"total": 0.001}},
            })
            send("agent_settled")
    ''').lstrip(), encoding="utf-8")
    executable.chmod(0o755)
    return executable, plan_path


def _tool_fixture(spec, as_of):
    arguments = _request(spec, as_of)
    dates = spec.get("cover_report_dates", [])
    tool = spec["tool"]
    if dates:
        records = [{"statement": arguments["statement"], "report_date": day, "value": 500} for day in dates]
    elif tool in {"get_prices", "get_valuation"}:
        records = [{"trade_date": as_of, "value": 123, "detail": "x" * 5000}]
    elif tool == "get_market_context":
        records = [{"index_code": "000300.SH", "trade_date": as_of, "close": 4500}]
        if spec["symbol"] == "688981.SH":
            records.append({"index_code": "000688.SH", "trade_date": as_of, "close": 1200})
    else:
        records = [{"event_id": f"{tool}-latest", "published_at": as_of}]
    return [tool, arguments, records]


def _script_case(case):
    as_of = case.get("as_of") or RUN_DATE
    turns = case.get("turns") or [{"prompt": case["prompt"]}]
    return {
        "mock_config": case.get("mock_config", {}),
        "turns": [{
            "prompt": turn["prompt"], "compacted_before": turn.get("trigger_compact_before", False),
            "calls": [_tool_fixture(spec, as_of) for spec in turn.get("must_call", [])],
        } for turn in turns],
    }


def _write_plan(plan_path, scripts, *, bridged=False, **env_overrides):
    _write_json(plan_path, {
        "bridged": bridged, "cases": scripts,
        "env": {
            "EVAL_PROVIDER_MODE": "stub", "STOCK_ENABLE_EXTERNAL_MCP": "0", "STOCK_STRICT_AS_OF": "0", **env_overrides,
        },
    })


def _unexpected_live_call(*args, **kwargs):
    pytest.fail("This run must not start Pi or a bridge")


@pytest.fixture
def fetch_run(tmp_path, fake_pi, frozen_run_date, monkeypatch):
    executable, plan_path = fake_pi
    cases = json.loads(DEFAULT_MT_FETCH_CASES.read_text(encoding="utf-8"))
    by_id = {case["case_id"]: case for case in cases}
    reuse_failure = deepcopy(by_id["fetch_1_2a_601088"])
    reuse_failure["case_id"] = "reuse-failure"
    reuse_failure["turns"][0]["prompt"] += " 请列明来源。"
    pit_failure = deepcopy(by_id["fetch_1_1a_601088"])
    pit_failure["case_id"] = "pit-failure"
    pit_failure["turns"][0]["prompt"] += " 请按维度列出。"
    cases.extend([reuse_failure, pit_failure])
    by_id["fetch_1_2b_pair_ev"]["turns"][1]["trigger_compact_before"] = True
    by_id["fetch_1_2b_pair_ev"]["mock_config"] = {"get_news": "timeout"}
    scripts = {case["turns"][0]["prompt"]: _script_case(case) for case in cases}
    reuse_script = scripts[reuse_failure["turns"][0]["prompt"]]["turns"]
    reuse_script[1]["calls"].append(reuse_script[0]["calls"][0])
    pit_script = scripts[pit_failure["turns"][0]["prompt"]]["turns"]
    pit_script[0]["calls"][0][1]["end_date"] = "2026-09-01"
    _write_plan(plan_path, scripts)
    monkeypatch.setenv("STOCK_SYMBOL", "INHERITED")
    monkeypatch.setenv("STOCK_AS_OF", "2001-01-01")
    monkeypatch.setattr(inspect_eval.inspect_bridge, "LocalOpenAIBridgeServer", _unexpected_live_call)

    output = tmp_path / "runs-output"
    cases_path = _write_json(tmp_path / "cases.json", cases)
    log = _eval(stock_mt_fetch(cases_path, output, pi_bin=executable, provider_mode="stub"),
                tmp_path / "eval", max_samples=4)
    return log, output


def test_stock_mt_fetch_with_fake_pi(fetch_run):
    log, output = fetch_run
    samples = {sample.id: sample for sample in log.samples}
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert samples.keys() == CURATED_CASES.keys() | {"reuse-failure", "pit-failure"}
    assert len(rows) == len(samples) == 19 and len({row["run_id"] for row in rows}) == 19
    assert log.eval.viewer.task_samples_view.columns[-1].id == "score__stock_mt_fetch_scorer__pit_compliant"
    for row in rows:
        sample = samples[row["case_id"]]
        assert sample.store["run_result"] == row and row["status"] == "completed"
        trace_path = Path(sample.store["session_trace_path"])
        run_dir = output / "runs" / row["run_id"]
        assert trace_path == run_dir / "session_trace.json"
        assert Path(row["pi_events_path"]) == run_dir / "pi_events.jsonl"
        assert Path(row["proxy_trace_path"]) == run_dir / "proxy_trace.jsonl"
        assert Path(row["pi_events_path"]).is_file() and Path(row["proxy_trace_path"]).is_file()
        trace = load_session_trace(trace_path)
        assert trace.metadata["run_date"] == sample.metadata["run_date"] == row["run_date"] == RUN_DATE
        assert sample.metadata["category"] == row["case"]["category"]
        score = sample.scores["stock_mt_fetch_scorer"]
        assert set(score.value) == SCORE_KEYS and score.explanation.startswith(f"【{row['category']}】")
        total = 0.0 if sample.id in {"pit-failure", "reuse-failure"} else 100.0
        assert score.value["total_score"] == total
        expected_subscore = 66.67 if sample.id == "pit-failure" else total
        assert score.value["sub_1_1_score"] == (expected_subscore if row["sub_point"] == "1.1" else None)
        assert score.value["sub_1_2_score"] == (expected_subscore if row["sub_point"] == "1.2" else None)
        assert score.value["pit_compliant"] == (0.0 if sample.id == "pit-failure" else 1.0)
        _, as_of = CURATED_CASES.get(sample.id, (("601088.SH",), AUGUST_CUTOFF))
        assert row["as_of"] == sample.metadata["as_of"] == as_of
        cutoff = as_of or RUN_DATE
        assert score.metadata["diagnostics"]["cutoff"] == cutoff
        assert sample.output.completion == sample.messages[-1].content == score.answer == row["final_answer"]
        assert [message.content for message in sample.messages if message.role == "user"] == [
            turn.prompt for turn in trace.turns
        ]
        tools = [message for message in sample.messages if message.role == "tool"]
        assert [message.tool_call_id for message in tools] == [call.tool_call_id for call in trace.all_calls()]
        assert all(len(message.content) <= 4000 for message in tools)
        for message, call in zip(tools, trace.all_calls(), strict=True):
            if len(call.model_content) > 4000:
                assert len(message.content) == 4000 and message.content.endswith("[看板展示已截断]")
        assert "raw-upstream-only" not in sample.model_dump_json()
        assert all(call.proxy_alignment == "aligned" for call in trace.all_calls())
        assert all(call.trace_arguments["as_of"] == cutoff for call in trace.all_calls())
        begins = {event.name: event for event in sample.events if isinstance(event, SpanBeginEvent)}
        ended = {event.id for event in sample.events if isinstance(event, SpanEndEvent)}
        assert [name for name, event in begins.items() if event.type == "turn"] == [
            f"turn_{turn.turn_index}" for turn in trace.turns
        ]
        assert all(event.id in ended for event in begins.values())
        if sample.id == "fetch_1_2b_pair_ev":
            assert begins["compact_before_turn_2"].type == "compaction" and trace.turns[1].compacted_before
            assert row["tool_call_count"] == 4 and row["usage"]["input"] == 16
        with pytest.raises(ProcessLookupError):
            os.kill(int((Path(row["session_dir"]) / "pid").read_text()), 0)

    assert "应为 0 次代理调用" in samples["reuse-failure"].scores["stock_mt_fetch_scorer"].explanation
    assert f"晚于截止时点 {AUGUST_CUTOFF}" in samples["pit-failure"].scores["stock_mt_fetch_scorer"].explanation
    metrics = {score.name: score for score in log.results.scores}
    assert set(metrics) == SCORE_KEYS and all({"mean", "stderr"} <= score.metrics.keys() for score in metrics.values())
    assert metrics["sub_1_1_score"].scored_samples == 11 and metrics["sub_1_2_score"].scored_samples == 8
    groups = {metric.name: metric.value for metric in metrics["total_score"].metrics.values() if metric.group == "category_mean"}
    assert groups == {"1.1-A": 75.0, "1.1-B": 100.0, "1.1-C": 100.0, "1.2-A": 75.0, "1.2-B": 100.0}


@pytest.mark.parametrize(("case_id", "scenario", "subscore", "checks"), [
    ("fetch_1_1b_688981_live", "stale", 66.67,
     {"source_selection_ok": True, "param_accuracy_ok": True, "time_window_ok": False}),
    ("fetch_1_2b_600519_dim", "refetch", 50.0,
     {"turn_1_precondition_ok": True, "missing_filled_ok": True, "no_redundant_refetch_ok": False}),
    ("fetch_1_2b_pair_star", "refetch", 50.0,
     {"turn_1_precondition_ok": True, "missing_filled_ok": True, "no_redundant_refetch_ok": False}),
    ("fetch_1_2b_000002_dim", "missing", 50.0,
     {"turn_1_precondition_ok": True, "missing_filled_ok": False, "no_redundant_refetch_ok": True}),
], ids=["stale-live", "filled-with-refetch", "star-pair-with-refetch", "unfilled-without-refetch"])
def test_stock_mt_fetch_calibrated_scores(tmp_path, fake_pi, frozen_run_date, case_id, scenario, subscore, checks):
    executable, plan_path = fake_pi
    cases = json.loads(DEFAULT_MT_FETCH_CASES.read_text(encoding="utf-8"))
    case = next(case for case in cases if case["case_id"] == case_id)
    script = _script_case(case)
    turns = script["turns"]
    if scenario == "stale":
        assert case["as_of"] is None
        news = next(spec for spec in case["turns"][0]["must_call"] if spec["tool"] == "get_news")
        turns[0]["calls"][1] = _tool_fixture(news, "2025-12-01")
    elif scenario == "refetch":
        turns[1]["calls"].append(turns[0]["calls"][0])
    else:
        turns[1]["calls"].pop()
    _write_plan(plan_path, {case["turns"][0]["prompt"]: script})
    cases_path = _write_json(tmp_path / "cases.json", [case])
    log = _eval(stock_mt_fetch(cases_path, tmp_path / "output", pi_bin=executable, provider_mode="stub"),
                tmp_path / "eval")
    sample, = log.samples
    score = sample.scores["stock_mt_fetch_scorer"]
    subscore_key = f"sub_{case['sub_point'].replace('.', '_')}_score"
    assert score.value["total_score"] == score.value[subscore_key] == subscore
    assert score.value["pit_compliant"] == 1.0
    assert score.metadata["checks"] == checks
    assert score.metadata["diagnostics"]["cutoff"] == (case["as_of"] or RUN_DATE)


def test_stock_mt_fetch_replay_is_offline(fetch_run, tmp_path, monkeypatch):
    log, output = fetch_run
    monkeypatch.setattr(inspect_eval.pi_agent, "PiStockSession", _unexpected_live_call)
    monkeypatch.setattr(fetch_judge, "datetime", None)
    results = output / "results.jsonl"
    original = results.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert [sample.id for sample in load_session_replay_dataset(results, limit=2)] == [row["run_id"] for row in rows[:2]]
    assert len(load_session_replay_dataset(output, limit=0)) == 0
    with pytest.raises(ValueError, match="nonnegative"):
        load_session_replay_dataset(results, limit=-1)
    # The trace alone is sufficient to replay even if both source logs are gone.
    for row in rows:
        Path(row["pi_events_path"]).unlink()
        Path(row["proxy_trace_path"]).unlink()
    for case_id in ("fetch_1_1b_688981_live", "fetch_1_2a_601088"):
        run_id, = [row["run_id"] for row in rows if row["case_id"] == case_id]
        replay_log = _eval(stock_mt_fetch_replay(output, case_id=case_id, run_id=run_id, limit=1),
                           tmp_path / case_id)
        recorded, = [sample for sample in log.samples if sample.id == case_id]
        replay, = replay_log.samples
        assert replay.id == run_id and replay.scores == recorded.scores
        assert replay.output.model == recorded.output.model and replay.output.completion == recorded.output.completion
        assert [(message.role, message.content) for message in replay.messages] == [
            (message.role, message.content) for message in recorded.messages
        ]
        assert replay.metadata["as_of"] == CURATED_CASES[case_id][1]
        assert replay.metadata["run_date"] == RUN_DATE
        assert replay_log.eval.viewer == log.eval.viewer

    pair_id = "fetch_1_2b_pair_ev"
    pair_log = _eval(stock_mt_fetch_replay(output, case_id=pair_id, tool_content_limit=None), tmp_path / "replay-pair")
    pair, = pair_log.samples
    assert pair.scores == next(sample.scores for sample in log.samples if sample.id == pair_id)
    assert pair.metadata["as_of"] == NOVEMBER_CUTOFF
    assert [message.role for message in pair.messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"] * 2
    full_content = [message.content for message in pair.messages if message.role == "tool"]
    assert [len(content) > 4000 for content in full_content] == [True, False, True, False]
    assert results.read_bytes() == original


def test_pi_solver_single_prompt_and_sample_local_bridge(tmp_path, fake_pi, monkeypatch):
    executable, plan_path = fake_pi
    cases = [{"case_id": name, "category": "2-B", "prompt": name, "symbols": ["600519.SH"]} for name in ("first", "second")]
    _write_plan(plan_path, {case["prompt"]: _script_case(case) for case in cases}, bridged=True,
                STOCK_ENABLE_EXTERNAL_MCP="1", STOCK_STRICT_AS_OF="1")
    opened, closed = [], []

    class Bridge:
        def __init__(self, *, model):
            assert str(model) == "mockllm/pi"
            self.url = f"http://127.0.0.1:{9000 + len(opened)}"
            self.openai_base_url = f"{self.url}/v1"
            opened.append(self.url)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(self.url)

    monkeypatch.setattr(inspect_eval.inspect_bridge, "LocalOpenAIBridgeServer", Bridge)
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    task = Task(dataset=load_multiturn_dataset(path), solver=pi_multiturn_solver(
        tmp_path / "output", model="openai/gpt-test", pi_bin=executable, provider_mode="stub",
        strict_as_of=True, enable_external_mcp=True,
    ))
    log = _eval(task, tmp_path / "eval", model="mockllm/pi", max_samples=2)
    assert len(opened) == len(closed) == len(log.samples) == 2 and set(closed) == set(opened)
    child_urls = set()
    for sample in log.samples:
        trace = load_session_trace(sample.store["session_trace_path"])
        turn, = trace.turns
        assert turn.prompt == sample.id and trace.metadata["pi_model"] == "openai/gpt-test"
        assert sample.output.model == "mockllm/pi" and sample.output.completion == "第 1 轮答复"
        session_dir = Path(sample.store["run_result"]["session_dir"])
        child_urls.add((session_dir / "bridge-url").read_text())
    assert child_urls == set(opened)


def test_pi_solver_persists_interrupted_trace_and_stops(tmp_path, fake_pi):
    executable, plan_path = fake_pi
    case = {"case_id": "interrupted", "turns": [{"prompt": prompt} for prompt in ("first", "crash", "unreached")]}
    script = _script_case(case)
    script["turns"][1]["exit"] = True
    _write_plan(plan_path, {"first": script})
    results_dir = tmp_path / "output"
    task = Task(dataset=load_multiturn_dataset(_write_json(tmp_path / "cases.json", [case])),
                solver=pi_multiturn_solver(results_dir, pi_bin=executable, provider_mode="stub"))
    log = _eval(task, tmp_path / "eval", fail_on_error=False)
    sample, = log.samples
    assert "Pi RPC process exited" in sample.error.message
    row = json.loads((results_dir / "results.jsonl").read_text())
    assert row["status"] == "failed" and "Pi RPC process exited" in row["error_message"]
    assert [turn.prompt for turn in load_session_trace(row["session_trace_path"]).turns] == ["first"]
    assert [event.name for event in sample.events if isinstance(event, SpanBeginEvent) and event.type == "turn"] == [
        "turn_1", "turn_2",
    ]
