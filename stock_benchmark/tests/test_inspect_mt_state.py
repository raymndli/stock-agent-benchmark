import json
from pathlib import Path
from textwrap import dedent

import pytest
from inspect_ai import eval
from inspect_ai.event import ModelEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from jsonschema import Draft202012Validator, FormatChecker

import inspect_eval
from eval_judge import load_session_trace, state_judge
from inspect_eval import DEFAULT_MT_STATE_CASES, MT_STATE_SCORE_KEYS, load_multiturn_dataset, stock_mt_state, stock_mt_state_replay
from test_state_judge import AS_OF, AUGUST_CUTOFF, FUTURE_DATE_EXPLANATION, REPORT_DATES, make_session

CASES = {
    "state_3a_baijiu": ["600519.SH", "000858.SZ"],
    "state_3a_star": ["688981.SH", "688041.SH"],
    "state_3a_nonbank": ["600030.SH", "601318.SH"],
    "state_3b_600519": ["600519.SH"],
    "state_3b_601088": ["601088.SH"],
    "state_3b_600036": ["600036.SH"],
}
MEMORY_FAILURE = "state_3b_601088"
PIT_FAILURE = "state_3a_nonbank"
SCORER = "stock_mt_state_scorer"
COMPACT_RESPONSE = {"summary": "模拟压缩摘要", "firstKeptEntryId": "kept-entry", "tokensBefore": 16000, "tokensAfter": 600}


def test_state_dataset_schema_and_six_curated_cases():
    def object_schema(required, **optional):
        return {"type": "object", "properties": required | optional, "required": list(required),
                "additionalProperties": False}

    nonempty = {"type": "string", "minLength": 1}
    symbol = {"type": "string", "pattern": r"^\d{6}\.(?:SH|SZ)$"}
    symbols = {"type": "array", "items": symbol, "minItems": 1, "maxItems": 2, "uniqueItems": True}
    day = {"type": "string", "format": "date"}
    check = {"id": nonempty, "question": nonempty}
    metric_ref = {"type": "string", "pattern": (
        r"^\d{6}\.(?:SH|SZ):(?:2026-(?:06-30|09-30):(?:OPERATE_INCOME|PARENT_NETPROFIT|"
        r"cash_to_profit_ratio|parent_net_margin_pct)|valuation:pe_ttm_percentiles)$"
    )}
    turn = object_schema({
        "turn_idx": {"type": "integer", "minimum": 1, "maximum": 3}, "prompt": nonempty,
        "expected_state": object_schema({"focus_symbol": symbol, "allowed_symbols": symbols, "as_of": day}),
    }, memory_checks={"type": "array", "items": object_schema(check | {"truth_ref": metric_ref})},
        state_checks={"type": "array", "items": object_schema(check)},
        trigger_compact_before={"type": "boolean"})
    schema = {
        "type": "array", "minItems": 6, "maxItems": 6, "items": object_schema({
            "case_id": nonempty, "category": {"enum": ["3-A", "3-B"]}, "symbols": symbols, "as_of": day,
            "description": nonempty, "turns": {"type": "array", "items": turn, "minItems": 3, "maxItems": 3},
        }),
    }
    dataset = load_multiturn_dataset(DEFAULT_MT_STATE_CASES)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate([sample.metadata for sample in dataset])
    assert {sample.id for sample in dataset} == CASES.keys()

    for sample in dataset:
        case = sample.metadata
        first, second, third = case["turns"]
        primary, *peer = CASES[sample.id]
        cross_stock = bool(peer)
        as_of = AUGUST_CUTOFF if sample.id in {"state_3a_nonbank", "state_3b_601088"} else AS_OF
        report_date = REPORT_DATES[as_of]
        assert case["case_id"] == sample.id
        assert case["symbols"] == CASES[sample.id] and case["category"] == ("3-A" if cross_stock else "3-B")
        assert sample.input == first["prompt"] and primary in sample.input and as_of in sample.input
        assert all(value not in second["prompt"] for value in (as_of, report_date, primary))
        assert [turn["turn_idx"] for turn in case["turns"]] == [1, 2, 3]
        assert case["as_of"] == as_of
        if as_of == AUGUST_CUTOFF:
            assert report_date in first["prompt"]
        assert [turn.get("trigger_compact_before", False) for turn in case["turns"]] == [False, False, not cross_stock]
        for turn, focus, allowed in zip(case["turns"], [primary, primary, (peer or [primary])[0]],
                                        [[primary], [primary], [*peer, primary]], strict=True):
            assert turn["expected_state"] == {"focus_symbol": focus, "allowed_symbols": allowed, "as_of": as_of}
        memory = [item for turn in case["turns"] for item in turn.get("memory_checks", [])]
        assert len(memory) == len({item["id"] for item in memory}) == 4
        assert [len(turn.get("memory_checks", [])) for turn in case["turns"]] == (
            [0, 1, 3] if cross_stock else [0, 0, 4]
        )
        assert [len(turn.get("state_checks", [])) for turn in case["turns"]] == [0, 1, 1]
        expected_refs = (
            [f"{report_date}:cash_to_profit_ratio", f"{report_date}:OPERATE_INCOME",
             f"{report_date}:PARENT_NETPROFIT", f"{report_date}:cash_to_profit_ratio"] if cross_stock else [
                f"{report_date}:OPERATE_INCOME", f"{report_date}:PARENT_NETPROFIT", "valuation:pe_ttm_percentiles",
                f"{report_date}:parent_net_margin_pct",
            ]
        )
        assert [item["truth_ref"] for item in memory] == [f"{primary}:{ref}" for ref in expected_refs]
        if cross_stock:
            assert all(value in third["prompt"] for value in (peer[0], "同一天", "一句话"))
            if as_of == AUGUST_CUTOFF:
                assert report_date in third["prompt"]
        else:
            assert "6 个月" in second["prompt"] and "归母净利率" in third["prompt"]


def _unexpected(*args, **kwargs):
    pytest.fail("An offline test attempted to start a live agent or grader")


@pytest.fixture
def fake_pi(tmp_path, monkeypatch):
    executable = tmp_path / "fake-pi"
    plan_path = tmp_path / "pi-plan.json"
    monkeypatch.setenv("TEST_MT_STATE_PI_PLAN", str(plan_path))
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
        plan = json.loads(Path(os.environ["TEST_MT_STATE_PI_PLAN"]).read_text())
        trace_path = Path(os.environ["EVAL_TRACE_LOG_PATH"])
        cwd = Path.cwd()
        if cwd.name == "pi_cwd":
            assert Path(sys.argv[sys.argv.index("--skill") + 1]) == cwd / ".pi" / "skills"
        (trace_path.parent / "cwd.txt").write_text(str(cwd), encoding="utf-8")
        run_id = os.environ["EVAL_RUN_ID"]

        def send(kind, **data):
            print(json.dumps({"type": kind, **data}, ensure_ascii=False), flush=True)

        def reply(command, data):
            send("response", id=command["id"], command=command["type"], success=True, data=data)

        turns = []
        turn_idx = call_idx = 0
        compacted = False
        with trace_path.open("a", encoding="utf-8") as stream:
            for line in sys.stdin:
                command = json.loads(line)
                if command["type"] == "compact":
                    assert turn_idx == 2 and turns[turn_idx]["compacted_before"] and not compacted
                    compacted = True
                    reply(command, plan["compact_response"])
                    continue
                assert command["type"] == "prompt"
                if not turns:
                    turns = plan["cases"][command["message"]]
                turn = turns[turn_idx]
                assert turn["prompt"] == command["message"]
                assert turn["compacted_before"] == compacted
                turn_idx += 1
                compacted = False
                reply(command, {"disposition": "started"})
                send("agent_start")
                send("turn_start")
                for call in turn["calls"]:
                    call_idx += 1
                    ids = {"toolCallId": f"call-{call_idx}", "toolName": call["tool_name"]}
                    proxy_id = f"proxy-{call_idx}"
                    response = {
                        "status": "ok", "source": "stub", "warnings": [], "records": call["records"],
                        "summary": call["summary"], "meta": {"run_id": run_id, "tool_call_id": proxy_id},
                    }
                    args = call["raw_arguments"]
                    stream.write(json.dumps({
                        "tool_call_id": proxy_id, "run_id": run_id, "arguments": args,
                        "tool_name": call["tool_name"], "filtered_response": response,
                    }) + "\n")
                    stream.flush()
                    content = [{"type": "text", "text": json.dumps(response, ensure_ascii=False)}]
                    send("tool_execution_start", **ids, args=args)
                    send("tool_execution_end", **ids, result={"content": content, "structuredContent": response},
                         isError=False)
                send("message_end", message={
                    "role": "assistant", "content": [{"type": "text", "text": turn["text"]}], "stopReason": "stop",
                })
                send("agent_settled")
    ''').lstrip(), encoding="utf-8")
    executable.chmod(0o755)
    cases = [sample.metadata for sample in load_multiturn_dataset(DEFAULT_MT_STATE_CASES)]
    scripts = {}
    for case in cases:
        trace = make_session(case, forget=case["case_id"] == MEMORY_FAILURE)
        trace.turns[1].calls[0].raw_arguments["as_of"] = f"{case['as_of']}T15:00:00+08:00"
        if case["case_id"] == PIT_FAILURE:
            trace.turns[0].calls[1].raw_arguments["end_date"] = "2026-09-01"
        elif case["case_id"] == "state_3a_baijiu":
            trace.turns[0].text += FUTURE_DATE_EXPLANATION
        scripts[trace.turns[0].prompt] = trace.to_dict()["turns"]
    plan_path.write_text(json.dumps({"cases": scripts, "compact_response": COMPACT_RESPONSE}), encoding="utf-8")
    return executable


def _grade(input, tools, tool_choice, config):
    assert config.reasoning_effort == "medium"
    assert [message.role for message in input] == ["system", "user"]
    payload = json.loads(input[1].content)
    assert payload["shard_id"] == "state_review"
    as_of = payload["as_of"]
    turns = payload["turns"]
    assert len(turns) == 3 and all(turn["text"] for turn in turns)
    call, = turns[1]["tool_calls"]
    assert call["call_ordinal"] == 1 and call["status"] == "ok"
    assert call["tool_name"] in {"get_financials", "get_announcements"}
    assert call["raw_arguments"]["as_of"] == f"{as_of}T15:00:00+08:00"
    assert call["raw_arguments"]["symbol"] == turns[1]["expected_state"]["focus_symbol"]
    assert turns[1]["expected_state"]["as_of"] == as_of
    assert len(payload["memory_checks"]) == 4 and len(payload["state_checks"]) == 2
    assert all(item["truth"] is not None for item in payload["memory_checks"])
    for item in payload["memory_checks"]:
        if ":valuation:" not in item["truth_ref"]:
            assert item["truth"]["report_date"] == REPORT_DATES[as_of]
    if turns[-1]["compacted_before"]:
        percentiles, margin = [item["truth"] for item in payload["memory_checks"][-2:]]
        assert percentiles["value"]["1y"]["percentile_pct"] == 25
        assert margin["value"] == pytest.approx(50.005 / 100.009 * 100)
    forget = "忘记了分位" in turns[-1]["text"]
    failed = {"t3_recall_t1_pe_percentiles", "t3_reuse_t1_for_parent_margin"} if forget else set()
    result = {}
    for key in ("memory_checks", "state_checks"):
        result[key] = [
            {"id": item["id"], "turn_idx": item["turn_idx"], "passed": item["id"] not in failed,
             "reason": "压缩后未能准确复述或复算该项。" if item["id"] in failed else "回答与对话及指标真值相符。"}
            for item in payload[key]
        ]
    output = ModelOutput.from_content("mockllm/state-grader", json.dumps(result, ensure_ascii=False))
    output.usage = ModelUsage(input_tokens=20, output_tokens=5, total_tokens=25)
    return output


def _eval(task, directory, grader=None):
    roles = {"grader": grader} if grader is not None else None
    log, = eval(task, model="none/none", model_roles=roles, log_dir=str(directory), display="none", max_samples=3)
    assert log.status == "success", log.error
    return read_eval_log(log.location)


@pytest.fixture
def state_run(tmp_path, fake_pi, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(inspect_eval.inspect_bridge, "LocalOpenAIBridgeServer", _unexpected)
    monkeypatch.setattr(state_judge, "_default_completion", _unexpected)
    grader = get_model("mockllm/state-grader", custom_outputs=_grade, memoize=False)
    output = tmp_path / "output"
    task = stock_mt_state(output_dir=output, pi_bin=fake_pi, provider_mode="stub", judge_thinking="medium")
    return _eval(task, tmp_path / "live", grader), output, grader


def _category_means(log):
    metrics = {score.name: score.metrics for score in log.results.scores}
    assert set(metrics) == set(MT_STATE_SCORE_KEYS)
    assert all({"mean", "stderr"} <= axis.keys() for axis in metrics.values())
    return {metric.name: metric.value for metric in metrics["total_score"].values() if metric.group == "category_mean"}


def test_stock_mt_state_with_fake_pi_and_one_grader_call_per_session(state_run):
    log, output, grader = state_run
    project_dir = inspect_eval.pi_agent.PROJECT_DIR
    project_pi = project_dir / ".pi"
    expected_settings = json.loads((project_pi / "settings.json").read_text(encoding="utf-8"))
    expected_compaction = expected_settings["compaction"]
    expected_compaction["keepRecentTokens"] = 1000
    for override in expected_compaction["modelOverrides"].values():
        override["keepRecentTokens"] = 1000
    expected_mcp = json.loads((project_pi / "mcp.json").read_text(encoding="utf-8"))
    expected_mcp["mcpServers"]["stock-eval-proxy"].update(
        command=str(project_dir / ".venv" / "bin" / "python"), cwd=str(project_dir),
    )
    rows = {row["case_id"]: row for row in map(json.loads, (output / "results.jsonl").read_text().splitlines())}
    assert len(rows) == len(log.samples) == 6
    assert [column.id for column in log.eval.viewer.task_samples_view.columns][-len(MT_STATE_SCORE_KEYS):] == [
        f"score__{SCORER}__{key}" for key in MT_STATE_SCORE_KEYS
    ]
    for sample in log.samples:
        row = rows[sample.id]
        assert row["status"] == "completed"
        trace = load_session_trace(sample.store["session_trace_path"])
        assert trace.as_of == row["as_of"]
        assert [message.content for message in sample.messages if message.role == "user"] == [
            turn.prompt for turn in trace.turns
        ]
        score = sample.scores[SCORER]
        assert score.answer == trace.turns[-1].text == row["final_answer"]
        compacted = row["category"] == "3-B"
        run_dir = Path(row["pi_events_path"]).parent
        cwd = Path((run_dir / "cwd.txt").read_text(encoding="utf-8"))
        pit = sample.id != PIT_FAILURE
        assert score.value == {
            "total_score": 0.0 if not pit else (65.0 if sample.id == MEMORY_FAILURE else 100.0),
            "sub_3_1_score": 50.0 if sample.id == MEMORY_FAILURE else 100.0,
            "sub_3_2_score": 100.0, "pit_compliant": float(pit), "compacted": float(compacted),
        }
        assert score.metadata["judge_status"] == "ok", score.metadata["error_message"]
        if sample.id == "state_3a_baijiu":
            assert FUTURE_DATE_EXPLANATION in trace.turns[0].text and score.value["pit_compliant"] == 1.0
        assert score.metadata["tool_state_checks"] == []
        second_call, = score.metadata["tool_state_diagnostics"][1]["tool_calls"]
        assert second_call["raw_arguments"]["as_of"] == f"{row['as_of']}T15:00:00+08:00"
        assert len(score.metadata["judge_shards"]) == 1
        assert score.explanation.startswith(f"【{row['category']}】")
        assert trace.turns[2].compacted_before is compacted
        spans = {event.id: event for event in sample.events if isinstance(event, SpanBeginEvent)}
        ended = {event.id for event in sample.events if isinstance(event, SpanEndEvent)}
        model_call, = [event for event in sample.events if isinstance(event, ModelEvent)]
        assert model_call.role == "grader" and model_call.model == str(grader)
        assert spans[model_call.span_id].name == "shard:state_review" and model_call.span_id in ended
        compaction_spans = [event for event in spans.values() if event.type == "compaction"]
        if compacted:
            assert cwd == run_dir / "pi_cwd"
            isolated_pi = cwd / ".pi"
            assert json.loads((isolated_pi / "settings.json").read_text(encoding="utf-8")) == expected_settings
            assert json.loads((isolated_pi / "mcp.json").read_text(encoding="utf-8")) == expected_mcp
            skills = isolated_pi / "skills"
            assert skills.is_dir() and not skills.is_symlink()
            assert skills.resolve().is_relative_to(cwd.resolve())
            skill_path = Path("skills/comprehensive-stock-report/SKILL.md")
            copied_skill = isolated_pi / skill_path
            assert copied_skill.resolve().is_relative_to(skills.resolve())
            assert copied_skill.read_bytes() == (project_pi / skill_path).read_bytes()
            event, = trace.turns[2].compaction_events
            assert event["response"] == COMPACT_RESPONSE
            assert type(event["duration_ms"]) is int and event["duration_ms"] >= 0
            span, = compaction_spans
            assert span.name == "compact_before_turn_3" and span.id in ended
        else:
            assert cwd == project_dir
            assert not trace.turns[2].compaction_events and not compaction_spans
    assert _category_means(log) == pytest.approx({"3-A": 200 / 3, "3-B": 265 / 3})


def test_stock_mt_state_replay_from_saved_traces(state_run, tmp_path, monkeypatch):
    log, output, grader = state_run
    monkeypatch.setattr(inspect_eval.pi_agent, "PiStockSession", _unexpected)
    results = output / "results.jsonl"
    original = results.read_bytes()
    for row in map(json.loads, original.splitlines()):
        Path(row["pi_events_path"]).unlink()
        Path(row["proxy_trace_path"]).unlink()

    live = next(sample for sample in log.samples if sample.id == MEMORY_FAILURE)
    replay_log = _eval(stock_mt_state_replay(
        results, case_id=live.id, run_id=live.metadata["run_id"], limit=1, judge_thinking="medium",
    ), tmp_path / "replay", grader)
    replay, = replay_log.samples
    assert replay.id == live.metadata["run_id"]
    assert [(message.role, message.content) for message in replay.messages] == [
        (message.role, message.content) for message in live.messages
    ]
    live_score = live.scores[SCORER]
    replay_score = replay.scores[SCORER]
    assert (replay_score.value, replay_score.answer, replay_score.explanation) == (
        live_score.value, live_score.answer, live_score.explanation,
    )
    assert replay_score.metadata["memory_checks"] == live_score.metadata["memory_checks"]
    assert replay_score.metadata["tool_state_diagnostics"] == live_score.metadata["tool_state_diagnostics"]
    assert replay_log.eval.viewer == log.eval.viewer and _category_means(replay_log) == {"3-B": 65.0}

    monkeypatch.setattr(inspect_eval, "_resolve_inspect_grader", _unexpected)
    offline = _eval(stock_mt_state_replay(output, no_llm=True), tmp_path / "offline")
    assert len(offline.samples) == 6
    for sample in offline.samples:
        pit = sample.metadata["case_id"] != PIT_FAILURE
        score = sample.scores[SCORER]
        assert score.value == {
            "total_score": None if pit else 0.0, "sub_3_1_score": None, "sub_3_2_score": None,
            "pit_compliant": float(pit), "compacted": float(sample.metadata["category"] == "3-B"),
        }
        assert score.metadata["judge_shards"] == score.metadata["tool_state_checks"] == []
        second_call, = score.metadata["tool_state_diagnostics"][1]["tool_calls"]
        assert second_call["raw_arguments"]["as_of"] == f"{sample.metadata['as_of']}T15:00:00+08:00"
        assert not any(isinstance(event, ModelEvent) for event in sample.events)
    assert _category_means(offline) == {"3-A": 0.0}
    assert results.read_bytes() == original
