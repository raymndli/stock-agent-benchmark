import json
import math
from functools import partial
from pathlib import Path
from statistics import stdev

import httpx
import pytest
from inspect_ai import eval
from inspect_ai.event import InfoEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.log import read_eval_log
from inspect_ai.scorer import SampleScore, Score

import judge
import python_agent
from inspect_eval import load_cases_dataset, load_replay_dataset, stock_benchmark, stock_replay, symbol_mean

SYMBOL = "600519.SH"
AS_OF = "2026-11-29"
REPORT = "最新收盘价100元。"
RAW_MARKER = "raw-upstream-only"


@pytest.fixture(autouse=True)
def _inspect_data_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _run_artifacts(events_path, trace_path, run_id, *, symbol=SYMBOL, as_of=AS_OF, status="ok"):
    arguments = {
        "symbol": symbol, "as_of": as_of, "adjust": "qfq", "start_date": "2026-08-31", "end_date": AS_OF,
    }
    records = [{"trade_date": "2026-11-27", "close": 100, "adjust": "qfq"}]
    response = {"status": status, "source": "akshare", "records": records}
    content = json.dumps(response, ensure_ascii=False) + " " * 5000
    call = {
        "tool_call_id": "call-1", "proxy_tool_call_id": "proxy-1", "tool_name": "get_prices",
        "status": status, "model_content_chars": len(content),
    }
    _write_jsonl(events_path, [
        {"type": "session_start", "run_id": run_id, "prompt": f"股票 {symbol}，截止 {AS_OF}"},
        {"type": "tool_execution", "run_id": run_id, "turn": 1, "arguments": arguments,
         "model_content": content, **call},
    ])
    _write_jsonl(trace_path, [{
        "run_id": run_id, "tool_call_id": "proxy-1", "tool_name": "get_prices", "arguments": arguments,
        "filtered_response": response, "raw_response": {RAW_MARKER: "原始数据" * 10_000},
    }])
    return {
        "run_id": run_id, "status": "completed", "final_answer": REPORT,
        "tool_calls": [call], "tool_call_count": 1, "turn_count": 2,
        "duration_ms": 42, "usage": {"totalTokens": 60, "cost": {"total": 0.001}},
        "agent_events_path": str(events_path), "proxy_trace_path": str(trace_path),
    }


def _saved_run(root, run_id, *, symbol=SYMBOL, as_of=AS_OF, status="ok"):
    directory = root / "runs" / run_id
    directory.mkdir(parents=True)
    row = _run_artifacts(
        directory / "agent_events.jsonl", directory / "proxy_trace.jsonl", run_id,
        symbol=symbol, as_of=as_of, status=status,
    )
    # Match older eval_runner rows whose stock/cutoff come from the logs or case ID.
    return {"case_id": f"single:{symbol}:{AS_OF}", "engine": "python", **row}


def _eval(task, tmp_path):
    log, = eval(task, model="none/none", log_dir=str(tmp_path), display="none")
    assert log.status == "success", log.error
    assert Path(log.location).suffix == ".eval"
    return read_eval_log(log.location)


def _unexpected_call(*args, **kwargs):
    pytest.fail("This run must not call a live agent or judge")


def test_replay_without_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(python_agent, "run_python_agent", _unexpected_call)
    monkeypatch.setattr(judge, "run_llm_judge", _unexpected_call)
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [
        _saved_run(tmp_path, "good"), _saved_run(tmp_path, "lookahead", as_of="2026-11-30"),
    ])
    original = results.read_bytes()

    log = _eval(stock_replay(results, no_llm=True), tmp_path)
    samples = {sample.id: sample for sample in log.samples}
    sample = samples["good"]
    score = sample.scores["stock_benchmark_scorer"]
    assert score.value == {
        "total_score": None, "data_usage_score": None, "tool_use_score": 71.43,
        "pit_compliant": 1.0, "critical_gate_passed": 1.0,
    }
    assert score.metadata["tool_use"]["coverage"] == pytest.approx(1 / 7)
    assert score.metadata["tool_use"]["tool_mode"] == "4tools"
    assert sample.target == "" and sample.output.completion == score.answer == REPORT
    user, assistant, tool, report = sample.messages
    assert user.role == "user" and SYMBOL in user.content
    assert assistant.tool_calls[0].arguments["as_of"] == AS_OF
    assert assistant.tool_calls[0].id == tool.tool_call_id == "call-1"
    assert tool.function == "get_prices" and len(tool.content) <= 4000 and "已截断" in tool.content
    assert report.content == REPORT
    trace, = sample.metadata["mcp_trace"]
    assert trace["status"] == "ok" and trace["model_content_chars"] > 4000
    assert RAW_MARKER not in sample.model_dump_json()
    assert sample.store["run_result"]["run_id"] == "good" and sample.store["results_path"] == str(results)

    lookahead = samples["lookahead"].scores["stock_benchmark_scorer"]
    assert lookahead.value["total_score"] == lookahead.value["pit_compliant"] == 0
    assert lookahead.value["critical_gate_passed"] == 0
    assert "AS_OF_MISSING_INVALID_OR_AFTER_CASE" in lookahead.explanation
    metrics = {metric.name: metric for metric in log.results.scores}
    assert metrics["data_usage_score"].scored_samples == 0
    assert math.isnan(metrics["data_usage_score"].metrics["stderr"].value)
    assert metrics["total_score"].unscored_samples == 1
    assert metrics["total_score"].metrics["stderr"].value == 0
    assert metrics["pit_compliant"].metrics["mean"].value == 0.5
    assert results.read_bytes() == original


def test_replay_with_mocked_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(python_agent, "run_python_agent", _unexpected_call)
    calls = []

    async def mock_llm(bundle, fact_table, sentences, rules, followups, *, model, thinking, transport):
        calls.append((bundle.run_id, bundle.tool_mode, model, thinking))
        assert len(bundle.calls[0].model_content) > 4000
        sentence, = sentences
        return {"model": model, "usage": {}, "cost_usd": 0.001, "parsed": {
            "track_a": [{"status": "PASS"} for _ in fact_table["mandatory_items"]],
            "track_b": [{"id": sentence["id"], "verdict": "ERROR", "errors": [{"label": "VALUE_OR_UNIT_ERROR"}]}],
            "self_contradictions": [], "followup_checks": [],
        }}

    monkeypatch.setattr(judge, "run_llm_judge", mock_llm)
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [
        _saved_run(tmp_path, "other"),
        {**_saved_run(tmp_path, "chosen", status="error"), "scenario": "回放", "metadata": {"trap_type": "数值陷阱"}},
    ])

    log = _eval(stock_replay(
        results, symbol=SYMBOL.lower(), run_id="chosen", limit=1, tool_mode="6tools", shard_budget=1,
    ), tmp_path)
    assert calls == [("chosen", "6tools", "deepseek-flash", "low")]
    sample, = log.samples
    score = sample.scores["stock_benchmark_scorer"]
    assert score.value == {
        "total_score": round(0.65 * 40 + 0.35 * score.value["tool_use_score"], 2),
        "data_usage_score": 40.0, "tool_use_score": score.metadata["tool_use"]["tool_use_score"],
        "pit_compliant": 1.0, "critical_gate_passed": 0.0,
    }
    assert score.answer == REPORT
    assert all(text in score.explanation for text in ("数据使用", "硬错门槛：失败", "VALUE_OR_UNIT_ERROR", "状态 error"))
    assert score.metadata["scenario"] == "回放" and score.metadata["trap_type"] == "数值陷阱"
    assert score.metadata["judge_cost_usd"] == 0.001
    assert score.metadata["efficiency_panel"]["tool_call_count"] == 1
    metrics = {metric.name: metric for metric in log.results.scores}
    assert metrics["total_score"].metrics["stderr"].value == 0
    assert next(tmp_path.glob("*.eval")).is_file()


def test_replay_records_native_judge_spans_and_telemetry(tmp_path, monkeypatch):
    monkeypatch.setattr(python_agent, "run_python_agent", _unexpected_call)
    requests = []

    def handle(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        requests.append(payload)
        verdicts = {
            "track_a": [{"id": item["item_id"], "status": "PASS"} for item in payload.get("mandatory_items", [])],
            # Leave the numeric verdict missing after its targeted retry.
            "track_b": [], "self_contradictions": [], "followup_checks": [],
        }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(verdicts)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        })

    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://judge.test/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(judge, "judge_run", partial(judge.judge_run, transport=httpx.MockTransport(handle)))
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [_saved_run(tmp_path, "sharded")])

    sample, = _eval(stock_replay(results, shard_budget=1), tmp_path).samples
    score = sample.scores["stock_benchmark_scorer"]
    shards = score.metadata["judge_shards"]
    assert {shard["shard_id"] for shard in shards} >= {"market", "financials:balance", "contradictions"}, score.explanation
    retry, = [payload for payload in requests if payload.get("retry_missing_verdicts")]
    assert retry["shard_id"] == "market"
    assert score.metadata["judge_missing_verdict_count"] == 1
    assert 0 < score.metadata["judge_missing_verdict_rate"] < 1
    assert score.metadata["judge_cost_usd"] > 0
    assert f"评审分片 {len(shards)} 个，共尝试 {len(requests)} 次" in score.explanation
    assert "因缺失判词重试 1 个分片，仍缺失 1 条判词" in score.explanation

    begins = {event.name: event for event in sample.events if isinstance(event, SpanBeginEvent)}
    ended = {event.id for event in sample.events if isinstance(event, SpanEndEvent)}
    infos = [event for event in sample.events if isinstance(event, InfoEvent)]
    root = begins["stock_judge"]
    assert root.type == "scorer" and root.id in ended
    assert {name for name in begins if name.startswith("shard:")} == {f"shard:{s['shard_id']}" for s in shards}
    for shard in shards:
        name = f"shard:{shard['shard_id']}"
        child = begins[name]
        assert child.parent_id == root.id and child.type == "judge_shard" and child.id in ended
        start, finish = [event for event in infos if event.source == name]
        assert start.span_id == finish.span_id == child.id
        assert start.data["event"] == "start" and start.data["attempts"] == 0
        assert finish.data == {"event": "finish", **shard}

    summary, = [event for event in infos if event.source == "stock_judge"]
    assert summary.span_id == root.id
    assert summary.data == {
        **score.value,
        "shard_count": len(shards),
        "total_evidence_chars": sum(shard["evidence_chars"] for shard in shards),
        "judge_missing_verdict_count": 1,
        "judge_missing_verdict_rate": score.metadata["judge_missing_verdict_rate"],
        "judge_cost_usd": score.metadata["judge_cost_usd"],
    }


def test_replay_can_keep_full_model_visible_tool_content(tmp_path):
    run = _saved_run(tmp_path, "long-tool-response")
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [run])
    lines = Path(run["agent_events_path"]).read_text(encoding="utf-8").splitlines()
    original = json.loads(lines[1])["model_content"]
    suffix = "\n[看板展示已截断]"
    assert len(original) > 4000

    default, = _eval(stock_replay(results, no_llm=True), tmp_path).samples
    full, = _eval(stock_replay(results, no_llm=True, tool_content_limit=None), tmp_path).samples
    assert default.messages[2].content == original[:4000 - len(suffix)] + suffix
    assert full.messages[2].role == "tool" and full.messages[2].content == original


def test_replay_groups_total_score_by_symbol(tmp_path, monkeypatch):
    async def mock_llm(bundle, fact_table, sentences, rules, followups, **kwargs):
        verdicts = []
        if bundle.run_id != "unscored":
            sentence, = sentences
            verdicts = [{"id": sentence["id"], "verdict": "OK" if bundle.run_id != "low" else "ERROR"}]
        return {"model": kwargs["model"], "usage": {}, "cost_usd": 0, "parsed": {"track_b": verdicts}}

    monkeypatch.setattr(judge, "run_llm_judge", mock_llm)
    other_symbol = "600036.SH"
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [
        _saved_run(tmp_path, "low"), _saved_run(tmp_path, "high"),
        _saved_run(tmp_path, "other", symbol=other_symbol), _saved_run(tmp_path, "unscored", symbol=other_symbol),
    ])

    log = _eval(stock_replay(results), tmp_path)
    values = {sample.id: sample.scores["stock_benchmark_scorer"].value["total_score"] for sample in log.samples}
    low, high, other = (values[run_id] for run_id in ("low", "high", "other"))
    assert low < high and values["unscored"] is None
    metrics = {metric.name: metric for metric in log.results.scores}
    assert all("stderr" in score.metrics for score in metrics.values())
    total = metrics["total_score"]
    assert total.scored_samples == 3 and total.unscored_samples == 1
    assert total.metrics["stderr"].value == pytest.approx(stdev([low, high, other]) / math.sqrt(3))
    grouped = {metric.name: metric.value for metric in total.metrics.values() if metric.group == "symbol_mean"}
    assert grouped == {SYMBOL: (low + high) / 2, other_symbol: other}


def test_symbol_mean_skips_missing_symbols_and_unscored_samples():
    compute = symbol_mean()
    unscored = Score(value=0).model_copy(update={"value": None})
    assert compute([
        SampleScore(score=Score(value=10)),
        SampleScore(score=Score(value=20), sample_metadata={}),
        SampleScore(score=Score(value=30), sample_metadata={"symbol": ""}),
        SampleScore(score=unscored, sample_metadata={"symbol": SYMBOL}),
    ]) == {}


def test_benchmark_with_mocked_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "run_llm_judge", _unexpected_call)
    calls = []

    async def mock_agent(prompt, **kwargs):
        calls.append(kwargs["run_id"])
        assert SYMBOL in prompt and "请评估最新收盘价" in prompt
        assert kwargs["model"] == "deepseek-flash" and kwargs["thinking"] == "low"
        assert kwargs["provider_mode"] == "stub" and kwargs["mocks"] == {"get_news": "timeout"}
        assert kwargs["max_response_bytes"] == 200_000 and kwargs["system_prompt"]
        assert kwargs["events_path"] != kwargs["proxy_trace_path"]
        return _run_artifacts(kwargs["events_path"], kwargs["proxy_trace_path"], kwargs["run_id"])

    monkeypatch.setattr(python_agent, "run_python_agent", mock_agent)
    cases = tmp_path / "cases.json"
    case = {
        "case_id": "online-case", "symbol": SYMBOL, "as_of": AS_OF, "query": "请评估最新收盘价",
        "scenario": "模拟超时", "trap_type": "工具异常", "mock_config": {"get_news": "timeout"},
        "metadata": {"group": "demo"},
    }
    cases.write_text(json.dumps([case], ensure_ascii=False, indent=2), encoding="utf-8")
    output = tmp_path / "agent"

    log = _eval(stock_benchmark(cases, output_dir=output, agent_thinking="low", provider_mode="stub", no_llm=True), tmp_path)
    sample, = log.samples
    run_id, = calls
    assert sample.id == case["case_id"] and sample.output.completion == REPORT
    assert sample.metadata["metadata"] == case["metadata"]
    assert sample.metadata["scenario"] == "模拟超时" and sample.metadata["trap_type"] == "工具异常"
    assert sample.metadata["mcp_trace"][0]["proxy_alignment"] == "aligned"
    score = sample.scores["stock_benchmark_scorer"]
    assert score.metadata["scenario"] == "模拟超时" and score.metadata["trap_type"] == "工具异常"
    assert "get_market_context" in score.metadata["tool_use"]["missing_tools"]
    results = output / "results.jsonl"
    result = json.loads(results.read_text(encoding="utf-8"))
    assert sample.store["results_path"] == str(results)
    assert result == sample.store["run_result"]
    assert result["run_id"] == run_id and result["tool_mode"] == "6tools"
    assert Path(result["agent_events_path"]).is_file() and Path(result["proxy_trace_path"]).is_file()


def test_dataset_loading_and_filters(tmp_path):
    cases = tmp_path / "cases.jsonl"
    _write_jsonl(cases, [{"case_id": "case", "symbol": SYMBOL, "as_of": AS_OF}])
    case, = load_cases_dataset(cases)
    assert case.id == "case" and case.target == "" and SYMBOL in case.input

    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [
        {"run_id": "other", "symbol": "600036.SH", "as_of": AS_OF},
        _saved_run(tmp_path, "older"),
        {"run_id": "newer", "symbol": SYMBOL, "as_of": AS_OF},
    ])
    assert [sample.id for sample in load_replay_dataset(results, symbol=SYMBOL, limit=1)] == ["older"]
    assert [sample.id for sample in load_replay_dataset(tmp_path, run_id="newer")] == ["newer"]
    assert len(load_replay_dataset(results, symbol="600000.SH")) == len(load_replay_dataset(results, limit=0)) == 0
