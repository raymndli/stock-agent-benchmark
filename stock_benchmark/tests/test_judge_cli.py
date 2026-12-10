import asyncio
import json
from contextlib import nullcontext

import httpx
import pytest

import judge
from eval_judge import CallRecord, RunBundle, run_llm_judge

SYMBOL = "600519.SH"
AS_OF = "2026-11-29"


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _run(directory, run_id, *, followups=False, pit_violation=False, report="最新收盘价100元。"):
    run_directory = directory / "runs" / run_id
    run_directory.mkdir(parents=True)
    prices = [{"trade_date": "2026-11-27", "close": 100, "adjust": "qfq"}]
    calls = [("get_prices", {"adjust": "qfq"}, prices)]
    if followups:
        calls.extend(
            ("get_news", {"start_date": "2026-10-29"}, [
                {"event_id": f"news-{index}", "published_at": "2026-11-27", "title": f"公司新闻 {index}"},
            ])
            for index in range(1, 5)
        )

    tool_calls, traces = [], []
    for index, (tool, extra, records) in enumerate(calls, 1):
        call_id = f"call-{index}"
        arguments = {"symbol": SYMBOL, "as_of": "2026-11-30" if pit_violation else AS_OF, **extra}
        response = {"status": "ok", "source": "akshare", "records": records}
        tool_calls.append({
            "tool_call_id": call_id, "tool_name": tool, "turn": index, "arguments": arguments,
            "model_content": json.dumps(response, ensure_ascii=False),
        })
        traces.append({
            "run_id": run_id, "tool_call_id": call_id, "tool_name": tool, "arguments": arguments,
            "filtered_response": response,
        })
    _write_jsonl(run_directory / "proxy_trace.jsonl", traces)
    return {
        "run_id": run_id, "case_id": f"case-{run_id}", "symbol": SYMBOL, "as_of": AS_OF, "engine": "python",
        "final_answer": report, "tool_calls": tool_calls, "tool_call_count": len(tool_calls), "turn_count": len(calls),
        "duration_ms": 42, "usage": {"totalTokens": 60}, "cost_usd": 0.001,
    }


def _use_mock_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)

    async def request(*args, **kwargs):
        kwargs.update(transport=transport, base_url="https://judge.test/v1", api_key="mock-key")
        return await run_llm_judge(*args, **kwargs)

    monkeypatch.setattr(judge, "run_llm_judge", request)


def _completion(payload, followups=()):
    verdicts = {
        "track_a": [{"id": row["item_id"], "status": "PASS"} for row in payload.get("mandatory_items", [])],
        "track_b": [{"id": row["id"], "verdict": "OK"} for row in payload.get("numeric_sentences", [])],
        "self_contradictions": [],
        "followup_checks": list(followups),
    }
    return httpx.Response(200, json={
        "choices": [{"message": {"content": json.dumps(verdicts, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
    })


def _judge_payload(request):
    return json.loads(json.loads(request.content)["messages"][1]["content"])


def test_no_llm_multiple_results_and_default_output(tmp_path, monkeypatch, capsys):
    async def unexpected_request(*args, **kwargs):
        pytest.fail("--no-llm should never call the LLM")

    monkeypatch.setattr(judge, "run_llm_judge", unexpected_request)
    first = tmp_path / "first" / "results.jsonl"
    second = tmp_path / "second" / "results.jsonl"
    _write_jsonl(first, [_run(first.parent, "a", followups=True)])
    _write_jsonl(second, [{**_run(second.parent, "b"), "tool_mode": "6tools"}])

    assert judge.main(["--results", str(first), "--results", str(second), "--no-llm"]) == 0
    assert capsys.readouterr().out == "ok=2 error=0 skipped=0\n"
    a, b = _read_jsonl(first.with_name("judgments.jsonl"))
    assert (a["run_id"], a["case_id"], a["label"], a["symbol"], a["as_of"], a["engine"], a["tool_mode"]) == (
        "a", "case-a", "first", SYMBOL, AS_OF, "python", "4tools",
    )
    assert (b["run_id"], b["label"], b["tool_mode"]) == ("b", "second", "6tools")
    assert a["judge_status"] == b["judge_status"] == "ok"
    assert a["llm_enabled"] is False
    assert a["judge_model"] is a["llm_judge"] is a["total_score"] is a["data_usage_score"] is None
    assert a["judge_usage"] == {} and a["judge_cost_usd"] == 0.0
    assert a["judge_shards"] == b["judge_shards"] == []
    assert a["pit_gate_failed"] is False and a["tool_use_score"] > 0
    assert a["weights"] == {"data": 0.65, "tool": 0.35}
    assert a["rule_checks"]["passed"] is True and a["data_usage"]["numeric_sentence_count"] == 1
    assert [row["call_idx"] for row in a["tool_use"]["pending_followup_checks"]] == [3, 4, 5]
    assert a["efficiency_panel"] == {
        "duration_ms": 42, "tool_call_count": 5, "turn_count": 5, "usage": {"totalTokens": 60}, "cost_usd": 0.001,
    }


def test_online_cli_merges_three_followup_verdicts_and_scores(tmp_path, monkeypatch):
    results, output = tmp_path / "results.jsonl", tmp_path / "reports" / "judgments.jsonl"
    _write_jsonl(results, [_run(tmp_path, "online", followups=True)])
    requests = []
    verdicts = ["USED", "NOISE_FILTERED", "RESULT_IGNORED"]

    def handle(request):
        requests.append(request)
        payload = _judge_payload(request)
        assert payload["tool_mode"] == "6tools"
        if payload.get("shard_id") == "market":
            assert len(payload["numeric_sentences"]) == 1
        if payload.get("shard_id") != "publications":
            return _completion(payload)
        checks = payload["pending_followup_checks"]
        assert [row["call_idx"] for row in checks] == [3, 4, 5]
        followups = [
            {"call_idx": check["call_idx"], "verdict": verdict, "evidence": check["new_visible_records"][0]["title"]}
            for check, verdict in zip(checks, verdicts, strict=True)
        ]
        return _completion(payload, followups)

    _use_mock_transport(monkeypatch, handle)
    assert judge.main([
        "--results", str(results), "--output", str(output), "--label", "mock-group", "--model", "deepseek-v4-pro",
        "--thinking", "low", "--tool-mode", "6tools", "--data-weight", "3", "--tool-weight", "1",
    ]) == 0
    assert len(requests) == 4
    assert {str(request.url) for request in requests} == {"https://judge.test/v1/chat/completions"}
    for request in requests:
        body = json.loads(request.content)
        assert body["model"] == "deepseek-v4-pro" and body["thinking"] == {"type": "enabled"}
    row, = _read_jsonl(output)
    assert (row["judge_status"], row["label"], row["judge_model"], row["llm_enabled"]) == (
        "ok", "mock-group", "deepseek-v4-pro", True,
    )
    assert row["data_usage_score"] == 100 and row["pit_gate_failed"] is False
    assert row["weights"] == {"data": 0.75, "tool": 0.25}
    assert row["judge_usage"]["total_tokens"] == 640 and row["judge_cost_usd"] > 0
    assert [shard["shard_id"] for shard in row["judge_shards"]] == [
        "market", "financials", "publications", "contradictions",
    ]
    assert row["judge_shards"][2]["followup_call_idxs"] == [3, 4, 5]
    tool = row["tool_use"]
    assert tool["pending_followup_checks"] == [] and tool["followup_utilization_rate"] == 0.5
    assert [item["utilization"] for item in tool["call_diagnostics"][2:]] == verdicts
    assert tool["call_diagnostics"][2]["utilization_evidence"] == "公司新闻 2"
    assert [item["verdict"] for item in row["llm_judge"]["followup_checks"]] == verdicts
    expected_tool_score = round(100 * (2 / 9 + 1 + 0.75) / 3, 2)
    assert row["tool_use_score"] == tool["tool_use_score"] == expected_tool_score
    assert row["total_score"] == round(0.75 * 100 + 0.25 * expected_tool_score, 2)


def test_judge_run_forwards_shard_options():
    bundle = RunBundle(calls=[
        CallRecord(call_idx=1, tool_name="get_prices", model_content="价" * 400),
        CallRecord(call_idx=2, tool_name="get_valuation", model_content="估" * 400),
    ])
    started, events = [], []

    def span_factory(shard_id):
        started.append(shard_id)
        return nullcontext()

    result = asyncio.run(judge.judge_run(
        bundle, shard_budget=700, span_factory=span_factory, on_shard_event=events.append,
        transport=httpx.MockTransport(lambda request: _completion(_judge_payload(request))),
    ))

    shards = [row["shard_id"] for row in result["judge_shards"]]
    assert shards[:2] == ["market:prices_context", "market:valuation"]
    assert started == shards
    assert [event["shard_id"] for event in events if event["event"] == "finish"] == shards


def test_pit_gate_zeroes_total_with_or_without_data_score(tmp_path, monkeypatch):
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [_run(tmp_path, "look-ahead", pit_violation=True)])
    _use_mock_transport(monkeypatch, lambda request: _completion(_judge_payload(request)))

    for options, data_score in [([], 100), (["--no-llm"], None)]:
        assert judge.main(["--results", str(results), *options]) == 0
        row, = _read_jsonl(results.with_name("judgments.jsonl"))
        assert row["judge_status"] == "ok" and row["data_usage_score"] == data_score
        assert row["pit_gate_failed"] is True and row["tool_use"]["pit_compliant"] is False
        assert row["total_score"] == row["tool_use_score"] == 0.0


def test_resume_skips_successes_and_retries_errors(tmp_path, capsys):
    results = tmp_path / "results.jsonl"
    output = results.with_name("judgments.jsonl")
    _write_jsonl(results, [_run(tmp_path, run_id) for run_id in ("finished", "retry", "new")])
    finished = {"run_id": "finished", "judge_status": "ok", "label": "previous"}
    failed = {"run_id": "retry", "judge_status": "error", "error_message": "previous error"}
    _write_jsonl(output, [finished, failed])
    with output.open("ab") as log:
        log.write(b'{"run_id": "interrupted')

    argv = ["--results", str(results), "--no-llm", "--resume"]
    assert judge.main(argv) == 0
    assert capsys.readouterr().out == "ok=2 error=0 skipped=1\n"
    rows = _read_jsonl(output)
    assert rows[:2] == [finished, failed]
    assert [(row["run_id"], row["judge_status"]) for row in rows[2:]] == [("retry", "ok"), ("new", "ok")]

    before = output.read_bytes()
    assert judge.main(argv) == 0
    assert capsys.readouterr().out == "ok=0 error=0 skipped=3\n"
    assert output.read_bytes() == before


def test_one_llm_failure_does_not_stop_batch(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [
        _run(tmp_path, "good"), _run(tmp_path, "bad", followups=True, report="模拟失败。"),
    ])
    requests = []
    failed_request_started = asyncio.Event()

    async def handle(request):
        body = json.loads(request.content)
        requests.append(body["model"])
        payload = _judge_payload(request)
        if payload["report_text"] == "模拟失败。":
            failed_request_started.set()
            return httpx.Response(400, json={"error": "mock failure"})
        await asyncio.wait_for(failed_request_started.wait(), timeout=2)
        return _completion(payload)

    _use_mock_transport(monkeypatch, handle)
    assert judge.main(["--results", str(results), "--concurrency", "2"]) == 1
    assert capsys.readouterr().out == "ok=1 error=1 skipped=0\n"
    assert len(requests) >= 5 and set(requests) == {"deepseek-flash"}
    rows = {row["run_id"]: row for row in _read_jsonl(results.with_name("judgments.jsonl"))}
    assert rows["good"]["judge_status"] == "ok" and rows["good"]["total_score"] is not None
    failed = rows["bad"]
    assert failed["judge_status"] == "error" and "400" in failed["error_message"]
    assert failed["llm_enabled"] is True and failed["judge_model"] == "deepseek-flash"
    assert failed["llm_judge"] is failed["data_usage_score"] is failed["total_score"] is None
    assert failed["judge_shards"] == []
    assert failed["tool_use_score"] > 0 and failed["rule_checks"]["passed"] is True
    assert len(failed["tool_use"]["pending_followup_checks"]) == 3
