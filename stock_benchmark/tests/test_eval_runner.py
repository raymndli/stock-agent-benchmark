"""Exercise both batch engines with local model and subprocess fixtures."""

from argparse import Namespace
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
import time

import httpx
import pytest

import agent_runtime
import eval_runner
import python_agent
from benchmark_paths import BENCHMARK_ROOT, STOCK_AGENT_DIR


EXPECTED_TOOLS = {
    "mcp__stock_eval_proxy__get_prices", "mcp__stock_eval_proxy__get_financials",
    "mcp__stock_eval_proxy__get_news", "mcp__stock_eval_proxy__get_announcements",
    "mcp__stock_eval_proxy__get_valuation", "mcp__stock_eval_proxy__get_market_context",
}
FAKE_PI = r"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def emit(kind, **fields):
    print(json.dumps({"type": kind, **fields}, ensure_ascii=False), flush=True)

def option(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None

def assistant(stop, blocks, usage=None, error=None):
    msg = {"role": "assistant", "stopReason": stop, "content": blocks, "usage": usage or {}}
    if error:
        msg["errorMessage"] = error
    emit("message_start", message={"role": "assistant", "stopReason": "pending", "content": []})
    emit("message_end", message=msg)
    return msg

def finish(message):
    emit("turn_end", message=message, toolResults=[])
    emit("agent_end", messages=[message], willRetry=False)
    emit("agent_settled", aborted=False)

def text(value):
    return {"type": "text", "text": value}

def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def child():
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    def stop(*_):
        worker.terminate()
        worker.wait(timeout=2)
        print("closed MCP child", file=sys.stderr, flush=True)
        sys.exit(143)
    signal.signal(signal.SIGTERM, stop)
    emit("fixture_child", pid=worker.pid)

prompt = sys.argv[sys.argv.index("--") + 1]
mode = prompt.split("\n")[-1]
run_id = os.environ["EVAL_RUN_ID"]
trace_path = Path(os.environ["EVAL_TRACE_LOG_PATH"])
mocks = json.loads(os.environ["EVAL_MOCK_CONFIG"])
started = time.monotonic_ns()
if mode == "ignore_term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
emit("fixture", pid=os.getpid(), start=started, cwd=os.getcwd(), prompt=prompt, run_id=run_id,
     trace=str(trace_path), mocks=mocks, mock_file=os.environ.get("EVAL_MOCK_FILE"),
     max_response_bytes=os.environ.get("EVAL_MAX_RESPONSE_BYTES"),
     provider_mode=os.environ.get("EVAL_PROVIDER_MODE"), argv=sys.argv[1:-2],
     sop=Path(option("--system-prompt")).read_text(), model=option("--model"), thinking=option("--thinking"))
print("fake Pi stderr", file=sys.stderr, flush=True)

if mode == "crash":
    sys.exit(7)
if mode == "bad_json":
    print("{broken", flush=True)
    sys.exit(0)
if mode == "ignore_term":
    time.sleep(60)
if mode in ("timeout", "tool_budget", "turn_budget"):
    child()
    emit("turn_start")
    if mode == "tool_budget":
        for idx in range(2):
            emit("tool_execution_start", toolCallId=f"pi-{idx}", toolName="mcp__stock_eval_proxy__get_prices")
    elif mode == "turn_budget":
        assistant("toolUse", [{"type": "thinking", "thinking": "本轮思考"}])
        emit("turn_start")  # The next assistant request stalls before message_start.
    time.sleep(60)
if mode == "stream_gate":
    release = Path(os.environ["FAKE_PI_RELEASE"])
    limit = time.monotonic() + 5
    while not release.exists() and time.monotonic() < limit:
        time.sleep(0.01)
    if not release.exists():
        sys.exit(9)

emit("agent_start")
emit("turn_start")
emit("message_start", message={"role": "system", "content": []})
emit("message_end", message={"role": "user", "content": [text(prompt)]})
if mode == "assistant_error":
    finish(assistant("error", [], error="mock provider refused"))
    sys.exit(0)
if mode in ("length", "aborted", "toolUse"):
    finish(assistant(mode, [text("部分回答")]))
    sys.exit(0)
if mode == "retry_then_stop":
    message = assistant("error", [], {"input": 4}, error="temporary")
    emit("agent_end", messages=[message], willRetry=True)
    emit("turn_start")

if mode in ("batch", "alignment", "missing_logs"):
    if mode == "batch":
        sync = Path(os.environ["FAKE_PI_SYNC"])
        (sync / run_id).touch()
        limit = time.monotonic() + 5
        while len(list(sync.iterdir())) < 2 and time.monotonic() < limit:
            time.sleep(0.01)
        assert len(list(sync.iterdir())) >= 2
    tools = ("get_prices", "get_news")
    names = [f"mcp__stock_eval_proxy__{name}" for name in tools]
    ids = ["pi-prices", "pi-news"]
    message = assistant("toolUse", [
        {"type": "thinking", "thinking": "先查询证据", "thinkingSignature": "sig"},
        *[{"type": "toolCall", "id": call_id, "name": name, "arguments": {}}
          for call_id, name in zip(ids, names)],
    ], {"input": 10, "output": 2, "totalTokens": 12, "cost": {"total": 0.12}})
    for call_id, name in zip(ids, names):
        emit("tool_execution_start", toolCallId=call_id, toolName=name, args={})
    # The two tools finish in reversed order; their Pi and proxy IDs are different.
    for idx in (1, 0):
        name, pi_name, call_id = tools[idx], names[idx], ids[idx]
        proxy_id = f"proxy-{idx}"
        raw_ref = f"{trace_path.as_uri()}#tool_call_id={proxy_id}"
        meta = {"run_id": run_id, "tool_call_id": proxy_id, "cache_hit": idx == 0,
                "mock_mode": name in mocks, "scenario": mocks.get(name, "default"), "data_version": "v1"}
        response = {"raw_ref": raw_ref, "meta": meta, "source": "mock" if name in mocks else "stub",
                    "status": mocks.get(name, "ok"), "records": [{"title": "公告"}]}
        trace = {"tool_name": name, **meta, "raw_ref": raw_ref,
                 "raw_response": {"upstream": "原始数据"}, "filtered_response": response}
        if mode == "alignment" and idx == 0:
            trace["run_id"] = "wrong-run"
        if mode != "missing_logs" or idx == 0:
            with trace_path.open("a") as output:
                output.write(dump(trace) + "\n")
        if mode == "missing_logs" and idx == 0:
            continue
        content = [text(dump(response))]
        mcp = {"content": content, "structuredContent": response}
        emit("tool_execution_end", toolCallId=call_id, toolName=pi_name, isError=False,
             result={"content": content, "details": {"tool": name, "server": "stock-eval-proxy"},
                     "structuredContent": mcp})
        visible = [text("truncated")] if mode == "alignment" and idx == 1 else content
        emit("message_end", message={"role": "toolResult", "toolCallId": call_id, "toolName": pi_name,
                                     "content": visible, "isError": False})
    emit("turn_end", message=message)
    emit("turn_start")

answer = "证据汇总" if mode != "large" else "行" * 100000
message = assistant("stop", [{"type": "thinking", "thinking": "核对日期"}, text(answer), text("\n结论")],
                    {"input": 5, "output": 3, "totalTokens": 8, "cost": {"total": 0.08}})
finish(message)
emit("fixture_end", end=time.monotonic_ns())
"""


@pytest.fixture
def fake_pi(tmp_path):
    executable = tmp_path / "fake-pi"
    executable.write_text(f"#!{sys.executable}\n" + dedent(FAKE_PI), encoding="utf-8")
    executable.chmod(0o700)
    return executable


def case(case_id, query="ok", **extra):
    return {"case_id": case_id, "symbol": "600519.SH", "as_of": "2025-05-15", "query": query, **extra}


def json_lines(path):
    return [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line]


@pytest.fixture
def batch(tmp_path, fake_pi):
    class Batch:
        output_dir = tmp_path / "output dir"
        input_path = tmp_path / "cases.jsonl"
        sop = tmp_path / "test SOP.md"

        def write(self, rows, array=False):
            body = json.dumps(rows, ensure_ascii=False) if array else "\n\n".join(
                json.dumps(row, ensure_ascii=False) for row in rows
            )
            self.input_path.write_text(body, encoding="utf-8")

        def args(self, *options, pi_bin="./fake-pi"):
            return ["--cases", str(self.input_path), "--output-dir", str(self.output_dir),
                    "--pi-bin", str(pi_bin), "--system-prompt", str(self.sop), *options]

        def run(self, *options, module=False):
            entry = ["-m", "eval_runner"] if module else [str(BENCHMARK_ROOT / "eval_runner.py")]
            args = self.args("--engine", "pi", *options, pi_bin=fake_pi if module else "./fake-pi")
            return subprocess.run(
                [sys.executable, *entry, *args], cwd=BENCHMARK_ROOT if module else tmp_path,
                text=True, capture_output=True, check=True, timeout=15,
            ).stdout.strip()

        def results(self):
            return json_lines(self.output_dir / "results.jsonl")

    result = Batch()
    result.sop.write_text("证券研究 SOP\n", encoding="utf-8")
    return result


@pytest.mark.parametrize("optional_fields", [{}, {"query": None}], ids=["omitted", "null"])
def test_optional_query_uses_standard_prompt(batch, optional_fields):
    row = {"case_id": "standard", "symbol": "600519.SH", "as_of": "2025-05-15", **optional_fields}
    batch.write([row])
    loaded, = eval_runner.read_cases(batch.input_path)

    assert loaded == row
    args = eval_runner.parse_args(batch.args("--engine", "pi"))
    assert eval_runner.command_for(args, loaded)[-2:] == [
        "--", "请对股票 600519.SH 进行全面分析，截止日期为 2025-05-15。",
    ]


@pytest.mark.parametrize("field", ["case_id", "symbol", "as_of"])
def test_read_cases_rejects_missing_required_field(batch, field):
    row = case("invalid")
    del row[field]
    batch.write([row])

    with pytest.raises(ValueError, match="requires nonempty case_id, symbol and as_of strings"):
        eval_runner.read_cases(batch.input_path)


@pytest.mark.parametrize("query", ["", " \t", 42])
def test_read_cases_rejects_invalid_explicit_query(batch, query):
    batch.write([case("invalid", query)])

    with pytest.raises(ValueError, match="query must be a nonempty string"):
        eval_runner.read_cases(batch.input_path)


def test_parallel_repeats_and_dual_logs(batch, tmp_path, monkeypatch):
    # Use a separate directory so the startup barrier counts Pi instances only.
    sync = tmp_path / "sync"
    sync.mkdir()
    monkeypatch.setenv("FAKE_PI_SYNC", str(sync))
    inputs = [
        case("liquor", "比较当期公告\nbatch", scenario="L3", metadata={"tags": ["中文"]},
             mock_config={"get_news": "conflict"}),
        case("bank", "batch", symbol="000001.SZ", as_of="2025-05-15T12:30:00+08:00"),
    ]
    batch.write(inputs, array=True)
    options = ("--repeats", "3", "--concurrency", "2", "--model", "deepseek/deepseek-flash",
               "--thinking", "high", "--provider-mode", "stub", "--max-tool-calls", "2", "--max-turns", "2")
    assert batch.run(*options, module=True) == "total=6 completed=6 skipped=0 failed=0 budget_exceeded=0 timeout=0"
    results = batch.results()
    assert {(row["case_id"], row["repeat_idx"]) for row in results} == {
        (row["case_id"], repeat) for row in inputs for repeat in range(3)
    }
    assert len({row["run_id"] for row in results}) == 6
    versions = {row["config_version"] for row in results}
    assert len(versions) == 1 and len(versions.pop()) == 12

    intervals = []
    for row in results:
        assert row["engine"] == "pi" and row["agent_events_path"] is None
        original = next(item for item in inputs if item["case_id"] == row["case_id"])
        events = json_lines(row["pi_events_path"])
        start, end = events[0], events[-1]
        intervals.extend([(start["start"], 1), (end["end"], -1)])
        assert start["cwd"] == str(STOCK_AGENT_DIR)
        assert start["run_id"] == row["run_id"]
        assert start["trace"] == row["proxy_trace_path"]
        assert start["sop"] == batch.sop.read_text()
        assert start["thinking"] == "high" and start["model"] == "deepseek/deepseek-flash"
        assert start["provider_mode"] == "stub"
        assert start["mocks"] == original.get("mock_config", {})
        assert start["prompt"] == (
            f"股票代码（symbol）：{original['symbol']}\n数据截止时间（as_of，含）：{original['as_of']}"
            f"\n\n研究问题：\n{original['query']}"
        )
        flags = start["argv"]
        assert flags[flags.index("--mode") + 1] == "json"
        assert {"--no-session", "--approve", "--no-context-files", "--no-skills", "--no-prompt-templates"} <= set(flags)
        assert set(flags[flags.index("--tools") + 1].split(",")) == EXPECTED_TOOLS
        assert Path(row["pi_stderr_path"]).read_text() == "fake Pi stderr\n"
        for key in ("pi_events_path", "pi_stderr_path", "proxy_trace_path"):
            assert Path(row[key]).parent == batch.output_dir / "runs" / row["run_id"]

        assert row["status"] == row["termination_reason"] == "completed" and row["stop_reason"] == "stop"
        assert row["error_message"] is None and row["duration_ms"] > 0
        assert row["final_answer"] == "证据汇总\n结论"
        assert row["thinking_blocks"] == [
            {"type": "thinking", "thinking": "先查询证据", "thinkingSignature": "sig"},
            {"type": "thinking", "thinking": "核对日期"},
        ]
        assert row["usage"] == {"input": 15, "output": 5, "totalTokens": 20, "cost": {"total": 0.2}}
        assert row["metadata"] == original.get("metadata") and row["scenario"] == original.get("scenario")
        assert row["turn_count"] == 2 and row["tool_call_count"] == 2
        traces = {entry["raw_ref"]: entry for entry in json_lines(row["proxy_trace_path"])}
        assert len(row["tool_calls"]) == len(traces) == 2
        for call in row["tool_calls"]:
            trace = traces[call["raw_ref"]]
            assert call["raw_ref"] == (
                f"{Path(row['proxy_trace_path']).as_uri()}#tool_call_id={trace['tool_call_id']}"
            )
            assert call["proxy_alignment"] == "aligned"
            assert call["proxy_tool_call_id"] == trace["tool_call_id"] != call["tool_call_id"]
            assert all(call[key] == trace[key] for key in ("tool_name", "cache_hit", "mock_mode"))
            assert all(call[key] == trace["filtered_response"][key] for key in ("source", "status"))
            assert call["raw_chars"] == len('{"upstream":"原始数据"}')
            assert call["filtered_chars"] == call["model_content_chars"] == len(
                json.dumps(trace["filtered_response"], ensure_ascii=False, separators=(",", ":"))
            )
    active = peak = 0
    for _, change in sorted(intervals):
        active += change
        peak = max(peak, active)
    assert peak == 2 and active == 0


def test_resume_retry_failed_force_and_latest_attempt(batch):
    batch.write([case("good"), case("flaky", "crash")])
    assert batch.run("--config-version", "v1") == "total=2 completed=1 skipped=0 failed=1 budget_exceeded=0 timeout=0"
    first_good, failed = batch.results()
    assert failed["termination_reason"] == "process_error" and "code 7" in failed["error_message"]
    batch.write([case("good"), case("flaky")])
    assert batch.run("--config-version", "v1") == "total=2 completed=0 skipped=2 failed=0 budget_exceeded=0 timeout=0"
    assert len(batch.results()) == 2
    assert batch.run("--config-version", "v1", "--retry-failed") == (
        "total=2 completed=1 skipped=1 failed=0 budget_exceeded=0 timeout=0"
    )
    assert batch.results()[-1]["case_id"] == "flaky"
    assert batch.run("--config-version", "v1", "--force") == (
        "total=2 completed=2 skipped=0 failed=0 budget_exceeded=0 timeout=0"
    )
    results = batch.results()
    assert len(results) == len({row["run_id"] for row in results}) == 5
    assert results[0] == first_good
    assert all(row["config_version"] == "v1" for row in results)
    assert batch.run("--config-version", "v1", "--retry-failed") == (
        "total=2 completed=0 skipped=2 failed=0 budget_exceeded=0 timeout=0"
    )
    assert batch.run("--config-version", "v2").startswith("total=2 completed=2 skipped=0")
    assert {row["config_version"] for row in batch.results()[-2:]} == {"v2"}


def test_torn_resume_record_and_unterminated_valid_record(batch):
    batch.write([case("old")])
    batch.run()
    path = batch.output_dir / "results.jsonl"
    legacy, = batch.results()
    del legacy["engine"], legacy["agent_events_path"]
    history = (eval_runner.compact(legacy) + "\n").encode()
    path.write_bytes(history.rstrip(b"\n"))
    batch.write([case("old"), case("new")])
    assert batch.run().startswith("total=2 completed=1 skipped=1")
    assert path.read_bytes().startswith(history)
    history = path.read_bytes()
    path.write_bytes(history + b'{"case_id":"torn')
    batch.write([case("old"), case("new"), case("third")])
    assert batch.run().startswith("total=3 completed=1 skipped=2")
    assert path.read_bytes().startswith(history)
    assert [row["case_id"] for row in batch.results()] == ["old", "new", "third"]


@pytest.mark.parametrize(
    ("mode", "options", "reason", "num_tools", "num_turns"),
    [
        ("timeout", ("--timeout-seconds", "0.8"), "timeout", 0, 1),
        ("tool_budget", ("--max-tool-calls", "1"), "tool_budget_exceeded", 2, 1),
        ("turn_budget", ("--max-turns", "1"), "turn_budget_exceeded", 0, 2),
    ],
)
def test_streaming_budgets_reap_pi_and_mcp_child(batch, mode, options, reason, num_tools, num_turns):
    batch.write([case(mode, mode)])
    start = time.monotonic()
    summary = batch.run(*options, "--timeout-seconds", "8") if mode != "timeout" else batch.run(*options)
    assert time.monotonic() - start < 5
    row, = batch.results()
    status = "timeout" if mode == "timeout" else "budget_exceeded"
    assert row["status"] == status and f"{status}=1" in summary
    assert row["termination_reason"] == reason and row["error_message"]
    assert (row["tool_call_count"], row["turn_count"]) == (num_tools, num_turns)
    assert Path(row["proxy_trace_path"]).is_file()
    assert "closed MCP child" in Path(row["pi_stderr_path"]).read_text()
    for entry in json_lines(row["pi_events_path"])[:2]:
        with pytest.raises(ProcessLookupError):
            os.kill(entry["pid"], 0)
    if mode == "tool_budget":
        assert len(row["tool_calls"]) == 2
        assert {call["proxy_alignment"] for call in row["tool_calls"]} == {"missing_proxy_response"}
    assert batch.run("--retry-failed", *options).startswith("total=1 completed=0 skipped=0")
    assert len(batch.results()) == 2


def test_timeout_kills_process_that_ignores_sigterm(batch, monkeypatch, fake_pi):
    batch.write([case("stubborn", "ignore_term")])
    monkeypatch.setattr(agent_runtime, "TERM_GRACE", 0.1)
    args = batch.args("--engine", "pi", "--timeout-seconds", "0.8", pi_bin=fake_pi)
    counts = asyncio.run(eval_runner.run_batch(eval_runner.parse_args(args)))
    row, = batch.results()
    assert counts["timeout"] == 1
    assert 800 <= row["duration_ms"] < 3000
    with pytest.raises(ProcessLookupError):
        os.kill(json_lines(row["pi_events_path"])[0]["pid"], 0)


def test_stream_is_visible_before_pi_exits(batch, fake_pi, monkeypatch, tmp_path):
    batch.write([case("live", "stream_gate")])
    release = tmp_path / "release"
    monkeypatch.setenv("FAKE_PI_RELEASE", str(release))
    command = [sys.executable, str(BENCHMARK_ROOT / "eval_runner.py"), *batch.args("--engine", "pi", "--timeout-seconds", "8")]
    with subprocess.Popen(command, cwd=fake_pi.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                visible = list(batch.output_dir.glob("runs/*/pi_events.jsonl"))
                if visible and visible[0].read_bytes().endswith(b"\n"):
                    break
                time.sleep(0.01)
            else:
                pytest.fail("Pi's startup event was not written while the subprocess was running")
            assert process.poll() is None and batch.results() == []
            competing = subprocess.run(command, cwd=fake_pi.parent, capture_output=True, timeout=3)
            assert competing.returncode == 2 and b"Another batch" in competing.stderr
        finally:
            release.touch()
            stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 0, stderr
    assert b"completed=1" in stdout


def test_mock_isolation_and_assistant_terminal_errors(batch, monkeypatch):
    monkeypatch.setenv("EVAL_MOCK_CONFIG", '{"get_financials":"timeout"}')
    monkeypatch.setenv("EVAL_MOCK_FILE", "/inherited/mock.json")
    scenarios = [case("error", "assistant_error", mock_config={"get_prices": "empty"}),
                 case("truncated", "length", mock_config={"get_news": "timeout"}),
                 case("aborted", "aborted"), case("dangling", "toolUse"), case("recover", "retry_then_stop")]
    batch.write(scenarios)
    assert batch.run("--concurrency", "2").startswith("total=5 completed=1 skipped=0 failed=4")
    results = {row["case_id"]: row for row in batch.results()}
    for original in scenarios:
        fixture_event = json_lines(results[original["case_id"]]["pi_events_path"])[0]
        assert fixture_event["mocks"] == original.get("mock_config", {})
        assert fixture_event["mock_file"] == ""
    for case_id, stop in {"error": "error", "truncated": "length", "aborted": "aborted", "dangling": "toolUse"}.items():
        row = results[case_id]
        assert row["status"] == "failed"
        assert row["termination_reason"] == "assistant_error" and row["stop_reason"] == stop
        assert row["error_message"] == ("mock provider refused" if stop == "error" else f"Assistant stopReason={stop!r}")
    assert results["recover"]["usage"]["input"] == 9 and results["recover"]["turn_count"] == 2


def test_distinguishes_proxy_mismatches_from_model_content_changes(batch):
    batch.write([case("alignment", "alignment")])
    batch.run()
    row, = batch.results()
    first, second = row["tool_calls"]
    assert first["proxy_alignment"] == "mismatch"
    assert second["proxy_alignment"] == "model_content_differs"
    assert second["model_content_chars"] == len("truncated") < second["filtered_chars"]


def test_keeps_unpaired_entries_when_one_trace_is_missing(batch):
    batch.write([case("missing", "missing_logs")])
    batch.run()
    row, = batch.results()
    incomplete, pi_only, proxy_only = row["tool_calls"]
    assert incomplete["proxy_alignment"] == "missing_proxy_response"
    assert pi_only["proxy_alignment"] == "missing_proxy_trace" and pi_only["raw_chars"] is None
    assert proxy_only["proxy_alignment"] == "trace_only" and proxy_only["tool_call_id"] is None
    assert proxy_only["raw_ref"] == json_lines(row["proxy_trace_path"])[0]["raw_ref"]


def test_large_event_and_malformed_event(batch):
    batch.write([case("big", "line separator \u2028 in query\nlarge"), case("broken", "bad_json")])
    assert batch.run("--concurrency", "2").startswith("total=2 completed=1 skipped=0 failed=1")
    rows = {row["case_id"]: row for row in batch.results()}
    assert rows["big"]["final_answer"] == "行" * 100000 + "\n结论"
    assert rows["broken"]["termination_reason"] == "process_error"
    assert Path(rows["broken"]["pi_events_path"]).read_bytes().endswith(b"{broken\n")


def test_config_hash_changes_with_sop_model_thinking_and_provider(batch):
    args = eval_runner.parse_args(batch.args("--provider-mode", "routed"))
    expected = eval_runner.version_for(args, "原 SOP")
    assert eval_runner.version_for(args, "另一版 SOP") != expected
    for field, value in (("model", "another/model"), ("thinking", "medium"), ("provider_mode", "stub")):
        changed = Namespace(**(vars(args) | {field: value}))
        assert eval_runner.version_for(changed, "原 SOP") != expected
    assert eval_runner.version_for(args, "原 SOP") == expected


@pytest.mark.parametrize("invalid", [
    "--concurrency=0", "--repeats=0", "--max-turns=-1", "--timeout-seconds=nan",
    "--engine=invalid", "--max-response-bytes=-1",
])
def test_invalid_cli_options(batch, invalid):
    with pytest.raises(SystemExit) as failure:
        eval_runner.parse_args(batch.args(invalid))
    assert failure.value.code == 2


def test_batch_engine_defaults_and_config_versions(batch):
    def parse(*options):
        return eval_runner.parse_args(batch.args("--provider-mode", "stub", *options))

    def version(args):
        return eval_runner.version_for(args, "证券研究 SOP\n")

    python = parse()
    assert (python.engine, python.model, python.max_response_bytes) == ("python", "deepseek-flash", 200_000)
    python_no_clip = parse("--max-response-bytes", "0")
    assert python_no_clip.max_response_bytes == 0
    assert version(python) == version(parse("--engine", "python", "--max-response-bytes", "200000"))

    pi = parse("--engine", "pi")
    assert (pi.engine, pi.model, pi.max_response_bytes) == ("pi", None, 18_000)
    pi_same_model = parse("--engine", "pi", "--model", python.model)
    pi_explicit_default = parse("--engine", "pi", "--model", python.model, "--max-response-bytes", "18000")
    pi_no_clip = parse("--engine", "pi", "--model", python.model, "--max-response-bytes", "0")
    variants = (python, python_no_clip, pi_same_model, pi_explicit_default, pi_no_clip)
    assert len({version(args) for args in variants}) == len(variants)
    pi_same_limit = parse("--engine", "pi", "--model", python.model, "--max-response-bytes", "200000")
    assert version(pi_same_limit) != version(python)


@pytest.mark.parametrize("override", [None, "0", "25000"])
def test_pi_response_limit_environment_and_default_model(batch, monkeypatch, override):
    monkeypatch.setenv("EVAL_MAX_RESPONSE_BYTES", "19000")
    batch.write([case("pi-limit")])
    options = [] if override is None else ["--max-response-bytes", override]
    batch.run(*options)
    row, = batch.results()
    event = json_lines(row["pi_events_path"])[0]
    assert event["max_response_bytes"] == ("19000" if override is None else override)
    assert event["model"] is None and "--model" not in event["argv"]


@pytest.mark.parametrize("first, second", [("python_agent", "eval_runner"), ("eval_runner", "python_agent")])
def test_engines_import_in_a_fresh_process(first, second):
    imports = (
        "from benchmark_paths import ensure_agent_on_path; ensure_agent_on_path(); "
        f"import {first}; import {second}"
    )
    imported = subprocess.run(
        [sys.executable, "-c", imports],
        cwd=BENCHMARK_ROOT, capture_output=True, text=True, timeout=10,
    )
    assert imported.returncode == 0, imported.stderr


def test_python_invalid_mock_config_is_recorded_as_a_case_failure(batch, monkeypatch, capsys):
    async def unexpected_agent(*args, **kwargs):
        pytest.fail("Invalid mock configuration reached the Python engine")

    monkeypatch.setattr(python_agent, "run_python_agent", unexpected_agent)
    batch.write([case("invalid-mock", mock_config={"get_prices": "invalid"})])

    assert eval_runner.main(batch.args()) == 0
    assert capsys.readouterr().out.startswith("total=1 completed=0 skipped=0 failed=1")
    row, = batch.results()
    assert row["status"] == "failed" and row["termination_reason"] == "process_error"
    assert "Invalid mock_config" in row["error_message"]
    assert json_lines(row["agent_events_path"]) == json_lines(row["proxy_trace_path"]) == []


def test_python_batch_concurrency_resume_and_retry(batch, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(python_agent, "PROJECT_DIR", tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("EVAL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("EVAL_MOCK_CONFIG", '{"get_valuation":"timeout"}')
    monkeypatch.setenv("EVAL_MOCK_FILE", str(tmp_path / "missing-mocks.json"))
    monkeypatch.setenv("EVAL_MAX_RESPONSE_BYTES", "1")
    options = batch.args(
        "--provider-mode", "stub", "--thinking", "high", "--timeout-seconds", "5",
        "--max-tool-calls", "2", "--max-turns", "2", "--concurrency", "2", "--repeats", "2",
        "--config-version", "shared",
    )
    good = case("good", "good", mock_config={"get_valuation": "conflict"}, scenario="L3", metadata={"tags": ["中文"]})
    flaky = case("flaky", "flaky")
    invocation_count = active = peak = 0
    original = python_agent.run_python_agent

    async def complete(request):
        nonlocal active, peak
        body = json.loads(request.content)
        messages = body["messages"]
        assert messages[0] == {"role": "system", "content": "证券研究 SOP\n"}
        assert body["model"] == "deepseek-flash" and body["thinking"] == {"type": "enabled"}
        assert {tool["function"]["name"] for tool in body["tools"]} == EXPECTED_TOOLS
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        if messages[1]["content"].endswith("\nflaky"):
            message, reason = {"content": ""}, "length"
        elif len(messages) == 2:
            message, reason = {"tool_calls": [{
                "id": "valuation", "type": "function", "function": {
                    "name": "mcp__stock_eval_proxy__get_valuation",
                    "arguments": json.dumps({"symbol": good["symbol"], "as_of": good["as_of"]}),
                },
            }]}, "tool_calls"
        else:
            assert messages[-1]["role"] == "tool" and messages[-1]["tool_call_id"] == "valuation"
            assert "|trade_date|pe_ttm|pb|" in messages[-1]["content"]
            message, reason = {"content": "研究结论", "reasoning_content": "综合证据"}, "stop"
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", **message}, "finish_reason": reason}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        })

    async def capture_agent(prompt, **kwargs):
        nonlocal invocation_count
        invocation_count += 1
        assert prompt in {eval_runner.build_prompt(row) for row in (good, flaky)}
        assert kwargs["mocks"] == (good["mock_config"] if prompt.endswith("\ngood") else {})
        assert (kwargs["timeout_seconds"], kwargs["max_tool_calls"], kwargs["max_turns"]) == (5, 2, 2)
        assert kwargs["provider_mode"] == "stub"
        assert kwargs["max_response_bytes"] == 200_000 and kwargs["truncate_publications"] is False
        return await original(prompt, **kwargs, transport=httpx.MockTransport(complete))

    monkeypatch.setattr(python_agent, "run_python_agent", capture_agent)
    batch.write([good, flaky])
    assert eval_runner.main(options) == 0
    assert capsys.readouterr().out.startswith("total=4 completed=2 skipped=0 failed=2")
    assert peak == 2 and invocation_count == 4
    initial = batch.results()
    assert {(row["case_id"], row["repeat_idx"]) for row in initial} == {
        (source["case_id"], repeat) for source in (good, flaky) for repeat in range(2)
    }
    for row in initial:
        assert set(row) == {
            "case_id", "repeat_idx", "run_id", "config_version", "engine", "status", "termination_reason", "stop_reason",
            "error_message", "final_answer", "thinking_blocks", "tool_calls", "tool_call_count", "turn_count", "usage",
            "duration_ms", "agent_events_path", "pi_events_path", "pi_stderr_path", "proxy_trace_path", "scenario",
            "metadata",
        }
        assert row["engine"] == "python" and row["config_version"] == "shared"
        assert row["pi_events_path"] is None and row["pi_stderr_path"] is None
        run_dir = batch.output_dir / "runs" / row["run_id"]
        assert row["agent_events_path"] == str(run_dir / "agent_events.jsonl")
        assert row["proxy_trace_path"] == str(run_dir / "proxy_trace.jsonl")
        events = json_lines(row["agent_events_path"])
        traces = json_lines(row["proxy_trace_path"])
        assert {event["run_id"] for event in events} == {row["run_id"]}
        assert events[0]["type"] == "session_start" and events[-1]["type"] == "session_end"
        assert events[-1]["usage"] == row["usage"] and isinstance(row["duration_ms"], int)
        if row["case_id"] == "good":
            assert row["status"] == row["termination_reason"] == "completed" and row["stop_reason"] == "stop"
            assert row["error_message"] is None and row["final_answer"] == "研究结论"
            assert row["thinking_blocks"] == [{"type": "thinking", "thinking": "综合证据"}]
            assert (row["tool_call_count"], row["turn_count"], row["usage"]["totalTokens"]) == (1, 2, 14)
            assert row["scenario"] == good["scenario"] and row["metadata"] == good["metadata"]
            tool, = row["tool_calls"]
            trace, = traces
            assert tool["raw_ref"] == trace["raw_ref"] and trace["run_id"] == row["run_id"]
            assert tool["proxy_alignment"] == "aligned" and tool["mock_mode"] is True
            assert tool["status"] == trace["scenario"] == "conflict"
            assert trace["tool_name"] == "get_valuation"
        else:
            assert row["status"] == "failed" and row["termination_reason"] == "assistant_error"
            assert row["stop_reason"] == "length" and row["error_message"]
            assert row["tool_calls"] == traces == []

    batch.write([good, {**flaky, "query": "good", "mock_config": good["mock_config"]}])
    assert eval_runner.main(options) == 0
    assert capsys.readouterr().out.startswith("total=4 completed=0 skipped=4 failed=0")
    assert batch.results() == initial and invocation_count == 4
    assert eval_runner.main([*options, "--retry-failed"]) == 0
    assert capsys.readouterr().out.startswith("total=4 completed=2 skipped=2 failed=0")
    retried = batch.results()
    assert retried[:4] == initial and invocation_count == 6
    assert {(row["case_id"], row["repeat_idx"], row["status"]) for row in retried[4:]} == {
        ("flaky", 0, "completed"), ("flaky", 1, "completed"),
    }
    assert len({row["run_id"] for row in retried}) == 6

    assert batch.run("--config-version", "shared", "--repeats", "2").startswith("total=4 completed=4 skipped=0")
    assert {row["engine"] for row in batch.results()[6:]} == {"pi"}
    assert eval_runner.main([*options, "--retry-failed"]) == 0
    assert capsys.readouterr().out.startswith("total=4 completed=0 skipped=4 failed=0")
    assert invocation_count == 6
