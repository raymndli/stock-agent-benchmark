"""Test the single-stock CLI and its use of the shared runner."""

from datetime import datetime, timezone
import json
from pathlib import Path

import httpx
import pytest

import agent_runtime
import python_agent
import run_stock


def test_default_as_of_uses_beijing_date():
    utc_now = datetime(2026, 11, 29, 16, 15, tzinfo=timezone.utc)

    def now(tz):
        assert tz.key == "Asia/Shanghai"
        return utc_now.astimezone(tz)

    args = run_stock.parse_args(["--symbol", " 600519.sh "], now_fn=now)

    assert utc_now.date().isoformat() == "2026-11-29"
    assert args.as_of == "2026-11-30"
    assert args.symbol == "600519.SH"
    assert args.query is None
    assert args.output_dir == run_stock.PROJECT / "logs" / "single_runs"
    assert args.system_prompt == run_stock.PROJECT / "prompts" / "stock_analyst_sop.md"
    assert args.pi_bin == "pi"
    assert (args.engine, args.model, args.max_response_bytes) == ("python", "deepseek-flash", 200_000)
    assert (args.timeout_seconds, args.max_tool_calls, args.max_turns) == (240, 20, 12)


@pytest.mark.parametrize(("value", "expected"), [
    ("2026-11-29", "2026-11-29"),
    ("2026-11-29T16:15:30Z", "2026-11-30T00:15:30+08:00"),
    ("2026-11-30 12:30", "2026-11-30T12:30:00+08:00"),
])
def test_explicit_as_of(value, expected):
    args = run_stock.parse_args(["--symbol", "600519.SH", "--as-of", value])

    assert args.as_of == expected


@pytest.mark.parametrize(("argv", "error"), [
    ([], "--symbol"),
    (["--symbol", "600519..SH"], "--symbol: invalid stock symbol"),
    (["--symbol", "AAPL", "--as-of", "2026/11/29"], "--as-of: expected an ISO date or timestamp"),
    (["--symbol", "AAPL", "--as-of", "2026-02-30"], "--as-of:"),
    (["--symbol", "AAPL", "--query", " \t"], "--query must be nonempty"),
    (["--symbol", "AAPL", "--timeout-seconds", "nan"], "timeout-seconds must be finite and positive"),
    (["--symbol", "AAPL", "--max-turns", "-1"], "tool/turn budgets must be nonnegative"),
    (["--symbol", "AAPL", "--engine", "invalid"], "invalid choice"),
    (["--symbol", "AAPL", "--max-response-bytes", "-1"], "--max-response-bytes must be nonnegative"),
    (["--symbol", "AAPL", "--engine", "pi", "--max-response-bytes", "-1"], "--max-response-bytes must be nonnegative"),
])
def test_invalid_arguments(argv, error, capsys):
    with pytest.raises(SystemExit) as exc:
        run_stock.main(argv)

    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_explicit_query():
    custom_query = "请结合历史利润率分析公司的盈利能力。"
    args = run_stock.parse_args(["--symbol", "AAPL", "--query", custom_query])
    assert args.query == custom_query


def test_pi_engine_model_and_response_limit_defaults():
    args = run_stock.parse_args(["--symbol", "AAPL", "--engine", "pi"])
    assert args.engine == "pi" and args.model is None and args.max_response_bytes == 18_000
    args = run_stock.parse_args(["--symbol", "AAPL", "--engine", "pi", "--max-response-bytes", "0"])
    assert args.max_response_bytes == 0


def test_provider_mode_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(run_stock, "PROJECT", tmp_path)
    monkeypatch.delenv("EVAL_PROVIDER_MODE", raising=False)
    argv = ["--symbol", "AAPL"]

    assert run_stock.parse_args(argv).provider_mode == "routed"
    (tmp_path / ".env").write_text("EVAL_PROVIDER_MODE=' StUb '\n", encoding="utf-8")
    assert run_stock.parse_args(argv).provider_mode == "stub"
    monkeypatch.setenv("EVAL_PROVIDER_MODE", " routed ")
    assert run_stock.parse_args(argv).provider_mode == "routed"
    assert run_stock.parse_args([*argv, "--provider-mode", "stub"]).provider_mode == "stub"


@pytest.mark.parametrize("query", [None, "请分析近期公告。"], ids=["default", "explicit-query"])
@pytest.mark.parametrize(("status", "answer", "exit_code"), [
    ("completed", "# 研报\n\n研究结论。\n", 0),
    ("timeout", "", 1),
    ("failed", "已获取部分信息。", 1),
    ("budget_exceeded", "", 1),
])
def test_single_run_outputs(status, answer, exit_code, query, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "output dir"
    output_dir.mkdir()
    results_path = output_dir / "results.jsonl"
    previous_record = '{"run_id":"previous"}'
    results_path.write_text(previous_record + "\n", encoding="utf-8")
    sop_path = tmp_path / "sop.md"
    sop_path.write_text("证券研究 SOP\n", encoding="utf-8")
    run_dir = output_dir / "runs" / "test-run"
    report = run_dir / "report.md"
    report_copy = tmp_path / "reports" / "copy.md"
    result = {
        "run_id": run_dir.name,
        "status": status,
        "duration_ms": 123,
        "tool_call_count": 4,
        "turn_count": 2,
        "final_answer": answer,
        "pi_events_path": str(run_dir / "pi_events.jsonl"),
        "proxy_trace_path": str(run_dir / "proxy_trace.jsonl"),
        "pi_stderr_path": str(run_dir / "pi_stderr.log"),
    }
    expected_case = {"symbol": "600519.SH", "as_of": "2026-11-28", "mock_config": {}}
    expected_prompt = "请对股票 600519.SH 进行全面分析，截止日期为 2026-11-28。"
    query_options = []
    if query is not None:
        query_options = ["--query", query]
        expected_case["query"] = query
        expected_prompt = f"股票代码（symbol）：600519.SH\n数据截止时间（as_of，含）：2026-11-28\n\n研究问题：\n{query}"
    calls = []

    async def fake_run_case(args, case, repeat_idx, version, *, sop):
        calls.append(case)
        assert case["case_id"]
        assert {key: value for key, value in case.items() if key != "case_id"} == expected_case
        assert agent_runtime.command_for(args, case)[-2:] == ["--", expected_prompt]
        assert repeat_idx == 0
        assert args.output_dir == output_dir and args.system_prompt == sop_path
        assert args.report_path == report_copy and args.pi_bin == str(tmp_path / "fake-pi")
        assert args.engine == "pi"
        assert (args.model, args.thinking, args.provider_mode) == ("test-model", "xhigh", "stub")
        assert (args.timeout_seconds, args.max_tool_calls, args.max_turns) == (12.5, 4, 2)
        assert sop == "证券研究 SOP\n" and version == agent_runtime.version_for(args, sop)
        return result

    monkeypatch.setattr(agent_runtime, "run_case", fake_run_case)
    code = run_stock.main([
        "--symbol", " 600519.sh ", "--as-of", "2026-11-28", *query_options,
        "--output-dir", "output dir", "--system-prompt", "sop.md", "--report-path", "reports/copy.md",
        "--engine", "pi", "--pi-bin", "./fake-pi", "--model", "test-model", "--thinking", "xhigh",
        "--provider-mode", "stub",
        "--timeout-seconds", "12.5", "--max-tool-calls", "4", "--max-turns", "2",
    ])

    assert code == exit_code
    assert len(calls) == 1
    previous, current = results_path.read_text(encoding="utf-8").splitlines()
    assert previous == previous_record
    assert current == agent_runtime.compact(result)
    assert json.loads(current) == result
    if answer:
        assert report.read_text(encoding="utf-8") == answer
        assert report_copy.read_text(encoding="utf-8") == answer
    else:
        assert not report.exists()
        assert not report_copy.exists()

    captured = capsys.readouterr()
    for field in (
        "symbol=600519.SH", "as_of=2026-11-28", f"status={status}",
        "duration_ms=123", "tool_call_count=4", "turn_count=2", f"run_dir={run_dir}",
        f"report={report if answer else '-'}",
    ):
        assert field in captured.out
    assert not captured.err


@pytest.mark.parametrize(("limit", "expected_limit", "truncate", "copy_report"), [
    (None, 200_000, False, True),
    ("0", 0, False, False),
    ("30000", 30_000, True, True),
    ("30001", 30_001, False, False),
])
def test_single_stock_python_report(tmp_path, monkeypatch, capsys, limit, expected_limit, truncate, copy_report):
    monkeypatch.setattr(python_agent, "PROJECT_DIR", tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    output_dir = tmp_path / "output"
    system_prompt = tmp_path / "sop.md"
    system_prompt.write_text("证券研究 SOP\n", encoding="utf-8")
    report_copy = tmp_path / "reports" / "company.md"
    answer = "# 研报\n\n研究结论。\n"
    model = "deepseek-v4-pro" if copy_report and limit is not None else "deepseek-flash"
    requests = []
    original = python_agent.run_python_agent

    def complete(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        })

    async def capture_agent(prompt, **kwargs):
        assert kwargs["mocks"] == {}
        assert kwargs["max_response_bytes"] == expected_limit and kwargs["truncate_publications"] is truncate
        return await original(prompt, **kwargs, transport=httpx.MockTransport(complete))

    monkeypatch.setattr(python_agent, "run_python_agent", capture_agent)
    options = [
        "--symbol", "600519.sh", "--as-of", "2026-11-28", "--output-dir", str(output_dir),
        "--system-prompt", str(system_prompt), "--provider-mode", "stub",
    ]
    if limit is not None:
        options.extend(("--max-response-bytes", limit))
    if model != "deepseek-flash":
        options.extend(("--model", model))
    if copy_report:
        options.extend(("--report-path", str(report_copy)))
    assert run_stock.main(options) == 0

    request, = requests
    assert request["model"] == model
    assert request["messages"] == [
        {"role": "system", "content": "证券研究 SOP\n"},
        {"role": "user", "content": "请对股票 600519.SH 进行全面分析，截止日期为 2026-11-28。"},
    ]
    row = json.loads((output_dir / "results.jsonl").read_text(encoding="utf-8"))
    assert row["engine"] == "python" and row["status"] == "completed" and row["final_answer"] == answer
    run_dir = output_dir / "runs" / row["run_id"]
    assert row["case_id"] == "single:600519.SH:2026-11-28"
    assert Path(row["agent_events_path"]) == run_dir / "agent_events.jsonl"
    assert Path(row["proxy_trace_path"]) == run_dir / "proxy_trace.jsonl"
    assert Path(row["agent_events_path"]).is_file() and Path(row["proxy_trace_path"]).is_file()
    assert row["pi_events_path"] is None and row["pi_stderr_path"] is None
    assert (run_dir / "report.md").read_text(encoding="utf-8") == answer
    if copy_report:
        assert report_copy.read_text(encoding="utf-8") == answer
    captured = capsys.readouterr()
    assert f"report={run_dir / 'report.md'}" in captured.out and not captured.err


def test_missing_system_prompt_is_configuration_error(tmp_path, capsys):
    output_dir = tmp_path / "output"
    code = run_stock.main([
        "--symbol", "AAPL", "--system-prompt", str(tmp_path / "missing.md"), "--output-dir", str(output_dir),
    ])

    assert code == 2
    assert "missing.md" in capsys.readouterr().err
    assert not output_dir.exists()
