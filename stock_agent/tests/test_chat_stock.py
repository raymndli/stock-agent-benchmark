from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import chat_stock
from pi_agent import (
    DEFAULT_CHAT_SYSTEM_PROMPT, DEFAULT_MODEL, DEFAULT_SESSION_DIR, DEFAULT_SKILLS_DIR, DEFAULT_THINKING,
    PROXY_TOOLS,
)
from proxy_mcp.schemas import MARKET_TZ


def test_defaults_use_beijing_date():
    def now_in_zone(zone):
        assert zone == MARKET_TZ
        return datetime(2026, 2, 1, 17, tzinfo=timezone.utc).astimezone(zone)

    args = chat_stock.parse_args([], now_fn=now_in_zone)
    assert args.as_of == "2026-02-02"
    assert args.symbol is None and args.initial_prompt is None
    assert args.model == DEFAULT_MODEL and args.thinking == DEFAULT_THINKING
    assert args.session_dir == DEFAULT_SESSION_DIR
    assert args.system_prompt == DEFAULT_CHAT_SYSTEM_PROMPT and args.append_system_prompt is None
    assert args.skills_dir == DEFAULT_SKILLS_DIR
    assert not args.no_project_skills and not args.proxy_only
    assert args.pi_bin == "pi"
    assert not args.unlock_as_of and not args.continue_session and not args.resume and not args.no_session


def test_auto_analyze_normalizes_symbol_and_market_timestamp():
    args = chat_stock.parse_args([
        "--symbol", " 600519.sh ", "--as-of", "2026-02-01T17:15:00Z", "--auto-analyze",
        "--model", "other/provider-model", "--thinking", "high", "--provider-mode", "stub",
        "--name", "research", "--continue", "--unlock-as-of",
    ])
    assert args.symbol == "600519.SH"
    assert args.as_of == "2026-02-02T01:15:00+08:00"
    assert args.initial_prompt == "请对股票 600519.SH 进行全面分析，截止日期为 2026-02-02T01:15:00+08:00。"
    assert args.model == "other/provider-model" and args.thinking == "high" and args.provider_mode == "stub"
    assert args.name == "research" and args.continue_session and args.unlock_as_of


@pytest.mark.parametrize(("argv", "error"), [
    (["--no-session", "--continue"], "--no-session cannot be combined"),
    (["--no-session", "--resume"], "--no-session cannot be combined"),
    (["--no-session", "--session-id", "abc"], "--no-session cannot be combined"),
    (["--continue", "--resume"], "--continue cannot be combined"),
    (["--auto-analyze"], "--auto-analyze requires --symbol"),
    (["--auto-analyze", "--symbol", "600519.SH", "--initial-prompt", "hi"], "--auto-analyze cannot be combined"),
    (["--symbol", "bad symbol"], "invalid stock symbol"),
    (["--symbol", ""], "invalid stock symbol"),
    (["--as-of", "yesterday"], "expected an ISO date or timestamp"),
    (["--as-of", "2025-02-30"], "day is out of range"),
    (["--provider-mode", "other"], "invalid choice"),
])
def test_invalid_args(argv, error, capsys):
    with pytest.raises(SystemExit) as exc:
        chat_stock.parse_args(argv)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_print_command_outputs_json_and_summary_without_launching(tmp_path, monkeypatch, capsys):
    run = Mock()
    monkeypatch.setattr(chat_stock.subprocess, "run", run)
    session_dir = tmp_path / "sessions with spaces"
    assert chat_stock.main([
        "--symbol", "000001.sz", "--as-of", "2026-03-05", "--auto-analyze", "--print-command",
        "--provider-mode", "stub", "--session-dir", str(session_dir), "--session-id", "known-id",
    ]) == 0

    captured = capsys.readouterr()
    command = json.loads(captured.out)
    assert command[0] == "pi"
    assert "--mode" not in command
    assert "--no-extensions" in command and "builtin:mcp" in command and "builtin:tool-search" in command
    assert command[command.index("--tools") + 1] == "read,tool_search,mcp__*"
    assert "--no-skills" in command
    assert command[command.index("--skill") + 1] == str(DEFAULT_SKILLS_DIR)
    assert command[command.index("--system-prompt") + 1] == str(DEFAULT_CHAT_SYSTEM_PROMPT)
    assert "--append-system-prompt" not in command
    assert command[command.index("--session") + 1] == "known-id"
    assert command[command.index("--session-dir") + 1] == str(session_dir)
    assert command[-2:] == ["--", "请对股票 000001.SZ 进行全面分析，截止日期为 2026-03-05。"]
    assert "symbol=000001.SZ as_of=2026-03-05 provider_mode=stub" in captured.err
    assert Path(captured.err.strip().split("trace=", 1)[1]).parent.is_dir()
    run.assert_not_called()


def test_main_launches_interactive_pi_and_returns_exit_status(tmp_path, monkeypatch):
    run = Mock(return_value=SimpleNamespace(returncode=7))
    monkeypatch.setattr(chat_stock.subprocess, "run", run)
    monkeypatch.setenv("EVAL_PROVIDER_MODE", "stub")
    monkeypatch.setenv("STOCK_SYMBOL", "OLD")
    monkeypatch.chdir(tmp_path)
    assert chat_stock.main([
        "--as-of", "2026-03-05", "--unlock-as-of", "--session-dir", "sessions", "--resume", "--name", "review",
        "--pi-bin", "./fake-pi", "--system-prompt", "sop.md", "--append-system-prompt", "addendum.md",
        "--skills-dir", ".pi/skills/custom", "--initial-prompt", "--literal text",
    ]) == 7

    run.assert_called_once()
    (command,) = run.call_args.args
    kwargs = run.call_args.kwargs
    assert kwargs.keys() == {"cwd", "env"}
    assert kwargs["cwd"] == chat_stock.PROJECT_DIR
    assert command[0] == str(tmp_path / "fake-pi")
    assert "--mode" not in command and "--resume" in command
    assert command[command.index("--name") + 1] == "review"
    assert command[command.index("--system-prompt") + 1] == str(tmp_path / "sop.md")
    assert command[command.index("--append-system-prompt") + 1] == str(tmp_path / "addendum.md")
    assert command[command.index("--skill") + 1] == str(tmp_path / ".pi" / "skills" / "custom")
    assert command[-2:] == ["--", "--literal text"]

    env = kwargs["env"]
    assert "STOCK_SYMBOL" not in env
    assert env["STOCK_AS_OF"] == "2026-03-05" and env["STOCK_STRICT_AS_OF"] == "0"
    assert env["EVAL_PROVIDER_MODE"] == "stub"
    assert env["STOCK_ENABLE_EXTERNAL_MCP"] == "1"
    trace = Path(env["EVAL_TRACE_LOG_PATH"])
    assert trace.parent.is_dir()
    assert trace.parent.name == env["EVAL_RUN_ID"]
    assert trace.is_relative_to(tmp_path / "sessions")


@pytest.mark.parametrize(("flag", "external_mcp", "skills_enabled"), [
    ("--proxy-only", "0", True),
    ("--no-project-skills", "1", False),
])
def test_main_can_disable_external_mcp_or_project_skills(tmp_path, monkeypatch, flag, external_mcp, skills_enabled):
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(chat_stock.subprocess, "run", run)

    assert chat_stock.main(["--session-dir", str(tmp_path), flag]) == 0

    (command,) = run.call_args.args
    assert run.call_args.kwargs["env"]["STOCK_ENABLE_EXTERNAL_MCP"] == external_mcp
    assert "--no-extensions" in command and "builtin:mcp" in command
    assert ("builtin:tool-search" in command) == (external_mcp == "1")
    expected_tools = "read,tool_search,mcp__*" if external_mcp == "1" else ",".join(("read", *PROXY_TOOLS))
    assert command[command.index("--tools") + 1] == expected_tools
    assert "--no-skills" in command
    if skills_enabled:
        assert command[command.index("--skill") + 1] == str(DEFAULT_SKILLS_DIR)
    else:
        assert "--skill" not in command


def test_main_reports_launch_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(chat_stock.subprocess, "run", Mock(side_effect=FileNotFoundError("missing pi")))
    assert chat_stock.main(["--session-dir", str(tmp_path), "--no-session"]) == 1
    assert "chat_stock: missing pi" in capsys.readouterr().err
