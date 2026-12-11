import asyncio
import json
import os
from pathlib import Path
import signal
import textwrap
from types import MappingProxyType

import pytest

import pi_agent
from pi_agent import CORE_SIX_PROXY_TOOLS, PiStockSession, build_pi_command, build_pi_env, resolve_provider_mode
from proxy_mcp.schemas import CORE_SIX_TOOLS


def test_environment_precedence_and_stock_defaults(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "SOURCE=dotenv\nDOTENV_ONLY=yes\nLITERAL=${SOURCE}\nBARE_KEY\n"
        "STOCK_SYMBOL=OLD\nSTOCK_AS_OF=2000-01-01\nEVAL_MOCK_FILE=old.json\n"
        "EVAL_PROVIDER_MODE=stub\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(pi_agent, "PROJECT_DIR", tmp_path)
    monkeypatch.setenv("PROCESS_ONLY", "from-process")
    monkeypatch.setenv("STOCK_ENABLE_EXTERNAL_MCP", "0")
    trace_path = tmp_path / "proxy_trace.jsonl"
    env = build_pi_env(
        run_id="test", trace_path=trace_path, provider_mode="routed", symbol="600519.SH",
        as_of="2026-01-05", strict_as_of=False, model_format="full", max_response_bytes=123,
        max_tool_bytes=456, mock_config={"get_prices": {"scenario": "empty"}},
        disable_compaction=True, enable_external_mcp=False,
        base_env={"SOURCE": "base", "EVAL_RUN_ID": "old-run", "STOCK_ENABLE_EXTERNAL_MCP": "1"},
    )
    assert env == {
        "SOURCE": "base", "DOTENV_ONLY": "yes", "LITERAL": "${SOURCE}",
        "STOCK_SYMBOL": "600519.SH", "STOCK_AS_OF": "2026-01-05", "EVAL_RUN_ID": "test",
        "EVAL_TRACE_LOG_PATH": str(trace_path), "EVAL_PROVIDER_MODE": "routed", "EVAL_MODEL_FORMAT": "full",
        "EVAL_MAX_RESPONSE_BYTES": "123", "STOCK_PI_MAX_TOOL_BYTES": "456", "EVAL_MOCK_FILE": "",
        "EVAL_MOCK_CONFIG": '{"get_prices":{"scenario":"empty"}}',
        "STOCK_STRICT_AS_OF": "0", "STOCK_DISABLE_COMPACTION": "1",
        "STOCK_ENABLE_EXTERNAL_MCP": "0",
    }

    monkeypatch.setenv("STOCK_SYMBOL", "INHERITED")
    monkeypatch.setenv("STOCK_AS_OF", "2001-01-01")
    defaults = build_pi_env(run_id="another", trace_path=trace_path, provider_mode="stub")
    assert defaults["PROCESS_ONLY"] == "from-process"
    assert "STOCK_SYMBOL" not in defaults and "STOCK_AS_OF" not in defaults
    assert defaults["EVAL_MOCK_CONFIG"] == "{}"
    assert defaults["EVAL_MODEL_FORMAT"] == "compact"
    assert defaults["EVAL_MAX_RESPONSE_BYTES"] == defaults["STOCK_PI_MAX_TOOL_BYTES"] == "0"
    assert defaults["STOCK_STRICT_AS_OF"] == "1"
    assert defaults["STOCK_DISABLE_COMPACTION"] == "0"
    assert defaults["STOCK_ENABLE_EXTERNAL_MCP"] == "1"


@pytest.mark.parametrize("mock_file", [Path("mock_config.json"), "~/mock_config.json"])
def test_build_pi_env_mock_file_takes_precedence(tmp_path, monkeypatch, mock_file):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    env = build_pi_env(
        run_id="test", trace_path=tmp_path / "proxy_trace.jsonl", provider_mode="stub",
        mock_config={"get_prices": "timeout"}, mock_file=mock_file,
        base_env={"EVAL_MOCK_CONFIG": '{"get_news":"empty"}', "EVAL_MOCK_FILE": "previous.json"},
    )
    assert env["EVAL_MOCK_FILE"] == str(tmp_path / "mock_config.json")
    assert env["EVAL_MOCK_CONFIG"] == ""


def test_resolve_provider_mode_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("EVAL_PROVIDER_MODE", raising=False)
    assert resolve_provider_mode(None, tmp_path) == "routed"
    (tmp_path / ".env").write_text("EVAL_PROVIDER_MODE=' StuB '\n", encoding="utf-8")
    assert resolve_provider_mode(None, tmp_path) == "stub"
    monkeypatch.setenv("EVAL_PROVIDER_MODE", "routed")
    assert resolve_provider_mode(None, tmp_path) == "routed"
    assert resolve_provider_mode("stub", tmp_path) == "stub"
    monkeypatch.setenv("EVAL_PROVIDER_MODE", "invalid")
    assert resolve_provider_mode(None, tmp_path) == "routed"


def test_build_pi_command_defaults():
    root = pi_agent.PROJECT_DIR
    assert build_pi_command() == [
        "pi", "--approve", "--no-extensions", "-e", "builtin:mcp", "-e", "builtin:tool-search",
        "-e", str(root / ".pi" / "extensions" / "stock-research" / "index.ts"),
        "--no-context-files", "--no-skills", "--skill", str(root / ".pi" / "skills"),
        "--no-prompt-templates", "--tools", "read,tool_search,mcp__*",
        "--system-prompt", str(root / "prompts" / "stock_chat_system.md"),
        "--model", "deepseek/deepseek-flash", "--thinking", "low",
        "--session-dir", str(root / "logs" / "pi_sessions"),
    ]


def test_build_pi_command_proxy_only_without_project_skills():
    command = build_pi_command(enable_external_mcp=False, skills_dir=None)
    assert "--no-extensions" in command
    assert [command[index + 1] for index, arg in enumerate(command) if arg == "-e"] == [
        "builtin:mcp", str(pi_agent.DEFAULT_EXTENSION),
    ]
    assert "--no-skills" in command and "--skill" not in command
    assert command[command.index("--tools") + 1].split(",") == [
        "read", *CORE_SIX_PROXY_TOOLS, "mcp__stock_eval_proxy__calculate", "mcp__stock_eval_proxy__get_corporate_actions",
        "mcp__stock_eval_proxy__get_shareholders", "mcp__stock_eval_proxy__get_trading_sentiment",
        "mcp__stock_eval_proxy__get_macro_industry",
    ]


@pytest.mark.parametrize("proxy_tools", [CORE_SIX_TOOLS, CORE_SIX_PROXY_TOOLS, ()])
def test_proxy_only_tool_whitelist(proxy_tools, tmp_path):
    expected = ",".join(("read", *CORE_SIX_PROXY_TOOLS)) if proxy_tools else "read"
    options = dict(enable_external_mcp=False, proxy_tools=proxy_tools, session_dir=tmp_path)
    for command in (build_pi_command(**options), PiStockSession(**options)._command):
        assert command[command.index("--tools") + 1] == expected


def test_proxy_only_whitelist_rejects_tool_patterns():
    with pytest.raises(ValueError, match="Unknown stock proxy tool"):
        build_pi_command(enable_external_mcp=False, proxy_tools=["get_prices,mcp__*"])


def test_build_pi_command_rpc_and_tui_options(tmp_path):
    rpc = build_pi_command(
        pi_bin=tmp_path / "fake pi", mode="rpc", model=None, thinking=None, append_system_prompt=None,
        extension_path=tmp_path / "extension.ts", system_prompt=tmp_path / "sop.md", no_session=True,
        session_name="research", initial_prompt="sent through RPC",
    )
    assert rpc[0] == str(tmp_path / "fake pi")
    assert rpc[rpc.index("--system-prompt") + 1] == str(tmp_path / "sop.md")
    assert str(tmp_path / "extension.ts") in rpc
    assert rpc[rpc.index("--mode") + 1] == "rpc"
    assert rpc[rpc.index("--name") + 1] == "research"
    assert "--no-session" in rpc
    assert not set(rpc).intersection(("--", "--session-dir", "--model", "--thinking", "--append-system-prompt"))

    tui = build_pi_command(
        session_dir=tmp_path, session_id="abc123", initial_prompt="--literal prompt",
        append_system_prompt=pi_agent.DEFAULT_MULTITURN_ADDON,
    )
    assert tui[tui.index("--session-dir") + 1] == str(tmp_path)
    assert tui[tui.index("--session") + 1] == "abc123"
    assert tui[tui.index("--append-system-prompt") + 1] == str(pi_agent.DEFAULT_MULTITURN_ADDON)
    assert tui[-2:] == ["--", "--literal prompt"]
    assert "--continue" in build_pi_command(continue_session=True)
    assert "--resume" in build_pi_command(resume=True)


@pytest.fixture
def fake_pi(tmp_path):
    executable = tmp_path / "fake-pi"
    executable.write_text(textwrap.dedent(r'''
        #!/usr/bin/env python3
        import json
        import os
        import signal
        import subprocess
        import sys
        import time

        assert sys.argv[sys.argv.index("--mode") + 1] == "rpc"
        print("fake Pi started", file=sys.stderr, flush=True)

        def send(*records):
            payload = b"".join(json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\r\n" for r in records)
            if b"\xe2\x80\xa8" in payload:
                split = payload.index(b"\xe2\x80\xa8") + 1
                sys.stdout.buffer.write(payload[:split])
                sys.stdout.buffer.flush()
                time.sleep(0.01)
                payload = payload[split:]
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()

        def respond(command, data=None, error=None):
            reply = {"type": "response", "id": command["id"], "command": command["type"], "success": error is None}
            if error is not None:
                reply["error"] = error
            if data is not None:
                reply["data"] = data
            send(reply)

        def update(kind, delta, index):
            return {"type": "message_update", "assistantMessageEvent": {
                "type": kind, "contentIndex": index, "delta": delta,
            }}

        def end_message(role, content, **fields):
            return {"type": "message_end", "message": {"role": role, "content": content, **fields}}

        def text(value):
            return {"type": "text", "text": value}

        settled = {"type": "agent_settled"}
        history = []
        child = None
        active = None
        deferred_state = None
        steer = None
        aborts = 0
        ids = set()

        def state():
            return {
                "pid": os.getpid(), "history": history, "child": child.pid if child else None,
                "isStreaming": active is not None, "aborts": aborts,
                "trace": os.environ["EVAL_TRACE_LOG_PATH"], "symbol": os.environ.get("STOCK_SYMBOL"),
                "run_id": os.environ["EVAL_RUN_ID"], "cwd": os.getcwd(),
                "argv": sys.argv[1:], "external_mcp": os.environ["STOCK_ENABLE_EXTERNAL_MCP"],
                "env_source": os.environ.get("TEST_PI_ENV_SOURCE"),
                "process_only": os.environ.get("TEST_PI_PROCESS_ONLY"),
            }

        for raw in sys.stdin.buffer:
            command = json.loads(raw)
            kind = command["type"]
            assert command["id"] not in ids
            ids.add(command["id"])
            if kind == "prompt":
                message = command["message"]
                if message == "/handled":
                    respond(command, {"disposition": "handled"})
                    continue
                if message == "rejected":
                    respond(command, error="prompt rejected")
                    continue
                if message == "exit":
                    respond(command, {"disposition": "started"})
                    print("unexpected exit", file=sys.stderr, flush=True)
                    os._exit(23)
                if message in {"control", "hang", "stubborn"}:
                    active = message
                    if message == "stubborn":
                        signal.signal(signal.SIGCHLD, signal.SIG_IGN)
                        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                        signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    respond(command, {"disposition": "started"})
                    send({"type": "agent_start"})
                    continue
                if message == "partial":
                    respond(command, {"disposition": "started"})
                    send(update("thinking_delta", "check", 0), update("text_delta", "x" * 70_000, 1),
                         end_message("assistant", [], stopReason="error", errorMessage="provider failed"), settled)
                    continue

                history.append(message)
                if len(history) == 1:
                    tool = {"toolCallId": "call-1", "toolName": "mcp__stock_eval_proxy__get_prices"}
                    thinking = {"type": "thinking", "thinking": "核对数据", "thinkingSignature": "signature"}
                    send({"type": "agent_start"}, update("thinking_delta", "核对", 0),
                         update("thinking_delta", "数据", 0), update("text_delta", "查价。", 1),
                         end_message("assistant", [thinking, text("查价。")], stopReason="toolUse",
                                     usage={"input": 10, "output": 2, "cost": {"total": 0.25}}),
                         {"type": "tool_execution_start", **tool, "args": {"symbol": "600519.SH"}},
                         {"type": "tool_execution_end", **tool, "isError": False, "result": {"content": [text("raw")]}},
                         end_message("toolResult", [text("to model")], **tool, isError=False),
                         {"type": "agent_end"}, {"type": "compaction_start", "reason": "threshold"},
                         {"type": "compaction_end", "aborted": False})
                answer = "答复\u2028小节\u2029段落 " + message
                send(update("text_delta", answer, 0),
                     end_message("assistant", [text(answer)], stopReason="stop",
                                 usage={"input": 20, "output": 3, "cost": {"total": 0.5}}), settled)
                # A fast run may send its events before the prompt acknowledgement.
                respond(command, {"disposition": "started"})
            elif kind == "get_state":
                if active == "control" and steer is None:
                    deferred_state = command
                else:
                    respond(command, state())
            elif kind == "steer":
                steer = command["message"]
                respond(command, {"disposition": "queued"})
                if deferred_state is not None:
                    respond(deferred_state, state())
                    deferred_state = None
            elif kind == "follow_up":
                respond(command, {"disposition": "queued"})
                send(end_message("assistant", [text(steer + " / " + command["message"])], stopReason="stop"), settled)
                active = None
            elif kind == "abort":
                aborts += 1
                if active != "stubborn":
                    if active:
                        send(end_message("assistant", [], stopReason="aborted", errorMessage="stopped"), settled)
                    active = None
                    respond(command)
            elif kind == "compact":
                if command.get("customInstructions") != "hang":
                    respond(command, {"summary": command.get("customInstructions", "default"), "tokensBefore": 123})
            elif kind == "new_session":
                history.clear()
                respond(command, {"cancelled": False})
            else:
                respond(command, error="unknown command")

        if active == "stubborn":
            time.sleep(60)
    ''').lstrip("\n"), encoding="utf-8")
    executable.chmod(0o755)
    return executable


@pytest.mark.parametrize("use_base_env", [False, True])
def test_rpc_base_env_passthrough(fake_pi, tmp_path, monkeypatch, use_base_env):
    monkeypatch.setattr(pi_agent, "PROJECT_DIR", tmp_path)
    (tmp_path / ".env").write_text("TEST_PI_ENV_SOURCE=dotenv\n", encoding="utf-8")
    monkeypatch.setenv("TEST_PI_ENV_SOURCE", "process")
    monkeypatch.setenv("TEST_PI_PROCESS_ONLY", "inherited")
    base_env = MappingProxyType({
        "PATH": os.environ.get("PATH", os.defpath),
        "TEST_PI_ENV_SOURCE": "base",
        "EVAL_RUN_ID": "overridden",
    })

    async def run():
        options = {"base_env": base_env} if use_base_env else {}
        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path, run_id="test", **options) as session:
            return await session.get_state()

    state = asyncio.run(run())
    assert state["env_source"] == ("base" if use_base_env else "process")
    assert state["process_only"] == (None if use_base_env else "inherited")
    assert state["run_id"] == "test"


@pytest.mark.parametrize("proxy_only", [False, True])
def test_rpc_launches_with_matching_mcp_and_skills_settings(fake_pi, tmp_path, proxy_only):
    async def run():
        options = {"enable_external_mcp": False, "skills_dir": None} if proxy_only else {}
        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path, **options) as session:
            state = await session.get_state()
        return state

    state = asyncio.run(run())
    command = state["argv"]
    assert "--no-extensions" in command and "builtin:mcp" in command
    assert "--no-skills" in command
    assert command[command.index("--system-prompt") + 1] == str(pi_agent.DEFAULT_CHAT_SYSTEM_PROMPT)
    assert "--append-system-prompt" not in command
    tools = command[command.index("--tools") + 1]
    if proxy_only:
        assert state["external_mcp"] == "0"
        assert "builtin:tool-search" not in command
        assert tools == ",".join(("read", *pi_agent.PROXY_TOOLS))
        assert "--skill" not in command
    else:
        assert state["external_mcp"] == "1"
        assert "builtin:tool-search" in command
        assert tools == "read,tool_search,mcp__*"
        assert command[command.index("--skill") + 1] == str(pi_agent.DEFAULT_SKILLS_DIR)


def test_rpc_multiturn_streaming_and_event_log(fake_pi, tmp_path):
    async def run():
        text_deltas = []
        thinking_deltas = []
        events = []

        async def on_thinking(delta):
            await asyncio.sleep(0)
            thinking_deltas.append(delta)

        async def on_event(event):
            await asyncio.sleep(0)
            events.append(event["type"])

        session_dir = tmp_path / "sessions"
        async with PiStockSession(
            pi_bin=fake_pi, session_dir=session_dir, run_id="run", no_session=True,
            symbol="600519.SH", provider_mode="stub",
        ) as session:
            await session.start()
            initial = await session.get_state()
            first = await session.ask(
                "第一问\u2028继续\u2029研究", timeout_seconds=3, on_text_delta=text_deltas.append,
                on_thinking_delta=on_thinking, on_event=on_event,
            )
            assert first.turn_index == 1
            assert first.prompt == "第一问\u2028继续\u2029研究"
            assert first.text == "查价。答复\u2028小节\u2029段落 " + first.prompt
            assert first.text == "".join(text_deltas)
            assert thinking_deltas == ["核对", "数据"]
            assert first.thinking_blocks == [
                {"type": "thinking", "thinking": "核对数据", "thinkingSignature": "signature"},
            ]
            assert first.tool_calls == [{
                "tool_call_id": "call-1", "tool_name": "mcp__stock_eval_proxy__get_prices",
                "args": {"symbol": "600519.SH"}, "is_error": False,
                "result": {"content": [{"type": "text", "text": "raw"}]}, "model_text": "to model",
            }]
            assert first.usage == {"input": 30, "output": 5, "cost": {"total": 0.75}}
            assert first.compacted
            assert [event["type"] for event in first.compaction_events] == ["compaction_start", "compaction_end"]
            assert events.index("agent_end") < events.index("compaction_start") < events.index("agent_settled")
            assert first.stop_reason == "stop" and first.error_message is None
            assert first.disposition == "started" and first.duration_ms >= 0

            second = await session.ask("第二问", timeout_seconds=3)
            assert second.turn_index == 2
            assert second.text == "答复\u2028小节\u2029段落 第二问"
            assert not second.tool_calls and not second.thinking_blocks and not second.compacted
            assert second.usage == {"input": 20, "output": 3, "cost": {"total": 0.5}}
            current = await session.get_state()
            assert current["history"] == [first.prompt, second.prompt]
            assert current["pid"] == initial["pid"]
            assert current["symbol"] == "600519.SH" and current["run_id"] == "run"
            assert Path(current["cwd"]) == pi_agent.PROJECT_DIR
            assert Path(current["trace"]) == session.trace_path

            run_dir = session_dir / "rpc_runs" / "run"
            assert session.events_path == run_dir / "pi_events.jsonl"
            assert session.stderr_path == run_dir / "pi_stderr.log"
            assert session.trace_path == run_dir / "proxy_trace.jsonl"
            raw = session.events_path.read_bytes()
            assert "\u2028小节\u2029段落".encode() in raw and b"\r\n" in raw
            records = [json.loads(line) for line in raw.split(b"\n") if line]
            assert sum(record["type"] == "agent_settled" for record in records) == 2
            assert len([record for record in records if record.get("command") == "prompt"]) == 2
            assert "fake Pi started" in session.stderr_path.read_text(encoding="utf-8")

        with pytest.raises(ProcessLookupError):
            os.kill(initial["pid"], 0)
        await session.close()

    asyncio.run(run())


def test_rpc_handled_and_rejected_prompt(fake_pi, tmp_path):
    async def run():
        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path) as session:
            await session.get_state()
            async with asyncio.timeout(1):
                result = await session.ask("/handled", timeout_seconds=10)
            assert result.disposition == "handled"
            assert result.text == "" and result.stop_reason is None
            assert all(b'"type": "agent_settled"' not in line for line in session.events_path.read_bytes().split(b"\n"))
            with pytest.raises(RuntimeError, match="prompt rejected"):
                await session.ask("rejected", timeout_seconds=3)
            assert (await session.get_state())["aborts"] == 0

    asyncio.run(run())


def test_rpc_large_delta_and_partial_assistant_output(fake_pi, tmp_path):
    async def run():
        text_deltas = []
        thinking_deltas = []

        async def on_text(delta):
            await asyncio.sleep(0)
            text_deltas.append(delta)

        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path) as session:
            result = await session.ask(
                "partial", timeout_seconds=3, on_text_delta=on_text, on_thinking_delta=thinking_deltas.append,
            )
            assert result.text == "x" * 70_000 and text_deltas == [result.text]
            assert result.thinking_blocks == [{"type": "thinking", "thinking": "check"}]
            assert thinking_deltas == ["check"]
            assert result.stop_reason == "error" and result.error_message == "provider failed"

    asyncio.run(run())


def test_rpc_controls_and_out_of_order_responses(fake_pi, tmp_path):
    async def run():
        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path) as session:
            active = asyncio.Event()

            def on_event(event):
                if event["type"] == "agent_start":
                    active.set()

            async with asyncio.timeout(3):
                turn = asyncio.create_task(session.ask("control", on_event=on_event))
                await active.wait()
                state = asyncio.create_task(session.get_state())
                await asyncio.sleep(0)
                assert await session.steer("redirect") == {"disposition": "queued"}
                assert (await state)["isStreaming"] is True
                assert await session.follow_up("next") == {"disposition": "queued"}
                assert (await turn).text == "redirect / next"

                assert await session.compact("Keep valuations") == {"summary": "Keep valuations", "tokensBefore": 123}
                assert (await session.compact())["summary"] == "default"
                with pytest.raises(TimeoutError):
                    await session.compact("hang", timeout_seconds=0.05)
                await session.ask("remember me")
                assert (await session.get_state())["history"] == ["remember me"]
                assert await session.new_session() == {"cancelled": False}
                assert (await session.get_state())["history"] == []

                active.clear()
                turn = asyncio.create_task(session.ask("hang", on_event=on_event))
                await active.wait()
                assert await session.abort() == {}
                result = await turn
                assert result.stop_reason == "aborted" and result.error_message == "stopped"

    asyncio.run(run())


def test_rpc_timeout_aborts_and_session_recovers(fake_pi, tmp_path):
    async def run():
        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path) as session:
            initial = await session.get_state()
            with pytest.raises(TimeoutError, match="Pi prompt exceeded"):
                await session.ask("hang", timeout_seconds=0.05)
            state = await session.get_state()
            assert state["aborts"] == 1 and not state["isStreaming"]
            assert (await session.ask("recovered", timeout_seconds=3)).text.endswith("recovered")
        with pytest.raises(ProcessLookupError):
            os.kill(initial["pid"], 0)

    asyncio.run(run())


def test_rpc_close_kills_stubborn_process_group(fake_pi, tmp_path, monkeypatch):
    monkeypatch.setattr(pi_agent, "_SHUTDOWN_GRACE", 0.2)
    monkeypatch.setattr(pi_agent, "_ABORT_GRACE", 0.1)

    async def run():
        async with PiStockSession(pi_bin=fake_pi, session_dir=tmp_path) as session:
            await session.get_state()
            with pytest.raises(TimeoutError):
                await session.ask("stubborn", timeout_seconds=0.1)
            state = await session.get_state()
            assert state["aborts"] == 1 and state["child"] is not None
            process = session._process
        assert process.returncode == -signal.SIGKILL
        for pid in (state["pid"], state["child"]):
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    asyncio.run(run())


def test_rpc_unexpected_exit_wakes_waiting_prompt(fake_pi, tmp_path):
    async def run():
        async with PiStockSession(
            pi_bin=fake_pi, session_dir=tmp_path / "sessions", events_path=tmp_path / "out" / "events.jsonl",
            stderr_path=tmp_path / "err" / "stderr.log", trace_path=tmp_path / "trace" / "tools.jsonl",
        ) as session:
            with pytest.raises(RuntimeError, match="Pi RPC process exited"):
                await session.ask("exit", timeout_seconds=3)
            with pytest.raises(RuntimeError, match="exited"):
                await session.get_state()
            assert "unexpected exit" in session.stderr_path.read_text(encoding="utf-8")
            assert session.events_path.exists() and session.trace_path.parent.is_dir()

    asyncio.run(run())
