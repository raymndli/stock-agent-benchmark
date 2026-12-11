"""Shared Pi invocation settings and an asynchronous stock research RPC client."""

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from inspect import isawaitable
import json
import os
from pathlib import Path
import signal
from time import monotonic
from uuid import uuid4

from dotenv import dotenv_values

from agent_runtime import add_usage, compact, text_content
from proxy_mcp.schemas import CORE_SIX_TOOLS, TOOL_DESCRIPTIONS


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "deepseek/deepseek-flash"
DEFAULT_THINKING = "low"
DEFAULT_SOP = PROJECT_DIR / "prompts" / "stock_analyst_sop.md"
DEFAULT_MULTITURN_ADDON = PROJECT_DIR / "prompts" / "stock_multiturn_addon.md"
DEFAULT_CHAT_SYSTEM_PROMPT = PROJECT_DIR / "prompts" / "stock_chat_system.md"
DEFAULT_SKILLS_DIR = PROJECT_DIR / ".pi" / "skills"
DEFAULT_EXTENSION = PROJECT_DIR / ".pi" / "extensions" / "stock-research" / "index.ts"
DEFAULT_SESSION_DIR = PROJECT_DIR / "logs" / "pi_sessions"
_PROXY_TOOL_PREFIX = "mcp__stock_eval_proxy__"
PROXY_TOOLS = tuple(f"{_PROXY_TOOL_PREFIX}{name}" for name in TOOL_DESCRIPTIONS)
CORE_SIX_PROXY_TOOLS = tuple(f"{_PROXY_TOOL_PREFIX}{name}" for name in CORE_SIX_TOOLS)

_SHUTDOWN_GRACE = 3.0
_ABORT_GRACE = 1.0


def resolve_provider_mode(explicit, env_dir=PROJECT_DIR):
    """Resolve the proxy mode from the caller, process environment, or .env."""
    mode = explicit if explicit is not None else os.environ.get("EVAL_PROVIDER_MODE")
    if mode is None:
        mode = dotenv_values(Path(env_dir) / ".env", interpolate=False).get("EVAL_PROVIDER_MODE")
    return "stub" if (mode or "").strip().lower() == "stub" else "routed"


def build_pi_env(
    *, run_id, trace_path, provider_mode, symbol=None, as_of=None, strict_as_of=True,
    model_format="compact", max_response_bytes=0, max_tool_bytes=0, mock_config=None,
    mock_file: str | Path | None = None,
    disable_compaction=False, enable_external_mcp: bool = True, base_env=None,
) -> dict[str, str]:
    """Build the child environment with run-specific stock and proxy settings."""
    env = {
        key: value for key, value in dotenv_values(PROJECT_DIR / ".env", interpolate=False).items()
        if value is not None
    }
    env.update(os.environ if base_env is None else base_env)
    env.update(
        EVAL_RUN_ID=run_id,
        EVAL_TRACE_LOG_PATH=str(trace_path),
        EVAL_PROVIDER_MODE=provider_mode,
        EVAL_MODEL_FORMAT=model_format,
        EVAL_MAX_RESPONSE_BYTES=str(max_response_bytes),
        STOCK_PI_MAX_TOOL_BYTES=str(max_tool_bytes),
        EVAL_MOCK_CONFIG=compact({} if mock_config is None else mock_config) if mock_file is None else "",
        EVAL_MOCK_FILE=str(Path(mock_file).expanduser().resolve()) if mock_file is not None else "",
        STOCK_STRICT_AS_OF="1" if strict_as_of else "0",
        STOCK_DISABLE_COMPACTION="1" if disable_compaction else "0",
        STOCK_ENABLE_EXTERNAL_MCP="1" if enable_external_mcp else "0",
    )
    for key, value in (("STOCK_SYMBOL", symbol), ("STOCK_AS_OF", as_of)):
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def build_pi_command(
    *, pi_bin="pi", mode=None, model=DEFAULT_MODEL, thinking=DEFAULT_THINKING,
    system_prompt=DEFAULT_CHAT_SYSTEM_PROMPT, append_system_prompt=None,
    skills_dir=DEFAULT_SKILLS_DIR, enable_external_mcp=True,
    extension_path=DEFAULT_EXTENSION, session_dir=DEFAULT_SESSION_DIR, no_session=False,
    session_id=None, continue_session=False, resume=False, session_name=None, initial_prompt=None,
    proxy_tools: Sequence[str] | None = None,
) -> list[str]:
    """Build a Pi argument vector for TUI or RPC invocation."""
    command = [str(pi_bin), "--approve", "--no-extensions", "-e", "builtin:mcp"]
    if enable_external_mcp:
        command.extend(("-e", "builtin:tool-search"))
    command.extend(("-e", str(extension_path), "--no-context-files", "--no-skills"))
    if skills_dir is not None:
        command.extend(("--skill", str(skills_dir)))
    if enable_external_mcp:
        tools = "read,tool_search,mcp__*"
    else:
        selected_proxy_tools = PROXY_TOOLS if proxy_tools is None else tuple(
            _PROXY_TOOL_PREFIX + name.removeprefix(_PROXY_TOOL_PREFIX) for name in proxy_tools
        )
        for name in selected_proxy_tools:
            if name not in PROXY_TOOLS:
                raise ValueError(f"Unknown stock proxy tool: {name.removeprefix(_PROXY_TOOL_PREFIX)}")
        tools = ",".join(("read", *selected_proxy_tools))
    command.extend(("--no-prompt-templates", "--tools", tools, "--system-prompt", str(system_prompt)))
    for flag, value in (
        ("--append-system-prompt", append_system_prompt), ("--mode", mode), ("--model", model),
        ("--thinking", thinking), ("--session-dir", None if no_session else session_dir),
        ("--session", session_id), ("--name", session_name),
    ):
        if value is not None:
            command.extend((flag, str(value)))
    for flag, enabled in (("--no-session", no_session), ("--continue", continue_session), ("--resume", resume)):
        if enabled:
            command.append(flag)
    if mode != "rpc" and initial_prompt is not None:
        command.extend(("--", initial_prompt))
    return command


@dataclass
class TurnResult:
    """Aggregate assistant output and tool activity for one submitted prompt."""

    turn_index: int
    prompt: str
    text: str
    thinking_blocks: list[dict]
    tool_calls: list[dict]
    usage: dict
    compacted: bool
    compaction_events: list[dict]
    stop_reason: str | None
    error_message: str | None
    disposition: str | None
    duration_ms: int


async def _notify(callback, value):
    if callback is not None:
        result = callback(value)
        if isawaitable(result):
            await result


class _TurnEvents:
    def __init__(self):
        self.text = []
        self.thinking = []
        self.text_deltas = []
        self.thinking_deltas = {}
        self.calls = {}
        self.usage = {}
        self.compacted = False
        self.compaction_events = []
        self.stop_reason = None
        self.error_message = None

    def _streamed_thinking(self):
        return [{"type": "thinking", "thinking": "".join(parts)} for parts in self.thinking_deltas.values()]

    def _observe_assistant(self, message):
        self.text.append(text_content(message) or "".join(self.text_deltas))
        thinking = [block for block in message.get("content", []) if block.get("type") == "thinking"]
        self.thinking.extend(thinking or self._streamed_thinking())
        self.text_deltas.clear()
        self.thinking_deltas.clear()
        add_usage(self.usage, message.get("usage") or {})
        self.stop_reason = message.get("stopReason")
        self.error_message = message.get("errorMessage")

    def _tool_call(self, record):
        call_id = record["toolCallId"]
        call = self.calls.setdefault(call_id, {"tool_call_id": call_id})
        if "toolName" in record:
            call["tool_name"] = record["toolName"]
        return call

    async def observe(self, event, on_text_delta, on_thinking_delta):
        kind = event["type"]
        if kind == "message_update":
            update = event.get("assistantMessageEvent", {})
            if update.get("type") == "text_delta":
                self.text_deltas.append(update["delta"])
                await _notify(on_text_delta, update["delta"])
            elif update.get("type") == "thinking_delta":
                self.thinking_deltas.setdefault(update.get("contentIndex", 0), []).append(update["delta"])
                await _notify(on_thinking_delta, update["delta"])
        elif kind == "message_end":
            message = event["message"]
            if message.get("role") == "assistant":
                self._observe_assistant(message)
            elif message.get("role") == "toolResult":
                call = self._tool_call(message)
                call["model_text"] = text_content(message)
                if "isError" in message:
                    call["is_error"] = message["isError"]
        elif kind == "tool_execution_start":
            self._tool_call(event)["args"] = event.get("args")
        elif kind == "tool_execution_end":
            self._tool_call(event).update(result=event.get("result"), is_error=event.get("isError", False))
        elif kind in ("compaction_start", "compaction_end"):
            self.compaction_events.append(event)
            if kind == "compaction_end" and not (event.get("aborted") or event.get("errorMessage")):
                self.compacted = True

    def result(self, index, prompt, disposition, started):
        return TurnResult(
            turn_index=index, prompt=prompt, text="".join([*self.text, *self.text_deltas]),
            thinking_blocks=[*self.thinking, *self._streamed_thinking()], tool_calls=list(self.calls.values()),
            usage=self.usage, compacted=self.compacted, compaction_events=self.compaction_events,
            stop_reason=self.stop_reason, error_message=self.error_message, disposition=disposition,
            duration_ms=round((monotonic() - started) * 1000),
        )


class PiStockSession:
    """Run sequential research prompts while allowing concurrent RPC controls."""

    def __init__(
        self, symbol=None, as_of=None, strict_as_of=True, model=DEFAULT_MODEL, thinking=DEFAULT_THINKING,
        provider_mode=None, session_dir=DEFAULT_SESSION_DIR, no_session=False, session_id=None,
        continue_session=False, session_name=None, system_prompt=DEFAULT_CHAT_SYSTEM_PROMPT,
        append_system_prompt=None, extension_path=DEFAULT_EXTENSION, pi_bin="pi",
        events_path=None, stderr_path=None, trace_path=None, run_id=None, model_format="compact",
        max_response_bytes=0, max_tool_bytes=0, mock_config=None, disable_compaction=False,
        skills_dir=DEFAULT_SKILLS_DIR, enable_external_mcp=True, base_env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None, mock_file: str | Path | None = None,
        proxy_tools: Sequence[str] | None = None,
    ):
        self.run_id = uuid4().hex if run_id is None else run_id
        self._cwd = PROJECT_DIR if cwd is None else cwd
        self.session_dir = Path(session_dir).expanduser().resolve()
        run_dir = self.session_dir / "rpc_runs" / self.run_id
        self.events_path = Path(events_path or run_dir / "pi_events.jsonl").expanduser().resolve()
        self.stderr_path = Path(stderr_path or run_dir / "pi_stderr.log").expanduser().resolve()
        self.trace_path = Path(trace_path or run_dir / "proxy_trace.jsonl").expanduser().resolve()
        self._command = build_pi_command(
            pi_bin=pi_bin, mode="rpc", model=model, thinking=thinking, session_dir=self.session_dir,
            no_session=no_session, session_id=session_id, continue_session=continue_session, session_name=session_name,
            system_prompt=system_prompt, append_system_prompt=append_system_prompt, extension_path=extension_path,
            skills_dir=skills_dir, enable_external_mcp=enable_external_mcp, proxy_tools=proxy_tools,
        )
        self._env_options = dict(
            symbol=symbol, as_of=as_of, strict_as_of=strict_as_of, model_format=model_format,
            max_response_bytes=max_response_bytes, max_tool_bytes=max_tool_bytes, mock_config=mock_config,
            mock_file=mock_file,
            disable_compaction=disable_compaction, enable_external_mcp=enable_external_mcp,
        )
        self._provider_mode = provider_mode
        self._base_env = base_env
        self._process = None
        self._reader_task = None
        self._reader_error = None
        self._pending = {}
        self._events = None
        self._turn_index = 0
        self._lifecycle_lock = asyncio.Lock()
        self._ask_lock = asyncio.Lock()

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.close()

    async def start(self):
        async with self._lifecycle_lock:
            if self._process is not None:
                self._require_process()
                return
            provider_mode = resolve_provider_mode(self._provider_mode, PROJECT_DIR)
            env = build_pi_env(
                run_id=self.run_id, trace_path=self.trace_path, provider_mode=provider_mode,
                base_env=self._base_env, **self._env_options,
            )
            for directory in (self.session_dir, self.events_path.parent, self.stderr_path.parent, self.trace_path.parent):
                directory.mkdir(parents=True, exist_ok=True)

            log = self.events_path.open("ab", buffering=0)
            try:
                with self.stderr_path.open("ab", buffering=0) as stderr:
                    self._process = await asyncio.create_subprocess_exec(
                        *self._command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                        stderr=stderr, cwd=self._cwd, env=env, start_new_session=True,
                    )
            except BaseException:
                log.close()
                raise
            self._reader_error = None
            self._reader_task = asyncio.create_task(self._read_stdout(self._process, log))

    def _dispatch(self, line):
        if not line.strip():
            return
        record = json.loads(line)
        if record.get("type") == "response":
            future = self._pending.get(record.get("id"))
            if future is not None and not future.done():
                future.set_result(record)
        elif self._events is not None:
            self._events.put_nowait(record)

    async def _read_stdout(self, process, log):
        partial = bytearray()
        error = f"Pi RPC process exited or closed stdout; see {self.stderr_path}"
        try:
            while chunk := await process.stdout.read(65536):
                log.write(chunk)
                *lines, tail = chunk.split(b"\n")
                if lines:
                    partial.extend(lines[0])
                    lines[0] = partial
                    partial = bytearray()
                for line in lines:
                    self._dispatch(line.removesuffix(b"\r"))
                partial.extend(tail)
                # Let waiting commands and deadlines run when stdout stays readable.
                await asyncio.sleep(0)
            if partial:
                self._dispatch(partial.removesuffix(b"\r"))
            if process.returncode is not None:
                error = f"Pi RPC process exited with code {process.returncode}; see {self.stderr_path}"
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            error = f"Pi RPC stdout error: {exc}; see {self.events_path}"
        finally:
            log.close()
            self._reader_error = error
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(RuntimeError(error))
            if self._events is not None:
                self._events.put_nowait(None)

    def _require_process(self):
        if self._process is None:
            raise RuntimeError("Pi RPC session is not running; call start() first")
        if self._reader_error is not None:
            raise RuntimeError(self._reader_error)
        if self._process.returncode is not None or self._process.stdin.is_closing():
            raise RuntimeError(f"Pi RPC process is closing or has exited; see {self.stderr_path}")
        return self._process

    async def _request(self, command, **fields):
        process = self._require_process()
        request_id = uuid4().hex
        line = (compact({"id": request_id, "type": command, **fields}) + "\n").encode("utf-8")
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            process.stdin.write(line)
            await process.stdin.drain()
            response = await future
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError(f"Pi RPC process exited during {command}; see {self.stderr_path}") from exc
        finally:
            self._pending.pop(request_id, None)
            if future.done() and not future.cancelled():
                future.exception()
        if not response.get("success"):
            raise RuntimeError(f"Pi RPC {command} failed: {response.get('error', 'unknown error')}")
        return response.get("data") or {}

    async def ask(self, message, *, timeout_seconds=240.0, on_text_delta=None, on_thinking_delta=None, on_event=None):
        """Collect events for one prompt through Pi's settled event."""
        async with self._ask_lock:
            self._require_process()
            self._turn_index += 1
            started = monotonic()
            turn = _TurnEvents()
            self._events = events = asyncio.Queue()
            try:
                async with asyncio.timeout(timeout_seconds) as deadline:
                    data = await self._request("prompt", message=message)
                    disposition = data.get("disposition")
                    if disposition != "handled":
                        while True:
                            event = await events.get()
                            if event is None:
                                raise RuntimeError(self._reader_error)
                            await _notify(on_event, event)
                            await turn.observe(event, on_text_delta, on_thinking_delta)
                            if event["type"] == "agent_settled":
                                break
            except TimeoutError as exc:
                if not deadline.expired():
                    raise
                await self._abort_best_effort()
                raise TimeoutError(f"Pi prompt exceeded {timeout_seconds:g} seconds") from exc
            except asyncio.CancelledError:
                await self._abort_best_effort()
                raise
            finally:
                self._events = None
            return turn.result(self._turn_index, message, disposition, started)

    async def _abort_best_effort(self):
        with suppress(RuntimeError, OSError):
            async with asyncio.timeout(_ABORT_GRACE):
                await self.abort()

    async def steer(self, message):
        return await self._request("steer", message=message)

    async def follow_up(self, message):
        return await self._request("follow_up", message=message)

    async def abort(self):
        return await self._request("abort")

    async def compact(self, custom_instructions=None, timeout_seconds=120.0):
        fields = {} if custom_instructions is None else {"customInstructions": custom_instructions}
        async with asyncio.timeout(timeout_seconds):
            return await self._request("compact", **fields)

    async def new_session(self):
        return await self._request("new_session")

    async def get_state(self):
        return await self._request("get_state")

    async def _wait_for_shutdown(self, process):
        async with asyncio.timeout(_SHUTDOWN_GRACE):
            await process.wait()
            await asyncio.shield(self._reader_task)

    async def close(self):
        async with self._lifecycle_lock:
            process = self._process
            if process is None:
                return
            force = True
            try:
                process.stdin.close()
                try:
                    await self._wait_for_shutdown(process)
                    # The group can outlive Pi even after stdout closes.
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    force = False
                except TimeoutError:
                    pass
                if force:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                        with suppress(TimeoutError):
                            await self._wait_for_shutdown(process)
            finally:
                if force:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    if not self._reader_task.done():
                        with suppress(TimeoutError):
                            async with asyncio.timeout(0.5):
                                await asyncio.shield(self._reader_task)
                        if not self._reader_task.done():
                            self._reader_task.cancel()
                            with suppress(asyncio.CancelledError):
                                await self._reader_task
                    # Release the pipe if a detached descendant kept stdout open.
                    process._transport.get_pipe_transport(1).close()
                    await process.wait()
                self._process = self._reader_task = None
