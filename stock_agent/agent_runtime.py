"""Shared runtime for single-case stock research through Python or Pi."""

import asyncio
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import signal
from time import monotonic
from uuid import uuid4

from proxy_mcp.mock_hooks import MOCK_CONFIG
from proxy_mcp.schemas import TOOL_DESCRIPTIONS
from proxy_mcp.server import DEFAULT_PYTHON_MAX_RESPONSE_BYTES, MAX_RESPONSE_UTF8_BYTES

PROJECT = Path(__file__).resolve().parent
TOOLS = {f"mcp__stock_eval_proxy__{name}": name for name in TOOL_DESCRIPTIONS}
STATUS = {
    "completed": "completed",
    "timeout": "timeout",
    "tool_budget_exceeded": "budget_exceeded",
    "turn_budget_exceeded": "budget_exceeded",
    "process_error": "failed",
    "assistant_error": "failed",
}
TERM_GRACE = 3.0


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def version_for(args, sop):
    config = [sop, args.model, args.thinking, args.provider_mode, args.engine]
    if args.engine == "python" or args.max_response_bytes_explicit:
        config.append(args.max_response_bytes)
    return hashlib.sha256(compact(config).encode()).hexdigest()[:12]


def build_prompt(case):
    symbol, as_of = case["symbol"], case["as_of"]
    query = case.get("query")
    if query is None:
        return f"请对股票 {symbol} 进行全面分析，截止日期为 {as_of}。"
    return f"股票代码（symbol）：{symbol}\n数据截止时间（as_of，含）：{as_of}\n\n研究问题：\n{query}"


def command_for(args, case):
    command = [
        args.pi_bin, "--mode", "json", "--no-session", "--approve", "--no-context-files",
        "--no-skills", "--no-prompt-templates", "--tools", ",".join(TOOLS),
        "--system-prompt", str(args.system_prompt),
    ]
    for flag, value in (("--model", args.model), ("--thinking", args.thinking)):
        if value is not None:
            command.extend((flag, value))
    return [*command, "--", build_prompt(case)]


def text_content(message):
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    return "".join(
        block["text"] for block in content
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    )


def add_usage(totals, usage):
    for key, value in usage.items():
        if isinstance(value, dict):
            add_usage(totals.setdefault(key, {}), value)
        elif isinstance(value, bool):
            totals[key] = totals.get(key, True) and value
        elif isinstance(value, (int, float)):
            totals[key] = totals.get(key, 0) + value


class PiEvents:
    def __init__(self, args):
        self.args = args
        self.turn_starts = self.assistant_starts = self.assistant_ends = self.tool_count = 0
        self.last_assistant = {}
        self.thinking = []
        self.usage = {}
        self.calls = {}
        self.ends = {}
        self.model_results = {}

    @property
    def turn_count(self):
        return max(self.turn_starts, self.assistant_starts, self.assistant_ends)

    def observe(self, event):
        kind = event["type"]
        if kind == "turn_start":
            # Pi emits this before requesting the next assistant response.
            self.turn_starts += 1
        elif kind in ("tool_execution_start", "tool_execution_end"):
            call_id, name = event["toolCallId"], event["toolName"]
            if not isinstance(call_id, str) or not isinstance(name, str):
                raise ValueError("Pi tool events require string toolCallId and toolName")
            if kind == "tool_execution_start":
                self.tool_count += 1
                self.calls[call_id] = name
                if self.tool_count > self.args.max_tool_calls:
                    return "tool_budget_exceeded", f"Tool calls exceeded {self.args.max_tool_calls}"
            else:
                self.ends[call_id] = event
        elif kind in ("message_start", "message_end"):
            message = event["message"]
            role = message["role"]
            if kind == "message_start" and role == "assistant":
                self.assistant_starts += 1
            elif kind == "message_end" and role == "assistant":
                thinking = [block for block in message["content"] if block.get("type") == "thinking"]
                self.assistant_ends += 1
                self.last_assistant = message
                self.thinking.extend(thinking)
                add_usage(self.usage, message.get("usage") or {})
            elif kind == "message_end" and role == "toolResult":
                self.model_results[message["toolCallId"]] = text_content(message)
        if self.turn_count > self.args.max_turns:
            return "turn_budget_exceeded", f"Assistant turns exceeded {self.args.max_turns}"
        return None

    def outcome(self, returncode):
        message = self.last_assistant
        stop = message.get("stopReason")
        error = message.get("errorMessage")
        if error or stop in ("error", "aborted", "length"):
            return "assistant_error", error or f"Assistant stopReason={stop!r}"
        if returncode:
            return "process_error", f"Pi exited with code {returncode}; see pi_stderr.log"
        if not message:
            return "process_error", "Pi exited without an assistant message"
        if stop != "stop":
            return "assistant_error", f"Assistant stopReason={stop!r}"
        if not text_content(message).strip():
            return "assistant_error", "Assistant returned an empty answer"
        return "completed", None


def object_fields(value):
    return value if isinstance(value, dict) else {}


def tool_summary(name, call_id, response, trace, proxy_text, model_text, alignment, is_error=False):
    meta = object_fields(response.get("meta"))
    return {
        "tool_name": name, "tool_call_id": call_id, "proxy_tool_call_id": meta.get("tool_call_id"),
        "source": response.get("source"), "status": response.get("status") or ("error" if is_error else None),
        "cache_hit": meta.get("cache_hit"), "mock_mode": meta.get("mock_mode"), "raw_ref": response.get("raw_ref"),
        "raw_chars": len(compact(trace["raw_response"])) if trace and "raw_response" in trace else None,
        "filtered_chars": len(proxy_text) if proxy_text is not None else len(compact(response)) if response else None,
        "model_content_chars": len(model_text) if model_text is not None else None,
        "proxy_alignment": alignment,
    }


def summarize_tools(state, trace_path, run_id):
    traces = {}
    with trace_path.open("rb") as log:
        for line in log:
            try:
                row = json.loads(line)
                if isinstance(row["tool_call_id"], str) and isinstance(row["filtered_response"], dict):
                    traces[row["tool_call_id"]] = row
            except (ValueError, KeyError, TypeError):
                # A killed proxy can leave part of a record on disk.
                continue
    summaries = []
    for call_id, pi_name in (state.calls | {key: end["toolName"] for key, end in state.ends.items()}).items():
        name = TOOLS.get(pi_name, pi_name)
        end = state.ends.get(call_id, {})
        result = object_fields(end.get("result"))
        envelope = object_fields(result.get("structuredContent"))
        response = object_fields(envelope.get("structuredContent"))
        proxy_text = text_content(envelope) if "content" in envelope else None
        try:
            proxy_response = json.loads(proxy_text) if proxy_text is not None else response
        except ValueError:
            proxy_response = None
        model_text = state.model_results.get(call_id)
        meta = object_fields(response.get("meta"))
        proxy_id = meta.get("tool_call_id")
        trace = traces.pop(proxy_id, None) if isinstance(proxy_id, str) else None
        if trace is None:
            alignment = "missing_proxy_trace" if proxy_id else "missing_proxy_response"
        elif (
            trace.get("tool_name") != name or meta.get("run_id") != run_id
            or trace.get("run_id") != run_id or response != trace.get("filtered_response")
            or response.get("raw_ref") != trace.get("raw_ref")
            or response.get("raw_ref") != f"{trace_path.as_uri()}#tool_call_id={proxy_id}"
            or any(trace.get(key) != value for key, value in meta.items())
            or proxy_response != response
        ):
            alignment = "mismatch"
        elif model_text is None:
            alignment = "missing_model_content"
        elif proxy_text is not None and model_text != proxy_text:
            alignment = "model_content_differs"
        else:
            alignment = "aligned"
        summaries.append(tool_summary(name, call_id, response, trace, proxy_text, model_text, alignment,
                                      end.get("isError", False)))
    for trace in traces.values():
        summaries.append(tool_summary(trace.get("tool_name"), None, trace["filtered_response"], trace, None, None,
                                      "trace_only"))
    return summaries


async def collect_events(reader, log, state, deadline):
    partial = bytearray()
    loop = asyncio.get_running_loop()
    while chunk := await reader.read(65536):
        log.write(chunk)
        *lines, tail = chunk.split(b"\n")
        if lines:
            partial.extend(lines[0])
            lines[0] = partial
            partial = bytearray()
        partial.extend(tail)
        for line in lines:
            if loop.time() >= deadline:
                raise TimeoutError
            if line.strip() and (stopped := state.observe(json.loads(line))):
                return stopped
        # Keep the deadline and the other processes responsive under constant output.
        await asyncio.sleep(0)
    if partial.strip():
        return state.observe(json.loads(partial))
    return None


async def stop_process(process, reader, log):
    async def drain():
        while chunk := await reader.read(65536):
            log.write(chunk)
        await process.wait()

    # SIGTERM lets Pi dispose its detached stdio MCP servers. Kill the local
    # process group if it or a child holding stdout ignores the signal.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        with suppress(TimeoutError):
            async with asyncio.timeout(TERM_GRACE):
                await drain()
    finally:
        # Even a child that has closed stdout may still be running.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
    with suppress(TimeoutError):
        async with asyncio.timeout(0.5):
            await drain()


async def execute_pi(command, env, stdout, stderr, state, timeout):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    # Own the read transport so a descendant retaining stdout cannot prevent
    # reaping Pi or closing the event pipe after the cleanup deadline.
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", buffering=0) as source:
        with os.fdopen(write_fd, "wb", buffering=0) as sink:
            reader = asyncio.StreamReader()
            transport, _ = await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), source)
            try:
                process = await asyncio.create_subprocess_exec(
                    *command, cwd=PROJECT, env=env, stdin=asyncio.subprocess.DEVNULL,
                    stdout=sink, stderr=stderr, start_new_session=True,
                )
            except BaseException:
                transport.close()
                raise
        finished = False
        try:
            async with asyncio.timeout_at(deadline):
                stopped = await collect_events(reader, stdout, state, deadline)
                if stopped is None:
                    returncode = await process.wait()
                    finished = True
                    return state.outcome(returncode)
            return stopped
        finally:
            try:
                if not finished:
                    await stop_process(process, reader, stdout)
            finally:
                transport.close()


def add_engine_arguments(parser):
    parser.add_argument("--engine", choices=("python", "pi"), default="python", help="Agent engine (default: python)")
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--model", help="Model (Python default: deepseek-flash)")
    parser.add_argument(
        "--max-response-bytes", type=int,
        help=f"Tool response byte limit. Defaults to {DEFAULT_PYTHON_MAX_RESPONSE_BYTES:,} for Python "
             f"and {MAX_RESPONSE_UTF8_BYTES:,} for Pi. 0 disables byte clipping.",
    )


def resolve_engine_arguments(parser, args):
    args.max_response_bytes_explicit = args.max_response_bytes is not None
    if args.max_response_bytes_explicit and args.max_response_bytes < 0:
        parser.error("--max-response-bytes must be nonnegative")
    if not args.max_response_bytes_explicit:
        args.max_response_bytes = (
            DEFAULT_PYTHON_MAX_RESPONSE_BYTES if args.engine == "python" else MAX_RESPONSE_UTF8_BYTES
        )
    if args.engine == "python" and args.model is None:
        args.model = "deepseek-flash"
    if "/" in args.pi_bin:
        args.pi_bin = str(Path(args.pi_bin).expanduser().resolve())


def _prepare_run(args, case, repeat_idx, version):
    run_id = uuid4().hex
    directory = args.output_dir / "runs" / run_id
    directory.parent.mkdir(exist_ok=True)
    directory.mkdir(mode=0o700)
    trace = directory / "proxy_trace.jsonl"
    trace.touch(mode=0o600)
    result = {
        "case_id": case["case_id"], "repeat_idx": repeat_idx, "run_id": run_id, "config_version": version,
        "engine": args.engine, "scenario": case.get("scenario"), "metadata": case.get("metadata"),
        "agent_events_path": None, "pi_events_path": None, "pi_stderr_path": None, "proxy_trace_path": str(trace),
    }
    return directory, trace, result


async def run_pi_case(args, case, repeat_idx, version):
    start = monotonic()
    directory, trace, result = _prepare_run(args, case, repeat_idx, version)
    run_id = result["run_id"]
    events, stderr = directory / "pi_events.jsonl", directory / "pi_stderr.log"
    state = PiEvents(args)
    env = {
        **os.environ, "EVAL_RUN_ID": run_id, "EVAL_TRACE_LOG_PATH": str(trace),
        "EVAL_PROVIDER_MODE": args.provider_mode,
        "EVAL_MOCK_CONFIG": compact(case.get("mock_config", {})), "EVAL_MOCK_FILE": "",
    }
    if args.max_response_bytes_explicit:
        env["EVAL_MAX_RESPONSE_BYTES"] = str(args.max_response_bytes)
    with events.open("wb", buffering=0) as stdout, stderr.open("wb", buffering=0) as err:
        try:
            reason, error = await execute_pi(command_for(args, case), env, stdout, err, state, args.timeout_seconds)
        except TimeoutError:
            reason, error = "timeout", f"Pi exceeded {args.timeout_seconds:g} seconds"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reason, error = "process_error", f"{type(exc).__name__}: {exc}"
    return {
        **result, "status": STATUS[reason], "termination_reason": reason,
        "stop_reason": state.last_assistant.get("stopReason"), "error_message": error,
        "final_answer": text_content(state.last_assistant), "thinking_blocks": state.thinking,
        "tool_calls": summarize_tools(state, trace, run_id), "tool_call_count": state.tool_count,
        "turn_count": state.turn_count, "usage": state.usage, "duration_ms": round((monotonic() - start) * 1000),
        "pi_events_path": str(events), "pi_stderr_path": str(stderr),
    }


async def run_case(args, case, repeat_idx, version, *, sop=None):
    if args.engine != "python":
        return await run_pi_case(args, case, repeat_idx, version)

    start = monotonic()
    directory, trace, result = _prepare_run(args, case, repeat_idx, version)
    # The Python engine uses the result helpers defined in this module.
    from python_agent import run_python_agent

    events = directory / "agent_events.jsonl"
    events.touch(mode=0o600)
    result["agent_events_path"] = str(events)
    try:
        mocks = MOCK_CONFIG.validate_python(case.get("mock_config", {}))
    except ValueError as exc:
        return {
            **result, "status": STATUS["process_error"], "termination_reason": "process_error",
            "stop_reason": None, "error_message": f"Invalid mock_config: {exc}", "final_answer": "",
            "thinking_blocks": [], "tool_calls": [], "tool_call_count": 0, "turn_count": 0, "usage": {},
            "duration_ms": round((monotonic() - start) * 1000),
        }
    agent_result = await run_python_agent(
        build_prompt(case),
        system_prompt=sop if sop is not None else args.system_prompt.read_text(encoding="utf-8"),
        model=args.model, thinking=args.thinking, timeout_seconds=args.timeout_seconds,
        max_tool_calls=args.max_tool_calls, max_turns=args.max_turns, provider_mode=args.provider_mode,
        mocks=mocks, max_response_bytes=args.max_response_bytes,
        truncate_publications=0 < args.max_response_bytes <= 30_000,
        proxy_trace_path=trace, events_path=events, run_id=result["run_id"],
    )
    return result | agent_result
