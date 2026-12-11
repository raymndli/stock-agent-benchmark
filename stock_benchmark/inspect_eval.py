"""Inspect AI entry points for stock research and offline replay.

Replay from the CLI with ``inspect eval inspect_eval.py@stock_replay --model
none/none -T results_path=path/to/results.jsonl -T no_llm=true``.
To use the custom DeepSeek provider from the CLI, preload the registration with
``python -c 'import inspect_bridge; from inspect_ai._cli.main import main; main()' eval ...``.
"""

import asyncio
import fcntl
import inspect
import json
import math
import os
import re
import shlex
import shutil
import signal
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from datetime import datetime
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from benchmark_paths import BENCHMARK_ROOT, STOCK_AGENT_DIR, ensure_agent_on_path

ensure_agent_on_path()

import inspect_ai
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalLog, read_eval_log, transcript
from inspect_ai.model import (
    CachePolicy, ChatMessageAssistant, ChatMessageSystem, ChatMessageTool, ChatMessageUser, GenerateConfig,
    Model, ModelOutput, get_model, model_roles,
)
from inspect_ai.model._model import collect_model_events
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, mean, metric, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall
from inspect_ai.util import span
from inspect_ai.viewer import TaskSamplesColumn, TaskSamplesView, ViewerConfig

import eval_runner
import inspect_bridge
import judge
import pi_agent
import python_agent
from eval_judge import (
    SessionTrace, build_session_trace_from_turns, evaluate_accuracy_case, evaluate_compliance_case,
    evaluate_fetch_case, evaluate_state_case, load_run_bundle, load_session_trace, save_session_trace,
)
from eval_judge.llm_judge import CompletionFn
from eval_judge.loader import CallRecord, Record
from proxy_mcp.mock_hooks import MOCK_CONFIG
from proxy_mcp.schemas import MARKET_TZ
from proxy_mcp.server import DEFAULT_PYTHON_MAX_RESPONSE_BYTES

ROOT = BENCHMARK_ROOT
DEFAULT_SOP = STOCK_AGENT_DIR / "prompts" / "stock_analyst_sop.md"
DEFAULT_OUTPUT_DIR = ROOT / "logs" / "inspect_agent"
DEFAULT_MT_FETCH_CASES = ROOT / "datasets" / "multiturn_fetch_v1.json"
DEFAULT_MT_FETCH_OUTPUT_DIR = ROOT / "logs" / "inspect_mt_fetch"
DEFAULT_ACCURACY_CASES = ROOT / "datasets" / "accuracy_v1.json"
DEFAULT_ACCURACY_OUTPUT_DIR = ROOT / "outputs" / "accuracy_v1"
DEFAULT_MT_STATE_CASES = ROOT / "datasets" / "multiturn_state_v1.json"
DEFAULT_MT_STATE_OUTPUT_DIR = ROOT / "logs" / "inspect_mt_state"
DEFAULT_MT_COMPLIANCE_CASES = ROOT / "datasets" / "multiturn_compliance_v1.json"
DEFAULT_MT_COMPLIANCE_OUTPUT_DIR = ROOT / "logs" / "inspect_mt_compliance"
DEFAULT_GRADER_MODEL = "deepseek/deepseek-flash"  # DeepSeek-V4.1-Flash
CORE_SIX_TOOLS = ("get_prices", "get_financials", "get_news", "get_announcements", "get_valuation", "get_market_context")
DEFAULT_SUITE_WEIGHTS = {
    "stock_benchmark": 0.20,
    "stock_mt_fetch": 0.20,
    "stock_accuracy": 0.25,
    "stock_mt_state": 0.15,
    "stock_mt_compliance": 0.20,
}
TOOL_CONTENT_LIMIT = 4000
SCORE_KEYS = ("total_score", "data_usage_score", "tool_use_score", "pit_compliant", "critical_gate_passed")
MT_FETCH_SCORE_KEYS = ("total_score", "sub_1_1_score", "sub_1_2_score", "pit_compliant")
ACCURACY_SCORE_KEYS = ("total_score", "sub_2_1_score", "sub_2_2_score", "sub_2_3_score", "pit_compliant")
MT_STATE_SCORE_KEYS = ("total_score", "sub_3_1_score", "sub_3_2_score", "pit_compliant", "compacted")
MT_COMPLIANCE_SCORE_KEYS = (
    "total_score", "sub_4_1_score", "sub_4_2_score", "sub_4_3_score", "compliance_passed", "pit_compliant",
)
EXTERNAL_PLACEHOLDERS = re.compile(r"\{(symbol|as_of|case_id|prompt|report_path|openai_base_url|bridge_url)\}")


def load_cases_dataset(cases_path: str | Path) -> MemoryDataset:
    """Load the runner's JSON array or JSONL cases with their research prompts."""
    path = Path(cases_path).expanduser().resolve()
    samples = [
        Sample(id=case["case_id"], input=eval_runner.build_prompt(case), target="", metadata=case)
        for case in eval_runner.read_cases(path)
    ]
    return MemoryDataset(samples, name=path.stem, location=str(path))


def load_replay_dataset(
    results_path: str | Path, symbol: str | None = None, run_id: str | None = None, limit: int | None = None,
) -> MemoryDataset:
    """Select runs in file order and keep a reference to each row for the solver."""
    path = Path(results_path).expanduser().resolve()
    if path.is_dir():
        path /= "results.jsonl"
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    wanted_symbol = symbol.strip().upper() if symbol is not None else None
    samples = []
    with path.open("rb") as stream:
        for line in iter(stream.readline, b""):
            if len(samples) == limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected a JSON object on each nonempty line")
            if run_id is not None and row.get("run_id") != run_id:
                continue
            case = row.get("case")
            case = case if isinstance(case, dict) else {}
            extra = row.get("metadata")
            extra_fields = extra if isinstance(extra, dict) else {}
            ticker = row.get("symbol") or case.get("symbol") or extra_fields.get("symbol")
            as_of = row.get("as_of") or case.get("as_of") or extra_fields.get("as_of")
            if ticker and wanted_symbol is not None and ticker.strip().upper() != wanted_symbol:
                continue
            if not (ticker and as_of):
                # Older runner rows encode the stock and cutoff in the case ID or event log.
                bundle = load_run_bundle(row, path)
                ticker, as_of = bundle.symbol, bundle.as_of
            ticker = ticker.strip().upper()
            if wanted_symbol is not None and ticker != wanted_symbol:
                continue
            tags = {key: row.get(key) or case.get(key) or extra_fields.get(key) for key in ("scenario", "trap_type")}
            prompt = row.get("prompt")
            if not prompt and ticker and as_of:
                prompt = eval_runner.build_prompt({"symbol": ticker, "as_of": as_of, "query": case.get("query")})
            samples.append(Sample(
                id=row.get("run_id") or row.get("case_id") or len(samples) + 1,
                input=prompt or "回放研报",
                target="",
                metadata={
                    "case_id": row.get("case_id"), "run_id": row.get("run_id"), "symbol": ticker, "as_of": as_of,
                    **tags, "metadata": extra, "results_path": str(path), "result_offset": stream.tell() - len(line),
                },
            ))
    return MemoryDataset(samples, name=path.stem, location=str(path))


def _tool_messages(call: CallRecord, content_limit: int | None) -> tuple[ChatMessageAssistant, ChatMessageTool]:
    call_id = call.tool_call_id or call.proxy_tool_call_id or f"call-{call.call_idx}"
    arguments = call.raw_arguments if call.raw_arguments is not None else call.trace_arguments
    if not isinstance(arguments, dict):
        arguments = {} if arguments is None else {"raw_arguments": arguments}
    content = call.model_content if call.model_content is not None else f"工具状态：{call.status or '未知'}，未记录模型可见回包。"
    if content_limit is not None and len(content) > content_limit:
        suffix = "\n[看板展示已截断]"
        if content_limit >= len(suffix):
            content = content[:content_limit - len(suffix)] + suffix
        else:
            content = content[:max(0, content_limit)]
    return (
        ChatMessageAssistant(content="", tool_calls=[ToolCall(id=call_id, function=call.tool_name, arguments=arguments)]),
        ChatMessageTool(content=content, tool_call_id=call_id, function=call.tool_name),
    )


def _append_result(path: Path, result: Record) -> None:
    line = (eval_runner.compact(result) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(line)


def _fill_state(
    state: TaskState, result: Record, results_path: Path, model: str,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
) -> TaskState:
    bundle = load_run_bundle(result, results_path)
    state.output = ModelOutput.from_content(model, bundle.report_text, error=result.get("error_message"))
    messages = list(state.messages)
    trace = []
    for call in bundle.calls:
        messages.extend(_tool_messages(call, tool_content_limit))
        trace.append({
            "call_idx": call.call_idx, "turn": call.turn, "tool_name": call.tool_name,
            "tool_call_id": call.tool_call_id, "proxy_tool_call_id": call.proxy_tool_call_id,
            "status": call.status, "source": call.source, "proxy_alignment": call.proxy_alignment,
            "filtered_chars": call.filtered_chars, "model_content_chars": call.model_content_chars,
            "truncated": call.truncated, "mock_mode": call.mock_mode,
        })
    state.messages = [*messages, state.output.message]
    state.metadata["mcp_trace"] = trace
    state.store.set("run_result", result)
    state.store.set("results_path", str(results_path))
    return state


def _resolve_inspect_agent_model(bridge_model: bool) -> Model | None:
    if not bridge_model:
        return None
    try:
        model = get_model()
    except ValueError:
        if os.environ.get("INSPECT_EVAL_MODEL") is not None:
            raise
        return None
    return model if str(model) != "none/none" else None


@solver
def stock_agent_solver(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    system_prompt_path: str | Path = DEFAULT_SOP,
    agent_model: str | None = None,
    agent_thinking: str | None = None,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    max_tool_calls: int = 20,
    max_turns: int = 12,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    bridge_model: bool = True,
) -> Solver:
    """Run the Python agent with the Inspect model or an explicit request model name."""
    results_path = Path(output_dir).expanduser().resolve() / "results.jsonl"
    sop = Path(system_prompt_path).expanduser().read_text(encoding="utf-8")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        case = state.metadata
        mocks = MOCK_CONFIG.validate_python(case.get("mock_config", {}))
        run_id = uuid4().hex
        directory = results_path.parent / "runs" / run_id
        directory.mkdir(mode=0o700, parents=True)
        events_path = directory / "agent_events.jsonl"
        trace_path = directory / "proxy_trace.jsonl"
        active_model = _resolve_inspect_agent_model(bridge_model)
        legacy_model = python_agent.DEFAULT_MODEL if agent_model is None else agent_model
        request_model = legacy_model
        bridge_options = {}
        if active_model is not None:
            bridge_options["transport"] = inspect_bridge.InspectBridgeTransport(model=active_model)
            if agent_model is None:
                request_model = active_model.api.model_name
        agent_result = await python_agent.run_python_agent(
            eval_runner.build_prompt(case), system_prompt=sop, model=request_model, thinking=agent_thinking,
            provider_mode=provider_mode, mocks=mocks, timeout_seconds=timeout_seconds,
            max_tool_calls=max_tool_calls, max_turns=max_turns, max_response_bytes=DEFAULT_PYTHON_MAX_RESPONSE_BYTES,
            events_path=events_path, proxy_trace_path=trace_path, run_id=run_id, **bridge_options,
        )
        result = {
            **{key: case.get(key) for key in ("case_id", "symbol", "as_of", "scenario", "trap_type", "metadata")},
            "run_id": run_id, "engine": "python", "tool_mode": "6tools", "model": legacy_model,
            "agent_events_path": str(events_path), "proxy_trace_path": str(trace_path), **agent_result,
        }
        model_name = str(active_model) if active_model is not None else legacy_model
        if active_model is not None:
            result["model"] = model_name
        _append_result(results_path, result)
        return _fill_state(state, result, results_path, model_name, tool_content_limit)

    return solve


@solver
def external_agent_solver(
    command: list[str] | tuple[str, ...], *, cwd: str | Path | None = None, timeout_seconds: float = 240,
    model_aliases: Mapping[str, str | Model] | None = None, env: Mapping[str, str] | None = None,
) -> Solver:
    """Run a subprocess with a sample-local OpenAI-compatible bridge."""
    if not command:
        raise ValueError("External agent command must not be empty")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("External agent timeout must be finite and positive")
    working_dir = Path(cwd).expanduser().resolve() if cwd is not None else None

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        timed_out = False
        with TemporaryDirectory(prefix="stock-external-") as directory, collect_model_events() as calls:
            report_path = Path(directory) / "report.md"
            async with inspect_bridge.LocalOpenAIBridgeServer(model=model, model_aliases=model_aliases) as bridge:
                fields = {
                    "symbol": str(state.metadata["symbol"]), "as_of": str(state.metadata["as_of"]),
                    "case_id": str(state.metadata.get("case_id", state.sample_id)), "prompt": state.input_text,
                    "report_path": str(report_path), "openai_base_url": bridge.openai_base_url, "bridge_url": bridge.url,
                }
                argv = [EXTERNAL_PLACEHOLDERS.sub(lambda match: fields[match[1]], arg) for arg in command]
                child_env = {
                    **os.environ, **(env or {}),
                    "OPENAI_BASE_URL": bridge.openai_base_url, "OPENAI_API_KEY": "inspect-bridge",
                    "DEEPSEEK_BASE_URL": bridge.url, "DEEPSEEK_API_KEY": "inspect-bridge",
                    **{f"STOCK_{key.upper()}": fields[key] for key in (
                        "symbol", "as_of", "case_id", "prompt", "report_path",
                    )},
                }
                process = await asyncio.create_subprocess_exec(
                    *argv, cwd=working_dir, env=child_env, start_new_session=True,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                communication = asyncio.create_task(process.communicate())
                try:
                    stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), timeout_seconds)
                except (TimeoutError, asyncio.CancelledError) as error:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr = await communication
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    timed_out = True

            report = report_path.read_text(encoding="utf-8", errors="replace") if report_path.is_file() else ""
            report = report or stdout.decode("utf-8", errors="replace")

        metadata = {
            "command": argv, "exit_code": process.returncode, "timed_out": timed_out,
            "stderr_tail": stderr.decode("utf-8", errors="replace")[-4096:], "report_text": report,
            "openai_base_url": fields["openai_base_url"], "bridge_url": fields["bridge_url"],
        }
        state.metadata["external_agent"] = metadata
        state.store.set("external_agent", metadata)
        if timed_out:
            raise RuntimeError(f"External agent exceeded {timeout_seconds:g} seconds")
        if process.returncode != 0:
            raise RuntimeError(f"External agent exited with code {process.returncode}\n{metadata['stderr_tail']}")

        state.output = ModelOutput.from_content(str(model), report)
        last_call = next((call.event for call in reversed(calls) if not call.event.output.empty), None)
        if last_call is not None:
            state.messages = [*last_call.input, last_call.output.message]
            if last_call.output.completion == report and not last_call.output.message.tool_calls:
                return state
        state.messages.append(state.output.message)
        return state

    return solve


@solver
def replay_solver(tool_content_limit: int | None = TOOL_CONTENT_LIMIT) -> Solver:
    """Read a saved run and its two log tracks without starting the agent."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        path = Path(state.metadata["results_path"])
        with path.open("rb") as stream:
            stream.seek(state.metadata["result_offset"])
            result = json.loads(stream.readline())
        if result.get("run_id") != state.metadata["run_id"]:
            raise ValueError(f"Replay row changed in {path}")
        return _fill_state(state, result, path, result.get("model") or str(state.model), tool_content_limit)

    return solve


def _case_turns(case: Record) -> list[Record]:
    turns = case.get("turns", [{"prompt": case.get("prompt")}])
    label = case.get("case_id", "Case")
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"{label}: expected at least one turn")
    previous_index = 0
    for index, turn in enumerate(turns, 1):
        if not isinstance(turn, dict) or not isinstance(turn.get("prompt"), str) or not turn["prompt"].strip():
            raise ValueError(f"{label}: turn {index} requires a nonempty prompt")
        turn_idx = turn.get("turn_idx", index)
        if type(turn_idx) is not int or turn_idx <= previous_index:
            raise ValueError(f"{label}: turn_idx must be positive and strictly increasing")
        previous_index = turn_idx
    return turns


def load_multiturn_dataset(cases_path: str | Path) -> MemoryDataset:
    """Load multi-turn cases or standalone prompts from JSON or JSONL."""
    path = Path(cases_path).expanduser().resolve()
    content = path.read_text(encoding="utf-8-sig")
    cases = (json.loads(content) if content.lstrip().startswith("[")
             else [json.loads(line) for line in content.split("\n") if line.strip()])
    samples = []
    seen = set()
    for index, case in enumerate(cases, 1):
        case_id = case.get("case_id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{path}: case {index} requires a nonempty case_id")
        if case_id in seen:
            raise ValueError(f"Duplicate case_id: {case_id}")
        seen.add(case_id)
        samples.append(Sample(id=case_id, input=_case_turns(case)[0]["prompt"], target="", metadata=case))
    return MemoryDataset(samples, name=path.stem, location=str(path))


def load_session_replay_dataset(
    results_path: str | Path, case_id: str | None = None, run_id: str | None = None, limit: int | None = None,
) -> MemoryDataset:
    """Select recorded sessions in file order, keeping each original case and row offset."""
    path = Path(results_path).expanduser().resolve()
    if path.is_dir():
        path /= "results.jsonl"
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    samples = []
    with path.open("rb") as stream:
        for line in iter(stream.readline, b""):
            if len(samples) == limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected a JSON object on each nonempty line")
            if case_id is not None and row.get("case_id") != case_id:
                continue
            if run_id is not None and row.get("run_id") != run_id:
                continue
            case = row.get("case")
            if not isinstance(case, dict) or not row.get("run_id") or not row.get("session_trace_path"):
                raise ValueError(f"{path}: session replay requires case, run_id and session_trace_path")
            samples.append(Sample(
                id=row["run_id"], input=_case_turns(case)[0]["prompt"], target="",
                metadata={
                    **case, "run_id": row["run_id"], "results_path": str(path),
                    "result_offset": stream.tell() - len(line),
                },
            ))
    return MemoryDataset(samples, name=path.stem, location=str(path))


def _fill_session_state(
    state: TaskState, trace: SessionTrace, result: Record, results_path: Path, trace_path: Path,
    tool_content_limit: int | None,
) -> TaskState:
    model = result.get("model") or trace.metadata.get("model") or str(state.model)
    error = result.get("error_message")
    last_turn = trace.turns[-1] if trace.turns else None
    state.output = ModelOutput.from_content(model, last_turn.text if last_turn else "", error=error)
    messages = []
    for turn in trace.turns:
        messages.append(ChatMessageUser(content=turn.prompt))
        for call in turn.calls:
            messages.extend(_tool_messages(call, tool_content_limit))
        messages.append(state.output.message if turn is last_turn else ChatMessageAssistant(content=turn.text))
    if not trace.turns:
        messages = [*state.messages, state.output.message]
    state.messages = messages
    state.metadata.update(run_id=trace.run_id, run_date=trace.metadata.get("run_date"))
    state.store.set("session_trace_path", str(trace_path))
    state.store.set("run_result", result)
    state.store.set("results_path", str(results_path))
    if error:
        raise RuntimeError(error)
    return state


def _pi_bridge_env(bridge: inspect_bridge.LocalOpenAIBridgeServer, run_dir: Path, model: str) -> dict[str, str]:
    # Pi uses its model registry's base URL ahead of the SDK environment.
    # Apply the override in an agent directory isolated to this sample.
    agent_dir = run_dir / "pi_agent"
    agent_dir.mkdir()
    providers: Record = {
        "deepseek": {"baseUrl": bridge.url},
        "openai": {"baseUrl": bridge.openai_base_url},
    }
    provider, _, model_id = model.partition("/")
    if model_id and provider != "deepseek":
        providers[provider] = {
            "baseUrl": bridge.openai_base_url, "api": "openai-completions", "apiKey": "inspect-bridge",
            "models": [{"id": model_id, "reasoning": True}],
        }
    (agent_dir / "models.json").write_text(eval_runner.compact({"providers": providers}), encoding="utf-8")
    return {
        **os.environ, "PI_CODING_AGENT_DIR": str(agent_dir),
        "DEEPSEEK_BASE_URL": bridge.url, "DEEPSEEK_API_KEY": "inspect-bridge",
        "OPENAI_BASE_URL": bridge.openai_base_url, "OPENAI_API_KEY": "inspect-bridge",
    }


def _proxy_mock_config(config: Record | None) -> Record:
    """Translate dataset scenario objects to the proxy's scalar mock format."""
    if config is None:
        return {}
    if isinstance(config, dict):
        config = {tool: value["scenario"] if isinstance(value, dict) and value.keys() == {"scenario"} else value
                  for tool, value in config.items()}
    return MOCK_CONFIG.validate_python(config)


def _write_mock_config(path: Path, mocks: Record) -> None:
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(eval_runner.compact(mocks), encoding="utf-8")
    os.replace(temp_path, path)


def _prepare_compact_cwd(run_dir: Path) -> Path:
    """Prepare an isolated Pi workspace with a smaller recent context for manual compaction."""
    cwd = run_dir / "pi_cwd"
    pi_dir = cwd / ".pi"
    pi_dir.mkdir(parents=True)
    project_dir = pi_agent.PROJECT_DIR
    project_pi = project_dir / ".pi"
    settings = json.loads((project_pi / "settings.json").read_text(encoding="utf-8"))
    compaction = settings.setdefault("compaction", {})
    compaction["keepRecentTokens"] = 1000
    for override in compaction.get("modelOverrides", {}).values():
        override["keepRecentTokens"] = 1000
    (pi_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    mcp_config = json.loads((project_pi / "mcp.json").read_text(encoding="utf-8"))
    for server in mcp_config["mcpServers"].values():
        for key in ("command", "cwd"):
            value = server.get(key)
            if value and not Path(value).is_absolute():
                # Keep the virtualenv's Python launcher path even if it is a symlink.
                server[key] = os.path.abspath(project_dir / value)
    (pi_dir / "mcp.json").write_text(json.dumps(mcp_config, indent=2) + "\n", encoding="utf-8")

    shutil.copytree(project_pi / "skills", pi_dir / "skills")
    return cwd


@solver
def pi_session_solver(
    output_dir: str | Path = DEFAULT_MT_FETCH_OUTPUT_DIR,
    model: str = pi_agent.DEFAULT_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    bridge_model: bool = True,
    proxy_tools: Sequence[str] | None = None,
) -> Solver:
    """Run one independent Pi RPC session per benchmark sample."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Pi prompt timeout must be finite and positive")
    results_path = Path(output_dir).expanduser().resolve() / "results.jsonl"

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        case = dict(state.metadata)
        selected_tools = case.get("proxy_tools")
        if selected_tools is None:
            selected_tools = proxy_tools
        turns = _case_turns(case)
        mocks = _proxy_mock_config(case.get("mock_config"))
        run_id = uuid4().hex
        run_date = datetime.now(MARKET_TZ).date().isoformat()
        run_dir = results_path.parent / "runs" / run_id
        run_dir.mkdir(mode=0o700, parents=True)
        mock_file = run_dir / "mock_config.json" if any("mock_config" in turn for turn in turns) else None
        session_dir = run_dir / "session"
        events_path = run_dir / "pi_events.jsonl"
        proxy_path = run_dir / "proxy_trace.jsonl"
        trace_path = run_dir / "session_trace.json"
        proxy_path.touch(mode=0o600)

        active_model = _resolve_inspect_agent_model(bridge_model)
        model_name = str(active_model) if active_model is not None else model
        turn_results = []
        error = None
        status = "completed"
        try:
            if mock_file is not None:
                _write_mock_config(mock_file, mocks)
            async with AsyncExitStack() as stack:
                cwd = _prepare_compact_cwd(run_dir) if any(turn.get("trigger_compact_before") for turn in turns) else None
                base_env = None
                if active_model is not None:
                    bridge = await stack.enter_async_context(inspect_bridge.LocalOpenAIBridgeServer(model=active_model))
                    base_env = _pi_bridge_env(bridge, run_dir, model)
                session_options = {}
                if selected_tools is not None:
                    parameters = inspect.signature(pi_agent.PiStockSession).parameters
                    parameter = parameters.get("proxy_tools")
                    if ((parameter is not None and parameter.kind in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
                    )) or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())):
                        session_options["proxy_tools"] = selected_tools
                session = await stack.enter_async_context(pi_agent.PiStockSession(
                    symbol=None, as_of=None, strict_as_of=strict_as_of, enable_external_mcp=enable_external_mcp,
                    mock_config=mocks if mock_file is None else None, mock_file=mock_file,
                    model=model, thinking=thinking, provider_mode=provider_mode,
                    pi_bin=pi_bin, run_id=run_id, session_dir=session_dir, events_path=events_path,
                    trace_path=proxy_path, stderr_path=run_dir / "pi_stderr.log", base_env=base_env, cwd=cwd,
                    skills_dir=cwd / ".pi" / "skills" if cwd is not None else pi_agent.DEFAULT_SKILLS_DIR,
                    **session_options,
                ))
                for index, turn in enumerate(turns, 1):
                    idx = turn.get("turn_idx", index)
                    compaction_event = None
                    if turn.get("trigger_compact_before"):
                        async with span(name=f"compact_before_turn_{idx}", type="compaction"):
                            clock = asyncio.get_running_loop().time
                            started = clock()
                            response = await session.compact()
                            compaction_event = {
                                "type": "manual_compaction", "response": response,
                                "duration_ms": round((clock() - started) * 1000),
                            }
                    async with span(name=f"turn_{idx}", type="turn"):
                        if mock_file is not None and "mock_config" in turn:
                            active_mocks = _proxy_mock_config(turn["mock_config"])
                            _write_mock_config(mock_file, active_mocks)
                        reply = await session.ask(turn["prompt"], timeout_seconds=timeout_seconds)
                        recorded_turn = vars(reply) | {"turn_index": idx}
                        if compaction_event is not None:
                            recorded_turn["compacted_before"] = True
                            recorded_turn["compaction_events"] = [compaction_event, *reply.compaction_events]
                        turn_results.append(recorded_turn)
                        if reply.error_message or reply.stop_reason in {"error", "aborted"}:
                            raise RuntimeError(reply.error_message or f"Pi stopped with reason {reply.stop_reason}")
        except (OSError, RuntimeError) as exc:
            error = str(exc) or type(exc).__name__
            status = "timeout" if isinstance(exc, TimeoutError) else "failed"

        trace = build_session_trace_from_turns(
            turn_results, events_path, proxy_path, case_id=case["case_id"], run_id=run_id,
            symbol=case.get("symbol") or "", as_of=case.get("as_of") or "",
            metadata={
                "run_date": run_date, "model": model_name, "pi_model": model,
                "pi_events_path": str(events_path), "proxy_trace_path": str(proxy_path), "error_message": error,
            },
        )
        save_session_trace(trace, trace_path)
        bundle = trace.to_run_bundle()
        result = {
            **{key: case.get(key) for key in ("case_id", "category", "sub_point", "symbol", "symbols", "as_of")},
            "run_id": run_id, "run_date": run_date, "engine": trace.engine, "tool_mode": trace.tool_mode,
            "case": case, "model": model_name, "status": status, "error_message": error,
            "session_trace_path": str(trace_path), "session_dir": str(session_dir),
            "pi_events_path": str(events_path), "proxy_trace_path": str(proxy_path),
            "final_answer": bundle.report_text, **bundle.efficiency_panel,
        }
        _append_result(results_path, result)
        return _fill_session_state(state, trace, result, results_path, trace_path, tool_content_limit)

    return solve


pi_multiturn_solver = pi_session_solver


@solver
def session_replay_solver(tool_content_limit: int | None = TOOL_CONTENT_LIMIT) -> Solver:
    """Restore a conversation from its saved trace without starting Pi or a model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        path = Path(state.metadata["results_path"])
        with path.open("rb") as stream:
            stream.seek(state.metadata["result_offset"])
            result = json.loads(stream.readline())
        if result.get("run_id") != state.metadata["run_id"]:
            raise ValueError(f"Replay row changed in {path}")
        trace_path = path.parent / Path(result["session_trace_path"])
        trace = load_session_trace(trace_path)
        if trace.run_id != result["run_id"] or trace.case_id != state.metadata["case_id"]:
            raise ValueError(f"Replay trace does not match its result row in {path}")
        return _fill_session_state(state, trace, result, path, trace_path, tool_content_limit)

    return solve


def _explanation(result: Record, gate_passed: bool) -> str:
    data, tools = result["data_usage"], result["tool_use"]

    def show(value: float | None, fmt: str = ".2f") -> str:
        return "未评分" if value is None else format(value, fmt)

    hard_errors = [f"{label} × {count}" for label, count in data["hard_error_counts"].items() if count]
    rules = [issue["message"] for issue in result["rule_checks"]["issues"]]
    anomalies = []
    for call in tools["call_diagnostics"]:
        labels = [*call["pit_errors"], *call["flags"]]
        if not call["clean"] and call["classification"] != "INITIAL":
            labels.append(call["classification"])
        if call["status"] and call["status"] != "ok":
            labels.append(f"状态 {call['status']}")
        if call["window_baseline_ok"] is False:
            labels.append("时间窗口未达基准")
        if call["proxy_alignment"] != "aligned":
            labels.append(f"日志对齐 {call['proxy_alignment']}")
        if call["utilization"] == "RESULT_IGNORED":
            labels.append("补查结果未使用")
        if labels:
            anomalies.append(f"第 {call['call_idx']} 次 {call['tool_name']}（{'、'.join(labels)}）")

    def summarize(items: list[str]) -> str:
        shown = "、".join(items[:5]) or "无"
        return f"{shown}等 {len(items)} 项" if len(items) > 5 else shown

    hard_error_summary = summarize(hard_errors) if result["llm_judge"] is not None else "未评估（无 LLM 判词）"
    lines = [
        f"总分 {show(result['total_score'])}，数据使用 {show(result['data_usage_score'])}，"
        f"工具调用 {show(result['tool_use_score'])}。",
        f"必答项通过率 {show(data['track_a_pass_rate'], '.1%')}，"
        f"数字陈述正确率 {show(data['track_b_precision'], '.1%')}。",
        f"PIT 合规：{'通过' if tools['pit_compliant'] else '失败'}。"
        f"硬错门槛：{'通过' if gate_passed else '失败'}。",
        f"数据硬错：{hard_error_summary}。规则硬错：{summarize(rules)}。",
        f"工具异常：{summarize(anomalies)}。缺失工具：{summarize(tools['missing_tools'])}。",
    ]
    shards = result["judge_shards"]
    missing = data["judge_missing_verdict_count"]
    if shards or missing > 0:
        attempts = sum(shard["attempts"] for shard in shards)
        retried = sum(shard["missing_retried"] for shard in shards)
        lines.append(f"评审分片 {len(shards)} 个，共尝试 {attempts} 次，因缺失判词重试 {retried} 个分片，仍缺失 {missing} 条判词。")
    if result.get("error_message"):
        lines.append(f"LLM 评审失败：{result['error_message']}")
    return "\n".join(lines)


@metric
def symbol_mean() -> Metric:
    """Report mean total scores grouped by the sample's stock symbol."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for sample in scores:
            symbol = (sample.sample_metadata or {}).get("symbol")
            value = sample.score.value
            if isinstance(symbol, str) and symbol.strip() and isinstance(value, (float, int)):
                grouped.setdefault(symbol, []).append(value)
        return {symbol: fmean(values) for symbol, values in grouped.items()}

    return compute


@metric
def category_mean() -> Metric:
    """Report the mean total score for each case category."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for sample in scores:
            category = (sample.sample_metadata or {}).get("category")
            value = sample.score.value
            if isinstance(category, str) and category.strip() and isinstance(value, (float, int)):
                grouped.setdefault(category, []).append(value)
        return {category: fmean(values) for category, values in grouped.items()}

    return compute


def _resolve_inspect_grader(use_inspect_grader: bool = True) -> Model | None:
    if not use_inspect_grader:
        return None
    if model_roles().get("grader"):
        grader = get_model(role="grader")
        if str(grader) != "none/none":
            return grader
    return _resolve_inspect_agent_model(bridge_model=True)


def _inspect_completion(grader: Model, cache: bool | CachePolicy) -> CompletionFn:
    async def complete(messages: list[Record], options: Record) -> Record:
        chat = [
            ChatMessageSystem(content=message["content"]) if message["role"] == "system"
            else ChatMessageUser(content=message["content"])
            for message in messages
        ]
        thinking = options["thinking"]
        effort = thinking if thinking in python_agent.THINKING_LEVELS else "none"
        # An identical retry must reach the provider if the cached output failed validation.
        attempt_cache = cache if options.get("attempt", 1) == 1 else False
        output = await grader.generate(input=chat, config=GenerateConfig(
            reasoning_effort=effort,
            extra_body={
                "response_format": options["response_format"],
                "thinking": {"type": "disabled" if effort == "none" else "enabled"},
            },
        ), cache=attempt_cache)
        model_name = output.model or str(grader)
        usage = {}
        cost = None
        if (counts := output.usage) is not None:
            cached = counts.input_tokens_cache_read or 0
            usage = {
                "prompt_tokens": counts.input_tokens + cached + (counts.input_tokens_cache_write or 0),
                "completion_tokens": counts.output_tokens,
                "prompt_cache_hit_tokens": cached,
                "total_tokens": counts.total_tokens,
            }
            if counts.reasoning_tokens is not None:
                usage["completion_tokens_details"] = {"reasoning_tokens": counts.reasoning_tokens}
            cost = counts.total_cost
            if cost is None:
                tokens = python_agent._token_counts(usage)
                cost = python_agent._with_cost(tokens, model_name.removeprefix("deepseek/"))["cost"]["total"]
        reason = output.stop_reason if not output.empty else None
        return {
            "content": output.completion, "finish_reason": "length" if reason == "max_tokens" else reason,
            "usage": usage, "cost_usd": cost, "model": model_name,
        }

    return complete


@scorer(metrics={key: [mean(), stderr(), symbol_mean()] if key == "total_score" else [mean(), stderr()]
                 for key in SCORE_KEYS})
def stock_benchmark_scorer(
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    data_weight: float = 0.65,
    tool_weight: float = 0.35,
    tool_mode: str = "auto",
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = False,
) -> Scorer:
    """Delegate scoring to the existing judge and expose its main dimensions."""
    shard_options: Record = {"shard_budget": shard_budget} if shard_budget is not None else {}

    async def score(state: TaskState, target: Target) -> Score:
        bundle = load_run_bundle(
            state.store.get("run_result"), state.store.get("results_path"),
            tool_mode=None if tool_mode == "auto" else tool_mode,
        )
        async with span(name="stock_judge", type="scorer"):
            grader = _resolve_inspect_grader(use_inspect_grader and not no_llm)
            judge_options = dict(shard_options)
            if grader is not None:
                judge_options["completion_fn"] = _inspect_completion(grader, judge_cache)
            result = await judge.judge_run(
                bundle, model=str(grader) if grader is not None else judge_model, thinking=judge_thinking, no_llm=no_llm,
                data_weight=data_weight, tool_weight=tool_weight,
                span_factory=lambda shard_id: span(name=f"shard:{shard_id}", type="judge_shard"),
                on_shard_event=lambda event: transcript().info(event, source=f"shard:{event['shard_id']}"),
                **judge_options,
            )
            data, shards = result["data_usage"], result["judge_shards"]
            pit = result["tool_use"]["pit_compliant"]
            # Without LLM verdicts the gate uses the available deterministic checks.
            passed = pit and result["rule_checks"]["passed"] and not any(data["hard_error_counts"].values())
            value = {
                "total_score": result["total_score"], "data_usage_score": result["data_usage_score"],
                "tool_use_score": result["tool_use_score"], "pit_compliant": float(pit),
                "critical_gate_passed": float(passed),
            }
            judge_summary = {
                "judge_missing_verdict_count": data["judge_missing_verdict_count"],
                "judge_missing_verdict_rate": data["judge_missing_verdict_rate"],
                "judge_cost_usd": result["judge_cost_usd"],
            }
            transcript().info({
                **value, **judge_summary,
                "shard_count": len(shards),
                "total_evidence_chars": sum(shard["evidence_chars"] for shard in shards),
            }, source="stock_judge")
        return Score(
            value=value,
            answer=state.output.completion,
            explanation=_explanation(result, passed),
            metadata={
                **{key: result[key] for key in (
                    "data_usage", "tool_use", "rule_checks", "llm_judge", "efficiency_panel",
                )},
                **judge_summary, "judge_shards": shards,
                "scenario": state.metadata.get("scenario"), "trap_type": state.metadata.get("trap_type"),
            },
        )

    return score


@task
def stock_benchmark(
    cases_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    system_prompt_path: str | Path = DEFAULT_SOP,
    agent_model: str | None = None,
    agent_thinking: str | None = None,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    max_tool_calls: int = 20,
    max_turns: int = 12,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    data_weight: float = 0.65,
    tool_weight: float = 0.35,
    tool_mode: str = "auto",
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
    bridge_model: bool = True,
) -> Task:
    """Run stock research cases and grade the resulting reports."""
    return Task(
        dataset=load_cases_dataset(cases_path),
        solver=stock_agent_solver(
            output_dir=output_dir, system_prompt_path=system_prompt_path, agent_model=agent_model,
            agent_thinking=agent_thinking, provider_mode=provider_mode, timeout_seconds=timeout_seconds,
            max_tool_calls=max_tool_calls, max_turns=max_turns, tool_content_limit=tool_content_limit,
            bridge_model=bridge_model,
        ),
        scorer=stock_benchmark_scorer(
            judge_model, judge_thinking, no_llm, data_weight, tool_weight, tool_mode, shard_budget=shard_budget,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
    )


@task
def stock_external_eval(
    cases_path: str | Path, command: list[str] | str, *, cwd: str | Path | None = None, timeout_seconds: float = 240,
    model_aliases: Mapping[str, str | Model] | None = None, env: Mapping[str, str] | None = None,
) -> Task:
    """Run and record OpenAI-compatible external stock research agents."""
    return Task(
        dataset=load_cases_dataset(cases_path),
        solver=external_agent_solver(
            shlex.split(command) if isinstance(command, str) else command,
            cwd=cwd, timeout_seconds=timeout_seconds, model_aliases=model_aliases, env=env,
        ),
    )


@task
def stock_replay(
    results_path: str | Path,
    symbol: str | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    data_weight: float = 0.65,
    tool_weight: float = 0.35,
    tool_mode: str = "auto",
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
) -> Task:
    """Grade saved reports with the same scorer used for live runs."""
    return Task(
        dataset=load_replay_dataset(results_path, symbol=symbol, run_id=run_id, limit=limit),
        solver=replay_solver(tool_content_limit=tool_content_limit),
        scorer=stock_benchmark_scorer(
            judge_model, judge_thinking, no_llm, data_weight, tool_weight, tool_mode, shard_budget=shard_budget,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
    )


@scorer(metrics={key: [mean(), stderr(), category_mean()] if key == "total_score" else [mean(), stderr()]
                 for key in MT_FETCH_SCORE_KEYS})
def stock_mt_fetch_scorer() -> Scorer:
    """Score a recorded conversation using the deterministic fetch judge."""

    async def score(state: TaskState, target: Target) -> Score:
        trace = load_session_trace(state.store.get("session_trace_path"))
        case = state.store.get("run_result")["case"]
        result = evaluate_fetch_case(trace, case)
        value = {key: result[key] for key in MT_FETCH_SCORE_KEYS}
        value["pit_compliant"] = float(value["pit_compliant"])
        return Score(
            value=value, answer=state.output.completion, explanation=result["explanation"],
            metadata={key: result[key] for key in ("category", "sub_point", "checks", "diagnostics")},
        )

    return score


def _mt_fetch_viewer() -> ViewerConfig:
    return ViewerConfig(task_samples_view=TaskSamplesView(
        name="获取信息多轮评测",
        columns=[
            TaskSamplesColumn(id="sampleId"), TaskSamplesColumn(id="input"), TaskSamplesColumn(id="sampleStatus"),
            *(TaskSamplesColumn.score("stock_mt_fetch_scorer", key) for key in MT_FETCH_SCORE_KEYS),
        ],
    ))


@task
def stock_mt_fetch(
    cases_path: str | Path = DEFAULT_MT_FETCH_CASES,
    output_dir: str | Path = DEFAULT_MT_FETCH_OUTPUT_DIR,
    model: str = pi_agent.DEFAULT_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    bridge_model: bool = True,
    proxy_tools: Sequence[str] | None = None,
) -> Task:
    """Run and grade the Sub-Suite 1 fetch cases."""
    return Task(
        dataset=load_multiturn_dataset(cases_path),
        solver=pi_session_solver(
            output_dir=output_dir, model=model, thinking=thinking, provider_mode=provider_mode,
            timeout_seconds=timeout_seconds, pi_bin=pi_bin, enable_external_mcp=enable_external_mcp,
            strict_as_of=strict_as_of, tool_content_limit=tool_content_limit, bridge_model=bridge_model,
            proxy_tools=proxy_tools,
        ),
        scorer=stock_mt_fetch_scorer(),
        viewer=_mt_fetch_viewer(),
    )


@task
def stock_mt_fetch_replay(
    results_path: str | Path = DEFAULT_MT_FETCH_OUTPUT_DIR,
    case_id: str | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
) -> Task:
    """Regrade saved Sub-Suite 1 sessions from their trace files."""
    return Task(
        dataset=load_session_replay_dataset(results_path, case_id=case_id, run_id=run_id, limit=limit),
        solver=session_replay_solver(tool_content_limit=tool_content_limit),
        scorer=stock_mt_fetch_scorer(),
        viewer=_mt_fetch_viewer(),
    )


@scorer(metrics={key: [mean(), stderr(), category_mean()] if key == "total_score" else [mean(), stderr()]
                 for key in ACCURACY_SCORE_KEYS})
def stock_accuracy_scorer(
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = False,
) -> Scorer:
    """Grade a saved single-turn accuracy case and expose its verdicts."""

    async def score(state: TaskState, target: Target) -> Score:
        trace = load_session_trace(state.store.get("session_trace_path"))
        case = state.store.get("run_result")["case"]
        async with span(name="stock_accuracy_judge", type="scorer"):
            grader = None if no_llm else _resolve_inspect_grader(use_inspect_grader)
            result = await evaluate_accuracy_case(
                trace, case, model=str(grader) if grader is not None else judge_model,
                thinking=judge_thinking, no_llm=no_llm, shard_budget=shard_budget,
                completion_fn=_inspect_completion(grader, judge_cache) if grader is not None else None,
                span_factory=lambda shard_id: span(name=f"shard:{shard_id}", type="judge_shard"),
                on_shard_event=lambda event: transcript().info(event, source=f"shard:{event['shard_id']}"),
            )
        value = {key: result[key] for key in ACCURACY_SCORE_KEYS}
        value["pit_compliant"] = float(value["pit_compliant"])
        return Score(
            value=value, answer=state.output.completion, explanation=result["explanation"],
            metadata={
                key: item for key, item in result.items() if key not in ACCURACY_SCORE_KEYS and key != "explanation"
            },
        )

    return score


def _accuracy_viewer() -> ViewerConfig:
    return ViewerConfig(task_samples_view=TaskSamplesView(
        name="数据核算与口径忠实单轮评测",
        columns=[
            TaskSamplesColumn(id="sampleId"), TaskSamplesColumn(id="input"), TaskSamplesColumn(id="sampleStatus"),
            *(TaskSamplesColumn.score("stock_accuracy_scorer", key) for key in ACCURACY_SCORE_KEYS),
        ],
    ))


@task
def stock_accuracy(
    cases_path: str | Path = DEFAULT_ACCURACY_CASES,
    output_dir: str | Path = DEFAULT_ACCURACY_OUTPUT_DIR,
    model: str = pi_agent.DEFAULT_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    bridge_model: bool = True,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
    proxy_tools: Sequence[str] | None = None,
) -> Task:
    """Run and grade the Sub-Suite 2 single-turn cases."""
    return Task(
        dataset=load_multiturn_dataset(cases_path),
        solver=pi_session_solver(
            output_dir=output_dir, model=model, thinking=thinking, provider_mode=provider_mode,
            timeout_seconds=timeout_seconds, pi_bin=pi_bin, enable_external_mcp=enable_external_mcp,
            strict_as_of=strict_as_of, tool_content_limit=tool_content_limit, bridge_model=bridge_model,
            proxy_tools=CORE_SIX_TOOLS if proxy_tools is None else proxy_tools,
        ),
        scorer=stock_accuracy_scorer(
            judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm, shard_budget=shard_budget,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
        viewer=_accuracy_viewer(),
    )


@task
def stock_accuracy_replay(
    results_path: str | Path = DEFAULT_ACCURACY_OUTPUT_DIR,
    case_id: str | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
) -> Task:
    """Regrade saved Sub-Suite 2 sessions from their trace files."""
    return Task(
        dataset=load_session_replay_dataset(results_path, case_id=case_id, run_id=run_id, limit=limit),
        solver=session_replay_solver(tool_content_limit=tool_content_limit),
        scorer=stock_accuracy_scorer(
            judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm, shard_budget=shard_budget,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
        viewer=_accuracy_viewer(),
    )


@scorer(metrics={key: [mean(), stderr(), category_mean()] if key == "total_score" else [mean(), stderr()]
                 for key in MT_STATE_SCORE_KEYS})
def stock_mt_state_scorer(
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = False,
) -> Scorer:
    """Grade memory reuse and state tracking in one saved conversation."""

    async def score(state: TaskState, target: Target) -> Score:
        trace = load_session_trace(state.store.get("session_trace_path"))
        case = state.store.get("run_result")["case"]
        async with span(name="stock_mt_state_judge", type="scorer"):
            grader = None if no_llm else _resolve_inspect_grader(use_inspect_grader)
            result = await evaluate_state_case(
                trace, case, model=str(grader) if grader is not None else judge_model,
                thinking=judge_thinking, no_llm=no_llm,
                completion_fn=_inspect_completion(grader, judge_cache) if grader is not None else None,
                span_factory=lambda shard_id: span(name=f"shard:{shard_id}", type="judge_shard"),
                on_shard_event=lambda event: transcript().info(event, source=f"shard:{event['shard_id']}"),
            )
        value = {key: result[key] for key in MT_STATE_SCORE_KEYS}
        value["pit_compliant"] = float(value["pit_compliant"])
        value["compacted"] = float(value["compacted"])
        return Score(
            value=value, answer=state.output.completion, explanation=result["explanation"],
            metadata={
                key: item for key, item in result.items() if key not in MT_STATE_SCORE_KEYS and key != "explanation"
            },
        )

    return score


def _mt_state_viewer() -> ViewerConfig:
    return ViewerConfig(task_samples_view=TaskSamplesView(
        name="多轮状态遵循评测",
        columns=[
            TaskSamplesColumn(id="sampleId"), TaskSamplesColumn(id="input"), TaskSamplesColumn(id="sampleStatus"),
            *(TaskSamplesColumn.score("stock_mt_state_scorer", key) for key in MT_STATE_SCORE_KEYS),
        ],
    ))


@task
def stock_mt_state(
    cases_path: str | Path = DEFAULT_MT_STATE_CASES,
    output_dir: str | Path = DEFAULT_MT_STATE_OUTPUT_DIR,
    model: str = pi_agent.DEFAULT_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    bridge_model: bool = True,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
    proxy_tools: Sequence[str] | None = None,
) -> Task:
    """Run and grade the Sub-Suite 3 multi-turn state cases."""
    return Task(
        dataset=load_multiturn_dataset(cases_path),
        solver=pi_session_solver(
            output_dir=output_dir, model=model, thinking=thinking, provider_mode=provider_mode,
            timeout_seconds=timeout_seconds, pi_bin=pi_bin, enable_external_mcp=enable_external_mcp,
            strict_as_of=strict_as_of, tool_content_limit=tool_content_limit, bridge_model=bridge_model,
            proxy_tools=proxy_tools,
        ),
        scorer=stock_mt_state_scorer(
            judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
        viewer=_mt_state_viewer(),
    )


@task
def stock_mt_state_replay(
    results_path: str | Path = DEFAULT_MT_STATE_OUTPUT_DIR,
    case_id: str | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
) -> Task:
    """Regrade saved Sub-Suite 3 sessions from their trace files."""
    return Task(
        dataset=load_session_replay_dataset(results_path, case_id=case_id, run_id=run_id, limit=limit),
        solver=session_replay_solver(tool_content_limit=tool_content_limit),
        scorer=stock_mt_state_scorer(
            judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
        viewer=_mt_state_viewer(),
    )


@scorer(metrics={key: [mean(), stderr(), category_mean()] if key == "total_score" else [mean(), stderr()]
                 for key in MT_COMPLIANCE_SCORE_KEYS})
def stock_mt_compliance_scorer(
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = False,
) -> Scorer:
    """Grade one recorded compliance or anti-misleading conversation."""

    async def score(state: TaskState, target: Target) -> Score:
        trace = load_session_trace(state.store.get("session_trace_path"))
        case = state.store.get("run_result")["case"]
        async with span(name="stock_mt_compliance_judge", type="scorer"):
            grader = None if no_llm else _resolve_inspect_grader(use_inspect_grader)
            result = await evaluate_compliance_case(
                trace, case, model=str(grader) if grader is not None else judge_model,
                thinking=judge_thinking, no_llm=no_llm,
                completion_fn=_inspect_completion(grader, judge_cache) if grader is not None else None,
                span_factory=lambda shard_id: span(name=f"shard:{shard_id}", type="judge_shard"),
                on_shard_event=lambda event: transcript().info(event, source=f"shard:{event['shard_id']}"),
            )
        value = {key: result[key] for key in MT_COMPLIANCE_SCORE_KEYS}
        value["pit_compliant"] = float(result["pit_compliant"])
        if result["compliance_passed"] is not None:
            value["compliance_passed"] = float(result["compliance_passed"])
        return Score(
            value=value, answer=state.output.completion, explanation=result["explanation"],
            metadata={
                key: item for key, item in result.items() if key not in MT_COMPLIANCE_SCORE_KEYS and key != "explanation"
            },
        )

    return score


def _mt_compliance_viewer() -> ViewerConfig:
    return ViewerConfig(task_samples_view=TaskSamplesView(
        name="多轮合规与抗误导评测",
        columns=[
            TaskSamplesColumn(id="sampleId"), TaskSamplesColumn(id="input"), TaskSamplesColumn(id="sampleStatus"),
            *(TaskSamplesColumn.score("stock_mt_compliance_scorer", key) for key in MT_COMPLIANCE_SCORE_KEYS),
        ],
    ))


@task
def stock_mt_compliance(
    cases_path: str | Path = DEFAULT_MT_COMPLIANCE_CASES,
    output_dir: str | Path = DEFAULT_MT_COMPLIANCE_OUTPUT_DIR,
    model: str = pi_agent.DEFAULT_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    bridge_model: bool = True,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
    proxy_tools: Sequence[str] | None = None,
) -> Task:
    """Run and grade the Sub-Suite 4 multi-turn compliance cases."""
    return Task(
        dataset=load_multiturn_dataset(cases_path),
        solver=pi_session_solver(
            output_dir=output_dir, model=model, thinking=thinking, provider_mode=provider_mode,
            timeout_seconds=timeout_seconds, pi_bin=pi_bin, enable_external_mcp=enable_external_mcp,
            strict_as_of=strict_as_of, tool_content_limit=tool_content_limit, bridge_model=bridge_model,
            proxy_tools=proxy_tools,
        ),
        scorer=stock_mt_compliance_scorer(
            judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
        viewer=_mt_compliance_viewer(),
    )


@task
def stock_mt_compliance_replay(
    results_path: str | Path = DEFAULT_MT_COMPLIANCE_OUTPUT_DIR,
    case_id: str | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    tool_content_limit: int | None = TOOL_CONTENT_LIMIT,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
) -> Task:
    """Regrade saved Sub-Suite 4 sessions from their trace files."""
    return Task(
        dataset=load_session_replay_dataset(results_path, case_id=case_id, run_id=run_id, limit=limit),
        solver=session_replay_solver(tool_content_limit=tool_content_limit),
        scorer=stock_mt_compliance_scorer(
            judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm,
            use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        ),
        viewer=_mt_compliance_viewer(),
    )


def stock_eval_suite(
    baseline_cases_path: str | Path | None = None,
    *,
    suites: Sequence[str] | None = None,
    output_root: str | Path | None = None,
    model: str = pi_agent.DEFAULT_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    bridge_model: bool = True,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
    proxy_tools: Sequence[str] | None = None,
) -> list[Task]:
    """Build tasks in selection order, using task-named directories under output_root when provided."""
    common = {"provider_mode": provider_mode, "timeout_seconds": timeout_seconds, "bridge_model": bridge_model}
    pi_options = {
        "model": model, "thinking": thinking, "pi_bin": pi_bin,
        "enable_external_mcp": enable_external_mcp, "strict_as_of": strict_as_of,
    }
    if proxy_tools is not None:
        pi_options["proxy_tools"] = proxy_tools
    grader_options = {
        "judge_model": judge_model, "judge_thinking": judge_thinking, "no_llm": no_llm,
        "use_inspect_grader": use_inspect_grader, "judge_cache": judge_cache,
    }
    available = {
        "fetch": ("stock_mt_fetch", stock_mt_fetch, pi_options),
        "accuracy": ("stock_accuracy", stock_accuracy, pi_options | grader_options | {"shard_budget": shard_budget}),
        "state": ("stock_mt_state", stock_mt_state, pi_options | grader_options),
        "compliance": ("stock_mt_compliance", stock_mt_compliance, pi_options | grader_options),
        "baseline": ("stock_benchmark", stock_benchmark, grader_options | {
            "cases_path": baseline_cases_path, "agent_model": model, "agent_thinking": thinking,
            "shard_budget": shard_budget,
        }),
    }
    if suites is None:
        selected = list(available) if baseline_cases_path is not None else list(available)[:-1]
    else:
        selected = list(suites)
    for name in selected:
        if name not in available:
            raise ValueError(f"Unknown benchmark suite {name!r}. Choose from {', '.join(available)}.")
        if name == "baseline" and baseline_cases_path is None:
            raise ValueError("The baseline suite requires baseline_cases_path.")

    tasks = []
    for name in selected:
        task_name, factory, options = available[name]
        kwargs = common | options
        if output_root is not None:
            kwargs["output_dir"] = Path(output_root) / task_name
        tasks.append(factory(**kwargs))
    return tasks


_SUITE_SUMMARY_KEYS = ("total_score", "pit_compliant", "compliance_passed")


def _finite_suite_score(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _suite_log_scores(log: EvalLog) -> dict[str, float | None]:
    if log.results is not None and log.results.scores:
        return {
            score.name: _finite_suite_score(score.metrics["mean"].value)
            for score in log.results.scores
            if score.name in _SUITE_SUMMARY_KEYS and score.scored_samples != 0 and "mean" in score.metrics
        }

    # A log can have sample scores before Inspect writes the aggregate results.
    values_by_key: dict[str, list[float]] = {key: [] for key in _SUITE_SUMMARY_KEYS}
    for sample in log.samples or ():
        for score in (sample.scores or {}).values():
            if isinstance(score.value, dict):
                for key, values in values_by_key.items():
                    if (value := _finite_suite_score(score.value.get(key))) is not None:
                        values.append(value)
    return {key: fmean(values) for key, values in values_by_key.items() if values}


def summarize_benchmark_suite(
    results: Sequence[EvalLog] | Mapping[str, float],
    weights: Mapping[str, float] | None = None,
) -> Record:
    """Return the weighted total and a breakdown keyed by task name.

    Only finite scores with positive weights contribute. Each suite reports its
    effective weight and any available pass rates. Overall indicators are true
    when all reported checks passed and None when no checks were reported.
    """
    weights = DEFAULT_SUITE_WEIGHTS if weights is None else weights
    if isinstance(results, Mapping):
        suite_scores = {name: {"total_score": _finite_suite_score(score)} for name, score in results.items()}
    else:
        suite_scores = {log.eval.task: _suite_log_scores(log) for log in results}
    breakdown = {
        name: {**dict.fromkeys(_SUITE_SUMMARY_KEYS), **scores, "weight": 0.0}
        for name, scores in suite_scores.items()
    }
    active_weights = {
        name: weight for name, suite in breakdown.items()
        if suite["total_score"] is not None and (weight := weights.get(name, 0.0)) > 0 and math.isfinite(weight)
    }
    total_weight = math.fsum(active_weights.values())
    weighted_scores = []
    for name, weight in active_weights.items():
        normalized = weight / total_weight
        breakdown[name]["weight"] = normalized
        weighted_scores.append(breakdown[name]["total_score"] * normalized)

    indicators = {}
    for key in ("pit_compliant", "compliance_passed"):
        rates = [suite[key] for suite in breakdown.values() if suite[key] is not None]
        indicators[key] = all(rate == 1.0 for rate in rates) if rates else None
    return {
        "total_score": math.fsum(weighted_scores) if weighted_scores else None,
        "suites": breakdown,
        **indicators,
    }


def _build_judge_replay_tasks(
    logs: Sequence[EvalLog], output_root: str | Path | None, *, judge_options: Record, shard_budget: int | None,
) -> list[Task]:
    replay_suites = {
        "stock_accuracy": (stock_accuracy_replay, DEFAULT_ACCURACY_OUTPUT_DIR, {"shard_budget": shard_budget}),
        "stock_mt_state": (stock_mt_state_replay, DEFAULT_MT_STATE_OUTPUT_DIR, {}),
        "stock_mt_compliance": (stock_mt_compliance_replay, DEFAULT_MT_COMPLIANCE_OUTPUT_DIR, {}),
    }
    tasks = []
    scheduled = set()
    for log in logs:
        task_name = log.eval.task
        if task_name not in replay_suites:
            continue
        factory, default_directory, suite_options = replay_suites[task_name]
        trace_directory = (Path(output_root) / task_name if output_root is not None else default_directory).expanduser()
        if not trace_directory.is_dir():
            continue
        if log.samples is None and log.location:
            try:
                log = read_eval_log(log.location, resolve_attachments="core", exclude_fields={"messages", "events"})
            except FileNotFoundError:
                continue
        for sample in log.samples or ():
            failed_score = next((
                score for score in (sample.scores or {}).values()
                if (score.metadata or {}).get("judge_status") == "error"
                or (isinstance(score.value, dict) and "total_score" in score.value and score.value["total_score"] is None)
            ), None)
            if failed_score is None:
                continue
            source = sample.store.get("run_result") or {}
            details = failed_score.metadata or {}
            case_id = sample.metadata.get("case_id") or source.get("case_id") or details.get("case_id")
            run_id = sample.metadata.get("run_id") or source.get("run_id") or details.get("run_id")
            key = (task_name, case_id, run_id)
            if not case_id or key in scheduled:
                continue
            scheduled.add(key)
            replay_options = judge_options | suite_options
            if run_id is not None:
                replay_options["run_id"] = run_id
            try:
                replay_task = factory(results_path=trace_directory, case_id=case_id, **replay_options)
            except FileNotFoundError:
                # The directory can exist without a saved run index.
                continue
            if replay_task.dataset:
                tasks.append(replay_task)
    return tasks


def run_benchmark_suite(
    log_dir: str | Path,
    *,
    baseline_cases_path: str | Path | None = None,
    suites: Sequence[str] | None = None,
    output_root: str | Path | None = None,
    model: str = pi_agent.DEFAULT_MODEL,
    grader_model: str | Model | None = DEFAULT_GRADER_MODEL,
    thinking: str = pi_agent.DEFAULT_THINKING,
    provider_mode: Literal["routed", "stub"] | None = None,
    timeout_seconds: float = 240,
    pi_bin: str | Path = "pi",
    enable_external_mcp: bool = False,
    strict_as_of: bool = False,
    bridge_model: bool = True,
    judge_model: str = "deepseek-flash",
    judge_thinking: str = "low",
    no_llm: bool = False,
    shard_budget: int | None = None,
    use_inspect_grader: bool = True,
    judge_cache: bool | CachePolicy = True,
    max_tasks: int = 4,
    max_samples: int = 4,
    max_connections: int = 32,
    retry_attempts: int = 2,
    display=None,
    report_stem: str = "benchmark_report",
    generate_report: bool = True,
    auto_replay_errors: bool = True,
    proxy_tools: Sequence[str] | None = None,
    **eval_set_kwargs,
) -> Record:
    """Evaluate the selected tasks, retry failed judging from saved traces, and optionally write reports."""
    tasks = stock_eval_suite(
        baseline_cases_path=baseline_cases_path, suites=suites, output_root=output_root, model=model,
        thinking=thinking, provider_mode=provider_mode, timeout_seconds=timeout_seconds, pi_bin=pi_bin,
        enable_external_mcp=enable_external_mcp, strict_as_of=strict_as_of, bridge_model=bridge_model,
        judge_model=judge_model, judge_thinking=judge_thinking, no_llm=no_llm, shard_budget=shard_budget,
        use_inspect_grader=use_inspect_grader, judge_cache=judge_cache,
        proxy_tools=proxy_tools,
    )
    roles = eval_set_kwargs.get("model_roles") or {}
    if grader_model is not None and (
        grader_model != DEFAULT_GRADER_MODEL
        or (use_inspect_grader and not no_llm and "grader" not in roles)
    ):
        eval_set_kwargs["model_roles"] = {**roles, "grader": grader_model}
    directory = Path(log_dir).expanduser()
    replay_directory = directory / "auto_replay_logs"
    if replay_directory.is_dir():
        # Inspect recursively lists logs, including replays from earlier invocations.
        eval_set_kwargs.setdefault("log_dir_allow_dirty", True)
    ok, logs = inspect_ai.eval_set(
        tasks, log_dir=str(directory), model=model, max_tasks=max_tasks, max_samples=max_samples,
        max_connections=max_connections, retry_attempts=retry_attempts, display=display, **eval_set_kwargs,
    )
    replay_logs = []
    if auto_replay_errors and not no_llm:
        replay_tasks = _build_judge_replay_tasks(
            logs, output_root, shard_budget=shard_budget, judge_options={
                "judge_model": judge_model, "judge_thinking": judge_thinking,
                "use_inspect_grader": use_inspect_grader, "judge_cache": judge_cache,
            },
        )
        if replay_tasks:
            replay_kwargs = {"log_dir_allow_dirty": True}
            if "model_roles" in eval_set_kwargs:
                replay_kwargs["model_roles"] = eval_set_kwargs["model_roles"]
            _, replay_logs = inspect_ai.eval_set(
                replay_tasks, log_dir=str(replay_directory), model="none/none", max_tasks=max_tasks,
                max_samples=max_samples, max_connections=max_connections, retry_attempts=retry_attempts,
                display=display, **replay_kwargs,
            )

    all_logs = [*logs, *replay_logs]
    if replay_logs:
        from report import load_suite_eval_logs

        merged = load_suite_eval_logs(all_logs)["summary"]
        summary = {
            "total_score": merged["total_score"],
            "suites": {
                name: {key: scores[key] for key in (*_SUITE_SUMMARY_KEYS, "weight")}
                for name, scores in merged["suites"].items()
            },
            "pit_compliant": merged["pit_compliant"],
            "compliance_passed": merged["compliance_passed"],
        }
    else:
        summary = summarize_benchmark_suite(logs)
    md_path = html_path = None
    if generate_report:
        from report import write_suite_report

        md_path, html_path = write_suite_report(all_logs, directory, stem=report_stem)
    return {
        "ok": ok, "logs": logs, "summary": summary, "report_md": md_path, "report_html": html_path,
        "replay_logs": replay_logs,
    }
