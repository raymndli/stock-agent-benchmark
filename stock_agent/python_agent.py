"""Run the stock research tool loop directly against DeepSeek Chat Completions."""

import asyncio
import fcntl
import json
import math
import os
from collections.abc import Callable
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, JsonValue, ValidationError

from agent_runtime import STATUS, compact, tool_summary
from proxy_mcp.cache import JsonCache
from proxy_mcp.mock_hooks import load_mock_config
from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.providers.base import DataProvider, StubProvider
from proxy_mcp.providers.router import RoutedProvider
from proxy_mcp.schemas import TOOL_DESCRIPTIONS, TOOL_REQUEST_MODELS, MockScenario, ToolName, ToolRequest
from proxy_mcp.server import DEFAULT_PYTHON_MAX_RESPONSE_BYTES, PROJECT_DIR, Proxy
from proxy_mcp.trace_logger import TraceLogger

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
TOOL_PREFIX = "mcp__stock_eval_proxy__"
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRY_DELAY_SECONDS = 0.25
# Nanodollars per token, in input, output, cacheRead order.
PRICES = {"deepseek-flash": (300, 1200, 6), "deepseek-v4-pro": (1320, 3960, 44)}


class _Function(BaseModel):
    name: str
    arguments: str


class _ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: _Function


class _AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[_ToolCall] | None = None


class _Choice(BaseModel):
    message: _AssistantMessage
    finish_reason: str


class _Completion(BaseModel):
    choices: list[_Choice]
    usage: dict | None = None


class _AssistantError(Exception):
    pass


def _tools() -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": TOOL_PREFIX + name,
            "description": description,
            "parameters": TOOL_REQUEST_MODELS[name].model_json_schema(),
        }}
        for name, description in TOOL_DESCRIPTIONS.items()
    ]


def _token_counts(usage: dict) -> dict[str, int]:
    prompt = usage.get("prompt_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    cached = usage.get("prompt_cache_hit_tokens")
    if cached is None:
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    total = usage.get("total_tokens")
    return {
        "input": prompt - cached, "output": completion, "cacheRead": cached,
        "cacheWrite": 0, "reasoning": reasoning, "totalTokens": prompt + completion if total is None else total,
    }


def _with_cost(counts: dict[str, int], model: str) -> dict:
    keys = ("input", "output", "cacheRead")
    charges = {key: counts[key] * rate for key, rate in zip(keys, PRICES.get(model, (0, 0, 0)), strict=True)}
    cost = {key: charge / 1_000_000_000 for key, charge in charges.items()}
    return {**counts, "cost": {**cost, "cacheWrite": 0.0, "total": sum(charges.values()) / 1_000_000_000}}


async def _complete(
    client: httpx.AsyncClient, url: str, headers: dict[str, str], body: dict, deadline: float,
) -> _Completion:
    loop = asyncio.get_running_loop()
    for attempt in range(3):
        if loop.time() >= deadline:
            raise TimeoutError
        try:
            response = await client.post(url, headers=headers, json=body)
            response.raise_for_status()
            break
        except httpx.HTTPStatusError as error:
            if attempt == 2 or error.response.status_code not in RETRYABLE_STATUS:
                raise
        except (httpx.TimeoutException, httpx.ConnectError):
            if attempt == 2:
                raise
        await asyncio.sleep(RETRY_DELAY_SECONDS * 2 ** attempt)
    try:
        completion = _Completion.model_validate_json(response.content)
    except ValidationError as error:
        details = ", ".join(".".join(map(str, item["loc"])) or "response"
                            for item in error.errors(include_input=False))
        raise _AssistantError(f"Invalid DeepSeek response fields: {details}") from error
    if not completion.choices:
        raise _AssistantError("DeepSeek returned no choices")
    return completion


async def _execute_tool(proxy: Proxy, call: _ToolCall) -> tuple[dict, JsonValue, str]:
    # Proxy.reject also accepts an unknown name at runtime and traces the error under that name.
    name = cast(ToolName, call.function.name.removeprefix(TOOL_PREFIX))
    request_model = TOOL_REQUEST_MODELS.get(name)
    arguments: JsonValue = call.function.arguments
    request: ToolRequest | None = None
    try:
        parsed = json.loads(call.function.arguments)
        compact(parsed)  # Reject non-finite numeric values accepted by the default JSON decoder.
        arguments = parsed
        warnings = []
    except (ValueError, RecursionError):
        warnings = ["arguments: expected valid JSON"]
    if request_model is None:
        warnings.insert(0, f"Unknown tool: {name}")
    elif not warnings:
        try:
            request = request_model.model_validate(arguments).to_tool_request()
        except ValidationError as error:
            warnings = [
                f"{'.'.join(map(str, item['loc'])) or 'arguments'}: {item['msg']}"
                for item in error.errors(include_input=False)
            ]
    if request is None:
        response = proxy.reject(name, arguments if isinstance(arguments, dict) else {}, warnings)
    else:
        response = await proxy.call(name, request)

    content = format_tool_response_for_model(name, response)
    summary = tool_summary(
        name, call.id, response.model_dump(mode="json"), None, response.model_dump_json(), content, "aligned",
    )
    return summary, arguments, content


def _add_raw_sizes(trace_path: Path, offset: int, summaries: list[dict]) -> None:
    pending = {call["proxy_tool_call_id"]: call for call in summaries}
    if pending:
        with trace_path.open("rb") as trace:
            trace.seek(offset)
            for line in trace:
                try:
                    entry = json.loads(line)
                    call_id = entry["tool_call_id"]
                    if call_id in pending:
                        pending[call_id]["raw_chars"] = len(compact(entry["raw_response"]))
                        del pending[call_id]
                except (ValueError, KeyError, TypeError):
                    # A shared trace can have a partial entry from another run.
                    continue
                if not pending:
                    break


def _default_provider(mode: str, env: dict[str, str]) -> DataProvider:
    if mode == "stub":
        return StubProvider()
    # The routed MCP clients read their credentials from the process environment.
    for name in ("HITHINK_API_KEY", "EASTMONEY_API_KEY"):
        if token := env.get(name):
            os.environ.setdefault(name, token)
    return RoutedProvider()


async def run_python_agent(
    prompt: str,
    *,
    events_path: str | Path,
    system_prompt: str | None = None,
    model: str | None = None,
    thinking: str | None = None,
    timeout_seconds: float = 240,
    max_tool_calls: int = 20,
    max_turns: int = 12,
    proxy: Proxy | None = None,
    proxy_trace_path: str | Path | None = None,
    provider: DataProvider | None = None,
    provider_mode: Literal["routed", "stub"] | None = None,
    cache_dir: str | Path | None = None,
    run_id: str | None = None,
    mocks: dict[ToolName, MockScenario] | None = None,
    max_response_bytes: int | None = DEFAULT_PYTHON_MAX_RESPONSE_BYTES,
    truncate_publications: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """Run one conversation and return the fields consumed by the results log.

    A supplied Proxy owns its configuration and trace path. A supplied HTTP
    client stays open for the caller. The default trace is next to events_path.
    Tool counts include executions interrupted by the deadline. Tool summaries
    describe executions with a recorded Proxy response.
    """
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + timeout_seconds
    events_path = Path(events_path)
    if proxy is not None:
        trace_path, run_id = proxy.trace.path, proxy.run_id
    else:
        trace_path = (Path(proxy_trace_path) if proxy_trace_path is not None
                      else events_path.with_name("proxy_trace.jsonl"))
        run_id = run_id or uuid4().hex
    trace_path = trace_path.resolve()
    model = (model or DEFAULT_MODEL).removeprefix("deepseek/")
    totals = _token_counts({})
    summaries: list[dict] = []
    thinking_blocks: list[dict] = []
    tool_count = turn_count = 0
    final_answer = ""
    stop_reason = None
    duration_ms = None

    async def converse(
        active_client: httpx.AsyncClient, url: str, headers: dict[str, str], active_proxy: Proxy,
        log_event: Callable[..., None],
    ) -> tuple[str, str | None]:
        nonlocal tool_count, turn_count, stop_reason, final_answer
        messages = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": model, "messages": messages, "tools": _tools(), "stream": False,
            "thinking": {"type": "enabled" if thinking in THINKING_LEVELS else "disabled"},
        }

        async def execute(call: _ToolCall, finished: dict[str, dict]) -> dict:
            nonlocal tool_count
            if loop.time() >= deadline:
                raise TimeoutError
            tool_count += 1
            summary, arguments, content = await _execute_tool(active_proxy, call)
            finished[call.id] = summary
            event = {key: value for key, value in summary.items() if key != "raw_chars"}
            log_event("tool_execution", turn=turn_count, arguments=arguments, model_content=content, **event)
            return {"role": "tool", "tool_call_id": call.id, "content": content}

        while turn_count < max_turns:
            if loop.time() >= deadline:
                raise TimeoutError
            turn_count += 1
            log_event("turn_start", turn=turn_count)
            turn_finish = None
            try:
                completion = await _complete(active_client, url, headers, body, deadline)
                choice = completion.choices[0]
                assistant = choice.message
                turn_finish = stop_reason = choice.finish_reason
                final_answer = assistant.content or ""
                reasoning = assistant.reasoning_content or ""
                if reasoning:
                    thinking_blocks.append({"type": "thinking", "thinking": reasoning})
                for key, count in _token_counts(completion.usage or {}).items():
                    totals[key] += count
                calls = assistant.tool_calls or []
                history = {"role": "assistant", "content": assistant.content, "reasoning_content": reasoning}
                if calls:
                    history["tool_calls"] = [call.model_dump(mode="json") for call in calls]
                log_event(
                    "assistant_message", turn=turn_count, content=assistant.content, reasoning_content=reasoning,
                    tool_calls=history.get("tool_calls", []), usage=completion.usage, finish_reason=stop_reason,
                )
                if loop.time() >= deadline:
                    raise TimeoutError
                if stop_reason == "stop" and not calls and final_answer.strip():
                    return "completed", None
                if stop_reason != "tool_calls" or not calls:
                    raise _AssistantError(f"Assistant returned no usable result (finish_reason={stop_reason!r})")
                if tool_count + len(calls) > max_tool_calls:
                    return "tool_budget_exceeded", f"Tool calls would exceed {max_tool_calls}"
                if len({call.id for call in calls}) != len(calls):
                    raise _AssistantError("DeepSeek returned duplicate tool call IDs in one turn")
                messages.append(history)
                finished: dict[str, dict] = {}
                tasks = [asyncio.create_task(execute(call, finished)) for call in calls]
                try:
                    messages.extend(await asyncio.gather(*tasks))
                    if loop.time() >= deadline:
                        raise TimeoutError
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    summaries.extend(finished[call.id] for call in calls if call.id in finished)
            finally:
                log_event("turn_end", turn=turn_count, finish_reason=turn_finish, tool_call_count=tool_count)
        return "turn_budget_exceeded", f"Assistant turns exhausted the budget of {max_turns}"

    reason, error_message = "process_error", None
    try:
        if events_path.resolve() == trace_path:
            raise ValueError("events_path and proxy trace path must differ")
        events_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.touch(mode=0o600, exist_ok=True)
        trace_offset = trace_path.stat().st_size
        fd = os.open(events_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", errors="backslashreplace") as events:
            def log_event(kind: str, **fields) -> None:
                event = {"type": kind, "timestamp": datetime.now(UTC).isoformat(), "run_id": run_id, **fields}
                line = compact(event) + "\n"
                fcntl.flock(events, fcntl.LOCK_EX)
                try:
                    events.write(line)
                    events.flush()
                finally:
                    fcntl.flock(events, fcntl.LOCK_UN)

            log_event("session_start", model=model, thinking=thinking, prompt=prompt, system_prompt=system_prompt)
            try:
                if not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or min(max_turns, max_tool_calls) < 0:
                    raise ValueError("Expected a finite positive timeout and nonnegative budgets")
                if thinking not in (None, "off", *THINKING_LEVELS):
                    raise ValueError(f"Unknown thinking level: {thinking!r}")
                if client is not None and transport is not None:
                    raise ValueError("Pass either client or transport")
                async with asyncio.timeout_at(deadline):
                    env = {key: value for key, value in dotenv_values(PROJECT_DIR / ".env", interpolate=False).items()
                           if value is not None}
                    env.update(os.environ)
                    base_url = (env.get("DEEPSEEK_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")
                    key = (env.get("DEEPSEEK_API_KEY") or "").strip()
                    if not key and client is None and transport is None:
                        raise ValueError("DEEPSEEK_API_KEY is unset")
                    headers = {"Authorization": f"Bearer {key}"} if key else {}
                    if proxy is None:
                        mode = provider_mode or (env.get("EVAL_PROVIDER_MODE") or "").strip().lower()
                        directory = cache_dir or (env.get("EVAL_CACHE_DIR") or "").strip() or "cache"
                        proxy = Proxy(
                            provider=provider if provider is not None else _default_provider(mode, env),
                            cache=JsonCache(PROJECT_DIR / Path(directory).expanduser()), trace=TraceLogger(trace_path),
                            run_id=run_id, mocks=mocks if mocks is not None else load_mock_config(env, PROJECT_DIR),
                            max_response_bytes=max_response_bytes, truncate_publications=truncate_publications,
                        )
                    async with AsyncExitStack() as stack:
                        active_client = client if client is not None else await stack.enter_async_context(
                            httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(60.0, connect=10.0)),
                        )
                        reason, error_message = await converse(
                            active_client, f"{base_url}/chat/completions", headers, proxy, log_event,
                        )
            except TimeoutError:
                reason, error_message = "timeout", f"Agent exceeded {timeout_seconds:g} seconds"
            except httpx.TimeoutException as error:
                reason, error_message = "timeout", f"DeepSeek request timed out: {type(error).__name__}"
            except _AssistantError as error:
                reason, error_message = "assistant_error", str(error)
            except asyncio.CancelledError:
                reason, error_message = "process_error", "Agent cancelled by caller"
                raise
            except Exception as error:
                reason, error_message = "process_error", f"{type(error).__name__}: {error}"
            finally:
                try:
                    _add_raw_sizes(trace_path, trace_offset, summaries)
                except OSError as error:
                    reason, error_message = "process_error", f"{type(error).__name__}: {error}"
                duration_ms = round((loop.time() - started) * 1000)
                log_event(
                    "session_end", termination_reason=reason, stop_reason=stop_reason, error_message=error_message,
                    turn_count=turn_count, tool_call_count=tool_count, usage=_with_cost(totals, model),
                    duration_ms=duration_ms,
                )
    except (OSError, ValueError) as error:
        reason, error_message = "process_error", f"{type(error).__name__}: {error}"

    return {
        "run_id": run_id, "status": STATUS[reason], "termination_reason": reason, "stop_reason": stop_reason,
        "error_message": error_message, "final_answer": final_answer, "thinking_blocks": thinking_blocks,
        "tool_calls": summaries, "tool_call_count": tool_count, "turn_count": turn_count,
        "usage": _with_cost(totals, model),
        "duration_ms": duration_ms if duration_ms is not None else round((loop.time() - started) * 1000),
        "agent_events_path": str(events_path), "proxy_trace_path": str(trace_path),
    }
