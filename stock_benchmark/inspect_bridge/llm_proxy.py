"""Route OpenAI Chat Completions requests through the active Inspect model."""

import asyncio
import json
import socket
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from time import time
from typing import Any
from uuid import uuid4

import httpx
import uvicorn
from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    Model,
    ModelOutput,
    ModelUsage,
    get_model,
)
from inspect_ai.model._model import collect_model_events
from inspect_ai.tool import ToolCall, ToolChoice, ToolFunction, ToolInfo, ToolParams
from pydantic import model_serializer
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .deepseek_modelapi import _request_message


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _array(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array")
    return value


def _text_parts(content: Any) -> list[ContentText]:
    if isinstance(content, str):
        return [ContentText(text=content)]
    if content is None:
        return []
    parts = []
    for part in _array(content, "content"):
        if _object(part, "content block").get("type") != "text":
            raise ValueError("Only text content blocks are supported")
        parts.append(ContentText(text=part.get("text")))
    return parts


def _tool_call(value: Any) -> ToolCall:
    call = _object(value, "tool call")
    if call.get("type", "function") != "function":
        raise ValueError("Only function tool calls are supported")
    function = _object(call.get("function"), "tool call function")
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    return ToolCall(id=call.get("id"), function=function.get("name"),
                    arguments=_object(arguments, "tool call arguments"))


def _chat_message(value: Any) -> ChatMessage:
    message = _object(value, "message")
    role = message.get("role")
    content = message.get("content")
    if role == "user":
        return ChatMessageUser(content=content if isinstance(content, str) else _text_parts(content))
    if role in ("system", "developer", "tool"):
        text = content if isinstance(content, str) else "".join(part.text for part in _text_parts(content))
        if role == "tool":
            tool_call_id = message.get("tool_call_id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise ValueError("tool messages require a tool_call_id")
            return ChatMessageTool(content=text, tool_call_id=tool_call_id,
                                   function=message.get("name") or message.get("function"))
        return ChatMessageSystem(content=text)
    if role == "assistant":
        parts: list[ContentText | ContentReasoning] = []
        if (reasoning := message.get("reasoning_content")) is not None:
            parts.append(ContentReasoning(reasoning=reasoning))
        parts.extend(_text_parts(content))
        calls = message.get("tool_calls")
        return ChatMessageAssistant(content=parts, tool_calls=[
            _tool_call(call) for call in _array(calls, "tool_calls")
        ] if calls is not None else None)
    raise ValueError(f"Unsupported message role: {role!r}")


class _OpenAIToolParams(ToolParams):
    original: dict[str, Any]

    # Providers that dump parameters directly need the original JSON Schema.
    @model_serializer
    def _serialize(self) -> dict[str, Any]:
        return self.original


class _OpenAIToolInfo(ToolInfo):
    parameters: _OpenAIToolParams


def _inspect_schema(schema: Any) -> dict:
    """Project newer JSON Schema forms onto Inspect 0.3.294's typed fields."""
    if isinstance(schema, bool):
        return {}
    projected = dict(_object(schema, "JSON Schema"))
    for key in ("items", "additionalProperties"):
        child = projected.get(key)
        if isinstance(child, dict):
            projected[key] = _inspect_schema(child)
        elif key == "items" and isinstance(child, (bool, list)):
            projected.pop(key)
    if isinstance(properties := projected.get("properties"), dict):
        projected["properties"] = {name: _inspect_schema(child) for name, child in properties.items()}
    if isinstance(alternatives := projected.get("anyOf"), list):
        projected["anyOf"] = [_inspect_schema(child) for child in alternatives]
    return projected


def _tool_info(value: Any) -> ToolInfo:
    tool = _object(value, "tool")
    if tool.get("type") != "function":
        raise ValueError("Only function tool definitions are supported")
    function = _object(tool.get("function"), "tool function")
    schema = function.get("parameters")
    if schema is None:
        return ToolInfo(name=function.get("name"), description=function.get("description") or "")
    schema = _object(schema, "tool parameters")
    projection = ToolParams.model_validate(_inspect_schema(schema))
    # ModelEvent validates and serializes against base ToolInfo. Its options
    # are the extension point that survives an .eval round-trip losslessly.
    options = {"openai_parameters": schema} if projection.model_dump(exclude_none=True) != schema else None
    return _OpenAIToolInfo(
        name=function.get("name"), description=function.get("description") or "", options=options,
        parameters=_OpenAIToolParams(original=schema, **dict(projection)),
    )


def _tool_choice(choice: Any) -> ToolChoice:
    if choice is None or choice == "auto":
        return "auto"
    if choice == "none":
        return "none"
    if choice == "required":
        return "any"
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = _object(choice.get("function"), "tool_choice function").get("name")
        if isinstance(name, str) and name:
            return ToolFunction(name)
    raise ValueError(f"Invalid tool_choice: {choice!r}")


def _generate_config(payload: dict) -> GenerateConfig:
    extra_body = {key: payload[key] for key in ("response_format", "thinking") if key in payload}
    max_tokens = payload.get("max_completion_tokens")
    effort = payload.get("reasoning_effort")
    if effort is None and isinstance(thinking := payload.get("thinking"), dict) and thinking.get("type") == "disabled":
        effort = "none"
    return GenerateConfig(
        temperature=payload.get("temperature"), top_p=payload.get("top_p"),
        max_tokens=payload.get("max_tokens") if max_tokens is None else max_tokens,
        reasoning_effort=effort, reasoning_history="all", extra_body=extra_body or None,
    )


def _completion(output: ModelOutput, model_name: str) -> dict:
    if output.empty:
        message = {"role": "assistant", "content": None}
        stop_reason = "content_filter" if output.error else "unknown"
    else:
        message = _request_message(output.message)
        stop_reason = output.stop_reason
    message.setdefault("reasoning_content", None)
    finish_reason = {
        "max_tokens": "length", "model_length": "length", "content_filter": "content_filter",
        "tool_calls": "tool_calls", "stop": "stop",
    }.get(stop_reason, "tool_calls" if message.get("tool_calls") else "stop")
    usage = output.usage or ModelUsage()
    cached = usage.input_tokens_cache_read or 0
    return {
        "id": output.response_id or f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion", "created": int(time()), "model": output.model or model_name,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": usage.input_tokens + cached + (usage.input_tokens_cache_write or 0),
            "completion_tokens": usage.output_tokens, "total_tokens": usage.total_tokens,
            "prompt_cache_hit_tokens": cached,
            "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens or 0},
        },
    }


async def dispatch_chat_completions(
    payload: dict, *, model: Model | None = None, model_aliases: Mapping[str, str | Model] | None = None,
) -> dict:
    """Convert an OpenAI request, generate through Inspect, and encode the first choice."""
    payload = _object(payload, "request body")
    name = payload.get("model")
    if name is not None and not isinstance(name, str):
        raise ValueError("model must be a string")
    messages = [_chat_message(message) for message in _array(payload.get("messages"), "messages")]
    raw_tools = payload.get("tools")
    tools = [_tool_info(tool) for tool in _array(raw_tools, "tools")] if raw_tools is not None else []
    choice = _tool_choice(payload.get("tool_choice"))
    config = _generate_config(payload)
    target = model_aliases.get(name, model) if model_aliases is not None and name is not None else model
    if isinstance(target, str):
        target = get_model(target)
    elif target is None:
        target = get_model()

    # Inspect prunes disabled or unselected tools before calling its provider.
    # Preserve the full client schema list on the native events for this request.
    filters_tools = bool(tools) and (choice == "none" or isinstance(choice, ToolFunction))
    with collect_model_events() if filters_tools else nullcontext(()) as calls:
        try:
            output = await target.generate(input=messages, tools=tools, tool_choice=choice, config=config)
        finally:
            for call in calls:
                if call.model is target and len(call.event.tools) < len(tools):
                    call.event.tools = tools
                    transcript()._event_updated(call.event)

    return _completion(output, target.api.model_name)


def _error(message: str, status: int) -> dict:
    return {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}}


class InspectBridgeTransport(httpx.AsyncBaseTransport):
    """In-process transport for an agent's existing httpx client."""

    def __init__(
        self, *, model: Model | None = None, model_aliases: Mapping[str, str | Model] | None = None,
    ) -> None:
        self._model = model
        self._aliases = model_aliases

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return httpx.Response(404, json=_error("Unsupported bridge endpoint", 404))
        try:
            completion = await dispatch_chat_completions(
                json.loads(await request.aread()), model=self._model, model_aliases=self._aliases,
            )
            return httpx.Response(200, json=completion)
        except ValueError as exc:
            return httpx.Response(400, json=_error(str(exc), 400))
        except Exception as exc:
            return httpx.Response(500, json=_error(str(exc) or type(exc).__name__, 500))


def _completion_events(completion: dict, include_usage: bool) -> Iterator[str]:
    chunk = {key: completion[key] for key in ("id", "created", "model")}
    chunk["object"] = "chat.completion.chunk"
    if include_usage:
        chunk["usage"] = None
    choice, = completion["choices"]
    message = choice["message"]
    deltas = [{"role": "assistant"}]
    for key in ("reasoning_content", "content"):
        if message.get(key) is not None:
            deltas.append({key: message[key]})
    if calls := message.get("tool_calls"):
        deltas.append({"tool_calls": [{"index": index, **call} for index, call in enumerate(calls)]})
    for delta in deltas:
        yield "data: " + json.dumps({**chunk, "choices": [
            {"index": 0, "delta": delta, "finish_reason": None},
        ]}, ensure_ascii=False) + "\n\n"
    yield "data: " + json.dumps({**chunk, "choices": [
        {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]},
    ]}) + "\n\n"
    if include_usage:
        yield "data: " + json.dumps({**chunk, "choices": [], "usage": completion["usage"]}) + "\n\n"
    yield "data: [DONE]\n\n"


class _BridgeUvicornServer(uvicorn.Server):
    def capture_signals(self):
        # The enclosing Inspect process owns signal handling across samples.
        return nullcontext()


class LocalOpenAIBridgeServer:
    """Loopback Chat Completions endpoint for an external agent process."""

    def __init__(
        self, *, model: Model | None = None, model_aliases: Mapping[str, str | Model] | None = None,
    ) -> None:
        self._model = model
        self._aliases = model_aliases
        self._socket: socket.socket | None = None
        self._port: int | None = None
        self._task: asyncio.Task | None = None
        app = Starlette(routes=[
            Route("/health", self._health),
            Route("/chat/completions", self._chat, methods=["POST"]),
            Route("/v1/chat/completions", self._chat, methods=["POST"]),
        ])
        self._server = _BridgeUvicornServer(uvicorn.Config(
            app, host=self.host, port=0, log_config=None, access_log=False,
            lifespan="off", ws="none", timeout_graceful_shutdown=1,
        ))

    @property
    def host(self) -> str:
        return "127.0.0.1"

    @property
    def port(self) -> int:
        if self._port is None:
            raise RuntimeError("The bridge server has not started")
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def openai_base_url(self) -> str:
        return f"{self.url}/v1"

    async def _health(self, _request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def _chat(self, request: Request) -> Response:
        try:
            payload = _object(await request.json(), "request body")
            stream_options = payload.get("stream_options")
            include_usage = bool(stream_options and _object(stream_options, "stream_options").get("include_usage"))
            completion = await dispatch_chat_completions(payload, model=self._model, model_aliases=self._aliases)
            if payload.get("stream"):
                return StreamingResponse(_completion_events(completion, include_usage), media_type="text/event-stream")
            return JSONResponse(completion)
        except ValueError as exc:
            return JSONResponse(_error(str(exc), 400), status_code=400)
        except Exception as exc:
            return JSONResponse(_error(str(exc) or type(exc).__name__, 500), status_code=500)

    async def __aenter__(self) -> "LocalOpenAIBridgeServer":
        if self._socket is not None:
            raise RuntimeError("The bridge server is already running")
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._socket.bind((self.host, 0))
            self._socket.listen(socket.SOMAXCONN)
            self._port = self._socket.getsockname()[1]
            self._server.started = self._server.should_exit = False
            self._task = asyncio.create_task(self._server.serve(sockets=[self._socket]))
            while not self._server.started:
                if self._task.done():
                    await self._task
                    raise RuntimeError("The bridge server exited before startup")
                await asyncio.sleep(0.01)
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        self._server.should_exit = True
        try:
            if self._task is not None:
                await self._task
        finally:
            self._task = None
            if self._socket is not None:
                self._socket.close()
                self._socket = None
