import asyncio
import errno
import json
import shlex
import socket
import sys
from collections import Counter
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.log import ModelEvent, SpanBeginEvent, read_eval_log
from inspect_ai.model import (
    CachePolicy,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelOutput,
    ModelUsage,
    ResponseSchema,
    get_model,
    get_model_info,
)
from inspect_ai.solver import solver
from inspect_ai.tool import ToolCall, ToolFunction, ToolInfo

from eval_judge import RunBundle, llm_judge, run_llm_judge
import python_agent
from proxy_mcp.schemas import TOOL_DESCRIPTIONS
from inspect_bridge import (
    InspectBridgeTransport, LocalOpenAIBridgeServer, deepseek_modelapi, dispatch_chat_completions, llm_proxy,
)
from inspect_eval import _resolve_inspect_grader, stock_benchmark, stock_external_eval, stock_replay

MODEL = "deepseek/deepseek-flash"
USAGE = {
    "prompt_tokens": 20, "completion_tokens": 5, "prompt_cache_hit_tokens": 8, "total_tokens": 25,
    "completion_tokens_details": {"reasoning_tokens": 3},
}
COST = (12 * 300 + 5 * 1200 + 8 * 6) / 1e9


@pytest.fixture(autouse=True)
def offline_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(deepseek_modelapi, "PROJECT_DIR", tmp_path)
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "INSPECT_EVAL_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "inspect-data"))
    monkeypatch.setenv("INSPECT_CACHE_DIR", str(tmp_path / "inspect-cache"))


def _response(message, *, usage=USAGE, finish_reason="stop"):
    return {"model": "deepseek-flash", "id": "completion-id", "usage": usage, "choices": [
        {"message": {"role": "assistant", **message}, "finish_reason": finish_reason},
    ]}


def test_registered_model_preserves_tool_calls_and_reasoning_in_chat_history():
    class ClosingTransport(httpx.MockTransport):
        closed = False

        async def aclose(self):
            self.closed = True

    tool = ToolInfo(name="lookup", description="Find a stock", parameters={
        "properties": {"symbol": {"type": "string", "description": "Ticker"}}, "required": ["symbol"],
    }, options={"local": True})
    tool_call = {
        "id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": '{"symbol": "贵州茅台"}'},
    }
    requests = []

    def handle(request):
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(200, json=_response({
                "content": None, "reasoning_content": "先查价格。\n", "tool_calls": [tool_call],
            }, finish_reason="tool_calls"))
        return httpx.Response(200, json=_response({
            "content": '{"price":100}', "reasoning_content": "检查结果。",
        }, usage={"prompt_tokens": 10, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}))

    transport = ClosingTransport(handle)

    async def exercise():
        async with get_model(MODEL, transport=transport) as model:
            assert type(model.api).__module__ == deepseek_modelapi.__name__
            history = [ChatMessageSystem(content="Use stock data."), ChatMessageUser(content="What is the price?")]
            first = await model.generate(history, tools=[tool], tool_choice=ToolFunction("lookup"), config=GenerateConfig(
                reasoning_effort="none", temperature=0, max_tokens=100, top_p=0.9,
            ))
            assert first.stop_reason == "tool_calls"
            assert first.usage.model_copy(update={"total_cost": None}) == ModelUsage(
                input_tokens=12, output_tokens=5, total_tokens=25, input_tokens_cache_read=8, reasoning_tokens=3,
            )
            assert first.usage.total_cost == pytest.approx(COST)
            assert first.message.content == [ContentReasoning(reasoning="先查价格。\n")]
            call, = first.message.tool_calls
            assert (call.id, call.function, call.arguments) == ("call-1", "lookup", {"symbol": "贵州茅台"})
            history.extend([
                first.message, ChatMessageTool(content=[ContentText(text="100")], tool_call_id=call.id, function="lookup"),
            ])
            second = await model.generate(history, tools=[tool], tool_choice="auto", config=GenerateConfig(
                reasoning_effort="high", response_schema=ResponseSchema(name="price", json_schema={"type": "object"}),
            ))
            assert second.completion == '{"price":100}'
            assert second.message.content == [ContentReasoning(reasoning="检查结果。"), ContentText(text='{"price":100}')]
            assert second.usage.input_tokens == 6 and second.usage.input_tokens_cache_read == 4
            assert second.usage.total_tokens == 13 and second.usage.reasoning_tokens is None

    asyncio.run(exercise())
    assert transport.closed
    first_request, second_request = requests
    assert first_request == {
        "model": "deepseek-flash", "stream": False, "temperature": 0, "max_tokens": 100, "top_p": 0.9,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "system", "content": "Use stock data."}, {"role": "user", "content": "What is the price?"}],
        "tools": [{"type": "function", "function": {
            "name": "lookup", "description": "Find a stock", "parameters": {
                "type": "object", "properties": {"symbol": {"type": "string", "description": "Ticker"}},
                "required": ["symbol"], "additionalProperties": False,
            },
        }}],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }
    assert second_request["messages"] == [*first_request["messages"], {
        "role": "assistant", "content": None, "reasoning_content": "先查价格。\n", "tool_calls": [tool_call],
    }, {"role": "tool", "content": "100", "tool_call_id": "call-1"}]
    assert second_request["thinking"] == {"type": "enabled"}
    assert second_request["response_format"] == {"type": "json_object"}
    cost = get_model_info("deepseek/deepseek-v4-pro").cost
    assert (cost.input, cost.output, cost.input_cache_read) == (1.32, 3.96, 0.044)


@pytest.mark.parametrize("source", ["explicit", "environment", "dotenv"])
def test_credentials_and_model_call(tmp_path, monkeypatch, source):
    (tmp_path / ".env").write_text("DEEPSEEK_BASE_URL=https://dotenv.test/v1\nDEEPSEEK_API_KEY=dotenv-key\n")
    if source != "dotenv":
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://environment.test/v1")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-key")
    args = {"api_key": "explicit-key", "base_url": "https://explicit.test/v1/"} if source == "explicit" else {}
    payload = _response({"content": "partial"}, finish_reason="length")
    requests = []

    def handle(request):
        assert str(request.url) == f"https://{source}.test/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {source}-key"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=payload)

    async def exercise():
        async with get_model(MODEL, transport=httpx.MockTransport(handle), memoize=False, **args) as model:
            output, call = await model.api.generate([ChatMessageUser(content="JSON")], [], "none", GenerateConfig(
                reasoning_effort="high", extra_body={"thinking": {"type": "disabled"}, "response_format": {"type": "json_object"}},
            ))
        assert output.stop_reason == "max_tokens" and output.response_id == "completion-id"
        assert call.request == requests[0] and call.response == payload and call.time >= 0
        assert call.request["thinking"] == {"type": "disabled"}
        assert call.request["response_format"] == {"type": "json_object"}

    asyncio.run(exercise())


def _verdicts(payload):
    return {
        "track_a": [{"id": item["item_id"], "status": "PASS"} for item in payload.get("mandatory_items", [])],
        "track_b": [{"id": item["id"], "verdict": "OK"} for item in payload.get("numeric_sentences", [])],
        "followup_checks": [{"call_idx": item["call_idx"], "verdict": "USED"}
                            for item in payload.get("pending_followup_checks", [])],
        "self_contradictions": [],
    }


def _judge_inputs():
    bundle = RunBundle(symbol="600519.SH", as_of="2026-11-29", report_text="收盘价100元。营收20亿元。")
    return bundle, {"mandatory_items": [{"item_id": "price"}, {"item_id": "revenue"}]}, [
        {"id": "[S1]", "text": "收盘价100元。"}, {"id": "[S2]", "text": "营收20亿元。"},
    ], {"passed": True}, []


def test_completion_fn_keeps_sharding_validation_targeted_retry_and_usage(monkeypatch):
    def unused(*args, **kwargs):
        pytest.fail("The callback path must use neither dotenv nor an HTTP client")

    monkeypatch.setattr(llm_judge, "dotenv_values", unused)
    monkeypatch.setattr(llm_judge.httpx, "AsyncClient", unused)
    monkeypatch.setattr(llm_judge, "RETRY_DELAY_SECONDS", 0)
    requests = Counter()
    events = []

    async def complete(messages, options):
        assert [message["role"] for message in messages] == ["system", "user"]
        assert {key: options[key] for key in ("model", "thinking", "response_format", "timeout")} == {
            "model": "deepseek-flash", "thinking": "high", "response_format": {"type": "json_object"}, "timeout": 7.5,
        }
        payload = json.loads(messages[1]["content"])
        shard = payload.get("shard_id", "contradictions")
        requests[shard] += 1
        attempt = requests[shard]
        verdicts = _verdicts(payload)
        content, reason = json.dumps(verdicts), "stop"
        if shard == "market":
            if attempt == 1:
                reason = "length"
            elif attempt == 2:
                content = "{"
            elif attempt == 3:
                content = json.dumps({**verdicts, "track_b": []})
            else:
                assert payload["retry_missing_verdicts"] is True
                assert [row["id"] for row in payload["numeric_sentences"]] == ["[S1]"]
                assert not payload.get("mandatory_items")
        return {"content": content, "finish_reason": reason, "usage": USAGE, "cost_usd": COST, "model": "grader-model"}

    result = asyncio.run(run_llm_judge(
        *_judge_inputs(), completion_fn=complete, thinking="high", timeout=7.5, on_shard_event=events.append,
    ))
    assert requests == {"market": 4, "financials": 1, "publications": 1, "contradictions": 1}
    assert result["model"] == "grader-model"
    assert result["parsed"]["track_b"] == [{"id": "[S1]", "verdict": "OK"}, {"id": "[S2]", "verdict": "OK"}]
    market = result["shards"][0]
    assert (market["attempts"], market["error_count"], market["missing_retried"]) == (4, 2, True)
    assert result["usage"] == {
        "prompt_tokens": 140, "completion_tokens": 35, "prompt_cache_hit_tokens": 56, "total_tokens": 175,
        "completion_tokens_details": {"reasoning_tokens": 21},
    }
    assert result["cost_usd"] == pytest.approx(7 * COST)
    assert {event["event"] for event in events} == {"start", "finish"}
    assert {event["shard_id"] for event in events} == set(requests)


def test_completion_fn_timeout_cancels_shards():
    cancelled = []

    async def complete(messages, options):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(json.loads(messages[1]["content"]).get("shard_id", "contradictions"))

    with pytest.raises(TimeoutError):
        asyncio.run(run_llm_judge(*_judge_inputs(), completion_fn=complete, timeout=0.1))
    assert set(cancelled) == {"market", "financials", "publications", "contradictions"}


def _replay_eval(tmp_path, grader, *, cache=False, epochs=1, active_model="none/none"):
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({
        "run_id": "saved-run", "symbol": "600519.SH", "as_of": "2026-11-29", "status": "completed",
        "final_answer": "收盘价100元。",
    }) + "\n")
    task = stock_replay(results, judge_cache=cache)
    roles = {"grader": grader} if grader is not None else None
    log, = eval(task, model=active_model, model_roles=roles, log_dir=str(tmp_path / "logs"),
                display="none", epochs=epochs, max_samples=1)
    assert log.status == "success", log.error
    return read_eval_log(log.location)


@pytest.mark.parametrize("use_role", [True, False])
def test_replay_records_native_grader_calls_in_each_shard(tmp_path, use_role):
    requests = []

    def handle(request):
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"} and body["thinking"] == {"type": "enabled"}
        payload = json.loads(body["messages"][1]["content"])
        requests.append(payload.get("shard_id", "contradictions"))
        return httpx.Response(200, json=_response({"content": json.dumps(_verdicts(payload))}))

    grader = get_model(MODEL, transport=httpx.MockTransport(handle), memoize=False)
    log = _replay_eval(tmp_path, grader if use_role else "none/none", active_model="none/none" if use_role else grader)
    asyncio.run(grader.api.aclose())
    sample, = log.samples
    score = sample.scores["stock_benchmark_scorer"]
    assert score.value["total_score"] is not None, score.explanation
    assert score.metadata["judge_cost_usd"] == pytest.approx(len(requests) * COST)
    shards = {event.id: event.name for event in sample.events
              if isinstance(event, SpanBeginEvent) and event.name.startswith("shard:")}
    model_events = [event for event in sample.events if isinstance(event, ModelEvent)]
    assert {event.span_id for event in model_events} == set(shards)
    assert {shards[event.span_id] for event in model_events} == {f"shard:{shard}" for shard in requests}
    assert all(event.model == MODEL and event.call is not None for event in model_events)
    assert all(event.output.usage.total_tokens == 25 for event in model_events)
    assert log.stats.model_usage[MODEL].total_tokens == 25 * len(requests)
    assert log.stats.model_usage[MODEL].total_cost == pytest.approx(len(requests) * COST)


def test_replay_cache_policy_reuses_identical_grader_calls(tmp_path):
    requests = Counter()

    def handle(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        requests[payload.get("shard_id", "contradictions")] += 1
        return httpx.Response(200, json=_response({"content": json.dumps(_verdicts(payload))}))

    grader = get_model(MODEL, transport=httpx.MockTransport(handle), memoize=False)
    log = _replay_eval(tmp_path, grader, cache=CachePolicy(per_epoch=False), epochs=2)
    asyncio.run(grader.api.aclose())
    model_events = [event for sample in log.samples for event in sample.events if isinstance(event, ModelEvent)]
    assert len(log.samples) == 2
    assert requests and set(requests.values()) == {1}
    assert Counter(event.cache for event in model_events) == {"write": len(requests), "read": len(requests)}
    assert log.stats.model_usage[MODEL].total_tokens == 25 * len(requests)


def test_truncated_inspect_output_retries_with_cache_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_judge, "RETRY_DELAY_SECONDS", 0)
    requests = Counter()

    def handle(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        shard = payload.get("shard_id", "contradictions")
        requests[shard] += 1
        reason = "length" if shard == "market" and requests[shard] == 1 else "stop"
        return httpx.Response(200, json=_response({"content": json.dumps(_verdicts(payload))}, finish_reason=reason))

    grader = get_model(MODEL, transport=httpx.MockTransport(handle), memoize=False)
    log = _replay_eval(tmp_path, grader, cache=True)
    asyncio.run(grader.api.aclose())
    sample, = log.samples
    score = sample.scores["stock_benchmark_scorer"]
    market, = [shard for shard in score.metadata["judge_shards"] if shard["shard_id"] == "market"]
    assert (market["attempts"], market["error_count"]) == (2, 1)
    assert requests["market"] == 2


def test_grader_resolution_without_active_model():
    assert _resolve_inspect_grader() is None
    assert _resolve_inspect_grader(False) is None


CUSTOM_TOOL_NAME = "query_custom_price"
CUSTOM_SCHEMA = {
    "type": "object",
    "title": "CustomPriceQuery",
    "properties": {
        "filters": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "symbol": {"$ref": "#/$defs/ticker"},
                    "adjust": {"anyOf": [{"enum": ["qfq", "hfq"]}, {"type": "null"}], "default": None},
                    "extra": {"type": "array", "items": False},
                },
                "required": ["symbol"],
                "additionalProperties": False,
            },
        },
        "metadata": {"type": "object", "additionalProperties": {"type": ["number", "null"]}},
    },
    "$defs": {"ticker": {"oneOf": [{"const": "600519.SH"}, {"pattern": "^[0-9]+[.]SH$"}]}},
    "required": ["filters"],
    "additionalProperties": False,
}
CUSTOM_TOOL = {"type": "function", "function": {
    "name": CUSTOM_TOOL_NAME, "description": "Look up a custom stock price", "parameters": CUSTOM_SCHEMA,
}}
CUSTOM_CALL = {
    "id": "price-call", "type": "function",
    "function": {"name": CUSTOM_TOOL_NAME, "arguments": '{"filters":[{"symbol":"600519.SH"}]}'},
}
CASE = {"case_id": "bridge-case", "symbol": "600519.SH", "as_of": "2026-11-29"}
CHAT = [{"role": "user", "content": "Look up the price."}]


def _capture_model(*, error=None):
    output = ModelOutput.from_message(ChatMessageAssistant(
        model="provider-model", content=[ContentReasoning(reasoning="Check the price."), ContentText(text="Looking up")],
        tool_calls=[ToolCall(
            id=CUSTOM_CALL["id"], function=CUSTOM_TOOL_NAME, arguments={"filters": [{"symbol": "600519.SH"}]},
        )],
    ), stop_reason="tool_calls")
    output.response_id = "chatcmpl-unit"
    output.usage = ModelUsage(
        input_tokens=12, output_tokens=5, total_tokens=27, input_tokens_cache_read=8,
        input_tokens_cache_write=2, reasoning_tokens=3,
    )
    return SimpleNamespace(api=SimpleNamespace(model_name="capture"), generate=AsyncMock(
        return_value=output, side_effect=error,
    ))


def _logged_schema(tool):
    return (tool.options or {}).get("openai_parameters", tool.parameters.model_dump(mode="json", exclude_none=True))


@pytest.mark.parametrize(("tool_choice", "expected_choice"), [
    (None, "auto"), ("auto", "auto"), ("none", "none"), ("required", "any"),
    ({"type": "function", "function": {"name": CUSTOM_TOOL_NAME}}, ToolFunction(CUSTOM_TOOL_NAME)),
])
def test_dispatch_translates_messages_tools_config_and_usage(tool_choice, expected_choice):
    model = _capture_model()
    payload = {
        "model": "client-model", "tool_choice": tool_choice, "tools": [CUSTOM_TOOL],
        "messages": [
            {"role": "system", "content": "System prompt"},
            {"role": "developer", "content": "Developer prompt"},
            *CHAT,
            {"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]},
            {"role": "assistant", "content": "I will check.", "reasoning_content": "Earlier reasoning",
             "tool_calls": [CUSTOM_CALL]},
            {"role": "tool", "tool_call_id": "price-call", "name": CUSTOM_TOOL_NAME,
             "content": [{"type": "text", "text": '{"price":100}'}]},
        ],
        "temperature": 0, "top_p": 0.75, "max_tokens": 130, "max_completion_tokens": 100,
        "response_format": {"type": "json_object"}, "thinking": {"type": "enabled"}, "reasoning_effort": "high",
    }

    completion = asyncio.run(dispatch_chat_completions(payload, model=model))
    model.generate.assert_awaited_once()
    call = model.generate.call_args.kwargs
    system, developer, simple, blocks, assistant, tool_reply = call["input"]
    assert isinstance(system, ChatMessageSystem) and system.content == "System prompt"
    assert isinstance(developer, ChatMessageSystem) and developer.content == "Developer prompt"
    assert isinstance(simple, ChatMessageUser) and simple.content == CHAT[0]["content"]
    assert isinstance(blocks, ChatMessageUser) and blocks.content == [ContentText(text="first"), ContentText(text="second")]
    assert isinstance(assistant, ChatMessageAssistant) and assistant.content == [
        ContentReasoning(reasoning="Earlier reasoning"), ContentText(text="I will check."),
    ]
    tool_call, = assistant.tool_calls
    assert tool_call.id == "price-call" and tool_call.function == CUSTOM_TOOL_NAME
    assert tool_call.arguments == {"filters": [{"symbol": "600519.SH"}]}
    assert isinstance(tool_reply, ChatMessageTool)
    assert (tool_reply.tool_call_id, tool_reply.function, tool_reply.text) == (
        "price-call", CUSTOM_TOOL_NAME, '{"price":100}',
    )

    tool, = call["tools"]
    assert isinstance(tool, ToolInfo) and tool.name == CUSTOM_TOOL_NAME
    assert tool.model_dump(mode="json", exclude_none=True, exclude={"options"}) == CUSTOM_TOOL["function"]
    assert tool.parameters.model_dump(mode="json", exclude_none=True) == CUSTOM_SCHEMA
    assert tool.parameters.required == ["filters"] and tool.parameters.additionalProperties is False
    nested = tool.parameters.properties["filters"].items
    assert nested.required == ["symbol"] and nested.additionalProperties is False
    assert call["tool_choice"] == expected_choice
    assert call["config"] == GenerateConfig(
        temperature=0, top_p=0.75, max_tokens=100,
        reasoning_effort="high", reasoning_history="all",
        extra_body={"response_format": {"type": "json_object"}, "thinking": {"type": "enabled"}},
    )

    assert completion["id"] == "chatcmpl-unit" and completion["object"] == "chat.completion"
    assert isinstance(completion["created"], int) and completion["model"] == "provider-model"
    parsed = python_agent._Completion.model_validate_json(json.dumps(completion))
    choice, = parsed.choices
    assert choice.finish_reason == "tool_calls" and choice.message.content == "Looking up"
    assert choice.message.reasoning_content == "Check the price."
    assert json.loads(choice.message.tool_calls[0].function.arguments) == tool_call.arguments
    assert parsed.usage == {**USAGE, "prompt_tokens": 22, "total_tokens": 27}


@pytest.mark.parametrize(("stop_reason", "finish_reason"), [
    ("stop", "stop"), ("max_tokens", "length"), ("model_length", "length"),
    ("content_filter", "content_filter"), ("unknown", "stop"),
])
def test_dispatch_maps_finish_reason_and_optional_fields(stop_reason, finish_reason):
    model = _capture_model()
    model.generate.return_value = ModelOutput.from_content("", "", stop_reason)
    payload = {"messages": CHAT, "max_tokens": 80, "thinking": {"type": "disabled"}}
    completion = asyncio.run(dispatch_chat_completions(payload, model=model))

    assert completion["id"].startswith("chatcmpl-") and completion["model"] == "capture"
    choice, = completion["choices"]
    assert choice["finish_reason"] == finish_reason
    assert choice["message"] == {"role": "assistant", "content": "", "reasoning_content": None}
    assert completion["usage"] == {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "prompt_cache_hit_tokens": 0,
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    config = model.generate.call_args.kwargs["config"]
    assert config.max_tokens == 80 and config.reasoning_effort == "none"


def test_dispatch_prefers_aliases_over_explicit_and_active_models(monkeypatch):
    explicit = _capture_model()
    object_alias = _capture_model()
    string_alias = _capture_model()
    active = _capture_model()
    resolved = []

    def resolve(name=None):
        resolved.append(name)
        return active if name is None else string_alias

    monkeypatch.setattr(llm_proxy, "get_model", resolve)
    aliases = {"object": object_alias, "string": "deepseek/other"}

    async def exercise():
        for name in ("object", "string", "unmapped"):
            await dispatch_chat_completions({"model": name, "messages": CHAT}, model=explicit, model_aliases=aliases)
        await dispatch_chat_completions({"model": "unmapped", "messages": CHAT}, model_aliases=aliases)

    asyncio.run(exercise())
    assert resolved == ["deepseek/other", None]
    for model in (explicit, object_alias, string_alias, active):
        model.generate.assert_awaited_once()


def test_in_process_bridge_returns_openai_errors():
    model = _capture_model(error=RuntimeError("Provider failed"))

    async def exercise():
        async with httpx.AsyncClient(transport=InspectBridgeTransport(model=model), base_url="http://bridge.test") as client:
            invalid_json = await client.post("/v1/chat/completions", content=b"{")
            invalid_request = await client.post("/custom/chat/completions", json={"messages": [{"role": "alien"}]})
            backend_error = await client.post("/chat/completions", json={"messages": CHAT})
            wrong_endpoint = await client.get("/chat/completions")
        assert invalid_json.status_code == invalid_request.status_code == 400
        assert invalid_json.json()["error"]["type"] == "invalid_request_error"
        assert "Unsupported message role" in invalid_request.json()["error"]["message"]
        assert backend_error.status_code == 500
        assert backend_error.json()["error"] == {"message": "Provider failed", "type": "server_error"}
        assert wrong_endpoint.status_code == 404

    asyncio.run(exercise())
    model.generate.assert_awaited_once()


def _cases_file(tmp_path):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([CASE]), encoding="utf-8")
    return cases


@pytest.mark.parametrize(("no_llm", "requested_model"), [(True, None), (False, "deepseek-flash")])
def test_benchmark_bridges_real_python_agent_and_records_all_mcp_tool_schemas(
    tmp_path, monkeypatch, no_llm, requested_model,
):
    monkeypatch.setattr(python_agent, "PROJECT_DIR", tmp_path)
    monkeypatch.setenv("EVAL_CACHE_DIR", str(tmp_path / "stub-cache"))
    sent_tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in python_agent._tools()}
    assert len(sent_tools) == len(TOOL_DESCRIPTIONS) and "mcp__stock_eval_proxy__get_prices" in sent_tools
    agent_model = "deepseek/deepseek-v4-pro"
    requests = []
    report = "行情和新闻数据均不可用，无法核实收盘价。"

    def agent_response(request):
        body = json.loads(request.content)
        requests.append(body)
        turn = len(requests)
        assert body["model"] == "deepseek-v4-pro"
        assert body["thinking"] == {"type": "enabled"}
        assert {tool["function"]["name"]: tool["function"]["parameters"] for tool in body["tools"]} == sent_tools
        if turn > 1:
            history = body["messages"]
            assert history[-2]["reasoning_content"] == f"Tool reasoning {turn - 1}"
            assert history[-1]["tool_call_id"] == f"mcp-call-{turn - 1}"
            assert "unavailable" in history[-1]["content"]
        if turn <= 2:
            tool_name = "get_prices" if turn == 1 else "get_news"
            message = {"content": None, "reasoning_content": f"Tool reasoning {turn}", "tool_calls": [{
                "id": f"mcp-call-{turn}", "type": "function", "function": {
                    "name": f"mcp__stock_eval_proxy__{tool_name}",
                    "arguments": json.dumps({key: CASE[key] for key in ("symbol", "as_of")}),
                },
            }]}
            response = _response(message, finish_reason="tool_calls")
        else:
            assert turn == 3
            response = _response({"content": report, "reasoning_content": "No reliable records."})
        return httpx.Response(200, json={**response, "model": "deepseek-v4-pro"})

    def grader_response(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        return httpx.Response(200, json=_response({"content": json.dumps(_verdicts(payload))}))

    model = get_model(agent_model, transport=httpx.MockTransport(agent_response), memoize=False)
    grader = None if no_llm else get_model(MODEL, transport=httpx.MockTransport(grader_response), memoize=False)
    task = stock_benchmark(
        _cases_file(tmp_path), output_dir=tmp_path / "results", provider_mode="stub", no_llm=no_llm,
        agent_thinking="high", **({"agent_model": requested_model} if requested_model is not None else {}),
    )
    log, = eval(task, model=model, model_roles={"grader": grader} if grader else None,
                log_dir=str(tmp_path / "logs"), display="none")
    asyncio.run(model.api.aclose())
    if grader is not None:
        asyncio.run(grader.api.aclose())
    assert log.status == "success", log.error
    log = read_eval_log(log.location)
    sample, = log.samples
    result = sample.store["run_result"]
    assert result["status"] == "completed", result["error_message"]
    assert result["turn_count"] == 3 and result["tool_call_count"] == 2
    assert result["model"] == sample.output.model == agent_model and sample.output.completion == report
    assert json.loads((tmp_path / "results" / "results.jsonl").read_text(encoding="utf-8"))["model"] == agent_model
    with Path(result["agent_events_path"]).open(encoding="utf-8") as stream:
        assert json.loads(stream.readline())["model"] == (requested_model or "deepseek-v4-pro")

    events = [event for event in sample.events if isinstance(event, ModelEvent) and event.model == agent_model]
    assert len(events) == 3
    assert all({tool.name: _logged_schema(tool) for tool in event.tools} == sent_tools for event in events)
    assert events[0].output.message.content == [ContentReasoning(reasoning="Tool reasoning 1")]
    assert isinstance(events[-1].input[-1], ChatMessageTool)
    assert events[-1].output.completion == report and log.stats.model_usage[agent_model].total_tokens == 75
    graders = [event for event in sample.events if isinstance(event, ModelEvent) and event.role == "grader"]
    if grader is not None:
        assert graders and log.stats.model_usage[MODEL].total_tokens == 25 * len(graders)
    else:
        assert not graders


def test_bridge_starlette_routes_and_sse_without_network():
    model = _capture_model()
    bridge = LocalOpenAIBridgeServer(model=model)

    async def exercise():
        transport = httpx.ASGITransport(app=bridge._server.config.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://bridge.test") as client:
            assert (await client.get("/health")).json() == {"status": "ok"}
            payload = {"messages": CHAT, "tools": [CUSTOM_TOOL]}
            reply = await client.post("/chat/completions", json=payload)
            assert reply.status_code == 200 and reply.json()["choices"][0]["finish_reason"] == "tool_calls"
            bad = await client.post("/v1/chat/completions", content=b'{"messages": ')
            assert bad.status_code == 400 and bad.json()["error"]["type"] == "invalid_request_error"
            for include_usage in (True, False):
                stream = await client.post("/v1/chat/completions", json={
                    **payload, "stream": True, "stream_options": {"include_usage": include_usage},
                })
                assert stream.status_code == 200 and stream.headers["content-type"].startswith("text/event-stream")
                events = stream.text.splitlines()[::2]
                assert events.pop() == "data: [DONE]"
                chunks = [json.loads(event.removeprefix("data: ")) for event in events]
                assert all(chunk["object"] == "chat.completion.chunk" and chunk["id"] == "chatcmpl-unit"
                           for chunk in chunks)
                if include_usage:
                    usage = chunks.pop()
                    assert usage["choices"] == [] and usage["usage"] == reply.json()["usage"]
                else:
                    assert all("usage" not in chunk for chunk in chunks)
                choices = [chunk["choices"][0] for chunk in chunks]
                assert choices[0]["delta"] == {"role": "assistant"}
                assert choices[1]["delta"] == {"reasoning_content": "Check the price."}
                assert choices[2]["delta"] == {"content": "Looking up"}
                assert choices[3]["delta"]["tool_calls"][0]["index"] == 0
                assert choices[3]["delta"]["tool_calls"][0]["id"] == "price-call"
                assert choices[-1] == {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
            model.generate.side_effect = RuntimeError("backend error")
            failed = await client.post("/v1/chat/completions", json={**payload, "stream": True})
            assert failed.status_code == 500 and failed.json()["error"]["type"] == "server_error"

    asyncio.run(exercise())


def test_bridge_logs_original_tool_schemas_when_inspect_filters_tools(tmp_path):
    secondary = {"type": "function", "function": {
        "name": "secondary", "description": "Secondary lookup", "parameters": {
            "type": "object", "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"], "additionalProperties": True,
        },
    }}
    replies = []

    def handle(request):
        replies.append(json.loads(request.content))
        return httpx.Response(200, json=_response({"content": "report"}))

    @solver
    def bridge_requests():
        async def solve(state, generate):
            bridge = LocalOpenAIBridgeServer(model=get_model())
            transport = httpx.ASGITransport(app=bridge._server.config.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://bridge.test") as client:
                for tool_choice in ("none", {"type": "function", "function": {"name": CUSTOM_TOOL_NAME}}):
                    reply = await client.post("/v1/chat/completions", json={
                        "messages": CHAT, "tools": [CUSTOM_TOOL, secondary], "tool_choice": tool_choice,
                    })
                    assert reply.status_code == 200, reply.text
            return state

        return solve

    model = get_model(MODEL, transport=httpx.MockTransport(handle), memoize=False)
    task = Task(dataset=[Sample(input="Check the tool log.")], solver=bridge_requests())
    log, = eval(task, model=model, log_dir=str(tmp_path / "logs"), display="none")
    asyncio.run(model.api.aclose())
    assert log.status == "success", log.error
    sample, = read_eval_log(log.location).samples
    events = [event for event in sample.events if isinstance(event, ModelEvent)]
    assert len(events) == 2
    expected_tools = {
        tool["function"]["name"]: tool["function"]["parameters"] for tool in (CUSTOM_TOOL, secondary)
    }
    assert all({tool.name: _logged_schema(tool) for tool in event.tools} == expected_tools for event in events)
    assert "tools" not in replies[0] and replies[1]["tools"] == [CUSTOM_TOOL]


@pytest.fixture
def loopback_tcp():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
        except OSError as error:
            if error.errno in (errno.EPERM, errno.EACCES):
                pytest.skip(f"Loopback TCP binding is prohibited by this environment ({error})")
            raise


def test_external_eval_records_independent_subprocess_tool_schema_and_reports(tmp_path, monkeypatch, loopback_tcp):
    schema_path = tmp_path / "tool-schema.json"
    schema_path.write_text(json.dumps(CUSTOM_TOOL), encoding="utf-8")
    script = tmp_path / "external agent.py"
    script.write_text(dedent("""\
        import json
        import os
        import sys
        from pathlib import Path
        from urllib.request import Request, ProxyHandler, build_opener

        base_url = os.environ["OPENAI_BASE_URL"]
        bridge_url = os.environ["DEEPSEEK_BASE_URL"]
        expected = [os.environ["STOCK_" + key] for key in ("SYMBOL", "AS_OF", "CASE_ID", "PROMPT", "REPORT_PATH")]
        assert sys.argv[1:] == [*expected, base_url, bridge_url, "literal={json}"]
        assert base_url == bridge_url + "/v1"
        assert os.environ["OPENAI_API_KEY"] == os.environ["DEEPSEEK_API_KEY"] == "inspect-bridge"
        assert os.environ["CUSTOM_AGENT_ENV"] == "custom" and os.environ["PARENT_AGENT_ENV"] == "inherited"
        tool = json.loads(Path("tool-schema.json").read_text())
        opener = build_opener(ProxyHandler({}))
        assert json.load(opener.open(bridge_url + "/health", timeout=10)) == {"status": "ok"}
        payload = {"model": "external-alias", "messages": [{"role": "user", "content": expected[3]}], "tools": [tool]}

        def post(url):
            return opener.open(Request(url, data=json.dumps(payload).encode(),
                                       headers={"Content-Type": "application/json"}), timeout=10)

        with post(base_url + "/chat/completions") as response:
            completion = json.load(response)
        choice, = completion["choices"]
        assert choice["finish_reason"] == "tool_calls" and choice["message"]["reasoning_content"] == "Need custom prices."
        assert completion["usage"]["prompt_cache_hit_tokens"] == 8
        assistant = choice["message"]
        call, = assistant["tool_calls"]
        assert call["function"]["name"] == tool["function"]["name"]
        assert json.loads(call["function"]["arguments"]) == {"filters": [{"symbol": expected[0]}]}
        payload["messages"] += [assistant, {"role": "tool", "tool_call_id": call["id"], "content": '{"price":100}'}]
        payload.update(stream=True, stream_options={"include_usage": True})
        with post(bridge_url + "/chat/completions") as response:
            assert response.headers.get_content_type() == "text/event-stream"
            events = [line.decode().strip()[6:] for line in response if line.startswith(b"data: ")]
        assert events.pop() == "[DONE]"
        chunks = [json.loads(event) for event in events]
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3
        choices = [chunk["choices"][0] for chunk in chunks[:-1]]
        assert choices[0]["delta"]["role"] == "assistant" and choices[-1]["finish_reason"] == "stop"
        assert any(choice["delta"].get("reasoning_content") == "Price verified." for choice in choices)
        report = "".join(choice["delta"].get("content", "") for choice in choices)
        assert report == "自定义行情显示收盘价100元。"
        Path(os.environ["STOCK_REPORT_PATH"]).write_text(report, encoding="utf-8")
        print("Report file takes precedence over stdout.")
        print("external diagnostics", file=sys.stderr)
    """), encoding="utf-8")
    monkeypatch.setenv("PARENT_AGENT_ENV", "inherited")
    requests = []
    report = "自定义行情显示收盘价100元。"

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["tools"] == [CUSTOM_TOOL]
        if len(requests) == 1:
            return httpx.Response(200, json=_response({
                "content": None, "reasoning_content": "Need custom prices.", "tool_calls": [CUSTOM_CALL],
            }, finish_reason="tool_calls"))
        assert body["messages"][-2]["reasoning_content"] == "Need custom prices."
        assert body["messages"][-1]["content"] == '{"price":100}'
        return httpx.Response(200, json=_response({"content": report, "reasoning_content": "Price verified."}))

    model = get_model(MODEL, transport=httpx.MockTransport(handle), memoize=False)
    command = shlex.join([
        sys.executable, script.name, "{symbol}", "{as_of}", "{case_id}", "{prompt}", "{report_path}",
        "{openai_base_url}", "{bridge_url}", "literal={json}",
    ])
    task = stock_external_eval(
        _cases_file(tmp_path), command, cwd=tmp_path, model_aliases={"external-alias": model},
        env={"CUSTOM_AGENT_ENV": "custom", "OPENAI_API_KEY": "overridden"},
    )
    log, = eval(task, model=model, log_dir=str(tmp_path / "logs"), display="none")
    asyncio.run(model.api.aclose())
    assert log.status == "success", log.error
    log = read_eval_log(log.location)
    sample, = log.samples
    assert sample.output.completion == report and sample.output.model == MODEL
    assert any(isinstance(message, ChatMessageTool) for message in sample.messages)
    assert sample.messages[-1].content == [ContentReasoning(reasoning="Price verified."), ContentText(text=report)]
    metadata = sample.store["external_agent"]
    assert sample.metadata["external_agent"] == metadata
    assert metadata["command"][1] == script.name and metadata["exit_code"] == 0
    assert metadata["report_text"] == report and metadata["stderr_tail"] == "external diagnostics\n"
    assert not Path(metadata["command"][6]).exists()
    events = [event for event in sample.events if isinstance(event, ModelEvent)]
    assert len(events) == len(requests) == 2
    for event in events:
        tool, = event.tools
        assert event.model == MODEL and tool.name == CUSTOM_TOOL_NAME and _logged_schema(tool) == CUSTOM_SCHEMA
        assert event.output.usage.total_tokens == 25
    assert log.stats.model_usage[MODEL].total_tokens == 50


@pytest.mark.parametrize(("script", "timeout", "report", "error"), [
    ('print("stdout report")', 10, "stdout report\n", None),
    (dedent("""\
        import os
        import sys
        from pathlib import Path

        assert sys.argv[1] == os.environ["STOCK_REPORT_PATH"]
        assert Path.cwd() == Path(os.environ["EXPECTED_CWD"])
        assert os.environ["OPENAI_API_KEY"] == "inspect-bridge"
        Path(sys.argv[1]).write_text("file report", encoding="utf-8")
        print("stdout fallback")
    """), 10, "file report", None),
    ('import sys; print("failed lookup", file=sys.stderr); sys.exit(7)', 10, None, "exited with code 7"),
    ('import time; time.sleep(30)', 0.2, None, "exceeded 0.2 seconds"),
])
def test_external_solver_subprocess_reports_errors_and_timeout(tmp_path, monkeypatch, script, timeout, report, error):
    class InactiveBridge:
        url = "http://127.0.0.1:1"
        openai_base_url = f"{url}/v1"

        def __init__(self, *, model, model_aliases):
            assert str(model) == "none/none"
            assert str(model_aliases["ignored"]) == "none/none"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr("inspect_bridge.LocalOpenAIBridgeServer", InactiveBridge)
    command = [sys.executable, "-c", script, "{report_path}"]
    task = stock_external_eval(
        _cases_file(tmp_path), shlex.join(command) if report == "file report" else command,
        cwd=tmp_path, timeout_seconds=timeout, model_aliases={"ignored": get_model("none/none")},
        env={"EXPECTED_CWD": str(tmp_path), "OPENAI_API_KEY": "overridden"},
    )
    log, = eval(task, model="none/none", log_dir=str(tmp_path / "logs"), display="none")
    if error:
        assert log.status == "error" and error in log.error.message
        if "code 7" in error:
            assert "failed lookup" in log.error.message
    else:
        assert log.status == "success", log.error
        sample, = log.samples
        assert sample.output.completion == report
        assert sample.store["external_agent"]["exit_code"] == 0


def test_local_bridges_run_concurrently_on_distinct_ports(loopback_tcp):
    async def exercise():
        async with LocalOpenAIBridgeServer() as first, LocalOpenAIBridgeServer() as second:
            assert first.host == second.host == "127.0.0.1" and first.port != second.port
            assert first.openai_base_url == f"{first.url}/v1"
            async with httpx.AsyncClient(trust_env=False) as client:
                replies = await asyncio.gather(client.get(f"{first.url}/health"), client.get(f"{second.url}/health"))
                assert [reply.json() for reply in replies] == [{"status": "ok"}, {"status": "ok"}]
        async with httpx.AsyncClient(trust_env=False) as client:
            for bridge in (first, second):
                with pytest.raises(httpx.ConnectError):
                    await client.get(f"{bridge.url}/health")

    asyncio.run(exercise())
