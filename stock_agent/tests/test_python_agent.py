import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

import python_agent
from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.providers.base import ProviderResponse, StubProvider
from proxy_mcp.schemas import TOOL_DESCRIPTIONS, TOOL_REQUEST_MODELS, ToolResponse
from python_agent import run_python_agent

PREFIX = "mcp__stock_eval_proxy__"
PARAMS = {"symbol": "600519.SH", "as_of": "2025-05-20"}


@pytest.fixture(autouse=True)
def isolated_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(python_agent, "PROJECT_DIR", tmp_path)
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "EVAL_PROVIDER_MODE", "EVAL_CACHE_DIR",
                "EVAL_MOCK_CONFIG", "EVAL_MOCK_FILE"):
        monkeypatch.delenv(key, raising=False)


def call(call_id, name, arguments=None):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(PARAMS) if arguments is None else arguments,
    }}


def reply(content=None, *, calls=None, reasoning=None, usage=None, finish=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return httpx.Response(200, json={
        "choices": [{"message": message, "finish_reason": finish or ("tool_calls" if calls else "stop")}],
        "usage": usage,
    })


def scripted(*responses):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return responses[len(requests) - 1]

    return httpx.MockTransport(handle), requests


def run(tmp_path, transport=None, **options):
    return asyncio.run(run_python_agent(
        "分析 600519.SH", events_path=tmp_path / "agent_events.jsonl", transport=transport,
        provider_mode="stub", **options,
    ))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def assert_dual_logs(result, payloads):
    events = rows(result["agent_events_path"])
    trace = {row["tool_call_id"]: row for row in rows(result["proxy_trace_path"])}
    sent = {message["tool_call_id"]: message["content"] for message in payloads[-1]["messages"]
            if message["role"] == "tool"}
    executions = {row["tool_call_id"]: row for row in events if row["type"] == "tool_execution"}
    assert len(trace) == len(sent) == len(executions) == len(result["tool_calls"])
    assert {event["run_id"] for event in events} == {result["run_id"]}
    for summary in result["tool_calls"]:
        row = trace[summary["proxy_tool_call_id"]]
        response = ToolResponse.model_validate(row["filtered_response"])
        event = executions[summary["tool_call_id"]]
        model_text = sent[summary["tool_call_id"]]
        assert summary["proxy_alignment"] == "aligned"
        assert summary["raw_ref"] == response.raw_ref == row["raw_ref"]
        assert summary["raw_chars"] == len(json.dumps(row["raw_response"], ensure_ascii=False, separators=(",", ":")))
        assert summary["filtered_chars"] == event["filtered_chars"] == len(response.model_dump_json())
        assert summary["model_content_chars"] == event["model_content_chars"] == len(model_text)
        assert event["model_content"] == model_text == format_tool_response_for_model(row["tool_name"], response)
        for key in ("tool_name", "proxy_tool_call_id", "source", "status", "cache_hit", "mock_mode"):
            assert event[key] == summary[key]
        assert row["tool_name"] == summary["tool_name"]
        assert row["run_id"] == result["run_id"]
    assert events[-1]["type"] == "session_end"
    for key in ("termination_reason", "stop_reason", "error_message", "turn_count", "tool_call_count", "usage", "duration_ms"):
        assert events[-1][key] == result[key]
    return events, trace


@pytest.mark.parametrize(("thinking", "model", "enabled"), [
    (None, None, False), ("off", "deepseek/deepseek-flash", False),
    ("low", "deepseek/deepseek-v4-pro", True),
    *((level, None, True) for level in ("minimal", "medium", "high", "xhigh", "max")),
])
def test_single_turn_and_request_contract(tmp_path, monkeypatch, thinking, model, enabled):
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=file-key\n", encoding="utf-8")
    if enabled:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://deepseek.test/v1/")

    def handle(request):
        base_url = "https://deepseek.test/v1" if enabled else "https://api.deepseek.com"
        assert str(request.url) == base_url + "/chat/completions"
        assert request.method == "POST"
        assert request.headers["Authorization"] == ("Bearer env-key" if enabled else "Bearer file-key")
        body = json.loads(request.content)
        assert body["model"] == (model.removeprefix("deepseek/") if model else "deepseek-flash")
        assert body["thinking"] == {"type": "enabled" if enabled else "disabled"}
        assert body["stream"] is False
        assert body["messages"] == [{"role": "system", "content": "遵守 SOP"},
                                    {"role": "user", "content": "分析 600519.SH"}]
        assert len(body["tools"]) == len(TOOL_DESCRIPTIONS)
        assert body["tools"] == [{"type": "function", "function": {
            "name": PREFIX + name, "description": description,
            "parameters": TOOL_REQUEST_MODELS[name].model_json_schema(),
        }} for name, description in TOOL_DESCRIPTIONS.items()]
        return reply("结论", reasoning="依据")

    result = run(tmp_path, httpx.MockTransport(handle), thinking=thinking, model=model, system_prompt="遵守 SOP")
    assert result["termination_reason"] == result["status"] == "completed"
    assert result["stop_reason"] == "stop" and result["error_message"] is None
    assert result["final_answer"] == "结论"
    assert result["thinking_blocks"] == [{"type": "thinking", "thinking": "依据"}]
    assert result["tool_calls"] == [] and result["tool_call_count"] == 0 and result["turn_count"] == 1
    assert result["duration_ms"] >= 0
    events = rows(result["agent_events_path"])
    assert [event["type"] for event in events] == [
        "session_start", "turn_start", "assistant_message", "turn_end", "session_end",
    ]
    assert events[2]["reasoning_content"] == "依据" and events[2]["content"] == "结论"
    assert events[2]["tool_calls"] == [] and events[2]["finish_reason"] == "stop"
    assert rows(result["proxy_trace_path"]) == []


def test_calculate_without_stock_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-key")
    transport, requests = scripted(
        reply(calls=[call("math", PREFIX + "calculate", '{"expression":"0.1 + 0.2"}')]),
        reply("0.3"),
    )

    result = run(tmp_path, transport)

    assert result["final_answer"] == "0.3"
    _, trace = assert_dual_logs(result, requests)
    calculation, = trace.values()
    assert calculation["arguments"] == {"expression": "0.1 + 0.2"}
    assert calculation["filtered_response"]["records"] == [
        {"expression": "0.1 + 0.2", "exact": "0.3", "rounded": 0.3, "precision": 4},
    ]


def test_default_routed_provider_preserves_project_credentials(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "HITHINK_API_KEY=fixture-hithink\nEASTMONEY_API_KEY=fixture-eastmoney\n", encoding="utf-8",
    )
    monkeypatch.setenv("HITHINK_API_KEY", "fixture-env-hithink")
    monkeypatch.setenv("EASTMONEY_API_KEY", "placeholder")
    monkeypatch.delenv("EASTMONEY_API_KEY")
    credentials = []

    def routed_provider():
        credentials.extend((os.environ["HITHINK_API_KEY"], os.environ["EASTMONEY_API_KEY"]))
        return StubProvider()

    monkeypatch.setattr(python_agent, "RoutedProvider", routed_provider)
    transport, _ = scripted(reply("完成"))
    events = tmp_path / "agent_events.jsonl"
    result = asyncio.run(run_python_agent("分析", events_path=events, transport=transport))
    assert result["termination_reason"] == "completed"
    assert credentials == ["fixture-env-hithink", "fixture-eastmoney"]
    assert "fixture-" not in events.read_text(encoding="utf-8")


class ParallelProvider(StubProvider):
    def __init__(self):
        self.started = set()
        self.news_finished = asyncio.Event()

    async def get_prices(self, request):
        self.started.add("prices")
        await asyncio.wait_for(self.news_finished.wait(), timeout=1)
        return ProviderResponse(raw_response={"prices": [10]}, records=[{"trade_date": "2025-05-20", "close": 10}])

    async def get_news(self, request):
        self.started.add("news")
        self.news_finished.set()
        return ProviderResponse(raw_response={"news": []}, status="empty")


def test_parallel_tools_reasoning_history_usage_and_traces(tmp_path):
    provider = ParallelProvider()
    first_calls = [call("price", PREFIX + "get_prices"), call("news", "get_news")]
    first_usage = {"prompt_tokens": 100, "completion_tokens": 30, "prompt_cache_hit_tokens": 40,
                   "prompt_tokens_details": {"cached_tokens": 99}, "completion_tokens_details": {"reasoning_tokens": 20},
                   "total_tokens": 130}
    second_usage = {"prompt_tokens": 200, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 100}}
    third_usage = {"prompt_tokens": 120, "completion_tokens": 20, "prompt_cache_hit_tokens": 0,
                   "prompt_tokens_details": {"cached_tokens": 99}, "completion_tokens_details": {"reasoning_tokens": 5}}
    transport, requests = scripted(
        reply(calls=first_calls, reasoning="先查行情和新闻", usage=first_usage),
        reply("继续核验", calls=[call("price-again", "get_prices")], usage=second_usage),
        reply("报告", reasoning="核验完成", usage=third_usage),
    )
    result = run(tmp_path, transport, provider=provider, thinking="low", max_tool_calls=3, max_turns=3)
    assert result["termination_reason"] == "completed"
    assert result["final_answer"] == "报告" and result["turn_count"] == result["tool_call_count"] == 3
    assert provider.started == {"prices", "news"}
    assert result["thinking_blocks"] == [{"type": "thinking", "thinking": text}
                                         for text in ("先查行情和新闻", "核验完成")]
    assert requests[1]["messages"][1] == {"role": "assistant", "content": None, "tool_calls": first_calls,
                                          "reasoning_content": "先查行情和新闻"}
    assert [entry["tool_call_id"] for entry in requests[1]["messages"][2:]] == ["price", "news"]
    assistant_history = [message for message in requests[2]["messages"] if message["role"] == "assistant"]
    assert [message["reasoning_content"] for message in assistant_history] == ["先查行情和新闻", ""]
    assert result["usage"] == {
        "input": 280, "output": 90, "cacheRead": 140, "cacheWrite": 0, "reasoning": 25, "totalTokens": 510,
        "cost": {"input": 0.000084, "output": 0.000108, "cacheRead": 0.00000084,
                 "cacheWrite": 0.0, "total": 0.00019284},
    }
    assert [summary["cache_hit"] for summary in result["tool_calls"]] == [False, False, True]
    assert [summary["tool_call_id"] for summary in result["tool_calls"]] == ["price", "news", "price-again"]
    events, trace = assert_dual_logs(result, requests)
    assert [row["type"] for row in events[:7]] == [
        "session_start", "turn_start", "assistant_message", "tool_execution", "tool_execution", "turn_end", "turn_start",
    ]
    assert [row["tool_call_id"] for row in events[3:5]] == ["news", "price"]
    assert all(row["arguments"] == PARAMS for row in events if row["type"] == "tool_execution")
    assert [row["usage"] for row in events if row["type"] == "assistant_message"] == [
        first_usage, second_usage, third_usage,
    ]
    assert any(row["raw_response"] == {"prices": [10]} for row in trace.values())


@pytest.mark.parametrize(("model", "cost"), [
    ("deepseek/deepseek-v4-pro", {"input": 1.32, "output": 3.96, "cacheRead": 0.044, "cacheWrite": 0.0, "total": 5.324}),
    ("other-model", {"input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0, "total": 0.0}),
])
def test_pro_and_unknown_model_pricing(tmp_path, model, cost):
    transport, _ = scripted(reply("完成", usage={
        "prompt_tokens": 2_000_000, "completion_tokens": 1_000_000, "prompt_cache_hit_tokens": 1_000_000,
        "completion_tokens_details": {"reasoning_tokens": 500_000},
    }))
    result = run(tmp_path, transport, model=model)
    assert result["usage"] == {
        "input": 1_000_000, "output": 1_000_000, "cacheRead": 1_000_000, "cacheWrite": 0,
        "reasoning": 500_000, "totalTokens": 3_000_000, "cost": cost,
    }


def test_proxy_rejects_invalid_arguments_and_unknown_tools(tmp_path):
    calls = [
        call("schema", PREFIX + "get_financials", json.dumps({**PARAMS, "query": "资本充足率"})),
        call("syntax", "get_announcements", "{bad json"),
        call("unknown", PREFIX + "get_portfolio"),
        call("array", "get_news", "[]"),
    ]
    transport, requests = scripted(reply(calls=calls), reply("工具错误已处理"))
    result = run(tmp_path, transport)
    assert result["termination_reason"] == "completed" and result["tool_call_count"] == len(calls)
    assert [summary["status"] for summary in result["tool_calls"]] == ["error"] * len(calls)
    assert [summary["source"] for summary in result["tool_calls"]] == ["proxy"] * len(calls)
    assert [summary["raw_chars"] for summary in result["tool_calls"]] == [4] * len(calls)
    tools = {entry["tool_call_id"]: entry["content"] for entry in requests[1]["messages"] if entry["role"] == "tool"}
    assert "query: Extra inputs are not permitted" in tools["schema"]
    assert "arguments: expected valid JSON" in tools["syntax"]
    assert "status: error" in tools["unknown"] and "Unknown tool: get_portfolio" in tools["unknown"]
    assert "arguments: Input should be a valid dictionary" in tools["array"]
    events, trace = assert_dual_logs(result, requests)
    assert all(row["raw_response"] is None and row["arguments"] == {} for row in trace.values())
    executed = {event["tool_call_id"]: event for event in events if event["type"] == "tool_execution"}
    assert executed["schema"]["arguments"]["query"] == "资本充足率"
    assert executed["syntax"]["arguments"] == "{bad json"


@pytest.mark.parametrize(("options", "length", "shortened"), [
    ({}, 41_000, False), ({"max_response_bytes": 0}, 70_000, False), ({"truncate_publications": True}, 41_000, True),
])
def test_large_announcement_reaches_model(tmp_path, options, length, shortened):
    body = "数" * length + "表决结果：128,560票。"
    original = {"published_at": "2025-05-20T09:00:00+08:00", "title": "股东大会决议", "content": body}

    class AnnouncementProvider(StubProvider):
        async def get_announcements(self, request):
            return ProviderResponse(raw_response={"rows": [original]}, records=[original])

    transport, requests = scripted(reply(calls=[call("notice", PREFIX + "get_announcements")]), reply("已核验"))
    result = run(tmp_path, transport, provider=AnnouncementProvider(), **options)
    assert result["termination_reason"] == "completed"
    content = requests[1]["messages"][-1]["content"]
    _, trace = assert_dual_logs(result, requests)
    row, = trace.values()
    assert row["raw_response"] == {"rows": [original]}
    if shortened:
        assert body[:359] + "…" in content
        assert "表决结果" not in content
    else:
        assert len(content.encode("utf-8")) > 40_000
        assert body in content and row["filtered_response"]["records"] == [original]
        assert row["filtered_response"]["warnings"] == []


@pytest.mark.parametrize("max_calls", [0, 1])
def test_tool_budget_rejects_whole_overflowing_batch(tmp_path, max_calls):
    transport, requests = scripted(reply(calls=[call("one", "get_prices"), call("two", "get_news")]))
    result = run(tmp_path, transport, max_tool_calls=max_calls)
    assert result["termination_reason"] == "tool_budget_exceeded" and result["status"] == "budget_exceeded"
    assert result["stop_reason"] == "tool_calls" and result["error_message"]
    assert len(requests) == result["turn_count"] == 1
    assert result["tool_call_count"] == 0 and result["tool_calls"] == []
    assert rows(result["proxy_trace_path"]) == []
    assert [row["type"] for row in rows(result["agent_events_path"])] == [
        "session_start", "turn_start", "assistant_message", "turn_end", "session_end",
    ]


def test_tool_budget_counts_tools_from_earlier_turns(tmp_path):
    transport, requests = scripted(
        reply(calls=[call("first", "get_prices")]),
        reply(calls=[call("second", "get_news"), call("third", "get_financials")]),
    )
    result = run(tmp_path, transport, max_tool_calls=2)
    assert result["termination_reason"] == "tool_budget_exceeded"
    assert len(requests) == result["turn_count"] == 2
    assert result["tool_call_count"] == 1
    summary, = result["tool_calls"]
    assert summary["tool_call_id"] == "first"
    assert_dual_logs(result, requests)


@pytest.mark.parametrize("max_turns", [0, 1])
def test_turn_budget_checks_before_next_request(tmp_path, max_turns):
    transport, requests = scripted(reply(calls=[call("one", "get_prices")]))
    result = run(tmp_path, transport, max_turns=max_turns)
    assert result["termination_reason"] == "turn_budget_exceeded" and result["error_message"]
    assert len(requests) == result["turn_count"] == result["tool_call_count"] == max_turns
    assert len(rows(result["proxy_trace_path"])) == max_turns
    assert rows(result["agent_events_path"])[-1]["termination_reason"] == "turn_budget_exceeded"


def test_timeout_during_http_call_closes_events(tmp_path):
    cancelled = []

    async def handle(request):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    result = run(tmp_path, httpx.MockTransport(handle), timeout_seconds=0.1)
    assert result["termination_reason"] == "timeout" and cancelled == [True]
    assert result["turn_count"] == 1 and result["stop_reason"] is None and result["error_message"]
    assert [row["type"] for row in rows(result["agent_events_path"])] == [
        "session_start", "turn_start", "turn_end", "session_end",
    ]


def test_timeout_preserves_finished_tools_and_cancels_siblings(tmp_path):
    cancelled = []

    class SlowProvider(StubProvider):
        async def get_prices(self, request):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(True)

    transport, requests = scripted(reply(calls=[call("slow", "get_prices"), call("fast", "get_news")]))
    result = run(tmp_path, transport, provider=SlowProvider(), timeout_seconds=0.1)
    assert result["termination_reason"] == "timeout" and cancelled == [True]
    assert result["tool_call_count"] == 2 and len(requests) == 1
    finished, = result["tool_calls"]
    trace, = rows(result["proxy_trace_path"])
    assert finished["tool_call_id"] == "fast" and finished["proxy_tool_call_id"] == trace["tool_call_id"]
    assert [row["type"] for row in rows(result["agent_events_path"])] == [
        "session_start", "turn_start", "assistant_message", "tool_execution", "turn_end", "session_end",
    ]


@pytest.mark.parametrize("exception", [httpx.ConnectError, httpx.ReadTimeout])
def test_retry_429_then_network_error_then_success_with_injected_client(tmp_path, monkeypatch, exception):
    monkeypatch.setattr(python_agent, "RETRY_DELAY_SECONDS", 0.001)
    requests = []

    def handle(request):
        requests.append(request.content)
        if len(requests) == 1:
            return httpx.Response(429)
        if len(requests) == 2:
            raise exception("temporary", request=request)
        return reply("重试成功")

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            result = await run_python_agent("分析", client=client, events_path=tmp_path / "agent_events.jsonl")
            assert not client.is_closed
            return result

    result = asyncio.run(exercise())
    assert len(requests) == 3 and len(set(requests)) == 1
    assert result["termination_reason"] == "completed" and result["final_answer"] == "重试成功"
    assert result["turn_count"] == 1


def test_retry_backoff_respects_wall_clock_deadline(tmp_path):
    transport, requests = scripted(httpx.Response(429), reply("beyond deadline"))
    result = run(tmp_path, transport, timeout_seconds=0.1)
    assert result["termination_reason"] == "timeout" and len(requests) == 1


@pytest.mark.parametrize(("status", "attempts"), [(401, 1), (503, 3)])
def test_http_error_has_bounded_retries(tmp_path, monkeypatch, status, attempts):
    monkeypatch.setattr(python_agent, "RETRY_DELAY_SECONDS", 0)
    transport, requests = scripted(*(httpx.Response(status) for _ in range(attempts)))
    result = run(tmp_path, transport)
    assert len(requests) == attempts and result["turn_count"] == 1
    assert result["termination_reason"] == "process_error" and str(status) in result["error_message"]


@pytest.mark.parametrize("response", [reply("partial", finish="length"), reply(""), httpx.Response(200, json={"choices": []})])
def test_invalid_assistant_result(tmp_path, response):
    transport, _ = scripted(response)
    result = run(tmp_path, transport)
    assert result["termination_reason"] == "assistant_error" and result["error_message"]
    assert rows(result["agent_events_path"])[-1]["termination_reason"] == "assistant_error"
