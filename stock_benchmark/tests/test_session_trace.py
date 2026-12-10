import json

import pytest

from eval_judge import (
    CallRecord,
    SessionCallRecord,
    SessionTrace,
    SessionTurnRecord,
    build_session_trace_from_turns,
    extract_record_pks,
    load_session_trace,
    save_session_trace,
)
from eval_judge.loader import PREFIX
from pi_agent import TurnResult
from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.schemas import ToolResponse


SYMBOL = "600519.SH"
AS_OF = "2026-12-01"
DAY = "2026-11-30"


def _write_log(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _call_logs(pi_id, proxy_id, tool, raw_arguments, records, **fields):
    trace_args = {"symbol": SYMBOL, "as_of": AS_OF}
    response = {
        "status": fields.get("status", "ok"), "source": fields.get("source", "akshare"),
        "warnings": fields.get("warnings", []), "summary": {"returned_records": len(records)}, "records": records,
        "as_of": AS_OF, "raw_ref": f"file:///proxy_trace.jsonl#tool_call_id={proxy_id}",
        "meta": {"run_id": "run", "tool_call_id": proxy_id, "mock_mode": fields.get("mock_mode", False),
                 "cache_hit": False, "scenario": "default", "data_version": "test"},
    }
    raw_response = fields.get("raw_response", {"upstream": records})
    trace = {
        "run_id": "run", "tool_name": tool, "tool_call_id": proxy_id, "arguments": trace_args,
        "filtered_response": response, "raw_response": raw_response, "mock_mode": response["meta"]["mock_mode"],
    }
    pi_tool = {"toolCallId": pi_id, "toolName": PREFIX + tool}
    proxy_text = (
        format_tool_response_for_model(tool, ToolResponse.model_validate(response))
        if fields.get("compact") else json.dumps(response, ensure_ascii=False)
    )
    model_text = fields.get("model_text", proxy_text)
    start = {"type": "tool_execution_start", **pi_tool, "args": raw_arguments}
    end = {"type": "tool_execution_end", **pi_tool, "result": {"structuredContent": {
        "structuredContent": response, "content": [{"type": "text", "text": proxy_text}],
    }}}
    message = {"type": "message_end", "message": {
        "role": "toolResult", **pi_tool, "content": [{"type": "text", "text": model_text}],
    }}
    return (start, end, message), trace


@pytest.fixture
def session(tmp_path):
    a, trace_a = _call_logs(
        "pi-a", "proxy-a", "get_prices", {"symbol": " 600519.sh ", "limit": 3},
        [{"trade_date": DAY, "adjust": "qfq", "close": 100}], source="mock", mock_mode=True,
        warnings=["使用了模拟数据"], raw_response=["原始数据"], model_text="Warning: truncated output\n价格 100",
    )
    b, trace_b = _call_logs(
        "pi-b", "proxy-b", "get_prices", {"symbol": SYMBOL, "limit": 1}, [], status="empty",
    )
    c, trace_c = _call_logs(
        "pi-c", "proxy-c", "get_news", {"symbol": SYMBOL, "query": "公告"},
        [{"event_id": "news-1", "title": "最新消息"}],
    )
    events = tmp_path / "pi_events.jsonl"
    proxy = tmp_path / "proxy_trace.jsonl"
    _write_log(events, [
        {"type": "agent_start"}, {"type": "turn_start"}, a[0], b[0], b[1], b[2], a[1], a[2],
        {"type": "turn_start"}, {"type": "agent_end"}, {"type": "agent_settled"},
        {"type": "response", "command": "prompt", "data": {"disposition": "started"}},
        {"type": "response", "command": "prompt", "data": {"disposition": "handled"}},
        {"type": "agent_start"}, {"type": "turn_start"}, *c,
        {"type": "turn_start"}, {"type": "agent_end"}, {"type": "agent_settled"},
    ])
    _write_log(proxy, [trace_b, trace_a, trace_c, trace_c | {"run_id": "another-run", "raw_response": "unrelated"}])
    # Interrupted runs can leave a partial final row.
    with proxy.open("a", encoding="utf-8") as stream:
        stream.write('{"run_id": ')

    first = TurnResult(
        turn_index=1, prompt="价格如何？", text="价格 100。", thinking_blocks=[{"type": "thinking", "thinking": "核对"}],
        tool_calls=[{"tool_call_id": "pi-a"}, {"tool_call_id": "pi-b"}],
        usage={"input": 4, "cost": {"total": 0.25}},
        compacted=True, compaction_events=[{"type": "compaction_end", "aborted": False}],
        stop_reason="stop", error_message=None, disposition="started", duration_ms=20,
    )
    second = {"turn_index": 2, "prompt": "/handled", "text": "", "disposition": "handled"}
    third = {
        "turn_index": 3, "prompt": "有什么新消息？", "text": "这是一条新消息。",
        "tool_calls": [{"tool_call_id": "pi-c"}], "usage": {"input": 6, "cost": {"total": 0.5}},
        "duration_ms": 30,
    }
    return build_session_trace_from_turns(
        [first, second, third], events, proxy, case_id="case", run_id="run", symbol=" 600519.sh ",
        as_of=AS_OF, metadata={"provider_mode": "stub"},
    )


def test_multi_turn_alignment_preserves_pi_and_proxy_fields(session):
    assert [turn.turn_index for turn in session.turns] == [1, 2, 3]
    assert [turn.prompt for turn in session.turns] == ["价格如何？", "/handled", "有什么新消息？"]
    assert session.turns[0].thinking_blocks == [{"type": "thinking", "thinking": "核对"}]
    assert session.turns[0].compaction_events == [{"type": "compaction_end", "aborted": False}]
    assert session.turns[1].calls == []
    assert session.turns[1].disposition == "handled"

    a, b, c = session.all_calls()
    assert [(call.call_idx, call.turn, call.tool_call_id, call.proxy_tool_call_id) for call in (a, b, c)] == [
        (1, 1, "pi-a", "proxy-a"), (2, 1, "pi-b", "proxy-b"), (3, 3, "pi-c", "proxy-c"),
    ]
    assert (a.tool_name, b.tool_name, c.tool_name) == ("get_prices", "get_prices", "get_news")
    assert a.raw_arguments == {"symbol": " 600519.sh ", "limit": 3}
    assert a.trace_arguments == {"symbol": SYMBOL, "as_of": AS_OF}
    assert a.model_content == "Warning: truncated output\n价格 100"
    assert a.proxy_alignment == "model_content_differs"
    assert a.truncated
    assert (a.status, a.source, a.mock_mode) == ("ok", "mock", True)
    assert a.warnings == ["使用了模拟数据"]
    assert a.summary == {"returned_records": 1}
    assert a.records == [{"trade_date": DAY, "adjust": "qfq", "close": 100}]
    assert a.raw_response == ["原始数据"]
    assert a.record_pks == [(SYMBOL, DAY, "qfq")]
    assert (b.status, b.records, b.record_pks, b.mock_mode) == ("empty", [], [], False)
    assert c.raw_response == {"upstream": [{"event_id": "news-1", "title": "最新消息"}]}
    assert c.record_pks == [(SYMBOL, "event_id", "news-1")]


@pytest.mark.parametrize(("tool", "records", "arguments", "keys"), [
    ("get_prices", [{"trade_date": DAY}, {"trade_date": DAY}, {}], {"adjust": "qfq"}, [(DAY, "qfq")]),
    ("get_financials", [{"statement": "balance", "REPORT_DATE": "2026-09-30T00:00:00"}, {}], {},
     [("balance", "2026-09-30")]),
    ("get_valuation", [
        {"trade_date": DAY}, {"trade_date": DAY, "record_type": "industry_valuation", "index_code": "BANK"},
    ], {}, [("stock_valuation", None, DAY), ("industry_valuation", "BANK", DAY)]),
    ("get_market_context", [
        {"index_code": "000300.SH", "trade_date": DAY},
        {"sector_name": "银行", "window_start": "2026-11-01", "window_end": DAY},
        {"sector_name": "保险", "window": {"start": "2026-11-02", "end": DAY}},
    ], {}, [
        ("benchmark_index", "000300.SH", DAY), ("sector_context", "银行", ("2026-11-01", DAY)),
        ("sector_context", "保险", ("2026-11-02", DAY)),
    ]),
    ("get_announcements", [{"event_id": 12, "url": "https://example.com/announcement"}], {}, [("event_id", "12")]),
    ("get_news", [
        {"url": "https://example.com/news"}, {"title": "消息", "published_at": DAY},
    ], {}, [("url", "https://example.com/news"), ("publication", DAY, "消息")]),
])
def test_extract_record_pks_for_all_proxy_tools(tool, records, arguments, keys):
    assert extract_record_pks(PREFIX + tool, records, " 600519.sh ", arguments=arguments) == [
        (SYMBOL, *key) for key in keys
    ]


def test_extract_record_pks_uses_record_and_argument_symbols():
    assert extract_record_pks("get_prices", [
        {"symbol": " 000001.sz ", "trade_date": DAY},
        {"trade_date": DAY},
    ], arguments={"symbol": " 600519.sh ", "adjust": "qfq"}) == [
        ("000001.SZ", DAY, "qfq"), (SYMBOL, DAY, "qfq"),
    ]
    assert extract_record_pks("read", [{"symbol": SYMBOL, "trade_date": DAY}]) == []


def test_json_and_file_roundtrip(session, tmp_path):
    # Sector context uses a nested window in its key.
    sector_call = SessionCallRecord(
        record_pks=extract_record_pks("get_market_context", [
            {"sector_name": "银行", "window": ["2026-11-01", DAY]},
        ], SYMBOL),
    )
    session.turns.append(SessionTurnRecord(turn_index=4, calls=[sector_call]))
    data = session.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert data["turns"][-1]["calls"][0]["record_pks"] == [[SYMBOL, "sector_context", "银行", ["2026-11-01", DAY]]]
    assert SessionTrace.from_dict(data) == session
    path = tmp_path / "session_trace.json"
    save_session_trace(session, path)
    assert "最新消息" in path.read_text(encoding="utf-8")
    assert load_session_trace(path) == session


def test_calls_up_to_and_run_bundle(session):
    a, b, c = session.all_calls()
    assert session.calls_up_to(0) == []
    assert session.calls_up_to(1) == session.calls_up_to(2) == [a, b]
    assert session.calls_up_to(3) == session.calls_up_to(10) == [a, b, c]
    early = session.to_run_bundle(1, symbol=" 000001.sz ")
    assert early.symbol == "000001.SZ"
    assert early.report_text == "价格 100。"
    assert early.calls == [a.to_call_record(), b.to_call_record()]
    assert type(early.calls[0]) is CallRecord
    assert early.calls[0].raw_arguments == a.raw_arguments
    assert early.calls[0].model_content == a.model_content
    assert early.calls[0].mock_mode
    assert early.efficiency_panel["duration_ms"] == 20

    latest = session.to_run_bundle()
    assert latest == session.to_run_bundle(3)
    assert (latest.case_id, latest.run_id, latest.engine, latest.tool_mode) == ("case", "run", "pi", "6tools")
    assert (latest.symbol, latest.as_of, latest.report_text) == (SYMBOL, AS_OF, "这是一条新消息。")
    assert latest.metadata == {"provider_mode": "stub"}
    assert latest.calls == [a.to_call_record(), b.to_call_record(), c.to_call_record()]
    assert latest.efficiency_panel == {
        "duration_ms": 50, "tool_call_count": 3, "turn_count": 3,
        "usage": {"input": 10, "cost": {"total": 0.75}}, "cost_usd": 0.75,
    }
    assert session.to_run_bundle(2).report_text == ""
    assert SessionTrace().to_run_bundle().calls == []
    with pytest.raises(ValueError, match="index 4"):
        session.to_run_bundle(4)


def test_compacted_before_preserves_prior_and_explicit_compaction(session):
    assert [(t.compacted, t.compacted_before) for t in session.turns] == [
        (True, False), (False, True), (False, True),
    ]
    manual = build_session_trace_from_turns([
        {"turn_index": 1, "compaction_events": [{"type": "compaction_end", "aborted": True}]},
        {"turn_index": 2}, {"turn_index": 3, "compacted_before": True}, {"turn_index": 4},
    ])
    assert [t.compacted_before for t in manual.turns] == [False, False, True, True]


def test_fallback_to_rpc_aggregate_for_missing_event_log(tmp_path):
    args = {"symbol": SYMBOL, "as_of": AS_OF}
    events, proxy_row = _call_logs("pi-news", "proxy-news", "get_news", args, [], status="empty")
    proxy = tmp_path / "proxy_trace.jsonl"
    _write_log(proxy, [proxy_row])
    trace = build_session_trace_from_turns([{
        "turn_index": 2, "tool_calls": [
            {"tool_call_id": "pi-news", "tool_name": PREFIX + "get_news", "args": args,
             "result": events[1]["result"], "model_text": events[2]["message"]["content"][0]["text"]},
            {"tool_call_id": "pi-error", "tool_name": PREFIX + "get_financials", "args": "invalid",
             "is_error": True, "model_text": "invalid arguments"},
        ],
    }], tmp_path / "missing_events.jsonl", proxy, run_id="run")
    news, error = trace.all_calls()
    assert (news.turn, news.proxy_tool_call_id, news.status, news.proxy_alignment) == (2, "proxy-news", "empty", "aligned")
    assert error.raw_arguments == "invalid"
    assert error.model_content == "invalid arguments"
    assert (error.status, error.proxy_alignment, error.trace_arguments) == ("error", "missing_proxy_response", None)


@pytest.mark.parametrize(("mode", "alignment", "truncated"), [
    ("unchanged", "aligned", False),
    ("shortened", "model_content_differs", True),
    ("bad_proxy", "mismatch", False),
    ("bad_trace", "mismatch", False),
])
def test_compact_proxy_text_alignment(tmp_path, mode, alignment, truncated):
    events, proxy_row = _call_logs(
        "pi-price", "proxy-price", "get_prices", {"symbol": SYMBOL},
        [{"trade_date": DAY, "close": 100.0}], compact=True,
    )
    envelope = events[1]["result"]["structuredContent"]
    envelope["structuredContent"] = envelope["structuredContent"] | {"records": [{"trade_date": DAY, "close": 100}]}
    proxy_block = envelope["content"][0]
    model_block = events[2]["message"]["content"][0]
    if mode == "shortened":
        model_block["text"] = "status: ok"
    elif mode == "bad_proxy":
        proxy_block["text"] = model_block["text"] = proxy_block["text"].replace("100", "999")
    elif mode == "bad_trace":
        proxy_row["filtered_response"] = proxy_row["filtered_response"] | {"source": "changed"}

    events_path = tmp_path / "pi_events.jsonl"
    proxy_path = tmp_path / "proxy_trace.jsonl"
    _write_log(events_path, events)
    _write_log(proxy_path, [proxy_row])
    session = build_session_trace_from_turns(
        [{"turn_index": 1, "tool_calls": [{"tool_call_id": "pi-price"}]}], events_path, proxy_path, run_id="run",
    )
    call, = session.all_calls()
    assert call.proxy_alignment == alignment
    assert call.truncated == truncated
    assert call.model_content == model_block["text"]
    assert call.filtered_chars == len(proxy_block["text"])
