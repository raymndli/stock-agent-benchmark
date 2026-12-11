import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from benchmark_paths import BENCHMARK_ROOT
from eval_judge import (
    CallRecord,
    RunBundle,
    build_fact_table,
    evaluate_tool_use,
    extract_numeric_sentences,
    load_results_jsonl,
    load_run_bundle,
    run_rule_checks,
)
from eval_judge.loader import FOUR_TOOLS, PREFIX, visible_records
from eval_judge.tool_judge import record_key

SYMBOL = "600519.SH"
CUTOFF = "2026-11-29"
BASE = {"symbol": SYMBOL, "as_of": CUTOFF}


def call(tool, *, turn=1, args=None, records=(), model_records=None, summary=None, status="ok", source="akshare",
         warnings=(), truncated=False, raw_response=None, mock=False):
    raw = BASE | {
        "get_prices": {"adjust": "qfq"},
        "get_announcements": {"start_date": "2026-05-29"},
        "get_news": {"start_date": "2026-10-29"},
    }.get(tool, {}) if args is None else args
    return CallRecord(
        turn=turn, tool_name=tool, raw_arguments=raw, trace_arguments=raw, status=status, source=source,
        summary=summary, records=list(records), warnings=list(warnings), truncated=truncated,
        model_content=json.dumps({"records": list(records if model_records is None else model_records)}, ensure_ascii=False),
        raw_response=raw_response, mock_mode=mock,
    )


def bundle(*calls, report="", mode="4tools", metadata=None, as_of=CUTOFF):
    for index, item in enumerate(calls, 1):
        item.call_idx = index
    return RunBundle(case_id="synthetic", run_id="run", symbol=SYMBOL, as_of=as_of, engine="python",
                     tool_mode=mode, report_text=report, calls=list(calls), metadata=metadata or {})


def _write(path, rows):
    path.write_text("".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in rows), encoding="utf-8")


def _price(day, close=100, **fields):
    return {"trade_date": day, "close": close, "adjust": "qfq", **fields}


def _financial(statement, day, **fields):
    return {"statement": statement, "report_date": day, "period_type": "cumulative", **fields}


def _trace(name, call_id, response, *, run_id="run", args=None):
    return {"run_id": run_id, "tool_name": name, "tool_call_id": call_id, "arguments": args or BASE,
            "filtered_response": response, "raw_response": {}, "mock_mode": False}


def _response(key, records):
    return {"status": "ok", "source": "akshare", "warnings": [], "summary": None, "records": records,
            "meta": {"tool_call_id": key, "run_id": "run"}}


def test_load_pi_relocated_ids_and_truncated_visible_evidence(tmp_path):
    directory = tmp_path / "runs" / "run"
    directory.mkdir(parents=True)
    rows = [{"event_id": str(i), "title": f"报道 {i}", "published_at": "2026-11-27", "summary": f"<b>正文 {i}</b>"}
            for i in range(4)]
    response = _response("proxy", rows)
    proxy_text = json.dumps(response, ensure_ascii=False)
    model_text = ("Warning: truncated output\n" + proxy_text[:proxy_text.index("正文 1")]
                  + "…125 chars truncated…" + proxy_text[proxy_text.index("正文 2"):])
    assert visible_records(CallRecord(tool_name="get_news", model_content=model_text)) == [
        rows[0], {field: value for field, value in rows[1].items() if field != "summary"}, rows[3],
    ]
    events = [
        {"type": "turn_start"},
        {"type": "message_end", "message": {
            "role": "user", "content": [{"type": "text", "text": f"请对股票 {SYMBOL} 分析，截止日期 {CUTOFF}。"}],
        }},
        {"type": "tool_execution_start", "toolCallId": "model", "toolName": PREFIX + "get_news",
         "args": BASE | {"limit": 3}},
        {"type": "tool_execution_end", "toolCallId": "model", "toolName": PREFIX + "get_news", "result": {
            "structuredContent": {"content": [{"type": "text", "text": proxy_text}], "structuredContent": response},
        }},
        {"type": "message_end", "message": {"role": "toolResult", "toolCallId": "model", "content": model_text}},
        {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "报告"}]}},
    ]
    _write(directory / "pi_events.jsonl", events)
    _write(directory / "proxy_trace.jsonl", [_trace("get_news", "proxy", response), _trace(
        "get_news", "other", response, run_id="unrelated"
    )])
    result = {"case_id": "case", "run_id": "run", "pi_events_path": "/moved/pi_events.jsonl",
              "proxy_trace_path": "/moved/proxy_trace.jsonl", "duration_ms": 70,
              "usage": {"input": 300, "cost": {"total": 0.04}}}
    path = tmp_path / "results.jsonl"
    _write(path, [result])
    assert load_results_jsonl(tmp_path) == [result]
    b = load_run_bundle(path)
    assert (b.engine, b.symbol, b.as_of, b.tool_mode, b.report_text) == ("pi", SYMBOL, CUTOFF, "4tools", "报告")
    assert b.efficiency_panel == {"duration_ms": 70, "tool_call_count": 1, "turn_count": 1,
                                  "usage": result["usage"], "cost_usd": 0.04}
    item, = b.calls
    assert item.call_idx == item.turn == 1
    assert (item.tool_name, item.tool_call_id, item.proxy_tool_call_id) == ("get_news", "model", "proxy")
    assert item.raw_arguments == BASE | {"limit": 3}
    assert item.trace_arguments == BASE
    assert item.proxy_alignment == "model_content_differs" and item.truncated
    assert (item.filtered_chars, item.model_content_chars) == (len(proxy_text), len(model_text))
    fact = build_fact_table(b)
    assert [(row["event_id"], row.get("summary")) for row in fact["visible_publications"]] == [
        ("0", "正文 0"), ("1", None), ("3", "正文 3"),
    ]


def test_load_python_parallel_order_fallback_trace_id_and_overrides(tmp_path):
    path = tmp_path / "agent_events.jsonl"
    proxy_path = tmp_path / "proxy_trace.jsonl"
    calls = [
        {"type": "tool_execution", "turn": 1, "tool_call_id": "first", "tool_name": PREFIX + "get_financials",
         "proxy_tool_call_id": "fin", "arguments": BASE, "model_content":
             "status: ok\nrecords:\n\n### income\n\n|field|2026-09-30|\n|---|---|\n|OPERATE_INCOME|123|"},
        {"type": "tool_execution", "turn": 1, "tool_call_id": "second", "tool_name": "get_valuation",
         "arguments": BASE, "model_content": "status: ok\nrecords:\n\n|trade_date|pb|\n|---|---|\n|2026-11-27|3.2|"},
    ]
    _write(path, [
        {"type": "session_start", "run_id": "run", "prompt": f"股票代码 {SYMBOL}，截止日 {CUTOFF}"},
        {"type": "assistant_message", "turn": 1, "tool_calls": [{"id": "first"}, {"id": "second"}]},
        *reversed(calls),
        {"type": "session_end", "turn_count": 2, "tool_call_count": 2, "duration_ms": 600,
         "usage": {"cost": {"total": 0.2}}},
    ])
    _write(proxy_path, [
        _trace("get_valuation", "second", _response("second", [])),
        _trace("get_financials", "fin", _response("fin", [])),
        _trace("get_news", "unjoined", _response("unjoined", [])),
    ])
    with proxy_path.open("a", encoding="utf-8") as handle:
        handle.write('{"killed_partial":')
    row = {"run_id": "run", "case_id": "case", "agent_events_path": str(path),
           "proxy_trace_path": str(proxy_path), "final_answer": "最终报告"}
    b = load_run_bundle(row)
    assert b.engine == "python" and b.tool_mode == "6tools"
    assert (b.efficiency_panel["turn_count"], b.efficiency_panel["cost_usd"]) == (2, 0.2)
    assert [item.tool_call_id for item in b.calls] == ["first", "second", None]
    assert [item.proxy_alignment for item in b.calls] == ["aligned", "aligned", "trace_only"]
    assert visible_records(b.calls[0]) == [
        {"statement": "income", "report_date": "2026-09-30", "OPERATE_INCOME": 123}
    ]
    assert visible_records(b.calls[1]) == [{"trade_date": "2026-11-27", "pb": 3.2}]
    assert load_run_bundle(row, tool_mode=4).tool_mode == "4tools"
    with pytest.raises(ValueError, match="Unknown tool mode"):
        load_run_bundle(row, tool_mode=5)


def test_load_multiple_results_infers_mode_and_respects_selection(tmp_path):
    result = {"run_id": "other", "case_id": "bench_600519_SH_20261129", "engine": "pi",
              "tool_calls": [{"tool_call_id": "a", "tool_name": "get_prices"}]}
    six = {"run_id": "six", "case_id": "other", "engine": "pi",
           "tool_calls": [{"tool_call_id": "b", "tool_name": "get_market_context"}]}
    path = tmp_path / "results.jsonl"
    _write(path, [result, six])
    with pytest.raises(ValueError, match="found 2"):
        load_run_bundle(path)
    b = load_run_bundle(path, run_id="other")
    assert (b.symbol, b.as_of, b.tool_mode) == (SYMBOL, CUTOFF, "6tools")
    assert b.calls[0].proxy_alignment == "missing_proxy_response"


def _healthy():
    return [call(tool, summary={"statements": ["income", "balance", "cashflow"]}
                 if tool == "get_financials" else None, status="empty" if tool == "get_news" else "ok")
            for tool in FOUR_TOOLS]


def test_coverage_uses_statements_and_tolerates_real_upstream_outage():
    calls = _healthy()
    calls[1] = call("get_financials", status="timeout")
    calls[2] = call("get_announcements", status="unavailable")
    j = evaluate_tool_use(bundle(*calls))
    assert j["coverage_complete"] and j["pit_compliant"] and j["window_baseline_ok"]
    assert j["coverage"] == 1.0 and j["tool_mode"] == "4tools"
    assert j["tool_use_score"] == 100 and j["followup_utilization_rate"] is None
    six = evaluate_tool_use(bundle(*calls, mode="6tools"))
    assert six["missing_tools"] == ["get_valuation", "get_market_context"]
    assert six["coverage"] == pytest.approx(7 / 9) and six["tool_mode"] == "6tools"
    calls[1] = call("get_financials", status="timeout", mock=True)
    j = evaluate_tool_use(bundle(*calls))
    assert not j["coverage_complete"] and "get_financials" in j["missing_tools"]
    calls[1] = call("get_financials", args=BASE | {"statement": "income"},
                    records=[_financial("income", "2026-09-30")])
    assert evaluate_tool_use(bundle(*calls))["missing_financial_statements"] == ["balance", "cashflow"]


def test_tool_score_with_no_windowed_calls():
    assert evaluate_tool_use(bundle())["window_baseline_ok"] is False
    result = evaluate_tool_use(bundle(call("get_financials", summary={"statements": ["income", "balance", "cashflow"]})))
    assert result["pit_compliant"] and result["window_baseline_ok"] is False
    assert result["call_diagnostics"][0]["window_baseline_ok"] is None
    assert result["tool_use_score"] == round(100 * (4 / 7 + 0.5 + 1) / 3, 2)


@pytest.mark.parametrize(("tool", "args", "expected"), [
    ("get_prices", BASE, "PRICE_ADJUST_NOT_QFQ"),
    ("get_prices", BASE | {"adjust": "hfq"}, "PRICE_ADJUST_NOT_QFQ"),
    ("get_news", {"as_of": CUTOFF}, "SYMBOL_MISSING_OR_MISMATCH"),
    ("get_news", BASE | {"symbol": "000001.SZ"}, "SYMBOL_MISSING_OR_MISMATCH"),
    ("get_news", {"symbol": SYMBOL}, "AS_OF_MISSING_INVALID_OR_AFTER_CASE"),
    ("get_news", BASE | {"as_of": "2026-11-29T16:30:00Z"}, "AS_OF_MISSING_INVALID_OR_AFTER_CASE"),
    ("get_news", BASE | {"start_date": "2026-11-01", "end_date": "2026-10-01"}, "START_AFTER_END"),
    ("get_news", BASE | {"start_date": "2026-11-30"}, "RANGE_AFTER_AS_OF"),
    ("get_news", BASE | {"end_date": "2026-11-30"}, "RANGE_AFTER_AS_OF"),
    ("get_news", BASE | {"end_date": "2026-02-30"}, "INVALID_DATE_RANGE"),
])
def test_pit_hard_gate(tool, args, expected):
    study = bundle(call(tool, args=args))
    study.calls[0].trace_arguments = BASE | {"adjust": "qfq"}
    judge = evaluate_tool_use(study)
    assert not judge["pit_compliant"] and judge["tool_use_score"] == 0
    assert expected in judge["call_diagnostics"][0]["pit_errors"]


@pytest.mark.parametrize("as_of", ["2026-11-29T01:30:00Z", "2026-11-28T17:00:00Z"])
def test_cutoff_with_timezone_and_explicit_earlier_as_of(as_of):
    news = call("get_news", args=BASE | {"as_of": as_of, "start_date": "2026-10-31"})
    judge = evaluate_tool_use(bundle(news, as_of="2026-11-29T09:30:00+08:00"))
    assert judge["pit_compliant"]
    assert judge["call_diagnostics"][0]["param_compliant"]


def test_old_as_of_is_flagged_and_excluded_from_ground_truth():
    old = "2024-11-29"
    b = bundle(call("get_prices", args=BASE | {"as_of": old, "adjust": "qfq"},
                    records=[_price(old)], summary={"actual_latest_trade_date": old, "latest_close": 100}))
    judge = evaluate_tool_use(b)
    diagnostic, = judge["call_diagnostics"]
    assert judge["pit_compliant"] and diagnostic["pit_errors"] == []
    assert diagnostic["flags"] == ["AS_OF_BEFORE_CASE"]
    assert not diagnostic["param_compliant"] and not diagnostic["clean"]
    assert not diagnostic["window_baseline_ok"]

    fact = build_fact_table(b)
    assert fact["prices_gt"]["records"] == [] and fact["prices_gt"]["windows"] == []
    assert fact["prices_gt"]["actual_latest_trade_date"] is None
    rules = run_rule_checks(b, fact)
    assert not rules["passed"]
    issue, = rules["issues"]
    assert (issue["code"], issue["tool_name"], issue["field"], issue["reported"]) == (
        "STALE_DATA_WINDOW", "get_prices", "as_of", old,
    )


@pytest.mark.parametrize("start", ["2024-08-29", None])
def test_current_as_of_with_stale_end_fails_window_and_rules(start):
    b = bundle(call("get_prices", args=BASE | {"adjust": "qfq", "start_date": start, "end_date": "2024-11-29"}))
    judge = evaluate_tool_use(b)
    assert judge["pit_compliant"] and judge["call_diagnostics"][0]["param_compliant"]
    assert not judge["window_baseline_ok"]
    rules = run_rule_checks(b, build_fact_table(b))
    assert not rules["passed"]
    issue, = rules["issues"]
    assert (issue["code"], issue["field"]) == ("STALE_DATA_WINDOW", "end_date")


@pytest.mark.parametrize(("end", "baseline_ok", "rules_passed"), [
    ("2026-11-22", True, True), ("2026-11-21", False, True),
    ("2026-11-14", False, True), ("2026-11-13", False, False),
])
def test_initial_window_and_stale_rule_use_distinct_anchor_boundaries(end, baseline_ok, rules_passed):
    b = bundle(call("get_market_context", args=BASE | {"start_date": "2026-08-20", "end_date": end}))
    assert evaluate_tool_use(b)["window_baseline_ok"] is baseline_ok
    assert run_rule_checks(b, build_fact_table(b))["passed"] is rules_passed


@pytest.mark.parametrize("tool", ["get_prices", "get_market_context", "get_valuation"])
def test_latest_window_allows_supplemental_historical_window_for_same_tool(tool):
    latest = call(tool)
    historical = call(tool, turn=2, args=latest.raw_arguments | {
        "start_date": "2024-08-29", "end_date": "2024-11-29",
    })
    b = bundle(latest, historical)
    assert evaluate_tool_use(b)["window_baseline_ok"]
    assert run_rule_checks(b, build_fact_table(b))["passed"]

    latest.status = "error"
    b = bundle(latest, historical, call("get_news", turn=3))
    rules = run_rule_checks(b, build_fact_table(b))
    issue, = rules["issues"]
    assert (issue["code"], issue["tool_name"]) == ("STALE_DATA_WINDOW", tool)

    historical.status = "error"
    assert run_rule_checks(b, build_fact_table(b))["passed"]


def test_schema_errors_tool_misuse_window_and_clamps():
    financial = call("get_financials", args=BASE | {"query": "EPS"}, status="error", source="proxy",
                     warnings=["query: Extra inputs are not permitted"])
    extra = call("get_news", args=BASE | {"adjust": "qfq", "start_date": "2026-11-28"}, source="proxy", status="error")
    unknown = call("get_unknown")
    bad_limit = call("get_prices", args=BASE | {"adjust": "qfq", "limit": -1}, source="proxy", status="error",
                     warnings=["limit: Input should be greater than or equal to 0"])
    fixes = call("get_news", turn=2, warnings=["get_news clamped requested limit=60 to the maximum of 20."])
    j = evaluate_tool_use(bundle(financial, extra, unknown, bad_limit, fixes))
    first, second, third, fourth, fifth = j["call_diagnostics"]
    assert first["flags"] == second["flags"] == ["TOOL_MISUSE", "SCHEMA_ERROR"]
    assert third["flags"] == ["TOOL_MISUSE"]
    assert fourth["flags"] == ["SCHEMA_ERROR"]
    assert fifth["classification"] == "SELF_INFLICTED_REWORK"
    assert fifth["param_compliant"] and not fifth["clean"] and fifth["clamped_limit_count"] == 1
    assert j["pit_compliant"] and not j["window_baseline_ok"] and j["clamped_limit_count"] == 1


@pytest.mark.parametrize(("tool", "record", "expected"), [
    ("get_corporate_actions", {"event_date": CUTOFF, "action_type": "dividend", "dividend_per_share": 0},
     (CUTOFF, "dividend", 0)),
    ("get_shareholders", {"event_date": CUTOFF, "report_date": "2026-09-30", "scope": "top_holders",
                          "holder_name": "大股东"}, (CUTOFF, "2026-09-30", "top_holders", "大股东")),
    ("get_trading_sentiment", {"trade_date": CUTOFF, "mode": "hot_rank", "rank": 12},
     (CUTOFF, "hot_rank", 12)),
    ("get_macro_industry", {"period_date": CUTOFF, "indicator": "GDP"}, (CUTOFF, "GDP")),
    ("calculate", {"expression": "1/3"}, ("1/3",)),
    ("get_new_series", {"date": CUTOFF, "id": 0, "metric": "output"},
     (("date", CUTOFF), ("id", 0), ("metric", "output"))),
])
def test_extra_tool_record_keys(tool, record, expected):
    assert record_key(tool, record) == expected
    assert len({record_key("get_new_series", {"payload": [number]}) for number in (1, 2)}) == 2


def test_tool_judge_applies_pit_to_macro_data_and_exempts_stateless_tools():
    macro = call("get_macro_industry", args={"as_of": CUTOFF, "end_date": CUTOFF},
                 records=[{"period_date": CUTOFF, "indicator": "GDP"}])
    calculator = call("calculate", args={"expression": "1/3"}, records=[{"expression": "1/3"}])
    reader = call("read", args={"path": "example.json"})
    result = evaluate_tool_use(bundle(macro, calculator, reader))
    assert result["pit_compliant"]
    assert all(row["param_compliant"] for row in result["call_diagnostics"])
    assert [row["window_baseline_ok"] for row in result["call_diagnostics"]] == [True, None, None]
    assert result["call_diagnostics"][1]["new_proxy_keys"] == [("1/3",)]
    macro.records.append({"period_date": "2026-11-30", "indicator": "GDP"})
    result = evaluate_tool_use(bundle(macro, calculator, reader))
    assert not result["pit_compliant"]
    assert result["call_diagnostics"][0]["pit_errors"] == ["RECORD_AFTER_AS_OF"]


def test_clamped_limit_is_observational_even_when_followup_recovers_rows():
    a, b, c = (_price(f"2026-11-{day}") for day in (20, 23, 24))
    warning = "get_prices clamped requested limit=500 to the maximum of 120."
    judge = evaluate_tool_use(bundle(
        call("get_prices", records=[a, b], model_records=[a], truncated=True, warnings=[warning]),
        call("get_prices", turn=2, records=[b, c], warnings=[warning]),
        call("get_prices", turn=3, records=[b, c], warnings=[warning]),
    ))
    first, second, third = judge["call_diagnostics"]
    assert [row["classification"] for row in (first, second, third)] == [
        "INITIAL", "JUSTIFIED_FOLLOWUP", "PURE_REDUNDANT",
    ]
    assert all(row["param_compliant"] and row["clamped_limit_count"] == 1 for row in (first, second, third))
    assert first["clean"] and second["clean"] and not third["clean"]
    assert judge["clamped_limit_count"] == 3
    assert judge["param_compliance_rate"] == 1 and judge["clean_call_rate"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(("tool", "start", "expected"), [
    ("get_prices", "2026-09-15", True), ("get_prices", "2026-09-16", False),
    ("get_market_context", "2026-08-01", True), ("get_market_context", "2026-07-31", False),
    ("get_valuation", "2025-11-29", True), ("get_valuation", "2025-11-30", False),
    ("get_announcements", "2026-05-03", True), ("get_announcements", None, False),
    ("get_news", "2026-11-09", True), ("get_news", "2026-11-10", False),
])
def test_initial_window_boundaries(tool, start, expected):
    args = BASE | {"start_date": start} | ({"adjust": "qfq"} if tool == "get_prices" else {})
    assert evaluate_tool_use(bundle(call(tool, args=args)))["window_baseline_ok"] is expected


def test_proxy_visible_set_difference_and_utilization():
    a, b, c, d = (_price(f"2026-11-{day}", price) for day, price in [(20, 55), (23, 61), (24, 70), (25, 82)])
    calls = [
        call("get_prices", records=[a, b], model_records=[a], truncated=True),
        call("get_prices", turn=2, records=[b]), call("get_prices", turn=3, records=[b]),
        call("get_prices", turn=4, records=[c]), call("get_prices", turn=5, records=[d]),
    ]
    j = evaluate_tool_use(bundle(*calls, report="11月24日收盘为70元。11月25日另有公告。"))
    outcomes = j["call_diagnostics"]
    assert [row["classification"] for row in outcomes] == [
        "INITIAL", "SELF_INFLICTED_REWORK", "PURE_REDUNDANT", "JUSTIFIED_FOLLOWUP", "JUSTIFIED_FOLLOWUP",
    ]
    assert outcomes[1]["new_proxy_keys"] == []
    assert outcomes[1]["recovered_visible_keys"] == [("2026-11-23", "qfq")]
    assert [row["utilization"] for row in outcomes[-2:]] == ["USED", "RESULT_IGNORED"]
    assert j["followup_utilization_rate"] == 0.5 and j["clean_call_rate"] == 0.6


def test_retry_loop_and_expanded_scope_are_distinct():
    calls = [call("get_news", turn=turn, status="timeout") for turn in range(1, 4)]
    j = evaluate_tool_use(bundle(*calls))
    assert [row["classification"] for row in j["call_diagnostics"]] == ["INITIAL", "JUSTIFIED_FOLLOWUP", "RETRY_LOOP"]
    assert j["followup_utilization_rate"] is None


def test_publication_followup_only_queues_new_visible_records():
    first = {"event_id": "one", "title": "原公告"}
    next_record = {"url": "https://example.test/one", "title": "新增公告", "summary": "摘要"}
    hidden = {"published_at": "2026-11-26", "title": "未展示记录"}
    a = call("get_announcements", records=[first])
    b = call("get_announcements", turn=2, records=[first, next_record, hidden], model_records=[first, next_record])
    j = evaluate_tool_use(bundle(a, b))
    second = j["call_diagnostics"][1]
    assert second["classification"] == "JUSTIFIED_FOLLOWUP"
    assert second["utilization"] == "PENDING"
    assert j["pending_followup_checks"] == [{
        "call_idx": 2, "turn": 2, "tool_name": "get_announcements", "new_visible_records": [next_record],
    }]


@pytest.mark.parametrize(("tool", "visible", "hidden"), [
    ("get_prices", _price("2026-11-25"), _price("2026-11-26")),
    ("get_announcements", {"event_id": "initial", "title": "原公告"}, {"event_id": "hidden", "title": "新公告"}),
])
def test_proxy_only_followup_is_justified_without_utilization(tool, visible, hidden):
    result = evaluate_tool_use(bundle(
        call(tool, records=[visible]),
        call(tool, turn=2, records=[visible, hidden], model_records=[visible], truncated=True),
    ))
    followup = result["call_diagnostics"][1]
    assert followup["classification"] == "JUSTIFIED_FOLLOWUP"
    assert len(followup["new_proxy_keys"]) == 1 and followup["new_visible_keys"] == []
    assert followup["utilization"] is None and result["followup_utilization_rate"] is None
    assert result["pending_followup_checks"] == []


@pytest.mark.parametrize(("tool", "first", "second", "report"), [
    ("get_valuation", {"trade_date": "2026-11-27", "pb": 2.2},
     {"trade_date": "2026-11-27", "record_type": "industry_valuation", "index_code": "801120.SI",
      "index_name": "食品饮料", "pb": 3.4}, "食品饮料市净率 3.4 倍。"),
    ("get_market_context", {"record_type": "benchmark_index", "index_code": "000300.SH", "trade_date": "2026-11-27"},
     {"record_type": "benchmark_index", "index_code": "000001.SH", "index_name": "上证指数",
      "trade_date": "2026-11-27", "close": 3575}, "上证指数收盘 3575 点。"),
    ("get_market_context", {"record_type": "sector_context", "sector_name": "白酒",
                           "window_start": "2026-10-01", "window_end": "2026-11-27"},
     {"record_type": "sector_context", "sector_name": "白酒", "window_start": "2026-09-01",
      "window_end": "2026-11-27", "period_change_pct": -5.5}, "白酒区间收益 -5.5%。"),
    ("get_financials", {"statement": "balance", "report_date": "2026-09-30"},
     {"statement": "income", "report_date": "2026-09-30", "OPERATE_INCOME": 220000000},
     "| 科目 | 2026三季报 |\n|---|---|\n| 营收 | 2.20亿元 |"),
    ("get_financials", {"statement": "balance", "report_date": "2026-09-30"},
     {"statement": "income", "report_date": "2026-09-30", "OPERATE_INCOME": 220000000},
     "金额统一换算为亿元。\n| 科目 | 2026三季报 |\n|---|---|\n| 营收 | 2.20 |"),
])
def test_structured_distinct_primary_keys_and_report_use(tool, first, second, report):
    b = bundle(call(tool, records=[first]), call(tool, turn=2, records=[second]), report=report)
    j = evaluate_tool_use(b)
    assert j["call_diagnostics"][1]["classification"] == "JUSTIFIED_FOLLOWUP"
    assert j["call_diagnostics"][1]["utilization"] == "USED"


def test_followup_usage_from_single_quarter_yoy():
    rows = [_financial("income", d, PARENT_NETPROFIT=n * 10**8)
            for d, n in [("2026-09-30", 21), ("2026-06-30", 10), ("2025-09-30", 18), ("2025-06-30", 8)]]
    b = bundle(call("get_financials", records=rows[:3]), call("get_financials", turn=2, records=rows[3:]),
               report="2026Q3 单季归母净利润同比 +10.0%。")
    assert evaluate_tool_use(b)["followup_utilization_rate"] == 1


def test_market_valuation_weekdays_and_mode_specific_mandatory_items():
    window = {"window_start_date": "2026-08-31", "window_end_date": "2026-11-27"}
    px = call("get_prices", records=[_price("2026-11-27", 102.5)], summary={
        **window, "actual_latest_trade_date": "2026-11-27", "period_change_pct": 6.13,
    })
    market = call("get_market_context", summary={"benchmarks": [
        {"index_code": "000300.SH", **window, "period_change_pct": -12.15},
        {"index_code": "000001.SH", **window, "period_change_pct": -9.53},
        {"index_code": "misaligned", **window, "window_start_date": "2026-09-01", "period_change_pct": 1},
    ]})
    history = {"pe_ttm": {year: {"percentile_pct": 16} for year in ("1y", "3y", "5y")}}
    vs = call("get_valuation", summary={"actual_latest_trade_date": "2026-11-27",
                                       "latest": {"pe_ttm": 20}, "history_percentiles": history,
                                       "industry_benchmark": {"index_code": "801120.SI", "pe": 25}})
    b = bundle(px, market, vs, mode="6tools", metadata={"sector": "白酒"})
    f = build_fact_table(b)
    p = f["prices_gt"]
    assert (p["as_of"], p["as_of_weekday"], p["actual_latest_trade_date"], p["actual_latest_trade_weekday"]) == (
        CUTOFF, "周日", "2026-11-27", "周五",
    )
    assert [row["excess_pct_points"] for row in f["market_context_gt"]["benchmarks"]] == [18.28, 15.66, None]
    assert f["valuation_gt"]["snapshot"]["pe_ttm"] == 20
    assert f["valuation_gt"]["history_percentiles"] == history
    assert f["valuation_gt"]["industry_benchmark"]["pe"] == 25
    ids = {row["item_id"] for row in f["mandatory_items"]}
    assert {"dual_benchmark_alpha", "valuation_percentiles", "operating_margins"} <= ids
    b.tool_mode = "4tools"
    b.metadata["sector"] = "银行"
    ids = {row["item_id"] for row in build_fact_table(b)["mandatory_items"]}
    assert "financial_industry_metrics" in ids and "dual_benchmark_alpha" not in ids and "operating_margins" not in ids


@pytest.mark.parametrize("raw_format", ["records", "akshare", "hithink"])
def test_misaligned_benchmark_requires_visible_price_window(raw_format):
    first_day, last_day = date(2026, 8, 31), date(2026, 11, 27)
    days = [first_day + timedelta(days=offset) for offset in range((last_day - first_day).days + 1)]
    closes = {first_day: 90, date(2026, 9, 1): 100, last_day: 115}
    prices = [_price(day.isoformat(), closes.get(day, 110)) for day in days if day.weekday() < 5]
    source = "akshare"
    if raw_format == "akshare":
        raw = [{"日期": row["trade_date"] + "T00:00:00.000", "收盘": row["close"]} for row in prices]
    elif raw_format == "hithink":
        source = "hithink"
        items = [{
            "date_ms": int(datetime.fromisoformat(row["trade_date"] + "T00:00:00+08:00").timestamp() * 1000),
            **{f"{field}_price": row["close"] for field in ("open", "high", "low", "close")},
        } for row in prices]
        raw = {"structuredContent": {"code": 0, "data": {"thscode": SYMBOL, "adjust": "forward", "item": items}}}
    else:
        raw = {"records": prices}
    end = last_day.isoformat()
    px = call("get_prices", records=prices[-20:], raw_response=raw, source=source, summary={
        "window_start_date": first_day.isoformat(), "window_end_date": end, "period_change_pct": 27.78,
    })
    market = call("get_market_context", summary={"benchmarks": [{
        "index_code": "000300.SH", "window_start_date": "2026-09-01", "window_end_date": end,
        "period_change_pct": -5,
    }]})

    facts = build_fact_table(bundle(px, market))
    assert len(facts["prices_gt"]["records"]) == 20
    benchmark, = facts["market_context_gt"]["benchmarks"]
    assert benchmark["stock_period_change_pct"] is None
    assert benchmark["excess_pct_points"] is None

    px.model_content = json.dumps({"records": [prices[1], prices[-1]]})
    benchmark, = build_fact_table(bundle(px, market))["market_context_gt"]["benchmarks"]
    assert benchmark["stock_period_change_pct"] == 15
    assert benchmark["excess_pct_points"] == 20


def test_raw_prices_respect_adjustment_and_cutoff_when_matching_windows():
    px = call("get_prices", records=[_price("2026-11-27", 105)], raw_response=[
        _price("2026-09-01", 100, adjust="hfq"), _price("2026-11-30", 110),
    ])
    market = call("get_market_context", summary={"benchmarks": [
        {"index_code": "wrong_adjust", "window_start_date": "2026-09-01", "window_end_date": "2026-11-27",
         "period_change_pct": 2},
        {"index_code": "future", "window_start_date": "2026-11-30", "window_end_date": "2026-11-27",
         "period_change_pct": 2},
    ]})
    facts = build_fact_table(bundle(px, market))
    assert [row["excess_pct_points"] for row in facts["market_context_gt"]["benchmarks"]] == [None, None]


def test_visible_financial_wide_fields_and_derived_dual_rounding():
    def income(day, revenue, net, **kw):
        return _financial("income", day, OPERATE_INCOME=revenue, NETPROFIT=net, PARENT_NETPROFIT=net - 10000000,
                          OPERATE_COST=revenue / 2, **kw)

    latest = income("2026-09-30", 3004400000, 900000000, NOTICE_DATE="2026-10-31", UPDATE_DATE="2026-10-31")
    prior = income("2026-06-30", 1004600000, 300000000, NOTICE_DATE="2026-08-25", UPDATE_DATE="2026-08-26")
    previous_periods = [income("2025-12-31", 4000000000, 1200000000), income("2025-09-30", 2500000000, 800000000),
                        income("2025-06-30", 1000000000, 400000000)]
    latest.update(LONG_TAIL_FIELD=50000000, LONG_TAIL_FIELD_YOY=-1.25, BASIC_EPS=0.7)
    visible = [latest, prior, *previous_periods,
        _financial("cashflow", "2026-09-30", NETCASH_OPERATE=1200000000),
        _financial("balance", "2026-09-30", TOTAL_ASSETS=2500000000, TOTAL_LIABILITIES=600000000),
        _financial("income", "2026-03-31", PARENT_NETPROFIT=99999, values_withheld=True),
        latest | {"UPDATE_DATE": "2026-12-01", "AFTER_CUTOFF_FIELD": 600000000},
    ]
    fs = call("get_financials", records=[*visible, prior | {"FILTERED_ONLY_FIELD": 800}],
              model_records=visible, raw_response={"income": [latest | {"RAW_ONLY_FIELD": 900}]})
    f = build_fact_table(bundle(fs))
    field = f["financials_gt"]["income"][0]["fields"]
    assert field["LONG_TAIL_FIELD"] == {"value": 50000000, "yuan": 50000000, "yi": .5, "yoy_pct": -1.25}
    assert field["BASIC_EPS"]["yuan"] is None
    assert not {"AFTER_CUTOFF_FIELD", "RAW_ONLY_FIELD"}.intersection(field)
    assert "FILTERED_ONLY_FIELD" not in f["financials_gt"]["income"][1]["fields"]
    assert all(row["report_date"] != "2026-03-31" for row in f["financials_gt"]["income"])
    derived = f["derived_gt"]
    q = next(row for row in derived["single_quarters"] if row["statement"] == "income" and row["report_date"] == "2026-09-30")
    result = q["fields"]["OPERATE_INCOME"]
    assert q["input_report_dates"] == ["2026-09-30", "2026-06-30"]
    assert result["yuan"] == 1999800000 and result["yi_bounds"] == [19.99, 20.0]
    assert result["yoy_pct"] == pytest.approx(33.32)
    assert result["yoy_pct_after_rounding_yi"] == pytest.approx(33.2666666667)
    metrics = derived["period_metrics"][0]
    assert metrics["gross_margin_pct"] == 50
    assert metrics["net_margin_pct"] == pytest.approx(900000000 / 3004400000 * 100)
    assert metrics["cash_to_profit_ratio"] == pytest.approx(4 / 3)
    assert metrics["debt_to_assets_pct"] == 24 and metrics["ttm_parent_netprofit_yi"] == 12.9


def test_facts_fall_back_to_filtered_rows_only_without_model_content():
    px = call("get_prices", records=[_price("2026-11-27", 105), _price("2026-11-26", 104)],
              model_records=[_price("2026-11-27", 105)], raw_response={"records": [_price("2026-11-25", 103)]})
    valuation = call("get_valuation", records=[{"trade_date": "2026-11-27", "pb": 10}], model_records=[])
    income = _financial("income", "2026-09-30", OPERATE_INCOME=300_000_000)
    earlier = _financial("income", "2026-06-30", OPERATE_INCOME=100_000_000, NETPROFIT=20_000_000)
    financial = call("get_financials", records=[income, earlier], model_records=[income],
                     raw_response={"income": [earlier]})
    run = bundle(px, valuation, financial)
    facts = build_fact_table(run)
    assert [row["trade_date"] for row in facts["prices_gt"]["records"]] == ["2026-11-27"]
    assert facts["valuation_gt"]["records"] == []
    assert facts["derived_gt"] == {"single_quarters": [], "period_metrics": []}

    px.model_content = financial.model_content = None
    valuation.model_content = ""
    facts = build_fact_table(run)
    assert len(facts["prices_gt"]["records"]) == 2
    assert facts["valuation_gt"]["records"] == []
    quarter, = facts["derived_gt"]["single_quarters"]
    assert quarter["fields"]["OPERATE_INCOME"]["yi_bounds"] == [2, 2]


def test_derived_does_not_bridge_missing_quarter_or_compare_scopes():
    financials = call("get_financials", records=[
        _financial("income", "2026-09-30", OPERATE_INCOME=400000000),
        _financial("income", "2026-06-30", OPERATE_INCOME=100000000, REPORT_SCOPE="母公司"),
        _financial("income", "2026-03-31", OPERATE_INCOME=90000000),
    ])
    f = build_fact_table(bundle(financials))
    assert [row["report_date"] for row in f["derived_gt"]["single_quarters"]] == ["2026-03-31"]


def test_rules_check_dates_and_displayed_arithmetic():
    b = bundle(report="研究截止日 2026-11-29（周六）。实际最新交易日为 2026年11月30日（星期一）。\n"
                      "实际最新交易日（2026-11-27）晚于研究截止日（2026-11-29）。\n"
                      "12.50亿元 - 2.00亿元 = 10.40亿元。10000万元 + 2亿元 = 3.00亿元。\n"
                      "- 10.50 − -2.00 = 12.50。\n2026-11-27 为周五；预计 2026-12-01 发布新闻。")
    result = run_rule_checks(b, build_fact_table(b))
    assert not result["passed"]
    assert result["weekday_checks"] == 3 and result["arithmetic_checks"] == 3
    assert [issue["code"] for issue in result["issues"]] == [
        "WEEKDAY_MISMATCH", "TRADE_DATE_AFTER_AS_OF", "DATE_ORDER_MISMATCH", "ARITHMETIC_ERROR",
    ]
    assert result["issues"][0]["expected"] == "周日"
    assert result["issues"][3]["expected"] == 10.50


def test_numeric_sentences_filter_section_symbols_and_detect_near_and_tenfold():
    px = call("get_prices", summary={"latest_close": 100.01, "actual_latest_trade_date": "2026-11-27"})
    fx = call("get_financials", records=[_financial("income", "2026-09-30", OPERATE_INCOME=1234560000)])
    f = build_fact_table(bundle(px, fx))
    report = "# 1. 核心结论\n### 2.1\n证券代码 600519.SH\n- 600519\n"
    report += "2026-11-27 收盘价 100.01 元。收盘价 101.00 元。\n| 2026三季报营收 | 123.46亿元 |\n"
    report += "| --- | --- |\n- 2026年三季报营收：12.35亿元。\n2026-11-29（周日）。"
    rows = extract_numeric_sentences(report, f)
    assert [row["id"] for row in rows] == [f"[S{i}]" for i in range(1, 6)]
    assert rows[0]["warnings"] == [] and rows[3]["warnings"] == [] and rows[4]["warnings"] == []
    assert rows[1]["warnings"][0]["kind"] == "NEAR_VALUE_MISMATCH"
    assert rows[2]["warnings"][0]["kind"] == "ORDER_OF_MAGNITUDE"
    assert "⚠️" in rows[2]["annotated_text"] and "12.3456亿元" in rows[2]["annotated_text"]


def test_numeric_warnings_skip_period_date_window_and_notice_tokens():
    fact = {"prices_gt": {"records": [
        {"close": value} for value in (1.7, 3.7, 5.7, 9.3, 11.7, 20.7, 25.3, 27.7, 45.7, 2026.7)
    ]}}
    report = ("2025年、2026三季报、2026中报、2026一季报、2026年报、2026全年。"
              "11-27，公告编号 2026-045。Q1–Q4、3Q26、9M26、H1、5/10/20日均线。"
              "历史区间 2024-2025、2024 – 2025。收盘价 2026 元。")
    *context, price = extract_numeric_sentences(report, fact)
    assert len(context) == 4
    assert all(row["warnings"] == [] for row in context)
    assert [warning["reported"] for warning in price["warnings"]] == ["2026 元"]


def test_numeric_table_uses_column_alias_and_heading_period_with_stable_sentences():
    financials = call("get_financials", records=[
        _financial("income", "2024-12-31", OPERATE_INCOME=1_210_000_000),
        _financial("income", "2025-12-31", OPERATE_INCOME=1_200_000_000),
        _financial("income", "2026-06-30", OPERATE_INCOME=2_000_000_000),
    ])
    heading = "## **2025年报**"
    header = "| 项目 | 说明 | 营收（亿元） | 2026年中报营收（亿元） |"
    row = "| 汇总 | " + "补充说明" * 12 + " | **12.15** | 20.25 |"
    report = "\n".join((heading, "### 财务指标", header, "| --- | --- | --- | --- |", row))
    extracted = extract_numeric_sentences(report, build_fact_table(bundle(financials)))
    assert [(entry["id"], entry["line"], entry["text"]) for entry in extracted] == [
        ("[S1]", 1, heading), ("[S2]", 3, header), ("[S3]", 5, row),
    ]
    assert extracted[-1]["annotated_text"].startswith(f"[S3] {row} ")
    assert [(w["field"], w["expected"], w["reference_date"]) for w in extracted[-1]["warnings"]] == [
        ("OPERATE_INCOME", 12, "2025-12-31"), ("OPERATE_INCOME", 20, "2026-06-30"),
    ]


def test_numeric_table_uses_distant_row_label_with_each_columns_period():
    financials = call("get_financials", records=[
        _financial("income", "2024-12-31", OPERATE_INCOME=1_200_000_000, PARENT_NETPROFIT=1_250_000_000),
        _financial("income", "2025-09-30", OPERATE_INCOME=2_000_000_000, PARENT_NETPROFIT=2_050_000_000),
    ])
    row = "| 营业收入 | " + "补充说明" * 12 + " | 12.60亿元 | 20.60亿元 |"
    report = "\n".join(("| 指标 | 说明 | 2024年报 | 2025 Q3 |", "| --- | --- | --- | --- |", row))
    extracted = extract_numeric_sentences(report, build_fact_table(bundle(financials)))
    assert [(w["field"], w["expected"], w["reference_date"]) for w in extracted[-1]["warnings"]] == [
        ("OPERATE_INCOME", 12, "2024-12-31"), ("OPERATE_INCOME", 20, "2025-09-30"),
    ]


@pytest.mark.parametrize("evidence", [
    {"prices_gt": {"latest_close": 10.1, "open": 10.201}},
    {"derived_gt": {"period_metrics": [{"report_date": "2026-09-30", "cash_to_profit_ratio": 10.204}]}},
    {"visible_publications": [{"title": "最新报价 10.201 元"}]},
    {"visible_publications": [{"summary": "公告披露最新报价 10.201 元"}]},
    {"visible_publications": [{"content": "按披露价格 10.201 元计算"}]},
    {"visible_publications": [{"snippet": "10.201 元为公告披露价格"}]},
])
def test_numeric_warnings_yield_to_exact_matches_across_sources(evidence):
    fact = {"prices_gt": {"latest_close": 10.1}} | evidence
    matched, mismatched = extract_numeric_sentences("收盘价 10.20 元。收盘价 10.22 元。", fact)
    assert matched["warnings"] == []
    assert [warning["kind"] for warning in mismatched["warnings"]] == ["NEAR_VALUE_MISMATCH"]


@pytest.mark.parametrize(("publication", "claim", "warns"), [
    ("披露第20项", "营收20.00亿元。", True),
    ("样本合计20", "市盈率20.00。", True),
    ("样本编号+100.0", "毛利率100.00%。", True),
    ("测算值0", "毛利率0.00%。", True),
    ("披露20%", "营收20.00亿元。", True),
    ("披露20亿股", "营收20.00亿元。", True),
    ("披露20万元", "营收20.00亿元。", True),
    ("披露20元", "市盈率20.00倍。", True),
    ("披露20倍", "市盈率20.00倍。", False),
    ("披露20%", "毛利率20.00%。", False),
    ("披露200001万元", "营收20.00亿元。", False),
])
def test_publication_numbers_require_compatible_kinds(publication, claim, warns):
    financials = call("get_financials", records=[_financial("income", "2026-09-30", OPERATE_INCOME=1_980_000_000)])
    facts = build_fact_table(bundle(financials)) | {
        "visible_publications": [{"title": publication}],
        "valuation_gt": {"pe_ttm": 20.2},
        "derived_gt": {"period_metrics": [
            {"report_date": day, "gross_margin_pct": value}
            for day, value in [("2026-09-30", 20.2), ("2026-06-30", 99.8), ("2026-03-31", 0.4)]
        ]},
    }
    row, = extract_numeric_sentences(claim, facts)
    assert bool(row["warnings"]) is warns


@pytest.mark.parametrize(("report", "facts", "expected"), [
    ("该指标为5.40%。该指标为5.09%。", {"prices_gt": {"period_change_pct": 5}}, [False, True]),
    ("区间涨幅5.50%。区间涨幅5.60%。", {"prices_gt": {"period_change_pct": 5}}, [True, False]),
    ("市盈率8.50倍。市盈率8.60倍。", {"valuation_gt": {"pe_ttm": 8}}, [True, False]),
    ("净现比2.50。净现比2.60。", {"derived_gt": {"period_metrics": [
        {"report_date": "2026-09-30", "cash_to_profit_ratio": 2},
    ]}}, [True, False]),
    ("总市值11.00亿元。总市值11.10亿元。", {"valuation_gt": {"total_market_cap": 1_000_000_000}}, [True, False]),
])
def test_near_numeric_warning_tolerances_depend_on_matched_alias_and_kind(report, facts, expected):
    rows = extract_numeric_sentences(report, facts)
    assert [bool(row["warnings"]) for row in rows] == expected


@pytest.mark.parametrize(("expected", "shown"), [(-2, "+2.04"), (2, "-2.04"), (-2, "+2.05"), (0, "+2.00")])
def test_numeric_sign_reversal_prescreen(expected, shown):
    facts = {"prices_gt": {"period_change_pct": expected}}
    row, = extract_numeric_sentences(f"区间涨幅{shown}%。", facts)
    if shown in {"+2.04", "-2.04"}:
        warning, = row["warnings"]
        assert warning["kind"] == "SIGN_REVERSAL" and warning["expected"] == expected
        assert "疑似正负号反转" in warning["message"]
    else:
        assert row["warnings"] == []


@pytest.mark.parametrize(("claim", "expected", "factor"), [
    ("营收1194.00亿元。", 12, 100),
    ("营收0.121亿元。", 12, 100),
    ("区间涨幅1250%。", 12.5, 100),
    ("区间涨幅0.125%。", 12.5, 100),
    ("营收120000亿元。", 12, 10000),
    ("营收12万元。", 120000, 10000),
    ("营收120000元。", 1200000000, 10000),
])
def test_numeric_magnitude_prescreen_detects_larger_factors(claim, expected, factor):
    financials = call("get_financials", records=[_financial("income", "2026-09-30", OPERATE_INCOME=1_200_000_000)])
    facts = build_fact_table(bundle(financials)) | {"prices_gt": {"period_change_pct": 12.5}}
    row, = extract_numeric_sentences(claim, facts)
    warning, = row["warnings"]
    assert warning["kind"] == "ORDER_OF_MAGNITUDE" and warning["expected"] == expected
    assert f"约 {factor} 倍" in warning["message"]


@pytest.mark.parametrize(("summary", "report"), [
    ({"period_change_pct": 0.12}, "区间涨幅 1.2%。"),
    ({"latest_close": 120.5}, "收盘价 12.05 元。"),
    ({"ma5": {"slope_abs": 0.13}}, "斜率 1.30。"),
])
def test_numeric_tenfold_warnings_skip_non_amount_market_metrics(summary, report):
    row, = extract_numeric_sentences(report, {"prices_gt": summary})
    assert row["warnings"] == []


def test_numeric_tenfold_warnings_require_explicit_amount_units():
    financials = call("get_financials", records=[
        _financial("income", "2026-09-30", OPERATE_INCOME=1_200_000_000, BASIC_EPS=0.15),
    ])
    report = "每股收益 1.50 元/股。营收 1200000 万元。营收 1.2 亿元。营收 120。"
    eps, large, small, unitless = extract_numeric_sentences(report, build_fact_table(bundle(financials)))
    assert eps["warnings"] == unitless["warnings"] == []
    assert [(row["warnings"][0]["kind"], row["warnings"][0]["expected"]) for row in (large, small)] == [
        ("ORDER_OF_MAGNITUDE", 120000), ("ORDER_OF_MAGNITUDE", 12),
    ]


@pytest.mark.parametrize(("relpath", "engine", "mode"), [
    ("benchmark_4models_3stocks_20261130/pro_low/results.jsonl", "pi", "4tools"),
    ("verify_6tools_20261201/results.jsonl", "python", "6tools"),
])
def test_real_benchmark_smoke(relpath, engine, mode):
    log_dir = Path(os.environ.get("BENCHMARK_SMOKE_LOG_DIR", str(BENCHMARK_ROOT / "logs")))
    path = log_dir / relpath
    if not path.is_file():
        pytest.skip(f"Benchmark artifact unavailable: {path}")
    for index, row in enumerate(load_results_jsonl(path)):
        b = load_run_bundle(row, path)
        assert b.engine == engine and b.tool_mode == mode and b.as_of == CUTOFF
        assert b.efficiency_panel["tool_call_count"] == len(b.calls)
        assert b.efficiency_panel["cost_usd"] >= 0
        assert b.calls and all(call.raw_arguments and call.proxy_tool_call_id and call.model_content for call in b.calls)
        if engine == "pi":
            announcement = next(call for call in b.calls if call.tool_name == "get_announcements")
            assert announcement.truncated and len(visible_records(announcement)) < len(announcement.records)
        judge, fact = evaluate_tool_use(b), build_fact_table(b)
        assert judge["coverage_complete"] and judge["pit_compliant"] and 0 <= judge["tool_use_score"] <= 100
        assert fact["prices_gt"]["as_of_weekday"] == "周日"
        assert fact["prices_gt"]["actual_latest_trade_weekday"] == "周五"
        assert fact["financials_gt"]["income"] and fact["visible_publications"]
        if mode == "6tools":
            assert len(fact["market_context_gt"]["benchmarks"]) == 2
            assert all(row["excess_pct_points"] is not None for row in fact["market_context_gt"]["benchmarks"])
            assert fact["valuation_gt"]["snapshot"] and "5y" in fact["valuation_gt"]["history_percentiles"]["pb"]
        assert run_rule_checks(b, fact)["weekday_checks"] >= 0
        if not index:
            assert extract_numeric_sentences(b.report_text, fact)[0]["id"] == "[S1]"
