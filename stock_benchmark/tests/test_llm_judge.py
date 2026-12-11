import asyncio
import json
from contextlib import contextmanager
from copy import deepcopy

import httpx
import pytest

from eval_judge import (
    CallRecord,
    RunBundle,
    build_fact_table,
    build_judge_messages,
    evaluate_tool_use,
    merge_followup_verdicts,
    merge_shard_verdicts,
    parse_judge_response,
    plan_judge_shards,
    run_llm_judge,
    summarize_data_usage,
)
from eval_judge import llm_judge


@pytest.fixture
def inputs():
    bundle = RunBundle(symbol="600519.SH", as_of="2026-11-29", report_text="收盘价100元。营收20亿元。周一发布。")
    fact_table = {
        "prices_gt": {"latest_close": 100},
        "mandatory_items": [
            {"item_id": "price", "description": "收盘价"},
            {"item_id": "revenue", "description": "营收"},
            {"item_id": "margin", "description": "利润率"},
        ],
        "visible_publications": [{"title": "三季报", "summary": "披露营收2亿元"}],
    }
    numeric_sentences = [
        {"id": "[S1]", "text": "收盘价100元。", "warnings": []},
        {"id": "[S2]", "text": "营收20亿元。", "warnings": [{"message": "⚠️ 可能差10倍"}],
         "annotated_text": "[S2] 营收20亿元。 ⚠️ 可能差10倍"},
        {"id": "[S3]", "text": "11月29日为周一。", "warnings": []},
    ]
    rules = {"passed": False, "issues": [{"code": "WEEKDAY_MISMATCH", "message": "⚠️ 应为周日"}]}
    pending = [
        {"call_idx": 4, "tool_name": "get_news", "new_visible_records": [{"title": "营收更新"}]},
        {"call_idx": 5, "tool_name": "get_announcements", "new_visible_records": [{"title": "董事会决议"}]},
    ]
    return bundle, fact_table, numeric_sentences, rules, pending


def _plans(bundle, facts=None, sentences=(), rules=None, pending=(), **options):
    return {shard["shard_id"]: shard["payload"] for shard in plan_judge_shards(
        bundle, facts if facts is not None else build_fact_table(bundle), list(sentences), rules or {},
        list(pending), **options,
    )}


def test_extra_tools_keep_pit_filtered_evidence_and_receive_core_scoped_sentences():
    visible = {"period_date": "2026-11-27", "indicator": "铜价", "value": 77}
    future = {"period_date": "2026-11-30", "indicator": "未来铜价", "value": 99}
    content = json.dumps({"records": [visible, future]}, ensure_ascii=False)
    bundle = RunBundle(as_of="2026-11-29", calls=[
        CallRecord(call_idx=1, tool_name="get_macro_industry", records=[visible, future], model_content=content,
                   summary={"snapshots": [visible, future]}),
        CallRecord(call_idx=2, tool_name="get_future_tool", model_content="可信结果"),
        CallRecord(call_idx=3, tool_name="get_untrusted", proxy_alignment="mismatch"),
        CallRecord(call_idx=4, tool_name="calculate"),
        CallRecord(call_idx=5, tool_name="read"),
    ])
    sentence = {"id": "[S1]", "text": "铜价收盘77元。"}
    facts = build_fact_table(bundle)
    plans = _plans(bundle, facts, sentences=[sentence])
    assert list(plans) == [
        "market", "financials", "publications", "extra:get_macro_industry", "extra:get_future_tool", "contradictions",
    ]
    macro = plans["extra:get_macro_industry"]
    assert macro["numeric_sentences"] == [sentence]
    assert macro["tool_calls"] == []
    assert macro["fact_table"]["extra_tools_gt"]["get_macro_industry"] == [
        {"call_idx": 1, "records": [visible], "summary": {"snapshots": [visible]}},
    ]
    assert plans["extra:get_future_tool"]["tool_calls"][0]["model_content"] == "可信结果"
    _, user = build_judge_messages(bundle, facts, [sentence], {}, [])
    assert json.loads(user["content"])["fact_table"]["extra_tools_gt"] == facts["extra_tools_gt"]


def test_extra_tool_shards_keep_intact_rows_within_budget():
    tool = "get_corporate_actions"
    rows = [{"event_date": "2026-11-27", "title": f"股息 {index}", "dividend_per_share": index}
            for index in range(12)]
    text = json.dumps({"records": rows}, ensure_ascii=False)
    bundle = RunBundle(calls=[CallRecord(call_idx=1, tool_name=tool, model_content=text, records=rows)])
    shards = plan_judge_shards(bundle, build_fact_table(bundle), [], {}, [], shard_budget=250)
    extras = [shard for shard in shards if shard["domain"] == "extra"]
    assert extras[0]["shard_id"] == f"extra:{tool}"
    assert len(extras) > 1 and all(shard["evidence_chars"] <= 250 for shard in extras)
    views = [shard["payload"].get("fact_table", {}).get("extra_tools_gt", {}) for shard in extras]
    assert [row for view in views for call in view.get(tool, []) for row in call["records"]] == rows
    assert "".join(call["model_content"] for shard in extras for call in shard["payload"].get("tool_calls", [])) == text


def test_extra_shard_verdicts_resolve_claims_supported_by_different_tools():
    sentence_id = "[S1]"

    def review(shard, *values):
        return {"shard_id": shard, "parsed": {"track_b": [{
            "id": sentence_id, "verdict": "ERROR",
            "errors": [{"value": value, "label": "UNSUPPORTED_HALLUCINATION"} for value in values],
        }]}}

    result = merge_shard_verdicts([
        review("market", "77元", "99元"),
        review("extra:get_macro_industry", "100元", "99元"),
    ], [], [{"id": sentence_id}], [])
    assert [error["value"] for error in result["track_b"][0]["errors"]] == ["99元"]


def test_light_run_uses_four_shards_with_shared_prefix_and_exact_visible_evidence():
    prefix = ["symbol", "as_of", "tool_mode", "report_text"]
    px = '{"records":[{"trade_date":"2026-11-27","close":100}]}\n'
    finance = "status: ok\nrecords:\n\n### income\n\n|field|2026-09-30|\n|---|---|\n|OPERATE_INCOME|123|"
    announcements = (
        'Warning: truncated output\n{"records":[{"event_id":"1","title":"可见公告","summary":"已显示"...15 chars truncated...'
    )
    bundle = RunBundle(symbol="600519.SH", as_of="2026-11-29", tool_mode="6tools", calls=[
        CallRecord(call_idx=1, tool_name="get_prices", model_content=px, records=[{"close": "FILTERED_PRICE"}],
                   raw_response={"records": [{"close": "RAW_PRICE"}]}),
        CallRecord(call_idx=2, tool_name="get_financials", model_content=finance, records=[{"value": "CLIPPED_FIN"}],
                   raw_response={"income": [{"value": "RAW_FIN"}]}),
        CallRecord(call_idx=3, tool_name="get_announcements", model_content=announcements,
                   records=[{"title": "CLIPPED_PUBLICATION"}], raw_response={"records": [{"title": "RAW_PUB"}]}),
        CallRecord(call_idx=4, tool_name="get_news", model_content="UNTRUSTED", proxy_alignment="mismatch"),
    ], report_text="| 日期 | 收盘价 |\n| --- | --- |\n| 2026-11-27 | 100 |")
    sentences = [
        {"id": "[S1]", "line": 3, "text": "| 2026-11-27 | 100 |"},
        {"id": "[S2]", "text": "营收123元。"},
        {"id": "[S3]", "text": "公告谈到3个项目。"},
        {"id": "[S4]", "text": "是15.2。"},
        {"id": "[S5]", "text": "公告称股价涨了15%。"},
        {"id": "[S6]", "text": "比预期高3倍。", "warnings": [{"field": "OPERATE_INCOME", "message": "⚠️ 营收待核"}]},
    ]
    rules = {"passed": True}
    plans = _plans(bundle, sentences=sentences, rules=rules)
    assert list(plans) == ["market", "financials", "publications", "contradictions"]
    assert all(list(payload)[:4] == prefix for payload in plans.values())
    assert plans["contradictions"] == {key: getattr(bundle, key) for key in prefix} | {"rule_checks": rules}
    assert [[call["model_content"] for call in plans[name]["tool_calls"]]
            for name in ("market", "financials", "publications")] == [[px], [finance], [announcements]]
    shown = json.dumps(plans)
    assert all(token not in shown for token in ("RAW_", "CLIPPED_", "UNTRUSTED", "FILTERED_"))
    assert [[row["id"] for row in plans[name]["numeric_sentences"]] for name in list(plans)[:3]] == [
        ["[S1]", "[S4]", "[S5]"], ["[S2]", "[S4]", "[S5]", "[S6]"], ["[S3]", "[S4]", "[S5]"],
    ]
    system, user = build_judge_messages(bundle, build_fact_table(bundle), sentences, rules, [])
    assert [system["role"], user["role"]] == ["system", "user"]
    for fragment in ("<=0.02 亿", "<=0.5%", "<=0.1pp", "严格 JSON", "VALUE_OR_UNIT_ERROR", "UNSUPPORTED_HALLUCINATION"):
        assert fragment in system["content"]
    assert [call["model_content"] for call in json.loads(user["content"])["tool_calls"]] == [px, finance, announcements]


def test_market_split_retains_daily_rows_in_trace_only_fallback():
    daily = [{"trade_date": f"2026-11-{day:02d}", "close": day} for day in range(1, 11)]
    valuation = {"snapshot": {"pb": 12}, "records": daily}
    facts = {
        "prices_gt": {"records": daily}, "valuation_gt": valuation,
        "market_context_gt": {"benchmarks": [{"index_code": "000300.SH", "excess_pct_points": 5.1}]},
    }
    calls = [
        CallRecord(tool_name="get_prices", proxy_alignment="trace_only", records=daily),
        CallRecord(tool_name="get_valuation", proxy_alignment="trace_only"),
    ]
    plans = _plans(RunBundle(calls=calls), facts, shard_budget=600)
    assert list(plans)[:2] == ["market:prices_context", "market:valuation"]
    assert plans["market:prices_context"]["fact_table"] == {
        "prices_gt": facts["prices_gt"], "market_context_gt": facts["market_context_gt"],
    }
    assert plans["market:valuation"]["fact_table"] == {"valuation_gt": valuation}


@pytest.mark.parametrize(("budget", "names"), [
    (1_900, ["financials:income_cashflow", "financials:balance"]),
    (1_200, ["financials:income", "financials:cashflow", "financials:balance"]),
])
@pytest.mark.parametrize("formatted", [True, False])
def test_financials_split_by_statement_and_keep_derived_helpers(formatted, budget, names):
    day = "2026-06-30"
    rows = [
        {"statement": "income", "report_date": day, "period_type": "cumulative", "NETPROFIT": 200, "OPERATE_INCOME": 500,
         "NOTE": "I" * 575},
        {"statement": "balance", "report_date": day, "period_type": "cumulative", "TOTAL_ASSETS": 900,
         "TOTAL_LIABILITIES": 300, "NOTE": "B" * 800},
        {"statement": "cashflow", "report_date": day, "period_type": "cumulative", "NETCASH_OPERATE": 300,
         "NOTE": "C" * 575},
    ]
    if formatted:
        prefix = 'status: ok\nsummary: {"visible":true}\nrecords:\n\n'
        sections = [f'### {row["statement"]}\n\n|field|{day}|\n|---|---|\n' + "".join(
            f"|{key}|{value}|\n" for key, value in row.items() if key not in {"statement", "report_date"}
        ) for row in rows]
        model_content = prefix + "".join(sections)
    else:
        model_content = json.dumps({"summary": {"records": [], "visible": True}, "records": rows, "meta": {"kept": True}})
    run = RunBundle(calls=[CallRecord(call_idx=1, tool_name="get_financials", model_content=model_content)])
    facts = build_fact_table(run)
    original = deepcopy(facts)
    plans = _plans(run, facts, shard_budget=budget)
    assert [name for name in plans if name.startswith("financials")] == names
    for name in names:
        scope = set(name.split(":")[1].split("_"))
        call, = plans[name]["tool_calls"]
        if formatted:
            assert call["model_content"] == prefix + "".join(
                section for section, row in zip(sections, rows) if row["statement"] in scope
            )
        else:
            assert json.loads(call["model_content"]) == {
                "summary": {"records": [], "visible": True}, "records": [row for row in rows if row["statement"] in scope],
                "meta": {"kept": True},
            }
        tasks = [row["item_id"] for row in plans[name]["mandatory_items"]]
        assert ("capital_structure" in tasks) == ("balance" in scope)
        assert ("cash_flow" in tasks) == ("cashflow" in scope)
        metrics, = plans[name]["fact_table"]["derived_gt"]["period_metrics"]
        assert ("debt_to_assets_pct" in metrics) == ("balance" in scope)
        assert ("cash_to_profit_ratio" in metrics) == ("cashflow" in scope)
        assert ("net_margin_pct" in metrics) == ("income" in scope)
    if "financials:cashflow" in plans:
        reference, = plans["financials:cashflow"]["fact_table"]["netprofit_reference"]
        assert reference == {
            "report_date": day, "currency": "CNY", "report_scope": None, "consolidation_scope": None, "NETPROFIT": 200,
        }
    assert facts == original


@pytest.mark.parametrize("budget", [1_800, 850])
def test_publications_partition_balanced_calls_and_route_pending_once(budget):
    calls = [
        CallRecord(call_idx=index, tool_name="get_announcements", model_content=json.dumps({
            "records": [{"event_id": str(index), "title": f"公告{index}", "summary": '正文"\n' * 75}],
        }, ensure_ascii=False)) for index in range(1, 5)
    ]
    calls.append(CallRecord(call_idx=5, tool_name="get_news",
                            model_content='{"records":[{"event_id":"news","title":"新闻"}]}'))
    run = RunBundle(calls=calls, metadata={"sector": "银行"})
    pending = [{"call_idx": idx, "tool_name": "get_announcements", "new_visible_records": [{"title": f"公告{idx}"}]}
               for idx in (4, 2, 3)]
    plans = _plans(run, pending=pending, shard_budget=budget)
    groups = [payload for name, payload in plans.items() if name.startswith("publications:announcements:")]
    assert len(groups) == (2 if budget == 1_800 else 3)
    assert max(len(group["tool_calls"]) for group in groups) - min(len(group["tool_calls"]) for group in groups) <= 1
    assert sorted(call["call_idx"] for group in groups for call in group["tool_calls"]) == [1, 2, 3, 4]
    by_call = {call.call_idx: call.model_content for call in calls}
    for group in groups:
        ids = {call["call_idx"] for call in group["tool_calls"]}
        assert all(call["model_content"] == by_call[call["call_idx"]] for call in group["tool_calls"])
        assert group["pending_followup_checks"] == [check for check in pending if check["call_idx"] in ids]
        assert [item["item_id"] for item in group["mandatory_items"]] == [
            "announcements_and_news", "financial_industry_metrics",
        ]
    news, = plans["publications:news"]["tool_calls"]
    assert news["model_content"] == by_call[5]


@pytest.mark.parametrize("formatted", [True, False])
def test_oversized_publication_call_splits_at_article_boundaries(formatted):
    rows = [{"published_at": "2026-11-27", "title": f"公告{index}", "summary": "正文" * size}
            for index, size in enumerate((200, 300, 45_000), 1)]
    entries = [f"[{index}] {row['published_at']} | {row['title']}\n{row['summary']}\n"
               for index, row in enumerate(rows, 1)]
    if formatted:
        text = "status: ok\nrecords:\n\n" + "".join(entries)
    else:
        text = json.dumps({"metadata": {"source": "测试"}, "records": rows}, ensure_ascii=False)
    call = CallRecord(call_idx=1, tool_name="get_announcements", model_content=text)
    pending = [{"call_idx": 1, "tool_name": call.tool_name, "new_visible_records": [rows[-1]]}]
    plans = _plans(RunBundle(calls=[call]), pending=pending, shard_budget=1_000)
    groups = [value for name, value in plans.items() if name.startswith("publications:announcements:")]
    assert len(groups) == 3
    assert sum(len(group["pending_followup_checks"]) for group in groups) == 1
    portions = [group["tool_calls"][0]["model_content"] for group in groups]
    if formatted:
        assert portions == ["status: ok\nrecords:\n\n" + entry for entry in entries]
    else:
        assert [json.loads(part) for part in portions] == [
            {"metadata": {"source": "测试"}, "records": [row]} for row in rows
        ]
    user_content = build_judge_messages(RunBundle(calls=[call]), {}, [], {}, pending)[1]["content"]
    assert len(user_content) > 80_000
    assert json.loads(user_content)["tool_calls"][0]["model_content"] == text


def test_oversized_clipped_publication_reply_keeps_the_visible_fragments():
    prefix = 'Warning: truncated output\n{"records":['
    articles = [
        json.dumps({"event_id": str(index), "title": f"公告{index}", "summary": "正文" * 100}, ensure_ascii=False) + ","
        for index in (1, 2)
    ]
    clipped_tail = '{"event_id":"3","title":"截断公告","summary":"' + "三" * 500 + '…15 chars truncated…"}]}'
    call = CallRecord(call_idx=1, tool_name="get_announcements", model_content=prefix + "".join(articles) + clipped_tail)
    plans = _plans(RunBundle(calls=[call]), shard_budget=425)
    snippets = [payload["tool_calls"][0]["model_content"]
                for name, payload in plans.items() if name.startswith("publications:announcements:")]
    assert snippets == [prefix + part for part in (*articles, clipped_tail)]


@pytest.fixture
def raw_verdicts():
    return {
        "track_a": [
            {"id": "revenue", "status": "FAIL", "reported_value": "20亿元", "gt_value": "2亿元", "note": "单位量级"},
            {"id": "price", "status": " pass ", "reported_value": 100, "gt_value": 100},
            {"id": "margin", "status": "NA"},
        ],
        "track_b": [
            {"id": "[S2]", "verdict": "ERROR", "errors": [
                {"value": "20亿元", "label": "value_or_unit_error", "quote": "营收20亿元。",
                 "gt_evidence": "三季报营收2亿元", "reason": "放大十倍"},
                {"label": "MISATTRIBUTION"},
            ]},
            {"id": " s1 ", "verdict": "ok"},
            {"id": "[S99]", "verdict": "OK"},
        ],
        "self_contradictions": [{"metric": "营收", "quote_a": "营收20亿元", "quote_b": "营收2亿元", "reason": "同期间"}],
        "followup_checks": [{"call_idx": "4", "verdict": "used", "evidence": "报告引用营收更新"}],
    }


def test_parses_fenced_json_aligns_ids_and_flags_missing_verdict(inputs, raw_verdicts):
    _, facts, sentences, _, pending = inputs
    fence = "```"
    raw = f" \n{fence}JSON\n{json.dumps(raw_verdicts, ensure_ascii=False)}\n{fence}\n "
    parsed = parse_judge_response(raw, sentences, facts["mandatory_items"], pending)
    assert [row["id"] for row in parsed["track_a"]] == ["price", "revenue", "margin"]
    assert [row["status"] for row in parsed["track_a"]] == ["PASS", "FAIL", "NA"]
    assert parsed["track_b"][0] == {"id": "[S1]", "verdict": "OK"}
    assert parsed["track_b"][1]["errors"][0] == {
        "value": "20亿元", "label": "VALUE_OR_UNIT_ERROR", "quote": "营收20亿元。",
        "gt_evidence": "三季报营收2亿元", "reason": "放大十倍",
    }
    assert parsed["track_b"][2] == {"id": "[S3]", "verdict": "MISSING_VERDICT"}
    assert parsed["followup_checks"] == [
        {"call_idx": 4, "verdict": "USED", "evidence": "报告引用营收更新"},
        {"call_idx": 5, "verdict": "MISSING_VERDICT", "evidence": None},
    ]
    assert parsed["self_contradictions"] == raw_verdicts["self_contradictions"]
    assert parsed["warnings"] == [
        {"code": "UNKNOWN_ID", "section": "track_b", "id": "[S99]"},
        {"code": "MISSING_VERDICT", "section": "track_b", "id": "[S3]"},
        {"code": "MISSING_VERDICT", "section": "followup_checks", "call_idx": 5},
    ]


@pytest.mark.parametrize(("section", "rows", "message"), [
    ("track_a", [{"id": "price", "status": "OK"}], "Invalid status"),
    ("track_b", [{"id": "S1", "verdict": "PASS"}], "Invalid verdict"),
    ("track_b", [{"id": "[S1]", "verdict": "ERROR", "errors": [{"label": "HALLUCINATION"}]}], "Invalid label"),
    ("track_b", [{"id": "[S1]", "verdict": "ERROR"}], "without errors"),
    ("followup_checks", [{"call_idx": 4, "verdict": "IGNORED"}], "Invalid verdict"),
    ("track_b", [{"id": "[S1]", "verdict": "OK"}, {"id": "s1", "verdict": "OK"}], "Duplicate"),
])
def test_rejects_invalid_output_labels_and_duplicate_ids(inputs, section, rows, message):
    _, facts, sentences, _, pending = inputs
    with pytest.raises(ValueError, match=message):
        parse_judge_response(json.dumps({section: rows}), sentences, facts["mandatory_items"], pending)


@pytest.fixture
def local_env(monkeypatch):
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    file_env = {"DEEPSEEK_API_KEY": "file-key", "DEEPSEEK_BASE_URL": "https://file.test"}
    monkeypatch.setattr(llm_judge, "dotenv_values", lambda *args, **kwargs: file_env.copy())
    monkeypatch.setattr(llm_judge, "RETRY_DELAY_SECONDS", 0)


def _payload(request):
    return json.loads(json.loads(request.content)["messages"][1]["content"])


def _verdicts(payload):
    return {
        "track_a": [{"id": row["item_id"], "status": "PASS"} for row in payload.get("mandatory_items", [])],
        "track_b": [{"id": row["id"], "verdict": "OK"} for row in payload.get("numeric_sentences", [])],
        "followup_checks": [
            {"call_idx": row["call_idx"], "verdict": "USED"} for row in payload.get("pending_followup_checks", [])
        ],
        "self_contradictions": [],
    }


def _completion(verdicts, usage=None):
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(verdicts)}}], "usage": usage})


def _is_market(request):
    return _payload(request).get("shard_id") == "market"


def test_run_retries_429_and_any_5xx_and_prices_cached_tokens(inputs, local_env, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://env.test")
    usage = {"prompt_tokens": 1_000, "completion_tokens": 200, "prompt_cache_hit_tokens": 400,
             "completion_tokens_details": {"reasoning_tokens": 70}}
    requests, market_requests = [], []

    def handle(request):
        requests.append(request)
        if _is_market(request):
            market_requests.append(request)
            if len(market_requests) <= 2:
                return httpx.Response((429, 501)[len(market_requests) - 1])
        return _completion(_verdicts(_payload(request)), usage)

    result = asyncio.run(run_llm_judge(
        *inputs, model="deepseek/deepseek-v4-pro", thinking="high",
        base_url="https://explicit.test/v1/", api_key="explicit-key", transport=httpx.MockTransport(handle),
    ))
    assert len(requests) == 6 and len(market_requests) == 3
    assert {str(req.url) for req in requests} == {"https://explicit.test/v1/chat/completions"}
    assert {req.headers["Authorization"] for req in requests} == {"Bearer explicit-key"}
    assert {req.method for req in requests} == {"POST"}
    assert len({req.content for req in market_requests}) == 1
    assert all(body["model"] == "deepseek-v4-pro" and body["thinking"] == {"type": "enabled"}
               and body["response_format"] == {"type": "json_object"} and not body["stream"]
               for body in (json.loads(request.content) for request in requests))
    assert result["model"] == "deepseek-v4-pro"
    assert json.loads(result["raw_content"]) == result["parsed"]
    assert result["usage"] == {
        "prompt_tokens": 4_000, "completion_tokens": 800, "prompt_cache_hit_tokens": 1_600,
        "completion_tokens_details": {"reasoning_tokens": 280},
    }
    assert result["cost_usd"] == pytest.approx(4 * (600 * 1320 + 200 * 3960 + 400 * 44) / 1e9)
    assert result["parsed"]["track_b"][0] == {"id": "[S1]", "verdict": "OK"}
    market = result["shards"][0]
    assert (market["shard_id"], market["attempts"], market["error_count"], market["missing_retried"]) == (
        "market", 3, 2, False,
    )
    assert market["usage"] == usage and market["track_b_count"] == 2 and market["duration_ms"] >= 0


def test_run_env_overrides_dotenv_and_prices_nested_cache_counts(inputs, local_env, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://env.test/v1/")

    def handle(request):
        assert str(request.url) == "https://env.test/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer env-key"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        assert body["thinking"] == {"type": "disabled"}
        return _completion(_verdicts(_payload(request)), {
            "prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 3},
        })

    result = asyncio.run(run_llm_judge(*inputs, transport=httpx.MockTransport(handle)))
    assert result["cost_usd"] == pytest.approx(4 * (7 * 300 + 5 * 1200 + 3 * 6) / 1e9)
    assert result["usage"]["prompt_tokens_details"] == {"cached_tokens": 12}


@pytest.mark.parametrize(("status", "attempts"), [(401, 1), (403, 1), (503, 3)])
def test_run_bounds_retries_and_uses_dotenv_fallback(inputs, local_env, status, attempts):
    requests = []

    def handle(request):
        assert str(request.url) == "https://file.test/chat/completions"
        assert request.headers["Authorization"] == "Bearer file-key"
        if _is_market(request):
            requests.append(request)
            return httpx.Response(status)
        return _completion(_verdicts(_payload(request)))

    with pytest.raises(httpx.HTTPStatusError) as raised:
        asyncio.run(run_llm_judge(*inputs, transport=httpx.MockTransport(handle)))
    assert raised.value.response.status_code == status and len(requests) == attempts


def test_run_includes_first_500_response_body_characters_for_http_400(inputs, local_env):
    response_body = "上下文超出上限。" + "余" * 600
    requests = []

    def handle(request):
        if _is_market(request):
            requests.append(request)
            return httpx.Response(400, text=response_body)
        return _completion(_verdicts(_payload(request)))

    with pytest.raises(httpx.HTTPStatusError, match="400") as raised:
        asyncio.run(run_llm_judge(*inputs, transport=httpx.MockTransport(handle)))
    assert len(requests) == 1 and raised.value.request is requests[0]
    assert raised.value.response.status_code == 400
    assert str(raised.value).split("Response body: ", 1)[1] == response_body[:500]


@pytest.mark.parametrize(("finish_reason", "content", "error_type", "message"), [
    ("length", "{}", ValueError, "completion was truncated"),
    ("stop", "  ", ValueError, "empty judge content"),
    ("stop", "{", json.JSONDecodeError, "Expecting property name"),
    ("stop", "[]", ValueError, "must be a JSON object"),
    (None, None, json.JSONDecodeError, "Expecting value"),
])
@pytest.mark.parametrize("recover", [True, False])
def test_run_retries_completion_and_parse_errors_within_shared_attempt_limit(
    inputs, local_env, finish_reason, content, error_type, message, recover,
):
    requests = []
    usage = {"prompt_tokens": 15}

    def handle(request):
        if not _is_market(request):
            return _completion(_verdicts(_payload(request)))
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429)
        if len(requests) == 3 and recover:
            return _completion(_verdicts(_payload(request)), usage)
        if finish_reason is None:
            return httpx.Response(200, text="upstream returned no JSON")
        return httpx.Response(200, json={
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
            "usage": {"prompt_tokens": 999},
        })

    request = run_llm_judge(*inputs, transport=httpx.MockTransport(handle))
    if recover:
        result = asyncio.run(request)
        assert result["usage"] == {"prompt_tokens": 15 if finish_reason is None else 1_014}
        assert result["parsed"]["track_b"][0]["verdict"] == "OK"
        assert result["shards"][0]["attempts"] == 3
        assert result["shards"][0]["error_count"] == 2
    else:
        with pytest.raises(error_type, match=message):
            asyncio.run(request)
    assert len(requests) == 3
    assert len({request.content for request in requests}) == 1


def test_queued_shards_get_a_fresh_timeout(inputs, local_env, monkeypatch):
    monkeypatch.setattr(llm_judge, "_SHARD_CONCURRENCY", 2)
    timeout = 0.5
    events = []

    async def handle(request):
        await asyncio.sleep(0.7 * timeout)
        return _completion(_verdicts(_payload(request)))

    result = asyncio.run(run_llm_judge(
        *inputs, timeout=timeout, transport=httpx.MockTransport(handle), on_shard_event=events.append,
    ))

    shards = result["shards"]
    assert len(shards) == 4
    assert [event["event"] for event in events[:3]] == ["start", "start", "finish"]
    assert all(shard["attempts"] == 1 and shard["error_count"] == 0 for shard in shards)
    assert not result["parsed"]["warnings"]


def test_shard_timeout_raises_before_any_verdict(inputs, local_env):
    timeout = 0.1
    events = []

    async def handle(request):
        if _is_market(request):
            await asyncio.sleep(2 * timeout)
        return _completion(_verdicts(_payload(request)))

    with pytest.raises(TimeoutError):
        asyncio.run(run_llm_judge(
            *inputs, timeout=timeout, transport=httpx.MockTransport(handle), on_shard_event=events.append,
        ))

    market_finish, = [event for event in events if event["shard_id"] == "market" and event["event"] == "finish"]
    assert market_finish["attempts"] == market_finish["error_count"] == 1
    assert market_finish["duration_ms"] >= timeout * 1_000


def test_merge_resolves_hallucinations_and_preserves_concrete_errors_and_order():
    items = [{"item_id": f"a{index}"} for index in range(5)]
    sentences = [{"id": f"[S{index}]"} for index in range(1, 5)]
    followups = [{"call_idx": 8}, {"call_idx": 2}]
    unsupported = {"label": "UNSUPPORTED_HALLUCINATION", "quote": "报告声称99元", "value": "99元"}
    concrete = {"label": "VALUE_OR_UNIT_ERROR", "quote": "报告声称99元", "value": "99元"}
    wrong_source = {"label": "MISATTRIBUTION", "quote": "报告声称99元", "value": "99元"}
    contradiction = {"metric": "价格", "quote_a": "9元", "quote_b": "10元"}
    first = {
        "track_a": [{"id": item["item_id"], "status": status}
                    for item, status in zip(items, ("FAIL", "PASS", "MISSING", "NA", "NA"))],
        "track_b": [
            {"id": "[S1]", "verdict": "ERROR", "errors": [unsupported]},
            {"id": "[S2]", "verdict": "ERROR", "errors": [concrete, unsupported]},
            {"id": "[S3]", "verdict": "ERROR", "errors": [unsupported]},
            {"id": "[S4]", "verdict": "ERROR", "errors": [unsupported]},
        ],
        "self_contradictions": [{"metric": "忽略"}],
        "followup_checks": [{"call_idx": 2, "verdict": "USED"}],
    }
    second = {
        "track_a": [{"id": item["item_id"], "status": status}
                    for item, status in zip(items, ("PASS", "MISSING", "NA", "MISSING", "PASS"))],
        "track_b": [
            {"id": "[S4]", "verdict": "ERROR", "errors": [wrong_source]},
            {"id": "[S3]", "verdict": "ERROR", "errors": [{**unsupported, "reason": "不同证据"}]},
            {"id": "[S2]", "verdict": "ERROR", "errors": [{**concrete, "gt_evidence": "同一错误"}]},
            {"id": "[S1]", "verdict": "OK"},
        ],
        "followup_checks": [{"call_idx": 8, "verdict": "NOISE_FILTERED"}],
    }
    parsed = merge_shard_verdicts([
        {"shard_id": "publications:announcements", "parsed": first},
        {"shard_id": "publications:news", "parsed": second},
        {"shard_id": "contradictions", "parsed": {"self_contradictions": [contradiction]}},
    ], items, sentences, followups)
    assert [row["status"] for row in parsed["track_a"]] == ["FAIL", "PASS", "MISSING", "MISSING", "PASS"]
    assert [row["id"] for row in parsed["track_b"]] == ["[S1]", "[S2]", "[S3]", "[S4]"]
    assert parsed["track_b"][0]["verdict"] == "OK"
    assert [row["errors"] for row in parsed["track_b"][1:]] == [[concrete], [unsupported], [wrong_source]]
    assert [row["call_idx"] for row in parsed["followup_checks"]] == [8, 2]
    assert parsed["self_contradictions"] == [contradiction]
    assert not parsed["warnings"]


@pytest.mark.parametrize("retry_outcome", ["recovered", "omitted", "failed", "timed_out"])
def test_targeted_retry_and_missing_verdict_metrics(inputs, local_env, retry_outcome):
    bundle, facts, sentences, rules, pending = inputs
    facts = {**facts, "mandatory_items": [*facts["mandatory_items"], {"item_id": "announcements_and_news"}]}
    sentences = [*sentences, {"id": "[S4]", "text": "公告提到2个项目。"}]
    initial, retried = [], []
    usage = {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}

    async def handle(request):
        payload = _payload(request)
        verdicts = _verdicts(payload)
        if payload.get("shard_id") != "publications":
            return _completion(verdicts, usage)
        if payload.get("retry_missing_verdicts"):
            retried.append(payload)
            if retry_outcome == "failed":
                return httpx.Response(503)
            if retry_outcome == "timed_out":
                await asyncio.Event().wait()
            return _completion(verdicts if retry_outcome == "recovered" else {}, usage)
        initial.append(payload)
        verdicts["track_a"] = []
        verdicts["track_b"] = [row for row in verdicts["track_b"] if row["id"] != "[S4]"]
        verdicts["followup_checks"] = verdicts["followup_checks"][:1]
        return _completion(verdicts, usage)

    result = asyncio.run(run_llm_judge(
        bundle, facts, sentences, rules, pending, transport=httpx.MockTransport(handle),
        timeout=0.2 if retry_outcome == "timed_out" else 180,
    ))
    original, = initial
    retry, = retried
    assert [row["item_id"] for row in retry["mandatory_items"]] == ["announcements_and_news"]
    assert [row["id"] for row in retry["numeric_sentences"]] == ["[S4]"]
    assert [row["call_idx"] for row in retry["pending_followup_checks"]] == [5]
    assert retry["tool_calls"] == original["tool_calls"] and retry["visible_publications"] == original["visible_publications"]
    recovered = retry_outcome == "recovered"
    parsed = result["parsed"]
    assert parsed["track_a"][-1]["status"] == ("PASS" if recovered else "MISSING_VERDICT")
    assert parsed["track_b"][-1]["verdict"] == ("OK" if recovered else "MISSING_VERDICT")
    assert [row["call_idx"] for row in parsed["followup_checks"]] == [4, 5]
    assert parsed["followup_checks"][-1]["verdict"] == ("USED" if recovered else "MISSING_VERDICT")
    assert len(parsed["warnings"]) == (0 if recovered else 3)
    metrics = summarize_data_usage(facts, rules, sentences, result)
    assert metrics["judge_missing_verdict_count"] == (0 if recovered else 3)
    assert metrics["judge_missing_verdict_rate"] == (0 if recovered else 3 / 10)
    assert metrics["track_a_pass_rate"] == metrics["track_b_precision"] == 1
    retry_failed = retry_outcome in {"failed", "timed_out"}
    assert result["usage"]["total_tokens"] == (80 if retry_failed else 100)
    publication = next(shard for shard in result["shards"] if shard["domain"] == "publications")
    assert publication["attempts"] == 2 and publication["missing_retried"]
    assert publication["error_count"] == int(retry_failed)


@pytest.mark.parametrize(("news_calls", "shard_count"), [(1, 10), (3, 12)])
def test_tracing_covers_shards_in_one_concurrent_wave(local_env, news_calls, shard_count):
    calls = [CallRecord(call_idx=i, tool_name=tool, model_content=content) for i, (tool, content) in enumerate([
        ("get_prices", "p" * 500), ("get_valuation", "v" * 500),
        ("get_financials", "records:\n\n" + "".join(f"### {name}\n" + "f" * 500 + "\n"
                                                  for name in ("income", "balance", "cashflow"))),
        *[("get_news", "n" * 500) for _ in range(news_calls)],
        *[("get_announcements", "a" * 500) for _ in range(3)],
    ], 1)]
    bundle = RunBundle(calls=calls)
    active = set()
    started, finished, peaks, events = [], [], [], []

    @contextmanager
    def span_factory(shard_id):
        started.append(shard_id)
        active.add(shard_id)
        try:
            yield
        finally:
            active.remove(shard_id)
            finished.append(shard_id)

    async def event_hook(event):
        assert event["shard_id"] in active
        events.append(event)

    async def handle(request):
        payload = _payload(request)
        assert payload.get("shard_id", "contradictions") in active
        peaks.append(len(active))
        await asyncio.sleep(0)
        return _completion(_verdicts(payload))

    result = asyncio.run(run_llm_judge(
        bundle, build_fact_table(bundle), [], {}, [], shard_budget=700, span_factory=span_factory,
        on_shard_event=event_hook, transport=httpx.MockTransport(handle),
    ))
    identifiers = [shard["shard_id"] for shard in result["shards"]]
    assert len(identifiers) == max(peaks) == shard_count
    assert started == identifiers and sorted(finished) == sorted(identifiers) and not active
    assert [event["shard_id"] for event in events if event["event"] == "start"] == identifiers
    assert {event["shard_id"]: event["attempts"] for event in events if event["event"] == "finish"} == dict.fromkeys(
        identifiers, 1,
    )


def test_data_usage_offline_and_online_scores(inputs, raw_verdicts):
    _, facts, sentences, rules, pending = inputs
    offline = summarize_data_usage(facts, rules, sentences)
    assert offline["mandatory_item_count"] == 3 and offline["numeric_sentence_count"] == 3
    assert offline["numeric_warning_count"] == 1 and offline["rule_error_count"] == 1
    assert offline["rule_checks_passed"] is False
    assert offline["track_a_pass_rate"] is offline["track_b_precision"] is offline["data_usage_score"] is None

    parsed = parse_judge_response(json.dumps(raw_verdicts), sentences, facts["mandatory_items"], pending)
    online = summarize_data_usage(facts, rules, sentences, {"parsed": parsed})
    assert online["track_a_pass_rate"] == 0.5
    assert online["track_b_precision"] == 0.5
    assert online["judge_missing_verdict_count"] == 2
    assert online["judge_missing_verdict_rate"] == 2 / 8
    assert online["hard_error_counts"] == {
        "VALUE_OR_UNIT_ERROR": 1, "MISATTRIBUTION": 1, "UNSUPPORTED_HALLUCINATION": 0,
    }
    assert online["self_contradiction_count"] == 1
    assert online["data_usage_score"] == pytest.approx(100 * (0.4 * 0.5 + 0.6 * 0.5) - 5 - 2)


def test_data_usage_reweights_unavailable_track_and_has_no_score_if_all_missing(inputs):
    _, facts, sentences, rules, _ = inputs
    parsed = parse_judge_response('{"track_b":[{"id":"S1","verdict":"OK"}]}', sentences[:1], [], [])
    assert summarize_data_usage({}, {}, sentences[:1], parsed)["data_usage_score"] == 100
    assert summarize_data_usage(facts, rules, sentences, parse_judge_response(
        '{}', sentences, facts["mandatory_items"], [],
    ))["data_usage_score"] is None


def test_agent_missing_item_and_judge_omission_have_separate_denominators(inputs):
    _, facts, _, _, _ = inputs
    parsed = parse_judge_response(
        '{"track_a":[{"id":"price","status":"PASS"},{"id":"revenue","status":"MISSING"}]}',
        [], facts["mandatory_items"], [],
    )
    assert [row["status"] for row in parsed["track_a"]] == ["PASS", "MISSING", "MISSING_VERDICT"]
    metrics = summarize_data_usage(facts, {}, [], parsed)
    assert metrics["track_a_pass_rate"] == 0.5
    assert metrics["judge_missing_verdict_count"] == 1
    assert metrics["judge_missing_verdict_rate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(("mode", "required_count"), [("4tools", 7), ("6tools", 9)])
def test_merge_three_followup_verdicts_with_existing_deterministic_usage(mode, required_count):
    bundle = RunBundle(symbol="600519.SH", as_of="2026-11-29", tool_mode=mode, report_text="11月25日收盘价70元。")
    arguments = {"symbol": bundle.symbol, "as_of": bundle.as_of}
    for index in range(1, 8):
        if index < 3:
            tool = "get_prices"
            args = {**arguments, "adjust": "qfq"}
            rows = [{"trade_date": f"2026-11-{23 + index}", "close": 68 if index == 1 else 70}]
        else:
            tool = "get_news"
            args = {**arguments, "start_date": "2026-10-29"}
            rows = [{"event_id": f"news-{index}", "title": f"新闻{index}"}]
        bundle.calls.append(CallRecord(
            call_idx=index, turn=index, tool_name=tool, status="ok", source="akshare",
            raw_arguments=args, records=rows, model_content=json.dumps({"records": rows}),
        ))

    tool_result = evaluate_tool_use(bundle)
    assert tool_result["followup_utilization_rate"] == 1.0
    assert [row["call_idx"] for row in tool_result["pending_followup_checks"]] == [4, 5, 6, 7]
    checks = {"followup_checks": [
        {"call_idx": 2, "verdict": "RESULT_IGNORED", "evidence": "非补查目标"},
        {"call_idx": 4, "verdict": "USED", "evidence": "报告引用新闻4"},
        {"call_idx": 5, "verdict": "NOISE_FILTERED", "evidence": "无关"},
        {"call_idx": 6, "verdict": "RESULT_IGNORED", "evidence": "漏用相关新闻6"},
    ]}
    result = merge_followup_verdicts(tool_result, {"parsed": checks})
    assert result["followup_utilization_rate"] == pytest.approx(2 / 3)
    assert result["tool_use_score"] == round(100 * (2 / required_count + 1 + (1 + 2 / 3) / 2) / 3, 2)
    assert [row["utilization"] for row in result["call_diagnostics"]] == [
        None, "USED", None, "USED", "NOISE_FILTERED", "RESULT_IGNORED", "PENDING",
    ]
    assert result["call_diagnostics"][3]["utilization_evidence"] == "报告引用新闻4"
    assert [row["call_idx"] for row in result["pending_followup_checks"]] == [7]
    assert tool_result["call_diagnostics"][3]["utilization"] == "PENDING"
    assert merge_followup_verdicts(result, checks) == result
    legacy = {key: value for key, value in tool_result.items() if key not in {"coverage", "tool_mode"}}
    assert merge_followup_verdicts(legacy, checks)["tool_use_score"] == result["tool_use_score"]
    stale_score = {**tool_result, "tool_use_score": 0}
    assert merge_followup_verdicts(stale_score, checks)["tool_use_score"] == result["tool_use_score"]
    gated = merge_followup_verdicts({**tool_result, "pit_compliant": False, "tool_use_score": 0}, checks)
    assert gated["tool_use_score"] == 0


def test_all_noise_keeps_followup_utilization_not_applicable():
    tool_result = {
        "pit_compliant": True, "param_compliance_rate": 1.0, "clean_call_rate": 1.0,
        "missing_tools": [], "missing_financial_statements": [], "followup_utilization_rate": None,
        "coverage": 1.0, "tool_use_score": 83.33,
        "call_diagnostics": [{"call_idx": 1, "utilization": "PENDING"}],
        "pending_followup_checks": [{"call_idx": 1}],
    }
    result = merge_followup_verdicts(tool_result, {"followup_checks": [{"call_idx": 1, "verdict": "NOISE_FILTERED"}]})
    assert result["followup_utilization_rate"] is None
    assert result["tool_use_score"] == tool_result["tool_use_score"]
    assert result["pending_followup_checks"] == []


def test_merge_recovers_legacy_coverage_from_prior_empty_window_score():
    legacy = {
        "pit_compliant": True, "param_compliance_rate": 1.0, "clean_call_rate": 1.0,
        "missing_tools": ["get_prices", "get_news", "get_announcements"], "missing_financial_statements": [],
        "followup_utilization_rate": None, "tool_use_score": round(100 * (4 / 7 + 1 + 1) / 3, 2),
        "call_diagnostics": [{"call_idx": 1, "utilization": "PENDING", "window_baseline_ok": None}],
        "pending_followup_checks": [{"call_idx": 1}],
    }
    result = merge_followup_verdicts(legacy, {"followup_checks": [{"call_idx": 1, "verdict": "RESULT_IGNORED"}]})
    assert result["followup_utilization_rate"] == 0
    assert result["tool_use_score"] == round(100 * (4 / 7 + 0.5 + 0.5) / 3, 2)
