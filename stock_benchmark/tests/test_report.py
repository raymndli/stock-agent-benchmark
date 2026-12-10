import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from inspect_ai import eval as inspect_run
from inspect_ai.log import EvalLog, EvalSample, EvalSpec, EvalStats, read_eval_log, write_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser, ModelUsage
from inspect_ai.scorer import Score
from inspect_ai.tool import ToolCall, ToolCallError

import judge
import report
from eval_judge import SessionCallRecord, SessionTrace, SessionTurnRecord, save_session_trace
from inspect_eval import stock_replay


def _judgment(label, symbol, run_id):
    return {
        "label": label, "symbol": symbol, "run_id": run_id, "as_of": "2026-11-29",
        "engine": "python", "tool_mode": "4tools", "judge_status": "ok", "llm_enabled": True,
        "total_score": 86.5, "data_usage_score": 90, "tool_use_score": 80, "judge_cost_usd": 0.0002,
        "data_usage": {"track_a_pass_rate": 0.75, "track_b_precision": 1, "hard_error_counts": {}},
        "tool_use": {
            "pit_compliant": True, "coverage_complete": False, "missing_tools": ["get_news"],
            "missing_financial_statements": ["cashflow"], "clean_call_rate": 0.5, "followup_utilization_rate": 0.25,
            "call_diagnostics": [],
        },
        "llm_judge": {"track_b": [{"id": "[S1]", "verdict": "OK"}]},
        "efficiency_panel": {
            "duration_ms": 1500, "turn_count": 3, "tool_call_count": 4,
            "usage": {"totalTokens": 100}, "cost_usd": 0.002,
        },
    }


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n", encoding="utf-8")


_COMPARISON_SECTIONS = ("分组对比总榜", "效率与成本对比", "单篇总览", "典型问题汇总")
_RAW_TERMS = (
    "Track A", "Track B", "track_a", "track_b", "PIT", "硬错门槛", "label", "symbol", "run_id", "as_of", "engine",
    "tool_mode", "judge_status", "call_idx", "tool_name", "PASS", "FAIL", "MISSING", "NA", "MISSING_VERDICT",
    "OK", "ERROR", "VALUE_OR_UNIT_ERROR", "MISATTRIBUTION", "UNSUPPORTED_HALLUCINATION", "INITIAL",
    "JUSTIFIED_FOLLOWUP", "PURE_REDUNDANT", "SELF_INFLICTED_REWORK", "RETRY_LOOP", "USED", "RESULT_IGNORED",
    "NOISE_FILTERED", "PENDING", "get_prices", "get_financials", "get_valuation", "get_market_context", "get_announcements",
    "get_news", "WEEKDAY_MISMATCH", "TRADE_DATE_AFTER_AS_OF", "DATE_ORDER_MISMATCH", "ARITHMETIC_ERROR",
    "STALE_DATA_WINDOW", "SYMBOL_MISSING_OR_MISMATCH", "AS_OF_MISSING_INVALID_OR_AFTER_CASE", "INVALID_DATE_RANGE",
    "START_AFTER_END", "RANGE_AFTER_AS_OF", "PRICE_ADJUST_NOT_QFQ", "AS_OF_BEFORE_CASE", "TOOL_MISUSE", "SCHEMA_ERROR",
    "4tools", "6tools", "market:prices_context", "market:valuation", "financials:income", "publications:announcements:1",
    "market", "financials", "publications", "contradictions", "python", "pi", "stock_replay", "model_content_differs",
    "latest_close", "prices_gt", "actual_latest_trade_date", "pe_ttm", "pe_static", "ttm_parent_netprofit_yi",
    "other_internal_field", "TOOL_FLAG_NEW", "NEW_RULE_UNRECOGNIZED", "get_other_data",
)


def _assert_plain_chinese(text):
    for term in _RAW_TERMS:
        assert not re.search(rf"(?<![a-z0-9_-]){re.escape(term)}(?![a-z0-9_-])", text, re.I), term


def test_online_group_quality_efficiency_and_detail_order():
    alpha_first = _judgment("alpha", "000001.SZ", "a1")
    alpha_second = _judgment("alpha", "600519.SH", "a2")
    alpha_second.update(tool_mode="6tools", total_score=0, data_usage_score=60, tool_use_score=0, judge_cost_usd=0.0004)
    alpha_second["data_usage"].update(
        track_a_pass_rate=0.25, track_b_precision=0.5, hard_error_counts={"VALUE_OR_UNIT_ERROR": 1},
    )
    alpha_second["llm_judge"]["track_b"].append({
        "id": "[S2]", "verdict": "ERROR",
        "errors": [{"label": "VALUE_OR_UNIT_ERROR", "quote": "收盘价 98 元。", "gt_evidence": "收盘价 100 元。"}],
    })
    alpha_second["tool_use"].update(
        pit_compliant=False, missing_financial_statements=[], clean_call_rate=0, followup_utilization_rate=None,
    )
    alpha_second["efficiency_panel"].update(
        duration_ms=2500, turn_count=5, tool_call_count=8, usage={"totalTokens": 300}, cost_usd=0.004,
    )
    zeta_first = _judgment("zeta", "000001.SZ", "z1")
    zeta_failed = _judgment("zeta", "600519.SH", "z2")
    zeta_failed.update(
        judge_status="error", total_score=None, data_usage_score=None, data_usage={},
        judge_cost_usd=None, llm_judge=None, efficiency_panel={},
    )
    markdown = report.render_markdown_report([zeta_failed, alpha_second, zeta_first, alpha_first])
    _, quality, efficiency, details, per_run, issues = markdown.split("\n## ")

    assert quality.startswith("分组对比总榜\n")
    assert (
        "| alpha | 2 | 2 | 50.00% | 43.25 | 75.00 | 50.00% | 75.00% | 40.00 | 80.16% | 25.00% | 25.00% | 1 |"
    ) in quality
    assert (
        "| zeta | 2 | 1 | 100.00% | 86.50 | 90.00 | 75.00% | 100.00% | 80.00 | 71.43% | 50.00% | 25.00% | 0 |"
    ) in quality
    assert quality.index("| zeta |") < quality.index("| alpha |")
    assert efficiency.startswith("效率与成本对比\n")
    assert "| 平均 Token |" in efficiency
    assert "| alpha | 2 秒 | 4.00 | 6.00 | 200.00 | $0.0030 | $0.0003 |" in efficiency
    assert "| zeta | 1.5 秒 | 3.00 | 4.00 | 100.00 | $0.0020 | $0.0002 |" in efficiency
    assert "平均综合总分" not in efficiency and "平均生成用时" not in quality
    assert details.startswith("单篇总览\n")
    assert "| alpha | 600519.SH | a2 | 2026-11-29 | 程序自动执行 | 6工具完整版 | 正常完成 | 未通过 | 0.00 |" in details
    assert "| zeta | 600519.SH | z2 | 2026-11-29 | 程序自动执行 | 4工具基础版 | 评审异常 |" in details
    assert [line.split(" | ")[:3] for line in details.splitlines() if line.startswith(("| alpha", "| zeta"))] == [
        ["| alpha", "000001.SZ", "a1"], ["| alpha", "600519.SH", "a2"],
        ["| zeta", "000001.SZ", "z1"], ["| zeta", "600519.SH", "z2"],
    ]
    assert per_run.count("**核心结论**") == 4
    assert "综合总分为 0.00 分" in per_run and "防穿越检查未通过" in per_run
    assert issues.startswith("典型问题汇总\n")
    _assert_plain_chinese(markdown)


def test_offline_no_llm_missing_scores(tmp_path):
    results = tmp_path / "results.jsonl"
    arguments = {"symbol": "600519.SH", "as_of": "2026-11-29", "adjust": "qfq"}
    response = {"status": "ok", "source": "akshare", "records": [{"trade_date": "2026-11-27", "close": 100}]}
    _write_jsonl(tmp_path / "runs" / "offline-1" / "proxy_trace.jsonl", [{
        "run_id": "offline-1", "tool_call_id": "call-1", "tool_name": "get_prices", "arguments": arguments,
        "filtered_response": response,
    }])
    _write_jsonl(results, [{
        "run_id": "offline-1", "symbol": "600519.SH", "as_of": "2026-11-29", "engine": "python",
        "final_answer": "最新收盘价 100 元。", "tool_calls": [{
            "tool_call_id": "call-1", "tool_name": "get_prices", "arguments": arguments,
            "model_content": json.dumps(response),
        }],
    }])

    assert judge.main(["--results", str(results), "--label", "offline", "--no-llm"]) == 0
    records = report.load_judgments([results.with_name("judgments.jsonl")])
    record, = records
    assert record["total_score"] is record["data_usage_score"] is None
    markdown = report.render_markdown_report(records)

    tool_score = f'{record["tool_use_score"]:.2f}'
    assert "本次暂无综合总分。暂无必答项核验结果。全文有 1 条数字陈述，暂无核验结果。" in markdown
    assert "本次只检查了取数和可直接核对的日期、计算等规则。" in markdown
    assert f"| 取数规范性得分 | {tool_score} |" in markdown
    assert "| 所需数据覆盖率 | 14.29% |" in markdown
    assert "| 查询合规率 | 100.00% |" in markdown
    assert "| 评审费用 | $0.0000 |" in markdown
    assert "| 防穿越合规 | 通过 |" in markdown
    assert "| 数据准确性得分 | - |" in markdown
    assert all(title not in markdown for title in _COMPARISON_SECTIONS)
    _assert_plain_chinese(markdown)


def test_diagnostics_show_each_error_and_unreasonable_call():
    row = _judgment("audit", "000001.SZ", "r1")
    row["data_usage"]["hard_error_counts"] = {"VALUE_OR_UNIT_ERROR": 1, "MISATTRIBUTION": 1}
    row["llm_judge"]["track_b"] = [{
        "id": "[S1]", "verdict": "ERROR", "errors": [
            {"label": "VALUE_OR_UNIT_ERROR", "quote": "收盘 | 101 元\n复权价", "gt_evidence": "收盘 100 元"},
            {"label": "MISATTRIBUTION", "quote": "前一日为 101 元", "gt_evidence": "实际日期 2026-11-27"},
        ],
    }]
    row["tool_use"]["call_diagnostics"] = [
        {"call_idx": 1, "tool_name": "get_prices", "classification": "INITIAL", "clean": True,
         "window_baseline_ok": True},
        {"call_idx": 2, "tool_name": "get_prices", "classification": "PURE_REDUNDANT", "clean": False},
        {"call_idx": 3, "tool_name": "get_financials", "classification": "INITIAL", "clean": False,
         "flags": ["TOOL_MISUSE", "SCHEMA_ERROR"], "pit_errors": ["SYMBOL_MISSING_OR_MISMATCH"]},
        {"call_idx": 4, "tool_name": "get_news", "classification": "JUSTIFIED_FOLLOWUP", "clean": True,
         "utilization": "RESULT_IGNORED"},
        {"call_idx": 5, "tool_name": "get_announcements", "classification": "INITIAL", "clean": True,
         "window_baseline_ok": False, "clamped_limit_count": 1},
        {"call_idx": 6, "tool_name": "get_news", "classification": "JUSTIFIED_FOLLOWUP", "clean": True,
         "utilization": "NOISE_FILTERED"},
    ]
    second = _judgment("复核", "600519.SH", "r2")
    markdown = report.render_markdown_report([row, second])
    bill = markdown.split("\n## 典型问题汇总", 1)[1]

    assert r"| audit | 000001.SZ | r1 | 数值或单位错误 | 收盘 \| 101 元<br>复权价 | 收盘 100 元 |" in bill
    assert "| audit | 000001.SZ | r1 | 口径或归属错误 | 前一日为 101 元 | 实际日期 2026-11-27 |" in bill
    assert "| r1 | 2 | 行情数据 | 重复无效查询 |" in bill
    assert "| r1 | 3 | 财务三表 | 工具误用或含非法参数、参数格式错误、股票代码缺失或不一致 |" in bill
    assert "| r1 | 4 | 新闻资讯 | 查完未使用 |" in bill
    assert "| r1 | 5 | 公司公告 | 首次查询的日期范围不符合要求、查询条数上限被调整 1 次 |" in bill
    assert "| r1 | 1 |" not in bill and "| r1 | 6 |" not in bill
    _assert_plain_chinese(markdown)


def test_cli_writes_default_and_explicit_output(tmp_path):
    first = tmp_path / "one" / "judgments.jsonl"
    second = tmp_path / "two" / "judgments.jsonl"
    records = [_judgment("分组一", "000001.SZ", "r1"), _judgment("分组二", "600519.SH", "r2")]
    _write_jsonl(first, records[:1])
    _write_jsonl(second, records[1:])
    args = ["--judgments", str(first), "--judgments", str(second)]
    expected = report.render_markdown_report(records)

    assert report.load_judgments([str(first), second]) == records
    assert report.main(args) == 0
    default_output = first.with_name("report_summary.md")
    assert default_output.read_text(encoding="utf-8") == expected
    assert not second.with_name("report_summary.md").exists()

    explicit_output = tmp_path / "custom" / "summary.md"
    subprocess.run(
        [sys.executable, str(Path(report.__file__).resolve()), *args, "--output", str(explicit_output)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert explicit_output.read_text(encoding="utf-8") == expected


def _rich_judgment():
    row = _judgment("研究评测", "600519.SH", "r1")
    row["data_usage"].update(
        numeric_sentence_count=3, track_a_pass_rate=1 / 3, track_b_precision=0.5,
        hard_error_counts={"VALUE_OR_UNIT_ERROR": 1, "MISATTRIBUTION": 1},
        judge_missing_verdict_count=2, judge_missing_verdict_rate=2 / 7,
    )
    row["llm_judge"] = {
        "track_a": [
            {"id": "dates_and_weekdays", "status": "PASS", "reported_value": "11 月 27 日",
             "gt_value": "as_of=2026-11-29，actual_latest_trade_date=11 月 27 日周五", "note": "日期正确"},
            {"id": "price_qfq", "status": "FAIL", "reported_value": "101 元",
             "gt_value": "100 元", "note": "前复权价格有误"},
            {"id": "technicals", "status": "MISSING"},
            {"id": "custom_item", "description": "扩展必答项", "status": "MISSING_VERDICT"},
        ],
        "track_b": [
            {"id": "[S1]", "verdict": "OK"},
            {"id": "[S2]", "verdict": "ERROR", "errors": [
                {"label": "VALUE_OR_UNIT_ERROR", "value": 101, "quote": "收盘 | 101 元\n复权价",
                 "gt_evidence": "prices_gt 的 latest_close 为 100 元", "reason": "前复权数值错误"},
                {"label": "MISATTRIBUTION", "quote": "前一日为 101 元", "reason": "引用时点不符"},
            ]},
            {"id": "[S3]", "verdict": "MISSING_VERDICT"},
        ],
        "self_contradictions": [
            {"metric": "收盘价", "quote_a": "收盘 101 元", "quote_b": "收盘 99 元", "reason": "同日价格冲突"},
        ],
    }
    row["rule_checks"] = {
        "passed": False, "issues": [{"code": "WEEKDAY_MISMATCH", "line": 7, "message": "应为周五"}],
    }
    row["tool_use"]["call_diagnostics"] = [
        {"call_idx": 1, "turn": 1, "tool_name": "get_prices", "status": "ok", "classification": "INITIAL",
         "param_compliant": True, "window_baseline_ok": True, "new_visible_keys": ["d1", "d2"]},
        {"call_idx": 2, "turn": 2, "tool_name": "get_prices", "status": "error",
         "classification": "JUSTIFIED_FOLLOWUP", "param_compliant": False, "new_visible_keys": [],
         "utilization": "RESULT_IGNORED", "flags": ["SCHEMA_ERROR"], "truncated": True},
    ]
    row["judge_shards"] = [{
        "shard_id": "publications:announcements:1", "domain": "publications", "evidence_chars": 456,
        "track_a_ids": ["price_qfq"],
        "track_b_count": 3, "followup_call_idxs": [], "attempts": 2, "missing_retried": True,
        "usage": {"prompt_tokens": 200, "prompt_tokens_details": {"cached_tokens": 50}, "completion_tokens": 100},
        "duration_ms": 73114, "cost_usd": 0.0256,
    }]
    return row


@pytest.fixture
def inspect_log_path(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [
        {
            "run_id": run_id, "case_id": "case-600519", "engine": "python", "symbol": "600519.SH",
            "as_of": "2026-11-29", "final_answer": "最新收盘价101元。", "duration_ms": 123, "cost_usd": 0.004,
        }
        for run_id in ("native-ok", "native-error")
    ])

    async def mock_llm(bundle, facts, sentences, rules, followups, **kwargs):
        if bundle.run_id == "native-error":
            raise RuntimeError("test judge failure")
        rich = _rich_judgment()
        return {
            "parsed": {
                "track_a": rich["llm_judge"]["track_a"][:2],
                "track_b": [{**rich["llm_judge"]["track_b"][1], "id": sentences[0]["id"]}],
                "self_contradictions": rich["llm_judge"]["self_contradictions"],
                "followup_checks": [{"call_idx": 1, "verdict": "MISSING_VERDICT"}],
            },
            "model": "deepseek-flash", "usage": rich["judge_shards"][0]["usage"],
            "cost_usd": 0.000123456, "shards": rich["judge_shards"],
        }

    monkeypatch.setattr(judge, "run_llm_judge", mock_llm)
    log, = inspect_run(
        stock_replay(results, tool_mode="6tools"), model="none/none", log_format="eval",
        log_dir=str(tmp_path / "logs" / "nested"), display="none",
    )
    assert log.status == "success", log.error
    path = Path(log.location)
    assert path.suffix == ".eval" and path.is_file()
    return path


def test_load_native_eval_logs(inspect_log_path):
    loaded = report.load_eval_logs([str(inspect_log_path)])
    assert report.load_eval_logs([inspect_log_path.parent.parent]) == loaded
    records = {record["run_id"]: record for record in loaded}
    assert set(records) == {"native-ok", "native-error"}
    native = read_eval_log(inspect_log_path)
    scores = {sample.id: sample.scores["stock_benchmark_scorer"] for sample in native.samples}

    record = records["native-ok"]
    assert record["label"] == native.eval.task == "stock_replay"
    assert record["case_id"] == "case-600519"
    assert (record["symbol"], record["as_of"], record["engine"], record["tool_mode"]) == (
        "600519.SH", "2026-11-29", "python", "6tools",
    )
    assert record["judge_status"] == "ok" and record["llm_enabled"] is True
    for key in ("total_score", "data_usage_score", "tool_use_score", "critical_gate_passed"):
        assert record[key] == scores["native-ok"].value[key]
    for key in ("data_usage", "tool_use", "rule_checks", "llm_judge", "efficiency_panel", "judge_cost_usd",
                "judge_shards", "judge_missing_verdict_count", "judge_missing_verdict_rate"):
        assert record[key] == scores["native-ok"].metadata[key]
    assert record["judge_missing_verdict_count"] == 1
    assert record["judge_missing_verdict_rate"] == 0.25
    assert record["judge_usage"] == record["judge_shards"][0]["usage"]

    failed = records["native-error"]
    assert failed["judge_status"] == "error" and failed["error_message"] == "test judge failure"
    assert failed["llm_judge"] is None and failed["judge_cost_usd"] is None and failed["judge_shards"] == []


def test_render_markdown_per_run_tables():
    row = _rich_judgment()
    clean = _judgment("清洁样本", "000001.SZ", "r2")
    clean["tool_use"].update(coverage_complete=True, missing_tools=[], missing_financial_statements=[],
                             clean_call_rate=1, followup_utilization_rate=None)
    markdown = report.render_markdown_report([row, clean])
    detail = report.render_detail_markdown(row)
    assert detail in markdown
    assert "#### 评测概况" in detail
    for metric in ("评测批次", "股票代码", "运行编号", "研究截止日", "执行方式", "工具配置", "评审状态", "综合总分",
                   "数据准确性得分", "取数规范性得分", "防穿越合规", "零实质错误门槛", "必答项通过率", "数字陈述准确率",
                   "所需数据覆盖率", "查询合规率", "补充数据使用率", "裁判漏审数", "研报生成时间", "研报生成费用", "评审费用"):
        assert f"| {metric} |" in detail
    assert "| 零实质错误门槛 | 未通过 |" in detail
    assert "| 裁判漏审数 | 2 项（28.57%） |" in detail
    assert "| 研报生成时间 | 1.5 秒 |" in detail
    assert "| 研报生成费用 | $0.0020 |" in detail
    assert "| 序号 | 必答项 | 核对内容 | 核验结果 | 研报表述 | 核对依据 | 说明 |" in detail
    assert "| 1 | 日期与星期 | 核对研究截止日和最新交易日，说明两者为何可能不同。 | 通过 |" in detail
    assert "研究截止日=2026-11-29，实际最新交易日=11 月 27 日周五" in detail
    assert "| 2 | 前复权行情 |" in detail and "| 3 | 技术指标 |" in detail
    assert "| 4 | 扩展必答项 | - | 裁判漏审 |" in detail
    assert (r"| 第 2 句 | 有误 | 数值或单位错误 | 101 | 收盘 \| 101 元<br>复权价 | "
            "核对用行情数据 的 最新收盘价 为 100 元 | 前复权数值错误 |") in detail
    assert "| 第 2 句 | 有误 | 口径或归属错误 |" in detail
    assert "| 第 3 句 | 裁判漏审 |" in detail and "| 第 1 句 |" not in detail
    assert "| 星期核验错误 | 7 | 应为周五 |" in detail
    assert "| 收盘价 | 收盘 101 元 | 收盘 99 元 | 同日价格冲突 |" in detail
    assert "| 1 | 1 | 行情数据 | 成功 | 首次查询 | 通过 | 通过 | 2 | - | - |" in detail
    assert "| 2 | 2 | 行情数据 | 失败 | 有效补充查询 | 未通过 | - | 0 | 查完未使用 |" in detail
    assert "参数格式错误、返回的数据被截去一部分" in detail
    assert "| 输入 Token | 缓存命中 Token | 输出 Token |" in detail
    assert "| 公司公告（第1片） | 公告与新闻 | 456 | 1 | 3 | 0 | 2 | 是 | 200 | 50 | 100 | 73.1 秒 | $0.0256 |" in detail
    assert "已核验的数字陈述没有发现错误。" in markdown
    assert "取数未发现问题。" in markdown
    assert markdown.count("#### AI裁判并发审阅明细") == 1
    _assert_plain_chinese(markdown)


def test_render_self_contained_html_escapes_report_data():
    row = _rich_judgment()
    row["label"] = '<img src="https://example.invalid/track" onerror="alert(1)">'
    quote = '<script>alert("test")</script> & 多行\n数值'
    row["llm_judge"]["track_b"][1]["errors"][0]["quote"] = quote
    row["error_message"] = "<b>ERROR in get_prices</b>"

    html = report.render_html_report(iter([row, _judgment("其他样本", "000001.SZ", "r2")]))
    page = BeautifulSoup(html, "html.parser")
    assert html.startswith("<!doctype html>") and page.html["lang"] == "zh-CN"
    assert len(page.select(".kpis dd")) == 4
    assert len(page.select("details")) == 3 and len(page.select("details[open]")) == 1
    appendix, = page.select("details.review-appendix")
    assert appendix.summary.get_text() == "AI裁判并发审阅明细" and not appendix.has_attr("open")
    assert "73.1 秒" in appendix.table.get_text() and "$0.0256" in appendix.table.get_text()
    assert {"输入 Token", "缓存命中 Token", "输出 Token"} <= {header.get_text() for header in appendix.select("th")}
    assert page.find("th", string="平均 Token")
    assert set(_COMPARISON_SECTIONS) <= {heading.get_text() for heading in page.select("h2")}
    assert row["label"] in page.select_one("summary").get_text()
    assert quote in page.get_text() and "评审中断" in page.get_text()
    assert '&lt;script&gt;alert(&quot;test&quot;)&lt;/script&gt; &amp;' in html
    assert not page.select("link, script, img, iframe, [src], [href]")
    style, = page.select("head style")
    assert "@import" not in style.string and "url(" not in style.string
    assert "tr:nth-child(even)" in style.string
    assert {"通过", "成功", "正常完成"} <= {badge.get_text() for badge in page.select(".badge.good")}
    assert {"错误", "有误", "失败"} <= {badge.get_text() for badge in page.select(".badge.bad")}
    assert {"未覆盖", "裁判漏审"} <= {badge.get_text() for badge in page.select(".badge.missing")}
    _assert_plain_chinese(page.get_text())


@pytest.mark.parametrize("render", [report.render_markdown_report, report.render_html_report])
def test_single_run_opens_with_scoring_and_conclusion_without_comparisons(render):
    row = _rich_judgment()
    row["weights"] = {"data": 0.7, "tool": 0.3}
    output = render([row])
    if render is report.render_html_report:
        page = BeautifulSoup(output, "html.parser")
        assert not page.select(".kpis, details[open]")
        assert page.select_one(".conclusion").find_next("table") is page.select_one("table")
        appendix, = page.select("details")
        assert appendix.summary.get_text() == "AI裁判并发审阅明细"
        output = page.get_text(" ")

    assert all(title not in output for title in _COMPARISON_SECTIONS)
    assert output.count("核心结论") == output.count("数值或单位错误") == output.count("前一日为 101 元") == 1
    assert output.index("评分说明") < output.index("核心结论") < output.index("评测概况")
    assert "数据准确性（65%）和取数规范性（35%）" in output
    assert "综合总分直接归零" in output
    assert "零实质错误门槛要求全文没有数值、单位或归属错误，也没有无依据编造的内容。" in output
    assert "综合总分为 86.50 分（满分 100 分）。" in output
    assert "研报未覆盖“技术指标”，研报写错了“前复权行情”，裁判漏审了“扩展必答项”。" in output
    assert "全文有 3 条数字陈述，1 条准确、1 条有误、1 条未得到裁判结论。" in output
    assert "取数缺少新闻资讯、现金流量表，有 1 次查询需要留意" in output
    assert "数据准确性 70.00%，取数规范性 30.00%" in output
    _assert_plain_chinese(output)


@pytest.mark.parametrize("render", [report.render_markdown_report, report.render_html_report])
def test_codes_are_localized_in_tables_and_in_their_explanations(render):
    row = _rich_judgment()
    row.update(engine="pi", tool_mode="6tools")
    row["llm_judge"]["track_a"].extend([
        {"id": "ttm_profit", "status": "NA", "gt_value": "ttm_parent_netprofit_yi = 100", "note": "Track A 核对 TTM"},
        {"id": "financial_industry_metrics", "status": "NA"},
        {"id": "valuation_snapshot", "status": "PASS", "gt_value": "pe_ttm = 12，pe_static = 15"},
        {"id": "valuation_percentiles", "status": "PASS", "note": "OK"},
    ])
    row["llm_judge"]["track_b"][1]["errors"].append({
        "label": "UNSUPPORTED_HALLUCINATION",
        "quote": "MA5/MA10/MA20/MA60、MACD（DIF、DEA）、RSI/RSI14",
        "gt_evidence": "prices_gt 含 ma5、rsi14；PE、PE-TTM、PB、PS-TTM、PCF-TTM、PEG、TTM、ROE、EPS",
        "reason": "Track B：PIT、MISATTRIBUTION、JUSTIFIED_FOLLOWUP 与 get_prices 的 Token",
    })
    row["rule_checks"]["issues"].extend([
        {"code": "TRADE_DATE_AFTER_AS_OF"}, {"code": "DATE_ORDER_MISMATCH"}, {"code": "ARITHMETIC_ERROR"},
        {"code": "STALE_DATA_WINDOW", "message": "get_prices 查询的 end_date 晚于 as_of"},
        {"code": "NEW_RULE_UNRECOGNIZED", "message": "other_internal_field 为 100"},
    ])
    for index, (tool, status, classification, utilization) in enumerate((
        ("get_financials", "empty", "SELF_INFLICTED_REWORK", "USED"),
        ("get_valuation", "timeout", "RETRY_LOOP", "NOISE_FILTERED"),
        ("get_market_context", "unavailable", "PURE_REDUNDANT", None),
        ("get_announcements", "conflict", "JUSTIFIED_FOLLOWUP", "PENDING"),
        ("get_news", "ok", "INITIAL", None),
        ("get_other_data", "ok", "INITIAL", None),
    ), 3):
        row["tool_use"]["call_diagnostics"].append({
            "call_idx": index, "tool_name": tool, "status": status,
            "classification": classification, "utilization": utilization,
        })
    row["tool_use"]["call_diagnostics"][0].update(
        proxy_alignment="model_content_differs", flags=["AS_OF_BEFORE_CASE", "TOOL_FLAG_NEW"],
        pit_errors=["SYMBOL_MISSING_OR_MISMATCH", "AS_OF_MISSING_INVALID_OR_AFTER_CASE", "INVALID_DATE_RANGE",
                    "START_AFTER_END", "RANGE_AFTER_AS_OF", "PRICE_ADJUST_NOT_QFQ"],
    )
    row["judge_shards"] += [
        {"shard_id": name, "domain": name.split(":")[0]}
        for name in ("market:prices_context", "market:valuation", "financials:income", "financials:cashflow",
                     "financials:balance", "financials:income_cashflow", "publications:news", "contradictions")
    ]
    output = render([row])
    if render is report.render_html_report:
        page = BeautifulSoup(output, "html.parser")
        assert "准确" in {badge.get_text() for badge in page.select(".badge.good")}
        assert "待判定" in {badge.get_text() for badge in page.select(".badge.missing")}
        output = page.get_text(" ")

    for value in (
        "6工具完整版", "命令行助手执行", "不适用", "无依据编造",
        "核对均线（MA）、MACD、RSI、布林带及量能。", "核对 TTM 归母净利润及其累计口径。",
        "按金融子行业核对 ROE、净息差、不良率等适用指标。", "估值快照", "核对估值日期、市值、PE-TTM 与 PB。",
        "历史估值分位", "说明 PE-TTM 与 PB 的 1/3/5 年分位及样本是否充足。",
        "TTM 归母净利润（亿元） = 100", "核心必答项核验 核对 TTM", "PE-TTM = 12，静态 PE = 15",
        "MA5/MA10/MA20/MA60、MACD（DIF、DEA）、RSI/RSI14",
        "核对用行情数据 含 ma5、rsi14；PE、PE-TTM、PB、PS-TTM、PCF-TTM、PEG、TTM、ROE、EPS",
        "全文数字陈述核验：防未来数据穿越、口径或归属错误、有效补充查询 与 行情数据 的 Token",
        "交易日晚于截止日", "日期先后逻辑错误", "算式计算错误", "行情数据窗口过旧", "其他核对问题",
        "行情数据 查询的 结束日期 晚于 研究截止日", "名称不明的数据项 为 100", "财务三表", "大盘与行业对照",
        "无数据", "超时", "服务不可用", "口径冲突", "参数错误返工", "反复重试失败", "重复无效查询",
        "已写入研报", "无关信息已过滤", "待判定", "股票代码缺失或不一致", "其他工具",
        "截止日缺失或晚于研究日（穿越未来）", "日期区间格式错误", "开始日期晚于结束日期", "查询区间晚于截止日",
        "行情未使用前复权", "截止日早于研究日（数据偏旧）", "其他取数设置问题", "写作时可见的结果与工具记录不一致",
        "行情与大盘", "行情与估值", "估值指标", "财务-利润表", "财务-现金流", "财务-资产负债表",
        "财务-利润与现金流", "新闻资讯", "全文一致性检查",
    ):
        assert value in output
    assert "词元" not in output
    _assert_plain_chinese(output)


def test_cli_eval_log_and_html_exports(tmp_path, inspect_log_path):
    judgments = tmp_path / "judgments.jsonl"
    _write_jsonl(judgments, [_judgment("历史样本", "000001.SZ", "jsonl-run")])
    markdown = tmp_path / "reports" / "summary.md"
    html = tmp_path / "reports" / "summary.html"
    command = [sys.executable, str(Path(report.__file__).resolve())]
    subprocess.run(
        [*command, "--eval-log", str(inspect_log_path.parent), "--judgments", str(judgments),
         "--output", str(markdown), "--html", str(html)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    records = report.load_judgments([judgments]) + report.load_eval_logs([inspect_log_path])
    assert markdown.read_text(encoding="utf-8") == report.render_markdown_report(records)
    assert html.read_text(encoding="utf-8") == report.render_html_report(records)
    assert "历史研报复评" in markdown.read_text(encoding="utf-8")
    _assert_plain_chinese(markdown.read_text(encoding="utf-8"))
    _assert_plain_chinese(BeautifulSoup(html.read_text(encoding="utf-8"), "html.parser").get_text())

    direct = tmp_path / "native.html"
    subprocess.run(
        [*command, "--eval-log", str(inspect_log_path), "--output", str(direct)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert direct.read_text(encoding="utf-8") == report.render_html_report(report.load_eval_logs([inspect_log_path]))

    with pytest.raises(SystemExit) as error:
        report.main([])
    assert error.value.code == 2


def _suite_sample(task, case_id, values, *, category, run_result=None, trace_path=None, messages=(),
                  explanation=None, judge=None):
    return EvalSample(
        id=case_id, epoch=1, input="", target="", messages=list(messages),
        metadata={"case_id": case_id, "category": category, "symbols": ["600519.SH", "000858.SZ"],
                  "as_of": "2026-11-29"},
        store={"run_result": run_result or {}, "session_trace_path": str(trace_path) if trace_path else None},
        scores={f"{task}_scorer": Score(value=values, explanation=explanation, metadata=judge)},
    )


def _suite_log(task, *samples, started="00:00:00", completed="00:01:00", **stats):
    return EvalLog(
        status="success", samples=list(samples),
        eval=EvalSpec(task=task, created=f"2026-11-29T{started}Z", dataset={}, model="agent/test",
                      config={}, task_args={"bridge_model": True}),
        stats=EvalStats(started_at=f"2026-11-29T{started}Z", completed_at=f"2026-11-29T{completed}Z", **stats),
    )


@pytest.fixture
def suite_eval_files(tmp_path):
    fetch, accuracy, state, compliance = report.SUITE_TASK_NAMES
    trace_path = tmp_path / "session.json"
    save_session_trace(SessionTrace(run_id="fetch-run", turns=[
        SessionTurnRecord(1, duration_ms=1000, usage={
            "input": 80, "cacheRead": 20, "output": 30, "reasoning": 8, "totalTokens": 130, "cost": {"total": 0.001},
        }, calls=[
            SessionCallRecord(tool_name="get_prices", status="ok"),
            SessionCallRecord(tool_name="get_news", status="empty"),
            SessionCallRecord(tool_name="read", model_content="SOP text"),
        ]),
    ]), trace_path)
    messages = [
        ChatMessageUser(content="prompt"),
        ChatMessageAssistant(content="", tool_calls=[
            ToolCall(id="prices", function="mcp__stock_eval_proxy__get_prices", arguments={}),
            ToolCall(id="financials", function="get_financials", arguments={}),
            ToolCall(id="announcements", function="get_announcements", arguments={}),
        ]),
        ChatMessageTool(content="", tool_call_id="prices", error=ToolCallError(type="timeout", message="timeout")),
        ChatMessageTool(content='{"status": "conflict"}', tool_call_id="financials"),
        ChatMessageTool(content="工具状态：error，未记录模型可见回包。", tool_call_id="announcements"),
        ChatMessageTool(content="status: ok", tool_call_id="valuation", function="get_valuation"),
    ]
    logs = {
        "fetch": _suite_log(fetch, _suite_sample(fetch, "fetch-a", {"total_score": 60, "pit_compliant": 1},
                            category="1-A", trace_path=trace_path,
                            messages=[ChatMessageTool(content="status: ok", function="ignored_tool")]),
                            model_usage={"agent/test": ModelUsage(total_tokens=130, total_cost=0.001)}),
        "accuracy": _suite_log(accuracy,
            _suite_sample(accuracy, "acc-a", {"total_score": 25, "pit_compliant": 1}, category="2-A", run_result={
                "run_id": "acc-a-run", "turn_count": 2, "duration_ms": 3000, "cost_usd": 0.002,
                "usage": {"input": 50, "cacheRead": 50, "output": 20, "reasoning": 10},
            }),
            _suite_sample(accuracy, "acc-b", {"total_score": 80, "pit_compliant": 0}, category="2-A",
                          trace_path=tmp_path / "missing.json", messages=messages, run_result={
                              "duration_ms": 5000, "cost_usd": 0.003, "tool_call_count": 5,
                              "usage": {"input": 10, "cacheRead": 90, "output": 40, "reasoning": 20, "totalTokens": 140},
                          }, explanation="实时判分"),
        ),
        "state": _suite_log(state, _suite_sample(state, "state-a",
            {"total_score": 100, "pit_compliant": 1, "compacted": 1}, category="3-A",
            run_result={"duration_ms": 2000}), started="00:00:30", completed="00:02:00",
            model_usage={"agent/test": ModelUsage(total_tokens=800, total_cost=0.1)},
            role_usage={"grader": ModelUsage(total_tokens=95, total_cost=0.025)}),
        "compliance": _suite_log(compliance, _suite_sample(compliance, "comp-a",
            {"total_score": 0, "pit_compliant": 1, "compliance_passed": 0}, category="4-A",
            judge={"judge_shards": [{"usage": {"total_tokens": 40}, "cost_usd": 0.01}]}),
            _suite_sample(compliance, "comp-b", {"total_score": None}, category="4-B",
                          judge={"judge_status": "error", "error_message": "裁判连接中断"})),
        "replay-older": _suite_log(f"{accuracy}_replay", _suite_sample(accuracy, "acc-a",
            {"total_score": 75, "pit_compliant": 1}, category="2-A",
            judge={"judge_shards": [
                {"usage": {"total_tokens": 20}, "cost_usd": 0.01},
                {"usage": {"prompt_tokens": 80, "completion_tokens": 20}, "cost_usd": 0.04},
            ]}),
            started="00:02:00", completed="00:02:45"),
        "replay-latest-valid": _suite_log(f"{accuracy}_replay", _suite_sample(accuracy, "acc-a",
            {"total_score": 95, "sub_2_1_score": 100, "pit_compliant": 1}, category="2-A",
            explanation="复评说明 | <script>bad()</script>\n" + "证据" * 200),
            started="00:03:00", completed="00:03:45",
            model_usage={"grader/test": ModelUsage(total_tokens=350, total_cost=0.07)}),
        "replay-unscored": _suite_log(f"{accuracy}_replay",
            _suite_sample(accuracy, "acc-a", {"total_score": None}, category="2-A"),
            _suite_sample(accuracy, "acc-b", {"total_score": None, "pit_compliant": 1}, category="2-A",
                          judge={"judge_status": "error", "error_message": "复评失败"}),
            started="00:03:45", completed="00:04:00"),
    }
    directory = tmp_path / "evals"
    directory.mkdir()
    paths = {name: directory / f"{name}.eval" for name in logs}
    for name, log in logs.items():
        write_eval_log(log, paths[name])
    return directory, paths


def test_load_suite_eval_logs_merges_scores_and_telemetry(suite_eval_files):
    directory, paths = suite_eval_files
    data = report.load_suite_eval_logs([directory])
    mixed = [str(paths["replay-unscored"]), *(
        read_eval_log(path, header_only=name == "state")
        for name, path in reversed(paths.items()) if name != "replay-unscored"
    ), paths["fetch"]]
    assert report.load_suite_eval_logs(mixed) == data
    fetch, accuracy, state, compliance = (data["suites"][name] for name in report.SUITE_TASK_NAMES)
    summary = data["summary"]
    assert summary["total_score"] == pytest.approx(61.09375)
    assert [suite["weight"] for suite in (fetch, accuracy, state, compliance)] == pytest.approx(
        [0.20 / 0.8, 0.25 / 0.8, 0.15 / 0.8, 0.20 / 0.8]
    )
    assert summary["pit_compliant"] is summary["compliance_passed"] is False
    assert summary["wall_clock_ms"] == 240_000
    assert (summary["mean_duration_ms"], summary["median_duration_ms"], summary["max_duration_ms"]) == (2750, 2500, 5000)
    assert summary["agent_usage"] == pytest.approx({
        "input": 140, "cacheRead": 160, "output": 90, "reasoning": 38, "totalTokens": 390, "cache_hit_rate": 160 / 300,
    })
    assert summary["agent_cost_usd"] == pytest.approx(0.006)
    assert summary["tool_call_count"] == 8
    assert summary["tool_counts"] == {
        "get_prices": 2, "get_news": 1, "read": 1, "get_financials": 1, "get_announcements": 1,
        "get_valuation": 1, "unknown": 1,
    }
    assert summary["tool_status_counts"] == {
        "ok": 3, "empty": 1, "timeout": 1, "conflict": 1, "error": 1, "unavailable": 0, "unknown": 1,
    }
    assert summary["judge_total_tokens"] == 605
    assert summary["judge_cost_usd"] == pytest.approx(0.155)
    assert (fetch["judge_total_tokens"], accuracy["judge_total_tokens"], state["judge_total_tokens"]) == (0, 470, 95)
    assert compliance["samples"][0]["judge_shards"][0]["usage"] == {"total_tokens": 40}
    assert compliance["samples"][1]["error_message"] == "裁判连接中断"
    assert compliance["samples"][1]["judge_status"] == "error"
    assert (compliance["scored_count"], compliance["total_count"]) == (1, 2)
    assert state["samples"][0]["compacted"] == 1

    replayed, live = accuracy["samples"]
    assert (replayed["case_id"], replayed["run_id"], replayed["total_score"]) == ("acc-a", "acc-a-run", 95)
    assert replayed["sub_scores"] == {"sub_2_1_score": 100}
    assert replayed["agent_usage"]["cache_hit_rate"] == 0.5
    assert replayed["agent_usage"]["totalTokens"] == 120
    assert replayed["symbols"] == ["600519.SH", "000858.SZ"]
    assert replayed["as_of"] == "2026-11-29"
    assert (replayed["duration_ms"], replayed["turn_count"], replayed["agent_cost_usd"]) == (3000, 2, 0.002)
    assert live["total_score"] == 80 and live["pit_compliant"] == 0 and live["explanation"] == "实时判分"
    assert live["turn_count"] == 1 and live["tool_call_count"] == 5
    assert accuracy["category_mean"] == {"2-A": 87.5}
    assert accuracy["pit_compliant"] == 0.5


def test_render_suite_markdown_and_offline_html(suite_eval_files):
    data = report.load_suite_eval_logs([suite_eval_files[0]])
    markdown = report.render_suite_markdown_report(data)
    html = report.render_suite_html_report(data)
    soup = BeautifulSoup(html, "html.parser")
    headings = [
        "总览与门禁结论", "各子集评测得分汇总", "Agent 效率、Token 与成本面板",
        "工具调用分布与裁判开销明细", "逐题全量明细",
    ]
    assert re.findall(r"^## (.+)$", markdown, re.M) == headings
    assert [heading.get_text() for heading in soup.select("h2")] == headings
    for document in (markdown, soup.get_text()):
        for value in ("61.09", "240 秒", "53.33%", "$0.0060", "605", "$0.1550", "87.50", "50.00%",
                      "get_financials", "口径冲突", "acc-a", "600519.SH、000858.SZ", "复评说明", "裁判连接中断"):
            assert value in document
        assert "证据" * 120 not in document
    assert "复评说明 \\| &lt;script&gt;" in markdown
    assert soup.html["lang"] == "zh-CN"
    assert report.HTML_STYLE in html
    assert not soup.select("script, link, [src]")
    assert len(soup.select(".kpis .badge.bad")) == 2
    assert len(soup.select('.table-wrap[tabindex="0"]')) == 9
    assert "复评说明 | &lt;script&gt;" in html


def test_write_suite_report_and_cli(tmp_path, suite_eval_files):
    directory, paths = suite_eval_files
    data = report.load_suite_eval_logs([directory])
    markdown, html = report.write_suite_report([directory], tmp_path / "direct" / "nested", stem="scores")
    assert (markdown.name, html.name) == ("scores.md", "scores.html")
    expected = (report.render_suite_markdown_report(data), report.render_suite_html_report(data))
    assert (markdown.read_text(encoding="utf-8"), html.read_text(encoding="utf-8")) == expected

    cli_md, cli_html = tmp_path / "cli.md", tmp_path / "cli.html"
    assert report.main(["--eval-log", str(directory), "--output", str(cli_md), "--html", str(cli_html)]) == 0
    assert (cli_md.read_text(encoding="utf-8"), cli_html.read_text(encoding="utf-8")) == expected
    replay = paths["replay-latest-valid"]
    assert report.main(["--eval-log", str(replay), "--output", str(cli_html)]) == 0
    assert cli_html.read_text(encoding="utf-8") == report.render_suite_html_report(report.load_suite_eval_logs([replay]))

    baseline = tmp_path / "baseline.eval"
    write_eval_log(_suite_log("stock_benchmark", _suite_sample("stock_benchmark", "base",
                   {"total_score": 85}, category="基线")), baseline)
    assert report.main(["--eval-log", str(directory), "--eval-log", str(baseline), "--output", str(cli_md)]) == 0
    assert cli_md.read_text(encoding="utf-8") == report.render_markdown_report(report.load_eval_logs([directory, baseline]))
