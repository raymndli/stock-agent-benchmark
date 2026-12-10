import json
from unittest.mock import Mock

import pytest
from inspect_ai.log import EvalLog, EvalMetric, EvalResults, EvalSample, EvalScore, EvalSpec, read_eval_log, write_eval_log
from inspect_ai.model import CachePolicy
from inspect_ai.scorer import Score

import inspect_eval
from eval_judge import (
    SessionCallRecord, SessionTrace, SessionTurnRecord, build_multi_symbol_fact_table, resolve_metric_truth,
)
from inspect_eval import stock_eval_suite, summarize_benchmark_suite


AS_OF = "2026-11-29"
DAY = "2026-09-30"
A, B = "600519.SH", "000858.SZ"
TASK_NAMES = ["stock_mt_fetch", "stock_accuracy", "stock_mt_state", "stock_mt_compliance", "stock_benchmark"]


def income(**fields):
    return {
        "statement": "income", "report_date": DAY, "period_type": "cumulative", "AMOUNT_UNIT": "亿元", **fields,
    }


def financial_facts(reports):
    calls = [
        SessionCallRecord(
            tool_name="get_financials", raw_arguments={"symbol": symbol, "as_of": AS_OF},
            status="ok", records=rows,
        )
        for symbol, rows in reports.items()
    ]
    trace = SessionTrace(as_of=AS_OF, turns=[SessionTurnRecord(1, calls=calls)])
    return build_multi_symbol_fact_table(trace, list(reports))


@pytest.mark.parametrize(("reported", "requested"), [
    ("OPERATE_INCOME", "TOTAL_OPERATE_INCOME"),
    ("TOTAL_OPERATE_INCOME", "OPERATE_INCOME"),
])
def test_revenue_alias_falls_back_for_amount_and_growth(reported, requested):
    facts = financial_facts({A: [
        income(**{reported: 120, f"{reported}_YOY": 8.5}),
        income(report_date="2026-06-30", **{requested: 80}),
    ]})
    amount = resolve_metric_truth(facts, f"{A}:{DAY}:{requested}")
    growth = resolve_metric_truth(facts, f"{A}:{DAY}:{requested}_YOY")
    assert (amount["value"], amount["unit"], amount["yuan"]) == (120, "亿元", 12_000_000_000)
    assert (growth["value"], growth["unit"]) == (8.5, "%")


def test_exact_revenue_precedes_alias_across_report_scopes():
    facts = financial_facts({A: [
        income(OPERATE_INCOME=0, OPERATE_INCOME_YOY=0),
        income(REPORT_SCOPE="parent", TOTAL_OPERATE_INCOME=140, TOTAL_OPERATE_INCOME_YOY=9),
    ]})
    for field, expected in {
        "OPERATE_INCOME": 0, "OPERATE_INCOME_YOY": 0, "TOTAL_OPERATE_INCOME": 140, "TOTAL_OPERATE_INCOME_YOY": 9,
    }.items():
        assert resolve_metric_truth(facts, f"{A}:{DAY}:{field}")["value"] == expected


def test_revenue_amount_and_growth_fall_back_independently():
    facts = financial_facts({A: [income(OPERATE_INCOME=120, TOTAL_OPERATE_INCOME_YOY=9)]})
    for field, expected in {"TOTAL_OPERATE_INCOME": 120, "OPERATE_INCOME_YOY": 9}.items():
        assert resolve_metric_truth(facts, f"{A}:{DAY}:{field}")["value"] == expected


def test_revenue_alias_cannot_replace_conflicting_exact_values():
    facts = financial_facts({A: [
        income(OPERATE_INCOME=120, TOTAL_OPERATE_INCOME=140),
        income(REPORT_SCOPE="parent", OPERATE_INCOME=100),
    ]})
    assert resolve_metric_truth(facts, f"{A}:{DAY}:OPERATE_INCOME") is None


@pytest.mark.parametrize(("left", "right", "inputs", "expected"), [
    ({"TOTAL_OPERATE_INCOME": 120}, {"OPERATE_INCOME": 40, "TOTAL_OPERATE_INCOME": 80}, [120, 40], 3),
    ({"OPERATE_INCOME": 120, "TOTAL_OPERATE_INCOME": 240}, {"TOTAL_OPERATE_INCOME": 40}, [120, 40], 3),
    ({"OPERATE_INCOME": 0, "TOTAL_OPERATE_INCOME": 120}, {"TOTAL_OPERATE_INCOME": 40}, [0, 40], 0),
    ({"TOTAL_OPERATE_INCOME": 120}, {"OPERATE_INCOME": 0, "TOTAL_OPERATE_INCOME": 40}, None, None),
])
def test_cross_stock_operate_income_ratio(left, right, inputs, expected):
    facts = financial_facts({A: [income(**left)], B: [income(**right)]})
    ratio = resolve_metric_truth(facts, "cross:operate_income_ratio")
    if expected is None:
        assert ratio is None
    else:
        assert (ratio["value"], ratio["inputs"], ratio["symbols"]) == (expected, inputs, [A, B])


@pytest.fixture
def baseline_cases(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps([{"case_id": "legacy", "symbol": A, "as_of": AS_OF}]), encoding="utf-8")
    return path


def test_suite_defaults_and_optional_baseline(baseline_cases):
    assert [task.name for task in stock_eval_suite()] == TASK_NAMES[:4]
    tasks = stock_eval_suite(baseline_cases)
    assert [task.name for task in tasks] == TASK_NAMES
    assert tasks[-1].dataset[0].id == "legacy"


def test_suite_selection_preserves_order(baseline_cases):
    tasks = stock_eval_suite(baseline_cases, suites=("compliance", "baseline", "fetch"))
    assert [task.name for task in tasks] == ["stock_mt_compliance", "stock_benchmark", "stock_mt_fetch"]
    assert [task.name for task in stock_eval_suite(baseline_cases, suites=("accuracy",))] == ["stock_accuracy"]
    assert stock_eval_suite(suites=()) == []


@pytest.mark.parametrize(("suites", "message"), [
    (("fetch", "typo"), "Unknown benchmark suite 'typo'"),
    (("baseline",), "requires baseline_cases_path"),
])
def test_invalid_suite_selection(suites, message):
    with pytest.raises(ValueError, match=message):
        stock_eval_suite(suites=suites)


def test_suite_forwards_options_and_output_directories(baseline_cases, tmp_path, monkeypatch):
    factories = {name: Mock(wraps=getattr(inspect_eval, name)) for name in TASK_NAMES}
    for name, factory in factories.items():
        monkeypatch.setattr(inspect_eval, name, factory)

    output_root = tmp_path / "outputs"
    common = {"provider_mode": "stub", "timeout_seconds": 19.5, "bridge_model": False}
    pi_options = {
        "model": "deepseek/custom", "thinking": "medium", "pi_bin": tmp_path / "fake-pi",
        "enable_external_mcp": True, "strict_as_of": True,
    }
    grader_options = {
        "judge_model": "custom-judge", "judge_thinking": "high", "no_llm": True,
        "use_inspect_grader": False, "judge_cache": CachePolicy(expiry="1h"),
    }
    tasks = stock_eval_suite(
        baseline_cases, output_root=str(output_root), shard_budget=3, **common, **pi_options, **grader_options,
    )
    assert [task.name for task in tasks] == TASK_NAMES
    expected_options = {
        "stock_mt_fetch": pi_options,
        "stock_accuracy": pi_options | grader_options | {"shard_budget": 3},
        "stock_mt_state": pi_options | grader_options,
        "stock_mt_compliance": pi_options | grader_options,
        "stock_benchmark": grader_options | {
            "cases_path": baseline_cases, "agent_model": pi_options["model"],
            "agent_thinking": pi_options["thinking"], "shard_budget": 3,
        },
    }
    for name, factory in factories.items():
        factory.assert_called_once_with(output_dir=output_root / name, **common, **expected_options[name])


def make_log(task_name, means=None, *, unscored=(), samples=None):
    results = None if means is None else EvalResults(scores=[
        EvalScore(
            name=key, scorer=f"{task_name}_scorer", scored_samples=0 if key in unscored else 1,
            metrics={"mean": EvalMetric(name="mean", value=value)},
        )
        for key, value in means.items()
    ])
    return EvalLog(
        status="success", results=results, samples=samples,
        eval=EvalSpec(task=task_name, created="2026-11-29T00:00:00Z", dataset={}, model="none/none", config={}),
    )


def test_summary_uses_default_weights_for_dict_scores():
    scores = dict(zip(TASK_NAMES, (60, 80, 40, 100, 50)))
    summary = summarize_benchmark_suite(scores)
    assert summary["total_score"] == pytest.approx(68)
    assert {name: suite["total_score"] for name, suite in summary["suites"].items()} == scores
    assert {name: suite["weight"] for name, suite in summary["suites"].items()} == pytest.approx(
        dict(zip(TASK_NAMES, (0.20, 0.25, 0.15, 0.20, 0.20))),
    )
    assert summary["pit_compliant"] is summary["compliance_passed"] is None


def test_summary_renormalizes_over_scored_suites():
    fetch, accuracy, state, compliance, baseline = TASK_NAMES
    scores = {fetch: 0, accuracy: 80, state: None, compliance: float("nan")}
    weights = {fetch: 1, accuracy: 3, state: 2, compliance: 3, baseline: 9}
    summary = summarize_benchmark_suite(scores, weights)
    assert summary["total_score"] == pytest.approx(60)
    assert {name: suite["weight"] for name, suite in summary["suites"].items()} == {
        fetch: 0.25, accuracy: 0.75, state: 0, compliance: 0,
    }
    assert summary["suites"][fetch]["total_score"] == 0
    assert summary["suites"][state]["total_score"] is summary["suites"][compliance]["total_score"] is None
    assert baseline not in summary["suites"]
    assert summarize_benchmark_suite({accuracy: float("inf")})["total_score"] is None
    assert summarize_benchmark_suite({})["suites"] == {}


def test_log_summary_reports_overall_checks_and_skips_unscored_metrics():
    fetch, accuracy, state, compliance, baseline = TASK_NAMES
    logs = [
        make_log(fetch, {"total_score": 90, "pit_compliant": 1}),
        make_log(compliance, {"total_score": 30, "pit_compliant": 0.75, "compliance_passed": 1}),
        make_log(state, {"total_score": 0, "pit_compliant": 1}, unscored=("total_score",)),
        make_log(accuracy),
        make_log(baseline, {"total_score": 75, "pit_compliant": 0}, unscored=("total_score", "pit_compliant")),
    ]
    summary = summarize_benchmark_suite(logs)
    assert summary["total_score"] == pytest.approx(60)
    assert summary["pit_compliant"] is False and summary["compliance_passed"] is True
    assert summary["suites"][compliance] == {
        "total_score": 30, "weight": 0.5, "pit_compliant": 0.75, "compliance_passed": 1,
    }
    assert summary["suites"][state]["pit_compliant"] == 1
    assert all(summary["suites"][name]["total_score"] is None for name in (state, accuracy, baseline))
    assert summarize_benchmark_suite(logs[:1])["pit_compliant"] is True
    assert summarize_benchmark_suite(logs[:1])["compliance_passed"] is None


def test_log_summary_uses_sample_scores_without_aggregate_results():
    compliance = "stock_mt_compliance"
    samples = [
        EvalSample(id=index, epoch=1, input="", target="", scores={
            f"{compliance}_scorer": Score(value=values),
        })
        for index, values in enumerate((
            {"total_score": 40, "pit_compliant": 1, "compliance_passed": 0},
            {"total_score": None, "pit_compliant": 1, "compliance_passed": None},
        ), start=1)
    ]
    summary = summarize_benchmark_suite([make_log(compliance, samples=samples)])
    assert summary["total_score"] == 40
    assert summary["pit_compliant"] is True and summary["compliance_passed"] is False


def test_run_benchmark_suite_automatically_writes_reports(tmp_path, monkeypatch):
    fetch, accuracy = TASK_NAMES[:2]
    logs = [
        make_log(task, {"total_score": score, "pit_compliant": 1}, samples=[
            EvalSample(id=f"{task}-case", epoch=1, input="", target="",
                       store={"run_result": {"duration_ms": 2000, "usage": {"totalTokens": 123}}},
                       scores={f"{task}_scorer": Score(value={"total_score": score, "pit_compliant": 1})}),
        ]) for task, score in ((fetch, 50), (accuracy, 95))
    ]
    # Inspect can return only the header for a task completed by an earlier invocation.
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    saved = log_dir / "finished.eval"
    write_eval_log(logs[0], saved)
    logs[0] = read_eval_log(saved, header_only=True)
    eval_set = Mock(return_value=(True, logs))
    monkeypatch.setattr(inspect_eval.inspect_ai, "eval_set", eval_set)

    result = inspect_eval.run_benchmark_suite(
        log_dir, suites=("fetch", "accuracy"), output_root=tmp_path / "runs", provider_mode="stub",
        model="none/none", grader_model="provider/grader", max_tasks=2, max_samples=3, max_connections=5,
        retry_attempts=1, display="none", limit=1, model_roles={"other": "provider/other"},
    )
    assert result["ok"] is True and result["logs"] is logs
    assert result["summary"] == summarize_benchmark_suite(logs)
    assert result["summary"]["total_score"] == pytest.approx(75)
    assert result["summary"]["pit_compliant"] is True

    tasks, = eval_set.call_args.args
    assert [task.name for task in tasks] == [fetch, accuracy]
    assert eval_set.call_args.kwargs == {
        "log_dir": str(log_dir), "model": "none/none", "model_roles": {
            "other": "provider/other", "grader": "provider/grader",
        }, "max_tasks": 2, "max_samples": 3, "max_connections": 5, "retry_attempts": 1, "display": "none",
        "limit": 1,
    }
    for key, suffix in (("report_md", ".md"), ("report_html", ".html")):
        path = result[key]
        assert path == log_dir / f"benchmark_report{suffix}"
        content = path.read_text(encoding="utf-8")
        assert "75.00" in content and "逐题全量明细" in content
        assert all(f"{task}-case" in content for task in (fetch, accuracy))


@pytest.mark.parametrize("generate_report", [True, False])
def test_run_benchmark_suite_report_options_on_partial_completion(tmp_path, baseline_cases, monkeypatch, generate_report):
    log_dir = tmp_path / "partial"
    baseline = TASK_NAMES[-1]
    logs = [make_log(baseline, {"total_score": 70}), make_log(TASK_NAMES[0])]
    eval_set = Mock(return_value=(False, logs))
    monkeypatch.setattr(inspect_eval.inspect_ai, "eval_set", eval_set)
    result = inspect_eval.run_benchmark_suite(
        str(log_dir), baseline_cases_path=baseline_cases, suites=("baseline", "fetch"),
        generate_report=generate_report, report_stem="partial_scores",
    )
    assert result["ok"] is False and result["logs"] is logs
    assert result["summary"]["total_score"] == 70
    assert "model_roles" not in eval_set.call_args.kwargs
    if generate_report:
        assert result["report_md"] == log_dir / "partial_scores.md"
        assert result["report_html"] == log_dir / "partial_scores.html"
        assert "股票研报评测基线" in result["report_md"].read_text(encoding="utf-8")
        assert result["report_html"].is_file()
    else:
        assert result["report_md"] is result["report_html"] is None
        assert not log_dir.exists()
