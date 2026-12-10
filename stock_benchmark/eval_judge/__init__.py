"""Deterministic benchmark judge for persisted stock research runs."""

from benchmark_paths import ensure_agent_on_path

ensure_agent_on_path()

from .accuracy_judge import evaluate_accuracy_case
from .calc_tool import inspect_calculator_tool, safe_calculate
from .compliance_judge import evaluate_compliance_case, scan_compliance_candidates
from .fact_table import build_fact_table, build_multi_symbol_fact_table, extract_numeric_sentences, resolve_metric_truth, run_rule_checks
from .fetch_judge import evaluate_fetch_case
from .llm_judge import (
    SHARD_EVIDENCE_BUDGET,
    build_judge_messages,
    merge_followup_verdicts,
    merge_shard_verdicts,
    parse_judge_response,
    plan_judge_shards,
    run_llm_judge,
    summarize_data_usage,
)
from .loader import CallRecord, RunBundle, load_results_jsonl, load_run_bundle
from .session_trace import (
    SessionCallRecord,
    SessionTrace,
    SessionTurnRecord,
    build_session_trace_from_turns,
    extract_record_pks,
    load_session_trace,
    save_session_trace,
)
from .state_judge import evaluate_state_case
from .tool_judge import evaluate_tool_use

__all__ = [
    "CallRecord", "RunBundle", "build_fact_table", "evaluate_tool_use",
    "build_multi_symbol_fact_table", "resolve_metric_truth", "safe_calculate", "inspect_calculator_tool",
    "evaluate_accuracy_case",
    "evaluate_compliance_case", "scan_compliance_candidates",
    "evaluate_fetch_case",
    "evaluate_state_case",
    "extract_numeric_sentences", "load_results_jsonl", "load_run_bundle", "run_rule_checks",
    "build_judge_messages", "merge_followup_verdicts", "parse_judge_response", "run_llm_judge", "summarize_data_usage",
    "SHARD_EVIDENCE_BUDGET", "merge_shard_verdicts", "plan_judge_shards",
    "SessionCallRecord", "SessionTrace", "SessionTurnRecord", "build_session_trace_from_turns",
    "extract_record_pks", "load_session_trace", "save_session_trace",
]
