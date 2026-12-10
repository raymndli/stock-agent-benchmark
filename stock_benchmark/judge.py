"""Judge persisted evaluation runs and write one JSONL record per run."""

import argparse
import asyncio
import fcntl
import inspect
import json
import math
import sys
from pathlib import Path
from typing import BinaryIO

import httpx
from dotenv import load_dotenv

from benchmark_paths import BENCHMARK_ROOT, ensure_agent_on_path

ensure_agent_on_path()

from eval_judge import (
    RunBundle,
    build_fact_table,
    evaluate_tool_use,
    extract_numeric_sentences,
    load_results_jsonl,
    load_run_bundle,
    merge_followup_verdicts,
    run_llm_judge,
    run_rule_checks,
    summarize_data_usage,
)
from eval_judge.llm_judge import CompletionFn
from eval_judge.loader import Record
from eval_runner import compact
from python_agent import DEFAULT_MODEL

DEFAULT_DATA_WEIGHT = 0.65
DEFAULT_TOOL_WEIGHT = 0.35


def _normalized_weights(data_weight: float, tool_weight: float) -> dict[str, float]:
    total = data_weight + tool_weight
    if not math.isfinite(total) or min(data_weight, tool_weight) < 0 or total <= 0:
        raise ValueError("Weights must be nonnegative with a finite, positive sum")
    return {"data": data_weight / total, "tool": tool_weight / total}


def compute_total_score(
    data_usage: Record,
    tool_use: Record,
    data_weight: float = DEFAULT_DATA_WEIGHT,
    tool_weight: float = DEFAULT_TOOL_WEIGHT,
) -> Record:
    """Combine the component scores, with a hard gate for PIT violations."""
    if tool_use["pit_compliant"] is False:
        return {"total_score": 0.0, "pit_gate_failed": True}
    data_score = data_usage["data_usage_score"]
    if data_score is None:
        return {"total_score": None, "pit_gate_failed": False}

    weights = _normalized_weights(data_weight, tool_weight)
    total = weights["data"] * data_score + weights["tool"] * tool_use["tool_use_score"]
    return {"total_score": round(total, 2), "pit_gate_failed": False}


async def judge_run(
    bundle: RunBundle,
    *,
    label: str | None = None,
    model: str = DEFAULT_MODEL,
    thinking: str | None = None,
    no_llm: bool = False,
    data_weight: float = DEFAULT_DATA_WEIGHT,
    tool_weight: float = DEFAULT_TOOL_WEIGHT,
    transport: httpx.AsyncBaseTransport | None = None,
    shard_budget: int | None = None,
    span_factory=None,
    on_shard_event=None,
    completion_fn: CompletionFn | None = None,
) -> Record:
    """Judge one run and retain deterministic diagnostics if its LLM request fails."""
    weights = _normalized_weights(data_weight, tool_weight)
    tool_use = evaluate_tool_use(bundle)
    fact_table = build_fact_table(bundle)
    rule_checks = run_rule_checks(bundle, fact_table)
    numeric_sentences = extract_numeric_sentences(bundle.report_text, fact_table)

    llm_result = None
    error_message = None
    if not no_llm:
        try:
            shard_options = {
                key: value for key, value in (
                    ("shard_budget", shard_budget), ("span_factory", span_factory), ("on_shard_event", on_shard_event),
                    ("completion_fn", completion_fn),
                ) if value is not None
            }
            if shard_options:
                parameters = inspect.signature(run_llm_judge).parameters
                if not any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
                    shard_options = {
                        key: value for key, value in shard_options.items()
                        if key in parameters and parameters[key].kind in (
                            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
                        )
                    }
            llm_result = await run_llm_judge(
                bundle, fact_table, numeric_sentences, rule_checks, tool_use["pending_followup_checks"],
                model=model, thinking=thinking, transport=transport, **shard_options,
            )
        except Exception as exc:
            error_message = str(exc) or type(exc).__name__

    tool_use = merge_followup_verdicts(tool_use, llm_result)
    data_usage = summarize_data_usage(fact_table, rule_checks, numeric_sentences, llm_result)
    result = {
        "run_id": bundle.run_id,
        "case_id": bundle.case_id,
        "label": label,
        "symbol": bundle.symbol,
        "as_of": bundle.as_of,
        "engine": bundle.engine,
        "tool_mode": bundle.tool_mode,
        "judge_status": "error" if error_message is not None else "ok",
        "judge_model": llm_result["model"] if llm_result is not None else (None if no_llm else model),
        "llm_enabled": not no_llm,
        **compute_total_score(data_usage, tool_use, data_weight, tool_weight),
        "data_usage_score": data_usage["data_usage_score"],
        "tool_use_score": tool_use["tool_use_score"],
        "weights": weights,
        "data_usage": data_usage,
        "tool_use": tool_use,
        "rule_checks": rule_checks,
        "llm_judge": llm_result["parsed"] if llm_result is not None else None,
        "judge_usage": llm_result["usage"] if llm_result is not None else {},
        "judge_cost_usd": llm_result["cost_usd"] if llm_result is not None else (0.0 if no_llm else None),
        "judge_shards": llm_result.get("shards", []) if llm_result is not None else [],
        "efficiency_panel": bundle.efficiency_panel,
    }
    if error_message is not None:
        result["error_message"] = error_message
    return result


def _successful_runs(log: BinaryIO) -> set[str]:
    """Read completed runs and repair a final line interrupted during writing."""
    successful = set()
    log.seek(0)
    while line := log.readline():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected a JSON object")
        except ValueError as exc:
            offset = log.tell() - len(line)
            if line.endswith(b"\n"):
                raise ValueError(f"Invalid judgments.jsonl record at byte {offset}") from exc
            log.truncate(offset)
            break
        if row.get("judge_status") == "ok" and row.get("run_id"):
            successful.add(row["run_id"])
        if not line.endswith(b"\n"):
            log.write(b"\n")
            break
    return successful


async def _judge_batch(args: argparse.Namespace) -> dict[str, int]:
    batches = [(path, load_results_jsonl(path)) for path in args.results]
    output = args.output
    if any(output == path or (output.exists() and output.samefile(path)) for path, _ in batches):
        raise ValueError("The judgments output must differ from the results inputs")

    counts = {"ok": 0, "error": 0, "skipped": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a+b") as log:
        try:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another judge batch is writing to {output}") from None
        if not args.resume:
            log.truncate(0)
        successful = _successful_runs(log) if args.resume else set()
        pending = iter((path, row) for path, rows in batches for row in rows)

        async def worker() -> None:
            for path, row in pending:
                if row.get("run_id") in successful:
                    counts["skipped"] += 1
                    continue
                bundle = load_run_bundle(row, path, tool_mode=None if args.tool_mode == "auto" else args.tool_mode)
                result = await judge_run(
                    bundle, label=args.label if args.label is not None else path.parent.name,
                    model=args.model, thinking=args.thinking, no_llm=args.no_llm,
                    data_weight=args.data_weight, tool_weight=args.tool_weight,
                )
                log.write((compact(result) + "\n").encode("utf-8"))
                log.flush()
                counts[result["judge_status"]] += 1

        worker_count = min(args.concurrency, sum(len(rows) for _, rows in batches))
        # Cancel and join workers before closing the log if a non-LLM error aborts the batch.
        workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
    return counts


def main(argv=None) -> int:
    load_dotenv(BENCHMARK_ROOT / ".env", interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", action="append", required=True, type=Path, help="Input results.jsonl (repeatable)")
    parser.add_argument("--output", type=Path, help="Output JSONL (default: judgments.jsonl beside the first input)")
    parser.add_argument("--label", help="Group label (default: input parent directory name)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking", choices=("off", "low", "medium", "high"))
    parser.add_argument("--tool-mode", choices=("auto", "4tools", "6tools"), default="auto")
    parser.add_argument("--no-llm", action="store_true", help="Only run deterministic checks")
    parser.add_argument("--data-weight", type=float, default=DEFAULT_DATA_WEIGHT)
    parser.add_argument("--tool-weight", type=float, default=DEFAULT_TOOL_WEIGHT)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Append judgments and skip successful run IDs")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        _normalized_weights(args.data_weight, args.tool_weight)
    except ValueError as exc:
        parser.error(str(exc))
    args.results = [path.expanduser().resolve() for path in args.results]
    args.output = (
        args.output.expanduser().resolve() if args.output is not None else args.results[0].with_name("judgments.jsonl")
    )

    try:
        counts = asyncio.run(_judge_batch(args))
    except (OSError, ValueError) as exc:
        print(f"judge: {exc}", file=sys.stderr)
        return 1
    print(" ".join(f"{status}={count}" for status, count in counts.items()))
    return int(counts["error"] > 0)


if __name__ == "__main__":
    sys.exit(main())
