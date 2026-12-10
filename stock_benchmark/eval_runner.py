"""Run stock research cases through Python or Pi and aggregate the JSONL traces."""

import argparse
import asyncio
import fcntl
import json
import math
import os
import sys
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

from benchmark_paths import BENCHMARK_ROOT, STOCK_AGENT_DIR, ensure_agent_on_path

ensure_agent_on_path()

# Re-export the Agent runtime helpers used by existing benchmark callers.
from agent_runtime import (
    DEFAULT_PYTHON_MAX_RESPONSE_BYTES,
    MAX_RESPONSE_UTF8_BYTES,
    MOCK_CONFIG,
    STATUS,
    TERM_GRACE,
    TOOLS,
    TOOL_DESCRIPTIONS,
    PiEvents,
    add_engine_arguments,
    add_usage,
    build_prompt,
    collect_events,
    command_for,
    compact,
    execute_pi,
    object_fields,
    resolve_engine_arguments,
    run_case,
    stop_process,
    summarize_tools,
    text_content,
    tool_summary,
    version_for,
)

PROJECT = BENCHMARK_ROOT
SUMMARY = ("total", "completed", "skipped", "failed", "budget_exceeded", "timeout")


def read_cases(path):
    content = path.read_text(encoding="utf-8-sig")
    rows = (
        json.loads(content) if content.lstrip().startswith("[")
        else [json.loads(line) for line in content.split("\n") if line.strip()]
    )
    seen = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(name), str) or not row[name].strip()
            for name in ("case_id", "symbol", "as_of")
        ):
            raise ValueError(f"Case {index} requires nonempty case_id, symbol and as_of strings")
        query = row.get("query")
        if query is not None and (not isinstance(query, str) or not query.strip()):
            raise ValueError(f"Case {index} query must be a nonempty string if provided")
        if not isinstance(row.get("mock_config", {}), dict):
            raise ValueError(f"Case {index} mock_config must be an object")
        if row["case_id"] in seen:
            raise ValueError(f"Duplicate case_id: {row['case_id']}")
        compact(row)
        seen.add(row["case_id"])
    return rows


def read_history(log):
    latest = {}
    log.seek(0)
    offset = 0
    for line in log:
        try:
            row = json.loads(line)
            # Results written before engine selection came from Pi.
            key = (row["case_id"], row["repeat_idx"], row["config_version"], row.get("engine", "pi"))
            latest[key] = row["status"]
        except (ValueError, KeyError, TypeError) as exc:
            if line.endswith(b"\n"):
                raise ValueError(f"Invalid results.jsonl record at byte {offset}") from exc
            log.truncate(offset)
            break
        else:
            if not line.endswith(b"\n"):
                log.write(b"\n")
                break
        offset += len(line)
    log.seek(0, os.SEEK_END)
    return latest


async def run_batch(args):
    cases = read_cases(args.cases)
    sop = args.system_prompt.read_text(encoding="utf-8")
    version = args.config_version or version_for(args, sop)
    counts = dict.fromkeys(SUMMARY, 0)
    counts["total"] = len(cases) * args.repeats
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.output_dir / "results.jsonl", os.O_CREAT | os.O_RDWR | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a+b") as log:
        try:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another batch is using this output directory") from None
        latest = read_history(log)
        pending = iter((case, repeat) for case in cases for repeat in range(args.repeats))

        async def worker():
            for case, repeat in pending:
                status = latest.get((case["case_id"], repeat, version, args.engine))
                if not args.force and status is not None and (status == "completed" or not args.retry_failed):
                    counts["skipped"] += 1
                    continue
                result = await run_case(args, case, repeat, version, sop=sop)
                log.write((compact(result) + "\n").encode("utf-8"))
                log.flush()
                counts[result["status"]] += 1

        try:
            async with asyncio.TaskGroup() as workers:
                for _ in range(min(args.concurrency, counts["total"])):
                    workers.create_task(worker())
        except* (OSError, ValueError) as errors:
            raise ValueError(str(errors.exceptions[0])) from errors
    return counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path, help="JSONL file or JSON array of cases")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "logs" / "eval")
    parser.add_argument("--system-prompt", type=Path, default=STOCK_AGENT_DIR / "prompts" / "stock_analyst_sop.md")
    add_engine_arguments(parser)
    parser.add_argument("--thinking", choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--provider-mode", choices=("routed", "stub"), help="Proxy mode (default: env or routed)")
    parser.add_argument("--repeats", type=int, default=1, help="Attempts per case, indexed from zero (default: 1)")
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum parallel runs (default: 1)")
    parser.add_argument("--config-version", help="Override the SOP and engine configuration hash")
    parser.add_argument("--retry-failed", action="store_true", help="Retry any latest result that did not complete")
    parser.add_argument("--force", action="store_true", help="Run every selected case/repeat, retaining history")
    parser.add_argument("--timeout-seconds", type=float, default=240, help="Wall clock limit per run (default: 240)")
    parser.add_argument("--max-tool-calls", type=int, default=20, help="Tool execution starts allowed (default: 20)")
    parser.add_argument("--max-turns", type=int, default=12, help="Assistant turns allowed (default: 12)")
    args = parser.parse_args(argv)
    if min(args.repeats, args.concurrency) < 1 or min(args.max_tool_calls, args.max_turns) < 0:
        parser.error("repeats/concurrency must be positive and tool/turn budgets must be nonnegative")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("timeout-seconds must be finite and positive")
    for field in ("cases", "output_dir", "system_prompt"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    resolve_engine_arguments(parser, args)
    if args.provider_mode is None:
        mode = os.environ.get("EVAL_PROVIDER_MODE")
        if mode is None:
            mode = dotenv_values(PROJECT / ".env", interpolate=False).get("EVAL_PROVIDER_MODE")
        args.provider_mode = "stub" if (mode or "").strip().lower() == "stub" else "routed"
    return args


def main(argv=None):
    args = parse_args(argv)
    load_dotenv(PROJECT / ".env", interpolate=False)
    try:
        counts = asyncio.run(run_batch(args))
    except (OSError, ValueError) as exc:
        print(f"eval_runner: {exc}", file=sys.stderr)
        return 2
    print(" ".join(f"{key}={value}" for key, value in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
