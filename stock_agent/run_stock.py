"""Run research for one stock through Python or Pi."""

import argparse
import asyncio
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import sys

from dotenv import dotenv_values

import agent_runtime
from proxy_mcp.schemas import MARKET_TZ, ToolRequest, parse_market_time


PROJECT = agent_runtime.PROJECT


def parse_args(argv=None, *, now_fn=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="Stock symbol, for example 600519.SH")
    parser.add_argument("--as-of", help="ISO date or timestamp (default: today's date in Asia/Shanghai)")
    parser.add_argument("--query", default=None, help="Optional research question")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "logs" / "single_runs")
    parser.add_argument("--report-path", type=Path, help="Write an additional copy of the report here")
    parser.add_argument("--system-prompt", type=Path, default=PROJECT / "prompts" / "stock_analyst_sop.md")
    agent_runtime.add_engine_arguments(parser)
    parser.add_argument("--thinking", choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--provider-mode", choices=("routed", "stub"), help="Proxy mode (default: env or routed)")
    parser.add_argument("--timeout-seconds", type=float, default=240, help="Wall clock limit (default: 240)")
    parser.add_argument("--max-tool-calls", type=int, default=20, help="Tool execution starts allowed (default: 20)")
    parser.add_argument("--max-turns", type=int, default=12, help="Assistant turns allowed (default: 12)")
    args = parser.parse_args(argv)

    try:
        args.symbol = ToolRequest.normalize_symbol(args.symbol)
    except ValueError as exc:
        parser.error(f"--symbol: {exc}")
    if args.as_of is None:
        args.as_of = (now_fn or datetime.now)(MARKET_TZ).date().isoformat()
    else:
        try:
            args.as_of = parse_market_time(args.as_of).isoformat()
        except ValueError as exc:
            parser.error(f"--as-of: {exc}")
    if args.query is not None and not args.query.strip():
        parser.error("--query must be nonempty")
    if min(args.max_tool_calls, args.max_turns) < 0:
        parser.error("tool/turn budgets must be nonnegative")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("timeout-seconds must be finite and positive")

    args.output_dir = args.output_dir.expanduser().resolve()
    args.system_prompt = args.system_prompt.expanduser().resolve()
    if args.report_path is not None:
        args.report_path = args.report_path.expanduser().resolve()
    agent_runtime.resolve_engine_arguments(parser, args)
    if args.provider_mode is None:
        mode = os.environ.get("EVAL_PROVIDER_MODE")
        if mode is None:
            mode = dotenv_values(PROJECT / ".env", interpolate=False).get("EVAL_PROVIDER_MODE")
        args.provider_mode = "stub" if (mode or "").strip().lower() == "stub" else "routed"
    return args


def main(argv=None):
    try:
        args = parse_args(argv)
        case = {
            "case_id": f"single:{args.symbol}:{args.as_of}",
            "symbol": args.symbol,
            "as_of": args.as_of,
            "mock_config": {},
        }
        if args.query is not None:
            case["query"] = args.query
        sop = args.system_prompt.read_text(encoding="utf-8")
        version = agent_runtime.version_for(args, sop)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        results_path = args.output_dir / "results.jsonl"
        if args.report_path == results_path.resolve():
            raise ValueError("--report-path must differ from results.jsonl")
        fd = os.open(results_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as log:
            try:
                result = asyncio.run(agent_runtime.run_case(args, case, 0, version, sop=sop))
            except (OSError, ValueError) as exc:
                print(f"run_stock: {exc}", file=sys.stderr)
                return 1
            record = (agent_runtime.compact(result) + "\n").encode("utf-8")
            fcntl.flock(log, fcntl.LOCK_EX)
            log.write(record)

        run_dir = args.output_dir / "runs" / result["run_id"]
        report_path = None
        if final_answer := result.get("final_answer"):
            report_path = run_dir / "report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(final_answer, encoding="utf-8")
            if args.report_path is not None and args.report_path != report_path:
                args.report_path.parent.mkdir(parents=True, exist_ok=True)
                args.report_path.write_text(final_answer, encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"run_stock: {exc}", file=sys.stderr)
        return 2

    print(
        f"symbol={args.symbol} as_of={args.as_of} status={result['status']} "
        f"duration_ms={result['duration_ms']} tool_call_count={result['tool_call_count']} "
        f"turn_count={result['turn_count']} report={report_path or '-'} run_dir={run_dir}"
    )
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
