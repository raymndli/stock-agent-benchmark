"""Launch Pi's interactive terminal for multi-turn stock research."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from agent_runtime import build_prompt
from pi_agent import (
    DEFAULT_CHAT_SYSTEM_PROMPT, DEFAULT_MODEL, DEFAULT_SESSION_DIR, DEFAULT_SKILLS_DIR, DEFAULT_THINKING,
    PROJECT_DIR, build_pi_command, build_pi_env, resolve_provider_mode,
)
from proxy_mcp.schemas import MARKET_TZ, ToolRequest, parse_market_time


def parse_args(argv=None, *, now_fn=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", help="Stock symbol, for example 600519.SH")
    parser.add_argument("--as-of", help="ISO date or timestamp (default: today's date in Asia/Shanghai)")
    parser.add_argument("--unlock-as-of", action="store_true", help="Allow changing the data cutoff in chat")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--thinking", default=DEFAULT_THINKING,
        choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument("--provider-mode", choices=("routed", "stub"), help="Proxy mode (default: env or routed)")
    parser.add_argument("--session-dir", type=Path, default=DEFAULT_SESSION_DIR)
    parser.add_argument("--session-id", help="Open a Pi session by ID or path")
    parser.add_argument("--continue", dest="continue_session", action="store_true", help="Open the latest session")
    parser.add_argument("--resume", action="store_true", help="Choose a session interactively")
    parser.add_argument("--name", help="Name the Pi session")
    parser.add_argument("--no-session", action="store_true", help="Run without session persistence")
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_CHAT_SYSTEM_PROMPT)
    parser.add_argument("--append-system-prompt", type=Path)
    parser.add_argument("--skills-dir", type=Path, default=DEFAULT_SKILLS_DIR, help="Project skills directory")
    parser.add_argument("--no-project-skills", action="store_true", help="Disable project skills")
    parser.add_argument("--proxy-only", action="store_true", help="Disable external MCP servers")
    parser.add_argument("--initial-prompt", help="Send this prompt when Pi starts")
    parser.add_argument("--auto-analyze", action="store_true", help="Start with the standard stock analysis prompt")
    parser.add_argument("--print-command", action="store_true", help="Print the command without starting Pi")
    args = parser.parse_args(argv)

    if args.no_session and (args.continue_session or args.resume or args.session_id is not None):
        parser.error("--no-session cannot be combined with --continue, --resume, or --session-id")
    if args.continue_session and args.resume:
        parser.error("--continue cannot be combined with --resume")
    if args.auto_analyze and args.symbol is None:
        parser.error("--auto-analyze requires --symbol")
    if args.auto_analyze and args.initial_prompt is not None:
        parser.error("--auto-analyze cannot be combined with --initial-prompt")

    if args.symbol is not None:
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

    if args.auto_analyze:
        args.initial_prompt = build_prompt({"symbol": args.symbol, "as_of": args.as_of})
    if args.no_project_skills:
        args.skills_dir = None
    for field in ("session_dir", "system_prompt", "append_system_prompt", "skills_dir"):
        path = getattr(args, field)
        if path is not None:
            setattr(args, field, path.expanduser().resolve())
    if "/" in args.pi_bin:
        args.pi_bin = str(Path(args.pi_bin).expanduser().resolve())
    args.provider_mode = resolve_provider_mode(args.provider_mode, PROJECT_DIR)
    return args


def main(argv=None):
    args = parse_args(argv)
    enable_external_mcp = not args.proxy_only
    run_id = uuid4().hex
    trace_path = args.session_dir / "tui_runs" / run_id / "proxy_trace.jsonl"
    try:
        args.session_dir.mkdir(parents=True, exist_ok=True)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        command = build_pi_command(
            pi_bin=args.pi_bin, model=args.model, thinking=args.thinking, system_prompt=args.system_prompt,
            append_system_prompt=args.append_system_prompt, session_dir=args.session_dir, no_session=args.no_session,
            session_id=args.session_id, continue_session=args.continue_session, resume=args.resume,
            session_name=args.name, initial_prompt=args.initial_prompt,
            skills_dir=args.skills_dir, enable_external_mcp=enable_external_mcp,
        )
        if args.print_command:
            print(json.dumps(command, ensure_ascii=False))
            print(
                f"symbol={args.symbol or '-'} as_of={args.as_of} provider_mode={args.provider_mode} "
                f"run_id={run_id} trace={trace_path}",
                file=sys.stderr,
            )
            return 0
        env = build_pi_env(
            run_id=run_id, trace_path=trace_path, provider_mode=args.provider_mode, symbol=args.symbol,
            as_of=args.as_of, strict_as_of=not args.unlock_as_of, enable_external_mcp=enable_external_mcp,
        )
        return subprocess.run(command, cwd=PROJECT_DIR, env=env).returncode
    except OSError as exc:
        print(f"chat_stock: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
