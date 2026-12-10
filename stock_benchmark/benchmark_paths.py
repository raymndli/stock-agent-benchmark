"""Locate the benchmark and the Agent checkout that supplies its runtime."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path


BENCHMARK_ROOT = Path(__file__).resolve().parent


def resolve_agent_dir() -> Path:
    configured = os.environ.get("STOCK_AGENT_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return (BENCHMARK_ROOT.parent / "stock_agent").resolve()


STOCK_AGENT_DIR = resolve_agent_dir()


def ensure_agent_on_path() -> None:
    """Make the configured Agent checkout importable."""
    runtime = STOCK_AGENT_DIR / "agent_runtime.py"
    spec = find_spec("agent_runtime")
    if spec and spec.origin and Path(spec.origin).resolve() == runtime:
        return
    if not runtime.is_file():
        raise ModuleNotFoundError(f"Stock Agent checkout is missing {runtime}. Set STOCK_AGENT_DIR to its location.")
    agent_path = str(STOCK_AGENT_DIR)
    if agent_path in sys.path:
        sys.path.remove(agent_path)
    sys.path.insert(0, agent_path)
