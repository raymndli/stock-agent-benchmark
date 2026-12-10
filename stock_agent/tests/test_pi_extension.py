import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_pi_extension_entry_point():
    extension = ROOT / ".pi" / "extensions" / "stock-research"
    assert (extension / "core.ts").is_file()
    entry_point = extension / "index.ts"
    assert entry_point.is_file()
    assert re.search(r"\bexport\s+default\b", entry_point.read_text(encoding="utf-8"))


def test_pi_extension_node_suite():
    result = subprocess.run(
        ["node", "--test", "tests/test_pi_extension.mjs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
