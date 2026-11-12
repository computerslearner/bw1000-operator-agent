"""Run the canonical CLI checker from any working directory."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    raise SystemExit(subprocess.call(
        [sys.executable, "-m", "runner.evaluate", "--check-only", *sys.argv[1:]],
        cwd=ROOT))
