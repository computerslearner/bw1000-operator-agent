"""Development-only evaluation entry points for reviewed local candidates."""
from pathlib import Path
from runner.contract import ROOT


def validate_candidate(source, *, fixture=False):
    path = (ROOT / source).resolve()
    allowed = (ROOT / ("tests/fixtures" if fixture else "kernels")).resolve()
    if not path.is_relative_to(allowed):
        raise ValueError("candidate must be inside the selected project candidate directory")
    if not path.is_file() or path.suffix != ".py" or path.stat().st_size > 131072:
        raise ValueError("candidate must be a Python source file of at most 128 KiB")
    return path
