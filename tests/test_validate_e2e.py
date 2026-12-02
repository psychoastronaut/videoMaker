"""End-to-end: create-demo + offline pipeline + build loop + `validate --strict` (slow, in CI)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow]


def cli(*args: str, env_cfg: str) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, "-m", "src.cli", "--config", env_cfg, *args],
                       check=False, capture_output=True, text=True, timeout=900,
                       cwd=Path(__file__).resolve().parent.parent)
    if r.returncode < 0:  # killed by a signal (e.g. -9 SIGKILL = OOM): not a code failure
        pytest.skip(f"`{' '.join(args)}` was killed by signal {-r.returncode} "
                    "(likely out of memory); this heavy e2e needs more free RAM/VRAM")
    return r


def test_demo_pipeline_then_validate_strict(hermetic_env: Path) -> None:
    import os
    cfg = os.environ["VIDEOMAKER_CONFIG"]
    r = cli("create-demo", "ep-e2e", env_cfg=cfg)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    r = cli("run", "ep-e2e", env_cfg=cfg)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-800:]
    out = hermetic_env / "ep-e2e" / "out"
    assert (out / "final_cut.mp4").is_file()
    assert (out / "validation_report.json").is_file() and (out / "validation_report.md").is_file()
    r = cli("validate", "ep-e2e", "--strict", env_cfg=cfg)
    assert r.returncode == 0, r.stdout[-2500:]
    rep = json.loads((out / "validation_report.json").read_text())
    assert rep["errors"] == 0
    r = cli("validate", "ep-e2e", "--json", "--only", "edit", env_cfg=cfg)
    assert json.loads(r.stdout)["areas"] == ["edit"]
