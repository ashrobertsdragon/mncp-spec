"""Tests for the unified Gate 1 Rev 2.2 simulation runner (Sim 1-Sim 6)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from sims.run_gate1_v2 import write_gate1_report

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "sims" / "outputs"


def test_unified_runner_report_generation_from_all_six_sims(tmp_path: Path) -> None:
    all_res = {f"sim{i}": json.loads((OUTPUTS_DIR / f"sim{i}_results.json").read_text()) for i in range(1, 7)}
    report_path = write_gate1_report(all_res, tmp_path)
    assert report_path.exists()
    text = report_path.read_text()

    for section in (
        "Executive Calibration & Validation Dashboard",
        "## 1. Sim 1",
        "## 2. Sim 2",
        "## 3. Sim 3",
        "## 4. Sim 4",
        "## 5. Sim 5",
        "## 6. Sim 6",
        "TCO (Loaded)",
    ):
        assert section in text
    assert "| **Sim 1**" in text
    assert "| **Sim 6**" in text


def test_unified_runner_cli_report_only() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "sims/run_gate1_v2.py", "--report-only"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote unified Gate 1 Rev 2.3 report" in proc.stdout
    assert (OUTPUTS_DIR / "gate1-v2-report.md").exists()
