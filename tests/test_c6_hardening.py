"""Stage 2C C6 verification for sanitizers, 5x libFuzzer, and aarch64/riscv64 qemu-user."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "reviews" / "stage2c-c6" / "c6_hardening_report.json"
EXPECTED_FUZZ_TARGETS: frozenset[str] = frozenset(
    {
        "fuzz_bar0_sqe",
        "fuzz_sgl_dma",
        "fuzz_graph_kv",
        "fuzz_rope_scale",
        "fuzz_drm_ioctl_validate",
    }
)


def _load_or_run_report() -> dict[str, Any]:
    """Load persisted C6 hardening report or execute the full suite if absent or forced."""
    if os.environ.get("UNCP_FORCE_LIVE_C6") == "1" or not REPORT_PATH.is_file():
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "security" / "run_c6_hardening.py"),
                "--out-report",
                str(REPORT_PATH),
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            timeout=1800,
        )
        assert proc.returncode == 0, f"run_c6_hardening.py failed:\n{proc.stdout}\n{proc.stderr}"
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def test_c6_sanitizers_clean() -> None:
    """Verify zero ASan/UBSan/LSan and TSan findings on device, runtime, ggml-uncp, Q1-Q7, C0, and C5 2-layer."""
    report = _load_or_run_report()
    assert report["overall_pass"] is True
    assert report["sanitizers"]["asan_ubsan_lsan"]["pass"] is True
    assert report["sanitizers"]["q1_conformance_over_asan_devd"]["pass"] is True
    assert report["sanitizers"]["q2_to_q7_c0_asan_pytest"]["pass"] is True
    assert report["sanitizers"]["ggml_uncp_asan_ubsan"]["pass"] is True
    assert report["sanitizers"]["c5_2layer_ggml_asan_ubsan"]["pass"] is True
    assert report["sanitizers"]["c5_2layer_ggml_asan_ubsan"]["cpu_compute_fallback_ops"] == 0
    assert report["sanitizers"]["c5_2layer_ggml_asan_ubsan"]["host_fallback_cuts"] == 0
    assert report["sanitizers"]["tsan"]["pass"] is True


def test_c6_five_libfuzzer_targets_clean() -> None:
    """Verify all 5 libFuzzer targets executed >= 1M units with zero crashes and non-empty corpora."""
    report = _load_or_run_report()
    items = report["libfuzzer"]
    names = {item["name"] for item in items}
    assert names == EXPECTED_FUZZ_TARGETS
    for item in items:
        assert item["pass"] is True
        assert item["execs"] >= 1000000
        assert item["seed"] == 2026
        assert item["max_len"] == 8192
        assert item["crashes"] == []
        assert item["corpus_files"] > 0
        corpus_dir = REPO_ROOT / "fuzz" / "corpus" / item["name"]
        assert corpus_dir.is_dir()
        on_disk = sum(1 for p in corpus_dir.iterdir() if p.is_file())
        assert on_disk == item["corpus_files"]


def test_c6_cross_arch_qemu_user() -> None:
    """Verify aarch64 and riscv64 static conformance builds pass under qemu-user with caveat."""
    report = _load_or_run_report()
    for arch in ("aarch64", "riscv64"):
        entry = report["cross_arch"][arch]
        assert entry["pass"] is True
        assert "weak-memory" in entry["weak_memory_caveat"].lower()
    assert "weak-memory" in report["weak_memory_boundary_note"].lower()
