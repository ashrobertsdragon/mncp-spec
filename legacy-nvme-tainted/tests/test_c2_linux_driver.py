"""Work Package C2 tests: production Linux 6.8 DRM Accel driver verification."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid

import pytest

from scripts.vm.run_qemu_c2 import REPO_ROOT, run_scenario

_BAD_KERNEL_MARKERS: tuple[str, ...] = (
    "Oops:",
    "BUG:",
    "Call Trace:",
    "WARNING:",
    "Kernel panic",
    "Leaked DMA mappings",
)


def _archive_log(name: str, content: str) -> None:
    """Archive failed C2 QEMU logs under reviews/stage2c-c2/logs/ without overwriting."""
    log_dir = REPO_ROOT / "reviews" / "stage2c-c2" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    uid = uuid.uuid4().hex[:8]
    (log_dir / f"{name}-{ts}-{uid}.log").write_text(content, encoding="utf-8")


def _assert_clean_scenario(scenario: str, timeout_s: int = 240) -> str:
    """Execute a C2 QEMU scenario and assert SCENARIO_PASS with zero kernel faults."""
    proc = run_scenario(scenario, timeout_s=timeout_s)
    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 or "SCENARIO_PASS" not in proc.stdout:
        _archive_log(scenario, combined)
        raise AssertionError(f"C2 scenario {scenario} failed (rc={proc.returncode}):\n{combined[-4000:]}")
    for marker in _BAD_KERNEL_MARKERS:
        if marker in proc.stdout:
            _archive_log(scenario, combined)
            raise AssertionError(f"Kernel fault marker '{marker}' found in {scenario}")
    return proc.stdout


def test_c2_host_kernel_driver_builds_cleanly() -> None:
    """Verify driver/linux/uncp_accel.ko builds cleanly with -Wall -Wextra -Werror via host headers or pinned Linux 6.8.12 container."""
    try:
        build = subprocess.run(
            ["make", "kernel-driver"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert build.returncode == 0, f"Kernel build failed:\n{build.stdout}\n{build.stderr}"
        assert "error:" not in build.stderr.lower()
        assert "warning:" not in build.stderr.lower()
        assert (REPO_ROOT / "driver" / "linux" / "uncp_accel.ko").is_file()
    finally:
        subprocess.run(
            ["make", "clean-kernel"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )


def test_c2_driver_suite_iommu() -> None:
    """Verify translating IOMMU, info, QUERY_OP_CAPS, GEM mmap, GEMM, syncobj, 16MB DMA, isolation, and negative security."""
    out = _assert_clean_scenario("driver_suite")
    assert "DMAR: Intel(R) Virtualization Technology for Directed I/O" in out
    assert "Passthrough" not in out
    assert "MODULE_LOADED=yes" in out
    assert "DRIVER_BOUND=yes" in out
    assert "ACCEL0_PRESENT" in out
    assert "TEST_MODE_PASS=driver_suite" in out
    assert "active_ctxs=0 active_dma=0" in out


def test_c2_sgl_chunking_and_mid_chunk_abort_native() -> None:
    """Verify >=16 MB non-contiguous SGL chunking and clean mid-chunk abort with zero leaked mappings."""
    import re

    out = _assert_clean_scenario("sgl_chunk_native")
    assert "MODULE_LOADED=yes" in out
    assert "TEST_MODE_PASS=sgl_chunk_native" in out
    assert "active_ctxs=0 active_dma=0" in out
    m_h2d = re.search(r"NATIVE_16MB_H2D_CHUNKS=(\d+)", out)
    m_d2h = re.search(r"NATIVE_16MB_D2H_CHUNKS=(\d+)", out)
    m_fail = re.search(r"MID_CHUNK_FAIL_CHUNKS=(\d+)", out)
    assert m_h2d and m_d2h and m_fail, f"Missing chunk metrics in output:\n{out[-1000:]}"
    h2d_chunks = int(m_h2d.group(1))
    d2h_chunks = int(m_d2h.group(1))
    fail_chunks = int(m_fail.group(1))
    assert h2d_chunks >= 2, f"Expected >=2 H2D chunks, got {h2d_chunks}"
    assert d2h_chunks >= 2, f"Expected >=2 D2H chunks, got {d2h_chunks}"
    assert 2 <= fail_chunks < d2h_chunks, f"Expected 2 <= {fail_chunks} < {d2h_chunks}"


def test_c2_sigkill_100_cycle_zero_leak() -> None:
    """Verify 100 seeded randomized-phase SIGKILL cycles leak zero contexts, DMA mappings, or RAM."""
    out = _assert_clean_scenario("sigkill_stress", timeout_s=300)
    assert "SIGKILL_STRESS_STATS cycles=100 active_ctxs=0 active_dma=0" in out
    assert "TEST_MODE_PASS=sigkill_stress" in out


def test_c2_surprise_removal_mid_flight() -> None:
    """Verify mid-flight QMP device_del hits active req/DMA, returns -ENODEV cleanly, and leaks nothing."""
    import re

    out = _assert_clean_scenario("surprise_remove")
    try:
        assert 'QMP_DEVICE_DEL_RESP={"return": {}}' in out
        assert "SURPRISE_ENODEV_OK" in out
        m_rm = re.search(
            r"UNCP_REMOVE_DONE post_quiesce_irqs=(\d+) drained_irqs=(\d+) leaked_dma=(\d+) "
            r"active_reqs_at_dead=(\d+) active_dma_at_dead=(\d+)",
            out,
        )
        assert m_rm is not None, f"Missing UNCP_REMOVE_DONE counters:\n{out[-2000:]}"
        post_quiesce_irqs = int(m_rm.group(1))
        drained_irqs = int(m_rm.group(2))
        leaked_dma = int(m_rm.group(3))
        active_reqs_at_dead = int(m_rm.group(4))
        active_dma_at_dead = int(m_rm.group(5))
        assert post_quiesce_irqs == 0
        assert drained_irqs >= 0
        assert leaked_dma == 0
        assert active_reqs_at_dead >= 1, f"Expected active request at dead=1, got {active_reqs_at_dead}"
        assert active_dma_at_dead >= 1, f"Expected active DMA mapping at dead=1, got {active_dma_at_dead}"
        assert "ACCEL0_REMOVED" in out
        assert "TEST_MODE_PASS=surprise_remove" in out
    except AssertionError:
        _archive_log("surprise_remove_assert", out)
        raise
    if os.environ.get("UNCP_RELEASE_QUALIFY_VERIFY") == "1":
        from scripts.source_provenance import assert_qualify_report_fresh

        report_path = REPO_ROOT / "reviews" / "stage2c-c2" / "c10_surprise_remove_runs.json"
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        assert_qualify_report_fresh(
            rep.get("timestamp_utc"),
            rep.get("source_git_head"),
            rep.get("code_tree_sha256"),
            repo_root=REPO_ROOT,
        )
        assert rep["runs_executed"] == 4
        assert rep["runs_passed"] == 4
        runs = rep["runs"]
        assert len(runs) == 4
        for item in runs:
            assert item["pass"] is True
            assert item["ready_active_dma"] >= 1
            assert item["post_quiesce_irqs"] == 0
            assert item["leaked_dma"] == 0
            assert item["active_reqs_at_dead"] >= 1
            assert item["active_dma_at_dead"] >= 1


def test_c2_iommu_passthrough_rejected() -> None:
    """Verify hot-plug UNCP device rejects IOMMU passthrough (iommu=pt) domain with -EPERM."""
    out = _assert_clean_scenario("iommu_pt_reject")
    assert "MODULE_LOADED=yes" in out
    assert "DRIVER_BOUND=no" in out
    assert "Rejecting hot-plug/tunneled UNCP device without active translating IOMMU domain" in out
    assert "failed with error -1" in out


def test_c2_v02_peer_rejected() -> None:
    """Verify full C2 driver still rejects UNCP v0.2 devices."""
    out = _assert_clean_scenario("v02_peer_reject")
    assert "MODULE_LOADED=yes" in out
    assert "DRIVER_BOUND=no" in out
