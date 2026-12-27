"""Work Package C3 tests: transport-independent libuncp parity and reusable DMA staging pool."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import pytest

import numpy as np

from scripts.vm.run_qemu_c3 import REPO_ROOT, run_drm_parity

A_MAT = np.array([
    [1.0, -2.0, 3.0, 0.5, -1.5, 2.0],
    [-0.5, 4.0, 1.0, -2.5, 3.0, 0.25],
    [2.0, 0.0, -1.0, 1.5, 2.5, -3.0],
    [0.25, -1.0, 2.0, 3.0, -0.5, 1.0],
], dtype=np.float64)
B_MAT = np.array([
    [2.0, 1.0, -1.0, 0.5, 0.0, 1.5],
    [-1.0, 0.5, 2.0, -1.5, 3.0, 0.25],
    [0.5, -2.0, 1.5, 2.0, -0.5, 1.0],
    [1.5, 1.0, 0.25, -1.0, 2.0, -0.5],
    [-0.25, 3.0, -1.5, 1.0, 0.5, 2.0],
], dtype=np.float64)
EXPECTED_GEMM_FP64 = (A_MAT @ B_MAT.T).reshape(-1)


def _archive_log(name: str, content: str) -> None:
    """Archive failed C3 logs under reviews/stage2c-c3/logs/ without overwriting."""
    log_dir = REPO_ROOT / "reviews" / "stage2c-c3" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    uid = uuid.uuid4().hex[:8]
    (log_dir / f"{name}-{ts}-{uid}.log").write_text(content, encoding="utf-8")


def _extract_parity_json(text: str) -> dict[str, object]:
    """Extract C3_PARITY_JSON payload from command output."""
    m = re.search(r"C3_PARITY_JSON=(\{.*\})", text)
    assert m is not None, f"Missing C3_PARITY_JSON in output:\n{text[-2000:]}"
    return json.loads(m.group(1))


def _assert_common_parity(data: dict[str, object], is_ipc: bool) -> None:
    """Assert identical functional, oracle, negative, pool-stress, and zero-leak invariants."""
    assert data["spec_version"] == 0x00000300
    assert data["caps_ok"] == 1
    assert data["op_support_ok"] == 1
    assert data["null_guard_ok"] == 1
    assert data["fill_copy_ok"] == 1
    assert data["graph_ok"] == 1
    assert data["fence_ok"] == 1
    assert data["neg_ok"] == 1
    assert data["drm_sq0_eperm_ok"] == 1
    assert data["pool_stress_ok"] == 1
    assert data["big_chunk_ok"] == 1
    assert data["pool_total"] == 4 * 1024 * 1024
    assert data["pool_in_use"] == 0
    assert data["pool_allocs"] == data["pool_frees"]
    assert int(data["pool_allocs"]) >= 144
    assert data["final_contexts"] == 0
    assert data["final_bytes"] == 0
    if is_ipc:
        assert data["final_handles"] == 0
    got = np.asarray(data["gemm_output"], dtype=np.float64)
    np.testing.assert_allclose(got, EXPECTED_GEMM_FP64, rtol=1e-5, atol=1e-6)


def _build_host_binaries(tmp_dir: Path) -> tuple[Path, Path, Path]:
    """Compile uncp-devd, test_c3_parity, and test_c3_pool_and_concurrency with -Wall -Wextra -Werror."""
    devd = tmp_dir / "uncp-devd"
    parity = tmp_dir / "test_c3_parity"
    pool_conc = tmp_dir / "test_c3_pool_and_concurrency"
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Iinclude", "-Iinclude/uapi", "-Idevice", "-Iruntime",
            "device/uncp_pci_dev.c", "device/uncp_ops.c", "device/uncp_graph.c", "device/uncp_dev_ipc.c",
            "-o", str(devd), "-lm",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Iinclude", "-Iinclude/uapi", "-Idevice", "-Iruntime",
            "runtime/libuncp.c", "runtime/uncp_transport_ipc.c", "runtime/uncp_transport_drm.c",
            "tests/guest/test_c3_parity.c",
            "-o", str(parity), "-lm", "-pthread",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Iinclude", "-Iinclude/uapi", "-Idevice", "-Iruntime",
            "runtime/libuncp.c", "runtime/uncp_transport_ipc.c", "runtime/uncp_transport_drm.c",
            "tests/test_c3_pool_and_concurrency.c",
            "-o", str(pool_conc), "-lm", "-pthread",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return devd, parity, pool_conc


def _wait_for_socket(sock: Path, timeout_s: float = 5.0) -> None:
    """Wait until Unix domain socket appears on disk."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"IPC socket did not appear: {sock}")


def test_c3_facade_has_no_transport_headers() -> None:
    """Verify runtime/libuncp.c stays completely decoupled from IPC and DRM transport headers."""
    src = (REPO_ROOT / "runtime" / "libuncp.c").read_text(encoding="utf-8")
    for forbidden in ("sys/socket.h", "sys/un.h", "drm/uncp_drm.h", "uncp_pci_bridge.h"):
        assert forbidden not in src, f"Transport header {forbidden} leaked into runtime/libuncp.c"


@pytest.mark.parametrize("ram_mb", [64, 512, 1024])
def test_c3_ipc_ram_mb_scaling_and_pool_reuse(ram_mb: int) -> None:
    """Verify uncp-devd --ram-mb scaling and reusable 4 MB staging pool over ipc:// URI."""
    with tempfile.TemporaryDirectory(prefix="uncp_c3_ipc_") as td:
        tdir = Path(td)
        devd, parity, _ = _build_host_binaries(tdir)
        sock = tdir / "uncp.sock"
        proc = subprocess.Popen(
            [str(devd), str(sock), "--ram-mb", str(ram_mb)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_for_socket(sock)
            run = subprocess.run(
                [str(parity), f"ipc://{sock}"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert run.returncode == 0, f"IPC parity failed:\n{run.stdout}\n{run.stderr}"
            data = _extract_parity_json(run.stdout)
            _assert_common_parity(data, is_ipc=True)
            assert data["mem_total_bytes"] == ram_mb * 1024 * 1024
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if os.path.exists(sock):
                os.unlink(sock)


@pytest.mark.parametrize("bad_ram_mb", [0, 1025])
def test_c3_ipc_ram_mb_rejects_out_of_range(bad_ram_mb: int) -> None:
    """Verify uncp-devd rejects --ram-mb values outside [1, 1024]."""
    with tempfile.TemporaryDirectory(prefix="uncp_c3_badram_") as td:
        tdir = Path(td)
        devd, _, _ = _build_host_binaries(tdir)
        sock = tdir / "uncp.sock"
        proc = subprocess.run(
            [str(devd), str(sock), "--ram-mb", str(bad_ram_mb)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode != 0


def test_c3_pool_coalescing_errors_uri_and_concurrency() -> None:
    """Run adversarial pool unit, partial-chunk error, URI routing, and 4-thread IPC concurrency checks."""
    with tempfile.TemporaryDirectory(prefix="uncp_c3_pool_") as td:
        tdir = Path(td)
        devd, _, pool_conc = _build_host_binaries(tdir)
        sock = tdir / "uncp.sock"
        proc = subprocess.Popen(
            [str(devd), str(sock), "--ram-mb", "64"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_for_socket(sock)
            env = os.environ.copy()
            env["UNCP_STAGING_POOL_BYTES"] = "524288"
            run = subprocess.run(
                [str(pool_conc), str(sock)],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
            )
            assert run.returncode == 0, f"Pool/concurrency failed:\n{run.stdout}\n{run.stderr}"
            assert "C3_POOL_CONC_PASS" in run.stdout
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if os.path.exists(sock):
                os.unlink(sock)


def test_c3_dual_transport_ipc_vs_drm_exact_parity() -> None:
    """Verify identical libuncp results between host ipc:// and QEMU drm:///dev/accel/accel0."""
    with tempfile.TemporaryDirectory(prefix="uncp_c3_cmp_") as td:
        tdir = Path(td)
        devd, parity, _ = _build_host_binaries(tdir)
        sock = tdir / "uncp.sock"
        proc = subprocess.Popen(
            [str(devd), str(sock), "--ram-mb", "64"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_for_socket(sock)
            ipc_run = subprocess.run(
                [str(parity), f"ipc://{sock}"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert ipc_run.returncode == 0, f"IPC parity failed:\n{ipc_run.stdout}\n{ipc_run.stderr}"
            ipc_data = _extract_parity_json(ipc_run.stdout)
            _assert_common_parity(ipc_data, is_ipc=True)
            assert ipc_data["mem_total_bytes"] == 64 * 1024 * 1024
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    drm_proc = run_drm_parity(timeout_s=240)
    combined = f"{drm_proc.stdout}\n{drm_proc.stderr}"
    if drm_proc.returncode != 0 or "SCENARIO_PASS" not in drm_proc.stdout:
        _archive_log("drm_parity", combined)
        raise AssertionError(f"QEMU DRM C3 parity failed (rc={drm_proc.returncode}):\n{combined[-3000:]}")
    for marker in ("Oops:", "BUG:", "Call Trace:", "WARNING:", "Kernel panic"):
        if marker in drm_proc.stdout:
            _archive_log("drm_parity", combined)
            raise AssertionError(f"Kernel fault marker '{marker}' in DRM parity output")

    drm_data = _extract_parity_json(drm_proc.stdout)
    _assert_common_parity(drm_data, is_ipc=False)
    assert drm_data["mem_total_bytes"] == 64 * 1024 * 1024
    assert ipc_data["gemm_output"] == drm_data["gemm_output"]
    assert ipc_data["spec_version"] == drm_data["spec_version"]

    m_bare = re.search(r"C3_PARITY_BARE_JSON=(\{.*\})", drm_proc.stdout)
    assert m_bare is not None, f"Missing C3_PARITY_BARE_JSON in output:\n{drm_proc.stdout[-2000:]}"
    bare_data = json.loads(m_bare.group(1))
    assert bare_data["spec_version"] == 0x00000300
    assert bare_data["mem_total_bytes"] == 64 * 1024 * 1024
    assert bare_data["caps_ok"] == 1
    assert bare_data["op_support_ok"] == 1
    assert bare_data["null_guard_ok"] == 1
    assert bare_data["fill_copy_ok"] == 1
    assert bare_data["graph_ok"] == 1
    assert bare_data["fence_ok"] == 1
    assert bare_data["neg_ok"] == 1
    assert bare_data["drm_sq0_eperm_ok"] == 1
    assert bare_data["pool_stress_ok"] == 1
    assert bare_data["big_chunk_ok"] == 1
    assert bare_data["pool_total"] == 1048576
    assert bare_data["pool_in_use"] == 0
    assert bare_data["pool_allocs"] == bare_data["pool_frees"]
    assert int(bare_data["pool_allocs"]) >= 144
    assert bare_data["final_contexts"] == 0
    assert bare_data["final_bytes"] == 0
    assert bare_data["gemm_output"] == ipc_data["gemm_output"]
