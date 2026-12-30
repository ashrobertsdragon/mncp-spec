"""End-to-end Q2 vertical slice, live Q1-vs-C11 conformance, and Linux 6.8 kbuild tests."""

from __future__ import annotations

import array
import json
import mmap
import os
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from conformance.abi_spec import (
    SPEC_VERSION_0_3,
    STATUS_BOUNDS_VIOLATION,
    STATUS_INVALID_FIELD,
    STATUS_INVALID_HANDLE,
)
from conformance.harness import (
    run_bounds_and_isolation_conformance,
    run_circular_queue_conformance,
    run_completion_ordering_conformance,
    run_descriptor_fuzz_conformance,
    run_numerical_gemm_conformance,
    run_resource_leak_conformance,
)
from conformance.numerical_oracles import check_conformance_tolerance, oracle_gemm

REPO_ROOT = Path(__file__).resolve().parent.parent
IPC_MAGIC = 0x554E4350
IPC_INIT_SHM = 1
IPC_CFG_READ = 2
IPC_CFG_WRITE = 3
IPC_BAR0_READ = 4
IPC_BAR0_WRITE = 5
IPC_FLR = 6
IPC_CTRL_RESET = 7
IPC_STATS = 8
IPC_REQ_STRUCT = struct.Struct("<IIIIQQ")
IPC_RESP_STRUCT = struct.Struct("<iIIIQQ")


class _C11IpcDeviceClient:
    """Thin Python IPC UncpDeviceUnderTest adapter talking to live C11 uncp-devd."""

    def __init__(self, sock_path: Path, shm_size: int = 4 * 1024 * 1024) -> None:
        self.iova_base = 0x20000000
        self.shm_size = shm_size
        self.bump = 0
        self.fd = os.memfd_create("py_q1_dma", os.MFD_CLOEXEC)
        os.ftruncate(self.fd, shm_size)
        self.mm = mmap.mmap(self.fd, shm_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(str(sock_path))
        st, _ = self._rpc(IPC_INIT_SHM, 0, self.iova_base, shm_size, fd_to_send=self.fd)
        assert st == 0

    def close(self) -> None:
        """Release socket, mmap, and memfd resources."""
        self.sock.close()
        self.mm.close()
        os.close(self.fd)

    def _rpc(
        self,
        op: int,
        size: int,
        addr: int,
        value: int,
        fd_to_send: int | None = None,
    ) -> tuple[int, dict[str, int]]:
        req = IPC_REQ_STRUCT.pack(IPC_MAGIC, op, size, 0, addr, value)
        if fd_to_send is not None:
            ancdata = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd_to_send]))]
            self.sock.sendmsg([req], ancdata)
        else:
            self.sock.sendall(req)

        buf = bytearray()
        while len(buf) < IPC_RESP_STRUCT.size:
            chunk = self.sock.recv(IPC_RESP_STRUCT.size - len(buf))
            if not chunk:
                raise RuntimeError("uncp-devd closed IPC socket unexpectedly")
            buf.extend(chunk)
        st, ctx_cnt, h_cnt, _, val, alloc_b = IPC_RESP_STRUCT.unpack(bytes(buf))
        return st, {
            "value": val,
            "contexts": ctx_cnt,
            "handles": h_cnt,
            "allocated_bytes": alloc_b,
        }

    def read_bar0(self, offset: int, size: int = 4) -> int:
        """Read 32-bit or 64-bit BAR0 register from C11 uncp-devd."""
        _, resp = self._rpc(IPC_BAR0_READ, size, offset, 0)
        return resp["value"]

    def write_bar0(self, offset: int, value: int, size: int = 4) -> None:
        """Write 32-bit or 64-bit BAR0 register on C11 uncp-devd."""
        self._rpc(IPC_BAR0_WRITE, size, offset, value)

    def host_mem_alloc(self, size: int) -> int:
        """Allocate zeroed host DMA memory and return its IOVA."""
        aligned_off = (self.bump + 4095) & ~4095
        aligned_sz = (size + 4095) & ~4095
        assert aligned_off + aligned_sz <= self.shm_size
        self.mm[aligned_off : aligned_off + aligned_sz] = b"\x00" * aligned_sz
        self.bump = aligned_off + aligned_sz
        return self.iova_base + aligned_off

    def host_mem_write(self, iova: int, data: bytes) -> None:
        """Write bytes into shared host DMA aperture."""
        off = iova - self.iova_base
        self.mm[off : off + len(data)] = data

    def host_mem_read(self, iova: int, size: int) -> bytes:
        """Read bytes from shared host DMA aperture."""
        off = iova - self.iova_base
        return bytes(self.mm[off : off + size])

    def trigger_flr(self) -> None:
        """Trigger PCIe FLR on C11 uncp-devd."""
        self._rpc(IPC_FLR, 0, 0, 0)

    def trigger_controller_reset(self) -> None:
        """Trigger controller reset on C11 uncp-devd."""
        self._rpc(IPC_CTRL_RESET, 0, 0, 0)

    def active_resource_counts(self) -> dict[str, int]:
        """Return live device-side context, handle, and byte counts."""
        _, resp = self._rpc(IPC_STATS, 0, 0, 0)
        return {
            "contexts": resp["contexts"],
            "handles": resp["handles"],
            "allocated_bytes": resp["allocated_bytes"],
        }


def _spawn_devd(sock_path: Path) -> subprocess.Popen[str]:
    """Start compiled C11 uncp-devd daemon and wait for READY banner."""
    bin_path = os.environ.get("UNCP_DEVD_BIN") or str(REPO_ROOT / "build" / "uncp-devd")
    cmd = [bin_path, str(sock_path)]
    ram_mb = os.environ.get("UNCP_DEVD_RAM_MB")
    if ram_mb:
        cmd.extend(["--ram-mb", ram_mb])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline().strip()
        if line.startswith("READY"):
            return proc
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"uncp-devd exited early: {err}")
    proc.kill()
    raise TimeoutError("Timed out waiting for uncp-devd READY")


def _stop_devd(proc: subprocess.Popen[str], timeout_s: float = 10.0) -> None:
    """Terminate uncp-devd cleanly and assert zero exit code when UNCP_DEVD_ASSERT_ZERO_RC=1."""
    proc.terminate()
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait(timeout=timeout_s)
        if os.environ.get("UNCP_DEVD_ASSERT_ZERO_RC") == "1":
            err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"uncp-devd hung on SIGTERM and was killed:\n{err}")
    if os.environ.get("UNCP_DEVD_ASSERT_ZERO_RC") == "1" and rc != 0:
        err = proc.stderr.read() if proc.stderr else ""
        raise AssertionError(f"uncp-devd exited with rc={rc}:\n{err}")


def test_q2_c11_end_to_end_vertical_slice(tmp_path: Path) -> None:
    """Verify 13-step C11 vertical slice against independent FP64 oracle and negative paths."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    vs_bin = os.environ.get("UNCP_VERTICAL_SLICE_BIN") or str(REPO_ROOT / "build" / "uncp_vertical_slice")
    sock_path = tmp_path / "uncp_vs.sock"
    devd = _spawn_devd(sock_path)
    try:
        out = subprocess.run(
            [vs_bin, str(sock_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        _stop_devd(devd)

    payload: dict[str, Any] = json.loads(out.stdout.strip())
    assert payload["spec_version"] == SPEC_VERSION_0_3
    assert payload["mem_type"] == 1
    assert payload["mem_channels"] == 12
    assert payload["op_caps_ok"] == 1
    assert payload["graph_ok"] == 1
    assert payload["fence_ok"] == 1
    assert payload["power_cap_mw"] == 250000
    assert payload["log_page_ok"] == 1
    assert payload["abort_ok"] == 1
    assert payload["libuncp_neg_ok"] == 1
    assert (payload["neg_rsvd_sct"], payload["neg_rsvd_sc"]) == STATUS_INVALID_FIELD
    assert (payload["neg_handle_sct"], payload["neg_handle_sc"]) == STATUS_INVALID_HANDLE
    assert (payload["neg_ovf_sct"], payload["neg_ovf_sc"]) == STATUS_BOUNDS_VIOLATION
    assert payload["final_contexts"] == 0
    assert payload["final_handles"] == 0
    assert payload["final_bytes"] == 0

    a_mat = np.array(
        [
            [1.0, -2.0, 3.0, 0.5, -1.5, 2.0],
            [-0.5, 4.0, 1.0, -2.5, 3.0, 0.25],
            [2.0, 0.0, -1.0, 1.5, 2.5, -3.0],
            [0.25, -1.0, 2.0, 3.0, -0.5, 1.0],
        ],
        dtype=np.float32,
    )
    b_mat = np.array(
        [
            [2.0, 1.0, -1.0, 0.5, 0.0, 1.5],
            [-1.0, 0.5, 2.0, -1.5, 3.0, 0.25],
            [0.5, -2.0, 1.5, 2.0, -0.5, 1.0],
            [1.5, 1.0, 0.25, -1.0, 2.0, -0.5],
            [-0.25, 3.0, -1.5, 1.0, 0.5, 2.0],
        ],
        dtype=np.float32,
    )
    expected = oracle_gemm(a_mat, b_mat, alpha=1.0, trans_a=False, trans_b=True, out_dtype="fp32")
    actual = np.array(payload["gemm_output"], dtype=np.float32).reshape((4, 5))
    tol = check_conformance_tolerance(actual, expected, op_class="reduction", out_dtype="fp32", k_dim=6)
    assert tol["passed"], f"C11 GEMM output deviated from independent FP64 oracle: {tol}"


def test_q2_independent_q1_conformance_against_c11_device(tmp_path: Path) -> None:
    """Run all 6 Q1 independent conformance suites directly against compiled C11 uncp-devd."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "uncp_q1.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path)
    try:
        run_circular_queue_conformance(dut, depths=(2, 5, 13, 64))
        run_bounds_and_isolation_conformance(dut)
        run_completion_ordering_conformance(dut)
        run_numerical_gemm_conformance(dut)
        run_descriptor_fuzz_conformance(dut, seed=42, iterations=250)
        run_resource_leak_conformance(dut, cycles=50)

        gen_before = dut.read_bar0(0x0058, 4)
        dut._rpc(IPC_CFG_WRITE, 2, 0x48, 1 << 15)
        gen_after = dut.read_bar0(0x0058, 4)
        assert gen_after == gen_before + 1
    finally:
        dut.close()
        _stop_devd(devd)


def test_q2_linux_6_8_kernel_driver_compiles() -> None:
    """Verify Linux 6.8 PCIe + DRM Accel kernel module compiles cleanly against installed headers."""
    try:
        subprocess.run(
            ["make", "-C", str(REPO_ROOT), "kernel-driver"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert (REPO_ROOT / "driver" / "linux" / "uncp_accel.ko").exists()
    finally:
        subprocess.run(
            ["make", "-C", str(REPO_ROOT), "clean"],
            check=False,
            capture_output=True,
            text=True,
        )
