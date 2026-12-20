"""Independent UNCP v0.2 protocol conformance harness and structure-aware fuzzer (Q1.3)."""

from __future__ import annotations

import struct
from typing import Any, Protocol

import numpy as np

from .abi_spec import (
    BAR0_OFFSETS,
    DTYPE_FP32,
    OP_ADMIN_CREATE_CQ,
    OP_ADMIN_CREATE_CTX,
    OP_ADMIN_CREATE_SQ,
    OP_ADMIN_DESTROY_CTX,
    OP_DMA_D2H,
    OP_DMA_H2D,
    OP_GEMM,
    OP_GRAPH_COMPILE,
    OP_GRAPH_EXEC,
    OP_MEM_ALLOC,
    OP_MEM_FREE,
    OP_NOP,
    STATUS_BOUNDS_VIOLATION,
    STATUS_GRAPH_INVALID,
    STATUS_INVALID_CTX,
    STATUS_INVALID_FIELD,
    STATUS_INVALID_HANDLE,
    STATUS_SGL_INVALID,
    STATUS_SUCCESS,
    UNCP_CQE_LAYOUT,
    UNCP_GRAPH_HDR_LAYOUT,
    UNCP_KV_PAGE_TABLE_HDR_LAYOUT,
    UNCP_SGL_DESC_LAYOUT,
    UNCP_SQE_LAYOUT,
    decode_cqe_status,
)
from .numerical_oracles import check_conformance_tolerance, oracle_gemm


class UncpDeviceUnderTest(Protocol):
    """Abstract interface for any independent UNCP v0.2 device under test."""

    def read_bar0(self, offset: int, size: int = 4) -> int:
        """Read 32-bit or 64-bit BAR0 register."""

    def write_bar0(self, offset: int, value: int, size: int = 4) -> None:
        """Write 32-bit or 64-bit BAR0 register."""

    def host_mem_alloc(self, size: int) -> int:
        """Allocate zeroed host DMA memory and return its IOVA."""

    def host_mem_write(self, iova: int, data: bytes) -> None:
        """Write bytes into host DMA memory."""

    def host_mem_read(self, iova: int, size: int) -> bytes:
        """Read bytes from host DMA memory."""

    def trigger_flr(self) -> None:
        """Trigger PCIe Function-Level Reset on the device."""

    def trigger_controller_reset(self) -> None:
        """Trigger CC.EN 1 -> 0 controller reset."""

    def active_resource_counts(self) -> dict[str, int]:
        """Return live device-side context, handle, and allocated_bytes counts."""


def _pack_sqe(
    opcode: int,
    flags: int = 0,
    cid: int = 1,
    ctx_id: int = 0,
    dst_handle: int = 0,
    src_handle: int = 0,
    param_addr: int = 0,
    length: int = 0,
    cdw10: int = 0,
    cdw11: int = 0,
    cdw12: int = 0,
    cdw13: int = 0,
    cdw14: int = 0,
    cdw15: int = 0,
) -> bytes:
    """Pack a 64-byte UNCP SQE in little-endian wire order."""
    return UNCP_SQE_LAYOUT.packer.pack(
        opcode,
        flags,
        cid,
        ctx_id,
        dst_handle,
        src_handle,
        param_addr,
        length,
        cdw10,
        cdw11,
        cdw12,
        cdw13,
        cdw14,
        cdw15,
    )


class _QueueControllerClient:
    """Minimal spec-derived host queue driver for conformance testing."""

    def __init__(self, dut: UncpDeviceUnderTest, admin_depth: int = 16) -> None:
        self.dut = dut
        self.sq_depths: dict[int, int] = {0: admin_depth}
        self.cq_depths: dict[int, int] = {0: admin_depth}
        self.sq_addrs: dict[int, int] = {0: dut.host_mem_alloc(admin_depth * 64)}
        self.cq_addrs: dict[int, int] = {0: dut.host_mem_alloc(admin_depth * 16)}
        self.sq_tails: dict[int, int] = {0: 0}
        self.cq_heads: dict[int, int] = {0: 0}
        self.cq_phases: dict[int, int] = {0: 1}
        self.sq_to_cq: dict[int, int] = {0: 0}
        self.next_cid = 1

        cap = dut.read_bar0(BAR0_OFFSETS["CAP"], 8)
        self.dstrd = (cap >> 32) & 0xF

        dut.write_bar0(BAR0_OFFSETS["CC"], 0, 4)
        aqa = ((admin_depth - 1) << 16) | (admin_depth - 1)
        dut.write_bar0(BAR0_OFFSETS["AQA"], aqa, 4)
        dut.write_bar0(BAR0_OFFSETS["ASQ"], self.sq_addrs[0], 8)
        dut.write_bar0(BAR0_OFFSETS["ACQ"], self.cq_addrs[0], 8)
        cc = (1 << 0) | (6 << 16) | (4 << 20)
        dut.write_bar0(BAR0_OFFSETS["CC"], cc, 4)
        csts = dut.read_bar0(BAR0_OFFSETS["CSTS"], 4)
        assert (csts & 1) == 1, "Controller failed to set CSTS.RDY=1"

    def db_sq_tail(self, qid: int) -> int:
        """Compute SQ Tail doorbell BAR0 offset."""
        return BAR0_OFFSETS["DOORBELL_BASE"] + (2 * qid) * (4 << self.dstrd)

    def db_cq_head(self, qid: int) -> int:
        """Compute CQ Head doorbell BAR0 offset."""
        return BAR0_OFFSETS["DOORBELL_BASE"] + (2 * qid + 1) * (4 << self.dstrd)

    def submit_raw(self, sq_id: int, sqe_bytes: bytes, ring_db: bool = True) -> int:
        """Write raw 64B SQE into SQ[sq_id] and optionally ring SQ Tail doorbell."""
        depth = self.sq_depths[sq_id]
        tail = self.sq_tails[sq_id]
        self.dut.host_mem_write(self.sq_addrs[sq_id] + tail * 64, sqe_bytes)
        new_tail = (tail + 1) % depth
        self.sq_tails[sq_id] = new_tail
        if ring_db:
            self.dut.write_bar0(self.db_sq_tail(sq_id), new_tail, 4)
        return tail

    def poll_one(self, cq_id: int, consume: bool = True) -> dict[str, int] | None:
        """Poll one completion from CQ[cq_id] using Phase Tag and optionally advance CQ Head."""
        depth = self.cq_depths[cq_id]
        head = self.cq_heads[cq_id]
        phase = self.cq_phases[cq_id]
        raw = self.dut.host_mem_read(self.cq_addrs[cq_id] + head * 16, 16)
        result, sq_head, sq_id, cid, status = UNCP_CQE_LAYOUT.packer.unpack(raw)
        dec = decode_cqe_status(status)
        if dec["phase"] != phase:
            return None
        if consume:
            new_head = (head + 1) % depth
            self.cq_heads[cq_id] = new_head
            if new_head == 0:
                self.cq_phases[cq_id] = phase ^ 1
            self.dut.write_bar0(self.db_cq_head(cq_id), new_head, 4)
        return {
            "result": result,
            "sq_head": sq_head,
            "sq_id": sq_id,
            "cid": cid,
            "sct": dec["sct"],
            "sc": dec["sc"],
            "dnr": dec["dnr"],
            "phase": dec["phase"],
        }

    def exec_cmd(self, sq_id: int, opcode: int, **kwargs: Any) -> dict[str, int]:
        """Submit command and return its single decoded CQE."""
        cid = kwargs.pop("cid", self.next_cid)
        self.next_cid = (self.next_cid + 1) & 0xFFFF or 1
        sqe = _pack_sqe(opcode=opcode, cid=cid, **kwargs)
        self.submit_raw(sq_id, sqe, ring_db=True)
        cq_id = self.sq_to_cq[sq_id]
        cqe = self.poll_one(cq_id, consume=True)
        assert cqe is not None, f"Missing CQE for opcode=0x{opcode:02x} cid={cid}"
        assert cqe["cid"] == cid, f"CQE cid={cqe['cid']} != {cid}"
        return cqe

    def create_io_pair(self, qid: int, depth: int, cq_depth: int | None = None, ien: int = 1) -> None:
        """Create I/O CQ and SQ of given depths with configurable interrupt enable."""
        c_depth = cq_depth if cq_depth is not None else depth
        cq_addr = self.dut.host_mem_alloc(c_depth * 16)
        sq_addr = self.dut.host_mem_alloc(depth * 64)
        self.cq_addrs[qid] = cq_addr
        self.sq_addrs[qid] = sq_addr
        self.cq_depths[qid] = c_depth
        self.sq_depths[qid] = depth
        self.cq_heads[qid] = 0
        self.sq_tails[qid] = 0
        self.cq_phases[qid] = 1
        self.sq_to_cq[qid] = qid

        cqe_cq = self.exec_cmd(
            0,
            OP_ADMIN_CREATE_CQ,
            dst_handle=cq_addr,
            cdw10=((c_depth - 1) << 16) | qid,
            cdw11=(qid << 16) | ((ien & 1) << 1) | 1,
        )
        assert (cqe_cq["sct"], cqe_cq["sc"]) == STATUS_SUCCESS
        cqe_sq = self.exec_cmd(0, OP_ADMIN_CREATE_SQ, dst_handle=sq_addr, cdw10=((depth - 1) << 16) | qid, cdw11=(qid << 16) | 1)
        assert (cqe_sq["sct"], cqe_sq["sc"]) == STATUS_SUCCESS


def run_circular_queue_conformance(
    dut: UncpDeviceUnderTest,
    depths: tuple[int, ...] = (2, 5, 13, 64),
) -> None:
    """Verify modular wraparound, non-power-of-two depths, INTMS/INTMC, CQ backpressure, and illegal doorbells."""
    for idx, depth in enumerate(depths, start=1):
        dut.trigger_controller_reset()
        client = _QueueControllerClient(dut, admin_depth=16)
        client.create_io_pair(idx, depth)

        dut.write_bar0(BAR0_OFFSETS["INTMS"], 1 << idx, 4)
        assert (dut.read_bar0(BAR0_OFFSETS["INTMS"], 4) & (1 << idx)) != 0
        dut.write_bar0(BAR0_OFFSETS["INTMC"], 1 << idx, 4)
        assert (dut.read_bar0(BAR0_OFFSETS["INTMS"], 4) & (1 << idx)) == 0

        for step in range(depth * 3 + 2):
            cqe = client.exec_cmd(idx, OP_NOP, cdw10=step, cdw11=depth)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS, f"OP_NOP failed at depth={depth} step={step}"
            assert cqe["sq_head"] == client.sq_tails[idx]

        if depth >= 4:
            client.dut.write_bar0(client.db_sq_tail(idx), depth, 4)
            csts = client.dut.read_bar0(BAR0_OFFSETS["CSTS"], 4)
            fault = client.dut.read_bar0(BAR0_OFFSETS["FAULT_CODE"], 4)
            assert (csts & (1 << 1)) != 0, "Illegal out-of-range doorbell did not set CSTS.CFS=1"
            assert fault == 0x0003, f"Expected FAULT_INVALID_DOORBELL (3), got {fault}"

    dut.trigger_controller_reset()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, depth=8, cq_depth=4)
    for k in range(3):
        client.submit_raw(1, _pack_sqe(OP_NOP, cid=200 + k, cdw10=k), ring_db=False)
    client.dut.write_bar0(client.db_sq_tail(1), client.sq_tails[1], 4)

    client.submit_raw(1, _pack_sqe(OP_NOP, cid=299, cdw10=99), ring_db=True)
    cqe0 = client.poll_one(1, consume=False)
    assert cqe0 is not None and cqe0["cid"] == 200, "CQ backpressure overwrote unconsumed CQE 200!"

    new_h = (client.cq_heads[1] + 1) % 4
    client.cq_heads[1] = new_h
    client.dut.write_bar0(client.db_cq_head(1), new_h, 4)

    seen_cids = [cqe0["cid"]]
    for _ in range(3):
        cqe = client.poll_one(1, consume=True)
        assert cqe is not None, "Stalled CQE did not drain after CQ Head advancement!"
        seen_cids.append(cqe["cid"])
    assert seen_cids == [200, 201, 202, 299], f"Unexpected CQ backpressure sequence: {seen_cids}"


def run_bounds_and_isolation_conformance(dut: UncpDeviceUnderTest) -> None:
    """Verify overflow-safe bounds, cross-context isolation, SGL cycles, and stale DEV_GEN handles."""
    dut.trigger_controller_reset()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)

    cqe_ctx1 = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)
    cqe_ctx2 = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)
    assert (cqe_ctx1["sct"], cqe_ctx1["sc"]) == STATUS_SUCCESS
    assert (cqe_ctx2["sct"], cqe_ctx2["sc"]) == STATUS_SUCCESS
    ctx1 = cqe_ctx1["result"]
    ctx2 = cqe_ctx2["result"]

    cqe_alloc = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx1, length=4096)
    assert (cqe_alloc["sct"], cqe_alloc["sc"]) == STATUS_SUCCESS
    h1 = cqe_alloc["result"]

    host_buf = client.dut.host_mem_alloc(4096)
    cqe_ovf = client.exec_cmd(
        1,
        OP_DMA_H2D,
        ctx_id=ctx1,
        dst_handle=h1,
        src_handle=host_buf,
        param_addr=(1 << 64) - 2048,
        length=4096,
    )
    assert (cqe_ovf["sct"], cqe_ovf["sc"]) == STATUS_BOUNDS_VIOLATION, "64-bit integer overflow bypassed bounds check!"

    cqe_cross = client.exec_cmd(
        1,
        OP_DMA_H2D,
        ctx_id=ctx2,
        dst_handle=h1,
        src_handle=host_buf,
        param_addr=0,
        length=64,
    )
    assert (cqe_cross["sct"], cqe_cross["sc"]) == STATUS_INVALID_CTX, "Cross-context handle access was not rejected!"

    sgl_a = client.dut.host_mem_alloc(32)
    sgl_b = client.dut.host_mem_alloc(32)
    client.dut.host_mem_write(sgl_a, UNCP_SGL_DESC_LAYOUT.packer.pack(sgl_b, 16, b"\x00\x00\x00", 0x20))
    client.dut.host_mem_write(sgl_b, UNCP_SGL_DESC_LAYOUT.packer.pack(sgl_a, 16, b"\x00\x00\x00", 0x20))
    cqe_cyc = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx1, flags=0x04, dst_handle=h1, src_handle=sgl_a, param_addr=0, length=64)
    assert (cqe_cyc["sct"], cqe_cyc["sc"]) == STATUS_SGL_INVALID, "Cyclic SGL chain was not rejected!"

    dut.trigger_flr()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)
    cqe_ctx3 = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)
    ctx3 = cqe_ctx3["result"]
    cqe_stale = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx3, dst_handle=h1, src_handle=host_buf, param_addr=0, length=64)
    assert (cqe_stale["sct"], cqe_stale["sc"]) == STATUS_INVALID_HANDLE, "Pre-FLR handle remained valid after reset!"


def run_completion_ordering_conformance(dut: UncpDeviceUnderTest) -> None:
    """Verify DMA payload and CQE fields are fully visible when Phase Tag flips."""
    dut.trigger_controller_reset()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)
    ctx_id = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)["result"]
    h_buf = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_id, length=4096)["result"]
    src_iova = client.dut.host_mem_alloc(4096)
    dst_iova = client.dut.host_mem_alloc(4096)

    for i in range(1, 10):
        cqe = client.exec_cmd(1, OP_NOP, cdw10=0xCAFE0000 + i, cdw11=0xBEEF0000 + i)
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        expected_res = ((0xBEEF0000 + i) << 32) | (0xCAFE0000 + i)
        assert cqe["result"] == expected_res, f"Observed stale/corrupt CQE result: {cqe['result']:#x} != {expected_res:#x}"

        payload = bytes([(i * 37 + j) & 0xFF for j in range(1024)])
        client.dut.host_mem_write(src_iova, payload)
        client.dut.host_mem_write(dst_iova, b"\xA5" * 1024)
        cqe_h2d = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx_id, dst_handle=h_buf, src_handle=src_iova, length=1024)
        assert (cqe_h2d["sct"], cqe_h2d["sc"]) == STATUS_SUCCESS
        cqe_d2h = client.exec_cmd(1, OP_DMA_D2H, ctx_id=ctx_id, dst_handle=dst_iova, src_handle=h_buf, length=1024)
        assert (cqe_d2h["sct"], cqe_d2h["sc"]) == STATUS_SUCCESS
        observed = client.dut.host_mem_read(dst_iova, 1024)
        assert observed == payload, f"DMA payload not visible upon CQE phase flip on iter {i}!"


def run_numerical_gemm_conformance(dut: UncpDeviceUnderTest) -> None:
    """Execute multi-shape FP32 GEMMs on DUT and compare against FP64 oracle with dot_abs."""
    dut.trigger_controller_reset()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)
    ctx_id = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)["result"]

    ha = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_id, length=8192)["result"]
    hb = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_id, length=8192)["result"]
    hy = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_id, length=8192)["result"]

    host_a = client.dut.host_mem_alloc(8192)
    host_b = client.dut.host_mem_alloc(8192)
    host_y = client.dut.host_mem_alloc(8192)
    cdw13 = (DTYPE_FP32 << 24) | (DTYPE_FP32 << 16) | (DTYPE_FP32 << 8) | DTYPE_FP32
    alpha_bits = struct.unpack("<I", struct.pack("<f", 1.0))[0]

    rng = np.random.default_rng(1234)
    for m, n, k in ((4, 5, 6), (1, 16, 32), (7, 3, 19)):
        a = rng.standard_normal((m, k), dtype=np.float32)
        b = rng.standard_normal((n, k), dtype=np.float32)
        expected = oracle_gemm(a, b, alpha=1.0, trans_a=False, trans_b=True, out_dtype="fp32")
        dot_abs = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64)).T

        client.dut.host_mem_write(host_a, a.tobytes())
        client.dut.host_mem_write(host_b, b.tobytes())
        cqe_h_a = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx_id, dst_handle=ha, src_handle=host_a, length=a.nbytes)
        assert (cqe_h_a["sct"], cqe_h_a["sc"]) == STATUS_SUCCESS
        cqe_h_b = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx_id, dst_handle=hb, src_handle=host_b, length=b.nbytes)
        assert (cqe_h_b["sct"], cqe_h_b["sc"]) == STATUS_SUCCESS

        cqe_gemm = client.exec_cmd(
            1,
            OP_GEMM,
            ctx_id=ctx_id,
            dst_handle=hy,
            src_handle=ha,
            param_addr=hb,
            cdw10=m,
            cdw11=n,
            cdw12=k,
            cdw13=cdw13,
            cdw14=alpha_bits,
            cdw15=0x02,
        )
        assert (cqe_gemm["sct"], cqe_gemm["sc"]) == STATUS_SUCCESS
        cqe_d_y = client.exec_cmd(1, OP_DMA_D2H, ctx_id=ctx_id, dst_handle=host_y, src_handle=hy, length=expected.nbytes)
        assert (cqe_d_y["sct"], cqe_d_y["sc"]) == STATUS_SUCCESS

        raw_y = client.dut.host_mem_read(host_y, expected.nbytes)
        actual = np.frombuffer(raw_y, dtype=np.float32).reshape((m, n))
        tol = check_conformance_tolerance(actual, expected, op_class="reduction", out_dtype="fp32", k_dim=k, dot_abs=dot_abs)
        assert tol["passed"], f"GEMM ({m},{n},{k}) failed independent FP64 oracle check: {tol}"


def run_descriptor_fuzz_conformance(dut: UncpDeviceUnderTest, seed: int = 42, iterations: int = 250) -> None:
    """Run deterministic structure-aware descriptor fuzzer with strict expected (SCT, SC) checks."""
    dut.trigger_controller_reset()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)
    ctx_id = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)["result"]
    h_buf = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_id, length=4096)["result"]
    host_scratch = client.dut.host_mem_alloc(4096)

    rng = np.random.default_rng(seed)
    for it in range(iterations):
        mode = it % 4
        if mode == 0:
            bad_flags = int(rng.integers(1, 4, dtype=np.uint8)) << 6
            bad_op = int(rng.choice([OP_NOP, 0x7F, 0xFE]))
            cqe = client.exec_cmd(1, bad_op, ctx_id=ctx_id, flags=bad_flags)
            assert (cqe["sct"], cqe["sc"]) == STATUS_INVALID_FIELD
        elif mode == 1:
            bad_len = 0 if rng.random() < 0.5 else int(rng.integers(1, 16))
            bad_ts = int(rng.choice([0x08, 0x09, 0x58, 0x20])) if bad_len == 0 else int(rng.choice([0x09, 0x20]))
            bad_sgl = UNCP_SGL_DESC_LAYOUT.packer.pack(host_scratch, bad_len, b"\x00\x00\x00", bad_ts)
            client.dut.host_mem_write(host_scratch, bad_sgl)
            cqe = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx_id, flags=0x04, dst_handle=h_buf, src_handle=host_scratch, length=64)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SGL_INVALID
        elif mode == 2:
            bad_magic = int(rng.integers(0, 0xFFFFFFFF, dtype=np.uint32))
            if bad_magic == 0x47504355:
                bad_magic ^= 1
            bad_dag = UNCP_GRAPH_HDR_LAYOUT.packer.pack(bad_magic, 2, 0, 1, 1, 152, 0, 0)
            client.dut.host_mem_write(host_scratch, bad_dag)
            cqe = client.exec_cmd(1, OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=host_scratch, length=152)
            assert (cqe["sct"], cqe["sc"]) == STATUS_GRAPH_INVALID
        else:
            bad_kv_magic = int(rng.integers(0, 0xFFFFFFFF, dtype=np.uint32))
            bad_bt = int(rng.choice([0, 3, 16, 32]))
            bad_kv = UNCP_KV_PAGE_TABLE_HDR_LAYOUT.packer.pack(bad_kv_magic, 2, bad_bt, 1, 4, h_buf, h_buf)
            client.dut.host_mem_write(host_scratch, bad_kv)
            cqe = client.exec_cmd(1, OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=0x123456, param_addr=host_scratch, length=32)
            assert (cqe["sct"], cqe["sc"]) == STATUS_INVALID_HANDLE


def run_resource_leak_conformance(dut: UncpDeviceUnderTest, cycles: int = 50) -> None:
    """Verify zero leaked contexts, handles, or allocated bytes across create/alloc/destroy/FLR cycles."""
    dut.trigger_controller_reset()
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)

    for _ in range(cycles):
        ctx_id = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)["result"]
        h = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_id, length=8192)["result"]
        cqe_free = client.exec_cmd(1, OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h)
        assert (cqe_free["sct"], cqe_free["sc"]) == STATUS_SUCCESS
        cqe_d = client.exec_cmd(0, OP_ADMIN_DESTROY_CTX, cdw10=ctx_id)
        assert (cqe_d["sct"], cqe_d["sc"]) == STATUS_SUCCESS

    counts = dut.active_resource_counts()
    assert counts["contexts"] == 0, f"Leaked contexts: {counts}"
    assert counts["handles"] == 0, f"Leaked handles: {counts}"
    assert counts["allocated_bytes"] == 0, f"Leaked memory: {counts}"


def run_memory_scrub_and_devgen_conformance(dut: UncpDeviceUnderTest) -> None:
    """Verify cross-context zero-scrubbing on buffer reuse and monotonic DEV_GEN advance on FLR."""
    dut.trigger_controller_reset()
    gen_before = dut.read_bar0(BAR0_OFFSETS["DEV_GEN"], 4)
    client = _QueueControllerClient(dut, admin_depth=16)
    client.create_io_pair(1, 16)

    cqe_ca = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)
    assert (cqe_ca["sct"], cqe_ca["sc"]) == STATUS_SUCCESS
    ctx_a = cqe_ca["result"]
    cqe_hs = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_a, length=4096)
    assert (cqe_hs["sct"], cqe_hs["sc"]) == STATUS_SUCCESS
    h_secret = cqe_hs["result"]
    host_src = client.dut.host_mem_alloc(4096)
    host_dst = client.dut.host_mem_alloc(4096)
    secret = b"\x5A" * 4096
    client.dut.host_mem_write(host_src, secret)
    cqe_w = client.exec_cmd(1, OP_DMA_H2D, ctx_id=ctx_a, dst_handle=h_secret, src_handle=host_src, length=4096)
    assert (cqe_w["sct"], cqe_w["sc"]) == STATUS_SUCCESS
    cqe_f = client.exec_cmd(1, OP_MEM_FREE, ctx_id=ctx_a, dst_handle=h_secret)
    assert (cqe_f["sct"], cqe_f["sc"]) == STATUS_SUCCESS

    cqe_cb = client.exec_cmd(0, OP_ADMIN_CREATE_CTX)
    assert (cqe_cb["sct"], cqe_cb["sc"]) == STATUS_SUCCESS
    ctx_b = cqe_cb["result"]
    cqe_hf = client.exec_cmd(1, OP_MEM_ALLOC, ctx_id=ctx_b, length=4096)
    assert (cqe_hf["sct"], cqe_hf["sc"]) == STATUS_SUCCESS
    h_fresh = cqe_hf["result"]
    cqe_r = client.exec_cmd(1, OP_DMA_D2H, ctx_id=ctx_b, dst_handle=host_dst, src_handle=h_fresh, length=4096)
    assert (cqe_r["sct"], cqe_r["sc"]) == STATUS_SUCCESS
    observed = client.dut.host_mem_read(host_dst, 4096)
    assert observed == b"\x00" * 4096, "Reused device buffer leaked non-zero bytes across contexts!"

    dut.trigger_flr()
    gen_after = dut.read_bar0(BAR0_OFFSETS["DEV_GEN"], 4)
    assert gen_after != 0 and gen_after != gen_before, f"DEV_GEN did not advance across FLR: {gen_before} -> {gen_after}"
