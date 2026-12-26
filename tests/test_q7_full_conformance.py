"""Stage 2B Q7 comprehensive 16-category live C11 conformance, fuzzing, and adversarial suite."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from conformance.abi_spec import (
    BAR0_OFFSETS,
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_GGUF_Q8_0,
    DTYPE_MXFP4,
    GRAPH_MAGIC,
    OP_ACT,
    OP_ADMIN_ASYNC_EVENT_REQ,
    OP_ADMIN_CREATE_CTX,
    OP_ADMIN_DESTROY_CTX,
    OP_ADMIN_IDENTIFY,
    OP_DMA_D2H,
    OP_DMA_H2D,
    OP_ELEMWISE,
    OP_EMBED_LOOKUP,
    OP_GEMM,
    OP_GEMV,
    OP_GRAPH_COMPILE,
    OP_GRAPH_DESTROY,
    OP_GRAPH_EXEC,
    OP_MEM_ALLOC,
    OP_MEM_FREE,
    OP_MOE_COMBINE,
    OP_MOE_GROUPED_GEMM,
    OP_MOE_ROUTE,
    OP_NOP,
    OP_QUANT_CAST,
    OP_RMS_NORM,
    OP_ROPE,
    OP_SDPA,
    OP_TENSOR_CONCAT,
    SPEC_VERSION_0_3,
    STATUS_ABORTED,
    STATUS_BOUNDS_VIOLATION,
    STATUS_CRC_MISMATCH,
    STATUS_DATA_XFER_ERR,
    STATUS_GRAPH_INVALID,
    STATUS_INVALID_CTX,
    STATUS_INVALID_FIELD,
    STATUS_INVALID_HANDLE,
    STATUS_SGL_INVALID,
    STATUS_SUCCESS,
    STRUCT_SPECS,
    UNCP_CQE_LAYOUT,
    UNCP_GRAPH_HDR_LAYOUT,
    UNCP_IDENTIFY_LAYOUT,
    UNCP_SGL_DESC_LAYOUT,
    UNCP_TENSOR_DESC_LAYOUT,
    decode_cqe_status,
    validate_graph_hdr_reserved,
    validate_kv_seq_reserved,
    validate_op_cap_desc_reserved,
    validate_seq_exec_desc_reserved,
    validate_sgl_reserved,
    validate_sqe_reserved,
    verify_c11_abi_with_gcc,
)
from conformance.golden_fixtures import build_all_golden_fixtures
from conformance.harness import (
    _QueueControllerClient,
    _pack_sqe,
    run_bounds_and_isolation_conformance,
    run_circular_queue_conformance,
    run_completion_ordering_conformance,
    run_descriptor_fuzz_conformance,
    run_memory_scrub_and_devgen_conformance,
    run_numerical_gemm_conformance,
)
from conformance.mutation_suite import run_mutation_campaign
from conformance.numerical_oracles import (
    ACT_SILU,
    ACT_SWIGLU_GATED,
    SUBOP_ADD,
    check_conformance_tolerance,
    oracle_act,
    oracle_elemwise,
    oracle_embed_lookup,
    oracle_gemm,
    oracle_gemm_dot_abs,
    oracle_gemv,
    oracle_moe_combine,
    oracle_moe_grouped_gemm,
    oracle_moe_route,
    oracle_rms_norm,
    oracle_rope,
    oracle_sdpa,
    oracle_tensor_concat,
)
from conformance.quant_fixtures import dequant_gguf_q8_0, dequant_mxfp4, encode_gguf_q8_0, encode_mxfp4
from tests.test_q2_vertical_slice import REPO_ROOT, _C11IpcDeviceClient, _spawn_devd
from tests.test_q4_dynamic_graphs import _build_dag, _f32_bits, _graph_node, _pack_exec_args, _tensor_desc

IPC_SURPRISE_REMOVE = 9
IPC_IRQ_COUNT = 10
CSTS_RDY = 1 << 0
CSTS_CFS = 1 << 1
CSTS_SURPRISE_RST = 1 << 6
NSSR_TRIGGER = 0x50434E55


@pytest.fixture(scope="module")
def built_binaries() -> None:
    """Ensure C11 reference daemon and vertical slice binary are compiled."""
    subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)


def _open_dut(tmp_path: Path, name: str, shm_size: int = 8 * 1024 * 1024) -> tuple[subprocess.Popen[str], _C11IpcDeviceClient]:
    """Spawn uncp-devd and connect IPC client, cleaning up process on connect error."""
    sock_path = tmp_path / f"{name}.sock"
    devd = _spawn_devd(sock_path)
    try:
        dut = _C11IpcDeviceClient(sock_path, shm_size=shm_size)
    except Exception:
        devd.terminate()
        try:
            devd.wait(timeout=5)
        except subprocess.TimeoutExpired:
            devd.kill()
            devd.wait(timeout=5)
        raise
    return devd, dut


def _close_dut(devd: subprocess.Popen[str], dut: _C11IpcDeviceClient) -> None:
    """Close IPC client and cleanly terminate uncp-devd with kill fallback."""
    dut.close()
    devd.terminate()
    try:
        devd.wait(timeout=5)
    except subprocess.TimeoutExpired:
        devd.kill()
        devd.wait(timeout=5)


def _create_ctx(ctrl: _QueueControllerClient) -> int:
    """Create execution context and assert STATUS_SUCCESS."""
    cqe = ctrl.exec_cmd(0, opcode=OP_ADMIN_CREATE_CTX)
    assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return int(cqe["result"])


def _alloc_upload(ctrl: _QueueControllerClient, ctx_id: int, data: bytes) -> int:
    """Allocate device buffer asserting STATUS_SUCCESS and upload bytes via OP_DMA_H2D."""
    cqe_a = ctrl.exec_cmd(1, opcode=OP_MEM_ALLOC, ctx_id=ctx_id, length=max(len(data), 4096))
    assert (cqe_a["sct"], cqe_a["sc"]) == STATUS_SUCCESS
    h = int(cqe_a["result"])
    if data:
        iova = ctrl.dut.host_mem_alloc(len(data))
        ctrl.dut.host_mem_write(iova, data)
        cqe = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx_id, dst_handle=h, src_handle=iova, length=len(data))
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return h


def _download(ctrl: _QueueControllerClient, ctx_id: int, handle: int, nbytes: int) -> bytes:
    """Download bytes from device buffer via OP_DMA_D2H."""
    iova = ctrl.dut.host_mem_alloc(nbytes)
    cqe = ctrl.exec_cmd(1, opcode=OP_DMA_D2H, ctx_id=ctx_id, dst_handle=iova, src_handle=handle, length=nbytes)
    assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return ctrl.dut.host_mem_read(iova, nbytes)


def _next_gen(gen: int) -> int:
    """Compute next valid monotonic DEV_GEN wrapping 0xFFFFFFFF -> 1."""
    nxt = (gen + 1) & 0xFFFFFFFF
    return 1 if nxt == 0 else nxt


def _f32_to_fp16_bytes(arr: np.ndarray) -> bytes:
    """Encode float32 numpy array to IEEE 754 binary16 little-endian bytes."""
    return np.asarray(arr, dtype=np.float16).tobytes()


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Encode float32 numpy array to bfloat16 little-endian bytes using round-to-nearest-even."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding) >> 16).astype(np.uint16).tobytes()


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Decode bfloat16 little-endian bytes to float32 numpy array."""
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32)


def test_q7_cat01_02_03_abi_endianness_and_reserved_bits(built_binaries: None, tmp_path: Path) -> None:
    """Cats 1-3: 15 golden structs, LE alignment/IDENTIFY wire decode, and live reserved-bit + DNR=1 rejection."""
    fixtures = build_all_golden_fixtures()
    assert len(fixtures) == 15
    abi = verify_c11_abi_with_gcc()
    assert len(abi["sizes"]) == 15
    for name, fx in fixtures.items():
        layout = STRUCT_SPECS[name]
        assert len(fx.raw_bytes) == layout.size
        assert fx.expected_offsets == layout.field_offsets()

    assert not validate_sqe_reserved(fixtures["uncp_sqe"].negative_reserved_bytes or b"")
    assert not validate_sgl_reserved(fixtures["uncp_sgl_desc"].negative_reserved_bytes or b"")
    assert not validate_graph_hdr_reserved(fixtures["uncp_graph_hdr"].negative_reserved_bytes or b"")
    assert not validate_kv_seq_reserved(fixtures["uncp_kv_seq_desc"].negative_reserved_bytes or b"")
    assert not validate_op_cap_desc_reserved(fixtures["uncp_op_cap_desc"].negative_reserved_bytes or b"")
    assert not validate_seq_exec_desc_reserved(fixtures["uncp_seq_exec_desc"].negative_reserved_bytes or b"")

    devd, dut = _open_dut(tmp_path, "q7_cat123")
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=16)
        ctrl.create_io_pair(1, 16)
        ctx_id = _create_ctx(ctrl)

        id_iova = dut.host_mem_alloc(UNCP_IDENTIFY_LAYOUT.size)
        cqe_id = ctrl.exec_cmd(0, opcode=OP_ADMIN_IDENTIFY, dst_handle=id_iova, length=UNCP_IDENTIFY_LAYOUT.size)
        assert (cqe_id["sct"], cqe_id["sc"]) == STATUS_SUCCESS
        raw_id = dut.host_mem_read(id_iova, UNCP_IDENTIFY_LAYOUT.size)
        id_fields = UNCP_IDENTIFY_LAYOUT.packer.unpack(raw_id)
        assert id_fields[3] == SPEC_VERSION_0_3

        cqe_rsvd_sqe = ctrl.exec_cmd(1, opcode=OP_NOP, ctx_id=ctx_id, flags=0x80)
        assert (cqe_rsvd_sqe["sct"], cqe_rsvd_sqe["sc"]) == STATUS_INVALID_FIELD
        assert cqe_rsvd_sqe["dnr"] == 1

        h_buf = _alloc_upload(ctrl, ctx_id, b"")
        sgl_iova = dut.host_mem_alloc(64)
        dut.host_mem_write(sgl_iova, UNCP_SGL_DESC_LAYOUT.packer.pack(sgl_iova + 32, 64, b"\x01\x00\x00", 0x08))
        cqe_sgl = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx_id, flags=0x04, dst_handle=h_buf, src_handle=sgl_iova, length=64)
        assert (cqe_sgl["sct"], cqe_sgl["sc"]) == STATUS_SGL_INVALID
        assert cqe_sgl["dnr"] == 1

        bad_hdr = UNCP_GRAPH_HDR_LAYOUT.packer.pack(GRAPH_MAGIC, 2, 0, 0, 0, 32, 0, 0x01)
        dag_iova = dut.host_mem_alloc(64)
        dut.host_mem_write(dag_iova, bad_hdr)
        cqe_gh = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=32)
        assert (cqe_gh["sct"], cqe_gh["sc"]) == STATUS_GRAPH_INVALID
        assert cqe_gh["dnr"] == 1

        base_cc = (1 << 0) | (6 << 16) | (4 << 20)
        for bad_bit_mask in (1 << 25, 1 << 1, 1 << 4, 1 << 11, 1 << 7, 3 << 14):
            dut.write_bar0(BAR0_OFFSETS["CC"], 0, 4)
            dut.write_bar0(BAR0_OFFSETS["AQA"], (15 << 16) | 15, 4)
            dut.write_bar0(BAR0_OFFSETS["ASQ"], ctrl.sq_addrs[0], 8)
            dut.write_bar0(BAR0_OFFSETS["ACQ"], ctrl.cq_addrs[0], 8)
            dut.write_bar0(BAR0_OFFSETS["CC"], base_cc | bad_bit_mask, 4)
            csts = dut.read_bar0(BAR0_OFFSETS["CSTS"], 4)
            assert (csts & CSTS_CFS) != 0 and (csts & CSTS_RDY) == 0, f"CC bad mask {bad_bit_mask:#x} accepted"

        dut.write_bar0(BAR0_OFFSETS["CC"], 0, 4)
        dut.write_bar0(BAR0_OFFSETS["AQA"], (15 << 16) | 15, 4)
        dut.write_bar0(BAR0_OFFSETS["ASQ"], ctrl.sq_addrs[0], 8)
        dut.write_bar0(BAR0_OFFSETS["ACQ"], ctrl.cq_addrs[0], 8)
        dut.write_bar0(BAR0_OFFSETS["CC"], base_cc, 4)
        assert (dut.read_bar0(BAR0_OFFSETS["CSTS"], 4) & CSTS_RDY) == 1
        dut.write_bar0(BAR0_OFFSETS["CC"], base_cc | (1 << 25), 4)
        assert (dut.read_bar0(BAR0_OFFSETS["CSTS"], 4) & CSTS_CFS) != 0

        dut.write_bar0(BAR0_OFFSETS["CC"], 0, 4)
        dut.write_bar0(BAR0_OFFSETS["AQA"], (15 << 16) | 15, 4)
        dut.write_bar0(BAR0_OFFSETS["ASQ"], ctrl.sq_addrs[0], 8)
        dut.write_bar0(BAR0_OFFSETS["ACQ"], ctrl.cq_addrs[0], 8)
        dut.write_bar0(BAR0_OFFSETS["CC"], base_cc | (1 << 24), 4)
        csts_atom = dut.read_bar0(BAR0_OFFSETS["CSTS"], 4)
        assert (csts_atom & CSTS_RDY) != 0 and (csts_atom & CSTS_CFS) == 0
        dut.write_bar0(BAR0_OFFSETS["CC"], (base_cc & ~1) | (1 << 14), 4)
        csts_shn = dut.read_bar0(BAR0_OFFSETS["CSTS"], 4)
        assert (csts_shn & (2 << 2)) != 0 and (csts_shn & CSTS_CFS) == 0
    finally:
        _close_dut(devd, dut)


def test_q7_cat04_05_06_queues_scrubbing_and_irqs(built_binaries: None, tmp_path: Path) -> None:
    """Cats 4-6: Wraparound/backpressure, concurrent ctx zero-scrubbing, INTMS/INTMC, and live AER abort CQE."""
    devd, dut = _open_dut(tmp_path, "q7_cat456")
    try:
        run_circular_queue_conformance(dut, depths=(2, 5, 13, 64))
        run_completion_ordering_conformance(dut)
        run_memory_scrub_and_devgen_conformance(dut)

        dut.trigger_controller_reset()
        ctrl = _QueueControllerClient(dut, admin_depth=16)
        ctrl.create_io_pair(1, 16, ien=1)

        _, resp0 = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        irq_base = resp0["value"]
        cqe_unmasked = ctrl.exec_cmd(1, opcode=OP_NOP, cdw10=1)
        assert (cqe_unmasked["sct"], cqe_unmasked["sc"]) == STATUS_SUCCESS
        _, resp1 = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        assert resp1["value"] > irq_base

        dut.write_bar0(BAR0_OFFSETS["INTMS"], 1 << 1, 4)
        _, resp_m0 = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        cqe_masked = ctrl.exec_cmd(1, opcode=OP_NOP, cdw10=2)
        assert (cqe_masked["sct"], cqe_masked["sc"]) == STATUS_SUCCESS
        _, resp_m1 = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        assert resp_m1["value"] == resp_m0["value"]

        dut.write_bar0(BAR0_OFFSETS["INTMC"], 1 << 1, 4)
        cqe_unm2 = ctrl.exec_cmd(1, opcode=OP_NOP, cdw10=3)
        assert (cqe_unm2["sct"], cqe_unm2["sc"]) == STATUS_SUCCESS
        _, resp_u = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        assert resp_u["value"] > resp_m1["value"]

        acq_slot_addr = ctrl.cq_addrs[0] + ctrl.cq_heads[0] * 16
        dut.host_mem_write(acq_slot_addr, b"\x00" * 16)
        ctrl.submit_raw(0, _pack_sqe(opcode=OP_ADMIN_ASYNC_EVENT_REQ, cid=777), ring_db=True)
        dut.trigger_controller_reset()
        assert (dut.read_bar0(BAR0_OFFSETS["CSTS"], 4) & CSTS_RDY) == 0
        raw_aer_cqe = dut.host_mem_read(acq_slot_addr, 16)
        _, _, _, aer_cid, aer_status = UNCP_CQE_LAYOUT.packer.unpack(raw_aer_cqe)
        aer_dec = decode_cqe_status(aer_status)
        assert aer_cid == 777
        assert (aer_dec["sct"], aer_dec["sc"]) == STATUS_ABORTED
    finally:
        _close_dut(devd, dut)


def test_q7_cat07_08_09_10_malformed_overflow_sgl_and_isolation(built_binaries: None, tmp_path: Path) -> None:
    """Cats 7-10: Malformed DAG/rank/CRC/cycle, UINT64_MAX overflows, deep/zero/cyclic SGLs, isolation."""
    devd, dut = _open_dut(tmp_path, "q7_cat78910")
    try:
        run_bounds_and_isolation_conformance(dut)

        dut.trigger_controller_reset()
        ctrl = _QueueControllerClient(dut, admin_depth=16)
        ctrl.create_io_pair(1, 32)
        ctx1 = _create_ctx(ctrl)
        ctx2 = _create_ctx(ctrl)
        h1 = _alloc_upload(ctrl, ctx1, b"")

        cqe_ovf_alloc = ctrl.exec_cmd(1, opcode=OP_MEM_ALLOC, ctx_id=ctx1, length=(1 << 64) - 16)
        assert (cqe_ovf_alloc["sct"], cqe_ovf_alloc["sc"]) == STATUS_INVALID_FIELD
        cqe_zero_alloc = ctrl.exec_cmd(1, opcode=OP_MEM_ALLOC, ctx_id=ctx1, length=0)
        assert (cqe_zero_alloc["sct"], cqe_zero_alloc["sc"]) == STATUS_INVALID_FIELD

        host64 = dut.host_mem_alloc(64)
        cqe_ovf_h2d = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx1, dst_handle=h1, src_handle=host64, param_addr=(1 << 64) - 32, length=64)
        assert (cqe_ovf_h2d["sct"], cqe_ovf_h2d["sc"]) == STATUS_BOUNDS_VIOLATION
        cqe_ovf_d2h = ctrl.exec_cmd(1, opcode=OP_DMA_D2H, ctx_id=ctx1, dst_handle=host64, src_handle=h1, param_addr=(1 << 64) - 32, length=64)
        assert (cqe_ovf_d2h["sct"], cqe_ovf_d2h["sc"]) == STATUS_BOUNDS_VIOLATION

        cqe_zero = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx1, dst_handle=0, src_handle=host64, length=64)
        assert (cqe_zero["sct"], cqe_zero["sc"]) == STATUS_INVALID_HANDLE
        cqe_cross = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx2, dst_handle=h1)
        assert (cqe_cross["sct"], cqe_cross["sc"]) == STATUS_INVALID_CTX

        t0 = _tensor_desc(1, DTYPE_FP32, (4,), 2, buf_handle=h1)
        t1 = _tensor_desc(1, DTYPE_FP32, (4,), 3, buf_handle=h1)
        dup_dag = _build_dag([t0, t1], [_graph_node(OP_ACT, [1], [1], [4, ACT_SILU, 0])])
        dag_iova = dut.host_mem_alloc(len(dup_dag))
        dut.host_mem_write(dag_iova, dup_dag)
        cqe_dup = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx1, src_handle=dag_iova, length=len(dup_dag))
        assert (cqe_dup["sct"], cqe_dup["sc"]) == STATUS_GRAPH_INVALID

        bad_rank_t = UNCP_TENSOR_DESC_LAYOUT.packer.pack(1, DTYPE_FP32, 5, 2, 0, h1, 0, 16, 1, 1, 1, 4, 16, 16, 16, 4)
        bad_rank_dag = _build_dag([bad_rank_t], [_graph_node(OP_ACT, [1], [1], [4, ACT_SILU, 0])])
        br_iova = dut.host_mem_alloc(len(bad_rank_dag))
        dut.host_mem_write(br_iova, bad_rank_dag)
        cqe_rank = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx1, src_handle=br_iova, length=len(bad_rank_dag))
        assert (cqe_rank["sct"], cqe_rank["sc"]) == STATUS_GRAPH_INVALID

        t_a = _tensor_desc(1, DTYPE_FP32, (4,), 2, buf_handle=h1)
        t_b = _tensor_desc(2, DTYPE_FP32, (4,), 3, buf_handle=h1)
        bad_crc_dag = _build_dag([t_a, t_b], [_graph_node(OP_ACT, [1], [2], [4, ACT_SILU, 0])], corrupt_crc=True)
        crc_iova = dut.host_mem_alloc(len(bad_crc_dag))
        dut.host_mem_write(crc_iova, bad_crc_dag)
        cqe_crc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx1, src_handle=crc_iova, length=len(bad_crc_dag))
        assert (cqe_crc["sct"], cqe_crc["sc"]) == STATUS_CRC_MISMATCH

        tc1 = _tensor_desc(1, DTYPE_FP32, (4,), 2, buf_handle=h1)
        tc2 = _tensor_desc(2, DTYPE_FP32, (4,), 5, buf_handle=h1)
        cyc_dag = _build_dag(
            [tc1, tc2],
            [_graph_node(OP_ACT, [1], [2], [4, ACT_SILU, 0]), _graph_node(OP_ACT, [2], [1], [4, ACT_SILU, 0])],
        )
        cyc_iova = dut.host_mem_alloc(len(cyc_dag))
        dut.host_mem_write(cyc_iova, cyc_dag)
        cqe_cyc_dag = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx1, src_handle=cyc_iova, length=len(cyc_dag))
        assert (cqe_cyc_dag["sct"], cqe_cyc_dag["sc"]) == STATUS_GRAPH_INVALID

        sgl_nodes = [dut.host_mem_alloc(32) for _ in range(18)]
        for idx in range(17):
            dut.host_mem_write(
                sgl_nodes[idx],
                UNCP_SGL_DESC_LAYOUT.packer.pack(sgl_nodes[idx + 1], 16, b"\x00\x00\x00", 0x20),
            )
        dut.host_mem_write(
            sgl_nodes[17],
            UNCP_SGL_DESC_LAYOUT.packer.pack(host64, 64, b"\x00\x00\x00", 0x08),
        )
        cqe_deep = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx1, flags=0x04, dst_handle=h1, src_handle=sgl_nodes[0], length=64)
        assert (cqe_deep["sct"], cqe_deep["sc"]) == STATUS_SGL_INVALID

        sgl_zero = dut.host_mem_alloc(32)
        dut.host_mem_write(sgl_zero, UNCP_SGL_DESC_LAYOUT.packer.pack(host64, 0, b"\x00\x00\x00", 0x08))
        cqe_sz = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx1, flags=0x04, dst_handle=h1, src_handle=sgl_zero, length=64)
        assert (cqe_sz["sct"], cqe_sz["sc"]) == STATUS_SGL_INVALID

        sgl_short = dut.host_mem_alloc(32)
        dut.host_mem_write(sgl_short, UNCP_SGL_DESC_LAYOUT.packer.pack(host64, 32, b"\x00\x00\x00", 0x08))
        cqe_mm = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx1, flags=0x04, dst_handle=h1, src_handle=sgl_short, length=64)
        assert (cqe_mm["sct"], cqe_mm["sc"]) == STATUS_DATA_XFER_ERR

        cqe_free_h1 = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx1, dst_handle=h1)
        assert (cqe_free_h1["sct"], cqe_free_h1["sc"]) == STATUS_SUCCESS
        cqe_freed = ctrl.exec_cmd(1, opcode=OP_DMA_H2D, ctx_id=ctx1, dst_handle=h1, src_handle=host64, length=64)
        assert (cqe_freed["sct"], cqe_freed["sc"]) == STATUS_INVALID_HANDLE
    finally:
        _close_dut(devd, dut)


def test_q7_cat11_12_numerical_oracles_and_dynamic_graph(built_binaries: None, tmp_path: Path) -> None:
    """Cats 11-12: Live C11 UNCP_LLM_V1 opcodes vs FP64 oracles and dynamic-pos/shape graph execution.

    Extended FP8/GGUF_Q4_K/Q5_K/Q6_K sweeps live in tests/test_q3_semantics_and_quant.py;
    paged KV-cache, CoW, and hetero-batch MLA/GQA live in tests/test_q4_dynamic_graphs.py.
    """
    devd, dut = _open_dut(tmp_path, "q7_cat1112", shm_size=16 * 1024 * 1024)
    try:
        run_numerical_gemm_conformance(dut)

        dut.trigger_controller_reset()
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        ctrl.create_io_pair(1, 64)
        ctx = _create_ctx(ctrl)
        rng = np.random.default_rng(77)

        a = rng.standard_normal((2, 32), dtype=np.float32)
        b = rng.standard_normal((4, 32), dtype=np.float32)
        b_mxfp4 = encode_mxfp4(b)
        b_q8 = encode_gguf_q8_0(b)
        for w_name, s_id, d_id, w_id, a_bytes, w_bytes, a_dec, w_dec, out_dec in (
            ("fp32", DTYPE_FP32, DTYPE_FP32, DTYPE_FP32, a.tobytes(), b.tobytes(), a, b, "fp32"),
            ("fp16", DTYPE_FP16, DTYPE_FP16, DTYPE_FP16, _f32_to_fp16_bytes(a), _f32_to_fp16_bytes(b), np.asarray(a, np.float16).astype(np.float32), np.asarray(b, np.float16).astype(np.float32), "fp16"),
            ("bf16", DTYPE_BF16, DTYPE_BF16, DTYPE_BF16, _f32_to_bf16_bytes(a), _f32_to_bf16_bytes(b), _bf16_bytes_to_f32(_f32_to_bf16_bytes(a)).reshape(2, 32), _bf16_bytes_to_f32(_f32_to_bf16_bytes(b)).reshape(4, 32), "bf16"),
            ("mxfp4", DTYPE_FP32, DTYPE_FP32, DTYPE_MXFP4, a.tobytes(), b_mxfp4, a, dequant_mxfp4(b_mxfp4, 4).reshape(4, 32), "fp32"),
            ("q8_0", DTYPE_FP32, DTYPE_FP32, DTYPE_GGUF_Q8_0, a.tobytes(), b_q8, a, dequant_gguf_q8_0(b_q8, 4).reshape(4, 32), "fp32"),
        ):
            ha = _alloc_upload(ctrl, ctx, a_bytes)
            hb = _alloc_upload(ctrl, ctx, w_bytes)
            hy = _alloc_upload(ctrl, ctx, b"\x00" * 32)
            cdw13 = s_id | (d_id << 8) | (w_id << 16) | (DTYPE_FP32 << 24)
            cqe = ctrl.exec_cmd(
                1, opcode=OP_GEMM, ctx_id=ctx, dst_handle=hy, src_handle=ha, param_addr=hb,
                cdw10=2, cdw11=4, cdw12=32, cdw13=cdw13, cdw14=_f32_bits(1.0), cdw15=0x02,
            )
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS, f"GEMM {w_name} failed"
            if out_dec == "fp16":
                got = np.frombuffer(_download(ctrl, ctx, hy, 16), dtype=np.float16).astype(np.float32).reshape(2, 4)
            elif out_dec == "bf16":
                got = _bf16_bytes_to_f32(_download(ctrl, ctx, hy, 16)).reshape(2, 4)
            else:
                got = np.frombuffer(_download(ctrl, ctx, hy, 32), dtype=np.float32).reshape(2, 4)
            ref = oracle_gemm(a_dec, w_dec, alpha=1.0, trans_a=False, trans_b=True, out_dtype=out_dec)
            assert check_conformance_tolerance(
                got, ref, "reduction", out_dec, k_dim=32, dot_abs=oracle_gemm_dot_abs(a_dec, w_dec, trans_b=True)
            )["passed"], f"GEMM {w_name} failed FP64 oracle"

        ha1 = _alloc_upload(ctrl, ctx, a[:1].tobytes())
        hb_f = _alloc_upload(ctrl, ctx, b.tobytes())
        hgv = _alloc_upload(ctrl, ctx, b"\x00" * 16)
        cqe_gv = ctrl.exec_cmd(
            1, opcode=OP_GEMV, ctx_id=ctx, dst_handle=hgv, src_handle=ha1, param_addr=hb_f,
            cdw10=1, cdw11=4, cdw12=32, cdw13=0, cdw14=_f32_bits(1.0), cdw15=0x02,
        )
        assert (cqe_gv["sct"], cqe_gv["sc"]) == STATUS_SUCCESS
        got_gv = np.frombuffer(_download(ctrl, ctx, hgv, 16), dtype=np.float32).reshape(1, 4)
        ref_gv = oracle_gemv(a[:1], b, trans_b=True, out_dtype="fp32")
        assert check_conformance_tolerance(got_gv, ref_gv, "reduction", "fp32", k_dim=32)["passed"]

        x = rng.standard_normal((1, 8), dtype=np.float32)
        w_n = rng.standard_normal((8,), dtype=np.float32)
        hx = _alloc_upload(ctrl, ctx, x.tobytes())
        hw = _alloc_upload(ctrl, ctx, w_n.tobytes())
        hy_n = _alloc_upload(ctrl, ctx, b"\x00" * 32)
        cqe_n = ctrl.exec_cmd(
            1, opcode=OP_RMS_NORM, ctx_id=ctx, dst_handle=hy_n, src_handle=hx, param_addr=hw,
            cdw10=1, cdw11=8, cdw12=_f32_bits(1e-5), cdw13=0, cdw14=0,
        )
        assert (cqe_n["sct"], cqe_n["sc"]) == STATUS_SUCCESS
        got_n = np.frombuffer(_download(ctrl, ctx, hy_n, 32), dtype=np.float32).reshape(1, 8)
        assert check_conformance_tolerance(got_n, oracle_rms_norm(x, w_n, eps=1e-5), "reduction", "fp32", k_dim=8)["passed"]

        v = rng.standard_normal((4,), dtype=np.float32)
        hv = _alloc_upload(ctrl, ctx, v.tobytes())
        hvo = _alloc_upload(ctrl, ctx, b"\x00" * 16)
        cqe_ew = ctrl.exec_cmd(1, opcode=OP_ELEMWISE, ctx_id=ctx, dst_handle=hvo, src_handle=hv, param_addr=hv, cdw10=4, cdw11=SUBOP_ADD, cdw12=0)
        assert (cqe_ew["sct"], cqe_ew["sc"]) == STATUS_SUCCESS
        assert np.allclose(np.frombuffer(_download(ctrl, ctx, hvo, 16), dtype=np.float32), oracle_elemwise(v, v, SUBOP_ADD))

        hbf = _alloc_upload(ctrl, ctx, b"\x00" * 16)
        cqe_qc = ctrl.exec_cmd(1, opcode=OP_QUANT_CAST, ctx_id=ctx, dst_handle=hbf, src_handle=hv, cdw10=4, cdw11=DTYPE_FP32, cdw12=DTYPE_BF16, cdw13=_f32_bits(1.0), cdw14=0)
        assert (cqe_qc["sct"], cqe_qc["sc"]) == STATUS_SUCCESS
        assert check_conformance_tolerance(_bf16_bytes_to_f32(_download(ctrl, ctx, hbf, 8)), v, "elementwise", "bf16")["passed"]

        tbl = rng.standard_normal((8, 32), dtype=np.float32)
        tbl_q8 = encode_gguf_q8_0(tbl)
        ids = np.array([3, 0, 7], dtype=np.int32)
        htbl = _alloc_upload(ctrl, ctx, tbl_q8)
        hids = _alloc_upload(ctrl, ctx, ids.tobytes())
        hemb = _alloc_upload(ctrl, ctx, b"\x00" * (3 * 32 * 4))
        cqe_emb = ctrl.exec_cmd(1, opcode=OP_EMBED_LOOKUP, ctx_id=ctx, dst_handle=hemb, src_handle=hids, param_addr=htbl, cdw10=3, cdw11=32, cdw12=8, cdw13=DTYPE_GGUF_Q8_0)
        assert (cqe_emb["sct"], cqe_emb["sc"]) == STATUS_SUCCESS
        got_emb = np.frombuffer(_download(ctrl, ctx, hemb, 3 * 32 * 4), dtype=np.float32).reshape(3, 32)
        assert check_conformance_tolerance(got_emb, oracle_embed_lookup(ids, dequant_gguf_q8_0(tbl_q8, 8).reshape(8, 32)), "elementwise", "fp32")["passed"]

        q_sd = rng.standard_normal((1, 2, 2, 8), dtype=np.float32)
        k_sd = rng.standard_normal((1, 4, 2, 8), dtype=np.float32)
        v_sd = rng.standard_normal((1, 4, 2, 8), dtype=np.float32)
        hq = _alloc_upload(ctrl, ctx, q_sd.tobytes())
        hk = _alloc_upload(ctrl, ctx, k_sd.tobytes())
        hv_s = _alloc_upload(ctrl, ctx, v_sd.tobytes())
        ho_s = _alloc_upload(ctrl, ctx, b"\x00" * q_sd.nbytes)
        sdpa_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 2, 2, 8), 2, buf_handle=hq),
                _tensor_desc(2, DTYPE_FP32, (1, 4, 2, 8), 2, buf_handle=hk),
                _tensor_desc(3, DTYPE_FP32, (1, 4, 2, 8), 2, buf_handle=hv_s),
                _tensor_desc(4, DTYPE_FP32, (1, 2, 2, 8), 3, buf_handle=ho_s),
            ],
            [_graph_node(OP_SDPA, [1, 2, 3], [4], [2, 2, 8 | (8 << 16), _f32_bits(1.0 / np.sqrt(8.0)), 4, 0x0])],
        )
        sd_iova = dut.host_mem_alloc(len(sdpa_dag))
        dut.host_mem_write(sd_iova, sdpa_dag)
        cqe_sdc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx, src_handle=sd_iova, length=len(sdpa_dag))
        assert (cqe_sdc["sct"], cqe_sdc["sc"]) == STATUS_SUCCESS
        gsd = int(cqe_sdc["result"])
        s_args = _pack_exec_args(0, 1, 2, [])
        sai = dut.host_mem_alloc(len(s_args))
        dut.host_mem_write(sai, s_args)
        cqe_sde = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx, dst_handle=gsd, param_addr=sai, length=len(s_args))
        assert (cqe_sde["sct"], cqe_sde["sc"]) == STATUS_SUCCESS
        got_sd = np.frombuffer(_download(ctrl, ctx, ho_s, q_sd.nbytes), dtype=np.float32).reshape(1, 2, 2, 8)
        assert check_conformance_tolerance(got_sd, oracle_sdpa(q_sd, k_sd, v_sd, causal=False), "reduction", "fp32", k_dim=4)["passed"]
        cqe_sdd = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx, dst_handle=gsd)
        assert (cqe_sdd["sct"], cqe_sdd["sc"]) == STATUS_SUCCESS

        m_tok, n_exp, top_k, h_dim, ffn_d = 1, 4, 2, 4, 4
        logits = rng.standard_normal((m_tok, n_exp), dtype=np.float32)
        rbias = rng.standard_normal((n_exp,), dtype=np.float32)
        x_m = rng.standard_normal((m_tok, h_dim), dtype=np.float32)
        wg = rng.standard_normal((n_exp, ffn_d, h_dim), dtype=np.float32)
        wu = rng.standard_normal((n_exp, ffn_d, h_dim), dtype=np.float32)
        wd = rng.standard_normal((n_exp, h_dim, ffn_d), dtype=np.float32)
        sh = rng.standard_normal((m_tok, h_dim), dtype=np.float32)
        ex = rng.standard_normal((m_tok, 2), dtype=np.float32)
        h_l = _alloc_upload(ctrl, ctx, logits.tobytes())
        h_rb = _alloc_upload(ctrl, ctx, rbias.tobytes())
        h_rw = _alloc_upload(ctrl, ctx, b"")
        h_ri = _alloc_upload(ctrl, ctx, b"")
        h_xm = _alloc_upload(ctrl, ctx, x_m.tobytes())
        h_wg = _alloc_upload(ctrl, ctx, wg.tobytes())
        h_wu = _alloc_upload(ctrl, ctx, wu.tobytes())
        h_wd = _alloc_upload(ctrl, ctx, wd.tobytes())
        h_g = _alloc_upload(ctrl, ctx, b"")
        h_u = _alloc_upload(ctrl, ctx, b"")
        h_a = _alloc_upload(ctrl, ctx, b"")
        h_d = _alloc_upload(ctrl, ctx, b"")
        h_sh = _alloc_upload(ctrl, ctx, sh.tobytes())
        h_c = _alloc_upload(ctrl, ctx, b"")
        h_ex = _alloc_upload(ctrl, ctx, ex.tobytes())
        h_mo = _alloc_upload(ctrl, ctx, b"")
        moe_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (m_tok, n_exp), 2, buf_handle=h_l),
                _tensor_desc(2, DTYPE_FP32, (n_exp,), 0, buf_handle=h_rb),
                _tensor_desc(3, DTYPE_FP32, (m_tok, top_k), 5, buf_handle=h_rw),
                _tensor_desc(4, 13, (m_tok, top_k), 5, buf_handle=h_ri),
                _tensor_desc(5, DTYPE_FP32, (m_tok, h_dim), 2, buf_handle=h_xm),
                _tensor_desc(6, DTYPE_FP32, (n_exp, ffn_d, h_dim), 0, buf_handle=h_wg),
                _tensor_desc(7, DTYPE_FP32, (n_exp, ffn_d, h_dim), 0, buf_handle=h_wu),
                _tensor_desc(8, DTYPE_FP32, (n_exp, h_dim, ffn_d), 0, buf_handle=h_wd),
                _tensor_desc(9, DTYPE_FP32, (m_tok, top_k, ffn_d), 5, buf_handle=h_g),
                _tensor_desc(10, DTYPE_FP32, (m_tok, top_k, ffn_d), 5, buf_handle=h_u),
                _tensor_desc(11, DTYPE_FP32, (m_tok, top_k, ffn_d), 5, buf_handle=h_a),
                _tensor_desc(12, DTYPE_FP32, (m_tok, top_k, h_dim), 5, buf_handle=h_d),
                _tensor_desc(13, DTYPE_FP32, (m_tok, h_dim), 2, buf_handle=h_sh),
                _tensor_desc(14, DTYPE_FP32, (m_tok, h_dim), 5, buf_handle=h_c),
                _tensor_desc(15, DTYPE_FP32, (m_tok, 2), 2, buf_handle=h_ex),
                _tensor_desc(16, DTYPE_FP32, (m_tok, h_dim + 2), 3, buf_handle=h_mo),
            ],
            [
                _graph_node(OP_MOE_ROUTE, [1, 2], [3, 4], [m_tok, n_exp, top_k | (2 << 16) | (1 << 24), 0x7, _f32_bits(1e-6), _f32_bits(1.5)]),
                _graph_node(OP_MOE_GROUPED_GEMM, [5, 6, 4], [9], [m_tok, ffn_d, h_dim, 0, (n_exp << 16) | top_k, 0x2]),
                _graph_node(OP_MOE_GROUPED_GEMM, [5, 7, 4], [10], [m_tok, ffn_d, h_dim, 0, (n_exp << 16) | top_k, 0x2]),
                _graph_node(OP_ACT, [9, 10], [11], [m_tok * top_k * ffn_d, ACT_SWIGLU_GATED, 0]),
                _graph_node(OP_MOE_GROUPED_GEMM, [11, 8, 4], [12], [m_tok, h_dim, ffn_d, 0, (n_exp << 16) | top_k, 0x22]),
                _graph_node(OP_MOE_COMBINE, [12, 3, 13], [14], [m_tok, top_k, h_dim, 0, 0x1]),
                _graph_node(OP_TENSOR_CONCAT, [14, 15], [16], [m_tok, h_dim, 2, 1, 1, 0]),
            ],
        )
        m_iova = dut.host_mem_alloc(len(moe_dag))
        dut.host_mem_write(m_iova, moe_dag)
        cqe_mc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx, src_handle=m_iova, length=len(moe_dag))
        assert (cqe_mc["sct"], cqe_mc["sc"]) == STATUS_SUCCESS
        gm = int(cqe_mc["result"])
        cqe_me = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx, dst_handle=gm, param_addr=sai, length=len(s_args))
        assert (cqe_me["sct"], cqe_me["sc"]) == STATUS_SUCCESS
        got_m = np.frombuffer(_download(ctrl, ctx, h_mo, (h_dim + 2) * 4), dtype=np.float32).reshape(1, h_dim + 2)
        w_r, i_r = oracle_moe_route(logits, top_k=top_k, renorm=True, sigmoid_gate=True, router_bias=rbias, n_group=2, topk_group=1, route_scale=1.5)
        g_r = oracle_moe_grouped_gemm(x_m, wg, i_r, trans_b=True, input_per_topk=False)
        u_r = oracle_moe_grouped_gemm(x_m, wu, i_r, trans_b=True, input_per_topk=False)
        a_r = oracle_act(g_r, ACT_SWIGLU_GATED, up=u_r)
        d_r = oracle_moe_grouped_gemm(a_r, wd, i_r, trans_b=True, input_per_topk=True)
        c_r = oracle_moe_combine(d_r, w_r, shared_out=sh)
        assert check_conformance_tolerance(got_m, oracle_tensor_concat(c_r, ex, axis=-1), "reduction", "fp32", k_dim=h_dim)["passed"]
        cqe_md = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx, dst_handle=gm)
        assert (cqe_md["sct"], cqe_md["sc"]) == STATUS_SUCCESS

        t_in = _tensor_desc(1, DTYPE_FP32, (2, 2, 1, 8), 2, dyn_bind=True, dyn_dim_mask=0x3)
        t_out = _tensor_desc(2, DTYPE_FP32, (2, 2, 1, 8), 3, dyn_bind=True, dyn_dim_mask=0x3)
        rope_dag = _build_dag([t_in, t_out], [_graph_node(OP_ROPE, [1], [2], [2, 1, 8, _f32_bits(10000.0), 0, (8 << 16) | 0x4])])
        r_iova = dut.host_mem_alloc(len(rope_dag))
        dut.host_mem_write(r_iova, rope_dag)
        cqe_rc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx, src_handle=r_iova, length=len(rope_dag))
        assert (cqe_rc["sct"], cqe_rc["sc"]) == STATUS_SUCCESS
        g_rope = int(cqe_rc["result"])
        outputs_by_pos: list[np.ndarray] = []
        inp_r = rng.standard_normal((2, 2, 1, 8), dtype=np.float32)
        for batch_sz, seq_len, seq_pos in ((1, 1, 0), (1, 1, 7), (2, 2, 3)):
            sub = inp_r[:batch_sz, :seq_len]
            hi = _alloc_upload(ctrl, ctx, sub.tobytes())
            ho = _alloc_upload(ctrl, ctx, b"\x00" * inp_r.nbytes)
            args = _pack_exec_args(seq_pos, batch_sz, seq_len, [(1, hi, 0), (2, ho, 0)])
            aiova = dut.host_mem_alloc(len(args))
            dut.host_mem_write(aiova, args)
            cqe_e = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx, dst_handle=g_rope, param_addr=aiova, length=len(args))
            assert (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS
            got_r = np.frombuffer(_download(ctrl, ctx, ho, sub.nbytes), dtype=np.float32).reshape(sub.shape)
            ref_r = oracle_rope(sub, theta=10000.0, rotary_dim=8, pos_offset=seq_pos, neox_style=False)
            assert check_conformance_tolerance(got_r, ref_r, "elementwise", "fp32")["passed"]
            outputs_by_pos.append(got_r)
        assert not np.allclose(outputs_by_pos[0], outputs_by_pos[1])
        cqe_rd = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx, dst_handle=g_rope)
        assert (cqe_rd["sct"], cqe_rd["sc"]) == STATUS_SUCCESS
    finally:
        _close_dut(devd, dut)


def test_q7_cat13_14_15_16_reset_surprise_leaks_recovery_fuzz_mutants(built_binaries: None, tmp_path: Path) -> None:
    """Cats 13-16: NSSR/FLR/surprise removal (zero post-DL_Down IRQ), 1000-cycle leak stress, recovery, fuzz, 10 mutants.

    Note: driver/linux/uncp_accel.c enforces Q0.4 ordered teardown; physical PCIe TLP drain, IOMMU/ATS
    invalidation latency, DPC, and USB4 PHY surprise-removal safety remain Gates 4-5 hardware checks.
    """
    drv_src = (REPO_ROOT / "driver" / "linux" / "uncp_accel.c").read_text()
    rm_start = drv_src.index("static void uncp_pci_remove(")
    rm_end = drv_src.index("static const struct pci_device_id", rm_start)
    rm_body = drv_src[rm_start:rm_end]
    idx_dead = rm_body.index("atomic_set(&uk->dead, 1);")
    idx_unplug = rm_body.index("drm_dev_unplug(&uk->drm);", idx_dead)
    idx_bme = rm_body.index("pci_clear_master(pdev);", idx_unplug)
    idx_sync_irq = rm_body.index("synchronize_irq(pci_irq_vector(pdev, i));", idx_bme)
    idx_quiesce = rm_body.index("atomic_set(&uk->quiesced, 1);", idx_sync_irq)
    idx_free_irq = rm_body.index("free_irq(pci_irq_vector(pdev, i), uk);", idx_quiesce)
    idx_free_dma = rm_body.index("uncp_free_dma_resources(uk);", idx_free_irq)
    assert idx_dead < idx_unplug < idx_bme < idx_sync_irq < idx_quiesce < idx_free_irq < idx_free_dma
    assert "dma_free_coherent(" in drv_src

    devd, dut = _open_dut(tmp_path, "q7_cat13141516", shm_size=16 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=16)
        ctrl.create_io_pair(1, 16)
        gen0 = dut.read_bar0(BAR0_OFFSETS["DEV_GEN"], 4)
        ctx = _create_ctx(ctrl)
        h_old = _alloc_upload(ctrl, ctx, b"")

        dut.write_bar0(BAR0_OFFSETS["NSSR"], NSSR_TRIGGER, 4)
        assert (dut.read_bar0(BAR0_OFFSETS["CSTS"], 4) & CSTS_RDY) == 0
        gen1 = dut.read_bar0(BAR0_OFFSETS["DEV_GEN"], 4)
        assert gen1 == _next_gen(gen0)
        assert dut.active_resource_counts() == {"contexts": 0, "handles": 0, "allocated_bytes": 0}

        ctrl = _QueueControllerClient(dut, admin_depth=16)
        ctrl.create_io_pair(1, 16)
        ctx_r = _create_ctx(ctrl)
        cqe_stale = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_r, dst_handle=h_old)
        assert (cqe_stale["sct"], cqe_stale["sc"]) == STATUS_INVALID_HANDLE

        _ = _alloc_upload(ctrl, ctx_r, b"\xAA" * 64)
        sr_acq_slot = ctrl.cq_addrs[0] + ctrl.cq_heads[0] * 16
        dut.host_mem_write(sr_acq_slot, b"\x00" * 16)
        ctrl.submit_raw(0, _pack_sqe(opcode=OP_ADMIN_ASYNC_EVENT_REQ, cid=888), ring_db=True)
        _, irq_before_sr = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        dut._rpc(IPC_SURPRISE_REMOVE, 0, 0, 0)
        _, irq_after_sr = dut._rpc(IPC_IRQ_COUNT, 0, 0, 0)
        assert irq_after_sr["value"] == irq_before_sr["value"]
        assert dut.host_mem_read(sr_acq_slot, 16) == b"\x00" * 16
        csts_sr = dut.read_bar0(BAR0_OFFSETS["CSTS"], 4)
        assert (csts_sr & CSTS_SURPRISE_RST) != 0
        assert (csts_sr & CSTS_RDY) == 0
        gen2 = dut.read_bar0(BAR0_OFFSETS["DEV_GEN"], 4)
        assert gen2 == _next_gen(gen1)
        assert dut.active_resource_counts() == {"contexts": 0, "handles": 0, "allocated_bytes": 0}

        ctrl = _QueueControllerClient(dut, admin_depth=16)
        assert (dut.read_bar0(BAR0_OFFSETS["CSTS"], 4) & CSTS_SURPRISE_RST) == 0
        ctrl.create_io_pair(1, 32)
        ctx_rec = _create_ctx(ctrl)
        x = np.array([[1.0, -2.0, 0.5, 3.0]], dtype=np.float32)
        hx = _alloc_upload(ctrl, ctx_rec, x.tobytes())
        hy = _alloc_upload(ctrl, ctx_rec, b"\x00" * 16)
        dag = _build_dag(
            [_tensor_desc(1, DTYPE_FP32, (1, 4), 2, buf_handle=hx), _tensor_desc(2, DTYPE_FP32, (1, 4), 3, buf_handle=hy)],
            [_graph_node(OP_ACT, [1], [2], [4, ACT_SILU, 0])],
        )
        dag_iova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(dag_iova, dag)
        cqe_cmp = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_rec, src_handle=dag_iova, length=len(dag))
        assert (cqe_cmp["sct"], cqe_cmp["sc"]) == STATUS_SUCCESS
        g_rec = int(cqe_cmp["result"])
        args = _pack_exec_args(0, 1, 1, [])
        aiova = dut.host_mem_alloc(len(args))
        dut.host_mem_write(aiova, args)
        cqe_exec = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_rec, dst_handle=g_rec, param_addr=aiova, length=len(args))
        assert (cqe_exec["sct"], cqe_exec["sc"]) == STATUS_SUCCESS
        got = np.frombuffer(_download(ctrl, ctx_rec, hy, 16), dtype=np.float32).reshape(1, 4)
        assert check_conformance_tolerance(got, oracle_act(x, ACT_SILU, out_dtype="fp32"), "elementwise", "fp32")["passed"]
        cqe_gd_r = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_rec, dst_handle=g_rec)
        assert (cqe_gd_r["sct"], cqe_gd_r["sc"]) == STATUS_SUCCESS
        cqe_fx = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_rec, dst_handle=hx)
        assert (cqe_fx["sct"], cqe_fx["sc"]) == STATUS_SUCCESS
        cqe_fy = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_rec, dst_handle=hy)
        assert (cqe_fy["sct"], cqe_fy["sc"]) == STATUS_SUCCESS
        cqe_dr = ctrl.exec_cmd(0, opcode=OP_ADMIN_DESTROY_CTX, cdw10=ctx_rec)
        assert (cqe_dr["sct"], cqe_dr["sc"]) == STATUS_SUCCESS

        loop_dag_iova = dut.host_mem_alloc(512)
        loop_args_iova = dut.host_mem_alloc(256)
        dut.host_mem_write(loop_args_iova, args)
        for cyc in range(1000):
            if cyc > 0 and cyc % 250 == 0:
                assert dut.active_resource_counts() == {"contexts": 0, "handles": 0, "allocated_bytes": 0}
                dut.trigger_flr()
                dut.bump = 0
                ctrl = _QueueControllerClient(dut, admin_depth=16)
                ctrl.create_io_pair(1, 32)
                loop_dag_iova = dut.host_mem_alloc(512)
                loop_args_iova = dut.host_mem_alloc(256)
                dut.host_mem_write(loop_args_iova, args)
            c_id = _create_ctx(ctrl)
            cqe_a = ctrl.exec_cmd(1, opcode=OP_MEM_ALLOC, ctx_id=c_id, length=4096)
            assert (cqe_a["sct"], cqe_a["sc"]) == STATUS_SUCCESS
            hb = int(cqe_a["result"])
            loop_dag = _build_dag(
                [_tensor_desc(1, DTYPE_FP32, (1, 4), 2, buf_handle=hb), _tensor_desc(2, DTYPE_FP32, (1, 4), 3, buf_handle=hb, byte_offset=64)],
                [_graph_node(OP_ACT, [1], [2], [4, ACT_SILU, 0])],
            )
            dut.host_mem_write(loop_dag_iova, loop_dag)
            cqe_lc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=c_id, src_handle=loop_dag_iova, length=len(loop_dag))
            assert (cqe_lc["sct"], cqe_lc["sc"]) == STATUS_SUCCESS
            gh = int(cqe_lc["result"])
            cqe_le = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=c_id, dst_handle=gh, param_addr=loop_args_iova, length=len(args))
            assert (cqe_le["sct"], cqe_le["sc"]) == STATUS_SUCCESS
            cqe_ld = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=c_id, dst_handle=gh)
            assert (cqe_ld["sct"], cqe_ld["sc"]) == STATUS_SUCCESS
            if cyc % 10 != 0:
                cqe_f = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=c_id, dst_handle=hb)
                assert (cqe_f["sct"], cqe_f["sc"]) == STATUS_SUCCESS
            cqe_dc = ctrl.exec_cmd(0, opcode=OP_ADMIN_DESTROY_CTX, cdw10=c_id)
            assert (cqe_dc["sct"], cqe_dc["sc"]) == STATUS_SUCCESS
        assert dut.active_resource_counts() == {"contexts": 0, "handles": 0, "allocated_bytes": 0}

        run_descriptor_fuzz_conformance(dut, seed=2026, iterations=320)
    finally:
        _close_dut(devd, dut)

    mut_results = run_mutation_campaign()
    assert len(mut_results) == 10
    assert all(mut_results.values()), f"Escaped mutants: {mut_results}"
