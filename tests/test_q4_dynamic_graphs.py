"""Q4 dynamic graph execution, Paged KV-cache, CoW, hetero batching, and OP_FENCE tests."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from conformance.abi_spec import (
    DTYPE_FP32,
    DTYPE_UINT32,
    GRAPH_MAGIC,
    KV_TABLE_MAGIC,
    OP_ACT,
    OP_ELEMWISE,
    OP_FENCE,
    OP_GEMM,
    OP_GEMV,
    OP_GRAPH_COMPILE,
    OP_GRAPH_DESTROY,
    OP_GRAPH_EXEC,
    OP_MEM_COPY_D2D,
    OP_MEM_FILL,
    OP_MEM_FREE,
    OP_MOE_COMBINE,
    OP_MOE_GROUPED_GEMM,
    OP_MOE_ROUTE,
    OP_QUANT_CAST,
    OP_RMS_NORM,
    OP_ROPE,
    OP_SDPA,
    OP_SOFTMAX,
    OP_TENSOR_CONCAT,
    STATUS_CRC_MISMATCH,
    STATUS_GRAPH_INVALID,
    STATUS_HANDLE_BUSY,
    STATUS_SUCCESS,
    STATUS_UNSUPPORTED_OP,
    UNCP_BINDING_ENTRY_LAYOUT,
    UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT,
    UNCP_GRAPH_HDR_LAYOUT,
    UNCP_GRAPH_NODE_LAYOUT,
    UNCP_KV_PAGE_TABLE_HDR_LAYOUT,
    UNCP_KV_SEQ_DESC_LAYOUT,
    UNCP_SEQ_EXEC_DESC_LAYOUT,
    UNCP_SGL_DESC_LAYOUT,
    UNCP_TENSOR_DESC_LAYOUT,
)
from conformance.harness import _QueueControllerClient, _pack_sqe
from conformance.numerical_oracles import (
    ACT_SWIGLU_GATED,
    SUBOP_ADD,
    check_conformance_tolerance,
    oracle_act,
    oracle_elemwise,
    oracle_gemm,
    oracle_gemv,
    oracle_moe_combine,
    oracle_moe_grouped_gemm,
    oracle_moe_route,
    oracle_quant_cast,
    oracle_rms_norm,
    oracle_rope,
    oracle_sdpa,
    oracle_softmax,
    oracle_tensor_concat,
)
from tests.test_q2_vertical_slice import REPO_ROOT, _C11IpcDeviceClient, _spawn_devd


def _f32_bits(val: float) -> int:
    """Pack Python float into IEEE 754 binary32 uint32."""
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _crc32c(data: bytes) -> int:
    """Compute Castagnoli CRC32C matching UNCP v0.2 Section 7.1."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if (crc & 1) else (crc >> 1)
    return (~crc) & 0xFFFFFFFF


def _tensor_desc(
    tid: int,
    dtype: int,
    dims: tuple[int, ...],
    role: int,
    buf_handle: int = 0,
    byte_offset: int = 0,
    dyn_bind: bool = False,
    dyn_dim_mask: int = 0,
    elem_bytes: int = 4,
) -> bytes:
    """Pack a 64-byte uncp_tensor_desc with contiguous row-major strides."""
    rank = len(dims)
    p_dims = list(dims) + [0] * (4 - rank)
    strides = [0, 0, 0, 0]
    cur = elem_bytes
    total_elems = 1
    for d in range(rank - 1, -1, -1):
        strides[d] = cur
        cur *= dims[d]
        total_elems *= dims[d]
    flags = (1 if dyn_bind else 0) | ((dyn_dim_mask & 0xF) << 1)
    return UNCP_TENSOR_DESC_LAYOUT.packer.pack(
        tid,
        dtype,
        rank,
        role,
        flags,
        buf_handle,
        byte_offset,
        total_elems * elem_bytes,
        *p_dims,
        *strides,
    )


def _graph_node(
    opcode: int,
    inputs: list[int],
    outputs: list[int],
    op_params: list[int],
    flags: int = 0,
) -> bytes:
    """Pack a 56-byte uncp_graph_node."""
    ins = list(inputs) + [0] * (4 - len(inputs))
    outs = list(outputs) + [0] * (2 - len(outputs))
    ps = list(op_params) + [0] * (6 - len(op_params))
    return UNCP_GRAPH_NODE_LAYOUT.packer.pack(
        opcode, flags, len(inputs), len(outputs), 0, *ins, *outs, *ps
    )


def _build_dag(tensors: list[bytes], nodes: list[bytes], crc_valid: bool = True, corrupt_crc: bool = False) -> bytes:
    """Serialize [uncp_graph_hdr | tensors | nodes] with optional CRC32C."""
    body = b"".join(tensors) + b"".join(nodes)
    total_bytes = 32 + len(body)
    crc = 0xDEADBEEF if corrupt_crc else (_crc32c(body) if crc_valid else 0)
    flags = 1 if (crc_valid or corrupt_crc) else 0
    hdr = UNCP_GRAPH_HDR_LAYOUT.packer.pack(
        GRAPH_MAGIC, 0x0002, flags, len(tensors), len(nodes), total_bytes, crc, 0
    )
    return hdr + body


def _pack_exec_args(
    seq_pos: int,
    batch_size: int,
    seq_len: int,
    bindings: list[tuple[int, int, int]],
    kv_table_handle: int = 0,
    kv_table_bytes: int = 0,
    seq_descs: list[tuple[int, int, int, int]] | None = None,
) -> bytes:
    """Serialize OP_GRAPH_EXEC runtime argument table."""
    flags = 1 if seq_descs is not None else 0
    hdr = UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT.packer.pack(
        seq_pos, batch_size, seq_len, len(bindings), kv_table_handle, kv_table_bytes, flags
    )
    b_bytes = b"".join(UNCP_BINDING_ENTRY_LAYOUT.packer.pack(tid, 0, h, off) for tid, h, off in bindings)
    s_bytes = b""
    if seq_descs is not None:
        s_bytes = b"".join(UNCP_SEQ_EXEC_DESC_LAYOUT.packer.pack(*sd) for sd in seq_descs)
    return hdr + b_bytes + s_bytes


def _pack_kv_table(
    block_tokens: int,
    max_blocks_per_seq: int,
    k_pool: int,
    v_pool: int,
    seqs: list[tuple[int, list[int], int]],
) -> bytes:
    """Serialize Paged KV-cache page table."""
    hdr = UNCP_KV_PAGE_TABLE_HDR_LAYOUT.packer.pack(
        KV_TABLE_MAGIC, 0x0002, block_tokens, len(seqs), max_blocks_per_seq, k_pool, v_pool
    )
    seq_descs = bytearray()
    phys_ids = bytearray()
    offset = 0
    for kv_len, blk_list, sflags in seqs:
        seq_descs.extend(UNCP_KV_SEQ_DESC_LAYOUT.packer.pack(kv_len, len(blk_list), offset, sflags))
        for pid in blk_list:
            phys_ids.extend(struct.pack("<I", pid))
        offset += len(blk_list)
    return hdr + bytes(seq_descs) + bytes(phys_ids)


def _setup(tmp_path: Path, name: str) -> tuple[subprocess.Popen[str], _C11IpcDeviceClient, _QueueControllerClient, int]:
    """Start C11 uncp-devd and return (proc, dut, ctrl, ctx_id)."""
    subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock = tmp_path / f"{name}.sock"
    devd = _spawn_devd(sock)
    dut = _C11IpcDeviceClient(sock, shm_size=8 * 1024 * 1024)
    ctrl = _QueueControllerClient(dut, admin_depth=64)
    ctrl.create_io_pair(1, 64)
    cqe = ctrl.exec_cmd(0, opcode=0x05)
    assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return devd, dut, ctrl, int(cqe["result"])


def _alloc_h2d(ctrl: _QueueControllerClient, ctx_id: int, data: bytes, min_bytes: int = 4096) -> int:
    """Allocate device buffer and upload bytes via OP_DMA_H2D."""
    cqe_a = ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=max(len(data), min_bytes))
    assert (cqe_a["sct"], cqe_a["sc"]) == STATUS_SUCCESS
    h = int(cqe_a["result"])
    if data:
        iova = ctrl.dut.host_mem_alloc(len(data))
        ctrl.dut.host_mem_write(iova, data)
        cqe_d = ctrl.exec_cmd(1, opcode=0x12, ctx_id=ctx_id, dst_handle=h, src_handle=iova, length=len(data))
        assert (cqe_d["sct"], cqe_d["sc"]) == STATUS_SUCCESS
    return h


def _d2h(ctrl: _QueueControllerClient, ctx_id: int, handle: int, nbytes: int) -> bytes:
    """Download nbytes from device buffer via OP_DMA_D2H."""
    iova = ctrl.dut.host_mem_alloc(nbytes)
    cqe = ctrl.exec_cmd(1, opcode=0x13, ctx_id=ctx_id, dst_handle=iova, src_handle=handle, length=nbytes)
    assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return ctrl.dut.host_mem_read(iova, nbytes)


def test_q4_1_multistep_transformer_decode_zero_recompilation(tmp_path: Path) -> None:
    """Compile a transformer block once and run 5 decode steps across KV page boundaries."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "q4_decode")
    try:
        rng = np.random.default_rng(42)
        d_model, n_q, n_kv, d_head, block_toks = 8, 2, 1, 4, 2
        rms_w = rng.uniform(0.7, 1.3, size=d_model).astype(np.float32)
        wq = rng.normal(0.0, 0.3, size=(n_q * d_head, d_model)).astype(np.float32)
        wk = rng.normal(0.0, 0.3, size=(n_kv * d_head, d_model)).astype(np.float32)
        wv = rng.normal(0.0, 0.3, size=(n_kv * d_head, d_model)).astype(np.float32)
        wo = rng.normal(0.0, 0.3, size=(d_model, n_q * d_head)).astype(np.float32)

        hw_rms = _alloc_h2d(ctrl, ctx_id, rms_w.tobytes())
        hw_q = _alloc_h2d(ctrl, ctx_id, wq.tobytes())
        hw_k = _alloc_h2d(ctrl, ctx_id, wk.tobytes())
        hw_v = _alloc_h2d(ctrl, ctx_id, wv.tobytes())
        hw_o = _alloc_h2d(ctrl, ctx_id, wo.tobytes())

        hx = _alloc_h2d(ctrl, ctx_id, b"")
        hy = _alloc_h2d(ctrl, ctx_id, b"")
        hs0 = _alloc_h2d(ctrl, ctx_id, b"")
        hs1 = _alloc_h2d(ctrl, ctx_id, b"")
        hs2 = _alloc_h2d(ctrl, ctx_id, b"")
        hs3 = _alloc_h2d(ctrl, ctx_id, b"")
        hs4 = _alloc_h2d(ctrl, ctx_id, b"")
        hs5 = _alloc_h2d(ctrl, ctx_id, b"")

        hk_pool = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=4096)
        hv_pool = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=4096)
        hkvt = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=4096)

        tensors = [
            _tensor_desc(1, DTYPE_FP32, (1, d_model), 2, dyn_bind=True, dyn_dim_mask=0x1),
            _tensor_desc(2, DTYPE_FP32, (d_model,), 0, buf_handle=hw_rms),
            _tensor_desc(3, DTYPE_FP32, (1, d_model), 5, buf_handle=hs0, dyn_dim_mask=0x1),
            _tensor_desc(4, DTYPE_FP32, (n_q * d_head, d_model), 0, buf_handle=hw_q),
            _tensor_desc(5, DTYPE_FP32, (n_kv * d_head, d_model), 0, buf_handle=hw_k),
            _tensor_desc(6, DTYPE_FP32, (n_kv * d_head, d_model), 0, buf_handle=hw_v),
            _tensor_desc(7, DTYPE_FP32, (1, 1, n_q, d_head), 5, buf_handle=hs1, dyn_dim_mask=0x3),
            _tensor_desc(8, DTYPE_FP32, (1, 1, n_kv, d_head), 5, buf_handle=hs2, dyn_dim_mask=0x3),
            _tensor_desc(9, DTYPE_FP32, (1, 1, n_kv, d_head), 5, buf_handle=hs3, dyn_dim_mask=0x3),
            _tensor_desc(10, DTYPE_FP32, (1, 1, n_q, d_head), 5, buf_handle=hs4, dyn_dim_mask=0x3),
            _tensor_desc(11, DTYPE_FP32, (d_model, n_q * d_head), 0, buf_handle=hw_o),
            _tensor_desc(12, DTYPE_FP32, (1, d_model), 5, buf_handle=hs5, dyn_dim_mask=0x1),
            _tensor_desc(13, DTYPE_FP32, (1, d_model), 3, dyn_bind=True, dyn_dim_mask=0x1),
        ]
        nodes = [
            _graph_node(OP_RMS_NORM, [1, 2], [3], [1, d_model, _f32_bits(1e-5), 0, 0]),
            _graph_node(OP_GEMV, [3, 4], [7], [1, n_q * d_head, d_model, 0, _f32_bits(1.0), 0x2]),
            _graph_node(OP_GEMV, [3, 5], [8], [1, n_kv * d_head, d_model, 0, _f32_bits(1.0), 0x2]),
            _graph_node(OP_GEMV, [3, 6], [9], [1, n_kv * d_head, d_model, 0, _f32_bits(1.0), 0x2]),
            _graph_node(OP_ROPE, [7], [7], [1, n_q, d_head, _f32_bits(10000.0), 0, 0x4]),
            _graph_node(OP_ROPE, [8], [8], [1, n_kv, d_head, _f32_bits(10000.0), 0, 0x4]),
            _graph_node(OP_SDPA, [7, 8, 9], [10], [n_q, n_kv, d_head, 0, 1, 0x3]),
            _graph_node(OP_GEMV, [10, 11], [12], [1, d_model, n_q * d_head, 0, _f32_bits(1.0), 0x2]),
            _graph_node(OP_ELEMWISE, [12, 1], [13], [d_model, SUBOP_ADD, 0, 0]),
        ]
        dag = _build_dag(tensors, nodes)
        dag_iova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(dag_iova, dag)
        cqe_comp = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=len(dag))
        assert (cqe_comp["sct"], cqe_comp["sc"]) == STATUS_SUCCESS
        gh = int(cqe_comp["result"])

        k_hist: list[np.ndarray] = []
        v_hist: list[np.ndarray] = []
        for step in range(5):
            x_tok = rng.normal(0.0, 1.0, size=(1, d_model)).astype(np.float32)
            x_iova = dut.host_mem_alloc(x_tok.nbytes)
            dut.host_mem_write(x_iova, x_tok.tobytes())
            cqe_up = ctrl.exec_cmd(1, opcode=0x12, ctx_id=ctx_id, dst_handle=hx, src_handle=x_iova, length=x_tok.nbytes)
            assert (cqe_up["sct"], cqe_up["sc"]) == STATUS_SUCCESS

            blks = list(range((step // block_toks) + 1))
            kvt_bytes = _pack_kv_table(block_toks, 8, hk_pool, hv_pool, [(step + 1, blks, 1)])
            kvt_iova = dut.host_mem_alloc(len(kvt_bytes))
            dut.host_mem_write(kvt_iova, kvt_bytes)
            cqe_kvt = ctrl.exec_cmd(1, opcode=0x12, ctx_id=ctx_id, dst_handle=hkvt, src_handle=kvt_iova, length=len(kvt_bytes))
            assert (cqe_kvt["sct"], cqe_kvt["sc"]) == STATUS_SUCCESS

            args = _pack_exec_args(step, 1, 1, [(1, hx, 0), (13, hy, 0)], hkvt, len(kvt_bytes))
            args_iova = dut.host_mem_alloc(len(args))
            dut.host_mem_write(args_iova, args)
            cqe_ex = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=args_iova, length=len(args))
            assert (cqe_ex["sct"], cqe_ex["sc"]) == STATUS_SUCCESS, f"Step {step} failed: {cqe_ex}"

            actual = np.frombuffer(_d2h(ctrl, ctx_id, hy, x_tok.nbytes), dtype=np.float32).reshape((1, d_model))

            xn = oracle_rms_norm(x_tok, rms_w, eps=1e-5)
            q_r = oracle_rope(oracle_gemv(xn, wq, trans_b=True).reshape((1, 1, n_q, d_head)), pos_offset=step)
            k_r = oracle_rope(oracle_gemv(xn, wk, trans_b=True).reshape((1, 1, n_kv, d_head)), pos_offset=step)
            v_r = oracle_gemv(xn, wv, trans_b=True).reshape((1, 1, n_kv, d_head))
            k_hist.append(k_r)
            v_hist.append(v_r)
            sdpa_ref = oracle_sdpa(
                q_r, np.concatenate(k_hist, axis=1), np.concatenate(v_hist, axis=1), causal=True, seq_pos=step
            ).reshape((1, n_q * d_head))
            out_ref = oracle_elemwise(oracle_gemv(sdpa_ref, wo, trans_b=True), x_tok, SUBOP_ADD)
            assert check_conformance_tolerance(actual, out_ref, op_class="reduction", out_dtype="fp32", k_dim=d_model)["passed"]
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)


def test_q4_2_heterogeneous_batching_and_mla_paged_kv(tmp_path: Path) -> None:
    """Verify EXEC_FLAG_HETERO_BATCH=1 with RoPE + MLA asymmetric Paged KV on unified pool."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "q4_hetero")
    try:
        rng = np.random.default_rng(77)
        b_sz, q_max, n_q, n_kv, qk_d, v_d, blk_tok = 2, 1, 2, 1, 6, 4, 2
        q_in = rng.normal(0.0, 0.5, size=(b_sz, q_max, n_q, qk_d)).astype(np.float32)
        k_new = rng.normal(0.0, 0.5, size=(b_sz, q_max, n_kv, qk_d)).astype(np.float32)
        v_new = rng.normal(0.0, 0.5, size=(b_sz, q_max, n_kv, v_d)).astype(np.float32)

        k_past_0 = rng.normal(0.0, 0.5, size=(1, 1, n_kv, qk_d)).astype(np.float32)
        v_past_0 = rng.normal(0.0, 0.5, size=(1, 1, n_kv, v_d)).astype(np.float32)
        k_past_1 = rng.normal(0.0, 0.5, size=(1, 3, n_kv, qk_d)).astype(np.float32)
        v_past_1 = rng.normal(0.0, 0.5, size=(1, 3, n_kv, v_d)).astype(np.float32)

        k_blk_bytes = n_kv * blk_tok * qk_d * 4
        v_blk_bytes = n_kv * blk_tok * v_d * 4
        unified_stride = k_blk_bytes + v_blk_bytes
        pool_buf = bytearray(4 * unified_stride)

        def _put_tok(pid: int, off_in_blk: int, k_vec: np.ndarray, v_vec: np.ndarray) -> None:
            base = pid * unified_stride
            for hk in range(n_kv):
                ks = base + (hk * blk_tok + off_in_blk) * qk_d * 4
                vs = base + k_blk_bytes + (hk * blk_tok + off_in_blk) * v_d * 4
                pool_buf[ks : ks + qk_d * 4] = k_vec[hk].tobytes()
                pool_buf[vs : vs + v_d * 4] = v_vec[hk].tobytes()

        _put_tok(0, 0, k_past_0[0, 0], v_past_0[0, 0])
        _put_tok(1, 0, k_past_1[0, 0], v_past_1[0, 0])
        _put_tok(1, 1, k_past_1[0, 1], v_past_1[0, 1])
        _put_tok(2, 0, k_past_1[0, 2], v_past_1[0, 2])

        hq = _alloc_h2d(ctrl, ctx_id, q_in.tobytes())
        hkn = _alloc_h2d(ctrl, ctx_id, k_new.tobytes())
        hvn = _alloc_h2d(ctrl, ctx_id, v_new.tobytes())
        ho = _alloc_h2d(ctrl, ctx_id, b"")
        hpool = _alloc_h2d(ctrl, ctx_id, bytes(pool_buf))
        kvt_bytes = _pack_kv_table(blk_tok, 4, hpool, hpool, [(2, [0], 1), (4, [1, 2], 1)])
        hkvt = _alloc_h2d(ctrl, ctx_id, kvt_bytes)

        tensors = [
            _tensor_desc(1, DTYPE_FP32, (b_sz, q_max, n_q, qk_d), 2, buf_handle=hq, dyn_dim_mask=0x3),
            _tensor_desc(2, DTYPE_FP32, (b_sz, q_max, n_kv, qk_d), 2, buf_handle=hkn, dyn_dim_mask=0x3),
            _tensor_desc(3, DTYPE_FP32, (b_sz, q_max, n_kv, v_d), 2, buf_handle=hvn, dyn_dim_mask=0x3),
            _tensor_desc(4, DTYPE_FP32, (b_sz, q_max, n_q, v_d), 3, buf_handle=ho, dyn_dim_mask=0x3),
        ]
        nodes = [
            _graph_node(OP_ROPE, [1], [1], [q_max, n_q, qk_d, _f32_bits(10000.0), 0, 0x4]),
            _graph_node(OP_SDPA, [1, 2, 3], [4], [n_q, n_kv, qk_d | (v_d << 16), 0, 4, 0x3]),
        ]
        dag = _build_dag(tensors, nodes)
        dag_iova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(dag_iova, dag)
        cqe_c = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=len(dag))
        assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
        gh = int(cqe_c["result"])

        args = _pack_exec_args(0, b_sz, q_max, [], hkvt, len(kvt_bytes), seq_descs=[(1, 1, 2, 0), (3, 1, 4, 0)])
        args_iova = dut.host_mem_alloc(len(args))
        dut.host_mem_write(args_iova, args)
        cqe_e = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=args_iova, length=len(args))
        assert (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS
        out_act = np.frombuffer(_d2h(ctrl, ctx_id, ho, b_sz * q_max * n_q * v_d * 4), dtype=np.float32).reshape((b_sz, q_max, n_q, v_d))

        q0_r = oracle_rope(q_in[0:1], pos_offset=1)
        q1_r = oracle_rope(q_in[1:2], pos_offset=3)
        ref0 = oracle_sdpa(q0_r, np.concatenate([k_past_0, k_new[0:1]], axis=1), np.concatenate([v_past_0, v_new[0:1]], axis=1), causal=True, seq_pos=1)
        ref1 = oracle_sdpa(q1_r, np.concatenate([k_past_1, k_new[1:2]], axis=1), np.concatenate([v_past_1, v_new[1:2]], axis=1), causal=True, seq_pos=3)
        assert check_conformance_tolerance(out_act[0:1], ref0, op_class="reduction", out_dtype="fp32", k_dim=2)["passed"]
        assert check_conformance_tolerance(out_act[1:2], ref1, op_class="reduction", out_dtype="fp32", k_dim=4)["passed"]
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)


def test_q4_3_shared_kv_prefix_copy_on_write_and_collision_guard(tmp_path: Path) -> None:
    """Reject intra-batch KV tail collision, then perform CoW duplication and verify isolation."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "q4_cow")
    try:
        rng = np.random.default_rng(11)
        b_sz, n_q, n_kv, d_head, blk_tok = 2, 1, 1, 4, 2
        blk_bytes = n_kv * blk_tok * d_head * 4
        k_pfx = rng.normal(0.0, 0.5, size=(1, 1, n_kv, d_head)).astype(np.float32)
        v_pfx = rng.normal(0.0, 0.5, size=(1, 1, n_kv, d_head)).astype(np.float32)

        k_init = bytearray(3 * blk_bytes)
        v_init = bytearray(3 * blk_bytes)
        k_init[0 : d_head * 4] = k_pfx.tobytes()
        v_init[0 : d_head * 4] = v_pfx.tobytes()
        hk_pool = _alloc_h2d(ctrl, ctx_id, bytes(k_init))
        hv_pool = _alloc_h2d(ctrl, ctx_id, bytes(v_init))

        q_in = rng.normal(0.0, 0.5, size=(b_sz, 1, n_q, d_head)).astype(np.float32)
        k_new = rng.normal(0.0, 0.5, size=(b_sz, 1, n_kv, d_head)).astype(np.float32)
        v_new = rng.normal(0.0, 0.5, size=(b_sz, 1, n_kv, d_head)).astype(np.float32)
        hq = _alloc_h2d(ctrl, ctx_id, q_in.tobytes())
        hkn = _alloc_h2d(ctrl, ctx_id, k_new.tobytes())
        hvn = _alloc_h2d(ctrl, ctx_id, v_new.tobytes())
        ho = _alloc_h2d(ctrl, ctx_id, b"")

        tensors = [
            _tensor_desc(1, DTYPE_FP32, (b_sz, 1, n_q, d_head), 2, buf_handle=hq, dyn_dim_mask=0x3),
            _tensor_desc(2, DTYPE_FP32, (b_sz, 1, n_kv, d_head), 2, buf_handle=hkn, dyn_dim_mask=0x3),
            _tensor_desc(3, DTYPE_FP32, (b_sz, 1, n_kv, d_head), 2, buf_handle=hvn, dyn_dim_mask=0x3),
            _tensor_desc(4, DTYPE_FP32, (b_sz, 1, n_q, d_head), 3, buf_handle=ho, dyn_dim_mask=0x3),
        ]
        nodes = [_graph_node(OP_SDPA, [1, 2, 3], [4], [n_q, n_kv, d_head, 0, 2, 0x3])]
        dag = _build_dag(tensors, nodes)
        dag_iova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(dag_iova, dag)
        cqe_c = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=len(dag))
        assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
        gh = int(cqe_c["result"])

        kvt_bad = _pack_kv_table(blk_tok, 2, hk_pool, hv_pool, [(2, [0], 1), (2, [0], 1)])
        hkvt = _alloc_h2d(ctrl, ctx_id, kvt_bad)
        args = _pack_exec_args(1, b_sz, 1, [], hkvt, len(kvt_bad))
        args_iova = dut.host_mem_alloc(len(args))
        dut.host_mem_write(args_iova, args)
        cqe_col = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=args_iova, length=len(args))
        assert (cqe_col["sct"], cqe_col["sc"]) == STATUS_GRAPH_INVALID

        cqe_cpk = ctrl.exec_cmd(1, opcode=OP_MEM_COPY_D2D, ctx_id=ctx_id, dst_handle=hk_pool, src_handle=hk_pool, length=blk_bytes, cdw10=blk_bytes, cdw12=0)
        cqe_cpv = ctrl.exec_cmd(1, opcode=OP_MEM_COPY_D2D, ctx_id=ctx_id, dst_handle=hv_pool, src_handle=hv_pool, length=blk_bytes, cdw10=blk_bytes, cdw12=0)
        assert (cqe_cpk["sct"], cqe_cpk["sc"]) == STATUS_SUCCESS
        assert (cqe_cpv["sct"], cqe_cpv["sc"]) == STATUS_SUCCESS

        kvt_cow = _pack_kv_table(blk_tok, 2, hk_pool, hv_pool, [(2, [0], 1), (2, [1], 1)])
        kvt_iova = dut.host_mem_alloc(len(kvt_cow))
        dut.host_mem_write(kvt_iova, kvt_cow)
        ctrl.exec_cmd(1, opcode=0x12, ctx_id=ctx_id, dst_handle=hkvt, src_handle=kvt_iova, length=len(kvt_cow))

        cqe_ok = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=args_iova, length=len(args))
        assert (cqe_ok["sct"], cqe_ok["sc"]) == STATUS_SUCCESS
        out_act = np.frombuffer(_d2h(ctrl, ctx_id, ho, b_sz * d_head * 4), dtype=np.float32).reshape((b_sz, 1, n_q, d_head))

        ref0 = oracle_sdpa(q_in[0:1], np.concatenate([k_pfx, k_new[0:1]], axis=1), np.concatenate([v_pfx, v_new[0:1]], axis=1), causal=True, seq_pos=1)
        ref1 = oracle_sdpa(q_in[1:2], np.concatenate([k_pfx, k_new[1:2]], axis=1), np.concatenate([v_pfx, v_new[1:2]], axis=1), causal=True, seq_pos=1)
        assert check_conformance_tolerance(out_act[0:1], ref0, op_class="reduction", out_dtype="fp32", k_dim=2)["passed"]
        assert check_conformance_tolerance(out_act[1:2], ref1, op_class="reduction", out_dtype="fp32", k_dim=2)["passed"]
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)


def test_q4_4_cross_sq_op_fence_and_handle_refcounting(tmp_path: Path) -> None:
    """Verify cross-SQ OP_FENCE WAIT/SIGNAL resumption and STATUS_HANDLE_BUSY refcounting."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "q4_fence")
    try:
        ctrl.create_io_pair(2, 16)
        hbuf = _alloc_h2d(ctrl, ctx_id, b"\x00" * 16)
        out_iova = dut.host_mem_alloc(16)

        ctrl.submit_raw(2, _pack_sqe(opcode=OP_FENCE, cid=201, ctx_id=ctx_id, cdw10=0x00000000, cdw11=1, cdw12=0), ring_db=True)
        assert ctrl.poll_one(2, consume=False) is None

        ctrl.submit_raw(2, _pack_sqe(opcode=0x13, cid=202, ctx_id=ctx_id, dst_handle=out_iova, src_handle=hbuf, length=16), ring_db=True)
        assert ctrl.poll_one(2, consume=False) is None

        cqe_fill = ctrl.exec_cmd(1, opcode=OP_MEM_FILL, ctx_id=ctx_id, dst_handle=hbuf, length=16, cdw10=0xCAFEBABE)
        assert (cqe_fill["sct"], cqe_fill["sc"]) == STATUS_SUCCESS

        cqe_sig = ctrl.exec_cmd(1, opcode=OP_FENCE, ctx_id=ctx_id, cdw10=(1 << 16) | 0, cdw11=1, cdw12=0)
        assert (cqe_sig["sct"], cqe_sig["sc"]) == STATUS_SUCCESS

        cqe_w = ctrl.poll_one(2, consume=True)
        cqe_d = ctrl.poll_one(2, consume=True)
        assert cqe_w is not None and cqe_w["cid"] == 201 and (cqe_w["sct"], cqe_w["sc"]) == STATUS_SUCCESS
        assert cqe_d is not None and cqe_d["cid"] == 202 and (cqe_d["sct"], cqe_d["sc"]) == STATUS_SUCCESS
        assert dut.host_mem_read(out_iova, 16) == struct.pack("<I", 0xCAFEBABE) * 4

        hy = _alloc_h2d(ctrl, ctx_id, b"")
        tensors = [
            _tensor_desc(1, DTYPE_FP32, (1, 4), 2, buf_handle=hbuf),
            _tensor_desc(2, DTYPE_FP32, (1, 4), 3, buf_handle=hy),
        ]
        nodes = [_graph_node(OP_ELEMWISE, [1], [2], [4, 3, 0, _f32_bits(2.0)])]
        dag = _build_dag(tensors, nodes)
        dag_iova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(dag_iova, dag)
        cqe_c = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=len(dag))
        assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
        gh = int(cqe_c["result"])

        cqe_busy = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=hbuf)
        assert (cqe_busy["sct"], cqe_busy["sc"]) == STATUS_HANDLE_BUSY

        cqe_gd = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh)
        assert (cqe_gd["sct"], cqe_gd["sc"]) == STATUS_SUCCESS

        cqe_free = ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=hbuf)
        assert (cqe_free["sct"], cqe_free["sc"]) == STATUS_SUCCESS
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)


def test_q4_5_live_c11_moe_and_concat_graph_execution_and_negatives(tmp_path: Path) -> None:
    """Execute live MoE+Concat DAG on C11 uncp-devd and verify negative compile/exec rejections."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "q4_moe")
    try:
        rng = np.random.default_rng(314)
        m_tok, n_exp, top_k, h_dim, ffn_d = 2, 4, 2, 4, 4
        logits = rng.normal(0.0, 1.0, size=(m_tok, n_exp)).astype(np.float32)
        bias = rng.uniform(-0.4, 0.4, size=n_exp).astype(np.float32)
        x_in = rng.normal(0.0, 0.5, size=(m_tok, h_dim)).astype(np.float32)
        w_gate = rng.normal(0.0, 0.5, size=(n_exp, ffn_d, h_dim)).astype(np.float32)
        w_up = rng.normal(0.0, 0.5, size=(n_exp, ffn_d, h_dim)).astype(np.float32)
        w_down = rng.normal(0.0, 0.5, size=(n_exp, h_dim, ffn_d)).astype(np.float32)
        shared = rng.normal(0.0, 0.5, size=(m_tok, h_dim)).astype(np.float32)
        extra = rng.normal(0.0, 0.5, size=(m_tok, 2)).astype(np.float32)

        h_log = _alloc_h2d(ctrl, ctx_id, logits.tobytes())
        h_bias = _alloc_h2d(ctrl, ctx_id, bias.tobytes())
        h_x = _alloc_h2d(ctrl, ctx_id, x_in.tobytes())
        h_wg = _alloc_h2d(ctrl, ctx_id, w_gate.tobytes())
        h_wu = _alloc_h2d(ctrl, ctx_id, w_up.tobytes())
        h_wd = _alloc_h2d(ctrl, ctx_id, w_down.tobytes())
        h_sh = _alloc_h2d(ctrl, ctx_id, shared.tobytes())
        h_ex = _alloc_h2d(ctrl, ctx_id, extra.tobytes())

        h_tw = _alloc_h2d(ctrl, ctx_id, b"")
        h_ti = _alloc_h2d(ctrl, ctx_id, b"")
        h_g = _alloc_h2d(ctrl, ctx_id, b"")
        h_u = _alloc_h2d(ctrl, ctx_id, b"")
        h_a = _alloc_h2d(ctrl, ctx_id, b"")
        h_d = _alloc_h2d(ctrl, ctx_id, b"")
        h_c = _alloc_h2d(ctrl, ctx_id, b"")
        h_out = _alloc_h2d(ctrl, ctx_id, b"")

        tensors = [
            _tensor_desc(1, DTYPE_FP32, (m_tok, n_exp), 2, buf_handle=h_log),
            _tensor_desc(2, DTYPE_FP32, (n_exp,), 0, buf_handle=h_bias),
            _tensor_desc(3, DTYPE_FP32, (m_tok, top_k), 5, buf_handle=h_tw),
            _tensor_desc(4, DTYPE_UINT32, (m_tok, top_k), 5, buf_handle=h_ti),
            _tensor_desc(5, DTYPE_FP32, (m_tok, h_dim), 2, buf_handle=h_x),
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
            _tensor_desc(16, DTYPE_FP32, (m_tok, h_dim + 2), 3, buf_handle=h_out),
        ]
        nodes = [
            _graph_node(OP_MOE_ROUTE, [1, 2], [3, 4], [m_tok, n_exp, top_k | (2 << 16) | (1 << 24), 0x7, _f32_bits(1e-6), _f32_bits(1.5)]),
            _graph_node(OP_MOE_GROUPED_GEMM, [5, 6, 4], [9], [m_tok, ffn_d, h_dim, 0, (n_exp << 16) | top_k, 0x2]),
            _graph_node(OP_MOE_GROUPED_GEMM, [5, 7, 4], [10], [m_tok, ffn_d, h_dim, 0, (n_exp << 16) | top_k, 0x2]),
            _graph_node(OP_ACT, [9, 10], [11], [m_tok * top_k * ffn_d, ACT_SWIGLU_GATED, 0]),
            _graph_node(OP_MOE_GROUPED_GEMM, [11, 8, 4], [12], [m_tok, h_dim, ffn_d, 0, (n_exp << 16) | top_k, 0x22]),
            _graph_node(OP_MOE_COMBINE, [12, 3, 13], [14], [m_tok, top_k, h_dim, 0, 0x1]),
            _graph_node(OP_TENSOR_CONCAT, [14, 15], [16], [m_tok, h_dim, 2, 1, 1, 0]),
        ]
        dag = _build_dag(tensors, nodes)
        dag_iova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(dag_iova, dag)
        cqe_c = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=len(dag))
        assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
        gh = int(cqe_c["result"])

        args = _pack_exec_args(0, 1, 1, [])
        args_iova = dut.host_mem_alloc(len(args))
        dut.host_mem_write(args_iova, args)
        cqe_e = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=args_iova, length=len(args))
        assert (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS

        actual = np.frombuffer(_d2h(ctrl, ctx_id, h_out, m_tok * (h_dim + 2) * 4), dtype=np.float32).reshape((m_tok, h_dim + 2))
        w_ref, idx_ref = oracle_moe_route(logits, top_k=top_k, renorm=True, sigmoid_gate=True, router_bias=bias, n_group=2, topk_group=1, route_scale=1.5)
        g_ref = oracle_moe_grouped_gemm(x_in, w_gate, idx_ref, trans_b=True, input_per_topk=False)
        u_ref = oracle_moe_grouped_gemm(x_in, w_up, idx_ref, trans_b=True, input_per_topk=False)
        a_ref = oracle_act(g_ref, ACT_SWIGLU_GATED, up=u_ref)
        d_ref = oracle_moe_grouped_gemm(a_ref, w_down, idx_ref, trans_b=True, input_per_topk=True)
        c_ref = oracle_moe_combine(d_ref, w_ref, shared_out=shared)
        out_ref = oracle_tensor_concat(c_ref, extra, axis=-1)
        assert check_conformance_tolerance(actual, out_ref, op_class="reduction", out_dtype="fp32", k_dim=h_dim)["passed"]

        bad_crc = _build_dag([_tensor_desc(1, DTYPE_FP32, (1, 4), 2, buf_handle=h_x), _tensor_desc(2, DTYPE_FP32, (1, 4), 3, buf_handle=h_c)], [_graph_node(OP_ELEMWISE, [1], [2], [4, 3, 0, _f32_bits(1.0)])], corrupt_crc=True)
        biova = dut.host_mem_alloc(len(bad_crc))
        dut.host_mem_write(biova, bad_crc)
        cqe_bc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=biova, length=len(bad_crc))
        assert (cqe_bc["sct"], cqe_bc["sc"]) == STATUS_CRC_MISMATCH

        unsup = _build_dag([_tensor_desc(1, DTYPE_FP32, (1, 4), 2, buf_handle=h_x), _tensor_desc(2, DTYPE_FP32, (1, 4), 3, buf_handle=h_c)], [_graph_node(OP_ELEMWISE, [1], [2], [4, 3, 0, _f32_bits(1.0)]), _graph_node(0x7F, [2], [2], [0])])
        dut.host_mem_write(biova, unsup)
        cqe_un = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=biova, length=len(unsup))
        assert (cqe_un["sct"], cqe_un["sc"]) == STATUS_UNSUPPORTED_OP
        assert cqe_un["result"] == 1
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)


def _strided_tensor_desc(
    tid: int,
    dtype: int,
    dims: tuple[int, ...],
    strides: tuple[int, ...],
    role: int,
    byte_size: int,
    buf_handle: int = 0,
    byte_offset: int = 0,
    dyn_bind: bool = False,
    dyn_dim_mask: int = 0,
) -> bytes:
    """Pack a 64-byte uncp_tensor_desc with explicit byte strides."""
    rank = len(dims)
    p_dims = list(dims) + [0] * (4 - rank)
    p_strides = list(strides) + [0] * (4 - rank)
    flags = (1 if dyn_bind else 0) | ((dyn_dim_mask & 0xF) << 1)
    return UNCP_TENSOR_DESC_LAYOUT.packer.pack(
        tid, dtype, rank, role, flags, buf_handle, byte_offset, byte_size, *p_dims, *p_strides
    )


def test_q4_6_strided_mixed_kv_causal_and_rework_guards(tmp_path: Path) -> None:
    """Verify strided graph ops, mixed-dtype paged KV, non-paged causal cutoff, 4D mask, WEIGHT in-place, and exact lengths."""
    subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "q4_rework1.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=8 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        ctrl.create_io_pair(1, 32)
        ctx_id = int(ctrl.exec_cmd(0, opcode=0x05)["result"])

        rng = np.random.default_rng(101)
        x_in = rng.normal(0.0, 1.0, size=(2, 3)).astype(np.float32)
        padded_in = np.full((2, 5), 77.0, dtype=np.float32)
        padded_in[:, :3] = x_in
        padded_out = np.full((2, 5), -99.0, dtype=np.float32)
        hx = _alloc_h2d(ctrl, ctx_id, padded_in.tobytes())
        hy = _alloc_h2d(ctrl, ctx_id, padded_out.tobytes())

        dag_strided = _build_dag(
            [
                _strided_tensor_desc(1, DTYPE_FP32, (2, 3), (20, 4), 2, padded_in.nbytes, buf_handle=hx),
                _strided_tensor_desc(2, DTYPE_FP32, (2, 3), (20, 4), 3, padded_out.nbytes, buf_handle=hy),
            ],
            [_graph_node(OP_ELEMWISE, [1], [2], [6, 3, 0, _f32_bits(2.0)])],
        )
        iova = dut.host_mem_alloc(len(dag_strided) + 64)
        dut.host_mem_write(iova, dag_strided)
        cqe_c = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=iova, length=len(dag_strided))
        assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
        gh = int(cqe_c["result"])

        args = _pack_exec_args(0, 1, 1, [])
        aiova = dut.host_mem_alloc(len(args) + 64)
        dut.host_mem_write(aiova, args)
        cqe_e = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=aiova, length=len(args))
        assert (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS
        out_pad = np.frombuffer(_d2h(ctrl, ctx_id, hy, padded_out.nbytes), dtype=np.float32).reshape((2, 5))
        assert np.allclose(out_pad[:, :3], x_in * 2.0)
        assert np.all(out_pad[:, 3:] == -99.0)

        dut.host_mem_write(aiova, args + b"\x00\x00\x00\x00")
        cqe_trail_a = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=aiova, length=len(args) + 4)
        assert (cqe_trail_a["sct"], cqe_trail_a["sc"]) == STATUS_GRAPH_INVALID
        cqe_d = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh)
        assert (cqe_d["sct"], cqe_d["sc"]) == STATUS_SUCCESS

        dut.host_mem_write(iova, dag_strided + b"\x00\x00\x00\x00")
        cqe_trail_d = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=iova, length=len(dag_strided) + 4)
        assert (cqe_trail_d["sct"], cqe_trail_d["sc"]) == STATUS_GRAPH_INVALID

        self_alias_dag = _build_dag(
            [
                _strided_tensor_desc(1, DTYPE_FP32, (2, 3), (12, 4), 2, 24, buf_handle=hx),
                _strided_tensor_desc(2, DTYPE_FP32, (2, 3), (4, 4), 3, 24, buf_handle=hy),
            ],
            [_graph_node(OP_ELEMWISE, [1], [2], [6, 3, 0, _f32_bits(1.0)])],
        )
        dut.host_mem_write(iova, self_alias_dag)
        cqe_sa = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=iova, length=len(self_alias_dag))
        assert (cqe_sa["sct"], cqe_sa["sc"]) == STATUS_GRAPH_INVALID

        w_buf = _alloc_h2d(ctrl, ctx_id, np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32).tobytes())
        w_ip_dag = _build_dag(
            [_tensor_desc(1, DTYPE_FP32, (1, 4), 0, buf_handle=w_buf)],
            [_graph_node(OP_RMS_NORM, [1], [1], [1, 4, _f32_bits(1e-5), 0, 0x01])],
        )
        dut.host_mem_write(iova, w_ip_dag)
        cqe_wip = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=iova, length=len(w_ip_dag))
        assert (cqe_wip["sct"], cqe_wip["sc"]) == STATUS_SUCCESS
        gh_wip = int(cqe_wip["result"])
        cqe_dwip = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_wip)
        assert (cqe_dwip["sct"], cqe_dwip["sc"]) == STATUS_SUCCESS

        q_np = rng.normal(0.0, 0.5, size=(1, 1, 2, 4)).astype(np.float32)
        k_np_f16 = rng.normal(0.0, 0.5, size=(1, 1, 1, 4)).astype(np.float16)
        v_np_f32 = rng.normal(0.0, 0.5, size=(1, 1, 1, 4)).astype(np.float32)
        v_u32 = v_np_f32.view(np.uint32)
        v_bf16 = ((v_u32 + 0x7FFF + ((v_u32 >> 16) & 1)) >> 16).astype(np.uint16)
        v_bf16_f32 = (v_bf16.astype(np.uint32) << 16).view(np.float32)

        hq = _alloc_h2d(ctrl, ctx_id, q_np.tobytes())
        hkn = _alloc_h2d(ctrl, ctx_id, k_np_f16.tobytes())
        hvn = _alloc_h2d(ctrl, ctx_id, v_bf16.tobytes())
        ho = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        hkp = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        hvp = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])

        kvt = (
            UNCP_KV_PAGE_TABLE_HDR_LAYOUT.packer.pack(KV_TABLE_MAGIC, 2, 4, 1, 2, hkp, hvp)
            + UNCP_KV_SEQ_DESC_LAYOUT.packer.pack(1, 1, 0, 1)
            + struct.pack("<I", 0)
        )
        hkvt = _alloc_h2d(ctrl, ctx_id, kvt)

        kv_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 2, 4), 2, buf_handle=hq, elem_bytes=4),
                _tensor_desc(2, 2, (1, 1, 1, 4), 2, buf_handle=hkn, elem_bytes=2),
                _tensor_desc(3, 1, (1, 1, 1, 4), 2, buf_handle=hvn, elem_bytes=2),
                _tensor_desc(4, 2, (1, 1, 2, 4), 3, buf_handle=ho, elem_bytes=2),
            ],
            [_graph_node(OP_SDPA, [1, 2, 3], [4], [2, 1, (4 << 16) | 4, 0, 1, 0x03])],
        )
        diova = dut.host_mem_alloc(len(kv_dag))
        dut.host_mem_write(diova, kv_dag)
        cqe_kvc = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=diova, length=len(kv_dag))
        assert (cqe_kvc["sct"], cqe_kvc["sc"]) == STATUS_SUCCESS
        gh_kv = int(cqe_kvc["result"])
        kv_args = _pack_exec_args(0, 1, 1, [], kv_table_handle=hkvt, kv_table_bytes=len(kvt))
        kiova = dut.host_mem_alloc(len(kv_args))
        dut.host_mem_write(kiova, kv_args)
        cqe_kve = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_kv, param_addr=kiova, length=len(kv_args))
        assert (cqe_kve["sct"], cqe_kve["sc"]) == STATUS_SUCCESS
        o_f16 = np.frombuffer(_d2h(ctrl, ctx_id, ho, 2 * 4 * 2), dtype=np.float16).reshape((1, 1, 2, 4))
        o_ref = oracle_sdpa(q_np, k_np_f16.astype(np.float32), v_bf16_f32, causal=True, out_dtype="fp16")
        assert check_conformance_tolerance(o_f16, o_ref, "reduction", "fp16", k_dim=4)["passed"]
        cqe_dkv = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_kv)
        assert (cqe_dkv["sct"], cqe_dkv["sc"]) == STATUS_SUCCESS

        h_bad_dt = _alloc_h2d(ctrl, ctx_id, np.zeros(8, dtype=np.int32).tobytes())
        bad_dt_dag = _build_dag(
            [
                _tensor_desc(1, 12, (1, 1, 2, 4), 2, buf_handle=h_bad_dt, elem_bytes=4),
                _tensor_desc(2, DTYPE_FP32, (1, 1, 2, 4), 2, buf_handle=hq, elem_bytes=4),
                _tensor_desc(3, DTYPE_FP32, (1, 1, 2, 4), 2, buf_handle=hq, elem_bytes=4),
                _tensor_desc(4, DTYPE_FP32, (1, 1, 2, 4), 3, buf_handle=ho, elem_bytes=4),
            ],
            [_graph_node(OP_SDPA, [1, 2, 3], [4], [2, 2, (4 << 16) | 4, 0, 1, 0x03])],
        )
        dut.host_mem_write(diova, bad_dt_dag)
        cqe_bd = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=diova, length=len(bad_dt_dag))
        gh_bd = int(cqe_bd["result"])
        cqe_bde = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_bd, param_addr=kiova, length=len(kv_args))
        assert (cqe_bde["sct"], cqe_bde["sc"]) == STATUS_UNSUPPORTED_OP
        cqe_dbd = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_bd)
        assert (cqe_dbd["sct"], cqe_dbd["sc"]) == STATUS_SUCCESS

        q2 = rng.normal(0.0, 0.5, size=(1, 2, 2, 4)).astype(np.float32)
        k5 = rng.normal(0.0, 0.5, size=(1, 5, 1, 4)).astype(np.float32)
        v5 = rng.normal(0.0, 0.5, size=(1, 5, 1, 4)).astype(np.float32)
        m_bcast = rng.normal(0.0, 0.2, size=(1, 2, 1, 5)).astype(np.float32)
        hq2 = _alloc_h2d(ctrl, ctx_id, q2.tobytes())
        hk5 = _alloc_h2d(ctrl, ctx_id, k5.tobytes())
        hv5 = _alloc_h2d(ctrl, ctx_id, v5.tobytes())
        hm = _alloc_h2d(ctrl, ctx_id, m_bcast.tobytes())
        np_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 2, 2, 4), 2, buf_handle=hq2),
                _tensor_desc(2, DTYPE_FP32, (1, 5, 1, 4), 2, buf_handle=hk5),
                _tensor_desc(3, DTYPE_FP32, (1, 5, 1, 4), 2, buf_handle=hv5),
                _tensor_desc(4, DTYPE_FP32, (1, 2, 1, 5), 2, buf_handle=hm),
                _tensor_desc(5, DTYPE_FP32, (1, 2, 2, 4), 3, buf_handle=ho),
            ],
            [_graph_node(OP_SDPA, [1, 2, 3, 4], [5], [2, 1, (4 << 16) | 4, 0, 5, 0x05])],
        )
        niova = dut.host_mem_alloc(len(np_dag))
        dut.host_mem_write(niova, np_dag)
        gh_np = int(ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=niova, length=len(np_dag))["result"])
        np_args = _pack_exec_args(99, 1, 2, [])
        dut.host_mem_write(kiova, np_args)
        cqe_npe = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_np, param_addr=kiova, length=len(np_args))
        assert (cqe_npe["sct"], cqe_npe["sc"]) == STATUS_SUCCESS
        o_np = np.frombuffer(_d2h(ctrl, ctx_id, ho, q2.nbytes), dtype=np.float32).reshape(q2.shape)
        o_np_ref = oracle_sdpa(q2, k5, v5, attn_mask=m_bcast, causal=True, out_dtype="fp32")
        assert check_conformance_tolerance(o_np, o_np_ref, "reduction", "fp32", k_dim=4)["passed"]
        cqe_dnp = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_np)
        assert (cqe_dnp["sct"], cqe_dnp["sc"]) == STATUS_SUCCESS

        rx_np = rng.normal(0.0, 1.0, size=(2, 3, 1, 4)).astype(np.float32)
        rp_np = np.array([[5, 6, 7], [10, 11, 12]], dtype=np.int32)
        h_rx = _alloc_h2d(ctrl, ctx_id, rx_np.tobytes())
        h_rp = _alloc_h2d(ctrl, ctx_id, rp_np.tobytes())
        h_ry = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        hr_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (2, 3, 1, 4), 2, buf_handle=h_rx, dyn_dim_mask=0x3),
                _tensor_desc(2, 12, (2, 3), 2, buf_handle=h_rp, dyn_dim_mask=0x0),
                _tensor_desc(3, DTYPE_FP32, (2, 3, 1, 4), 3, buf_handle=h_ry, dyn_dim_mask=0x3),
            ],
            [_graph_node(OP_ROPE, [1, 2], [3], [3, 1, 4, _f32_bits(10000.0), 0, 0x02])],
        )
        hiova = dut.host_mem_alloc(len(hr_dag))
        dut.host_mem_write(hiova, hr_dag)
        gh_hr = int(ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=hiova, length=len(hr_dag))["result"])
        hr_args = _pack_exec_args(0, 2, 2, [], seq_descs=[(0, 1, 1, 0), (0, 2, 2, 0)])
        dut.host_mem_write(kiova, hr_args)
        cqe_hr = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_hr, param_addr=kiova, length=len(hr_args))
        assert (cqe_hr["sct"], cqe_hr["sc"]) == STATUS_SUCCESS
        ry_got = np.frombuffer(_d2h(ctrl, ctx_id, h_ry, 2 * 3 * 4 * 4), dtype=np.float32).reshape((2, 3, 1, 4))
        ry_ref_0 = oracle_rope(rx_np[0:1, 0:1], theta=10000.0, pos_ids=rp_np[0:1, 0:1], out_dtype="fp32")
        ry_ref_1 = oracle_rope(rx_np[1:2, 0:2], theta=10000.0, pos_ids=rp_np[1:2, 0:2], out_dtype="fp32")
        assert check_conformance_tolerance(ry_got[0:1, 0:1], ry_ref_0, "elementwise", "fp32")["passed"]
        assert check_conformance_tolerance(ry_got[1:2, 0:2], ry_ref_1, "elementwise", "fp32")["passed"]
        cqe_dhr = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_hr)
        assert (cqe_dhr["sct"], cqe_dhr["sc"]) == STATUS_SUCCESS

        h_ba = _alloc_h2d(ctrl, ctx_id, np.ones((2, 4), dtype=np.float32).tobytes())
        h_bb = _alloc_h2d(ctrl, ctx_id, np.ones((1, 4), dtype=np.float32).tobytes())
        bc_ip_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (2, 4), 1, buf_handle=h_ba),
                _tensor_desc(2, DTYPE_FP32, (1, 4), 2, buf_handle=h_bb),
            ],
            [_graph_node(OP_ELEMWISE, [1, 2], [1], [8, 0, 0, 0])],
        )
        bciova = dut.host_mem_alloc(len(bc_ip_dag))
        dut.host_mem_write(bciova, bc_ip_dag)
        gh_bc = int(ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=bciova, length=len(bc_ip_dag))["result"])
        bc_args = _pack_exec_args(0, 1, 1, [])
        dut.host_mem_write(kiova, bc_args)
        cqe_bce = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_bc, param_addr=kiova, length=len(bc_args))
        assert (cqe_bce["sct"], cqe_bce["sc"]) == (0, 0x02)
        cqe_dbc = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_bc)
        assert (cqe_dbc["sct"], cqe_dbc["sc"]) == STATUS_SUCCESS

        dyn_x = rng.normal(0.0, 1.0, size=(4, 4)).astype(np.float32)
        h_dx = _alloc_h2d(ctrl, ctx_id, dyn_x.tobytes())
        h_dsm = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        h_da = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        h_de = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        h_dq = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        h_dc = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        dyn_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (4, 4), 2, buf_handle=h_dx, dyn_dim_mask=0x1),
                _tensor_desc(2, DTYPE_FP32, (4, 4), 5, buf_handle=h_dsm, dyn_dim_mask=0x1),
                _tensor_desc(3, DTYPE_FP32, (4, 4), 5, buf_handle=h_da, dyn_dim_mask=0x1),
                _tensor_desc(4, DTYPE_FP32, (4, 4), 5, buf_handle=h_de, dyn_dim_mask=0x1),
                _tensor_desc(5, 2, (4, 4), 5, buf_handle=h_dq, dyn_dim_mask=0x1, elem_bytes=2),
                _tensor_desc(6, DTYPE_FP32, (4, 8), 3, buf_handle=h_dc, dyn_dim_mask=0x1),
            ],
            [
                _graph_node(OP_SOFTMAX, [1], [2], [4, 4, 0, 0]),
                _graph_node(OP_ACT, [2], [3], [16, 3, 0]),
                _graph_node(OP_ELEMWISE, [3], [4], [16, 3, 0, _f32_bits(2.0)]),
                _graph_node(OP_QUANT_CAST, [4], [5], [16, DTYPE_FP32, 2, _f32_bits(1.0), 0]),
                _graph_node(OP_TENSOR_CONCAT, [4, 1], [6], [4, 4, 4, 1, 1, 0]),
            ],
        )
        dyn_iova = dut.host_mem_alloc(len(dyn_dag))
        dut.host_mem_write(dyn_iova, dyn_dag)
        gh_dyn = int(ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dyn_iova, length=len(dyn_dag))["result"])
        dyn_args = _pack_exec_args(0, 1, 2, [])
        dut.host_mem_write(kiova, dyn_args)
        cqe_dyn = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_dyn, param_addr=kiova, length=len(dyn_args))
        assert (cqe_dyn["sct"], cqe_dyn["sc"]) == STATUS_SUCCESS
        sm_ref = oracle_softmax(dyn_x[:2], out_dtype="fp32")
        act_ref = oracle_act(sm_ref, 3, out_dtype="fp32")
        el_ref = oracle_elemwise(act_ref, None, 3, scalar=2.0, out_dtype="fp32")
        q_ref = oracle_quant_cast(el_ref, "fp32", "fp16")
        cc_ref = oracle_tensor_concat(el_ref, dyn_x[:2], axis=-1)
        dq_got = np.frombuffer(_d2h(ctrl, ctx_id, h_dq, 2 * 4 * 2), dtype=np.float16).reshape((2, 4))
        cc_got = np.frombuffer(_d2h(ctrl, ctx_id, h_dc, 2 * 8 * 4), dtype=np.float32).reshape((2, 8))
        assert check_conformance_tolerance(dq_got, q_ref, "elementwise", "fp16")["passed"]
        assert check_conformance_tolerance(cc_got, cc_ref, "elementwise", "fp32")["passed"]
        cqe_ddyn = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_dyn)
        assert (cqe_ddyn["sct"], cqe_ddyn["sc"]) == STATUS_SUCCESS

        kvt_ro_cow = (
            UNCP_KV_PAGE_TABLE_HDR_LAYOUT.packer.pack(KV_TABLE_MAGIC, 2, 4, 2, 2, hkp, hvp)
            + UNCP_KV_SEQ_DESC_LAYOUT.packer.pack(2, 1, 0, 1)
            + UNCP_KV_SEQ_DESC_LAYOUT.packer.pack(2, 1, 1, 0)
            + struct.pack("<II", 0, 0)
        )
        hkvt_cow = _alloc_h2d(ctrl, ctx_id, kvt_ro_cow)
        cow_dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (2, 1, 2, 4), 2, buf_handle=hq),
                _tensor_desc(2, DTYPE_FP32, (2, 1, 1, 4), 2, buf_handle=hq),
                _tensor_desc(3, DTYPE_FP32, (2, 1, 1, 4), 2, buf_handle=hq),
                _tensor_desc(4, DTYPE_FP32, (2, 1, 2, 4), 3, buf_handle=ho),
            ],
            [_graph_node(OP_SDPA, [1, 2, 3], [4], [2, 1, (4 << 16) | 4, 0, 1, 0x03])],
        )
        cowiova = dut.host_mem_alloc(len(cow_dag))
        dut.host_mem_write(cowiova, cow_dag)
        gh_cow = int(ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=cowiova, length=len(cow_dag))["result"])
        cow_args = _pack_exec_args(1, 2, 1, [], kv_table_handle=hkvt_cow, kv_table_bytes=len(kvt_ro_cow))
        dut.host_mem_write(kiova, cow_args)
        cqe_cow = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_cow, param_addr=kiova, length=len(cow_args))
        assert (cqe_cow["sct"], cqe_cow["sc"]) == STATUS_GRAPH_INVALID

        for bad_magic, bad_bt in ((0x12345678, 4), (KV_TABLE_MAGIC, 3), (KV_TABLE_MAGIC, 0)):
            bad_kvt = (
                UNCP_KV_PAGE_TABLE_HDR_LAYOUT.packer.pack(bad_magic, 2, bad_bt, 2, 2, hkp, hvp)
                + UNCP_KV_SEQ_DESC_LAYOUT.packer.pack(2, 1, 0, 0)
                + UNCP_KV_SEQ_DESC_LAYOUT.packer.pack(2, 1, 1, 0)
                + struct.pack("<II", 0, 1)
            )
            h_bkvt = _alloc_h2d(ctrl, ctx_id, bad_kvt)
            bk_args = _pack_exec_args(0, 2, 1, [], kv_table_handle=h_bkvt, kv_table_bytes=len(bad_kvt))
            dut.host_mem_write(kiova, bk_args)
            cqe_bk = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh_cow, param_addr=kiova, length=len(bk_args))
            assert (cqe_bk["sct"], cqe_bk["sc"]) == STATUS_GRAPH_INVALID

        cqe_dcow = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh_cow)
        assert (cqe_dcow["sct"], cqe_dcow["sc"]) == STATUS_SUCCESS
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)


def test_q4_7_destroy_ctx_busy_fence_abort_and_admin_ops(tmp_path: Path) -> None:
    """Verify DESTROY_CTX busy check, STATUS_ABORTED on fence waiters, IDENTIFY SGL, and Admin 0x07-0x0B."""
    subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "q4_rework2.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=4 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        ctrl.create_io_pair(1, 16)
        ctx_id = int(ctrl.exec_cmd(0, opcode=0x05)["result"])

        sgl_iova = dut.host_mem_alloc(32)
        p1 = dut.host_mem_alloc(2048)
        p2 = dut.host_mem_alloc(2048)
        dut.host_mem_write(
            sgl_iova,
            UNCP_SGL_DESC_LAYOUT.packer.pack(p1, 2048, b"\x00\x00\x00", 0x00)
            + UNCP_SGL_DESC_LAYOUT.packer.pack(p2, 2048, b"\x00\x00\x00", 0x08),
        )
        cqe_id_sgl = ctrl.exec_cmd(0, opcode=0x00, flags=0x08, dst_handle=sgl_iova, length=4096)
        assert (cqe_id_sgl["sct"], cqe_id_sgl["sc"]) == STATUS_SUCCESS
        id_bytes = dut.host_mem_read(p1, 2048) + dut.host_mem_read(p2, 2048)
        assert len(id_bytes) == 4096 and struct.unpack_from("<I", id_bytes, 8)[0] == 0x00000200

        aer_cid = 501
        ctrl.submit_raw(0, _pack_sqe(0x07, cid=aer_cid))
        dut.write_bar0(0x1000, 9999, 4)
        cqe_aer = ctrl.poll_one(0, consume=True)
        assert cqe_aer is not None and cqe_aer["cid"] == aer_cid
        assert (cqe_aer["result"] & 0xFF) == 4
        assert ((cqe_aer["result"] >> 8) & 0xFF) == 2

        cqe_pwr = ctrl.exec_cmd(0, opcode=0x09, cdw10=275000)
        assert (cqe_pwr["sct"], cqe_pwr["sc"]) == STATUS_SUCCESS
        assert cqe_pwr["result"] == 275000
        cqe_pl = ctrl.exec_cmd(0, opcode=0x08, cdw10=1)
        assert (cqe_pl["sct"], cqe_pl["sc"]) == STATUS_HANDLE_BUSY

        log_iova = dut.host_mem_alloc(64)
        cqe_l1 = ctrl.exec_cmd(0, opcode=0x0A, dst_handle=log_iova, length=64, cdw10=1)
        assert (cqe_l1["sct"], cqe_l1["sc"]) == STATUS_SUCCESS
        assert struct.unpack_from("<I", dut.host_mem_read(log_iova, 16), 0)[0] >= 1

        hx = _alloc_h2d(ctrl, ctx_id, np.ones(4, dtype=np.float32).tobytes())
        hy = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        dag = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 4), 2, buf_handle=hx),
                _tensor_desc(2, DTYPE_FP32, (1, 4), 3, buf_handle=hy),
            ],
            [_graph_node(OP_ELEMWISE, [1], [2], [4, 3, 0, _f32_bits(1.0)])],
        )
        diova = dut.host_mem_alloc(len(dag))
        dut.host_mem_write(diova, dag)
        gh = int(ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=diova, length=len(dag))["result"])

        cqe_busy = ctrl.exec_cmd(0, opcode=0x06, cdw10=ctx_id)
        assert (cqe_busy["sct"], cqe_busy["sc"]) == STATUS_HANDLE_BUSY
        cqe_dg = ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh)
        assert (cqe_dg["sct"], cqe_dg["sc"]) == STATUS_SUCCESS

        w_cid = 601
        ctrl.submit_raw(1, _pack_sqe(OP_FENCE, cid=w_cid, ctx_id=ctx_id, cdw10=0, cdw11=42, cdw12=0))
        assert ctrl.poll_one(1, consume=False) is None
        cqe_dc = ctrl.exec_cmd(0, opcode=0x06, cdw10=ctx_id)
        assert (cqe_dc["sct"], cqe_dc["sc"]) == STATUS_SUCCESS
        cqe_ab = ctrl.poll_one(1, consume=True)
        assert cqe_ab is not None and cqe_ab["cid"] == w_cid
        assert (cqe_ab["sct"], cqe_ab["sc"]) == (0, 0x07)

        ctx2 = int(ctrl.exec_cmd(0, opcode=0x05)["result"])
        w_cid2 = 602
        ctrl.submit_raw(1, _pack_sqe(OP_FENCE, cid=w_cid2, ctx_id=ctx2, cdw10=0, cdw11=77, cdw12=0))
        cqe_abr = ctrl.exec_cmd(0, opcode=0x0B, cdw10=(w_cid2 << 16) | 1)
        assert (cqe_abr["sct"], cqe_abr["sc"]) == STATUS_SUCCESS
        assert cqe_abr["result"] == 0
        cqe_ab2 = ctrl.poll_one(1, consume=True)
        assert cqe_ab2 is not None and cqe_ab2["cid"] == w_cid2
        assert (cqe_ab2["sct"], cqe_ab2["sc"]) == (0, 0x07)

        ctrl.create_io_pair(2, 16)
        w_cid_del = 603
        ctrl.submit_raw(2, _pack_sqe(OP_FENCE, cid=w_cid_del, ctx_id=ctx2, cdw10=0, cdw11=88, cdw12=0))
        cqe_dsq = ctrl.exec_cmd(0, opcode=0x04, cdw10=2)
        assert (cqe_dsq["sct"], cqe_dsq["sc"]) == STATUS_SUCCESS
        cqe_ab_del = ctrl.poll_one(2, consume=True)
        assert cqe_ab_del is not None and cqe_ab_del["cid"] == w_cid_del
        assert (cqe_ab_del["sct"], cqe_ab_del["sc"]) == (0, 0x07)

        w_cid_rst = 604
        ctrl.submit_raw(1, _pack_sqe(OP_FENCE, cid=w_cid_rst, ctx_id=ctx2, cdw10=0, cdw11=99, cdw12=0))
        dut.trigger_controller_reset()
        cqe_ab_rst = ctrl.poll_one(1, consume=True)
        assert cqe_ab_rst is not None and cqe_ab_rst["cid"] == w_cid_rst
        assert (cqe_ab_rst["sct"], cqe_ab_rst["sc"]) == (0, 0x07)
    finally:
        dut.close()
        devd.terminate()
        devd.wait(timeout=5)
