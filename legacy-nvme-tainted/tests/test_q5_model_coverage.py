"""Q5 model graph coverage audit, 0x0D capability discovery, and MLA/MoE oracle tests."""

from __future__ import annotations

import math
import os
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from conformance.abi_spec import (
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_GGUF_Q4_K,
    DTYPE_GGUF_Q8_0,
    DTYPE_INT32,
    DTYPE_MXFP4,
    OP_ADMIN_QUERY_OP_CAPS,
    OP_GEMM,
    OP_MOE_COMBINE,
    OP_MOE_GROUPED_GEMM,
    OP_MOE_ROUTE,
    OP_QUANT_CAST,
    OP_TENSOR_CONCAT,
    STATUS_INVALID_FIELD,
    STATUS_SUCCESS,
    UNCP_OP_CAP_DESC_LAYOUT,
    UNCP_SGL_DESC_LAYOUT,
)
from conformance.harness import _QueueControllerClient
from conformance.model_audit import MODEL_CONFIGS, audit_model_against_caps, decode_op_cap_desc
from conformance.numerical_oracles import (
    check_conformance_tolerance,
    oracle_moe_combine,
    oracle_moe_grouped_gemm,
    oracle_moe_route,
    oracle_sdpa,
    oracle_tensor_concat,
)
from tests.test_q2_vertical_slice import REPO_ROOT, _C11IpcDeviceClient, _spawn_devd, _stop_devd


def _query_all_caps_from_c11(ctrl: _QueueControllerClient) -> dict[int, dict[str, Any]]:
    """Query 0x0D OP_ADMIN_QUERY_OP_CAPS for every UNCP_LLM_V1 opcode 0x20..0x2E."""
    caps: dict[int, dict[str, Any]] = {}
    iova = ctrl.dut.host_mem_alloc(256)
    for op in range(0x20, 0x2F):
        cqe = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=op)
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        assert cqe["result"] == 256
        raw = ctrl.dut.host_mem_read(iova, 256)
        caps[op] = decode_op_cap_desc(raw)
    return caps


def test_q5_1_admin_query_op_caps_live_c11_and_sgl(tmp_path: Path) -> None:
    """Verify 0x0D OP_ADMIN_QUERY_OP_CAPS contiguous, SGL, FILTER_DTYPES, and negative paths."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "q5_caps.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=4 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        caps = _query_all_caps_from_c11(ctrl)
        assert len(caps) == 15
        for op, cap in caps.items():
            assert cap["magic"] == 0x43504355
            assert cap["struct_ver"] == 0x0002
            assert cap["desc_bytes"] == 256
            assert cap["opcode"] == op
            assert cap["supported"] == 2
            assert cap["reserved"] == b"\x00" * 168

        iova = dut.host_mem_alloc(256)
        dt_ok = DTYPE_BF16 | (DTYPE_BF16 << 8) | (DTYPE_GGUF_Q4_K << 16) | (DTYPE_FP32 << 24)
        cqe_ok = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=OP_GEMM, cdw11=dt_ok, cdw12=1)
        assert (cqe_ok["sct"], cqe_ok["sc"]) == STATUS_SUCCESS
        assert decode_op_cap_desc(dut.host_mem_read(iova, 256))["supported"] == 2

        dt_bad = DTYPE_FP32 | (DTYPE_GGUF_Q4_K << 8)
        cqe_bad = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=OP_QUANT_CAST, cdw11=dt_bad, cdw12=1)
        assert (cqe_bad["sct"], cqe_bad["sc"]) == STATUS_SUCCESS
        assert decode_op_cap_desc(dut.host_mem_read(iova, 256))["supported"] == 0

        dt_bad_rms = DTYPE_BF16 | (DTYPE_BF16 << 8) | (DTYPE_FP16 << 16) | (DTYPE_FP32 << 24)
        cqe_rms_bad = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=0x22, cdw11=dt_bad_rms, cdw12=1)
        assert (cqe_rms_bad["sct"], cqe_rms_bad["sc"]) == STATUS_SUCCESS
        assert decode_op_cap_desc(dut.host_mem_read(iova, 256))["supported"] == 0

        dt_bad_acc = DTYPE_BF16 | (DTYPE_BF16 << 8) | (DTYPE_FP32 << 16) | (DTYPE_INT32 << 24)
        cqe_acc_bad = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=0x25, cdw11=dt_bad_acc, cdw12=1)
        assert (cqe_acc_bad["sct"], cqe_acc_bad["sc"]) == STATUS_SUCCESS
        assert decode_op_cap_desc(dut.host_mem_read(iova, 256))["supported"] == 0

        sgl_iova = dut.host_mem_alloc(32)
        part1 = dut.host_mem_alloc(128)
        part2 = dut.host_mem_alloc(128)
        sgl_bytes = (
            UNCP_SGL_DESC_LAYOUT.packer.pack(part1, 128, b"\x00\x00\x00", 0x00)
            + UNCP_SGL_DESC_LAYOUT.packer.pack(part2, 128, b"\x00\x00\x00", 0x08)
        )
        dut.host_mem_write(sgl_iova, sgl_bytes)
        cqe_sgl = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, flags=0x08, dst_handle=sgl_iova, length=256, cdw10=OP_MOE_GROUPED_GEMM)
        assert (cqe_sgl["sct"], cqe_sgl["sc"]) == STATUS_SUCCESS
        sgl_cap = decode_op_cap_desc(dut.host_mem_read(part1, 128) + dut.host_mem_read(part2, 128))
        assert sgl_cap["opcode"] == OP_MOE_GROUPED_GEMM
        assert sgl_cap["supported"] == 2

        neg_cases = [
            {"dst_handle": iova, "length": 128, "cdw10": OP_GEMM},
            {"dst_handle": iova, "length": 256, "cdw10": 0x2F},
            {"dst_handle": iova, "length": 256, "cdw10": OP_GEMM | (1 << 8)},
            {"dst_handle": iova, "length": 256, "cdw10": OP_GEMM, "cdw12": 2},
        ]
        for kw in neg_cases:
            cqe_n = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, **kw)
            assert (cqe_n["sct"], cqe_n["sc"]) == STATUS_INVALID_FIELD

        ctrl.create_io_pair(1, 16)
        cqe_ctx = ctrl.exec_cmd(0, opcode=0x05)
        ctx_id = int(cqe_ctx["result"])
        for g_op in (OP_MOE_GROUPED_GEMM, OP_MOE_COMBINE, OP_TENSOR_CONCAT):
            cqe_io = ctrl.exec_cmd(1, opcode=g_op, ctx_id=ctx_id)
            assert (cqe_io["sct"], cqe_io["sc"]) == STATUS_INVALID_FIELD
    finally:
        dut.close()
        _stop_devd(devd)


def test_q5_2_flagship_model_graphs_100pct_native_against_c11_caps(tmp_path: Path) -> None:
    """Audit Llama-3.3-70B, Qwen3-32B, Qwen3-235B MoE, and DeepSeek-V3 MLA against C11 caps."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "q5_audit.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=4 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        caps = _query_all_caps_from_c11(ctrl)
    finally:
        dut.close()
        _stop_devd(devd)

    for model_name in MODEL_CONFIGS:
        for mode in ("prefill", "decode"):
            for act_dt, wt_dt in (
                (DTYPE_BF16, DTYPE_GGUF_Q4_K),
                (DTYPE_FP16, DTYPE_GGUF_Q8_0),
                (DTYPE_FP32, DTYPE_FP32),
                (DTYPE_BF16, DTYPE_MXFP4),
            ):
                rep = audit_model_against_caps(model_name, mode, caps, wt_dtype=wt_dt, act_dtype=act_dt)
                assert rep.native_coverage_pct == 100.0, (
                    f"{model_name} {mode} ({act_dt},{wt_dt}) failed: {rep.unsupported_nodes}"
                )
                assert rep.fallback_op_instances == 0
                assert rep.estimated_fallback_xfer_bytes == 0
                assert rep.total_op_instances > 0


def test_q5_3_absorbed_mla_and_moe_oracles_equivalence() -> None:
    """Verify FP64 oracles for DeepSeek-V3 MoE routing, grouped GEMM, combine, concat, and absorbed MLA."""
    rng = np.random.default_rng(2026)

    logits = rng.normal(0.0, 1.0, size=(2, 16)).astype(np.float32)
    bias = rng.uniform(-0.5, 0.5, size=16).astype(np.float32)
    w_moe, idx_moe = oracle_moe_route(
        logits, top_k=4, renorm=True, sigmoid_gate=True, router_bias=bias, n_group=4, topk_group=2, route_scale=2.5
    )
    assert w_moe.shape == (2, 4) and idx_moe.shape == (2, 4)
    assert np.all(np.isfinite(w_moe))

    x_tok = rng.normal(0.0, 0.5, size=(2, 8)).astype(np.float32)
    w_exp = rng.normal(0.0, 0.5, size=(16, 6, 8)).astype(np.float32)
    w_down = rng.normal(0.0, 0.5, size=(16, 8, 6)).astype(np.float32)
    shared = rng.normal(0.0, 0.5, size=(2, 8)).astype(np.float32)
    h1 = oracle_moe_grouped_gemm(x_tok, w_exp, idx_moe, trans_b=True, input_per_topk=False)
    h2 = oracle_moe_grouped_gemm(h1, w_down, idx_moe, trans_b=True, input_per_topk=True)
    comb = oracle_moe_combine(h2, w_moe, shared_out=shared)
    assert comb.shape == (2, 8)
    assert np.all(np.isfinite(comb))

    num_heads, s_len, kv_len, kv_lora, qk_nope, qk_rope, v_dim = 4, 2, 5, 8, 6, 4, 6
    q_nope = rng.normal(0.0, 0.4, size=(1, s_len, num_heads, qk_nope)).astype(np.float32)
    q_pe = rng.normal(0.0, 0.4, size=(1, s_len, num_heads, qk_rope)).astype(np.float32)
    c_kv = rng.normal(0.0, 0.4, size=(1, kv_len, 1, kv_lora)).astype(np.float32)
    k_pe = rng.normal(0.0, 0.4, size=(1, kv_len, 1, qk_rope)).astype(np.float32)
    w_uk = rng.normal(0.0, 0.4, size=(num_heads, qk_nope, kv_lora)).astype(np.float32)
    w_uv = rng.normal(0.0, 0.4, size=(num_heads, v_dim, kv_lora)).astype(np.float32)

    k_nope_exp = np.einsum("bskl,hnl->bshn", c_kv.astype(np.float64), w_uk.astype(np.float64))
    k_pe_exp = np.broadcast_to(k_pe.astype(np.float64), (1, kv_len, num_heads, qk_rope))
    k_full = np.concatenate([k_nope_exp, k_pe_exp], axis=-1)
    v_full = np.einsum("bskl,hvl->bshv", c_kv.astype(np.float64), w_uv.astype(np.float64))
    q_full = np.concatenate([q_nope.astype(np.float64), q_pe.astype(np.float64)], axis=-1)
    ref_unabsorbed = oracle_sdpa(q_full, k_full, v_full, causal=True, out_dtype="fp32")

    q_nope_heads = np.transpose(q_nope[0], (1, 0, 2))
    q_abs_heads = oracle_moe_grouped_gemm(q_nope_heads, w_uk, trans_b=False, fixed_batch=True, out_dtype="fp32")
    q_abs = np.transpose(q_abs_heads, (1, 0, 2))[np.newaxis, ...]
    q_mla = oracle_tensor_concat(q_abs, q_pe, axis=-1)
    k_mla = oracle_tensor_concat(c_kv, k_pe, axis=-1)
    mla_scale = 1.0 / math.sqrt(float(qk_nope + qk_rope))
    o_latent = oracle_sdpa(q_mla, k_mla, c_kv, scale=mla_scale, causal=True, out_dtype="fp32")
    o_heads = np.transpose(o_latent[0], (1, 0, 2))
    o_proj_heads = oracle_moe_grouped_gemm(o_heads, w_uv, trans_b=True, fixed_batch=True, out_dtype="fp32")
    ref_absorbed = np.transpose(o_proj_heads, (1, 0, 2))[np.newaxis, ...]

    tol = check_conformance_tolerance(ref_absorbed, ref_unabsorbed, op_class="reduction", out_dtype="fp32", k_dim=kv_lora)
    assert tol["passed"], f"Absorbed MLA deviated from explicit MLA: {tol}"


def test_q5_4_capability_audit_mutation_detection(tmp_path: Path) -> None:
    """Strip Q5 capabilities and verify audit_model_against_caps detects exact fallback gaps."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "q5_mut.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=4 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        caps = _query_all_caps_from_c11(ctrl)
    finally:
        dut.close()
        _stop_devd(devd)

    caps_no_ggemm = dict(caps)
    caps_no_ggemm.pop(OP_MOE_GROUPED_GEMM)
    rep_qwen_moe = audit_model_against_caps("qwen3_235b_a22b", "decode", caps_no_ggemm)
    assert rep_qwen_moe.native_coverage_pct < 100.0
    assert rep_qwen_moe.fallback_op_instances == 94 * 3

    caps_no_concat = dict(caps)
    caps_no_concat.pop(OP_TENSOR_CONCAT)
    rep_ds_mla = audit_model_against_caps("deepseek_v3_671b", "decode", caps_no_concat)
    assert rep_ds_mla.native_coverage_pct < 100.0
    assert "mla_concat_q:OP_TENSOR_CONCAT" in rep_ds_mla.unsupported_nodes
    assert "mla_concat_kv:OP_TENSOR_CONCAT" in rep_ds_mla.unsupported_nodes
    rep_ds_prefill = audit_model_against_caps("deepseek_v3_671b", "prefill", caps_no_concat)
    assert "mla_concat_q_and_k_prefill:OP_TENSOR_CONCAT" in rep_ds_prefill.unsupported_nodes

    caps_no_bias = dict(caps)
    caps_no_bias[OP_MOE_ROUTE] = {**caps[OP_MOE_ROUTE], "op_feature_flags": 0x01}
    rep_ds_bias = audit_model_against_caps("deepseek_v3_671b", "decode", caps_no_bias)
    assert rep_ds_bias.native_coverage_pct < 100.0
    assert "moe_route:OP_MOE_ROUTE" in rep_ds_bias.unsupported_nodes

    caps_no_qblock = dict(caps)
    caps_no_qblock[OP_GEMM] = {**caps[OP_GEMM], "quant_block_mask": 0x03}
    caps_no_qblock[0x21] = {**caps[0x21], "quant_block_mask": 0x03}
    assert audit_model_against_caps("llama3_3_70b", "prefill", caps_no_qblock, wt_dtype=DTYPE_GGUF_Q4_K, act_dtype=DTYPE_BF16).native_coverage_pct < 100.0
    assert audit_model_against_caps("llama3_3_70b", "decode", caps_no_qblock, wt_dtype=DTYPE_GGUF_Q4_K, act_dtype=DTYPE_BF16).native_coverage_pct < 100.0

    caps_bad_layout = dict(caps)
    caps_bad_layout[OP_GEMM] = {**caps[OP_GEMM], "layout_flags": 0}
    caps_bad_layout[0x21] = {**caps[0x21], "layout_flags": 0}
    assert audit_model_against_caps("llama3_3_70b", "prefill", caps_bad_layout).native_coverage_pct < 100.0
    assert audit_model_against_caps("llama3_3_70b", "decode", caps_bad_layout).native_coverage_pct < 100.0

    caps_bad_align = dict(caps)
    caps_bad_align[OP_GEMM] = {**caps[OP_GEMM], "min_buf_align_bytes": 3}
    caps_bad_align[0x21] = {**caps[0x21], "min_buf_align_bytes": 3}
    assert audit_model_against_caps("llama3_3_70b", "prefill", caps_bad_align).native_coverage_pct < 100.0
    assert audit_model_against_caps("llama3_3_70b", "decode", caps_bad_align).native_coverage_pct < 100.0


def test_q5_5_caps_predict_live_execution_and_detect_lying_caps(tmp_path: Path) -> None:
    """Verify 0x0D capability claims predict live C11 GEMM execution across dtype combos."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / "q5_live_caps.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=4 * 1024 * 1024)
    try:
        ctrl = _QueueControllerClient(dut, admin_depth=64)
        ctrl.create_io_pair(1, 32)
        ctx_id = int(ctrl.exec_cmd(0, opcode=0x05)["result"])
        iova = dut.host_mem_alloc(256)
        ha = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        hb = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])
        hy = int(ctrl.exec_cmd(1, opcode=0x10, ctx_id=ctx_id, length=4096)["result"])

        combos = [
            (DTYPE_FP32, DTYPE_FP32, DTYPE_FP32, DTYPE_FP32, 32, True),
            (DTYPE_FP16, DTYPE_FP16, DTYPE_FP16, DTYPE_FP32, 32, True),
            (DTYPE_BF16, DTYPE_BF16, DTYPE_BF16, DTYPE_FP32, 32, True),
            (DTYPE_FP32, DTYPE_FP32, DTYPE_GGUF_Q8_0, DTYPE_FP32, 32, True),
            (DTYPE_FP32, DTYPE_FP32, DTYPE_MXFP4, DTYPE_FP32, 32, True),
            (DTYPE_FP32, DTYPE_FP32, DTYPE_FP32, DTYPE_INT32, 32, False),
            (DTYPE_INT32, DTYPE_INT32, DTYPE_INT32, DTYPE_INT32, 32, False),
        ]
        one_bits = int(struct.unpack("<I", struct.pack("<f", 1.0))[0])
        for s_dt, d_dt, w_dt, a_dt, k_dim, expect_ok in combos:
            cdw11 = s_dt | (d_dt << 8) | (w_dt << 16) | (a_dt << 24)
            cqe_cap = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=OP_GEMM, cdw11=cdw11, cdw12=1)
            assert (cqe_cap["sct"], cqe_cap["sc"]) == STATUS_SUCCESS
            cap = decode_op_cap_desc(dut.host_mem_read(iova, 256))
            assert (cap["supported"] > 0) == expect_ok

            cqe_exec = ctrl.exec_cmd(
                1,
                opcode=OP_GEMM,
                ctx_id=ctx_id,
                dst_handle=hy,
                src_handle=ha,
                param_addr=hb,
                cdw10=1,
                cdw11=4,
                cdw12=k_dim,
                cdw13=cdw11,
                cdw14=one_bits,
                cdw15=0x02,
            )
            if expect_ok:
                assert (cqe_exec["sct"], cqe_exec["sc"]) == STATUS_SUCCESS
            else:
                assert (cqe_exec["sct"], cqe_exec["sc"]) != STATUS_SUCCESS

        def _verify_cap_matches_exec(cap_dict: dict[str, Any], exec_cqe: dict[str, int]) -> bool:
            """Return True iff advertised capability matches actual execution success."""
            return (cap_dict["supported"] > 0) == ((exec_cqe["sct"], exec_cqe["sc"]) == STATUS_SUCCESS)

        cqe_q4k_id = ctrl.exec_cmd(
            0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256,
            cdw10=OP_QUANT_CAST,
            cdw11=DTYPE_GGUF_Q4_K | (DTYPE_GGUF_Q4_K << 8) | (DTYPE_FP32 << 24),
            cdw12=1,
        )
        assert (cqe_q4k_id["sct"], cqe_q4k_id["sc"]) == STATUS_SUCCESS
        cap_q4k_id = decode_op_cap_desc(dut.host_mem_read(iova, 256))
        cqe_q4k_exec = ctrl.exec_cmd(
            1, opcode=OP_QUANT_CAST, ctx_id=ctx_id, dst_handle=hy, src_handle=ha,
            cdw10=256, cdw11=DTYPE_GGUF_Q4_K, cdw12=DTYPE_GGUF_Q4_K, cdw13=one_bits, cdw14=0,
        )
        assert _verify_cap_matches_exec(cap_q4k_id, cqe_q4k_exec)

        lying_cap = dict(decode_op_cap_desc(dut.host_mem_read(iova, 256)))
        lying_cap["supported"] = 2
        cqe_lied = ctrl.exec_cmd(
            1,
            opcode=OP_GEMM,
            ctx_id=ctx_id,
            dst_handle=hy,
            src_handle=ha,
            param_addr=hb,
            cdw10=1,
            cdw11=4,
            cdw12=32,
            cdw13=DTYPE_INT32 | (DTYPE_INT32 << 8) | (DTYPE_INT32 << 16) | (DTYPE_INT32 << 24),
            cdw14=one_bits,
            cdw15=0x02,
        )
        assert not _verify_cap_matches_exec(lying_cap, cqe_lied)
    finally:
        dut.close()
        _stop_devd(devd)
