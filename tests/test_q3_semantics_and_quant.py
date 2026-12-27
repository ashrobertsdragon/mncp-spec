"""Q3 computational semantics, quantization fixtures, live C11 operator, and mutation tests."""

from __future__ import annotations

import math
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conformance.abi_spec import (
    STATUS_BOUNDS_VIOLATION,
    STATUS_INVALID_FIELD,
    STATUS_SUCCESS,
    STATUS_UNSUPPORTED_OP,
)
from conformance.harness import _QueueControllerClient
from conformance.numerical_oracles import (
    ACT_GEGLU_GATED,
    ACT_GELU_EXACT,
    ACT_GELU_TANH,
    ACT_RELU,
    ACT_SILU,
    ACT_SWIGLU_GATED,
    SUBOP_ADD,
    SUBOP_DIV,
    SUBOP_MAX,
    SUBOP_MIN,
    SUBOP_MUL,
    SUBOP_SCALE,
    SUBOP_SUB,
    check_conformance_tolerance,
    check_inplace_layout_compatible,
    oracle_act,
    oracle_elemwise,
    oracle_embed_lookup,
    oracle_gemm,
    oracle_gemm_dot_abs,
    oracle_gemv,
    oracle_layer_norm,
    oracle_moe_route,
    oracle_quant_cast,
    oracle_rms_norm,
    oracle_rope,
    oracle_sdpa,
    oracle_softmax,
)
from conformance.quant_fixtures import (
    dequant_gguf_q4_k,
    dequant_gguf_q5_k,
    dequant_gguf_q6_k,
    dequant_gguf_q8_0,
    dequant_int4,
    dequant_mxfp4,
    encode_gguf_q8_0,
    encode_mxfp4,
    get_golden_quant_fixtures,
)
from tests.test_q2_vertical_slice import REPO_ROOT, _C11IpcDeviceClient, _spawn_devd, _stop_devd

DTYPE_IDS: dict[str, int] = {
    "fp32": 0,
    "bf16": 1,
    "fp16": 2,
    "fp8_e4m3": 3,
    "fp8_e5m2": 4,
    "int8": 5,
    "int4": 6,
    "mxfp4": 7,
    "gguf_q4_k": 8,
    "gguf_q8_0": 9,
    "gguf_q6_k": 10,
    "gguf_q5_k": 11,
    "int32": 12,
    "uint32": 13,
}


def _f32_bits(val: float) -> int:
    """Pack Python float into IEEE 754 binary32 uint32."""
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _setup_ctrl(tmp_path: Path, name: str) -> tuple[subprocess.Popen[str], _C11IpcDeviceClient, _QueueControllerClient, int]:
    """Start C11 uncp-devd, initialize queues, and return (proc, dut, ctrl, ctx_id)."""
    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    sock_path = tmp_path / f"{name}.sock"
    devd = _spawn_devd(sock_path)
    dut = _C11IpcDeviceClient(sock_path, shm_size=8 * 1024 * 1024)
    ctrl = _QueueControllerClient(dut, admin_depth=64)
    ctrl.create_io_pair(qid=1, depth=64)
    cqe = ctrl.exec_cmd(0, opcode=0x05)
    assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return devd, dut, ctrl, int(cqe["result"])


def _alloc_and_h2d(ctrl: _QueueControllerClient, ctx_id: int, cid: int, payload: bytes) -> int:
    """Allocate device buffer and upload payload via OP_DMA_H2D."""
    cqe_a = ctrl.exec_cmd(1, opcode=0x10, cid=cid, ctx_id=ctx_id, length=max(len(payload), 4096))
    assert (cqe_a["sct"], cqe_a["sc"]) == STATUS_SUCCESS
    h = int(cqe_a["result"])
    if payload:
        iova = ctrl.dut.host_mem_alloc(len(payload))
        ctrl.dut.host_mem_write(iova, payload)
        cqe_d = ctrl.exec_cmd(
            1, opcode=0x12, cid=cid + 1, ctx_id=ctx_id, dst_handle=h, src_handle=iova, length=len(payload)
        )
        assert (cqe_d["sct"], cqe_d["sc"]) == STATUS_SUCCESS
    return h


def _d2h(ctrl: _QueueControllerClient, ctx_id: int, cid: int, handle: int, nbytes: int) -> bytes:
    """Download nbytes from device buffer via OP_DMA_D2H."""
    iova = ctrl.dut.host_mem_alloc(nbytes)
    cqe = ctrl.exec_cmd(
        1, opcode=0x13, cid=cid, ctx_id=ctx_id, dst_handle=iova, src_handle=handle, length=nbytes
    )
    assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
    return ctrl.dut.host_mem_read(iova, nbytes)


def test_q3_1_golden_quantization_fixtures_and_live_c11_decode(tmp_path: Path) -> None:
    """Verify independent FP64 dequantizers and live C11 OP_QUANT_CAST + quantized GEMM/GEMV."""
    fixtures = get_golden_quant_fixtures()
    assert np.allclose(dequant_int4(fixtures["int4"]["raw"], 8, 0.25), fixtures["int4"]["expected"], atol=1e-12)
    assert np.allclose(dequant_mxfp4(fixtures["mxfp4"]["raw"], 2), fixtures["mxfp4"]["expected"], atol=1e-12)
    assert np.allclose(dequant_gguf_q8_0(fixtures["gguf_q8_0"]["raw"], 1), fixtures["gguf_q8_0"]["expected"], atol=1e-12)
    assert np.allclose(dequant_gguf_q4_k(fixtures["gguf_q4_k"]["raw"], 1), fixtures["gguf_q4_k"]["expected"], atol=1e-12)
    assert np.allclose(dequant_gguf_q5_k(fixtures["gguf_q5_k"]["raw"], 1), fixtures["gguf_q5_k"]["expected"], atol=1e-12)
    assert np.allclose(dequant_gguf_q6_k(fixtures["gguf_q6_k"]["raw"], 1), fixtures["gguf_q6_k"]["expected"], atol=1e-12)

    devd, dut, ctrl, ctx_id = _setup_ctrl(tmp_path, "q3_quant")
    try:
        cid = 10
        for name, fx in fixtures.items():
            raw = fx["raw"]
            elems = int(fx["num_elems"])
            scale = float(fx["scale"])
            hx = _alloc_and_h2d(ctrl, ctx_id, cid, raw)
            hy = _alloc_and_h2d(ctrl, ctx_id, cid + 2, b"")
            cqe = ctrl.exec_cmd(1, 
                    opcode=0x2B,
                    cid=cid + 4,
                    ctx_id=ctx_id,
                    dst_handle=hy,
                    src_handle=hx,
                    cdw10=elems,
                    cdw11=DTYPE_IDS[name],
                    cdw12=DTYPE_IDS["fp32"],
                    cdw13=_f32_bits(scale),
                    cdw14=1,
            )
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS, f"{name} decode failed: {cqe}"
            actual = np.frombuffer(_d2h(ctrl, ctx_id, cid + 5, hy, elems * 4), dtype=np.float32)
            tol = check_conformance_tolerance(actual, fx["expected"], op_class="elementwise", out_dtype="fp32")
            assert tol["passed"], f"Live C11 decode mismatch for {name}: {tol}"
            cid += 10

        rng = np.random.default_rng(7)
        for qname in ("gguf_q8_0", "gguf_q4_k", "gguf_q5_k", "gguf_q6_k", "mxfp4"):
            fx = fixtures[qname]
            k_dim = int(fx["num_elems"])
            n_dim = 2
            a_mat = rng.uniform(-1.5, 1.5, size=(1, k_dim)).astype(np.float32)
            b_bytes = fx["raw"] * n_dim
            b_deq = np.vstack([fx["expected"], fx["expected"]])
            ha = _alloc_and_h2d(ctrl, ctx_id, cid, a_mat.tobytes())
            hb = _alloc_and_h2d(ctrl, ctx_id, cid + 2, b_bytes)
            hy = _alloc_and_h2d(ctrl, ctx_id, cid + 4, b"")
            cdw13 = DTYPE_IDS["fp32"] | (DTYPE_IDS["fp32"] << 8) | (DTYPE_IDS[qname] << 16) | (DTYPE_IDS["fp32"] << 24)
            cqe = ctrl.exec_cmd(1, 
                    opcode=0x21,
                    cid=cid + 6,
                    ctx_id=ctx_id,
                    dst_handle=hy,
                    src_handle=ha,
                    param_addr=hb,
                    cdw10=1,
                    cdw11=n_dim,
                    cdw12=k_dim,
                    cdw13=cdw13,
                    cdw14=_f32_bits(1.0),
                    cdw15=0x2,
            )
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            actual = np.frombuffer(_d2h(ctrl, ctx_id, cid + 7, hy, n_dim * 4), dtype=np.float32).reshape((1, n_dim))
            expected = oracle_gemv(a_mat, b_deq, trans_b=True, out_dtype="fp32")
            dot_abs = oracle_gemm_dot_abs(a_mat, b_deq, trans_b=True)
            tol = check_conformance_tolerance(
                actual, expected, op_class="reduction", out_dtype="fp32", k_dim=k_dim, dot_abs=dot_abs, quantized_inputs=True
            )
            assert tol["passed"], f"Quantized GEMV {qname} mismatch: {tol}"
            cid += 10

        vec = rng.normal(0.0, 1.0, size=64).astype(np.float32)
        hx = _alloc_and_h2d(ctrl, ctx_id, cid, vec.tobytes())
        hq8 = _alloc_and_h2d(ctrl, ctx_id, cid + 2, b"")
        hmxfp4 = _alloc_and_h2d(ctrl, ctx_id, cid + 4, b"")
        cqe_q8 = ctrl.exec_cmd(1, opcode=0x2B, cid=cid + 6, ctx_id=ctx_id, dst_handle=hq8, src_handle=hx, cdw10=64, cdw11=0, cdw12=DTYPE_IDS["gguf_q8_0"], cdw13=_f32_bits(1.0), cdw14=1)
        cqe_mx = ctrl.exec_cmd(1, opcode=0x2B, cid=cid + 7, ctx_id=ctx_id, dst_handle=hmxfp4, src_handle=hx, cdw10=64, cdw11=0, cdw12=DTYPE_IDS["mxfp4"], cdw13=_f32_bits(1.0), cdw14=1)
        assert (cqe_q8["sct"], cqe_q8["sc"]) == STATUS_SUCCESS
        assert (cqe_mx["sct"], cqe_mx["sc"]) == STATUS_SUCCESS
        q8_rec = dequant_gguf_q8_0(_d2h(ctrl, ctx_id, cid + 8, hq8, 68), 2)
        mx_rec = dequant_mxfp4(_d2h(ctrl, ctx_id, cid + 9, hmxfp4, 34), 2)
        assert np.linalg.norm(q8_rec - vec) / np.linalg.norm(vec) <= 0.065
        assert np.linalg.norm(mx_rec - vec) / np.linalg.norm(vec) <= 0.25
        assert np.allclose(dequant_gguf_q8_0(encode_gguf_q8_0(vec), 2), q8_rec, atol=1e-5)
        assert np.allclose(dequant_mxfp4(encode_mxfp4(vec), 2), mx_rec, atol=1e-5)
    finally:
        ctrl.dut.close()
        _stop_devd(devd)


def test_q3_2_all_standalone_operators_live_c11(tmp_path: Path) -> None:
    """Verify all standalone UNCP_LLM_V1 ops and MEM_COPY/FILL against FP64 oracles."""
    devd, dut, ctrl, ctx_id = _setup_ctrl(tmp_path, "q3_ops")
    try:
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 2.0, size=(3, 16)).astype(np.float32)
        w = rng.uniform(0.5, 1.5, size=16).astype(np.float32)
        b = rng.uniform(-0.5, 0.5, size=16).astype(np.float32)
        hx = _alloc_and_h2d(ctrl, ctx_id, 20, x.tobytes())
        hw = _alloc_and_h2d(ctrl, ctx_id, 22, w.tobytes())
        hb = _alloc_and_h2d(ctrl, ctx_id, 24, b.tobytes())
        hy = _alloc_and_h2d(ctrl, ctx_id, 26, b"")

        cqe = ctrl.exec_cmd(1, opcode=0x22, cid=28, ctx_id=ctx_id, dst_handle=hy, src_handle=hx, param_addr=hw, cdw10=3, cdw11=16, cdw12=_f32_bits(1e-5), cdw13=0, cdw14=0x2)
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        rms_act = np.frombuffer(_d2h(ctrl, ctx_id, 29, hy, x.nbytes), dtype=np.float32).reshape(x.shape)
        rms_exp = oracle_rms_norm(x, weight=w, eps=1e-5, unit_offset_gemma=True)
        assert check_conformance_tolerance(rms_act, rms_exp, op_class="elementwise", out_dtype="fp32")["passed"]

        cqe = ctrl.exec_cmd(1, opcode=0x23, cid=30, ctx_id=ctx_id, dst_handle=hy, src_handle=hx, param_addr=hb, cdw10=3, cdw11=16, cdw12=_f32_bits(1e-5), cdw13=0, cdw14=0x1)
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        ln_act = np.frombuffer(_d2h(ctrl, ctx_id, 31, hy, x.nbytes), dtype=np.float32).reshape(x.shape)
        ln_exp = oracle_layer_norm(x, weight=None, bias=b, eps=1e-5)
        assert check_conformance_tolerance(ln_act, ln_exp, op_class="elementwise", out_dtype="fp32")["passed"]

        xr = rng.normal(0.0, 1.0, size=(2, 4, 8)).astype(np.float32)
        hxr = _alloc_and_h2d(ctrl, ctx_id, 32, xr.tobytes())
        for neox in (False, True):
            cqe = ctrl.exec_cmd(1, 
                    opcode=0x24,
                    cid=34,
                    ctx_id=ctx_id,
                    dst_handle=hxr,
                    src_handle=hxr,
                    cdw10=2,
                    cdw11=4,
                    cdw12=8,
                    cdw13=_f32_bits(10000.0),
                    cdw14=5,
                    cdw15=(6 << 16) | (1 if neox else 0)
            )
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            xr_act = np.frombuffer(_d2h(ctrl, ctx_id, 35, hxr, xr.nbytes), dtype=np.float32).reshape(xr.shape)
            xr_exp = oracle_rope(xr, theta=10000.0, rotary_dim=6, pos_offset=5, neox_style=neox)
            assert check_conformance_tolerance(xr_act, xr_exp, op_class="elementwise", out_dtype="fp32")["passed"]
            xr = xr_act

        xa = rng.normal(0.0, 1.5, size=32).astype(np.float32)
        xu = rng.normal(0.0, 1.5, size=32).astype(np.float32)
        hxa = _alloc_and_h2d(ctrl, ctx_id, 36, xa.tobytes())
        hxu = _alloc_and_h2d(ctrl, ctx_id, 38, xu.tobytes())
        for act_t in (ACT_SILU, ACT_GELU_EXACT, ACT_GELU_TANH, ACT_RELU, ACT_SWIGLU_GATED, ACT_GEGLU_GATED):
            cqe = ctrl.exec_cmd(1, opcode=0x26, cid=40, ctx_id=ctx_id, dst_handle=hy, src_handle=hxa, param_addr=hxu, cdw10=32, cdw11=act_t, cdw12=0)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            act_out = np.frombuffer(_d2h(ctrl, ctx_id, 41, hy, 128), dtype=np.float32)
            act_exp = oracle_act(xa, act_t, up=xu)
            assert check_conformance_tolerance(act_out, act_exp, op_class="elementwise", out_dtype="fp32")["passed"]

        sm_in = np.array([[1.0, 2.0, -1.0, 0.5], [-np.inf, -np.inf, -np.inf, -np.inf]], dtype=np.float32)
        hsm = _alloc_and_h2d(ctrl, ctx_id, 42, sm_in.tobytes())
        for log_sm in (0, 1):
            cqe = ctrl.exec_cmd(1, opcode=0x27, cid=44, ctx_id=ctx_id, dst_handle=hy, src_handle=hsm, cdw10=2, cdw11=4, cdw12=0, cdw13=log_sm)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            sm_out = np.frombuffer(_d2h(ctrl, ctx_id, 45, hy, 32), dtype=np.float32).reshape((2, 4))
            sm_exp = oracle_softmax(sm_in, log_softmax=bool(log_sm))
            assert check_conformance_tolerance(sm_out, sm_exp, op_class="elementwise", out_dtype="fp32")["passed"]

        tbl = rng.normal(0.0, 1.0, size=(8, 32)).astype(np.float32)
        ids = np.array([3, 0, 7], dtype=np.int32)
        htbl = _alloc_and_h2d(ctrl, ctx_id, 46, encode_gguf_q8_0(tbl))
        hids = _alloc_and_h2d(ctrl, ctx_id, 48, ids.tobytes())
        cqe = ctrl.exec_cmd(1, opcode=0x28, cid=50, ctx_id=ctx_id, dst_handle=hy, src_handle=hids, param_addr=htbl, cdw10=3, cdw11=32, cdw12=8, cdw13=DTYPE_IDS["gguf_q8_0"])
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        emb_out = np.frombuffer(_d2h(ctrl, ctx_id, 51, hy, 3 * 32 * 4), dtype=np.float32).reshape((3, 32))
        tbl_deq = dequant_gguf_q8_0(encode_gguf_q8_0(tbl), 8).reshape((8, 32))
        assert check_conformance_tolerance(emb_out, oracle_embed_lookup(ids, tbl_deq), op_class="elementwise", out_dtype="fp32")["passed"]

        ia = np.array([-2147483648, 15, -9, 100], dtype=np.int32)
        ib = np.array([-1, 0, 2, -5], dtype=np.int32)
        hia = _alloc_and_h2d(ctrl, ctx_id, 52, ia.tobytes())
        hib = _alloc_and_h2d(ctrl, ctx_id, 54, ib.tobytes())
        for subop in (SUBOP_ADD, SUBOP_SUB, SUBOP_MUL, SUBOP_SCALE, SUBOP_DIV, SUBOP_MAX, SUBOP_MIN):
            cqe = ctrl.exec_cmd(1, 
                    opcode=0x29,
                    cid=56,
                    ctx_id=ctx_id,
                    dst_handle=hy,
                    src_handle=hia,
                    param_addr=hib,
                    cdw10=4,
                    cdw11=subop,
                    cdw12=DTYPE_IDS["int32"] | (DTYPE_IDS["int32"] << 8),
                    cdw13=3,
            )
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            el_out = np.frombuffer(_d2h(ctrl, ctx_id, 57, hy, 16), dtype=np.int32)
            el_exp = oracle_elemwise(ia, ib, subop=subop, scalar=3, out_dtype="int32", is_integer=True)
            assert np.array_equal(el_out, el_exp)

        ua = np.array([0xFFFFFFFF, 0x80000001, 15, 100], dtype=np.uint32)
        ub = np.array([0xFFFFFFFF, 2, 0, 5], dtype=np.uint32)
        hua = _alloc_and_h2d(ctrl, ctx_id, 252, ua.tobytes())
        hub = _alloc_and_h2d(ctrl, ctx_id, 254, ub.tobytes())
        for subop in (SUBOP_MUL, SUBOP_SCALE, SUBOP_DIV, SUBOP_ADD, SUBOP_SUB):
            cqe = ctrl.exec_cmd(
                1,
                opcode=0x29,
                cid=256,
                ctx_id=ctx_id,
                dst_handle=hy,
                src_handle=hua,
                param_addr=hub,
                cdw10=4,
                cdw11=subop,
                cdw12=DTYPE_IDS["uint32"] | (DTYPE_IDS["uint32"] << 8),
                cdw13=0x80000000,
            )
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            u_out = np.frombuffer(_d2h(ctrl, ctx_id, 257, hy, 16), dtype=np.uint32)
            u_exp = oracle_elemwise(ua, ub, subop=subop, scalar=0x80000000, out_dtype="uint32", is_integer=True)
            assert np.array_equal(u_out, u_exp)

        f_nan = np.array([1.0, float("nan"), -5.0, 2.0], dtype=np.float32)
        f_b = np.array([2.0, 3.0, float("nan"), -1.0], dtype=np.float32)
        hfn = _alloc_and_h2d(ctrl, ctx_id, 258, f_nan.tobytes())
        hfb = _alloc_and_h2d(ctrl, ctx_id, 260, f_b.tobytes())
        for subop in (SUBOP_MAX, SUBOP_MIN):
            cqe = ctrl.exec_cmd(1, opcode=0x29, cid=262, ctx_id=ctx_id, dst_handle=hy, src_handle=hfn, param_addr=hfb, cdw10=4, cdw11=subop, cdw12=0)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            fn_out = np.frombuffer(_d2h(ctrl, ctx_id, 263, hy, 16), dtype=np.float32)
            fn_exp = oracle_elemwise(f_nan, f_b, subop=subop, out_dtype="fp32")
            assert check_conformance_tolerance(fn_out, fn_exp, op_class="elementwise", out_dtype="fp32")["passed"]

        cqe_rms_ip = ctrl.exec_cmd(1, opcode=0x22, cid=250, ctx_id=ctx_id, dst_handle=hx, src_handle=hx, cdw10=3, cdw11=16, cdw12=_f32_bits(1e-5), cdw13=0, cdw14=0x1)
        assert (cqe_rms_ip["sct"], cqe_rms_ip["sc"]) == STATUS_SUCCESS
        cqe_sm_ip = ctrl.exec_cmd(1, opcode=0x27, cid=251, ctx_id=ctx_id, dst_handle=hx, src_handle=hx, cdw10=3, cdw11=16, cdw12=0, cdw13=0)
        assert (cqe_sm_ip["sct"], cqe_sm_ip["sc"]) == STATUS_SUCCESS

        cqe_fill = ctrl.exec_cmd(1, opcode=0x15, cid=58, ctx_id=ctx_id, dst_handle=hy, param_addr=0, length=16, cdw10=0xDEADBEEF)
        assert (cqe_fill["sct"], cqe_fill["sc"]) == STATUS_SUCCESS
        cqe_cp = ctrl.exec_cmd(1, opcode=0x14, cid=59, ctx_id=ctx_id, dst_handle=hx, src_handle=hy, length=16, cdw10=64, cdw12=0)
        assert (cqe_cp["sct"], cqe_cp["sc"]) == STATUS_SUCCESS
        assert _d2h(ctrl, ctx_id, 60, hx, 80)[64:80] == struct.pack("<I", 0xDEADBEEF) * 4
    finally:
        ctrl.dut.close()
        _stop_devd(devd)


def test_q3_3_condition_aware_bounds_exceptional_values_and_oracles(tmp_path: Path) -> None:
    """Verify Higham condition-aware bounds, NaN/Inf/FP8 behavior, and SDPA/MoE FP64 oracles."""
    devd, dut, ctrl, ctx_id = _setup_ctrl(tmp_path, "q3_acc")
    try:
        a = np.array([[1e6, 0.125, -1e6, 0.25]], dtype=np.float32)
        b = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
        ha = _alloc_and_h2d(ctrl, ctx_id, 70, a.tobytes())
        hb = _alloc_and_h2d(ctrl, ctx_id, 72, b.tobytes())
        hy = _alloc_and_h2d(ctrl, ctx_id, 74, b"")
        cqe = ctrl.exec_cmd(1, opcode=0x20, cid=76, ctx_id=ctx_id, dst_handle=hy, src_handle=ha, param_addr=hb, cdw10=1, cdw11=1, cdw12=4, cdw13=0, cdw14=_f32_bits(1.0), cdw15=0x2)
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        actual = np.frombuffer(_d2h(ctrl, ctx_id, 77, hy, 4), dtype=np.float32).reshape((1, 1))
        expected = oracle_gemm(a, b, trans_b=True, out_dtype="fp32")
        dot_abs = oracle_gemm_dot_abs(a, b, trans_b=True)
        assert check_conformance_tolerance(actual, expected, op_class="reduction", out_dtype="fp32", k_dim=4, dot_abs=dot_abs)["passed"]
        assert not check_conformance_tolerance(actual + 5.0, expected, op_class="reduction", out_dtype="fp32", k_dim=4, dot_abs=dot_abs)["passed"]

        ext = np.array([600.0, -600.0, 1.5, float("nan")], dtype=np.float32)
        hext = _alloc_and_h2d(ctrl, ctx_id, 78, ext.tobytes())
        cqe_sat = ctrl.exec_cmd(1, opcode=0x2B, cid=80, ctx_id=ctx_id, dst_handle=hy, src_handle=hext, cdw10=4, cdw11=0, cdw12=DTYPE_IDS["fp8_e4m3"], cdw13=_f32_bits(1.0), cdw14=1)
        assert (cqe_sat["sct"], cqe_sat["sc"]) == STATUS_SUCCESS
        raw_e4 = _d2h(ctrl, ctx_id, 81, hy, 4)
        assert raw_e4[0] == 0x7E and raw_e4[1] == 0xFE and (raw_e4[3] & 0x7F) == 0x7F

        cqe_nosat = ctrl.exec_cmd(1, opcode=0x2B, cid=82, ctx_id=ctx_id, dst_handle=hy, src_handle=hext, cdw10=4, cdw11=0, cdw12=DTYPE_IDS["fp8_e4m3"], cdw13=_f32_bits(1.0), cdw14=0)
        assert (cqe_nosat["sct"], cqe_nosat["sc"]) == STATUS_SUCCESS
        raw_e4_ns = _d2h(ctrl, ctx_id, 83, hy, 4)
        assert (raw_e4_ns[0] & 0x7F) == 0x7F and (raw_e4_ns[1] & 0x7F) == 0x7F

        mxfp4_nan = bytes([0xFF] + [0x00] * 16)
        hmxn = _alloc_and_h2d(ctrl, ctx_id, 84, mxfp4_nan)
        cqe_mxn = ctrl.exec_cmd(1, opcode=0x2B, cid=86, ctx_id=ctx_id, dst_handle=hy, src_handle=hmxn, cdw10=32, cdw11=DTYPE_IDS["mxfp4"], cdw12=0, cdw13=_f32_bits(1.0))
        assert (cqe_mxn["sct"], cqe_mxn["sc"]) == STATUS_SUCCESS
        mxn_out = np.frombuffer(_d2h(ctrl, ctx_id, 87, hy, 128), dtype=np.float32)
        assert np.all(np.isnan(mxn_out))

        vals = np.array([1.25, -3.5, 0.0, 65000.0, -65000.0, 1e-6, -0.125, 42.0], dtype=np.float32)
        hv = _alloc_and_h2d(ctrl, ctx_id, 88, vals.tobytes())
        for dt_name in ("fp16", "bf16"):
            hq = _alloc_and_h2d(ctrl, ctx_id, 90, b"")
            cqe_c = ctrl.exec_cmd(1, opcode=0x2B, cid=92, ctx_id=ctx_id, dst_handle=hq, src_handle=hv, cdw10=8, cdw11=0, cdw12=DTYPE_IDS[dt_name], cdw13=_f32_bits(1.0), cdw14=1)
            assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
            cqe_b = ctrl.exec_cmd(1, opcode=0x2B, cid=93, ctx_id=ctx_id, dst_handle=hy, src_handle=hq, cdw10=8, cdw11=DTYPE_IDS[dt_name], cdw12=0, cdw13=_f32_bits(1.0), cdw14=1)
            assert (cqe_b["sct"], cqe_b["sc"]) == STATUS_SUCCESS
            back = np.frombuffer(_d2h(ctrl, ctx_id, 94, hy, 32), dtype=np.float32)
            exp_c = oracle_quant_cast(vals, "fp32", dt_name)
            assert check_conformance_tolerance(back, exp_c, op_class="elementwise", out_dtype=dt_name)["passed"]

        cqe_e5_sat = ctrl.exec_cmd(1, opcode=0x2B, cid=95, ctx_id=ctx_id, dst_handle=hy, src_handle=hv, cdw10=8, cdw11=0, cdw12=DTYPE_IDS["fp8_e5m2"], cdw13=_f32_bits(1.0), cdw14=1)
        assert (cqe_e5_sat["sct"], cqe_e5_sat["sc"]) == STATUS_SUCCESS
        e5_sat = _d2h(ctrl, ctx_id, 96, hy, 8)
        assert e5_sat[3] == 0x7B and e5_sat[4] == 0xFB

        cqe_e5_inf = ctrl.exec_cmd(1, opcode=0x2B, cid=97, ctx_id=ctx_id, dst_handle=hy, src_handle=hv, cdw10=8, cdw11=0, cdw12=DTYPE_IDS["fp8_e5m2"], cdw13=_f32_bits(1.0), cdw14=0)
        assert (cqe_e5_inf["sct"], cqe_e5_inf["sc"]) == STATUS_SUCCESS
        e5_inf = _d2h(ctrl, ctx_id, 98, hy, 8)
        assert e5_inf[3] == 0x7C and e5_inf[4] == 0xFC

        sub_actual = np.array([0.0], dtype=np.float32)
        sub_exp = np.array([5e-5], dtype=np.float16)
        assert check_conformance_tolerance(sub_actual, sub_exp, op_class="elementwise", out_dtype="fp16", ftz_subnormals=True)["passed"]
    finally:
        ctrl.dut.close()
        _stop_devd(devd)

    rng = np.random.default_rng(99)
    q = rng.normal(0.0, 1.0, size=(1, 2, 4, 16)).astype(np.float32)
    k = rng.normal(0.0, 1.0, size=(1, 3, 2, 16)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(1, 3, 2, 8)).astype(np.float32)
    sdpa_out = oracle_sdpa(q, k, v, causal=True, seq_pos=1)
    assert sdpa_out.shape == (1, 2, 4, 8)
    assert np.all(np.isfinite(sdpa_out))

    ties = np.array([[1.0, 1.0, 0.5, 1.0]], dtype=np.float32)
    w_moe, idx_moe = oracle_moe_route(ties, top_k=2, renorm=True, sigmoid_gate=False)
    assert list(idx_moe[0]) == [0, 1]
    assert math.isclose(float(np.sum(w_moe[0])), 1.0, rel_tol=1e-5)


def test_q3_4_stride_inplace_and_negative_contracts(tmp_path: Path) -> None:
    """Verify stride-aware in-place validation and live C11 negative parameter rejections."""
    base = {"buf_handle": 1, "byte_offset": 0, "dtype": "fp32", "rank": 2, "dims": [4, 8], "strides": [32, 4]}
    assert check_inplace_layout_compatible(base, base)[0]
    diff_stride = {**base, "strides": [64, 4]}
    assert not check_inplace_layout_compatible(base, diff_stride)[0]
    self_alias = {**base, "strides": [0, 4]}
    assert not check_inplace_layout_compatible(self_alias, self_alias)[0]
    overlap_stride = {**base, "strides": [16, 4]}
    assert not check_inplace_layout_compatible(overlap_stride, overlap_stride)[0]

    devd, dut, ctrl, ctx_id = _setup_ctrl(tmp_path, "q3_neg")
    try:
        hx = _alloc_and_h2d(ctrl, ctx_id, 90, np.ones(64, dtype=np.float32).tobytes())
        hy = _alloc_and_h2d(ctrl, ctx_id, 92, b"")
        bad_cases = [
            {"opcode": 0x25, "cid": 94, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx},
            {"opcode": 0x2A, "cid": 95, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx},
            {"opcode": 0x20, "cid": 196, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx, "param_addr": hx, "cdw10": 2, "cdw11": 4, "cdw12": 4, "cdw14": _f32_bits(float("nan"))},
            {"opcode": 0x20, "cid": 197, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx, "param_addr": hx, "cdw10": 2, "cdw11": 4, "cdw12": 4, "cdw14": _f32_bits(1.0), "cdw15": 0x4},
            {"opcode": 0x26, "cid": 198, "ctx_id": ctx_id, "dst_handle": hx, "src_handle": hx, "param_addr": hx, "cdw10": 4, "cdw11": ACT_SWIGLU_GATED},
            {"opcode": 0x21, "cid": 96, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx, "param_addr": hx, "cdw10": 2, "cdw11": 4, "cdw12": 4, "cdw14": _f32_bits(1.0)},
            {"opcode": 0x22, "cid": 97, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx, "cdw10": 2, "cdw11": 4, "cdw12": _f32_bits(-1e-5), "cdw14": 0x1},
            {"opcode": 0x24, "cid": 98, "ctx_id": ctx_id, "dst_handle": hy, "src_handle": hx, "cdw10": 2, "cdw11": 2, "cdw12": 8, "cdw13": _f32_bits(10000.0), "cdw15": (3 << 16)},
        ]
        for kwargs in bad_cases:
            cqe = ctrl.exec_cmd(1, **kwargs)
            assert (cqe["sct"], cqe["sc"]) == STATUS_INVALID_FIELD

        bad_ids = _alloc_and_h2d(ctrl, ctx_id, 99, np.array([99], dtype=np.int32).tobytes())
        cqe_oob = ctrl.exec_cmd(1, opcode=0x28, cid=101, ctx_id=ctx_id, dst_handle=hy, src_handle=bad_ids, param_addr=hx, cdw10=1, cdw11=4, cdw12=8, cdw13=0)
        assert (cqe_oob["sct"], cqe_oob["sc"]) == STATUS_BOUNDS_VIOLATION

        cqe_unsup = ctrl.exec_cmd(1, opcode=0x2B, cid=102, ctx_id=ctx_id, dst_handle=hy, src_handle=hx, cdw10=256, cdw11=0, cdw12=DTYPE_IDS["gguf_q4_k"], cdw13=_f32_bits(1.0))
        assert (cqe_unsup["sct"], cqe_unsup["sc"]) == STATUS_UNSUPPORTED_OP
        cqe_qsup = ctrl.exec_cmd(0, opcode=0x0C, cid=103, cdw10=0x2B, cdw11=0 | (DTYPE_IDS["gguf_q4_k"] << 8))
        assert (cqe_qsup["sct"], cqe_qsup["sc"]) == STATUS_SUCCESS
        assert cqe_qsup["result"] == 0

        cqe_qsup_gemm = ctrl.exec_cmd(0, opcode=0x0C, cid=104, cdw10=0x20, cdw11=0, cdw12=0)
        assert (cqe_qsup_gemm["sct"], cqe_qsup_gemm["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_gemm["result"] == 0x0B

        cqe_qsup_sdpa = ctrl.exec_cmd(0, opcode=0x0C, cid=105, cdw10=0x25, cdw11=0, cdw12=0)
        assert (cqe_qsup_sdpa["sct"], cqe_qsup_sdpa["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_sdpa["result"] == 0x1B

        cqe_qsup_q8_notb = ctrl.exec_cmd(0, opcode=0x0C, cid=106, cdw10=0x20, cdw11=(DTYPE_IDS["gguf_q8_0"] << 16), cdw12=0)
        assert (cqe_qsup_q8_notb["sct"], cqe_qsup_q8_notb["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_q8_notb["result"] == 0

        cqe_qsup_q8_tb = ctrl.exec_cmd(0, opcode=0x0C, cid=107, cdw10=0x20, cdw11=(DTYPE_IDS["gguf_q8_0"] << 16), cdw12=0x02)
        assert (cqe_qsup_q8_tb["sct"], cqe_qsup_q8_tb["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_q8_tb["result"] == 0x0B

        cqe_qsup_bad_cdw10 = ctrl.exec_cmd(0, opcode=0x0C, cid=108, cdw10=0x0120, cdw11=0, cdw12=0)
        assert (cqe_qsup_bad_cdw10["sct"], cqe_qsup_bad_cdw10["sc"]) == STATUS_INVALID_FIELD
        assert cqe_qsup_bad_cdw10["dnr"] == 1

        cqe_qsup_bad_len = ctrl.exec_cmd(0, opcode=0x0C, cid=109, length=16, cdw10=0x20, cdw11=0, cdw12=0)
        assert (cqe_qsup_bad_len["sct"], cqe_qsup_bad_len["sc"]) == STATUS_INVALID_FIELD
        assert cqe_qsup_bad_len["dnr"] == 1

        cqe_qsup_bad_rope = ctrl.exec_cmd(
            0,
            opcode=0x0C,
            cid=110,
            cdw10=0x24,
            cdw11=(DTYPE_IDS["int32"] << 16),
            cdw12=0x06,
        )
        assert (cqe_qsup_bad_rope["sct"], cqe_qsup_bad_rope["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_bad_rope["result"] == 0

        cqe_qsup_bad_act = ctrl.exec_cmd(0, opcode=0x0C, cid=111, cdw10=0x26, cdw11=0, cdw12=6)
        assert (cqe_qsup_bad_act["sct"], cqe_qsup_bad_act["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_bad_act["result"] == 0

        cqe_qsup_bad_elem = ctrl.exec_cmd(0, opcode=0x0C, cid=112, cdw10=0x29, cdw11=0, cdw12=7)
        assert (cqe_qsup_bad_elem["sct"], cqe_qsup_bad_elem["sc"]) == STATUS_SUCCESS
        assert cqe_qsup_bad_elem["result"] == 0
    finally:
        ctrl.dut.close()
        _stop_devd(devd)


def test_q3_5_quantization_and_operator_mutation_campaign() -> None:
    """Inject representative Q3 defects and assert independent fixtures/oracles catch 100%."""
    fixtures = get_golden_quant_fixtures()

    q4k_mut = dequant_gguf_q4_k(fixtures["gguf_q4_k"]["raw"], 1).copy()
    q4k_mut[128:] += 1.0
    assert not check_conformance_tolerance(q4k_mut.astype(np.float32), fixtures["gguf_q4_k"]["expected"], "elementwise", "fp32")["passed"]

    q5k_mut = dequant_gguf_q5_k(fixtures["gguf_q5_k"]["raw"], 1).copy()
    q5k_mut[0] -= 0.25 * 4 * 16
    assert not check_conformance_tolerance(q5k_mut.astype(np.float32), fixtures["gguf_q5_k"]["expected"], "elementwise", "fp32")["passed"]

    x = np.ones((2, 4), dtype=np.float32)
    w = np.ones(4, dtype=np.float32)
    rms_ref = oracle_rms_norm(x, weight=w, eps=1e-5, unit_offset_gemma=True)
    rms_no_unit = oracle_rms_norm(x, weight=w, eps=1e-5, unit_offset_gemma=False)
    assert not check_conformance_tolerance(rms_no_unit, rms_ref, "elementwise", "fp32")["passed"]

    div_ref = oracle_elemwise(np.array([-2147483648], dtype=np.int32), np.array([-1], dtype=np.int32), subop=SUBOP_DIV, out_dtype="int32", is_integer=True)
    assert int(div_ref[0]) == 2147483647
    assert not check_conformance_tolerance(np.array([-2147483648], dtype=np.int32), div_ref, "elementwise", "int32")["passed"]

    _, moe_idx = oracle_moe_route(np.array([[1.0, 1.0, 1.0]], dtype=np.float32), top_k=2)
    assert list(moe_idx[0]) == [0, 1]
    assert list(moe_idx[0]) != [2, 1]

    from conformance.mutation_suite import run_rope_scaling_mutation_campaign

    rope_muts = run_rope_scaling_mutation_campaign()
    assert len(rope_muts) == 5
    assert all(rope_muts.values()), f"Escaped RoPE scaling mutants: {rope_muts}"


def test_q3_6_fp8_grid_oracle_and_rework_live_branches(tmp_path: Path) -> None:
    """Verify OFP8 grid-rounding oracle, quant divisibility error code, negative INT32 RoPE, and live branches."""
    e4m3_vals = oracle_quant_cast(np.array([0.0, 0.001, 1.0625, 1.1875, 448.0, 600.0], dtype=np.float32), "fp32", "fp8_e4m3", saturate=True)
    assert float(e4m3_vals[2]) == 1.0
    assert float(e4m3_vals[3]) == 1.25
    assert float(e4m3_vals[5]) == 448.0

    e4m3_unsat = oracle_quant_cast(np.array([500.0], dtype=np.float32), "fp32", "fp8_e4m3", saturate=False)
    assert np.isnan(e4m3_unsat[0])

    devd, dut, ctrl, ctx_id = _setup_ctrl(tmp_path, "q3_rework")
    try:
        hx_small = _alloc_and_h2d(ctrl, ctx_id, 1, np.zeros(31, dtype=np.float32).tobytes())
        hy_out = int(ctrl.exec_cmd(1, opcode=0x10, cid=2, ctx_id=ctx_id, length=4096)["result"])
        cqe_ndiv = ctrl.exec_cmd(1, opcode=0x2B, cid=3, ctx_id=ctx_id, dst_handle=hy_out, src_handle=hx_small, cdw10=31, cdw11=0, cdw12=DTYPE_IDS["gguf_q8_0"], cdw13=_f32_bits(1.0))
        assert (cqe_ndiv["sct"], cqe_ndiv["sc"]) == STATUS_INVALID_FIELD

        rng = np.random.default_rng(77)
        x_q8_raw = rng.normal(0.0, 1.0, size=(2, 64)).astype(np.float32)
        x_q8_raw[1] *= 5.0
        q8_blocks = bytearray()
        for row in x_q8_raw:
            q8_blocks.extend(encode_gguf_q8_0(row))
        h_q8 = _alloc_and_h2d(ctrl, ctx_id, 4, bytes(q8_blocks))
        cqe_dq = ctrl.exec_cmd(1, opcode=0x2B, cid=5, ctx_id=ctx_id, dst_handle=hy_out, src_handle=h_q8, cdw10=128, cdw11=DTYPE_IDS["gguf_q8_0"], cdw12=0, cdw13=_f32_bits(1.0))
        assert (cqe_dq["sct"], cqe_dq["sc"]) == STATUS_SUCCESS
        dq_act = np.frombuffer(_d2h(ctrl, ctx_id, 6, hy_out, 128 * 4), dtype=np.float32)
        dq_exp = dequant_gguf_q8_0(bytes(q8_blocks), 4).astype(np.float32)
        assert check_conformance_tolerance(dq_act, dq_exp, "elementwise", "fp32")["passed"]

        rope_x = rng.normal(0.0, 1.0, size=(1, 2, 1, 4)).astype(np.float32)
        pos_ids = np.array([-3, 2], dtype=np.int32)
        h_rx = _alloc_and_h2d(ctrl, ctx_id, 7, rope_x.tobytes())
        h_pids = _alloc_and_h2d(ctrl, ctx_id, 8, pos_ids.tobytes())
        cqe_rope = ctrl.exec_cmd(
            1, opcode=0x24, cid=9, ctx_id=ctx_id, dst_handle=hy_out, src_handle=h_rx, param_addr=h_pids,
            cdw10=2, cdw11=1, cdw12=4, cdw13=_f32_bits(10000.0), cdw14=0, cdw15=0x02,
        )
        assert (cqe_rope["sct"], cqe_rope["sc"]) == STATUS_SUCCESS
        rope_act = np.frombuffer(_d2h(ctrl, ctx_id, 10, hy_out, rope_x.nbytes), dtype=np.float32).reshape(rope_x.shape)
        rope_exp = oracle_rope(rope_x, theta=10000.0, pos_ids=pos_ids.reshape(1, 2), neox_style=False, out_dtype="fp32")
        assert check_conformance_tolerance(rope_act, rope_exp, "elementwise", "fp32")["passed"]

        rms_x = rng.normal(0.0, 1.0, size=(2, 4)).astype(np.float32)
        rms_w = np.array([1.5, -0.5, 0.25, 2.0], dtype=np.float32)
        h_rmsx = _alloc_and_h2d(ctrl, ctx_id, 11, rms_x.tobytes())
        h_rmsw = _alloc_and_h2d(ctrl, ctx_id, 12, rms_w.tobytes())
        cqe_rms = ctrl.exec_cmd(
            1, opcode=0x22, cid=13, ctx_id=ctx_id, dst_handle=hy_out, src_handle=h_rmsx, param_addr=h_rmsw,
            cdw10=2, cdw11=4, cdw12=_f32_bits(1e-5), cdw13=0, cdw14=0,
        )
        assert (cqe_rms["sct"], cqe_rms["sc"]) == STATUS_SUCCESS
        rms_act = np.frombuffer(_d2h(ctrl, ctx_id, 14, hy_out, rms_x.nbytes), dtype=np.float32).reshape(rms_x.shape)
        rms_exp = oracle_rms_norm(rms_x, weight=rms_w, eps=1e-5, unit_offset_gemma=False, out_dtype="fp32")
        assert check_conformance_tolerance(rms_act, rms_exp, "elementwise", "fp32")["passed"]

        cqe_ln = ctrl.exec_cmd(
            1, opcode=0x23, cid=15, ctx_id=ctx_id, dst_handle=hy_out, src_handle=h_rmsx, param_addr=h_rmsw,
            cdw10=2, cdw11=4, cdw12=_f32_bits(1e-5), cdw13=0, cdw14=0x02,
        )
        assert (cqe_ln["sct"], cqe_ln["sc"]) == STATUS_SUCCESS
        ln_act = np.frombuffer(_d2h(ctrl, ctx_id, 16, hy_out, rms_x.nbytes), dtype=np.float32).reshape(rms_x.shape)
        ln_exp = oracle_layer_norm(rms_x, weight=rms_w, bias=None, eps=1e-5, out_dtype="fp32")
        assert check_conformance_tolerance(ln_act, ln_exp, "elementwise", "fp32")["passed"]

        ua = np.array([1, 4000000000, 17], dtype=np.uint32)
        ub = np.array([5, 123, 17], dtype=np.uint32)
        h_ua = _alloc_and_h2d(ctrl, ctx_id, 17, ua.tobytes())
        h_ub = _alloc_and_h2d(ctrl, ctx_id, 18, ub.tobytes())
        dt_u32 = DTYPE_IDS["uint32"] | (DTYPE_IDS["uint32"] << 8)
        for subop in (SUBOP_MAX, SUBOP_MIN):
            cqe_u = ctrl.exec_cmd(
                1, opcode=0x29, cid=19 + subop, ctx_id=ctx_id, dst_handle=hy_out, src_handle=h_ua, param_addr=h_ub,
                cdw10=3, cdw11=subop, cdw12=dt_u32, cdw13=0,
            )
            assert (cqe_u["sct"], cqe_u["sc"]) == STATUS_SUCCESS
            u_act = np.frombuffer(_d2h(ctrl, ctx_id, 30 + subop, hy_out, ua.nbytes), dtype=np.uint32)
            u_exp = oracle_elemwise(ua, ub, subop=subop, out_dtype="uint32", is_integer=True)
            assert np.array_equal(u_act, u_exp)

        ma = rng.normal(0.0, 1.0, size=(3, 16)).astype(np.float32)
        mb = rng.normal(0.0, 1.0, size=(5, 16)).astype(np.float32)
        h_ma = _alloc_and_h2d(ctrl, ctx_id, 40, ma.tobytes())
        h_mb = _alloc_and_h2d(ctrl, ctx_id, 41, mb.tobytes())
        cqe_gm = ctrl.exec_cmd(
            1, opcode=0x20, cid=42, ctx_id=ctx_id, dst_handle=hy_out, src_handle=h_ma, param_addr=h_mb,
            cdw10=3, cdw11=5, cdw12=16, cdw13=0, cdw14=_f32_bits(1.0), cdw15=0x02,
        )
        assert (cqe_gm["sct"], cqe_gm["sc"]) == STATUS_SUCCESS
        gm_act = np.frombuffer(_d2h(ctrl, ctx_id, 43, hy_out, 3 * 5 * 4), dtype=np.float32).reshape((3, 5))
        gm_exp = oracle_gemm(ma, mb, alpha=1.0, trans_a=False, trans_b=True, out_dtype="fp32")
        dot_abs = oracle_gemm_dot_abs(ma, mb, alpha=1.0, trans_a=False, trans_b=True)
        assert check_conformance_tolerance(gm_act, gm_exp, "reduction", "fp32", k_dim=16, dot_abs=dot_abs)["passed"]
    finally:
        dut.close()
        _stop_devd(devd)
