"""Work Package C0 tests: UNCP v0.3 ABI, parameterized RoPE scaling, negative checks, and model audit."""

from __future__ import annotations

import math
import os
import socket
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from conformance.abi_spec import (
    BAR0_OFFSETS,
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    DTYPE_FP8_E4M3,
    DTYPE_FP8_E5M2,
    DTYPE_INT32,
    DTYPE_UINT32,
    GRAPH_MAGIC,
    OP_ADMIN_IDENTIFY,
    OP_ADMIN_QUERY_OP_CAPS,
    OP_GRAPH_COMPILE,
    OP_GRAPH_DESTROY,
    OP_GRAPH_EXEC,
    OP_MEM_FREE,
    OP_ROPE,
    ROPE_CAP_SCALE_FREQ_FACTORS,
    ROPE_CAP_SCALE_LINEAR,
    ROPE_CAP_SCALE_LLAMA3,
    ROPE_CAP_SCALE_NTK,
    ROPE_CAP_SCALE_YARN,
    ROPE_FLAG_NEOX,
    ROPE_FLAG_POS_IDS,
    ROPE_FLAG_SCALED,
    ROPE_SCALE_FREQ_FACTORS,
    ROPE_SCALE_LINEAR,
    ROPE_SCALE_LLAMA3,
    ROPE_SCALE_MAGIC,
    ROPE_SCALE_NONE,
    ROPE_SCALE_NTK,
    ROPE_SCALE_YARN,
    SPEC_VERSION_0_2,
    SPEC_VERSION_0_3,
    STATUS_INVALID_FIELD,
    STATUS_SUCCESS,
    STRUCT_SPECS,
    UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT,
    UNCP_GRAPH_HDR_LAYOUT,
    UNCP_GRAPH_NODE_LAYOUT,
    UNCP_ROPE_SCALE_PARAMS_LAYOUT,
    UNCP_SEQ_EXEC_DESC_LAYOUT,
    VSEC_MAGIC,
    verify_c11_abi_with_gcc,
)
from conformance.golden_fixtures import build_hf_rope_golden_vectors
from conformance.harness import _QueueControllerClient
from conformance.model_audit import MODEL_CONFIGS, audit_model_against_caps, decode_op_cap_desc
from conformance.mutation_suite import run_rope_scaling_mutation_campaign
from conformance.numerical_oracles import (
    check_conformance_tolerance,
    oracle_rope_scaled,
    yarn_attn_factor,
)
from tests.test_q2_vertical_slice import REPO_ROOT, _C11IpcDeviceClient, _spawn_devd, _stop_devd
from tests.test_q4_dynamic_graphs import _alloc_h2d, _crc32c, _d2h, _f32_bits, _setup, _tensor_desc

_DTYPE_SPECS: tuple[tuple[str, int, str, int], ...] = (
    ("fp32", DTYPE_FP32, "fp32", 4),
    ("fp16", DTYPE_FP16, "fp16", 2),
    ("bf16", DTYPE_BF16, "bf16", 2),
    ("fp8_e4m3", DTYPE_FP8_E4M3, "fp8_e4m3", 1),
    ("fp8_e5m2", DTYPE_FP8_E5M2, "fp8_e5m2", 1),
)


def _encode_tensor_bytes(arr_f32: np.ndarray, dtype_name: str) -> bytes:
    """Encode an FP32 array into UNCP wire bytes for FP32, FP16, BF16, FP8_E4M3, or FP8_E5M2."""
    if dtype_name == "fp32":
        return arr_f32.astype("<f4").tobytes()
    if dtype_name == "fp16":
        return arr_f32.astype("<f2").tobytes()
    if dtype_name == "bf16":
        u32 = arr_f32.astype("<f4").view(np.uint32)
        lsb = (u32 >> 16) & 1
        rounded = u32 + np.uint32(0x7FFF) + lsb
        return (rounded >> 16).astype("<u2").tobytes()
    if dtype_name in ("fp8_e4m3", "fp8_e5m2"):
        out = bytearray()
        for val in arr_f32.reshape(-1):
            fv = float(val)
            if math.isnan(fv):
                out.append(0x7F if dtype_name == "fp8_e4m3" else 0x7E)
                continue
            sign = 0x80 if math.copysign(1.0, fv) < 0.0 else 0x00
            av = abs(fv)
            if av == 0.0:
                out.append(sign)
                continue
            if dtype_name == "fp8_e4m3":
                best_code, best_err = 0, float("inf")
                for code in range(0x00, 0x7F):
                    exp = (code >> 3) & 0xF
                    man = code & 0x7
                    dec = (man * (2.0 ** -9)) if exp == 0 else ((1.0 + man / 8.0) * (2.0 ** (exp - 7)))
                    err = abs(dec - av)
                    if err < best_err:
                        best_err = err
                        best_code = code
                out.append(sign | best_code)
            else:
                if math.isinf(av):
                    out.append(sign | 0x7C)
                    continue
                best_code, best_err = 0, float("inf")
                for code in range(0x00, 0x7C):
                    exp = (code >> 2) & 0x1F
                    man = code & 0x3
                    dec = (man * (2.0 ** -16)) if exp == 0 else ((1.0 + man / 4.0) * (2.0 ** (exp - 15)))
                    err = abs(dec - av)
                    if err < best_err:
                        best_err = err
                        best_code = code
                out.append(sign | best_code)
        return bytes(out)
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _decode_tensor_bytes(raw: bytes, shape: tuple[int, ...], dtype_name: str) -> np.ndarray:
    """Decode UNCP wire bytes for FP32, FP16, BF16, FP8_E4M3, or FP8_E5M2 to FP32 array."""
    if dtype_name == "fp32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype_name == "fp16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
    if dtype_name == "bf16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape).copy()
    vals: list[float] = []
    for byte in raw:
        sign = -1.0 if (byte & 0x80) else 1.0
        code = byte & 0x7F
        if dtype_name == "fp8_e4m3":
            if code == 0x7F:
                vals.append(float("nan"))
            else:
                exp = (code >> 3) & 0xF
                man = code & 0x7
                dec = (man * (2.0 ** -9)) if exp == 0 else ((1.0 + man / 8.0) * (2.0 ** (exp - 7)))
                vals.append(sign * dec)
        else:
            exp = (code >> 2) & 0x1F
            man = code & 0x3
            if exp == 0x1F:
                vals.append(sign * float("inf") if man == 0 else float("nan"))
            elif exp == 0:
                vals.append(sign * man * (2.0 ** -16))
            else:
                vals.append(sign * (1.0 + man / 4.0) * (2.0 ** (exp - 15)))
    return np.array(vals, dtype=np.float32).reshape(shape)


def _pack_scale_params(
    scaling_type: int,
    factor: float = 1.0,
    low_freq_factor: float = 0.0,
    high_freq_factor: float = 0.0,
    orig_ctx_len: int = 0,
    attn_factor: float = 0.0,
    magic: int = ROPE_SCALE_MAGIC,
    flags: int = 0,
    reserved0: int = 0,
    reserved1: int = 0,
) -> bytes:
    """Pack a 32-byte struct uncp_rope_scale_params descriptor."""
    return UNCP_ROPE_SCALE_PARAMS_LAYOUT.packer.pack(
        magic,
        scaling_type,
        flags,
        reserved0,
        float(factor),
        float(low_freq_factor),
        float(high_freq_factor),
        int(orig_ctx_len),
        float(attn_factor),
        int(reserved1),
    )


def _build_dag(tensors: list[bytes], nodes: list[bytes]) -> bytes:
    """Build CRC32C-protected serialized DAG buffer for OP_GRAPH_COMPILE."""
    body = b"".join(tensors) + b"".join(nodes)
    total = 32 + len(body)
    hdr = UNCP_GRAPH_HDR_LAYOUT.packer.pack(
        GRAPH_MAGIC,
        0x0002,
        1,
        len(tensors),
        len(nodes),
        total,
        _crc32c(body),
        0,
    )
    return hdr + body


def _rope_node(
    inputs: list[int],
    output: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    theta: float,
    pos_offset: int,
    rotary_dim: int,
    dtype_id: int,
    rflags: int,
) -> bytes:
    """Pack a 56-byte OP_ROPE graph node descriptor."""
    in_arr = list(inputs) + [0] * (4 - len(inputs))
    cdw15 = (rflags & 0xFF) | ((dtype_id & 0xFF) << 8) | ((rotary_dim & 0xFFFF) << 16)
    return UNCP_GRAPH_NODE_LAYOUT.packer.pack(
        OP_ROPE,
        0,
        len(inputs),
        1,
        0,
        *in_arr,
        output,
        0,
        seq_len,
        num_heads,
        head_dim,
        _f32_bits(theta),
        pos_offset,
        cdw15,
    )


def _compile_and_exec_graph(
    ctrl: _QueueControllerClient,
    ctx_id: int,
    dag: bytes,
    batch_size: int,
    seq_len: int,
    seq_pos: int = 0,
    seq_descs: list[tuple[int, int, int, int]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compile DAG and execute if compilation succeeds; return (compile_cqe, exec_cqe)."""
    dag_iova = ctrl.dut.host_mem_alloc(len(dag))
    ctrl.dut.host_mem_write(dag_iova, dag)
    cqe_c = ctrl.exec_cmd(1, opcode=OP_GRAPH_COMPILE, ctx_id=ctx_id, src_handle=dag_iova, length=len(dag))
    if (cqe_c["sct"], cqe_c["sc"]) != STATUS_SUCCESS:
        return cqe_c, None
    gh = int(cqe_c["result"])
    exec_flags = 1 if seq_descs is not None else 0
    args = UNCP_GRAPH_EXEC_ARGS_HDR_LAYOUT.packer.pack(seq_pos, batch_size, seq_len, 0, 0, 0, exec_flags)
    if seq_descs is not None:
        args += b"".join(UNCP_SEQ_EXEC_DESC_LAYOUT.packer.pack(*sd) for sd in seq_descs)
    args_iova = ctrl.dut.host_mem_alloc(len(args))
    ctrl.dut.host_mem_write(args_iova, args)
    cqe_e = ctrl.exec_cmd(1, opcode=OP_GRAPH_EXEC, ctx_id=ctx_id, dst_handle=gh, param_addr=args_iova, length=len(args))
    ctrl.exec_cmd(1, opcode=OP_GRAPH_DESTROY, ctx_id=ctx_id, dst_handle=gh)
    return cqe_c, cqe_e


def _run_mock_v02_ipc_server(sock_path: Path, ready: threading.Event, done: threading.Event) -> None:
    """Serve a minimal PCIe-IPC endpoint advertising UNCP v0.2 VSEC to verify v0.3 rejection."""
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)
    srv.settimeout(5.0)
    ready.set()
    try:
        conn, _ = srv.accept()
        conn.settimeout(2.0)
        try:
            while not done.is_set():
                req = conn.recv(32)
                if len(req) != 32:
                    break
                magic, op, size, _, addr, _ = struct.unpack("<IIIIQQ", req)
                assert magic == 0x554E4350
                val = 0
                if op == 2:
                    if addr == 0x08:
                        val = 0x12000000
                    elif addr == 0x108:
                        val = VSEC_MAGIC
                    elif addr == 0x10C:
                        val = SPEC_VERSION_0_2
                resp = struct.pack("<iIIIQQ", 0, 0, 0, 0, val, 0)
                conn.sendall(resp)
        finally:
            conn.close()
    except OSError:
        pass
    finally:
        srv.close()


def test_c0_ac1_v03_abi_version_and_v02_rejection(tmp_path: Path) -> None:
    """Verify 15/15 ABI structs vs GCC, v0.3 VSEC/BAR0.VS/IDENTIFY, --ram-mb, and v0.2 rejection."""
    abi = verify_c11_abi_with_gcc()
    assert len(STRUCT_SPECS) == 15
    assert len(abi["sizes"]) == 15
    assert abi["sizes"]["uncp_rope_scale_params"] == 32

    if not os.environ.get("UNCP_DEVD_BIN"):
        subprocess.run(["make", "-C", str(REPO_ROOT)], check=True, capture_output=True, text=True)
    devd_bin = os.environ.get("UNCP_DEVD_BIN") or str(REPO_ROOT / "build" / "uncp-devd")
    vs_bin = os.environ.get("UNCP_VERTICAL_SLICE_BIN") or str(REPO_ROOT / "build" / "uncp_vertical_slice")
    sock = tmp_path / "c0_v03_id.sock"
    devd = _spawn_devd(sock)
    dut = _C11IpcDeviceClient(sock, shm_size=4 * 1024 * 1024)
    try:
        assert dut.read_bar0(BAR0_OFFSETS["VS"], 4) == SPEC_VERSION_0_3
        vsec_hdr = dut._rpc(2, 4, 0x104, 0)[1]["value"]
        assert ((vsec_hdr >> 16) & 0xF) == 0x3
        assert dut._rpc(2, 4, 0x10C, 0)[1]["value"] == SPEC_VERSION_0_3
        ctrl = _QueueControllerClient(dut, admin_depth=16)
        id_iova = dut.host_mem_alloc(4096)
        cqe = ctrl.exec_cmd(0, opcode=OP_ADMIN_IDENTIFY, dst_handle=id_iova, length=4096)
        assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
        id_raw = dut.host_mem_read(id_iova, 4096)
        assert struct.unpack_from("<I", id_raw, 8)[0] == SPEC_VERSION_0_3
        assert struct.unpack_from("<I", id_raw, 0x0318)[0] == 8192
        assert struct.unpack_from("<I", id_raw, 0x031C)[0] == 16384
        assert struct.unpack_from("<I", id_raw, 0x0320)[0] == 128
        assert struct.unpack_from("<I", id_raw, 0x022C)[0] == 2048
    finally:
        dut.close()
        _stop_devd(devd)

    sock_ram = tmp_path / "c0_ram128.sock"
    devd_ram = subprocess.Popen(
        [devd_bin, str(sock_ram), "--ram-mb", "128"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = devd_ram.stdout.readline().strip() if devd_ram.stdout else ""
        assert line.startswith("READY "), f"uncp-devd --ram-mb failed: {line}"
        dut_ram = _C11IpcDeviceClient(sock_ram, shm_size=4 * 1024 * 1024)
        try:
            ctrl_ram = _QueueControllerClient(dut_ram, admin_depth=16)
            id_iova = dut_ram.host_mem_alloc(4096)
            cqe = ctrl_ram.exec_cmd(0, opcode=OP_ADMIN_IDENTIFY, dst_handle=id_iova, length=4096)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            id_raw = dut_ram.host_mem_read(id_iova, 4096)
            assert struct.unpack_from("<Q", id_raw, 0x0200)[0] == 128 * 1024 * 1024
        finally:
            dut_ram.close()
    finally:
        _stop_devd(devd_ram)

    mock_sock = tmp_path / "mock_v02.sock"
    ready = threading.Event()
    done = threading.Event()
    t = threading.Thread(target=_run_mock_v02_ipc_server, args=(mock_sock, ready, done), daemon=True)
    t.start()
    assert ready.wait(timeout=5.0)
    try:
        proc = subprocess.run(
            [vs_bin, str(mock_sock)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode != 0
    finally:
        done.set()
        t.join(timeout=5.0)


def test_c0_ac2_rope_all_six_modes_five_dtypes_and_high_positions(tmp_path: Path) -> None:
    """Verify all 6 RoPE scaling modes across 5 float dtypes, interleaved/NeoX, partial d_r, and high pos."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "c0_rope_modes")
    try:
        rng = np.random.default_rng(2026)
        batch, seq_len, n_heads, head_dim, rotary_dim = 1, 4, 2, 16, 12
        theta = 10000.0
        half = rotary_dim // 2
        ff_arr = rng.uniform(0.5, 4.0, size=half).astype(np.float32)

        modes: list[tuple[str, int, dict[str, Any], float, np.ndarray | None]] = [
            ("none", ROPE_SCALE_NONE, {"factor": 1.0, "attn_factor": 0.0}, theta, None),
            ("none_attn", ROPE_SCALE_NONE, {"factor": 1.0, "attn_factor": 1.15}, theta, None),
            ("linear", ROPE_SCALE_LINEAR, {"factor": 4.0, "attn_factor": 0.0}, theta, None),
            ("ntk", ROPE_SCALE_NTK, {"factor": 4.0, "attn_factor": 0.0}, theta, None),
            (
                "llama3",
                ROPE_SCALE_LLAMA3,
                {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "orig_ctx_len": 8192},
                500000.0,
                None,
            ),
            (
                "yarn_ramp_only",
                ROPE_SCALE_YARN,
                {
                    "factor": 40.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 32.0,
                    "orig_ctx_len": 4096,
                    "attn_factor": 1.0,
                },
                theta,
                None,
            ),
            (
                "yarn_mscale",
                ROPE_SCALE_YARN,
                {
                    "factor": 40.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 32.0,
                    "orig_ctx_len": 4096,
                    "attn_factor": yarn_attn_factor(40.0, 1.0),
                },
                theta,
                None,
            ),
            ("freq_factors", ROPE_SCALE_FREQ_FACTORS, {"attn_factor": 1.05}, theta, ff_arr),
        ]

        h_ff = _alloc_h2d(ctrl, ctx_id, ff_arr.astype("<f4").tobytes(), min_bytes=64)
        for pos_off in (0, 127, 32768, 131072):
            for mode_name, stype, kwargs, mtheta, ff_np in modes:
                sp_bytes = _pack_scale_params(stype, **kwargs)
                h_sp = _alloc_h2d(ctrl, ctx_id, sp_bytes, min_bytes=64)
                dtypes_to_check = _DTYPE_SPECS
                for dt_name, dt_id, oracle_dt, b_elem in dtypes_to_check:
                    for neox in (False, True):
                        x_f32 = rng.normal(0.0, 1.0, size=(batch, seq_len, n_heads, head_dim)).astype(np.float32)
                        x_wire = _encode_tensor_bytes(x_f32, dt_name)
                        x_q = _decode_tensor_bytes(x_wire, x_f32.shape, dt_name)
                        h_x = _alloc_h2d(ctrl, ctx_id, x_wire, min_bytes=len(x_wire))
                        h_y = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=len(x_wire))
                        tensors = [
                            _tensor_desc(1, dt_id, (batch, seq_len, n_heads, head_dim), 2, h_x, 0, elem_bytes=b_elem),
                            _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp, 0, elem_bytes=4),
                            _tensor_desc(3, dt_id, (batch, seq_len, n_heads, head_dim), 3, h_y, 0, elem_bytes=b_elem),
                        ]
                        in_ids = [1, 2]
                        if ff_np is not None:
                            tensors.append(
                                _tensor_desc(4, DTYPE_FP32, (half,), 0, h_ff, 0, elem_bytes=4)
                            )
                            in_ids.append(4)
                        rflags = ROPE_FLAG_SCALED | (ROPE_FLAG_NEOX if neox else 0)
                        dag = _build_dag(
                            tensors,
                            [_rope_node(in_ids, 3, seq_len, n_heads, head_dim, mtheta, pos_off, rotary_dim, dt_id, rflags)],
                        )
                        cqe_c, cqe_e = _compile_and_exec_graph(ctrl, ctx_id, dag, batch, seq_len)
                        assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS, f"{mode_name}/{dt_name}/{neox}/{pos_off}"
                        assert cqe_e is not None and (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS
                        actual = _decode_tensor_bytes(_d2h(ctrl, ctx_id, h_y, len(x_wire)), x_f32.shape, dt_name)
                        expected = oracle_rope_scaled(
                            x_q,
                            theta=mtheta,
                            rotary_dim=rotary_dim,
                            pos_offset=pos_off,
                            neox_style=neox,
                            scaling_type=stype,
                            factor=kwargs.get("factor", 1.0),
                            low_freq_factor=kwargs.get("low_freq_factor", 0.0),
                            high_freq_factor=kwargs.get("high_freq_factor", 0.0),
                            orig_ctx_len=kwargs.get("orig_ctx_len", 0),
                            attn_factor=kwargs.get("attn_factor", 0.0),
                            freq_factors=ff_np,
                            out_dtype=oracle_dt,
                        )
                        chk = check_conformance_tolerance(actual, expected, "elementwise", oracle_dt)
                        assert chk["passed"], (
                            f"FAIL {mode_name}/{dt_name}/neox={neox}/pos={pos_off}: {chk}"
                        )
                        ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_x)
                        ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_y)
                ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_sp)
        ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_ff)

        yarn_af = yarn_attn_factor(40.0, 1.0)
        assert abs(yarn_af - 1.3688879454) < 1e-6
        h_sp_y = _alloc_h2d(
            ctrl,
            ctx_id,
            _pack_scale_params(
                ROPE_SCALE_YARN,
                factor=40.0,
                low_freq_factor=1.0,
                high_freq_factor=32.0,
                orig_ctx_len=4096,
                attn_factor=yarn_af,
            ),
            min_bytes=64,
        )
        xh = rng.normal(0.0, 1.0, size=(2, 3, 2, 8)).astype(np.float32)
        pids = np.array([[5, 6, 7], [100, 101, 102]], dtype=np.int32)
        h_xh = _alloc_h2d(ctrl, ctx_id, xh.astype("<f4").tobytes(), min_bytes=xh.nbytes)
        h_pid = _alloc_h2d(ctrl, ctx_id, pids.astype("<i4").tobytes(), min_bytes=64)
        h_yh = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=xh.nbytes)
        dag_h = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, xh.shape, 2, h_xh, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_INT32, pids.shape, 2, h_pid, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_UINT32, (8,), 0, h_sp_y, 0, elem_bytes=4),
                _tensor_desc(4, DTYPE_FP32, xh.shape, 3, h_yh, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2, 3], 4, 3, 2, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED | ROPE_FLAG_POS_IDS | ROPE_FLAG_NEOX)],
        )
        cqe_ch, cqe_eh = _compile_and_exec_graph(
            ctrl,
            ctx_id,
            dag_h,
            2,
            3,
            seq_descs=[(0, 2, 2, 0), (0, 3, 3, 0)],
        )
        assert (cqe_ch["sct"], cqe_ch["sc"]) == STATUS_SUCCESS
        assert cqe_eh is not None and (cqe_eh["sct"], cqe_eh["sc"]) == STATUS_SUCCESS
        yh_actual = np.frombuffer(_d2h(ctrl, ctx_id, h_yh, xh.nbytes), dtype="<f4").reshape(xh.shape)
        exp_b0 = oracle_rope_scaled(
            xh[0:1, :2],
            theta=10000.0,
            rotary_dim=8,
            pos_ids=pids[0:1, :2],
            neox_style=True,
            scaling_type=ROPE_SCALE_YARN,
            factor=40.0,
            low_freq_factor=1.0,
            high_freq_factor=32.0,
            orig_ctx_len=4096,
            attn_factor=yarn_af,
            out_dtype="fp32",
        )
        exp_b1 = oracle_rope_scaled(
            xh[1:2, :3],
            theta=10000.0,
            rotary_dim=8,
            pos_ids=pids[1:2, :3],
            neox_style=True,
            scaling_type=ROPE_SCALE_YARN,
            factor=40.0,
            low_freq_factor=1.0,
            high_freq_factor=32.0,
            orig_ctx_len=4096,
            attn_factor=yarn_af,
            out_dtype="fp32",
        )
        assert check_conformance_tolerance(yh_actual[0:1, :2], exp_b0, "elementwise", "fp32")["passed"]
        assert check_conformance_tolerance(yh_actual[1:2, :3], exp_b1, "elementwise", "fp32")["passed"]

        x_gold = np.zeros((1, 1, 1, 4), dtype=np.float32)
        x_gold[0, 0, 0, 0] = 1.0
        x_gold[0, 0, 0, 2] = 1.0
        pos_g = 100
        h_xg = _alloc_h2d(ctrl, ctx_id, x_gold.tobytes(), min_bytes=64)
        h_yg = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=64)
        h_sp_lin = _alloc_h2d(ctrl, ctx_id, _pack_scale_params(ROPE_SCALE_LINEAR, factor=4.0, attn_factor=1.2), min_bytes=64)
        dag_g = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 4), 2, h_xg, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp_lin, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_FP32, (1, 1, 1, 4), 3, h_yg, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2], 3, 1, 1, 4, 10000.0, pos_g, 4, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cg_c, cg_e = _compile_and_exec_graph(ctrl, ctx_id, dag_g, 1, 1)
        assert (cg_c["sct"], cg_c["sc"]) == STATUS_SUCCESS
        assert cg_e is not None and (cg_e["sct"], cg_e["sc"]) == STATUS_SUCCESS
        yg = np.frombuffer(_d2h(ctrl, ctx_id, h_yg, 16), dtype="<f4")
        ang0 = (pos_g / 4.0) * (10000.0 ** 0.0)
        ang1 = (pos_g / 4.0) * (10000.0 ** -0.5)
        exp_g = np.array(
            [
                math.cos(ang0) * 1.2,
                math.sin(ang0) * 1.2,
                math.cos(ang1) * 1.2,
                math.sin(ang1) * 1.2,
            ],
            dtype=np.float32,
        )
        assert check_conformance_tolerance(yg, exp_g, "elementwise", "fp32")["passed"]
    finally:
        dut.close()
        _stop_devd(devd)


def test_c0_ac3_rope_negative_standalone_and_inplace_guards(tmp_path: Path) -> None:
    """Verify standalone rejections, invalid scaling descriptors, and strict k==0 in-place aliasing."""
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "c0_rope_neg")
    try:
        hx = _alloc_h2d(ctrl, ctx_id, np.ones((1, 2, 1, 8), dtype=np.float32).tobytes(), min_bytes=64)
        hy = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=64)

        cqe_scaled_sqe = ctrl.exec_cmd(
            1,
            opcode=OP_ROPE,
            ctx_id=ctx_id,
            src_handle=hx,
            dst_handle=hy,
            cdw10=2,
            cdw11=1,
            cdw12=8,
            cdw13=_f32_bits(10000.0),
            cdw14=0,
            cdw15=(8 << 16) | (DTYPE_FP32 << 8) | ROPE_FLAG_SCALED,
        )
        assert (cqe_scaled_sqe["sct"], cqe_scaled_sqe["sc"]) == STATUS_INVALID_FIELD
        assert cqe_scaled_sqe["dnr"] == 1

        cqe_len_sqe = ctrl.exec_cmd(
            1,
            opcode=OP_ROPE,
            ctx_id=ctx_id,
            src_handle=hx,
            dst_handle=hy,
            length=32,
            cdw10=2,
            cdw11=1,
            cdw12=8,
            cdw13=_f32_bits(10000.0),
            cdw14=0,
            cdw15=(8 << 16) | (DTYPE_FP32 << 8),
        )
        assert (cqe_len_sqe["sct"], cqe_len_sqe["sc"]) == STATUS_INVALID_FIELD
        assert cqe_len_sqe["dnr"] == 1

        bad_params = [
            ("bad_magic", _pack_scale_params(ROPE_SCALE_LINEAR, factor=2.0, magic=0x12345678), 8, 10000.0, None),
            ("nonzero_flags", _pack_scale_params(ROPE_SCALE_LINEAR, factor=2.0, flags=1), 8, 10000.0, None),
            ("nonzero_rsvd0", _pack_scale_params(ROPE_SCALE_LINEAR, factor=2.0, reserved0=1), 8, 10000.0, None),
            ("nonzero_rsvd1", _pack_scale_params(ROPE_SCALE_LINEAR, factor=2.0, reserved1=1), 8, 10000.0, None),
            ("bad_mode", _pack_scale_params(6, factor=2.0), 8, 10000.0, None),
            ("none_factor2", _pack_scale_params(ROPE_SCALE_NONE, factor=2.0), 8, 10000.0, None),
            ("nan_factor", _pack_scale_params(ROPE_SCALE_LINEAR, factor=float("nan")), 8, 10000.0, None),
            ("inf_factor", _pack_scale_params(ROPE_SCALE_LINEAR, factor=float("inf")), 8, 10000.0, None),
            ("zero_factor", _pack_scale_params(ROPE_SCALE_LINEAR, factor=0.0), 8, 10000.0, None),
            ("neg_factor", _pack_scale_params(ROPE_SCALE_LINEAR, factor=-2.0), 8, 10000.0, None),
            ("neg_attn", _pack_scale_params(ROPE_SCALE_LINEAR, factor=2.0, attn_factor=-0.5), 8, 10000.0, None),
            ("llama3_eq", _pack_scale_params(ROPE_SCALE_LLAMA3, factor=8.0, low_freq_factor=4.0, high_freq_factor=4.0, orig_ctx_len=8192), 8, 10000.0, None),
            ("llama3_inv", _pack_scale_params(ROPE_SCALE_LLAMA3, factor=8.0, low_freq_factor=4.0, high_freq_factor=1.0, orig_ctx_len=8192), 8, 10000.0, None),
            ("ntk_dr2", _pack_scale_params(ROPE_SCALE_NTK, factor=2.0), 2, 10000.0, None),
            ("yarn_theta1", _pack_scale_params(ROPE_SCALE_YARN, factor=40.0, low_freq_factor=1.0, high_freq_factor=32.0, orig_ctx_len=4096), 8, 1.0, None),
            ("yarn_theta05", _pack_scale_params(ROPE_SCALE_YARN, factor=40.0, low_freq_factor=1.0, high_freq_factor=32.0, orig_ctx_len=4096), 8, 0.5, None),
            ("ff_mismatch", _pack_scale_params(ROPE_SCALE_FREQ_FACTORS), 8, 10000.0, np.array([1.0, 2.0, 3.0], dtype=np.float32)),
            ("ff_zero", _pack_scale_params(ROPE_SCALE_FREQ_FACTORS), 8, 10000.0, np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)),
            ("ff_nan", _pack_scale_params(ROPE_SCALE_FREQ_FACTORS), 8, 10000.0, np.array([1.0, float("nan"), 1.0, 1.0], dtype=np.float32)),
        ]
        for label, sp_b, hdim, th, ff in bad_params:
            xb = np.ones((1, 2, 1, hdim), dtype=np.float32).tobytes()
            h_xb = _alloc_h2d(ctrl, ctx_id, xb, min_bytes=64)
            h_yb = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=64)
            h_sp = _alloc_h2d(ctrl, ctx_id, sp_b, min_bytes=64)
            tensors = [
                _tensor_desc(1, DTYPE_FP32, (1, 2, 1, hdim), 2, h_xb, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_FP32, (1, 2, 1, hdim), 3, h_yb, 0, elem_bytes=4),
            ]
            in_ids = [1, 2]
            if ff is not None:
                h_ff = _alloc_h2d(ctrl, ctx_id, ff.astype("<f4").tobytes(), min_bytes=64)
                tensors.append(_tensor_desc(4, DTYPE_FP32, (ff.size,), 0, h_ff, 0, elem_bytes=4))
                in_ids.append(4)
            dag = _build_dag(tensors, [_rope_node(in_ids, 3, 2, 1, hdim, th, 0, hdim, DTYPE_FP32, ROPE_FLAG_SCALED)])
            cqe_c, cqe_e = _compile_and_exec_graph(ctrl, ctx_id, dag, 1, 2)
            assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS
            assert cqe_e is not None and (cqe_e["sct"], cqe_e["sc"]) == STATUS_INVALID_FIELD, label
            assert cqe_e["dnr"] == 1, label

        h_sp_ok = _alloc_h2d(ctrl, ctx_id, _pack_scale_params(ROPE_SCALE_LINEAR, factor=2.0), min_bytes=64)
        dag_inplace_ok = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 2, 1, 8), 1, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp_ok, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2], 1, 2, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cqe_ok_c, cqe_ok_e = _compile_and_exec_graph(ctrl, ctx_id, dag_inplace_ok, 1, 2)
        assert (cqe_ok_c["sct"], cqe_ok_c["sc"]) == STATUS_SUCCESS
        assert cqe_ok_e is not None and (cqe_ok_e["sct"], cqe_ok_e["sc"]) == STATUS_SUCCESS

        dag_alias_sp = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_UINT32, (8,), 1, h_sp_ok, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2], 2, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cqe_alias_c, _ = _compile_and_exec_graph(ctrl, ctx_id, dag_alias_sp, 1, 1)
        assert (cqe_alias_c["sct"], cqe_alias_c["sc"]) != STATUS_SUCCESS

        h_pid = _alloc_h2d(ctrl, ctx_id, np.array([[1]], dtype=np.int32).tobytes(), min_bytes=64)
        dag_alias_pid = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_INT32, (1, 1), 1, h_pid, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_UINT32, (8,), 0, h_sp_ok, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2, 3], 2, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED | ROPE_FLAG_POS_IDS)],
        )
        cqe_ap_c, _ = _compile_and_exec_graph(ctrl, ctx_id, dag_alias_pid, 1, 1)
        assert (cqe_ap_c["sct"], cqe_ap_c["sc"]) != STATUS_SUCCESS

        h_sp_ff = _alloc_h2d(ctrl, ctx_id, _pack_scale_params(ROPE_SCALE_FREQ_FACTORS), min_bytes=64)
        h_ff_ok = _alloc_h2d(ctrl, ctx_id, np.ones(4, dtype=np.float32).tobytes(), min_bytes=64)
        dag_alias_ff = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_INT32, (1, 1), 2, h_pid, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_UINT32, (8,), 0, h_sp_ff, 0, elem_bytes=4),
                _tensor_desc(4, DTYPE_FP32, (4,), 1, h_ff_ok, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2, 3, 4], 4, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED | ROPE_FLAG_POS_IDS)],
        )
        cqe_af_c, _ = _compile_and_exec_graph(ctrl, ctx_id, dag_alias_ff, 1, 1)
        assert (cqe_af_c["sct"], cqe_af_c["sc"]) != STATUS_SUCCESS

        dag_alias_sp_pos = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_INT32, (1, 1), 2, h_pid, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_UINT32, (8,), 1, h_sp_ok, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2, 3], 3, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED | ROPE_FLAG_POS_IDS)],
        )
        cqe_asp_c, _ = _compile_and_exec_graph(ctrl, ctx_id, dag_alias_sp_pos, 1, 1)
        assert (cqe_asp_c["sct"], cqe_asp_c["sc"]) != STATUS_SUCCESS

        h_sp_strided = _alloc_h2d(ctrl, ctx_id, b"\x00" * 128, min_bytes=128)
        strided_sp = struct.pack(
            "<IBBBBQQQ4I4I",
            2, DTYPE_UINT32, 1, 0, 0, h_sp_strided, 0, 60, 8, 0, 0, 0, 8, 0, 0, 0,
        )
        dag_strided_sp = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                strided_sp,
                _tensor_desc(3, DTYPE_FP32, (1, 1, 1, 8), 3, hy, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2], 3, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cqe_ss_c, cqe_ss_e = _compile_and_exec_graph(ctrl, ctx_id, dag_strided_sp, 1, 1)
        assert (cqe_ss_c["sct"], cqe_ss_c["sc"]) == STATUS_SUCCESS
        assert cqe_ss_e is not None and (cqe_ss_e["sct"], cqe_ss_e["sc"]) == STATUS_INVALID_FIELD
        assert cqe_ss_e["dnr"] == 1

        strided_ff = struct.pack(
            "<IBBBBQQQ4I4I",
            4, DTYPE_FP32, 1, 0, 0, h_sp_strided, 0, 28, 4, 0, 0, 0, 8, 0, 0, 0,
        )
        dag_strided_ff = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp_ff, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_FP32, (1, 1, 1, 8), 3, hy, 0, elem_bytes=4),
                strided_ff,
            ],
            [_rope_node([1, 2, 4], 3, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cqe_sf_c, cqe_sf_e = _compile_and_exec_graph(ctrl, ctx_id, dag_strided_ff, 1, 1)
        assert (cqe_sf_c["sct"], cqe_sf_c["sc"]) == STATUS_SUCCESS
        assert cqe_sf_e is not None and (cqe_sf_e["sct"], cqe_sf_e["sc"]) == STATUS_INVALID_FIELD
        assert cqe_sf_e["dnr"] == 1

        zero_stride_sp = struct.pack(
            "<IBBBBQQQ4I4I",
            2, DTYPE_UINT32, 1, 0, 0, h_sp_strided, 0, 32, 8, 0, 0, 0, 0, 0, 0, 0,
        )
        dag_zsp = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                zero_stride_sp,
                _tensor_desc(3, DTYPE_FP32, (1, 1, 1, 8), 3, hy, 0, elem_bytes=4),
            ],
            [_rope_node([1, 2], 3, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cqe_zs_c, cqe_zs_e = _compile_and_exec_graph(ctrl, ctx_id, dag_zsp, 1, 1)
        assert (cqe_zs_c["sct"], cqe_zs_c["sc"]) == STATUS_SUCCESS
        assert cqe_zs_e is not None and (cqe_zs_e["sct"], cqe_zs_e["sc"]) == STATUS_INVALID_FIELD
        assert cqe_zs_e["dnr"] == 1

        zero_stride_ff = struct.pack(
            "<IBBBBQQQ4I4I",
            4, DTYPE_FP32, 1, 0, 0, h_sp_strided, 0, 16, 4, 0, 0, 0, 0, 0, 0, 0,
        )
        dag_zff = _build_dag(
            [
                _tensor_desc(1, DTYPE_FP32, (1, 1, 1, 8), 2, hx, 0, elem_bytes=4),
                _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp_ff, 0, elem_bytes=4),
                _tensor_desc(3, DTYPE_FP32, (1, 1, 1, 8), 3, hy, 0, elem_bytes=4),
                zero_stride_ff,
            ],
            [_rope_node([1, 2, 4], 3, 1, 1, 8, 10000.0, 0, 8, DTYPE_FP32, ROPE_FLAG_SCALED)],
        )
        cqe_zf_c, cqe_zf_e = _compile_and_exec_graph(ctrl, ctx_id, dag_zff, 1, 1)
        assert (cqe_zf_c["sct"], cqe_zf_c["sc"]) == STATUS_SUCCESS
        assert cqe_zf_e is not None and (cqe_zf_e["sct"], cqe_zf_e["sc"]) == STATUS_INVALID_FIELD
        assert cqe_zf_e["dnr"] == 1
    finally:
        dut.close()
        _stop_devd(devd)


def test_c0_ac4_rope_op_caps_and_flagship_audit(tmp_path: Path) -> None:
    """Verify 0x0D OP_ROPE op_feature_flags == 0xFF and 100% native flagship audit with scaling bits."""
    devd, dut, ctrl, _ = _setup(tmp_path, "c0_caps")
    try:
        caps: dict[int, dict[str, Any]] = {}
        iova = dut.host_mem_alloc(256)
        for op in range(0x20, 0x2F):
            cqe = ctrl.exec_cmd(0, opcode=OP_ADMIN_QUERY_OP_CAPS, dst_handle=iova, length=256, cdw10=op)
            assert (cqe["sct"], cqe["sc"]) == STATUS_SUCCESS
            caps[op] = decode_op_cap_desc(dut.host_mem_read(iova, 256))

        rope_flags = caps[OP_ROPE]["op_feature_flags"]
        assert rope_flags == 0xFF
        for bit in (
            ROPE_CAP_SCALE_LINEAR,
            ROPE_CAP_SCALE_NTK,
            ROPE_CAP_SCALE_LLAMA3,
            ROPE_CAP_SCALE_YARN,
            ROPE_CAP_SCALE_FREQ_FACTORS,
        ):
            assert (rope_flags & bit) != 0

        for name in MODEL_CONFIGS:
            for mode in ("prefill", "decode"):
                res = audit_model_against_caps(name, mode, caps)
                assert res.native_coverage_pct == 100.0, f"{name}/{mode}: {res}"

        caps_no_llama3 = dict(caps)
        caps_no_llama3[OP_ROPE] = {**caps[OP_ROPE], "op_feature_flags": rope_flags & ~ROPE_CAP_SCALE_LLAMA3}
        assert audit_model_against_caps("llama3_3_70b", "decode", caps_no_llama3).native_coverage_pct < 100.0

        caps_no_yarn = dict(caps)
        caps_no_yarn[OP_ROPE] = {**caps[OP_ROPE], "op_feature_flags": rope_flags & ~ROPE_CAP_SCALE_YARN}
        assert audit_model_against_caps("deepseek_v3_671b", "decode", caps_no_yarn).native_coverage_pct < 100.0
    finally:
        dut.close()
        _stop_devd(devd)


def test_c0_ac2_hf_golden_vectors_and_rope_mutations(tmp_path: Path) -> None:
    """Verify live device matches closed-form HF vectors and kills formula and live C11 RoPE perturbations."""
    muts = run_rope_scaling_mutation_campaign()
    assert len(muts) == 5
    assert all(muts.values()), f"Escaped RoPE scaling mutants: {muts}"

    vecs = build_hf_rope_golden_vectors()
    devd, dut, ctrl, ctx_id = _setup(tmp_path, "c0_hf_rope")
    try:
        for name, vec in vecs.items():
            x_arr = vec["x"]
            exp = vec["expected"]
            hdim = int(x_arr.shape[-1])
            sp = _pack_scale_params(
                int(vec["scaling_type"]),
                factor=float(vec["factor"]),
                low_freq_factor=float(vec["low_freq_factor"]),
                high_freq_factor=float(vec["high_freq_factor"]),
                orig_ctx_len=int(vec["orig_ctx_len"]),
                attn_factor=float(vec["attn_factor"]),
            )
            h_x = _alloc_h2d(ctrl, ctx_id, x_arr.astype("<f4").tobytes(), min_bytes=max(64, x_arr.nbytes))
            h_y = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=max(64, x_arr.nbytes))
            h_sp = _alloc_h2d(ctrl, ctx_id, sp, min_bytes=64)
            rflags = ROPE_FLAG_SCALED | (ROPE_FLAG_NEOX if vec["neox"] else 0)
            dag = _build_dag(
                [
                    _tensor_desc(1, DTYPE_FP32, x_arr.shape, 2, h_x, 0, elem_bytes=4),
                    _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp, 0, elem_bytes=4),
                    _tensor_desc(3, DTYPE_FP32, x_arr.shape, 3, h_y, 0, elem_bytes=4),
                ],
                [
                    _rope_node(
                        [1, 2],
                        3,
                        int(x_arr.shape[1]),
                        int(x_arr.shape[2]),
                        hdim,
                        float(vec["theta"]),
                        int(vec["pos_offset"]),
                        int(vec["rotary_dim"]),
                        DTYPE_FP32,
                        rflags,
                    )
                ],
            )
            cqe_c, cqe_e = _compile_and_exec_graph(ctrl, ctx_id, dag, int(x_arr.shape[0]), int(x_arr.shape[1]))
            assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS, name
            assert cqe_e is not None and (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS, name
            actual = np.frombuffer(_d2h(ctrl, ctx_id, h_y, x_arr.nbytes), dtype="<f4").reshape(x_arr.shape)
            chk = check_conformance_tolerance(actual, exp, "elementwise", "fp32")
            assert chk["passed"], f"HF golden vector {name} failed: {chk}"
            ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_x)
            ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_y)
            ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_sp)

        l3 = vecs["hf_llama3_smooth_blend"]
        yn = vecs["hf_deepseek_v3_yarn"]
        nk = vecs["hf_ntk_scaled"]
        live_perturbations: list[tuple[str, dict[str, Any], int, float, float, float, int, float, float]] = [
            (
                "live_llama3_missing_smooth_blend",
                l3,
                ROPE_SCALE_LINEAR,
                float(l3["factor"]),
                float(l3["low_freq_factor"]),
                float(l3["high_freq_factor"]),
                int(l3["orig_ctx_len"]),
                float(l3["attn_factor"]),
                float(l3["theta"]),
            ),
            (
                "live_llama3_shifted_freq_band",
                l3,
                ROPE_SCALE_LLAMA3,
                float(l3["factor"]),
                3.9,
                4.0,
                int(l3["orig_ctx_len"]),
                float(l3["attn_factor"]),
                float(l3["theta"]),
            ),
            (
                "live_yarn_missing_ramp",
                yn,
                ROPE_SCALE_LINEAR,
                float(yn["factor"]),
                float(yn["low_freq_factor"]),
                float(yn["high_freq_factor"]),
                int(yn["orig_ctx_len"]),
                float(yn["attn_factor"]),
                float(yn["theta"]),
            ),
            (
                "live_yarn_missing_mscale",
                yn,
                ROPE_SCALE_YARN,
                float(yn["factor"]),
                float(yn["low_freq_factor"]),
                float(yn["high_freq_factor"]),
                int(yn["orig_ctx_len"]),
                1.0,
                float(yn["theta"]),
            ),
            (
                "live_ntk_wrong_exponent",
                nk,
                ROPE_SCALE_NONE,
                1.0,
                0.0,
                0.0,
                0,
                1.0,
                float(nk["theta"]) * float(nk["factor"]),
            ),
        ]
        for pname, vec, bad_mode, bad_factor, bad_lf, bad_hf, bad_orig, bad_attn, bad_theta in live_perturbations:
            x_arr = vec["x"]
            exp = vec["expected"]
            hdim = int(x_arr.shape[-1])
            sp_bad = _pack_scale_params(
                bad_mode,
                factor=bad_factor,
                low_freq_factor=bad_lf,
                high_freq_factor=bad_hf,
                orig_ctx_len=bad_orig,
                attn_factor=bad_attn,
            )
            h_x = _alloc_h2d(ctrl, ctx_id, x_arr.astype("<f4").tobytes(), min_bytes=max(64, x_arr.nbytes))
            h_y = _alloc_h2d(ctrl, ctx_id, b"", min_bytes=max(64, x_arr.nbytes))
            h_sp = _alloc_h2d(ctrl, ctx_id, sp_bad, min_bytes=64)
            rflags = ROPE_FLAG_SCALED | (ROPE_FLAG_NEOX if vec["neox"] else 0)
            dag_bad = _build_dag(
                [
                    _tensor_desc(1, DTYPE_FP32, x_arr.shape, 2, h_x, 0, elem_bytes=4),
                    _tensor_desc(2, DTYPE_UINT32, (8,), 0, h_sp, 0, elem_bytes=4),
                    _tensor_desc(3, DTYPE_FP32, x_arr.shape, 3, h_y, 0, elem_bytes=4),
                ],
                [
                    _rope_node(
                        [1, 2],
                        3,
                        int(x_arr.shape[1]),
                        int(x_arr.shape[2]),
                        hdim,
                        bad_theta,
                        int(vec["pos_offset"]),
                        int(vec["rotary_dim"]),
                        DTYPE_FP32,
                        rflags,
                    )
                ],
            )
            cqe_c, cqe_e = _compile_and_exec_graph(ctrl, ctx_id, dag_bad, int(x_arr.shape[0]), int(x_arr.shape[1]))
            assert (cqe_c["sct"], cqe_c["sc"]) == STATUS_SUCCESS, pname
            assert cqe_e is not None and (cqe_e["sct"], cqe_e["sc"]) == STATUS_SUCCESS, pname
            actual_bad = np.frombuffer(_d2h(ctrl, ctx_id, h_y, x_arr.nbytes), dtype="<f4").reshape(x_arr.shape)
            chk_bad = check_conformance_tolerance(actual_bad, exp, "elementwise", "fp32")
            assert not chk_bad["passed"], f"Live C11 RoPE perturbation {pname} escaped: {chk_bad}"
            ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_x)
            ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_y)
            ctrl.exec_cmd(1, opcode=OP_MEM_FREE, ctx_id=ctx_id, dst_handle=h_sp)
    finally:
        dut.close()
        _stop_devd(devd)
