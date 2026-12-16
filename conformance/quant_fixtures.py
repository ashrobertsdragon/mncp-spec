"""Independent FP64 dequantizers and golden binary fixtures derived from UNCP v0.2 Section 6.3.1."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

E2M1_TABLE: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _unpack_fp16_le(raw_2bytes: bytes) -> float:
    """Decode 2 little-endian bytes as IEEE 754 binary16 into Python float."""
    val = np.frombuffer(raw_2bytes, dtype="<f2")[0]
    return float(val)


def dequant_int4(raw: bytes, num_elems: int, scale: float) -> np.ndarray:
    """Decode packed signed INT4 nibbles (2 elems/byte) and multiply by scalar scale in FP64."""
    if num_elems < 0 or (num_elems % 2) != 0:
        raise ValueError(f"INT4 num_elems must be a non-negative even integer, got {num_elems}")
    expected_bytes = num_elems // 2
    if len(raw) != expected_bytes:
        raise ValueError(f"INT4 expected {expected_bytes} bytes, got {len(raw)}")
    out = np.empty(num_elems, dtype=np.float64)
    sc = float(scale)
    for i in range(expected_bytes):
        b = raw[i]
        lo = b & 0x0F
        hi = (b >> 4) & 0x0F
        q0 = lo - 16 if lo >= 8 else lo
        q1 = hi - 16 if hi >= 8 else hi
        out[2 * i] = float(q0) * sc
        out[2 * i + 1] = float(q1) * sc
    return out


def dequant_mxfp4(raw: bytes, num_blocks: int) -> np.ndarray:
    """Decode OCP MXFP4 blocks (17 bytes / 32 elements) in FP64 per UNCP v0.2 Section 6.3.1."""
    if num_blocks < 0 or len(raw) != num_blocks * 17:
        raise ValueError(f"MXFP4 expected {num_blocks * 17} bytes, got {len(raw)}")
    out = np.empty(num_blocks * 32, dtype=np.float64)
    for blk in range(num_blocks):
        base = blk * 17
        e8m0 = raw[base]
        scale = float("nan") if e8m0 == 0xFF else float(2.0 ** (e8m0 - 127))
        for i in range(16):
            b = raw[base + 1 + i]
            lo = b & 0x0F
            hi = (b >> 4) & 0x0F
            out[blk * 32 + 2 * i] = scale * E2M1_TABLE[lo]
            out[blk * 32 + 2 * i + 1] = scale * E2M1_TABLE[hi]
    return out


def dequant_gguf_q8_0(raw: bytes, num_blocks: int) -> np.ndarray:
    """Decode GGUF_Q8_0 blocks (34 bytes / 32 elements) in FP64 per UNCP v0.2 Section 6.3.1."""
    if num_blocks < 0 or len(raw) != num_blocks * 34:
        raise ValueError(f"GGUF_Q8_0 expected {num_blocks * 34} bytes, got {len(raw)}")
    out = np.empty(num_blocks * 32, dtype=np.float64)
    for blk in range(num_blocks):
        base = blk * 34
        d = _unpack_fp16_le(raw[base : base + 2])
        qs = np.frombuffer(raw[base + 2 : base + 34], dtype=np.int8).astype(np.float64)
        out[blk * 32 : (blk + 1) * 32] = d * qs
    return out


def _unpack_q4k_q5k_scales(scales: bytes) -> tuple[list[int], list[int]]:
    """Unpack eight 6-bit scales and eight 6-bit mins from 12-byte Q4_K/Q5_K header."""
    sc = [0] * 8
    mn = [0] * 8
    for j in range(4):
        sc[j] = scales[j] & 63
        mn[j] = scales[j + 4] & 63
    for j in range(4, 8):
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
        mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return sc, mn


def dequant_gguf_q4_k(raw: bytes, num_blocks: int) -> np.ndarray:
    """Decode GGUF_Q4_K blocks (144 bytes / 256 elements) in FP64 per UNCP v0.2 Section 6.3.1."""
    if num_blocks < 0 or len(raw) != num_blocks * 144:
        raise ValueError(f"GGUF_Q4_K expected {num_blocks * 144} bytes, got {len(raw)}")
    out = np.empty(num_blocks * 256, dtype=np.float64)
    for blk in range(num_blocks):
        base = blk * 144
        d = _unpack_fp16_le(raw[base : base + 2])
        dmin = _unpack_fp16_le(raw[base + 2 : base + 4])
        sc, mn = _unpack_q4k_q5k_scales(raw[base + 4 : base + 16])
        qs = raw[base + 16 : base + 144]
        out_base = blk * 256
        for c in range(4):
            d1 = d * float(sc[2 * c])
            m1 = dmin * float(mn[2 * c])
            d2 = d * float(sc[2 * c + 1])
            m2 = dmin * float(mn[2 * c + 1])
            for l_idx in range(32):
                q_byte = qs[32 * c + l_idx]
                out[out_base + 64 * c + l_idx] = d1 * float(q_byte & 0x0F) - m1
                out[out_base + 64 * c + 32 + l_idx] = d2 * float(q_byte >> 4) - m2
    return out


def dequant_gguf_q5_k(raw: bytes, num_blocks: int) -> np.ndarray:
    """Decode GGUF_Q5_K blocks (176 bytes / 256 elements) in FP64 per UNCP v0.2 Section 6.3.1."""
    if num_blocks < 0 or len(raw) != num_blocks * 176:
        raise ValueError(f"GGUF_Q5_K expected {num_blocks * 176} bytes, got {len(raw)}")
    out = np.empty(num_blocks * 256, dtype=np.float64)
    for blk in range(num_blocks):
        base = blk * 176
        d = _unpack_fp16_le(raw[base : base + 2])
        dmin = _unpack_fp16_le(raw[base + 2 : base + 4])
        sc, mn = _unpack_q4k_q5k_scales(raw[base + 4 : base + 16])
        qh = raw[base + 16 : base + 48]
        qs = raw[base + 48 : base + 176]
        out_base = blk * 256
        for c in range(4):
            d1 = d * float(sc[2 * c])
            m1 = dmin * float(mn[2 * c])
            d2 = d * float(sc[2 * c + 1])
            m2 = dmin * float(mn[2 * c + 1])
            for l_idx in range(32):
                q_byte = qs[32 * c + l_idx]
                h_byte = qh[l_idx]
                q_lo = (q_byte & 0x0F) + (16 if (h_byte & (1 << (2 * c))) else 0)
                q_hi = (q_byte >> 4) + (16 if (h_byte & (1 << (2 * c + 1))) else 0)
                out[out_base + 64 * c + l_idx] = d1 * float(q_lo) - m1
                out[out_base + 64 * c + 32 + l_idx] = d2 * float(q_hi) - m2
    return out


def dequant_gguf_q6_k(raw: bytes, num_blocks: int) -> np.ndarray:
    """Decode GGUF_Q6_K blocks (210 bytes / 256 elements) in FP64 per UNCP v0.2 Section 6.3.1."""
    if num_blocks < 0 or len(raw) != num_blocks * 210:
        raise ValueError(f"GGUF_Q6_K expected {num_blocks * 210} bytes, got {len(raw)}")
    out = np.empty(num_blocks * 256, dtype=np.float64)
    for blk in range(num_blocks):
        base = blk * 210
        ql = raw[base : base + 128]
        qh = raw[base + 128 : base + 192]
        scales = struct.unpack("<16b", raw[base + 192 : base + 208])
        d = _unpack_fp16_le(raw[base + 208 : base + 210])
        out_base = blk * 256
        for h in range(2):
            e_off = 128 * h
            ql_off = 64 * h
            qh_off = 32 * h
            sc_off = 8 * h
            for l_idx in range(32):
                is_idx = l_idx // 16
                q1 = ((ql[ql_off + l_idx] & 0x0F) | (((qh[qh_off + l_idx] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_off + l_idx + 32] & 0x0F) | (((qh[qh_off + l_idx] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_off + l_idx] >> 4) | (((qh[qh_off + l_idx] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_off + l_idx + 32] >> 4) | (((qh[qh_off + l_idx] >> 6) & 3) << 4)) - 32
                out[out_base + e_off + l_idx + 0] = d * float(scales[sc_off + is_idx + 0]) * float(q1)
                out[out_base + e_off + l_idx + 32] = d * float(scales[sc_off + is_idx + 2]) * float(q2)
                out[out_base + e_off + l_idx + 64] = d * float(scales[sc_off + is_idx + 4]) * float(q3)
                out[out_base + e_off + l_idx + 96] = d * float(scales[sc_off + is_idx + 6]) * float(q4)
    return out


def encode_gguf_q8_0(arr: np.ndarray) -> bytes:
    """Encode a 1D or row-aligned float array into normative GGUF_Q8_0 blocks."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0 or (flat.size % 32) != 0:
        raise ValueError(f"GGUF_Q8_0 element count must be a non-zero multiple of 32, got {flat.size}")
    out = bytearray()
    for blk in range(flat.size // 32):
        seg = flat[blk * 32 : (blk + 1) * 32]
        amax = float(np.max(np.abs(seg)))
        d = amax / 127.0 if amax > 0.0 else 0.0
        d_f16 = float(np.float16(d))
        if d_f16 != 0.0:
            qs = np.clip(np.rint(seg / d_f16), -127, 127).astype(np.int8)
        else:
            qs = np.zeros(32, dtype=np.int8)
        out.extend(np.float16(d_f16).astype("<f2").tobytes())
        out.extend(qs.tobytes())
    return bytes(out)


def encode_mxfp4(arr: np.ndarray) -> bytes:
    """Encode a float array into normative OCP MXFP4 blocks (17 bytes / 32 elements)."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0 or (flat.size % 32) != 0:
        raise ValueError(f"MXFP4 element count must be a non-zero multiple of 32, got {flat.size}")
    pos_vals = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    out = bytearray()
    for blk in range(flat.size // 32):
        seg = flat[blk * 32 : (blk + 1) * 32]
        amax = float(np.max(np.abs(seg)))
        if amax == 0.0:
            e8m0 = 127
        else:
            exp = int(np.ceil(np.log2(amax / 6.0)))
            e8m0 = max(0, min(254, exp + 127))
        scale = float(2.0 ** (e8m0 - 127))
        nibbles = [0] * 32
        for j in range(32):
            v = float(seg[j])
            sign_bit = 8 if v < 0.0 else 0
            mag_idx = int(np.argmin(np.abs(pos_vals - (abs(v) / scale))))
            nibbles[j] = sign_bit | mag_idx
        out.append(e8m0)
        for i in range(16):
            out.append((nibbles[2 * i] & 0x0F) | ((nibbles[2 * i + 1] & 0x0F) << 4))
    return bytes(out)


def _build_golden_q4_k_fixture() -> tuple[bytes, np.ndarray]:
    """Construct an independent hand-verified 256-element GGUF_Q4_K fixture."""
    d_bytes = np.float16(0.5).astype("<f2").tobytes()
    dmin_bytes = np.float16(0.25).astype("<f2").tobytes()
    sc = [2, 3, 5, 7, 19, 23, 37, 41]
    mn = [1, 2, 0, 3, 17, 21, 33, 45]
    scales = bytearray(12)
    for j in range(4):
        scales[j] = (sc[j] & 0x3F) | (((sc[j + 4] >> 4) & 0x03) << 6)
        scales[j + 4] = (mn[j] & 0x3F) | (((mn[j + 4] >> 4) & 0x03) << 6)
        scales[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    qs = bytearray(128)
    for c in range(4):
        for l_idx in range(32):
            lo = (l_idx + c) & 0x0F
            hi = (15 - l_idx + c) & 0x0F
            qs[32 * c + l_idx] = lo | (hi << 4)
    raw = d_bytes + dmin_bytes + bytes(scales) + bytes(qs)
    expected = np.empty(256, dtype=np.float64)
    for c in range(4):
        for l_idx in range(32):
            lo = (l_idx + c) & 0x0F
            hi = (15 - l_idx + c) & 0x0F
            expected[64 * c + l_idx] = 0.5 * sc[2 * c] * lo - 0.25 * mn[2 * c]
            expected[64 * c + 32 + l_idx] = 0.5 * sc[2 * c + 1] * hi - 0.25 * mn[2 * c + 1]
    return raw, expected


def _build_golden_q5_k_fixture() -> tuple[bytes, np.ndarray]:
    """Construct an independent hand-verified 256-element GGUF_Q5_K fixture."""
    d_bytes = np.float16(0.25).astype("<f2").tobytes()
    dmin_bytes = np.float16(0.5).astype("<f2").tobytes()
    sc = [4, 6, 8, 10, 18, 22, 34, 50]
    mn = [1, 0, 2, 1, 16, 20, 32, 36]
    scales = bytearray(12)
    for j in range(4):
        scales[j] = (sc[j] & 0x3F) | (((sc[j + 4] >> 4) & 0x03) << 6)
        scales[j + 4] = (mn[j] & 0x3F) | (((mn[j + 4] >> 4) & 0x03) << 6)
        scales[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    qh = bytes((1 << (l_idx % 8)) | (1 << ((l_idx + 3) % 8)) for l_idx in range(32))
    qs = bytes(((l_idx % 16) | (((15 - l_idx) % 16) << 4)) for l_idx in range(128))
    raw = d_bytes + dmin_bytes + bytes(scales) + qh + qs
    expected = np.empty(256, dtype=np.float64)
    for c in range(4):
        for l_idx in range(32):
            qb = qs[32 * c + l_idx]
            hb = qh[l_idx]
            q_lo = (qb & 0x0F) + (16 if (hb & (1 << (2 * c))) else 0)
            q_hi = (qb >> 4) + (16 if (hb & (1 << (2 * c + 1))) else 0)
            expected[64 * c + l_idx] = 0.25 * sc[2 * c] * q_lo - 0.5 * mn[2 * c]
            expected[64 * c + 32 + l_idx] = 0.25 * sc[2 * c + 1] * q_hi - 0.5 * mn[2 * c + 1]
    return raw, expected


def _build_golden_q6_k_fixture() -> tuple[bytes, np.ndarray]:
    """Construct an independent hand-verified 256-element GGUF_Q6_K fixture."""
    ql = bytes(((i * 3 + 1) & 0xFF) for i in range(128))
    qh = bytes(((i * 5 + 0xA5) & 0xFF) for i in range(64))
    scales_list = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16]
    scales_bytes = struct.pack("<16b", *scales_list)
    d_bytes = np.float16(0.125).astype("<f2").tobytes()
    raw = ql + qh + scales_bytes + d_bytes
    expected = np.empty(256, dtype=np.float64)
    for h in range(2):
        e_off = 128 * h
        ql_off = 64 * h
        qh_off = 32 * h
        sc_off = 8 * h
        for l_idx in range(32):
            is_idx = l_idx // 16
            q1 = ((ql[ql_off + l_idx] & 0x0F) | (((qh[qh_off + l_idx] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + l_idx + 32] & 0x0F) | (((qh[qh_off + l_idx] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + l_idx] >> 4) | (((qh[qh_off + l_idx] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + l_idx + 32] >> 4) | (((qh[qh_off + l_idx] >> 6) & 3) << 4)) - 32
            expected[e_off + l_idx + 0] = 0.125 * scales_list[sc_off + is_idx + 0] * q1
            expected[e_off + l_idx + 32] = 0.125 * scales_list[sc_off + is_idx + 2] * q2
            expected[e_off + l_idx + 64] = 0.125 * scales_list[sc_off + is_idx + 4] * q3
            expected[e_off + l_idx + 96] = 0.125 * scales_list[sc_off + is_idx + 6] * q4
    return raw, expected


def get_golden_quant_fixtures() -> dict[str, dict[str, Any]]:
    """Return hand-constructed golden binary fixtures for all UNCP v0.2 quantized formats."""
    int4_raw = bytes([0x78, 0xF0, 0x19, 0x6E])
    int4_exp = np.array([-8.0, 7.0, 0.0, -1.0, -7.0, 1.0, -2.0, 6.0], dtype=np.float64) * 0.25

    mxfp4_blk0 = bytes([127]) + bytes([(i & 0x0F) | (((15 - i) & 0x0F) << 4) for i in range(16)])
    mxfp4_blk1 = bytes([129]) + bytes([0x7F] * 16)
    mxfp4_exp0 = np.empty(32, dtype=np.float64)
    for i in range(16):
        mxfp4_exp0[2 * i] = 1.0 * E2M1_TABLE[i & 0x0F]
        mxfp4_exp0[2 * i + 1] = 1.0 * E2M1_TABLE[(15 - i) & 0x0F]
    mxfp4_exp1 = np.tile(np.array([-24.0, 24.0], dtype=np.float64), 16)

    q8_0_d = np.float16(-0.5).astype("<f2").tobytes()
    q8_0_qs = struct.pack("<32b", *([(i - 16) * 4 for i in range(32)]))
    q8_0_raw = q8_0_d + q8_0_qs
    q8_0_exp = -0.5 * np.array([(i - 16) * 4 for i in range(32)], dtype=np.float64)

    q4_k_raw, q4_k_exp = _build_golden_q4_k_fixture()
    q5_k_raw, q5_k_exp = _build_golden_q5_k_fixture()
    q6_k_raw, q6_k_exp = _build_golden_q6_k_fixture()

    return {
        "int4": {"raw": int4_raw, "expected": int4_exp, "num_elems": 8, "scale": 0.25},
        "mxfp4": {"raw": mxfp4_blk0 + mxfp4_blk1, "expected": np.concatenate([mxfp4_exp0, mxfp4_exp1]), "num_elems": 64, "num_blocks": 2, "scale": 1.0},
        "gguf_q8_0": {"raw": q8_0_raw, "expected": q8_0_exp, "num_elems": 32, "num_blocks": 1, "scale": 1.0},
        "gguf_q4_k": {"raw": q4_k_raw, "expected": q4_k_exp, "num_elems": 256, "num_blocks": 1, "scale": 1.0},
        "gguf_q5_k": {"raw": q5_k_raw, "expected": q5_k_exp, "num_elems": 256, "num_blocks": 1, "scale": 1.0},
        "gguf_q6_k": {"raw": q6_k_raw, "expected": q6_k_exp, "num_elems": 256, "num_blocks": 1, "scale": 1.0},
    }
