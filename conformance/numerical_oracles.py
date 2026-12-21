"""Independent FP64 numerical reference oracles derived solely from UNCP v0.2 Section 6.3."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SUBOP_ADD = 0
SUBOP_SUB = 1
SUBOP_MUL = 2
SUBOP_SCALE = 3
SUBOP_DIV = 4
SUBOP_MAX = 5
SUBOP_MIN = 6
ACT_SILU = 0
ACT_GELU_EXACT = 1
ACT_GELU_TANH = 2
ACT_RELU = 3
ACT_SWIGLU_GATED = 4
ACT_GEGLU_GATED = 5

DTYPE_ELEM_BYTES: dict[str, int] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "int8": 1,
    "int32": 4,
    "uint32": 4,
}


def _round_rne_float_to_int(arr: np.ndarray, bits: int, signed: bool) -> np.ndarray:
    """Round using IEEE 754 RNE and saturate to two's-complement or unsigned bounds."""
    rounded = np.rint(arr.astype(np.float64))
    if signed:
        lo = -(1 << (bits - 1))
        hi = (1 << (bits - 1)) - 1
    else:
        lo = 0
        hi = (1 << bits) - 1
    clipped = np.clip(rounded, lo, hi)
    return clipped.astype(np.int64)


def _fp8_e4m3_to_f64(code: int) -> float:
    """Decode one OCP OFP8 v1.0 E4M3 byte to float64."""
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0x0F
    mant = code & 0x07
    if exp == 0:
        return sign * (mant * (2.0 ** -9))
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _fp8_e5m2_to_f64(code: int) -> float:
    """Decode one OCP OFP8 v1.0 E5M2 byte to float64."""
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 2) & 0x1F
    mant = code & 0x03
    if exp == 0:
        return sign * (mant * (2.0 ** -16))
    if exp == 31:
        if mant == 0:
            return sign * float("inf")
        return float("nan")
    return sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15))


def _round_fp8_scalar(val: float, is_e4m3: bool, saturate: bool) -> float:
    """Round one scalar float64 value onto the exact OCP OFP8 v1.0 RNE representable grid."""
    if math.isnan(val):
        return float("nan")
    sign = -1.0 if math.copysign(1.0, val) < 0.0 else 1.0
    aval = abs(val)
    max_val = 448.0 if is_e4m3 else 57344.0
    if math.isinf(aval):
        if saturate:
            return sign * max_val
        return float("nan") if is_e4m3 else sign * float("inf")
    if aval > max_val:
        if saturate:
            return sign * max_val
        return float("nan") if is_e4m3 else sign * float("inf")
    min_normal = 2.0 ** -6 if is_e4m3 else 2.0 ** -14
    step_sub = 2.0 ** -9 if is_e4m3 else 2.0 ** -16
    if aval < min_normal:
        q = aval / step_sub
        fl = math.floor(q)
        frac = q - fl
        if frac > 0.5 or (frac == 0.5 and (int(fl) & 1) == 1):
            fl += 1.0
        return sign * (fl * step_sub)
    bias = 7 if is_e4m3 else 15
    mant_bits = 3 if is_e4m3 else 2
    mant_scale = 1 << mant_bits
    exp_u = math.floor(math.log2(aval))
    exp_field = exp_u + bias
    sig = aval / (2.0 ** exp_u)
    q = (sig - 1.0) * mant_scale
    fl = math.floor(q)
    frac = q - fl
    if frac > 0.5 or (frac == 0.5 and (int(fl) & 1) == 1):
        fl += 1.0
    if fl >= mant_scale:
        fl = 0.0
        exp_field += 1
    max_exp = 15 if is_e4m3 else 30
    max_mant = 6 if is_e4m3 else 3
    if exp_field > max_exp or (is_e4m3 and exp_field == 15 and fl > max_mant):
        if saturate:
            return sign * max_val
        return float("nan") if is_e4m3 else sign * float("inf")
    return sign * (1.0 + fl / float(mant_scale)) * (2.0 ** (exp_field - bias))


def _round_fp8_array(arr_f64: np.ndarray, is_e4m3: bool, saturate: bool) -> np.ndarray:
    """Round an array of float64 values onto the exact OCP OFP8 v1.0 RNE grid."""
    flat = np.asarray(arr_f64, dtype=np.float64).ravel()
    out = np.empty(flat.shape, dtype=np.float32)
    for idx in range(flat.size):
        out[idx] = np.float32(_round_fp8_scalar(float(flat[idx]), is_e4m3=is_e4m3, saturate=saturate))
    return out.reshape(arr_f64.shape)


def _cast_output_dtype(arr_f64: np.ndarray, out_dtype: str, saturate: bool = True) -> np.ndarray:
    """Convert FP64 reference result to target UNCP output dtype."""
    dt = out_dtype.lower()
    if dt == "fp32":
        return arr_f64.astype(np.float32)
    if dt == "fp16":
        return arr_f64.astype(np.float16)
    if dt == "bf16":
        f32_bits = arr_f64.astype(np.float32).view(np.uint32)
        nan_mask = np.isnan(arr_f64)
        lsb = (f32_bits >> 16) & 1
        rounded_bits = f32_bits + 0x7FFF + lsb
        truncated = (rounded_bits & np.uint32(0xFFFF0000)).view(np.float32)
        if np.any(nan_mask):
            truncated = truncated.copy()
            truncated[nan_mask] = np.nan
        return truncated
    if dt == "fp8_e4m3":
        return _round_fp8_array(arr_f64, is_e4m3=True, saturate=saturate)
    if dt == "fp8_e5m2":
        return _round_fp8_array(arr_f64, is_e4m3=False, saturate=saturate)
    if dt == "int8":
        return _round_rne_float_to_int(arr_f64, 8, signed=True).astype(np.int8)
    if dt == "int4":
        return _round_rne_float_to_int(arr_f64, 4, signed=True).astype(np.int8)
    if dt == "int32":
        return _round_rne_float_to_int(arr_f64, 32, signed=True).astype(np.int32)
    if dt == "uint32":
        return _round_rne_float_to_int(arr_f64, 32, signed=False).astype(np.uint32)
    raise ValueError(f"Unsupported output dtype: {out_dtype}")


def oracle_gemm(
    a: np.ndarray,
    b: np.ndarray,
    bias: np.ndarray | None = None,
    alpha: float = 1.0,
    trans_a: bool = False,
    trans_b: bool = True,
    out_dtype: str = "fp32",
    saturate: bool = True,
) -> np.ndarray:
    """Compute independent FP64 reference Y = alpha * (op(A) @ op(B)) + bias."""
    op_a = a.astype(np.float64).T if trans_a else a.astype(np.float64)
    op_b = b.astype(np.float64).T if trans_b else b.astype(np.float64)
    res = np.float64(alpha) * (op_a @ op_b)
    if bias is not None:
        res = res + bias.astype(np.float64)
    return _cast_output_dtype(res, out_dtype, saturate=saturate)


def oracle_gemv(
    a: np.ndarray,
    b: np.ndarray,
    bias: np.ndarray | None = None,
    alpha: float = 1.0,
    trans_b: bool = True,
    out_dtype: str = "fp32",
    saturate: bool = True,
) -> np.ndarray:
    """Compute independent FP64 reference for M=1 OP_GEMV specialization."""
    a_2d = np.atleast_2d(a)
    if a_2d.shape[0] != 1:
        raise ValueError(f"OP_GEMV requires M=1, got shape {a_2d.shape}")
    return oracle_gemm(
        a_2d,
        b,
        bias=bias,
        alpha=alpha,
        trans_a=False,
        trans_b=trans_b,
        out_dtype=out_dtype,
        saturate=saturate,
    )


def oracle_elemwise(
    a: np.ndarray,
    b: np.ndarray | None,
    subop: int,
    scalar: float = 1.0,
    out_dtype: str = "fp32",
    is_integer: bool = False,
) -> np.ndarray:
    """Compute independent FP64/int64 reference for OP_ELEMWISE with NumPy broadcasting."""
    if is_integer:
        dt_l = out_dtype.lower()
        is_u32 = dt_l == "uint32"
        work_dt = np.uint64 if is_u32 else np.int64
        a_val = a.astype(work_dt)
        b_val = b.astype(work_dt) if b is not None else None
        if subop == SUBOP_ADD:
            res = a_val + b_val
        elif subop == SUBOP_SUB:
            assert b_val is not None
            if is_u32:
                res = np.where(a_val >= b_val, a_val - b_val, np.uint64(0))
            else:
                res = a_val - b_val
        elif subop == SUBOP_MUL:
            res = a_val * b_val
        elif subop == SUBOP_SCALE:
            sc_val = np.uint64(int(scalar) & 0xFFFFFFFF) if is_u32 else np.int64(int(scalar))
            res = a_val * sc_val
        elif subop == SUBOP_DIV:
            assert b_val is not None
            b_bc = np.broadcast_to(b_val, np.broadcast_shapes(a_val.shape, b_val.shape))
            a_bc = np.broadcast_to(a_val, b_bc.shape)
            res = np.zeros_like(a_bc, dtype=work_dt)
            nz = b_bc != 0
            if is_u32:
                res[nz] = a_bc[nz] // b_bc[nz]
            else:
                res[nz] = np.trunc(a_bc[nz] / b_bc[nz]).astype(np.int64)
                if dt_l == "int32":
                    sat_mask = (a_bc == -2147483648) & (b_bc == -1)
                    res[sat_mask] = 2147483647
        elif subop == SUBOP_MAX:
            res = np.maximum(a_val, b_val)
        elif subop == SUBOP_MIN:
            res = np.minimum(a_val, b_val)
        else:
            raise ValueError(f"Unsupported elemwise subop: {subop}")
        if is_u32:
            return np.clip(res, 0, 0xFFFFFFFF).astype(np.uint32)
        if dt_l == "int8":
            return np.clip(res, -128, 127).astype(np.int8)
        if dt_l == "int4":
            return np.clip(res, -8, 7).astype(np.int8)
        if dt_l == "int32":
            return np.clip(res, -2147483648, 2147483647).astype(np.int32)
        raise ValueError(f"Unsupported integer output dtype: {out_dtype}")

    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64) if b is not None else None
    if subop == SUBOP_ADD:
        res_f = a_f + b_f
    elif subop == SUBOP_SUB:
        res_f = a_f - b_f
    elif subop == SUBOP_MUL:
        res_f = a_f * b_f
    elif subop == SUBOP_SCALE:
        res_f = a_f * np.float64(scalar)
    elif subop == SUBOP_DIV:
        res_f = a_f / b_f
    elif subop == SUBOP_MAX:
        res_f = np.maximum(a_f, b_f)
    elif subop == SUBOP_MIN:
        res_f = np.minimum(a_f, b_f)
    else:
        raise ValueError(f"Unsupported elemwise subop: {subop}")
    return _cast_output_dtype(res_f, out_dtype)


def oracle_quant_cast(
    x: np.ndarray,
    src_dtype: str,
    dst_dtype: str,
    scale: float = 1.0,
    saturate: bool = True,
) -> np.ndarray:
    """Compute independent FP64 reference for OP_QUANT_CAST RNE and saturation rules."""
    src = src_dtype.lower()
    dst = dst_dtype.lower()
    scalar_int_types = {"int8", "int4"}
    if (src in scalar_int_types) ^ (dst in scalar_int_types):
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"OP_QUANT_CAST scalar scale must be finite and > 0, got {scale}")

    x_f64 = x.astype(np.float64)
    if src in scalar_int_types and dst not in scalar_int_types:
        scaled = x_f64 * np.float64(scale)
        return _cast_output_dtype(scaled, dst, saturate=saturate)
    if dst in scalar_int_types and src not in scalar_int_types:
        scaled = x_f64 / np.float64(scale)
        return _cast_output_dtype(scaled, dst, saturate=saturate)
    return _cast_output_dtype(x_f64, dst, saturate=saturate)


def oracle_gemm_dot_abs(
    a: np.ndarray,
    b: np.ndarray,
    bias: np.ndarray | None = None,
    alpha: float = 1.0,
    trans_a: bool = False,
    trans_b: bool = True,
) -> np.ndarray:
    """Compute |alpha| * (|op(A)| @ |op(B)|) + |bias| for Higham condition-aware bounds."""
    op_a = np.abs(a.astype(np.float64)).T if trans_a else np.abs(a.astype(np.float64))
    op_b = np.abs(b.astype(np.float64)).T if trans_b else np.abs(b.astype(np.float64))
    res = abs(float(alpha)) * (op_a @ op_b)
    if bias is not None:
        res = res + np.abs(bias.astype(np.float64))
    return res


def oracle_rms_norm(
    x: np.ndarray,
    weight: np.ndarray | None = None,
    eps: float = 1e-6,
    unit_offset_gemma: bool = False,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_RMS_NORM along the last axis."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"OP_RMS_NORM requires finite eps > 0, got {eps}")
    x_f = x.astype(np.float64)
    rms = np.sqrt(np.mean(x_f * x_f, axis=-1, keepdims=True) + np.float64(eps))
    normed = x_f / rms
    if weight is not None:
        w_f = weight.astype(np.float64) + (1.0 if unit_offset_gemma else 0.0)
        normed = normed * w_f
    elif unit_offset_gemma:
        normed = normed * 2.0
    return _cast_output_dtype(normed, out_dtype)


def oracle_layer_norm(
    x: np.ndarray,
    weight: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    eps: float = 1e-5,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_LAYER_NORM along the last axis."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"OP_LAYER_NORM requires finite eps > 0, got {eps}")
    x_f = x.astype(np.float64)
    mu = np.mean(x_f, axis=-1, keepdims=True)
    var = np.mean((x_f - mu) ** 2, axis=-1, keepdims=True)
    res = (x_f - mu) / np.sqrt(var + np.float64(eps))
    if weight is not None:
        res = res * weight.astype(np.float64)
    if bias is not None:
        res = res + bias.astype(np.float64)
    return _cast_output_dtype(res, out_dtype)


def yarn_attn_factor(factor: float, mscale_hf: float = 1.0) -> float:
    """Compute precomputed linear YaRN attn_factor = 0.1 * mscale_hf * ln(factor) + 1.0."""
    if factor <= 1.0:
        return 1.0
    return float(0.1 * mscale_hf * math.log(factor) + 1.0)


def _rope_inv_freq_scaled(
    d_r: int,
    theta: float,
    scaling_type: int = 0,
    factor: float = 1.0,
    low_freq_factor: float = 0.0,
    high_freq_factor: float = 0.0,
    orig_ctx_len: int = 0,
    freq_factors: np.ndarray | None = None,
) -> np.ndarray:
    """Compute independent FP64 inverse frequencies for all 6 UNCP v0.3 RoPE scaling modes."""
    half = d_r // 2
    base = np.array([theta ** (-2.0 * j / float(d_r)) for j in range(half)], dtype=np.float64)
    if scaling_type == 0:
        if factor not in (0.0, 1.0):
            raise ValueError(f"ROPE_SCALE_NONE expects factor 0 or 1, got {factor}")
        return base
    if scaling_type == 1:
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"ROPE_SCALE_LINEAR requires finite factor > 0, got {factor}")
        return base / np.float64(factor)
    if scaling_type == 2:
        if not math.isfinite(factor) or factor <= 0.0 or d_r <= 2:
            raise ValueError(f"ROPE_SCALE_NTK requires factor > 0 and d_r > 2, got {factor}, {d_r}")
        theta_eff = np.float64(theta) * (np.float64(factor) ** (float(d_r) / float(d_r - 2)))
        return np.array([theta_eff ** (-2.0 * j / float(d_r)) for j in range(half)], dtype=np.float64)
    if scaling_type == 3:
        if (
            not math.isfinite(factor)
            or factor <= 0.0
            or low_freq_factor <= 0.0
            or high_freq_factor <= low_freq_factor
            or orig_ctx_len <= 0
        ):
            raise ValueError("Invalid ROPE_SCALE_LLAMA3 parameters")
        low_w = float(orig_ctx_len) / float(low_freq_factor)
        high_w = float(orig_ctx_len) / float(high_freq_factor)
        out = np.empty_like(base)
        for j, bf in enumerate(base):
            wavelen = 2.0 * math.pi / float(bf)
            if wavelen < high_w:
                out[j] = bf
            elif wavelen > low_w:
                out[j] = bf / factor
            else:
                smooth = (float(orig_ctx_len) / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                out[j] = (1.0 - smooth) * (bf / factor) + smooth * bf
        return out
    if scaling_type == 4:
        if (
            theta <= 1.0
            or not math.isfinite(factor)
            or factor <= 0.0
            or low_freq_factor <= 0.0
            or high_freq_factor <= low_freq_factor
            or orig_ctx_len <= 0
        ):
            raise ValueError("Invalid ROPE_SCALE_YARN parameters")

        def _corr_dim(rot: float) -> float:
            return (float(d_r) * math.log(float(orig_ctx_len) / (rot * 2.0 * math.pi))) / (2.0 * math.log(theta))

        low = max(math.floor(_corr_dim(high_freq_factor)), 0.0)
        high = min(math.ceil(_corr_dim(low_freq_factor)), float(d_r - 1))
        denom = 0.001 if high == low else (high - low)
        out = np.empty_like(base)
        for j, bf in enumerate(base):
            ramp = min(max((float(j) - low) / denom, 0.0), 1.0)
            out[j] = (bf / factor) * ramp + bf * (1.0 - ramp)
        return out
    if scaling_type == 5:
        if freq_factors is None:
            raise ValueError("ROPE_SCALE_FREQ_FACTORS requires freq_factors array")
        ff = np.asarray(freq_factors, dtype=np.float64)
        if ff.shape != (half,) or not np.all(np.isfinite(ff)) or np.any(ff <= 0.0):
            raise ValueError("Invalid freq_factors array")
        return base / ff
    raise ValueError(f"Unsupported scaling_type: {scaling_type}")


def oracle_rope_scaled(
    x: np.ndarray,
    theta: float = 10000.0,
    rotary_dim: int = 0,
    pos_offset: int = 0,
    pos_ids: np.ndarray | None = None,
    neox_style: bool = False,
    scaling_type: int = 0,
    factor: float = 1.0,
    low_freq_factor: float = 0.0,
    high_freq_factor: float = 0.0,
    orig_ctx_len: int = 0,
    attn_factor: float = 0.0,
    freq_factors: np.ndarray | None = None,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for UNCP v0.3 parameterized scaled OP_ROPE."""
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"OP_ROPE requires finite theta > 0, got {theta}")
    if not math.isfinite(attn_factor) or attn_factor < 0.0:
        raise ValueError(f"OP_ROPE requires finite attn_factor >= 0, got {attn_factor}")
    x_f = x.astype(np.float64).copy()
    was_3d = x_f.ndim == 3
    if was_3d:
        x_f = x_f[np.newaxis, ...]
    if x_f.ndim != 4:
        raise ValueError(f"OP_ROPE expects rank 3 or 4, got {x.ndim}")
    batch, seq_len, _, head_dim = x_f.shape
    d_r = head_dim if rotary_dim == 0 else rotary_dim
    if d_r <= 0 or (d_r % 2) != 0 or d_r > head_dim:
        raise ValueError(f"Invalid rotary_dim {d_r} for head_dim {head_dim}")
    half = d_r // 2
    inv_freq = _rope_inv_freq_scaled(
        d_r,
        theta,
        scaling_type=scaling_type,
        factor=factor,
        low_freq_factor=low_freq_factor,
        high_freq_factor=high_freq_factor,
        orig_ctx_len=orig_ctx_len,
        freq_factors=freq_factors,
    )
    attn_eff = 1.0 if attn_factor == 0.0 else float(attn_factor)
    out = x_f.copy()
    for b in range(batch):
        for t in range(seq_len):
            pos = float(pos_ids[b, t]) if pos_ids is not None else float(pos_offset + t)
            angles = pos * inv_freq
            cos_a = (np.cos(angles) * attn_eff)[np.newaxis, :]
            sin_a = (np.sin(angles) * attn_eff)[np.newaxis, :]
            if neox_style:
                xa = x_f[b, t, :, :half]
                xb = x_f[b, t, :, half:d_r]
                out[b, t, :, :half] = xa * cos_a - xb * sin_a
                out[b, t, :, half:d_r] = xa * sin_a + xb * cos_a
            else:
                xa = x_f[b, t, :, 0:d_r:2]
                xb = x_f[b, t, :, 1:d_r:2]
                out[b, t, :, 0:d_r:2] = xa * cos_a - xb * sin_a
                out[b, t, :, 1:d_r:2] = xa * sin_a + xb * cos_a
    if was_3d:
        out = out[0]
    return _cast_output_dtype(out, out_dtype)


def oracle_rope(
    x: np.ndarray,
    theta: float = 10000.0,
    rotary_dim: int = 0,
    pos_offset: int = 0,
    pos_ids: np.ndarray | None = None,
    neox_style: bool = False,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_ROPE (interleaved or NeoX split-half)."""
    return oracle_rope_scaled(
        x,
        theta=theta,
        rotary_dim=rotary_dim,
        pos_offset=pos_offset,
        pos_ids=pos_ids,
        neox_style=neox_style,
        scaling_type=0,
        factor=1.0,
        attn_factor=0.0,
        out_dtype=out_dtype,
    )


def oracle_softmax(
    x: np.ndarray,
    log_softmax: bool = False,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_SOFTMAX including all-(-Inf) row handling."""
    x_f = x.astype(np.float64)
    orig_shape = x_f.shape
    cols = orig_shape[-1]
    x_2d = x_f.reshape(-1, cols)
    out_2d = np.empty_like(x_2d, dtype=np.float64)
    for r in range(x_2d.shape[0]):
        row = x_2d[r]
        if np.any(np.isnan(row)) or np.any(np.isposinf(row)):
            out_2d[r, :] = np.nan
            continue
        if np.all(np.isneginf(row)):
            out_2d[r, :] = -np.inf if log_softmax else 0.0
            continue
        m = np.max(row)
        ex = np.exp(row - m)
        s = np.sum(ex)
        if log_softmax:
            out_2d[r, :] = (row - m) - math.log(float(s))
        else:
            out_2d[r, :] = ex / s
    return _cast_output_dtype(out_2d.reshape(orig_shape), out_dtype)


def oracle_act(
    x: np.ndarray,
    act_type: int,
    up: np.ndarray | None = None,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for all 6 OP_ACT variants."""
    x_f = x.astype(np.float64)
    if act_type == ACT_SILU:
        res = x_f / (1.0 + np.exp(-np.clip(x_f, -709.0, 709.0)))
    elif act_type == ACT_GELU_EXACT:
        erf_vec = np.vectorize(math.erf, otypes=[np.float64])
        res = 0.5 * x_f * (1.0 + erf_vec(x_f / math.sqrt(2.0)))
    elif act_type == ACT_GELU_TANH:
        c = math.sqrt(2.0 / math.pi)
        res = 0.5 * x_f * (1.0 + np.tanh(c * (x_f + 0.044715 * (x_f ** 3))))
    elif act_type == ACT_RELU:
        res = np.maximum(0.0, x_f)
    elif act_type == ACT_SWIGLU_GATED:
        assert up is not None
        silu = x_f / (1.0 + np.exp(-np.clip(x_f, -709.0, 709.0)))
        res = silu * up.astype(np.float64)
    elif act_type == ACT_GEGLU_GATED:
        assert up is not None
        c = math.sqrt(2.0 / math.pi)
        gelu = 0.5 * x_f * (1.0 + np.tanh(c * (x_f + 0.044715 * (x_f ** 3))))
        res = gelu * up.astype(np.float64)
    else:
        raise ValueError(f"Unsupported act_type: {act_type}")
    return _cast_output_dtype(res, out_dtype)


def oracle_embed_lookup(
    token_ids: np.ndarray,
    table: np.ndarray,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_EMBED_LOOKUP."""
    ids = np.asarray(token_ids, dtype=np.int64).ravel()
    vocab_size = table.shape[0]
    if np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError("token_id out of bounds for embed_table")
    selected = table[ids].astype(np.float64)
    return _cast_output_dtype(selected, out_dtype)


def oracle_sdpa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    attn_mask: np.ndarray | None = None,
    scale: float = 0.0,
    causal: bool = False,
    seq_pos: int | None = None,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_SDPA with GQA and asymmetric MLA dims."""
    q_f = q.astype(np.float64)
    k_f = k.astype(np.float64)
    v_f = v.astype(np.float64)
    if q_f.ndim == 3:
        q_f = q_f[np.newaxis, ...]
        k_f = k_f[np.newaxis, ...]
        v_f = v_f[np.newaxis, ...]
    batch, q_len, num_q_heads, qk_dim = q_f.shape
    _, kv_len, num_kv_heads, _ = k_f.shape
    v_dim = v_f.shape[-1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    gqa = num_q_heads // num_kv_heads
    sc = (1.0 / math.sqrt(float(qk_dim))) if scale == 0.0 else float(scale)
    base_pos = seq_pos if seq_pos is not None else (kv_len - q_len)
    out = np.empty((batch, q_len, num_q_heads, v_dim), dtype=np.float64)
    for b in range(batch):
        for hq in range(num_q_heads):
            hk = hq // gqa
            scores = (q_f[b, :, hq, :] @ k_f[b, :, hk, :].T) * sc
            if attn_mask is not None:
                m_bc = np.broadcast_to(attn_mask.astype(np.float64), (batch, num_q_heads, q_len, kv_len))
                scores = scores + m_bc[b, hq]
            if causal:
                for qi in range(q_len):
                    q_abs = base_pos + qi
                    if q_abs + 1 < kv_len:
                        scores[qi, max(0, q_abs + 1) :] = -np.inf
            probs = np.empty((q_len, kv_len), dtype=np.float64)
            for qi in range(q_len):
                row = scores[qi]
                if np.any(np.isnan(row)) or np.any(np.isposinf(row)):
                    probs[qi, :] = np.nan
                elif np.all(np.isneginf(row)):
                    probs[qi, :] = 0.0
                else:
                    mx = np.max(row)
                    ex = np.exp(row - mx)
                    probs[qi, :] = ex / np.sum(ex)
            out[b, :, hq, :] = probs @ v_f[b, :, hk, :]
    return _cast_output_dtype(out, out_dtype)


def oracle_moe_route(
    logits: np.ndarray,
    top_k: int,
    renorm: bool = True,
    sigmoid_gate: bool = False,
    eps: float = 1e-6,
    router_bias: np.ndarray | None = None,
    n_group: int = 0,
    topk_group: int = 0,
    route_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute independent FP64 reference for OP_MOE_ROUTE with bias, group-topK, and tie-breaking."""
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"OP_MOE_ROUTE requires finite eps >= 0, got {eps}")
    if not math.isfinite(route_scale) or route_scale <= 0.0:
        raise ValueError(f"OP_MOE_ROUTE requires finite route_scale > 0, got {route_scale}")
    x = logits.astype(np.float64)
    num_tokens, num_experts = x.shape
    if top_k < 1 or top_k > num_experts:
        raise ValueError(f"Invalid top_k={top_k} for num_experts={num_experts}")
    if n_group > 0:
        if num_experts % n_group != 0 or topk_group < 1 or topk_group > n_group:
            raise ValueError(f"Invalid n_group={n_group}, topk_group={topk_group}")
        group_size = num_experts // n_group
        if top_k > topk_group * group_size:
            raise ValueError("top_k exceeds topk_group * group_size")

    if sigmoid_gate:
        probs = 1.0 / (1.0 + np.exp(-np.clip(x, -709.0, 709.0)))
    else:
        probs = np.empty_like(x, dtype=np.float64)
        for t in range(num_tokens):
            mx = np.max(x[t])
            ex = np.exp(x[t] - mx)
            probs[t] = ex / np.sum(ex)

    sel_scores = probs.copy()
    if router_bias is not None:
        sel_scores = sel_scores + router_bias.astype(np.float64)

    weights = np.empty((num_tokens, top_k), dtype=np.float32)
    indices = np.empty((num_tokens, top_k), dtype=np.uint32)
    for t in range(num_tokens):
        if n_group > 0:
            group_size = num_experts // n_group
            g_scores: list[tuple[float, int]] = []
            for g in range(n_group):
                seg = sel_scores[t, g * group_size : (g + 1) * group_size]
                top2 = sorted(seg.tolist(), reverse=True)[: min(2, group_size)]
                g_scores.append((float(sum(top2)), g))
            g_scores.sort(key=lambda item: (-item[0], item[1]))
            allowed = []
            for _, g in g_scores[:topk_group]:
                allowed.extend(range(g * group_size, (g + 1) * group_size))
        else:
            allowed = list(range(num_experts))
        order = sorted(allowed, key=lambda idx: (-sel_scores[t, idx], idx))
        chosen = order[:top_k]
        w = np.array([probs[t, idx] for idx in chosen], dtype=np.float64)
        if renorm:
            w = w / (np.sum(w) + np.float64(eps))
        w = w * np.float64(route_scale)
        weights[t] = w.astype(np.float32)
        indices[t] = np.array(chosen, dtype=np.uint32)
    return weights, indices


def oracle_moe_grouped_gemm(
    a: np.ndarray,
    b_experts: np.ndarray,
    expert_indices: np.ndarray | None = None,
    trans_a: bool = False,
    trans_b: bool = True,
    fixed_batch: bool = False,
    input_per_topk: bool = False,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_MOE_GROUPED_GEMM (indexed MoE or batched MLA)."""
    a_f = a.astype(np.float64)
    b_f = b_experts.astype(np.float64)
    if fixed_batch:
        groups = a_f.shape[0]
        res_list = []
        for g in range(groups):
            op_a = a_f[g].T if trans_a else a_f[g]
            op_b = b_f[g].T if trans_b else b_f[g]
            res_list.append(op_a @ op_b)
        return _cast_output_dtype(np.stack(res_list, axis=0), out_dtype)

    assert expert_indices is not None
    idx = np.asarray(expert_indices, dtype=np.int64)
    num_tokens, top_k = idx.shape
    num_experts = b_f.shape[0]
    if np.any(idx < 0) or np.any(idx >= num_experts):
        raise ValueError("expert_index out of bounds")
    n_dim = b_f.shape[1] if trans_b else b_f.shape[2]
    out = np.empty((num_tokens, top_k, n_dim), dtype=np.float64)
    for t in range(num_tokens):
        for r in range(top_k):
            vec_a = a_f[t, r] if input_per_topk else a_f[t]
            w_mat = b_f[idx[t, r]]
            op_b = w_mat.T if trans_b else w_mat
            out[t, r] = vec_a @ op_b
    return _cast_output_dtype(out, out_dtype)


def oracle_moe_combine(
    expert_out: np.ndarray,
    topk_weights: np.ndarray,
    shared_out: np.ndarray | None = None,
    out_dtype: str = "fp32",
) -> np.ndarray:
    """Compute independent FP64 reference for OP_MOE_COMBINE with optional shared expert sum."""
    e_f = expert_out.astype(np.float64)
    w_f = topk_weights.astype(np.float64)[..., np.newaxis]
    res = np.sum(e_f * w_f, axis=1)
    if shared_out is not None:
        res = res + shared_out.astype(np.float64)
    return _cast_output_dtype(res, out_dtype)


def oracle_tensor_concat(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute independent reference for OP_TENSOR_CONCAT."""
    return np.concatenate([a, b], axis=axis)


def check_inplace_layout_compatible(
    desc_out: dict[str, Any],
    desc_in: dict[str, Any],
) -> tuple[bool, str]:
    """Verify Q3.3 stride-aware exact in-place and bijective non-self-aliasing layout."""
    for key in ("buf_handle", "byte_offset", "dtype", "rank", "dims"):
        if desc_out[key] != desc_in[key]:
            return False, f"Mismatch in {key}"
    rank = int(desc_out["rank"])
    dims = list(desc_out["dims"])[:rank]
    s_out = list(desc_out["strides"])[:rank]
    s_in = list(desc_in["strides"])[:rank]
    elem_bytes = DTYPE_ELEM_BYTES.get(str(desc_out["dtype"]).lower())
    if elem_bytes is None:
        return False, f"In-place unsupported for block-quantized dtype {desc_out['dtype']}"
    non_trivial: list[tuple[int, int]] = []
    for d in range(rank):
        if dims[d] > 1:
            if s_out[d] != s_in[d]:
                return False, f"Stride mismatch on non-trivial axis {d}"
            if s_out[d] < elem_bytes:
                return False, f"Self-aliasing or sub-element stride on axis {d}"
            non_trivial.append((s_out[d], dims[d]))
    non_trivial.sort(key=lambda pair: pair[0])
    for idx in range(len(non_trivial) - 1):
        stride_cur, dim_cur = non_trivial[idx]
        stride_next, _ = non_trivial[idx + 1]
        if stride_next < stride_cur * dim_cur:
            return False, "Overlapping strided axes cause self-aliasing"
    return True, "ok"


def check_conformance_tolerance(
    actual: np.ndarray,
    expected: np.ndarray,
    op_class: str,
    out_dtype: str,
    k_dim: int = 1,
    dot_abs: np.ndarray | None = None,
    quantized_inputs: bool = False,
    ftz_subnormals: bool = False,
) -> dict[str, Any]:
    """Verify actual vs. expected arrays against normative UNCP v0.2 Section 6.3.2 tolerances."""
    dt = out_dtype.lower()
    if dt in ("int8", "int4", "int32", "uint32"):
        exact = bool(np.array_equal(actual, expected))
        return {
            "passed": exact,
            "max_abs_err": float(np.max(np.abs(actual.astype(np.int64) - expected.astype(np.int64)))) if actual.size else 0.0,
            "rtol": 0.0,
            "atol": 0.0,
        }

    if dt == "fp32":
        if op_class == "reduction":
            rtol = 1e-4 if dot_abs is not None else 1e-4 * math.sqrt(max(k_dim, 4096) / 4096.0)
            atol = 1e-5
        else:
            rtol, atol = 1e-5, 1e-6
    elif dt == "fp16":
        rtol, atol = 2e-3, 1e-3
    elif dt == "bf16":
        rtol, atol = 1.6e-2, 1e-2
    elif dt == "fp8_e4m3":
        rtol, atol = 6.25e-2, 1e-2
    elif dt == "fp8_e5m2":
        rtol, atol = 1.25e-1, 1e-2
    else:
        raise ValueError(f"Unsupported tolerance dtype: {out_dtype}")

    act_f = actual.astype(np.float64)
    exp_f = expected.astype(np.float64)
    nan_match = bool(np.array_equal(np.isnan(act_f), np.isnan(exp_f)))
    posinf_match = bool(np.array_equal(np.isposinf(act_f), np.isposinf(exp_f)))
    neginf_match = bool(np.array_equal(np.isneginf(act_f), np.isneginf(exp_f)))
    finite_exp = np.isfinite(exp_f)
    finite_act = np.isfinite(act_f)
    finite_match = bool(np.array_equal(finite_act, finite_exp))

    passed = nan_match and posinf_match and neginf_match and finite_match
    max_abs = 0.0
    if passed and np.any(finite_exp):
        diff = np.zeros_like(exp_f, dtype=np.float64)
        diff[finite_exp] = np.abs(act_f[finite_exp] - exp_f[finite_exp])
        bound = atol + rtol * np.abs(exp_f)
        if dot_abs is not None and op_class == "reduction":
            c_accum = 16.0 if quantized_inputs else 8.0
            gamma_accum = c_accum * math.sqrt(float(max(k_dim, 1))) * (2.0 ** -23)
            bound = bound + gamma_accum * np.asarray(dot_abs, dtype=np.float64)
        if ftz_subnormals and dt in ("fp16", "bf16"):
            min_norm = 6.103515625e-5 if dt == "fp16" else 1.17549435e-38
            sub_mask = np.abs(exp_f) < min_norm
            bound = np.where(sub_mask, np.maximum(bound, min_norm), bound)
        passed = bool(np.all(diff[finite_exp] <= bound[finite_exp]))
        max_abs = float(np.max(diff[finite_exp]))
    return {"passed": passed, "max_abs_err": max_abs, "rtol": rtol, "atol": atol}
