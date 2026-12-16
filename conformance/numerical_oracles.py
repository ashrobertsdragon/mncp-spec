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
        if saturate:
            return np.clip(arr_f64, -448.0, 448.0).astype(np.float32)
        out = arr_f64.astype(np.float32).copy()
        out[np.abs(arr_f64) > 448.0] = np.nan
        return out
    if dt == "fp8_e5m2":
        if saturate:
            return np.clip(arr_f64, -57344.0, 57344.0).astype(np.float32)
        out = arr_f64.astype(np.float32).copy()
        out[arr_f64 > 57344.0] = np.inf
        out[arr_f64 < -57344.0] = -np.inf
        return out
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
        a_val = a.astype(np.int64)
        b_val = b.astype(np.int64) if b is not None else None
        if subop == SUBOP_ADD:
            res = a_val + b_val
        elif subop == SUBOP_SUB:
            res = a_val - b_val
        elif subop == SUBOP_MUL:
            res = a_val * b_val
        elif subop == SUBOP_SCALE:
            res = a_val * int(scalar)
        elif subop == SUBOP_DIV:
            assert b_val is not None
            b_bc = np.broadcast_to(b_val, np.broadcast_shapes(a_val.shape, b_val.shape))
            a_bc = np.broadcast_to(a_val, b_bc.shape)
            res = np.zeros_like(a_bc, dtype=np.int64)
            nz = b_bc != 0
            res[nz] = np.trunc(a_bc[nz] / b_bc[nz]).astype(np.int64)
        elif subop == SUBOP_MAX:
            res = np.maximum(a_val, b_val)
        elif subop == SUBOP_MIN:
            res = np.minimum(a_val, b_val)
        else:
            raise ValueError(f"Unsupported elemwise subop: {subop}")
        return _cast_output_dtype(res.astype(np.float64), out_dtype)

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


def check_conformance_tolerance(
    actual: np.ndarray,
    expected: np.ndarray,
    op_class: str,
    out_dtype: str,
    k_dim: int = 1,
) -> dict[str, Any]:
    """Verify actual vs. expected arrays against normative UNCP v0.2 Section 6.3.2 tolerances."""
    dt = out_dtype.lower()
    if dt in ("int8", "int4", "int32", "uint32"):
        exact = bool(np.array_equal(actual, expected))
        return {"passed": exact, "max_abs_err": float(np.max(np.abs(actual.astype(np.int64) - expected.astype(np.int64)))) if actual.size else 0.0, "rtol": 0.0, "atol": 0.0}

    if dt == "fp32":
        if op_class == "reduction":
            rtol = 1e-4 * math.sqrt(max(k_dim, 4096) / 4096.0)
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
    passed = bool(np.allclose(act_f, exp_f, rtol=rtol, atol=atol, equal_nan=True))
    finite_mask = np.isfinite(act_f) & np.isfinite(exp_f)
    max_abs = float(np.max(np.abs(act_f[finite_mask] - exp_f[finite_mask]))) if np.any(finite_mask) else 0.0
    return {"passed": passed, "max_abs_err": max_abs, "rtol": rtol, "atol": atol}
