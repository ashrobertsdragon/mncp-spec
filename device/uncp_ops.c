/**
 * @file uncp_ops.c
 * @brief C11 UNCP_LLM_V1 computational primitive and quantization kernels.
 */

#include "uncp_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static bool mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static int set_err(
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr,
    uint8_t sct,
    uint8_t sc,
    uint8_t dnr
) {
    *out_sct = sct;
    *out_sc = sc;
    *out_dnr = dnr;
    return -1;
}

static float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8U);
}

static void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
           | ((uint32_t)p[1] << 8U)
           | ((uint32_t)p[2] << 16U)
           | ((uint32_t)p[3] << 24U);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
    p[2] = (uint8_t)((v >> 16U) & 0xFFU);
    p[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

bool uncp_dtype_is_valid(uint8_t dt) {
    return dt <= UNCP_DTYPE_UINT32;
}

bool uncp_dtype_is_block_quant(uint8_t dt) {
    return dt == UNCP_DTYPE_INT4
           || dt == UNCP_DTYPE_MXFP4
           || dt == UNCP_DTYPE_GGUF_Q4_K
           || dt == UNCP_DTYPE_GGUF_Q8_0
           || dt == UNCP_DTYPE_GGUF_Q6_K
           || dt == UNCP_DTYPE_GGUF_Q5_K;
}

uint32_t uncp_dtype_block_elems(uint8_t dt) {
    switch (dt) {
    case UNCP_DTYPE_INT4:
        return 2U;
    case UNCP_DTYPE_MXFP4:
    case UNCP_DTYPE_GGUF_Q8_0:
        return 32U;
    case UNCP_DTYPE_GGUF_Q4_K:
    case UNCP_DTYPE_GGUF_Q5_K:
    case UNCP_DTYPE_GGUF_Q6_K:
        return 256U;
    default:
        return 1U;
    }
}

uint32_t uncp_dtype_block_bytes(uint8_t dt) {
    switch (dt) {
    case UNCP_DTYPE_FP32:
    case UNCP_DTYPE_INT32:
    case UNCP_DTYPE_UINT32:
        return 4U;
    case UNCP_DTYPE_BF16:
    case UNCP_DTYPE_FP16:
        return 2U;
    case UNCP_DTYPE_FP8_E4M3:
    case UNCP_DTYPE_FP8_E5M2:
    case UNCP_DTYPE_INT8:
    case UNCP_DTYPE_INT4:
        return 1U;
    case UNCP_DTYPE_MXFP4:
        return 17U;
    case UNCP_DTYPE_GGUF_Q8_0:
        return 34U;
    case UNCP_DTYPE_GGUF_Q4_K:
        return 144U;
    case UNCP_DTYPE_GGUF_Q5_K:
        return 176U;
    case UNCP_DTYPE_GGUF_Q6_K:
        return 210U;
    default:
        return 0U;
    }
}

bool uncp_tensor_byte_size(uint8_t dt, uint64_t elems, uint64_t *out_bytes) {
    uint32_t blk_e = uncp_dtype_block_elems(dt);
    uint32_t blk_b = uncp_dtype_block_bytes(dt);
    uint64_t blocks;

    if (!uncp_dtype_is_valid(dt) || blk_b == 0U || (elems % blk_e) != 0ULL) {
        return false;
    }
    blocks = elems / (uint64_t)blk_e;
    if (blocks > UINT64_MAX / (uint64_t)blk_b) {
        return false;
    }
    *out_bytes = blocks * (uint64_t)blk_b;
    return true;
}

static bool is_scalar_float_dtype(uint8_t dt) {
    return dt == UNCP_DTYPE_FP32
           || dt == UNCP_DTYPE_BF16
           || dt == UNCP_DTYPE_FP16
           || dt == UNCP_DTYPE_FP8_E4M3
           || dt == UNCP_DTYPE_FP8_E5M2;
}

static bool is_scalar_int_dtype(uint8_t dt) {
    return dt == UNCP_DTYPE_INT8
           || dt == UNCP_DTYPE_INT32
           || dt == UNCP_DTYPE_UINT32;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16U;
    uint32_t exp = (uint32_t)(h >> 10U) & 0x1FU;
    uint32_t mant = (uint32_t)(h & 0x03FFU);
    uint32_t f_bits;

    if (exp == 0U) {
        if (mant == 0U) {
            f_bits = sign;
        } else {
            float val = ldexpf((float)mant, -24);
            return (sign != 0U) ? -val : val;
        }
    } else if (exp == 31U) {
        f_bits = sign | 0x7F800000U | (mant << 13U);
        if (mant != 0U) {
            f_bits |= 0x00400000U;
        }
    } else {
        f_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    return bits_to_f32(f_bits);
}

static uint16_t f32_to_fp16(float f) {
    uint32_t bits = f32_to_bits(f);
    uint16_t sign = (uint16_t)((bits >> 16U) & 0x8000U);
    uint32_t exp = (bits >> 23U) & 0xFFU;
    uint32_t mant = bits & 0x7FFFFFU;

    if (exp == 255U) {
        if (mant == 0U) {
            return (uint16_t)(sign | 0x7C00U);
        }
        return (uint16_t)(sign | 0x7E00U | (uint16_t)(mant >> 13U));
    }
    int32_t new_exp = (int32_t)exp - 112;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00U);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        uint32_t sig = mant | 0x800000U;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t res = sig >> shift;
        uint32_t rem = sig & ((1U << shift) - 1U);
        uint32_t half = 1U << (shift - 1U);
        if (rem > half || (rem == half && (res & 1U) != 0U)) {
            res += 1U;
        }
        return (uint16_t)(sign | (uint16_t)res);
    }
    uint32_t round_bit = mant & 0x1FFFU;
    uint32_t q = mant >> 13U;
    if (round_bit > 0x1000U || (round_bit == 0x1000U && (q & 1U) != 0U)) {
        q += 1U;
        if (q == 0x0400U) {
            q = 0U;
            new_exp += 1;
            if (new_exp >= 31) {
                return (uint16_t)(sign | 0x7C00U);
            }
        }
    }
    return (uint16_t)(sign | ((uint16_t)new_exp << 10U) | (uint16_t)q);
}

static float bf16_to_f32(uint16_t b) {
    return bits_to_f32(((uint32_t)b) << 16U);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t bits = f32_to_bits(f);
    if (isnan(f)) {
        return (uint16_t)((bits >> 16U) | 0x0040U);
    }
    uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return (uint16_t)(bits >> 16U);
}

static float fp8_e4m3_to_f32(uint8_t v) {
    uint8_t sign = (v >> 7U) & 1U;
    uint8_t exp = (v >> 3U) & 0x0FU;
    uint8_t mant = v & 0x07U;
    float res;

    if (exp == 0x0FU && mant == 0x07U) {
        return NAN;
    }
    if (exp == 0U) {
        res = ldexpf((float)mant, -9);
    } else {
        res = ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
    }
    return sign ? -res : res;
}

static uint8_t f32_to_fp8_e4m3(float f, bool saturate) {
    uint32_t bits = f32_to_bits(f);
    uint8_t sign = (uint8_t)((bits >> 24U) & 0x80U);
    float abs_f;

    if (isnan(f)) {
        return (uint8_t)(sign | 0x7FU);
    }
    abs_f = fabsf(f);
    if (abs_f > 448.0f) {
        return saturate ? (uint8_t)(sign | 0x7EU) : (uint8_t)(sign | 0x7FU);
    }
    if (abs_f == 0.0f) {
        return sign;
    }
    int exp;
    float frac = frexpf(abs_f, &exp);
    int e_unbiased = exp - 1;
    if (e_unbiased < -6) {
        int scaled = (int)lrintf(ldexpf(abs_f, 9));
        if (scaled <= 0) {
            return sign;
        }
        if (scaled >= 8) {
            return (uint8_t)(sign | 0x08U);
        }
        return (uint8_t)(sign | (uint8_t)scaled);
    }
    int e_biased = e_unbiased + 7;
    float m_scaled = (frac * 2.0f - 1.0f) * 8.0f;
    int m = (int)lrintf(m_scaled);
    if (m == 8) {
        m = 0;
        e_biased += 1;
    }
    if (e_biased > 15 || (e_biased == 15 && m > 6)) {
        return saturate ? (uint8_t)(sign | 0x7EU) : (uint8_t)(sign | 0x7FU);
    }
    return (uint8_t)(sign | ((uint8_t)e_biased << 3U) | (uint8_t)m);
}

static float fp8_e5m2_to_f32(uint8_t v) {
    uint8_t sign = (v >> 7U) & 1U;
    uint8_t exp = (v >> 2U) & 0x1FU;
    uint8_t mant = v & 0x03U;
    float res;

    if (exp == 0x1FU) {
        return mant == 0U ? (sign ? -INFINITY : INFINITY) : NAN;
    }
    if (exp == 0U) {
        res = ldexpf((float)mant, -16);
    } else {
        res = ldexpf(1.0f + (float)mant / 4.0f, (int)exp - 15);
    }
    return sign ? -res : res;
}

static uint8_t f32_to_fp8_e5m2(float f, bool saturate) {
    uint32_t bits = f32_to_bits(f);
    uint8_t sign = (uint8_t)((bits >> 24U) & 0x80U);
    float abs_f;

    if (isnan(f)) {
        return (uint8_t)(sign | 0x7FU);
    }
    abs_f = fabsf(f);
    if (isinf(f) || abs_f > 57344.0f) {
        return saturate ? (uint8_t)(sign | 0x7BU) : (uint8_t)(sign | 0x7CU);
    }
    if (abs_f == 0.0f) {
        return sign;
    }
    int exp;
    float frac = frexpf(abs_f, &exp);
    int e_unbiased = exp - 1;
    if (e_unbiased < -14) {
        int scaled = (int)lrintf(ldexpf(abs_f, 16));
        if (scaled <= 0) {
            return sign;
        }
        if (scaled >= 4) {
            return (uint8_t)(sign | 0x04U);
        }
        return (uint8_t)(sign | (uint8_t)scaled);
    }
    int e_biased = e_unbiased + 15;
    int m = (int)lrintf((frac * 2.0f - 1.0f) * 4.0f);
    if (m == 4) {
        m = 0;
        e_biased += 1;
    }
    if (e_biased >= 31) {
        return saturate ? (uint8_t)(sign | 0x7BU) : (uint8_t)(sign | 0x7CU);
    }
    return (uint8_t)(sign | ((uint8_t)e_biased << 2U) | (uint8_t)m);
}

static int64_t rne_saturate_int(double v, int64_t lo, int64_t hi) {
    if (isnan(v)) {
        return 0;
    }
    double r = nearbyint(v);
    if (r <= (double)lo) {
        return lo;
    }
    if (r >= (double)hi) {
        return hi;
    }
    return (int64_t)r;
}

static float read_scalar_as_f32(const uint8_t *buf, uint8_t dt, size_t idx) {
    switch (dt) {
    case UNCP_DTYPE_FP32:
        return bits_to_f32(read_u32_le(buf + idx * 4U));
    case UNCP_DTYPE_FP16:
        return fp16_to_f32(read_u16_le(buf + idx * 2U));
    case UNCP_DTYPE_BF16:
        return bf16_to_f32(read_u16_le(buf + idx * 2U));
    case UNCP_DTYPE_FP8_E4M3:
        return fp8_e4m3_to_f32(buf[idx]);
    case UNCP_DTYPE_FP8_E5M2:
        return fp8_e5m2_to_f32(buf[idx]);
    case UNCP_DTYPE_INT8:
        return (float)(int8_t)buf[idx];
    case UNCP_DTYPE_INT32:
        return (float)(int32_t)read_u32_le(buf + idx * 4U);
    case UNCP_DTYPE_UINT32:
        return (float)read_u32_le(buf + idx * 4U);
    default:
        return 0.0f;
    }
}

static void write_f32_as_scalar(uint8_t *buf, uint8_t dt, size_t idx, float val, bool saturate) {
    switch (dt) {
    case UNCP_DTYPE_FP32:
        write_u32_le(buf + idx * 4U, f32_to_bits(val));
        break;
    case UNCP_DTYPE_FP16:
        write_u16_le(buf + idx * 2U, f32_to_fp16(val));
        break;
    case UNCP_DTYPE_BF16:
        write_u16_le(buf + idx * 2U, f32_to_bf16(val));
        break;
    case UNCP_DTYPE_FP8_E4M3:
        buf[idx] = f32_to_fp8_e4m3(val, saturate);
        break;
    case UNCP_DTYPE_FP8_E5M2:
        buf[idx] = f32_to_fp8_e5m2(val, saturate);
        break;
    case UNCP_DTYPE_INT8:
        buf[idx] = (uint8_t)(int8_t)rne_saturate_int((double)val, -128, 127);
        break;
    case UNCP_DTYPE_INT32:
        write_u32_le(buf + idx * 4U, (uint32_t)(int32_t)rne_saturate_int((double)val, INT32_MIN, INT32_MAX));
        break;
    case UNCP_DTYPE_UINT32:
        write_u32_le(buf + idx * 4U, (uint32_t)rne_saturate_int((double)val, 0, UINT32_MAX));
        break;
    default:
        break;
    }
}

bool uncp_dtype_is_scalar_float(uint8_t dt) {
    return is_scalar_float_dtype(dt);
}

float uncp_read_scalar_f32(const uint8_t *buf, uint8_t dt, size_t idx) {
    return read_scalar_as_f32(buf, dt, idx);
}

void uncp_write_scalar_f32(uint8_t *buf, uint8_t dt, size_t idx, float val, bool saturate) {
    write_f32_as_scalar(buf, dt, idx, val, saturate);
}

static void dequant_mxfp4_block(const uint8_t *blk, float *dst) {
    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    uint8_t e8m0 = blk[0];
    float scale = (e8m0 == 0xFFU) ? NAN : ldexpf(1.0f, (int)e8m0 - 127);
    uint32_t i;

    for (i = 0U; i < 16U; ++i) {
        uint8_t b = blk[1U + i];
        dst[2U * i] = scale * e2m1_lut[b & 0x0FU];
        dst[2U * i + 1U] = scale * e2m1_lut[(b >> 4U) & 0x0FU];
    }
}

static void dequant_q8_0_block(const uint8_t *blk, float *dst) {
    float d = fp16_to_f32(read_u16_le(blk));
    uint32_t i;

    for (i = 0U; i < 32U; ++i) {
        dst[i] = d * (float)(int8_t)blk[2U + i];
    }
}

static void unpack_q4k_q5k_scales(const uint8_t *scales, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t j;

    for (j = 0U; j < 4U; ++j) {
        sc[j] = scales[j] & 63U;
        mn[j] = scales[j + 4U] & 63U;
    }
    for (j = 4U; j < 8U; ++j) {
        sc[j] = (uint8_t)((scales[j + 4U] & 0x0FU) | ((scales[j - 4U] >> 6U) << 4U));
        mn[j] = (uint8_t)((scales[j + 4U] >> 4U) | ((scales[j] >> 6U) << 4U));
    }
}

static void dequant_q4_k_block(const uint8_t *blk, float *dst) {
    float d = fp16_to_f32(read_u16_le(blk));
    float dmin = fp16_to_f32(read_u16_le(blk + 2U));
    uint8_t sc[8];
    uint8_t mn[8];
    const uint8_t *qs = blk + 16U;
    uint32_t c;

    unpack_q4k_q5k_scales(blk + 4U, sc, mn);
    for (c = 0U; c < 4U; ++c) {
        float d1 = d * (float)sc[2U * c];
        float m1 = dmin * (float)mn[2U * c];
        float d2 = d * (float)sc[2U * c + 1U];
        float m2 = dmin * (float)mn[2U * c + 1U];
        uint32_t l;
        for (l = 0U; l < 32U; ++l) {
            uint8_t q = qs[32U * c + l];
            dst[64U * c + l] = d1 * (float)(q & 0x0FU) - m1;
            dst[64U * c + 32U + l] = d2 * (float)(q >> 4U) - m2;
        }
    }
}

static void dequant_q5_k_block(const uint8_t *blk, float *dst) {
    float d = fp16_to_f32(read_u16_le(blk));
    float dmin = fp16_to_f32(read_u16_le(blk + 2U));
    uint8_t sc[8];
    uint8_t mn[8];
    const uint8_t *qh = blk + 16U;
    const uint8_t *qs = blk + 48U;
    uint32_t c;

    unpack_q4k_q5k_scales(blk + 4U, sc, mn);
    for (c = 0U; c < 4U; ++c) {
        float d1 = d * (float)sc[2U * c];
        float m1 = dmin * (float)mn[2U * c];
        float d2 = d * (float)sc[2U * c + 1U];
        float m2 = dmin * (float)mn[2U * c + 1U];
        uint32_t l;
        for (l = 0U; l < 32U; ++l) {
            uint8_t q = qs[32U * c + l];
            uint8_t h = qh[l];
            uint32_t q_lo = (uint32_t)(q & 0x0FU) + ((h & (1U << (2U * c))) ? 16U : 0U);
            uint32_t q_hi = (uint32_t)(q >> 4U) + ((h & (1U << (2U * c + 1U))) ? 16U : 0U);
            dst[64U * c + l] = d1 * (float)q_lo - m1;
            dst[64U * c + 32U + l] = d2 * (float)q_hi - m2;
        }
    }
}

static void dequant_q6_k_block(const uint8_t *blk, float *dst) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128U;
    const int8_t *scales = (const int8_t *)(blk + 192U);
    float d = fp16_to_f32(read_u16_le(blk + 208U));
    uint32_t h;

    for (h = 0U; h < 2U; ++h) {
        uint32_t e_off = 128U * h;
        uint32_t ql_off = 64U * h;
        uint32_t qh_off = 32U * h;
        uint32_t sc_off = 8U * h;
        uint32_t l;
        for (l = 0U; l < 32U; ++l) {
            uint32_t is = l / 16U;
            int32_t q1 = (int32_t)((ql[ql_off + l] & 0x0FU) | (((qh[qh_off + l] >> 0U) & 3U) << 4U)) - 32;
            int32_t q2 = (int32_t)((ql[ql_off + l + 32U] & 0x0FU) | (((qh[qh_off + l] >> 2U) & 3U) << 4U)) - 32;
            int32_t q3 = (int32_t)((ql[ql_off + l] >> 4U) | (((qh[qh_off + l] >> 4U) & 3U) << 4U)) - 32;
            int32_t q4 = (int32_t)((ql[ql_off + l + 32U] >> 4U) | (((qh[qh_off + l] >> 6U) & 3U) << 4U)) - 32;
            dst[e_off + l + 0U] = d * (float)scales[sc_off + is + 0U] * (float)q1;
            dst[e_off + l + 32U] = d * (float)scales[sc_off + is + 2U] * (float)q2;
            dst[e_off + l + 64U] = d * (float)scales[sc_off + is + 4U] * (float)q3;
            dst[e_off + l + 96U] = d * (float)scales[sc_off + is + 6U] * (float)q4;
        }
    }
}

static bool dequant_row_to_f32(const uint8_t *row_ptr, uint8_t dt, uint32_t len, float *out_f32) {
    uint32_t blk_e = uncp_dtype_block_elems(dt);
    uint32_t blk_b = uncp_dtype_block_bytes(dt);
    uint32_t num_blks;
    uint32_t b;

    if (!uncp_dtype_is_block_quant(dt)) {
        uint32_t i;
        for (i = 0U; i < len; ++i) {
            out_f32[i] = read_scalar_as_f32(row_ptr, dt, i);
        }
        return true;
    }
    if (dt == UNCP_DTYPE_INT4 || blk_b == 0U || (len % blk_e) != 0U) {
        return false;
    }
    num_blks = len / blk_e;
    for (b = 0U; b < num_blks; ++b) {
        const uint8_t *blk = row_ptr + (size_t)b * blk_b;
        float *dst = out_f32 + (size_t)b * blk_e;
        switch (dt) {
        case UNCP_DTYPE_MXFP4:
            dequant_mxfp4_block(blk, dst);
            break;
        case UNCP_DTYPE_GGUF_Q8_0:
            dequant_q8_0_block(blk, dst);
            break;
        case UNCP_DTYPE_GGUF_Q4_K:
            dequant_q4_k_block(blk, dst);
            break;
        case UNCP_DTYPE_GGUF_Q5_K:
            dequant_q5_k_block(blk, dst);
            break;
        case UNCP_DTYPE_GGUF_Q6_K:
            dequant_q6_k_block(blk, dst);
            break;
        default:
            return false;
        }
    }
    return true;
}

uint64_t uncp_query_op_support_mask(
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt
) {
    if (!uncp_dtype_is_valid(src_dt) || !uncp_dtype_is_valid(dst_dt)
        || !uncp_dtype_is_valid(wt_dt) || !uncp_dtype_is_valid(acc_dt)) {
        return 0ULL;
    }
    switch (opcode) {
    case UNCP_OP_GEMM:
    case UNCP_OP_GEMV: {
        bool src_ok = src_dt == UNCP_DTYPE_FP32 || src_dt == UNCP_DTYPE_FP16 || src_dt == UNCP_DTYPE_BF16;
        bool dst_ok = is_scalar_float_dtype(dst_dt);
        bool wt_ok = wt_dt == UNCP_DTYPE_FP32 || wt_dt == UNCP_DTYPE_FP16 || wt_dt == UNCP_DTYPE_BF16
                     || wt_dt == UNCP_DTYPE_MXFP4 || wt_dt == UNCP_DTYPE_GGUF_Q8_0
                     || wt_dt == UNCP_DTYPE_GGUF_Q4_K || wt_dt == UNCP_DTYPE_GGUF_Q5_K
                     || wt_dt == UNCP_DTYPE_GGUF_Q6_K;
        bool acc_ok = acc_dt == UNCP_DTYPE_FP32;
        return (src_ok && dst_ok && wt_ok && acc_ok) ? 0x0BULL : 0ULL;
    }
    case UNCP_OP_RMS_NORM:
    case UNCP_OP_LAYER_NORM:
        return (is_scalar_float_dtype(src_dt) && is_scalar_float_dtype(dst_dt)
                && (wt_dt == UNCP_DTYPE_FP32 || wt_dt == src_dt)
                && acc_dt == UNCP_DTYPE_FP32) ? 0x0BULL : 0ULL;
    case UNCP_OP_ACT:
    case UNCP_OP_SOFTMAX:
        return (is_scalar_float_dtype(src_dt) && is_scalar_float_dtype(dst_dt)
                && acc_dt == UNCP_DTYPE_FP32) ? 0x0BULL : 0ULL;
    case UNCP_OP_ROPE:
        return (is_scalar_float_dtype(src_dt) && src_dt == dst_dt
                && (wt_dt == UNCP_DTYPE_INT32 || wt_dt == UNCP_DTYPE_UINT32)
                && acc_dt == UNCP_DTYPE_FP32) ? 0x0BULL : 0ULL;
    case UNCP_OP_SDPA:
        return (is_scalar_float_dtype(src_dt) && is_scalar_float_dtype(dst_dt)
                && is_scalar_float_dtype(wt_dt)
                && acc_dt == UNCP_DTYPE_FP32) ? 0x1BULL : 0ULL;
    case UNCP_OP_EMBED_LOOKUP:
        return ((is_scalar_float_dtype(src_dt) || (uncp_dtype_is_block_quant(src_dt) && src_dt != UNCP_DTYPE_INT4))
                && is_scalar_float_dtype(dst_dt)
                && (wt_dt == UNCP_DTYPE_INT32 || wt_dt == UNCP_DTYPE_UINT32)) ? 0x0BULL : 0ULL;
    case UNCP_OP_ELEMWISE:
        return (((is_scalar_float_dtype(src_dt) && is_scalar_float_dtype(dst_dt) && acc_dt == UNCP_DTYPE_FP32)
                 || (is_scalar_int_dtype(src_dt) && src_dt == dst_dt
                     && (acc_dt == UNCP_DTYPE_FP32 || acc_dt == UNCP_DTYPE_INT32)))
                && wt_dt == src_dt) ? 0x0BULL : 0ULL;
    case UNCP_OP_MOE_ROUTE:
        return (is_scalar_float_dtype(src_dt) && dst_dt == UNCP_DTYPE_FP32
                && (wt_dt == UNCP_DTYPE_FP32 || wt_dt == src_dt)
                && acc_dt == UNCP_DTYPE_FP32) ? 0x0BULL : 0ULL;
    case UNCP_OP_QUANT_CAST:
        if ((dst_dt == UNCP_DTYPE_GGUF_Q4_K || dst_dt == UNCP_DTYPE_GGUF_Q5_K
             || dst_dt == UNCP_DTYPE_GGUF_Q6_K)
            && src_dt != dst_dt) {
            return 0ULL;
        }
        return 0x0BULL;
    case UNCP_OP_MOE_GROUPED_GEMM: {
        bool src_ok = src_dt == UNCP_DTYPE_FP32 || src_dt == UNCP_DTYPE_FP16 || src_dt == UNCP_DTYPE_BF16;
        bool dst_ok = is_scalar_float_dtype(dst_dt);
        bool wt_ok = wt_dt == UNCP_DTYPE_FP32 || wt_dt == UNCP_DTYPE_FP16 || wt_dt == UNCP_DTYPE_BF16
                     || wt_dt == UNCP_DTYPE_MXFP4 || wt_dt == UNCP_DTYPE_GGUF_Q8_0
                     || wt_dt == UNCP_DTYPE_GGUF_Q4_K || wt_dt == UNCP_DTYPE_GGUF_Q5_K
                     || wt_dt == UNCP_DTYPE_GGUF_Q6_K;
        return (src_ok && dst_ok && wt_ok && acc_dt == UNCP_DTYPE_FP32) ? 0x0BULL : 0ULL;
    }
    case UNCP_OP_MOE_COMBINE:
        return (is_scalar_float_dtype(src_dt) && is_scalar_float_dtype(dst_dt)
                && wt_dt == UNCP_DTYPE_FP32 && acc_dt == UNCP_DTYPE_FP32) ? 0x0BULL : 0ULL;
    case UNCP_OP_TENSOR_CONCAT:
        return (!uncp_dtype_is_block_quant(src_dt) && uncp_dtype_is_valid(src_dt)
                && src_dt == dst_dt) ? 0x0BULL : 0ULL;
    default:
        return 0ULL;
    }
}

uint64_t uncp_query_op_support_mask_flags(
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t op_flags
) {
    if (!uncp_dtype_is_valid(src_dt) || !uncp_dtype_is_valid(dst_dt)
        || !uncp_dtype_is_valid(wt_dt) || !uncp_dtype_is_valid(acc_dt)) {
        return 0ULL;
    }
    switch (opcode) {
    case UNCP_OP_GEMM:
    case UNCP_OP_GEMV:
        if ((op_flags & UNCP_GEMM_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        if (uncp_dtype_is_block_quant(wt_dt) && (op_flags & UNCP_GEMM_FLAG_TRANS_B) == 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_RMS_NORM:
        if ((op_flags & UNCP_NORM_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)
            || acc_dt != UNCP_DTYPE_FP32) {
            return 0ULL;
        }
        if ((op_flags & UNCP_NORM_FLAG_NO_WEIGHT) == 0U
            && wt_dt != UNCP_DTYPE_FP32 && wt_dt != src_dt) {
            return 0ULL;
        }
        return 0x0BULL;
    case UNCP_OP_LAYER_NORM:
        if ((op_flags & UNCP_NORM_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)
            || acc_dt != UNCP_DTYPE_FP32) {
            return 0ULL;
        }
        if ((op_flags & (UNCP_NORM_FLAG_NO_WEIGHT | UNCP_NORM_FLAG_NO_BIAS))
                != (UNCP_NORM_FLAG_NO_WEIGHT | UNCP_NORM_FLAG_NO_BIAS)
            && wt_dt != UNCP_DTYPE_FP32 && wt_dt != src_dt) {
            return 0ULL;
        }
        return 0x0BULL;
    case UNCP_OP_ROPE:
        if ((op_flags & ~0x0FU) != 0U) {
            return 0ULL;
        }
        if ((op_flags & (UNCP_ROPE_FLAG_POS_IDS | UNCP_ROPE_FLAG_EXEC_SEQ_POS))
            == (UNCP_ROPE_FLAG_POS_IDS | UNCP_ROPE_FLAG_EXEC_SEQ_POS)) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_SDPA:
        if ((op_flags & UNCP_SDPA_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_ACT:
        if (op_flags > UNCP_ACT_GEGLU_GATED) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_SOFTMAX:
        if ((op_flags & UNCP_SOFTMAX_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_EMBED_LOOKUP:
    case UNCP_OP_TENSOR_CONCAT:
        if (op_flags != 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_ELEMWISE:
        if (op_flags > UNCP_ELEM_MIN) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_MOE_ROUTE:
        if ((op_flags & UNCP_MOE_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        if (!is_scalar_float_dtype(src_dt) || dst_dt != UNCP_DTYPE_FP32
            || acc_dt != UNCP_DTYPE_FP32) {
            return 0ULL;
        }
        if ((op_flags & UNCP_MOE_FLAG_HAS_BIAS) != 0U
            && wt_dt != UNCP_DTYPE_FP32 && wt_dt != src_dt) {
            return 0ULL;
        }
        return 0x0BULL;
    case UNCP_OP_QUANT_CAST:
        if ((op_flags & UNCP_QCAST_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_MOE_GROUPED_GEMM:
        if ((op_flags & UNCP_GGEMM_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        if (uncp_dtype_is_block_quant(wt_dt) && (op_flags & UNCP_GGEMM_FLAG_TRANS_B) == 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    case UNCP_OP_MOE_COMBINE:
        if ((op_flags & UNCP_MOE_COMBINE_FLAG_RSVD_MASK) != 0U) {
            return 0ULL;
        }
        return uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt);
    default:
        return 0ULL;
    }
}

void uncp_fill_op_cap_desc(
    uint8_t opcode,
    bool filter_dtypes,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    struct uncp_op_cap_desc *out
) {
    uint64_t all_float = (1ULL << UNCP_DTYPE_FP32) | (1ULL << UNCP_DTYPE_BF16)
                         | (1ULL << UNCP_DTYPE_FP16) | (1ULL << UNCP_DTYPE_FP8_E4M3)
                         | (1ULL << UNCP_DTYPE_FP8_E5M2);
    uint64_t act_float = (1ULL << UNCP_DTYPE_FP32) | (1ULL << UNCP_DTYPE_BF16) | (1ULL << UNCP_DTYPE_FP16);
    uint64_t quant_wt = (1ULL << UNCP_DTYPE_MXFP4) | (1ULL << UNCP_DTYPE_GGUF_Q4_K)
                        | (1ULL << UNCP_DTYPE_GGUF_Q8_0) | (1ULL << UNCP_DTYPE_GGUF_Q6_K)
                        | (1ULL << UNCP_DTYPE_GGUF_Q5_K);
    uint64_t all_int = (1ULL << UNCP_DTYPE_INT8) | (1ULL << UNCP_DTYPE_INT32) | (1ULL << UNCP_DTYPE_UINT32);
    uint64_t all_scalar = all_float | all_int;

    memset(out, 0, sizeof(*out));
    out->magic = UNCP_OP_CAP_MAGIC;
    out->struct_ver = 0x0002U;
    out->desc_bytes = (uint16_t)sizeof(*out);
    out->opcode = opcode;
    out->max_rank = 4U;
    out->min_buf_align_bytes = 16U;
    out->min_stride_align = 1U;
    out->dynamic_cap_flags = 0x0FU;

    switch (opcode) {
    case UNCP_OP_GEMM:
    case UNCP_OP_GEMV:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->quant_block_mask = 0x06U;
        out->src_dtype_mask = act_float;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = act_float | quant_wt;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0x0FU;
        break;
    case UNCP_OP_RMS_NORM:
    case UNCP_OP_LAYER_NORM:
    case UNCP_OP_ACT:
    case UNCP_OP_SOFTMAX:
        out->supported = 2U;
        out->layout_flags = 0x09U;
        out->src_dtype_mask = all_float;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = all_float;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = (opcode == UNCP_OP_ACT) ? 0x3FU : 0x03U;
        break;
    case UNCP_OP_ROPE:
        out->supported = 2U;
        out->layout_flags = 0x09U;
        out->src_dtype_mask = all_float;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = (1ULL << UNCP_DTYPE_INT32) | (1ULL << UNCP_DTYPE_UINT32);
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0xFFU;
        break;
    case UNCP_OP_SDPA:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->dynamic_cap_flags = 0x3FU;
        out->src_dtype_mask = all_float;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = all_float;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0x0FU;
        break;
    case UNCP_OP_EMBED_LOOKUP:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->quant_block_mask = 0x06U;
        out->src_dtype_mask = all_float | quant_wt;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = (1ULL << UNCP_DTYPE_INT32) | (1ULL << UNCP_DTYPE_UINT32);
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        break;
    case UNCP_OP_ELEMWISE:
        out->supported = 2U;
        out->layout_flags = 0x19U;
        out->src_dtype_mask = all_scalar;
        out->dst_dtype_mask = all_scalar;
        out->wt_dtype_mask = all_scalar;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32) | (1ULL << UNCP_DTYPE_INT32);
        out->op_feature_flags = 0x7FU;
        break;
    case UNCP_OP_MOE_ROUTE:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->src_dtype_mask = all_float;
        out->dst_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->wt_dtype_mask = all_float;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0x0FU;
        break;
    case UNCP_OP_QUANT_CAST:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->quant_block_mask = 0x07U;
        out->src_dtype_mask = 0x3FFFULL;
        out->dst_dtype_mask = all_scalar | (1ULL << UNCP_DTYPE_INT4) | (1ULL << UNCP_DTYPE_MXFP4) | (1ULL << UNCP_DTYPE_GGUF_Q8_0);
        out->wt_dtype_mask = 0x3FFFULL;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0x01U;
        break;
    case UNCP_OP_MOE_GROUPED_GEMM:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->quant_block_mask = 0x06U;
        out->src_dtype_mask = act_float;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = act_float | quant_wt;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0x3BU;
        break;
    case UNCP_OP_MOE_COMBINE:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->src_dtype_mask = all_float;
        out->dst_dtype_mask = all_float;
        out->wt_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        out->op_feature_flags = 0x01U;
        break;
    case UNCP_OP_TENSOR_CONCAT:
        out->supported = 2U;
        out->layout_flags = 0x01U;
        out->src_dtype_mask = all_scalar;
        out->dst_dtype_mask = all_scalar;
        out->wt_dtype_mask = all_scalar;
        out->accum_dtype_mask = (1ULL << UNCP_DTYPE_FP32);
        break;
    default:
        out->supported = 0U;
        break;
    }

    if (filter_dtypes && out->supported != 0U) {
        if ((opcode == UNCP_OP_RMS_NORM || opcode == UNCP_OP_LAYER_NORM) && uncp_dtype_is_valid(src_dt)) {
            out->wt_dtype_mask = (1ULL << UNCP_DTYPE_FP32) | (1ULL << src_dt);
        }
        if (opcode == UNCP_OP_QUANT_CAST && src_dt == dst_dt && uncp_dtype_is_valid(src_dt)) {
            out->dst_dtype_mask |= (1ULL << dst_dt);
        }
        if (uncp_query_op_support_mask(opcode, src_dt, dst_dt, wt_dt, acc_dt) == 0ULL) {
            out->supported = 0U;
        } else if (!uncp_dtype_is_valid(src_dt) || !uncp_dtype_is_valid(dst_dt)
                   || !uncp_dtype_is_valid(wt_dt) || !uncp_dtype_is_valid(acc_dt)
                   || (out->src_dtype_mask & (1ULL << src_dt)) == 0ULL
                   || (out->dst_dtype_mask & (1ULL << dst_dt)) == 0ULL
                   || (out->wt_dtype_mask & (1ULL << wt_dt)) == 0ULL
                   || (out->accum_dtype_mask & (1ULL << acc_dt)) == 0ULL) {
            out->supported = 0U;
        }
    }
}

/** @brief Read an FP32 value from a possibly unaligned byte buffer. */
static float load_f32_bytes(const uint8_t *buf, size_t idx) {
    float val;
    memcpy(&val, buf + idx * sizeof(float), sizeof(float));
    return val;
}

/** @brief Write an FP32 value into a possibly unaligned byte buffer. */
static void store_f32_bytes(uint8_t *buf, size_t idx, float val) {
    memcpy(buf + idx * sizeof(float), &val, sizeof(float));
}

int uncp_exec_gemm_core(
    const uint8_t *a_buf,
    uint64_t a_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    const uint8_t *bias_buf,
    uint64_t bias_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t alpha_bits,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool trans_a = (flags & UNCP_GEMM_FLAG_TRANS_A) != 0U;
    bool trans_b = (flags & UNCP_GEMM_FLAG_TRANS_B) != 0U;
    bool has_bias = (flags & UNCP_GEMM_FLAG_HAS_BIAS) != 0U;
    bool sat = (flags & UNCP_GEMM_FLAG_SATURATE) != 0U;
    float alpha = bits_to_f32(alpha_bits);
    uint64_t a_req;
    uint64_t b_req;
    uint64_t y_req;
    uint64_t bias_req;
    float *b_row_tmp = NULL;
    uint32_t r;
    uint32_t c;
    uint32_t p;

    if ((flags & UNCP_GEMM_FLAG_RSVD_MASK) != 0U || m == 0U || n == 0U || k == 0U
        || !isfinite(alpha) || (has_bias && bias_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (acc_dt != UNCP_DTYPE_FP32) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (uncp_query_op_support_mask(UNCP_OP_GEMM, src_dt, dst_dt, wt_dt, acc_dt) == 0ULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (uncp_dtype_is_block_quant(wt_dt)) {
        uint32_t blk_e = uncp_dtype_block_elems(wt_dt);
        if (!trans_b || (k % blk_e) != 0U) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
    }
    if ((uint64_t)m > UINT64_MAX / (uint64_t)k
        || (uint64_t)n > UINT64_MAX / (uint64_t)k
        || (uint64_t)m > UINT64_MAX / (uint64_t)n) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, (uint64_t)m * (uint64_t)k, &a_req)
        || !uncp_tensor_byte_size(wt_dt, (uint64_t)n * (uint64_t)k, &b_req)
        || !uncp_tensor_byte_size(dst_dt, (uint64_t)m * (uint64_t)n, &y_req)
        || a_req > a_bytes || b_req > b_bytes || y_req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (has_bias) {
        if (!uncp_tensor_byte_size(dst_dt, (uint64_t)n, &bias_req) || bias_req > bias_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }

    if (uncp_dtype_is_block_quant(wt_dt)) {
        b_row_tmp = (float *)malloc((size_t)k * sizeof(float));
        if (b_row_tmp == NULL) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
        }
        uint64_t row_bytes = 0ULL;
        uncp_tensor_byte_size(wt_dt, (uint64_t)k, &row_bytes);
        if (src_dt == UNCP_DTYPE_FP32 && !trans_a) {
            const bool dst_is_f32 = (dst_dt == UNCP_DTYPE_FP32);
            for (c = 0U; c < n; ++c) {
                if (!dequant_row_to_f32(b_buf + (size_t)c * (size_t)row_bytes, wt_dt, k, b_row_tmp)) {
                    free(b_row_tmp);
                    return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                }
                const float bias_val = has_bias
                    ? (dst_is_f32 ? load_f32_bytes(bias_buf, c) : read_scalar_as_f32(bias_buf, dst_dt, c))
                    : 0.0f;
                for (r = 0U; r + 4U <= m; r += 4U) {
                    const uint8_t *a0 = a_buf + (size_t)r * (size_t)k * sizeof(float);
                    const uint8_t *a1 = a0 + (size_t)k * sizeof(float);
                    const uint8_t *a2 = a1 + (size_t)k * sizeof(float);
                    const uint8_t *a3 = a2 + (size_t)k * sizeof(float);
                    float acc0 = 0.0f;
                    float acc1 = 0.0f;
                    float acc2 = 0.0f;
                    float acc3 = 0.0f;
                    for (p = 0U; p < k; ++p) {
                        const float bv = b_row_tmp[p];
                        acc0 += load_f32_bytes(a0, p) * bv;
                        acc1 += load_f32_bytes(a1, p) * bv;
                        acc2 += load_f32_bytes(a2, p) * bv;
                        acc3 += load_f32_bytes(a3, p) * bv;
                    }
                    acc0 = acc0 * alpha + bias_val;
                    acc1 = acc1 * alpha + bias_val;
                    acc2 = acc2 * alpha + bias_val;
                    acc3 = acc3 * alpha + bias_val;
                    if (dst_is_f32) {
                        store_f32_bytes(y_buf, (size_t)r * n + c, acc0);
                        store_f32_bytes(y_buf, (size_t)(r + 1U) * n + c, acc1);
                        store_f32_bytes(y_buf, (size_t)(r + 2U) * n + c, acc2);
                        store_f32_bytes(y_buf, (size_t)(r + 3U) * n + c, acc3);
                    } else {
                        write_f32_as_scalar(y_buf, dst_dt, (size_t)r * n + c, acc0, sat);
                        write_f32_as_scalar(y_buf, dst_dt, (size_t)(r + 1U) * n + c, acc1, sat);
                        write_f32_as_scalar(y_buf, dst_dt, (size_t)(r + 2U) * n + c, acc2, sat);
                        write_f32_as_scalar(y_buf, dst_dt, (size_t)(r + 3U) * n + c, acc3, sat);
                    }
                }
                for (; r < m; ++r) {
                    const uint8_t *a_row = a_buf + (size_t)r * (size_t)k * sizeof(float);
                    float acc = 0.0f;
                    for (p = 0U; p < k; ++p) {
                        acc += load_f32_bytes(a_row, p) * b_row_tmp[p];
                    }
                    acc = acc * alpha + bias_val;
                    if (dst_is_f32) {
                        store_f32_bytes(y_buf, (size_t)r * n + c, acc);
                    } else {
                        write_f32_as_scalar(y_buf, dst_dt, (size_t)r * n + c, acc, sat);
                    }
                }
            }
            free(b_row_tmp);
            return 0;
        }
        for (c = 0U; c < n; ++c) {
            if (!dequant_row_to_f32(b_buf + (size_t)c * (size_t)row_bytes, wt_dt, k, b_row_tmp)) {
                free(b_row_tmp);
                return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
            }
            for (r = 0U; r < m; ++r) {
                float acc = 0.0f;
                for (p = 0U; p < k; ++p) {
                    float va = read_scalar_as_f32(a_buf, src_dt, trans_a ? ((size_t)p * m + r) : ((size_t)r * k + p));
                    acc += va * b_row_tmp[p];
                }
                acc *= alpha;
                if (has_bias) {
                    acc += read_scalar_as_f32(bias_buf, dst_dt, c);
                }
                write_f32_as_scalar(y_buf, dst_dt, (size_t)r * n + c, acc, sat);
            }
        }
        free(b_row_tmp);
        return 0;
    }

    if (src_dt == UNCP_DTYPE_FP32 && wt_dt == UNCP_DTYPE_FP32 && !trans_a && trans_b) {
        const bool dst_is_f32 = (dst_dt == UNCP_DTYPE_FP32);
        for (c = 0U; c < n; ++c) {
            const uint8_t *b_row = b_buf + (size_t)c * (size_t)k * sizeof(float);
            const float bias_val = has_bias
                ? (dst_is_f32 ? load_f32_bytes(bias_buf, c) : read_scalar_as_f32(bias_buf, dst_dt, c))
                : 0.0f;
            for (r = 0U; r + 4U <= m; r += 4U) {
                const uint8_t *a0 = a_buf + (size_t)r * (size_t)k * sizeof(float);
                const uint8_t *a1 = a0 + (size_t)k * sizeof(float);
                const uint8_t *a2 = a1 + (size_t)k * sizeof(float);
                const uint8_t *a3 = a2 + (size_t)k * sizeof(float);
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                for (p = 0U; p < k; ++p) {
                    const float bv = load_f32_bytes(b_row, p);
                    acc0 += load_f32_bytes(a0, p) * bv;
                    acc1 += load_f32_bytes(a1, p) * bv;
                    acc2 += load_f32_bytes(a2, p) * bv;
                    acc3 += load_f32_bytes(a3, p) * bv;
                }
                acc0 = acc0 * alpha + bias_val;
                acc1 = acc1 * alpha + bias_val;
                acc2 = acc2 * alpha + bias_val;
                acc3 = acc3 * alpha + bias_val;
                if (dst_is_f32) {
                    store_f32_bytes(y_buf, (size_t)r * n + c, acc0);
                    store_f32_bytes(y_buf, (size_t)(r + 1U) * n + c, acc1);
                    store_f32_bytes(y_buf, (size_t)(r + 2U) * n + c, acc2);
                    store_f32_bytes(y_buf, (size_t)(r + 3U) * n + c, acc3);
                } else {
                    write_f32_as_scalar(y_buf, dst_dt, (size_t)r * n + c, acc0, sat);
                    write_f32_as_scalar(y_buf, dst_dt, (size_t)(r + 1U) * n + c, acc1, sat);
                    write_f32_as_scalar(y_buf, dst_dt, (size_t)(r + 2U) * n + c, acc2, sat);
                    write_f32_as_scalar(y_buf, dst_dt, (size_t)(r + 3U) * n + c, acc3, sat);
                }
            }
            for (; r < m; ++r) {
                const uint8_t *a_row = a_buf + (size_t)r * (size_t)k * sizeof(float);
                float acc = 0.0f;
                for (p = 0U; p < k; ++p) {
                    acc += load_f32_bytes(a_row, p) * load_f32_bytes(b_row, p);
                }
                acc = acc * alpha + bias_val;
                if (dst_is_f32) {
                    store_f32_bytes(y_buf, (size_t)r * n + c, acc);
                } else {
                    write_f32_as_scalar(y_buf, dst_dt, (size_t)r * n + c, acc, sat);
                }
            }
        }
        return 0;
    }

    for (r = 0U; r < m; ++r) {
        for (c = 0U; c < n; ++c) {
            float acc = 0.0f;
            for (p = 0U; p < k; ++p) {
                float va = read_scalar_as_f32(a_buf, src_dt, trans_a ? ((size_t)p * m + r) : ((size_t)r * k + p));
                float vb = read_scalar_as_f32(b_buf, wt_dt, trans_b ? ((size_t)c * k + p) : ((size_t)p * n + c));
                acc += va * vb;
            }
            acc *= alpha;
            if (has_bias) {
                acc += read_scalar_as_f32(bias_buf, dst_dt, c);
            }
            write_f32_as_scalar(y_buf, dst_dt, (size_t)r * n + c, acc, sat);
        }
    }
    return 0;
}

int uncp_exec_rms_norm_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *w_buf,
    uint64_t w_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t rows,
    uint32_t hidden_dim,
    uint32_t eps_bits,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t w_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool no_weight = (flags & UNCP_NORM_FLAG_NO_WEIGHT) != 0U;
    bool unit_off = (flags & UNCP_NORM_FLAG_UNIT_OFFSET) != 0U;
    float eps = bits_to_f32(eps_bits);
    uint64_t xy_req;
    uint64_t w_req;
    uint32_t r;
    uint32_t i;

    if ((flags & UNCP_NORM_FLAG_RSVD_MASK) != 0U || rows == 0U || hidden_dim == 0U
        || !isfinite(eps) || eps <= 0.0f || (!no_weight && w_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)
        || (!no_weight && w_dt != UNCP_DTYPE_FP32 && w_dt != src_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if ((uint64_t)rows > UINT64_MAX / (uint64_t)hidden_dim) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, (uint64_t)rows * hidden_dim, &xy_req) || xy_req > x_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(dst_dt, (uint64_t)rows * hidden_dim, &xy_req) || xy_req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!no_weight) {
        if (!uncp_tensor_byte_size(w_dt, (uint64_t)hidden_dim, &w_req) || w_req > w_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }

    for (r = 0U; r < rows; ++r) {
        float sum_sq = 0.0f;
        float inv_rms;
        for (i = 0U; i < hidden_dim; ++i) {
            float xv = read_scalar_as_f32(x_buf, src_dt, (size_t)r * hidden_dim + i);
            sum_sq += xv * xv;
        }
        inv_rms = 1.0f / sqrtf(sum_sq / (float)hidden_dim + eps);
        for (i = 0U; i < hidden_dim; ++i) {
            float xv = read_scalar_as_f32(x_buf, src_dt, (size_t)r * hidden_dim + i);
            float wv = no_weight ? 1.0f : read_scalar_as_f32(w_buf, w_dt, i);
            if (unit_off) {
                wv += 1.0f;
            }
            write_f32_as_scalar(y_buf, dst_dt, (size_t)r * hidden_dim + i, xv * inv_rms * wv, true);
        }
    }
    return 0;
}

int uncp_exec_layer_norm_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *w_buf,
    uint64_t w_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t rows,
    uint32_t hidden_dim,
    uint32_t eps_bits,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t w_dt,
    uint8_t b_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool no_weight = (flags & UNCP_NORM_FLAG_NO_WEIGHT) != 0U;
    bool no_bias = (flags & UNCP_NORM_FLAG_NO_BIAS) != 0U;
    float eps = bits_to_f32(eps_bits);
    uint64_t req;
    uint32_t r;
    uint32_t i;

    if ((flags & UNCP_NORM_FLAG_RSVD_MASK) != 0U || rows == 0U || hidden_dim == 0U
        || !isfinite(eps) || eps <= 0.0f || (!no_weight && w_buf == NULL) || (!no_bias && b_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)
        || (!no_weight && w_dt != UNCP_DTYPE_FP32 && w_dt != src_dt)
        || (!no_bias && b_dt != UNCP_DTYPE_FP32 && b_dt != src_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if ((uint64_t)rows > UINT64_MAX / (uint64_t)hidden_dim) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, (uint64_t)rows * hidden_dim, &req) || req > x_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(dst_dt, (uint64_t)rows * hidden_dim, &req) || req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!no_weight && (!uncp_tensor_byte_size(w_dt, (uint64_t)hidden_dim, &req) || req > w_bytes)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!no_bias && (!uncp_tensor_byte_size(b_dt, (uint64_t)hidden_dim, &req) || req > b_bytes)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }

    for (r = 0U; r < rows; ++r) {
        float sum = 0.0f;
        float mu;
        float var = 0.0f;
        float inv_std;
        for (i = 0U; i < hidden_dim; ++i) {
            sum += read_scalar_as_f32(x_buf, src_dt, (size_t)r * hidden_dim + i);
        }
        mu = sum / (float)hidden_dim;
        for (i = 0U; i < hidden_dim; ++i) {
            float d = read_scalar_as_f32(x_buf, src_dt, (size_t)r * hidden_dim + i) - mu;
            var += d * d;
        }
        inv_std = 1.0f / sqrtf(var / (float)hidden_dim + eps);
        for (i = 0U; i < hidden_dim; ++i) {
            float xv = read_scalar_as_f32(x_buf, src_dt, (size_t)r * hidden_dim + i);
            float wv = no_weight ? 1.0f : read_scalar_as_f32(w_buf, w_dt, i);
            float bv = no_bias ? 0.0f : read_scalar_as_f32(b_buf, b_dt, i);
            write_f32_as_scalar(y_buf, dst_dt, (size_t)r * hidden_dim + i, (xv - mu) * inv_std * wv + bv, true);
        }
    }
    return 0;
}

static double rope_yarn_find_corr_dim(uint32_t d_r, uint32_t orig_ctx_len, double num_rotations, double theta) {
    return ((double)d_r * log((double)orig_ctx_len / (num_rotations * 2.0 * 3.14159265358979323846)))
           / (2.0 * log(theta));
}

static bool validate_rope_scale_params(
    const struct uncp_rope_scale_params *sp,
    const uint8_t *freq_factors_buf,
    uint64_t freq_factors_bytes,
    uint32_t d_r,
    double theta
) {
    uint32_t half = d_r / 2U;
    uint32_t j;

    if (sp == NULL || sp->magic != UNCP_ROPE_SCALE_MAGIC
        || sp->flags != 0U || sp->reserved0 != 0U || sp->reserved1 != 0U
        || sp->scaling_type > UNCP_ROPE_SCALE_FREQ_FACTORS) {
        return false;
    }
    if (!isfinite(sp->factor) || sp->factor < 0.0f
        || !isfinite(sp->low_freq_factor) || sp->low_freq_factor < 0.0f
        || !isfinite(sp->high_freq_factor) || sp->high_freq_factor < 0.0f
        || !isfinite(sp->attn_factor) || sp->attn_factor < 0.0f) {
        return false;
    }
    switch (sp->scaling_type) {
    case UNCP_ROPE_SCALE_NONE:
        return (sp->factor == 0.0f || sp->factor == 1.0f);
    case UNCP_ROPE_SCALE_LINEAR:
        return sp->factor > 0.0f;
    case UNCP_ROPE_SCALE_NTK:
        return (sp->factor > 0.0f && d_r > 2U);
    case UNCP_ROPE_SCALE_LLAMA3:
        return (sp->factor > 0.0f
                && sp->low_freq_factor > 0.0f
                && sp->high_freq_factor > sp->low_freq_factor
                && sp->orig_ctx_len > 0U);
    case UNCP_ROPE_SCALE_YARN:
        return (theta > 1.0
                && sp->factor > 0.0f
                && sp->low_freq_factor > 0.0f
                && sp->high_freq_factor > sp->low_freq_factor
                && sp->orig_ctx_len > 0U);
    case UNCP_ROPE_SCALE_FREQ_FACTORS:
        if (freq_factors_buf == NULL || freq_factors_bytes != (uint64_t)half * 4ULL) {
            return false;
        }
        for (j = 0U; j < half; ++j) {
            float fv = bits_to_f32(read_u32_le(freq_factors_buf + (size_t)j * 4U));
            if (!isfinite(fv) || fv <= 0.0f) {
                return false;
            }
        }
        return true;
    default:
        return false;
    }
}

static double compute_rope_inv_freq(
    uint32_t j,
    uint32_t d_r,
    double theta,
    bool scaled,
    const struct uncp_rope_scale_params *sp,
    const uint8_t *freq_factors_buf
) {
    const double pi = 3.14159265358979323846;
    double base_inv_f = pow(theta, -2.0 * (double)j / (double)d_r);
    if (!scaled || sp == NULL || sp->scaling_type == UNCP_ROPE_SCALE_NONE) {
        return base_inv_f;
    }
    switch (sp->scaling_type) {
    case UNCP_ROPE_SCALE_LINEAR:
        return base_inv_f / (double)sp->factor;
    case UNCP_ROPE_SCALE_NTK: {
        double theta_eff = theta * pow((double)sp->factor, (double)d_r / (double)(d_r - 2U));
        return pow(theta_eff, -2.0 * (double)j / (double)d_r);
    }
    case UNCP_ROPE_SCALE_LLAMA3: {
        double orig = (double)sp->orig_ctx_len;
        double low_f = (double)sp->low_freq_factor;
        double high_f = (double)sp->high_freq_factor;
        double fac = (double)sp->factor;
        double wavelen = 2.0 * pi / base_inv_f;
        double low_w = orig / low_f;
        double high_w = orig / high_f;
        if (wavelen < high_w) {
            return base_inv_f;
        }
        if (wavelen > low_w) {
            return base_inv_f / fac;
        }
        double smooth = (orig / wavelen - low_f) / (high_f - low_f);
        return (1.0 - smooth) * (base_inv_f / fac) + smooth * base_inv_f;
    }
    case UNCP_ROPE_SCALE_YARN: {
        double low = floor(rope_yarn_find_corr_dim(d_r, sp->orig_ctx_len, (double)sp->high_freq_factor, theta));
        double high = ceil(rope_yarn_find_corr_dim(d_r, sp->orig_ctx_len, (double)sp->low_freq_factor, theta));
        double denom;
        double ramp;
        if (low < 0.0) {
            low = 0.0;
        }
        if (high > (double)(d_r - 1U)) {
            high = (double)(d_r - 1U);
        }
        denom = (high == low) ? 0.001 : (high - low);
        ramp = ((double)j - low) / denom;
        if (ramp < 0.0) {
            ramp = 0.0;
        }
        if (ramp > 1.0) {
            ramp = 1.0;
        }
        return (base_inv_f / (double)sp->factor) * ramp + base_inv_f * (1.0 - ramp);
    }
    case UNCP_ROPE_SCALE_FREQ_FACTORS: {
        float fv = bits_to_f32(read_u32_le(freq_factors_buf + (size_t)j * 4U));
        return base_inv_f / (double)fv;
    }
    default:
        return base_inv_f;
    }
}

int uncp_exec_rope_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *pos_buf,
    uint64_t pos_bytes,
    uint8_t pos_dt,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t theta_bits,
    uint32_t pos_offset,
    uint16_t rotary_dim,
    uint8_t dtype,
    uint8_t flags,
    const struct uncp_rope_scale_params *scale_params,
    const uint8_t *freq_factors_buf,
    uint64_t freq_factors_bytes,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool neox = (flags & UNCP_ROPE_FLAG_NEOX) != 0U;
    bool use_pos_ids = (flags & UNCP_ROPE_FLAG_POS_IDS) != 0U;
    bool use_exec_pos = (flags & UNCP_ROPE_FLAG_EXEC_SEQ_POS) != 0U;
    bool scaled = (flags & UNCP_ROPE_FLAG_SCALED) != 0U;
    float theta = bits_to_f32(theta_bits);
    uint32_t d_r = rotary_dim == 0U ? head_dim : (uint32_t)rotary_dim;
    double attn_eff = 1.0;
    double *inv_freqs = NULL;
    uint32_t half = d_r / 2U;
    uint64_t elems;
    uint64_t req;
    uint32_t b;
    uint32_t t;
    uint32_t h;
    uint32_t j;

    if ((flags & UNCP_ROPE_FLAG_RSVD_MASK) != 0U || (use_pos_ids && use_exec_pos)
        || (use_pos_ids && pos_buf == NULL)
        || batch_size == 0U || seq_len == 0U || num_heads == 0U || head_dim == 0U
        || d_r == 0U || (d_r % 2U) != 0U || d_r > head_dim || !isfinite(theta) || theta <= 0.0f) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (scaled) {
        if (!validate_rope_scale_params(scale_params, freq_factors_buf, freq_factors_bytes, d_r, (double)theta)) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
        attn_eff = (scale_params->attn_factor == 0.0f) ? 1.0 : (double)scale_params->attn_factor;
    } else if (scale_params != NULL || freq_factors_buf != NULL || freq_factors_bytes != 0ULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!is_scalar_float_dtype(dtype)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    uint64_t elems_ab;
    uint64_t elems_abc;
    if (!mul_u64(batch_size, seq_len, &elems_ab)
        || !mul_u64(elems_ab, num_heads, &elems_abc)
        || !mul_u64(elems_abc, head_dim, &elems)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(dtype, elems, &req) || req > x_bytes || req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (use_pos_ids) {
        uint64_t pos_req;
        if (pos_dt != UNCP_DTYPE_INT32 && pos_dt != UNCP_DTYPE_UINT32) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
        if (!uncp_tensor_byte_size(pos_dt, (uint64_t)batch_size * seq_len, &pos_req) || pos_req > pos_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }

    inv_freqs = (double *)malloc((size_t)half * sizeof(double));
    if (inv_freqs == NULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 1U);
    }
    for (j = 0U; j < half; ++j) {
        inv_freqs[j] = compute_rope_inv_freq(j, d_r, (double)theta, scaled, scale_params, freq_factors_buf);
    }

    for (b = 0U; b < batch_size; ++b) {
        for (t = 0U; t < seq_len; ++t) {
            double pos_val;
            if (use_pos_ids) {
                size_t pidx = (size_t)b * seq_len + t;
                pos_val = (pos_dt == UNCP_DTYPE_INT32)
                              ? (double)(int32_t)read_u32_le(pos_buf + pidx * 4U)
                              : (double)read_u32_le(pos_buf + pidx * 4U);
            } else {
                pos_val = (double)((uint64_t)pos_offset + (uint64_t)t);
            }
            for (h = 0U; h < num_heads; ++h) {
                size_t base = (((size_t)b * seq_len + t) * num_heads + h) * head_dim;
                for (j = 0U; j < half; ++j) {
                    size_t idx_a = neox ? (base + j) : (base + 2U * j);
                    size_t idx_b = neox ? (base + j + half) : (base + 2U * j + 1U);
                    double angle = pos_val * inv_freqs[j];
                    float ca = (float)(cos(angle) * attn_eff);
                    float sa = (float)(sin(angle) * attn_eff);
                    float xa = read_scalar_as_f32(x_buf, dtype, idx_a);
                    float xb = read_scalar_as_f32(x_buf, dtype, idx_b);
                    write_f32_as_scalar(y_buf, dtype, idx_a, xa * ca - xb * sa, true);
                    write_f32_as_scalar(y_buf, dtype, idx_b, xa * sa + xb * ca, true);
                }
                for (j = d_r; j < head_dim; ++j) {
                    float xv = read_scalar_as_f32(x_buf, dtype, base + j);
                    write_f32_as_scalar(y_buf, dtype, base + j, xv, true);
                }
            }
        }
    }
    free(inv_freqs);
    return 0;
}

int uncp_exec_act_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *up_buf,
    uint64_t up_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t elem_count,
    uint32_t act_type,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool is_gated = (act_type == UNCP_ACT_SWIGLU_GATED || act_type == UNCP_ACT_GEGLU_GATED);
    uint64_t req_x;
    uint64_t req_y;
    uint32_t i;

    if (elem_count == 0U || act_type > UNCP_ACT_GEGLU_GATED || (is_gated && up_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, elem_count, &req_x)
        || !uncp_tensor_byte_size(dst_dt, elem_count, &req_y)
        || req_x > x_bytes || req_y > y_bytes || (is_gated && req_x > up_bytes)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }

    for (i = 0U; i < elem_count; ++i) {
        float x = read_scalar_as_f32(x_buf, src_dt, i);
        float res;
        if (act_type == UNCP_ACT_SILU) {
            res = x / (1.0f + expf(-x));
        } else if (act_type == UNCP_ACT_GELU_EXACT) {
            res = 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
        } else if (act_type == UNCP_ACT_GELU_TANH) {
            float c = 0.79788456080286535588f;
            res = 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
        } else if (act_type == UNCP_ACT_RELU) {
            res = (isnan(x) || x > 0.0f) ? x : 0.0f;
        } else if (act_type == UNCP_ACT_SWIGLU_GATED) {
            float u = read_scalar_as_f32(up_buf, src_dt, i);
            res = (x / (1.0f + expf(-x))) * u;
        } else {
            float u = read_scalar_as_f32(up_buf, src_dt, i);
            float c = 0.79788456080286535588f;
            res = (0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)))) * u;
        }
        write_f32_as_scalar(y_buf, dst_dt, i, res, true);
    }
    return 0;
}

int uncp_exec_softmax_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t rows,
    uint32_t cols,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool log_sm = (flags & UNCP_SOFTMAX_FLAG_LOG) != 0U;
    uint64_t req_x;
    uint64_t req_y;
    uint32_t r;
    uint32_t c;

    if ((flags & UNCP_SOFTMAX_FLAG_RSVD_MASK) != 0U || rows == 0U || cols == 0U) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if ((uint64_t)rows > UINT64_MAX / (uint64_t)cols) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, (uint64_t)rows * cols, &req_x)
        || !uncp_tensor_byte_size(dst_dt, (uint64_t)rows * cols, &req_y)
        || req_x > x_bytes || req_y > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }

    for (r = 0U; r < rows; ++r) {
        float m = -INFINITY;
        bool has_nan_or_posinf = false;
        for (c = 0U; c < cols; ++c) {
            float v = read_scalar_as_f32(x_buf, src_dt, (size_t)r * cols + c);
            if (isnan(v) || (isinf(v) && v > 0.0f)) {
                has_nan_or_posinf = true;
                break;
            }
            if (v > m) {
                m = v;
            }
        }
        if (has_nan_or_posinf) {
            for (c = 0U; c < cols; ++c) {
                write_f32_as_scalar(y_buf, dst_dt, (size_t)r * cols + c, NAN, true);
            }
            continue;
        }
        if (isinf(m) && m < 0.0f) {
            float fill = log_sm ? -INFINITY : 0.0f;
            for (c = 0U; c < cols; ++c) {
                write_f32_as_scalar(y_buf, dst_dt, (size_t)r * cols + c, fill, true);
            }
            continue;
        }
        float sum = 0.0f;
        for (c = 0U; c < cols; ++c) {
            float v = read_scalar_as_f32(x_buf, src_dt, (size_t)r * cols + c);
            sum += expf(v - m);
        }
        float log_sum = logf(sum);
        for (c = 0U; c < cols; ++c) {
            float v = read_scalar_as_f32(x_buf, src_dt, (size_t)r * cols + c);
            float outv = log_sm ? ((v - m) - log_sum) : (expf(v - m) / sum);
            write_f32_as_scalar(y_buf, dst_dt, (size_t)r * cols + c, outv, true);
        }
    }
    return 0;
}

int uncp_exec_embed_lookup_core(
    const uint8_t *ids_buf,
    uint64_t ids_bytes,
    const uint8_t *table_buf,
    uint64_t table_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    uint32_t vocab_size,
    uint8_t ids_dt,
    uint8_t table_dt,
    uint8_t dst_dt,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    uint64_t ids_req;
    uint64_t tbl_req;
    uint64_t y_req;
    uint64_t row_bytes = 0ULL;
    float *row_tmp = NULL;
    uint32_t t;
    uint32_t i;

    if (num_tokens == 0U || hidden_dim == 0U || vocab_size == 0U
        || (ids_dt != UNCP_DTYPE_INT32 && ids_dt != UNCP_DTYPE_UINT32)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (uncp_query_op_support_mask(UNCP_OP_EMBED_LOOKUP, table_dt, dst_dt, ids_dt, UNCP_DTYPE_FP32) == 0ULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (uncp_dtype_is_block_quant(table_dt) && (hidden_dim % uncp_dtype_block_elems(table_dt)) != 0U) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if ((uint64_t)vocab_size > UINT64_MAX / (uint64_t)hidden_dim
        || (uint64_t)num_tokens > UINT64_MAX / (uint64_t)hidden_dim) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(ids_dt, num_tokens, &ids_req)
        || !uncp_tensor_byte_size(table_dt, (uint64_t)vocab_size * hidden_dim, &tbl_req)
        || !uncp_tensor_byte_size(dst_dt, (uint64_t)num_tokens * hidden_dim, &y_req)
        || ids_req > ids_bytes || tbl_req > table_bytes || y_req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    uncp_tensor_byte_size(table_dt, hidden_dim, &row_bytes);
    row_tmp = (float *)malloc((size_t)hidden_dim * sizeof(float));
    if (row_tmp == NULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }

    for (t = 0U; t < num_tokens; ++t) {
        uint32_t raw_id = read_u32_le(ids_buf + (size_t)t * 4U);
        if (ids_dt == UNCP_DTYPE_INT32) {
            int32_t sid = (int32_t)raw_id;
            if (sid < 0 || (uint32_t)sid >= vocab_size) {
                free(row_tmp);
                return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            }
        } else if (raw_id >= vocab_size) {
            free(row_tmp);
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
        dequant_row_to_f32(table_buf + (size_t)raw_id * (size_t)row_bytes, table_dt, hidden_dim, row_tmp);
        for (i = 0U; i < hidden_dim; ++i) {
            write_f32_as_scalar(y_buf, dst_dt, (size_t)t * hidden_dim + i, row_tmp[i], true);
        }
    }
    free(row_tmp);
    return 0;
}

int uncp_exec_elemwise_core(
    const uint8_t *a_buf,
    uint64_t a_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t elem_count,
    uint32_t subop,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t scalar_bits,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    uint64_t req_a;
    uint64_t req_y;
    uint32_t i;

    if (elem_count == 0U || subop > UNCP_ELEM_MIN || (subop != UNCP_ELEM_SCALE && b_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (uncp_query_op_support_mask(UNCP_OP_ELEMWISE, src_dt, dst_dt, src_dt, UNCP_DTYPE_FP32) == 0ULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, elem_count, &req_a)
        || !uncp_tensor_byte_size(dst_dt, elem_count, &req_y)
        || req_a > a_bytes || req_y > y_bytes || (subop != UNCP_ELEM_SCALE && req_a > b_bytes)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }

    if (src_dt == UNCP_DTYPE_UINT32) {
        for (i = 0U; i < elem_count; ++i) {
            uint64_t av = (uint64_t)read_u32_le(a_buf + i * 4U);
            uint64_t bv = (subop == UNCP_ELEM_SCALE) ? (uint64_t)scalar_bits : (uint64_t)read_u32_le(b_buf + i * 4U);
            uint64_t rv = 0ULL;
            if (subop == UNCP_ELEM_ADD) {
                rv = av + bv;
            } else if (subop == UNCP_ELEM_SUB) {
                rv = (av > bv) ? (av - bv) : 0ULL;
            } else if (subop == UNCP_ELEM_MUL || subop == UNCP_ELEM_SCALE) {
                rv = (av != 0ULL && bv > (uint64_t)UINT32_MAX / av) ? (uint64_t)UINT32_MAX : (av * bv);
            } else if (subop == UNCP_ELEM_DIV) {
                rv = (bv == 0ULL) ? 0ULL : (av / bv);
            } else if (subop == UNCP_ELEM_MAX) {
                rv = (av > bv) ? av : bv;
            } else {
                rv = (av < bv) ? av : bv;
            }
            if (rv > (uint64_t)UINT32_MAX) {
                rv = (uint64_t)UINT32_MAX;
            }
            write_u32_le(y_buf + i * 4U, (uint32_t)rv);
        }
        return 0;
    }

    if (is_scalar_int_dtype(src_dt)) {
        for (i = 0U; i < elem_count; ++i) {
            int64_t av = (src_dt == UNCP_DTYPE_INT8) ? (int64_t)(int8_t)a_buf[i]
                         : (src_dt == UNCP_DTYPE_INT32) ? (int64_t)(int32_t)read_u32_le(a_buf + i * 4U)
                         : (int64_t)read_u32_le(a_buf + i * 4U);
            int64_t bv = 0;
            int64_t rv = 0;
            if (subop != UNCP_ELEM_SCALE) {
                bv = (src_dt == UNCP_DTYPE_INT8) ? (int64_t)(int8_t)b_buf[i]
                     : (src_dt == UNCP_DTYPE_INT32) ? (int64_t)(int32_t)read_u32_le(b_buf + i * 4U)
                     : (int64_t)read_u32_le(b_buf + i * 4U);
            }
            if (subop == UNCP_ELEM_ADD) {
                rv = av + bv;
            } else if (subop == UNCP_ELEM_SUB) {
                rv = av - bv;
            } else if (subop == UNCP_ELEM_MUL) {
                rv = av * bv;
            } else if (subop == UNCP_ELEM_SCALE) {
                rv = av * (int64_t)(int32_t)scalar_bits;
            } else if (subop == UNCP_ELEM_DIV) {
                if (bv == 0) {
                    rv = 0;
                } else if (src_dt == UNCP_DTYPE_INT32 && av == INT32_MIN && bv == -1) {
                    rv = INT32_MAX;
                } else {
                    rv = av / bv;
                }
            } else if (subop == UNCP_ELEM_MAX) {
                rv = (av > bv) ? av : bv;
            } else {
                rv = (av < bv) ? av : bv;
            }
            if (dst_dt == UNCP_DTYPE_INT8) {
                int64_t clamped = rv < -128 ? -128 : (rv > 127 ? 127 : rv);
                y_buf[i] = (uint8_t)(int8_t)clamped;
            } else if (dst_dt == UNCP_DTYPE_INT32) {
                int64_t clamped = rv < INT32_MIN ? INT32_MIN : (rv > INT32_MAX ? INT32_MAX : rv);
                write_u32_le(y_buf + i * 4U, (uint32_t)(int32_t)clamped);
            } else {
                int64_t clamped = rv < 0 ? 0 : (rv > UINT32_MAX ? UINT32_MAX : rv);
                write_u32_le(y_buf + i * 4U, (uint32_t)clamped);
            }
        }
        return 0;
    }

    float scalar_f = bits_to_f32(scalar_bits);
    for (i = 0U; i < elem_count; ++i) {
        float av = read_scalar_as_f32(a_buf, src_dt, i);
        float bv = (subop == UNCP_ELEM_SCALE) ? scalar_f : read_scalar_as_f32(b_buf, src_dt, i);
        float rv;
        if (subop == UNCP_ELEM_ADD) {
            rv = av + bv;
        } else if (subop == UNCP_ELEM_SUB) {
            rv = av - bv;
        } else if (subop == UNCP_ELEM_MUL || subop == UNCP_ELEM_SCALE) {
            rv = av * bv;
        } else if (subop == UNCP_ELEM_DIV) {
            rv = av / bv;
        } else if (subop == UNCP_ELEM_MAX) {
            rv = (isnan(av) || isnan(bv)) ? NAN : fmaxf(av, bv);
        } else {
            rv = (isnan(av) || isnan(bv)) ? NAN : fminf(av, bv);
        }
        write_f32_as_scalar(y_buf, dst_dt, i, rv, true);
    }
    return 0;
}

static void encode_mxfp4_block(const float *src, uint8_t *blk) {
    static const float pos_vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float amax = 0.0f;
    uint32_t j;
    int e8m0;
    float scale;

    bool has_nan = false;
    for (j = 0U; j < 32U; ++j) {
        if (isnan(src[j])) {
            has_nan = true;
            break;
        }
        float av = fabsf(src[j]);
        if (av > amax) {
            amax = av;
        }
    }
    if (has_nan) {
        memset(blk, 0, 17U);
        blk[0] = 0xFFU;
        return;
    }
    if (amax == 0.0f) {
        e8m0 = 127;
    } else if (!isfinite(amax)) {
        e8m0 = 254;
    } else {
        int exp = (int)ceilf(log2f(amax / 6.0f));
        e8m0 = exp + 127;
        if (e8m0 < 0) {
            e8m0 = 0;
        }
        if (e8m0 > 254) {
            e8m0 = 254;
        }
    }
    blk[0] = (uint8_t)e8m0;
    scale = ldexpf(1.0f, e8m0 - 127);
    for (j = 0U; j < 16U; ++j) {
        uint8_t n[2];
        uint32_t k;
        for (k = 0U; k < 2U; ++k) {
            float v = src[2U * j + k];
            uint8_t sign_bit = (v < 0.0f) ? 8U : 0U;
            float target = fabsf(v) / scale;
            uint8_t best_m = 0U;
            float best_err = fabsf(pos_vals[0] - target);
            uint8_t m;
            for (m = 1U; m < 8U; ++m) {
                float err = fabsf(pos_vals[m] - target);
                if (err < best_err) {
                    best_err = err;
                    best_m = m;
                }
            }
            n[k] = sign_bit | best_m;
        }
        blk[1U + j] = (uint8_t)((n[0] & 0x0FU) | ((n[1] & 0x0FU) << 4U));
    }
}

static void encode_q8_0_block(const float *src, uint8_t *blk) {
    float amax = 0.0f;
    uint32_t j;
    float d;
    uint16_t d_bits;
    float d_f16;

    for (j = 0U; j < 32U; ++j) {
        float av = fabsf(src[j]);
        if (av > amax) {
            amax = av;
        }
    }
    d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    d_bits = f32_to_fp16(d);
    write_u16_le(blk, d_bits);
    d_f16 = fp16_to_f32(d_bits);
    for (j = 0U; j < 32U; ++j) {
        int8_t q = (d_f16 != 0.0f) ? (int8_t)rne_saturate_int((double)(src[j] / d_f16), -127, 127) : 0;
        blk[2U + j] = (uint8_t)q;
    }
}

int uncp_exec_quant_cast_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t elem_count,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t scale_bits,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool sat = (flags & UNCP_QCAST_FLAG_SATURATE) != 0U;
    float scale = bits_to_f32(scale_bits);
    bool src_scalar_int = (src_dt == UNCP_DTYPE_INT8 || src_dt == UNCP_DTYPE_INT4);
    bool dst_scalar_int = (dst_dt == UNCP_DTYPE_INT8 || dst_dt == UNCP_DTYPE_INT4);
    uint64_t req_x;
    uint64_t req_y;
    float *tmp;
    uint32_t i;

    if ((flags & UNCP_QCAST_FLAG_RSVD_MASK) != 0U || elem_count == 0U
        || !uncp_dtype_is_valid(src_dt) || !uncp_dtype_is_valid(dst_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if ((src_scalar_int ^ dst_scalar_int) && (!isfinite(scale) || scale <= 0.0f)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if ((elem_count % uncp_dtype_block_elems(src_dt)) != 0U
        || (elem_count % uncp_dtype_block_elems(dst_dt)) != 0U) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!uncp_tensor_byte_size(src_dt, elem_count, &req_x)
        || !uncp_tensor_byte_size(dst_dt, elem_count, &req_y)
        || req_x > x_bytes || req_y > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if ((dst_dt == UNCP_DTYPE_GGUF_Q4_K || dst_dt == UNCP_DTYPE_GGUF_Q5_K || dst_dt == UNCP_DTYPE_GGUF_Q6_K)
        && src_dt != dst_dt) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (src_dt == dst_dt && uncp_dtype_is_block_quant(src_dt)) {
        memcpy(y_buf, x_buf, (size_t)req_x);
        return 0;
    }

    tmp = (float *)malloc((size_t)elem_count * sizeof(float));
    if (tmp == NULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }

    if (src_dt == UNCP_DTYPE_INT4) {
        float s = dst_scalar_int ? 1.0f : scale;
        for (i = 0U; i < elem_count / 2U; ++i) {
            uint8_t b = x_buf[i];
            int8_t q0 = (b & 0x0FU) >= 8U ? (int8_t)((int32_t)(b & 0x0FU) - 16) : (int8_t)(b & 0x0FU);
            int8_t q1 = (b >> 4U) >= 8U ? (int8_t)((int32_t)(b >> 4U) - 16) : (int8_t)(b >> 4U);
            tmp[2U * i] = (float)q0 * s;
            tmp[2U * i + 1U] = (float)q1 * s;
        }
    } else if (uncp_dtype_is_block_quant(src_dt)) {
        if (!dequant_row_to_f32(x_buf, src_dt, elem_count, tmp)) {
            free(tmp);
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
    } else {
        for (i = 0U; i < elem_count; ++i) {
            float v = read_scalar_as_f32(x_buf, src_dt, i);
            tmp[i] = (src_dt == UNCP_DTYPE_INT8 && !dst_scalar_int) ? (v * scale) : v;
        }
    }

    if (dst_dt == UNCP_DTYPE_INT4) {
        for (i = 0U; i < elem_count / 2U; ++i) {
            double v0 = src_scalar_int ? (double)tmp[2U * i] : ((double)tmp[2U * i] / (double)scale);
            double v1 = src_scalar_int ? (double)tmp[2U * i + 1U] : ((double)tmp[2U * i + 1U] / (double)scale);
            int8_t q0 = (int8_t)rne_saturate_int(v0, -8, 7);
            int8_t q1 = (int8_t)rne_saturate_int(v1, -8, 7);
            y_buf[i] = (uint8_t)(((uint8_t)q0 & 0x0FU) | (((uint8_t)q1 & 0x0FU) << 4U));
        }
    } else if (dst_dt == UNCP_DTYPE_MXFP4) {
        for (i = 0U; i < elem_count / 32U; ++i) {
            encode_mxfp4_block(tmp + (size_t)i * 32U, y_buf + (size_t)i * 17U);
        }
    } else if (dst_dt == UNCP_DTYPE_GGUF_Q8_0) {
        for (i = 0U; i < elem_count / 32U; ++i) {
            encode_q8_0_block(tmp + (size_t)i * 32U, y_buf + (size_t)i * 34U);
        }
    } else if (dst_dt == UNCP_DTYPE_INT8 && !src_scalar_int) {
        for (i = 0U; i < elem_count; ++i) {
            write_f32_as_scalar(y_buf, dst_dt, i, tmp[i] / scale, sat);
        }
    } else {
        for (i = 0U; i < elem_count; ++i) {
            write_f32_as_scalar(y_buf, dst_dt, i, tmp[i], sat);
        }
    }

    free(tmp);
    return 0;
}

int uncp_exec_sdpa_core(
    const uint8_t *q_buf,
    uint64_t q_bytes,
    const uint8_t *k_buf,
    uint64_t k_bytes,
    const uint8_t *v_buf,
    uint64_t v_bytes,
    const uint8_t *mask_buf,
    uint64_t mask_bytes,
    const uint32_t mask_dims[4],
    uint8_t mask_dt,
    uint8_t *o_buf,
    uint64_t o_bytes,
    uint32_t batch,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t qk_head_dim,
    uint32_t v_head_dim,
    uint32_t scale_bits,
    uint32_t seq_pos,
    uint8_t q_dt,
    uint8_t k_dt,
    uint8_t v_dt,
    uint8_t o_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool causal = (flags & UNCP_SDPA_FLAG_CAUSAL) != 0U;
    bool has_mask = (flags & UNCP_SDPA_FLAG_HAS_MASK) != 0U;
    uint32_t eff_v_dim = v_head_dim == 0U ? qk_head_dim : v_head_dim;
    float scale = (scale_bits == 0U) ? (1.0f / sqrtf((float)qk_head_dim)) : bits_to_f32(scale_bits);
    uint32_t m0 = 1U;
    uint32_t m1 = 1U;
    uint32_t m2 = q_len;
    uint32_t m3 = kv_len;
    uint64_t base_pos = 0ULL;
    uint32_t gqa;
    uint64_t req;
    float *scores;
    uint32_t b;
    uint32_t hq;
    uint32_t qi;
    uint32_t kj;
    uint32_t d;

    (void)seq_pos;
    if ((flags & UNCP_SDPA_FLAG_PAGED_KV) != 0U) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if ((flags & UNCP_SDPA_FLAG_RSVD_MASK) != 0U || batch == 0U || q_len == 0U || kv_len == 0U
        || num_q_heads == 0U || num_kv_heads == 0U || (num_q_heads % num_kv_heads) != 0U
        || qk_head_dim == 0U || eff_v_dim == 0U || !isfinite(scale) || (has_mask && mask_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (causal) {
        if (kv_len < q_len) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
        base_pos = (uint64_t)(kv_len - q_len);
    }
    if (!is_scalar_float_dtype(q_dt) || !is_scalar_float_dtype(k_dt)
        || !is_scalar_float_dtype(v_dt) || !is_scalar_float_dtype(o_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    uint64_t q_elems;
    uint64_t k_elems;
    uint64_t v_elems;
    uint64_t o_elems;
    uint64_t t1;
    uint64_t t2;
    if (!mul_u64(batch, q_len, &t1) || !mul_u64(t1, num_q_heads, &t2)
        || !mul_u64(t2, qk_head_dim, &q_elems) || !mul_u64(t2, eff_v_dim, &o_elems)
        || !mul_u64(batch, kv_len, &t1) || !mul_u64(t1, num_kv_heads, &t2)
        || !mul_u64(t2, qk_head_dim, &k_elems) || !mul_u64(t2, eff_v_dim, &v_elems)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (!uncp_tensor_byte_size(q_dt, q_elems, &req) || req > q_bytes
        || !uncp_tensor_byte_size(k_dt, k_elems, &req) || req > k_bytes
        || !uncp_tensor_byte_size(v_dt, v_elems, &req) || req > v_bytes
        || !uncp_tensor_byte_size(o_dt, o_elems, &req) || req > o_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (has_mask) {
        uint64_t m_elems;
        if (!is_scalar_float_dtype(mask_dt)) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
        }
        if (mask_dims != NULL) {
            m0 = mask_dims[0];
            m1 = mask_dims[1];
            m2 = mask_dims[2];
            m3 = mask_dims[3];
            if ((m0 != 1U && m0 != batch) || (m1 != 1U && m1 != num_q_heads)
                || (m2 != 1U && m2 != q_len) || (m3 != 1U && m3 != kv_len)) {
                return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
            }
        }
        if (!mul_u64(m0, m1, &t1) || !mul_u64(t1, m2, &t2) || !mul_u64(t2, m3, &m_elems)
            || !uncp_tensor_byte_size(mask_dt, m_elems, &req) || req > mask_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }

    scores = (float *)malloc((size_t)kv_len * sizeof(float));
    if (scores == NULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }
    gqa = num_q_heads / num_kv_heads;
    for (b = 0U; b < batch; ++b) {
        for (hq = 0U; hq < num_q_heads; ++hq) {
            uint32_t hk = hq / gqa;
            for (qi = 0U; qi < q_len; ++qi) {
                float mx = -INFINITY;
                bool has_bad = false;
                for (kj = 0U; kj < kv_len; ++kj) {
                    if (causal && (uint64_t)kj > (base_pos + (uint64_t)qi)) {
                        scores[kj] = -INFINITY;
                        continue;
                    }
                    float dot = 0.0f;
                    size_t q_off = (((size_t)b * q_len + qi) * num_q_heads + hq) * qk_head_dim;
                    size_t k_off = (((size_t)b * kv_len + kj) * num_kv_heads + hk) * qk_head_dim;
                    for (d = 0U; d < qk_head_dim; ++d) {
                        dot += read_scalar_as_f32(q_buf, q_dt, q_off + d)
                               * read_scalar_as_f32(k_buf, k_dt, k_off + d);
                    }
                    float sc = dot * scale;
                    if (has_mask) {
                        size_t mb = (m0 == 1U) ? 0U : (size_t)b;
                        size_t mh = (m1 == 1U) ? 0U : (size_t)hq;
                        size_t mq = (m2 == 1U) ? 0U : (size_t)qi;
                        size_t mk = (m3 == 1U) ? 0U : (size_t)kj;
                        size_t m_idx = (((mb * m1 + mh) * m2 + mq) * m3 + mk);
                        sc += read_scalar_as_f32(mask_buf, mask_dt, m_idx);
                    }
                    scores[kj] = sc;
                    if (isnan(sc) || (isinf(sc) && sc > 0.0f)) {
                        has_bad = true;
                    } else if (sc > mx) {
                        mx = sc;
                    }
                }
                if (has_bad || (isinf(mx) && mx < 0.0f)) {
                    size_t o_off = (((size_t)b * q_len + qi) * num_q_heads + hq) * eff_v_dim;
                    float fill = has_bad ? NAN : 0.0f;
                    for (d = 0U; d < eff_v_dim; ++d) {
                        write_f32_as_scalar(o_buf, o_dt, o_off + d, fill, true);
                    }
                    continue;
                }
                float sum = 0.0f;
                for (kj = 0U; kj < kv_len; ++kj) {
                    scores[kj] = expf(scores[kj] - mx);
                    sum += scores[kj];
                }
                for (kj = 0U; kj < kv_len; ++kj) {
                    scores[kj] /= sum;
                }
                size_t o_off = (((size_t)b * q_len + qi) * num_q_heads + hq) * eff_v_dim;
                for (d = 0U; d < eff_v_dim; ++d) {
                    float acc = 0.0f;
                    for (kj = 0U; kj < kv_len; ++kj) {
                        size_t v_off = (((size_t)b * kv_len + kj) * num_kv_heads + hk) * eff_v_dim;
                        acc += scores[kj] * read_scalar_as_f32(v_buf, v_dt, v_off + d);
                    }
                    write_f32_as_scalar(o_buf, o_dt, o_off + d, acc, true);
                }
            }
        }
    }
    free(scores);
    return 0;
}

int uncp_exec_moe_route_core(
    const uint8_t *logits_buf,
    uint64_t logits_bytes,
    const uint8_t *bias_buf,
    uint64_t bias_bytes,
    uint8_t bias_dt,
    uint8_t *weights_buf,
    uint64_t weights_bytes,
    uint8_t *indices_buf,
    uint64_t indices_bytes,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t n_group,
    uint32_t topk_group,
    uint32_t flags,
    uint32_t eps_bits,
    uint32_t route_scale_bits,
    uint8_t logits_dt,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool renorm = (flags & UNCP_MOE_FLAG_RENORM) != 0U;
    bool use_sigmoid = (flags & UNCP_MOE_FLAG_SIGMOID) != 0U;
    bool has_bias = (flags & UNCP_MOE_FLAG_HAS_BIAS) != 0U;
    float eps = bits_to_f32(eps_bits);
    float route_scale = (route_scale_bits == 0U) ? 1.0f : bits_to_f32(route_scale_bits);
    uint64_t logits_elems;
    uint64_t out_elems;
    uint64_t req;
    float *probs;
    float *sel_scores;
    bool *used;
    bool *group_allowed;
    uint32_t t;
    uint32_t e;
    uint32_t k;

    if ((flags & UNCP_MOE_FLAG_RSVD_MASK) != 0U || num_tokens == 0U || num_experts == 0U
        || top_k == 0U || top_k > num_experts || !isfinite(eps) || eps < 0.0f
        || !isfinite(route_scale) || route_scale <= 0.0f || (has_bias && bias_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (n_group > 0U) {
        uint32_t g_sz;
        if ((num_experts % n_group) != 0U || topk_group == 0U || topk_group > n_group) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
        g_sz = num_experts / n_group;
        if (top_k > topk_group * g_sz) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
    }
    if (!is_scalar_float_dtype(logits_dt) || (has_bias && !is_scalar_float_dtype(bias_dt))) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (!mul_u64(num_tokens, num_experts, &logits_elems)
        || !mul_u64(num_tokens, top_k, &out_elems)
        || !uncp_tensor_byte_size(logits_dt, logits_elems, &req) || req > logits_bytes
        || !uncp_tensor_byte_size(UNCP_DTYPE_FP32, out_elems, &req) || req > weights_bytes
        || !uncp_tensor_byte_size(UNCP_DTYPE_UINT32, out_elems, &req) || req > indices_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (has_bias) {
        if (!uncp_tensor_byte_size(bias_dt, num_experts, &req) || req > bias_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }

    probs = (float *)malloc((size_t)num_experts * sizeof(float));
    sel_scores = (float *)malloc((size_t)num_experts * sizeof(float));
    used = (bool *)malloc((size_t)num_experts * sizeof(bool));
    group_allowed = (bool *)malloc((size_t)num_experts * sizeof(bool));
    if (probs == NULL || sel_scores == NULL || used == NULL || group_allowed == NULL) {
        free(probs);
        free(sel_scores);
        free(used);
        free(group_allowed);
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }

    for (t = 0U; t < num_tokens; ++t) {
        if (use_sigmoid) {
            for (e = 0U; e < num_experts; ++e) {
                float v = read_scalar_as_f32(logits_buf, logits_dt, (size_t)t * num_experts + e);
                probs[e] = 1.0f / (1.0f + expf(-v));
                used[e] = false;
                group_allowed[e] = (n_group == 0U);
            }
        } else {
            float mx = -INFINITY;
            float sum = 0.0f;
            for (e = 0U; e < num_experts; ++e) {
                float v = read_scalar_as_f32(logits_buf, logits_dt, (size_t)t * num_experts + e);
                if (v > mx) {
                    mx = v;
                }
                used[e] = false;
                group_allowed[e] = (n_group == 0U);
            }
            for (e = 0U; e < num_experts; ++e) {
                float v = read_scalar_as_f32(logits_buf, logits_dt, (size_t)t * num_experts + e);
                probs[e] = expf(v - mx);
                sum += probs[e];
            }
            for (e = 0U; e < num_experts; ++e) {
                probs[e] /= sum;
            }
        }

        for (e = 0U; e < num_experts; ++e) {
            float bv = has_bias ? read_scalar_as_f32(bias_buf, bias_dt, e) : 0.0f;
            sel_scores[e] = probs[e] + bv;
        }

        if (n_group > 0U) {
            uint32_t g_sz = num_experts / n_group;
            uint32_t g;
            uint32_t tg;
            bool *g_picked = (bool *)calloc(n_group, sizeof(bool));
            float *g_scores = (float *)malloc((size_t)n_group * sizeof(float));
            if (g_picked == NULL || g_scores == NULL) {
                free(g_picked);
                free(g_scores);
                free(probs);
                free(sel_scores);
                free(used);
                free(group_allowed);
                return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
            }
            for (g = 0U; g < n_group; ++g) {
                float top1 = -INFINITY;
                float top2 = -INFINITY;
                uint32_t idx;
                for (idx = 0U; idx < g_sz; ++idx) {
                    float sv = sel_scores[g * g_sz + idx];
                    if (sv > top1) {
                        top2 = top1;
                        top1 = sv;
                    } else if (sv > top2) {
                        top2 = sv;
                    }
                }
                g_scores[g] = (g_sz >= 2U) ? (top1 + top2) : top1;
            }
            for (tg = 0U; tg < topk_group; ++tg) {
                uint32_t best_g = 0U;
                float best_gs = -INFINITY;
                bool g_found = false;
                for (g = 0U; g < n_group; ++g) {
                    if (!g_picked[g] && (!g_found || (!isnan(g_scores[g]) && (isnan(best_gs) || g_scores[g] > best_gs)))) {
                        best_gs = g_scores[g];
                        best_g = g;
                        g_found = true;
                    }
                }
                g_picked[best_g] = true;
                for (e = best_g * g_sz; e < (best_g + 1U) * g_sz; ++e) {
                    group_allowed[e] = true;
                }
            }
            free(g_picked);
            free(g_scores);
        }

        float w_sum = 0.0f;
        for (k = 0U; k < top_k; ++k) {
            uint32_t best_e = 0U;
            float best_s = -INFINITY;
            bool found = false;
            for (e = 0U; e < num_experts; ++e) {
                if (group_allowed[e] && !used[e]
                    && (!found || (!isnan(sel_scores[e]) && (isnan(best_s) || sel_scores[e] > best_s)))) {
                    best_s = sel_scores[e];
                    best_e = e;
                    found = true;
                }
            }
            used[best_e] = true;
            write_f32_as_scalar(weights_buf, UNCP_DTYPE_FP32, (size_t)t * top_k + k, probs[best_e], true);
            write_u32_le(indices_buf + ((size_t)t * top_k + k) * 4U, best_e);
            w_sum += probs[best_e];
        }
        for (k = 0U; k < top_k; ++k) {
            float wv = read_scalar_as_f32(weights_buf, UNCP_DTYPE_FP32, (size_t)t * top_k + k);
            if (renorm) {
                wv = wv / (w_sum + eps);
            }
            wv *= route_scale;
            write_f32_as_scalar(weights_buf, UNCP_DTYPE_FP32, (size_t)t * top_k + k, wv, true);
        }
    }
    free(probs);
    free(sel_scores);
    free(used);
    free(group_allowed);
    return 0;
}

int uncp_exec_moe_grouped_gemm_core(
    const uint8_t *a_buf,
    uint64_t a_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    const uint8_t *idx_buf,
    uint64_t idx_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t num_experts_or_g,
    uint32_t top_k,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool fixed_batch = (flags & UNCP_GGEMM_FLAG_FIXED_BATCH) != 0U;
    bool input_per_topk = (flags & UNCP_GGEMM_FLAG_INPUT_PER_TOPK) != 0U;
    bool trans_a = (flags & UNCP_GGEMM_FLAG_TRANS_A) != 0U;
    bool trans_b = (flags & UNCP_GGEMM_FLAG_TRANS_B) != 0U;
    bool sat = (flags & UNCP_GGEMM_FLAG_SATURATE) != 0U;
    uint64_t a_elems;
    uint64_t b_elems;
    uint64_t y_elems;
    uint64_t req;
    uint64_t t1;

    if ((flags & UNCP_GGEMM_FLAG_RSVD_MASK) != 0U || m == 0U || n == 0U || k == 0U || num_experts_or_g == 0U) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (acc_dt != UNCP_DTYPE_FP32) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (uncp_query_op_support_mask(UNCP_OP_MOE_GROUPED_GEMM, src_dt, dst_dt, wt_dt, acc_dt) == 0ULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (uncp_dtype_is_block_quant(wt_dt) && (!trans_b || (k % uncp_dtype_block_elems(wt_dt)) != 0U)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }

    if (fixed_batch) {
        uint64_t a_slice_bytes = 0ULL;
        uint64_t b_slice_bytes = 0ULL;
        uint64_t y_slice_bytes = 0ULL;
        uint32_t g;
        if (!mul_u64(num_experts_or_g, m, &t1) || !mul_u64(t1, k, &a_elems)
            || !mul_u64(num_experts_or_g, n, &t1) || !mul_u64(t1, k, &b_elems)
            || !mul_u64(num_experts_or_g, m, &t1) || !mul_u64(t1, n, &y_elems)
            || !uncp_tensor_byte_size(src_dt, a_elems, &req) || req > a_bytes
            || !uncp_tensor_byte_size(wt_dt, b_elems, &req) || req > b_bytes
            || !uncp_tensor_byte_size(dst_dt, y_elems, &req) || req > y_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
        uncp_tensor_byte_size(src_dt, (uint64_t)m * k, &a_slice_bytes);
        uncp_tensor_byte_size(wt_dt, (uint64_t)n * k, &b_slice_bytes);
        uncp_tensor_byte_size(dst_dt, (uint64_t)m * n, &y_slice_bytes);
        uint32_t sub_flags = (trans_a ? UNCP_GEMM_FLAG_TRANS_A : 0U)
                             | (trans_b ? UNCP_GEMM_FLAG_TRANS_B : 0U)
                             | (sat ? UNCP_GEMM_FLAG_SATURATE : 0U);
        for (g = 0U; g < num_experts_or_g; ++g) {
            if (uncp_exec_gemm_core(
                    a_buf + (size_t)g * (size_t)a_slice_bytes, a_slice_bytes,
                    b_buf + (size_t)g * (size_t)b_slice_bytes, b_slice_bytes,
                    NULL, 0ULL,
                    y_buf + (size_t)g * (size_t)y_slice_bytes, y_slice_bytes,
                    m, n, k, src_dt, dst_dt, wt_dt, acc_dt, 0x3F800000U, sub_flags,
                    out_sct, out_sc, out_dnr) != 0) {
                return -1;
            }
        }
        return 0;
    }

    if (top_k == 0U || idx_buf == NULL) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    uint64_t idx_elems;
    if (!mul_u64(m, top_k, &idx_elems)
        || !mul_u64(input_per_topk ? idx_elems : (uint64_t)m, k, &a_elems)
        || !mul_u64(num_experts_or_g, n, &t1) || !mul_u64(t1, k, &b_elems)
        || !mul_u64(idx_elems, n, &y_elems)
        || !uncp_tensor_byte_size(src_dt, a_elems, &req) || req > a_bytes
        || !uncp_tensor_byte_size(wt_dt, b_elems, &req) || req > b_bytes
        || !uncp_tensor_byte_size(UNCP_DTYPE_UINT32, idx_elems, &req) || req > idx_bytes
        || !uncp_tensor_byte_size(dst_dt, y_elems, &req) || req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }

    uint64_t a_vec_bytes = 0ULL;
    uint64_t b_mat_bytes = 0ULL;
    uint64_t y_vec_bytes = 0ULL;
    uncp_tensor_byte_size(src_dt, k, &a_vec_bytes);
    uncp_tensor_byte_size(wt_dt, (uint64_t)n * k, &b_mat_bytes);
    uncp_tensor_byte_size(dst_dt, n, &y_vec_bytes);
    uint32_t sub_flags = (trans_a ? UNCP_GGEMM_FLAG_TRANS_A : 0U)
                         | (trans_b ? UNCP_GGEMM_FLAG_TRANS_B : 0U)
                         | (sat ? UNCP_GGEMM_FLAG_SATURATE : 0U);
    uint32_t t;
    uint32_t r;
    for (t = 0U; t < m; ++t) {
        for (r = 0U; r < top_k; ++r) {
            size_t slot = (size_t)t * top_k + r;
            uint32_t e_idx = read_u32_le(idx_buf + slot * 4U);
            if (e_idx >= num_experts_or_g) {
                return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            }
            size_t a_slot = input_per_topk ? slot : (size_t)t;
            if (uncp_exec_gemm_core(
                    a_buf + a_slot * (size_t)a_vec_bytes, a_vec_bytes,
                    b_buf + (size_t)e_idx * (size_t)b_mat_bytes, b_mat_bytes,
                    NULL, 0ULL,
                    y_buf + slot * (size_t)y_vec_bytes, y_vec_bytes,
                    1U, n, k, src_dt, dst_dt, wt_dt, acc_dt, 0x3F800000U, sub_flags,
                    out_sct, out_sc, out_dnr) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

int uncp_exec_moe_combine_core(
    const uint8_t *expert_out_buf,
    uint64_t expert_out_bytes,
    const uint8_t *weights_buf,
    uint64_t weights_bytes,
    const uint8_t *shared_buf,
    uint64_t shared_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t hidden_dim,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    bool add_shared = (flags & UNCP_MOE_COMBINE_FLAG_ADD_SHARED) != 0U;
    uint64_t t1;
    uint64_t e_elems;
    uint64_t w_elems;
    uint64_t y_elems;
    uint64_t req;
    uint32_t t;
    uint32_t d;
    uint32_t r;

    if ((flags & UNCP_MOE_COMBINE_FLAG_RSVD_MASK) != 0U || num_tokens == 0U
        || top_k == 0U || hidden_dim == 0U || (add_shared && shared_buf == NULL)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!is_scalar_float_dtype(src_dt) || !is_scalar_float_dtype(dst_dt)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (!mul_u64(num_tokens, top_k, &w_elems)
        || !mul_u64(w_elems, hidden_dim, &e_elems)
        || !mul_u64(num_tokens, hidden_dim, &y_elems)
        || !uncp_tensor_byte_size(src_dt, e_elems, &req) || req > expert_out_bytes
        || !uncp_tensor_byte_size(UNCP_DTYPE_FP32, w_elems, &req) || req > weights_bytes
        || !uncp_tensor_byte_size(dst_dt, y_elems, &req) || req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    if (add_shared) {
        if (!uncp_tensor_byte_size(src_dt, y_elems, &t1) || t1 > shared_bytes) {
            return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }

    for (t = 0U; t < num_tokens; ++t) {
        for (d = 0U; d < hidden_dim; ++d) {
            float acc = 0.0f;
            for (r = 0U; r < top_k; ++r) {
                float wv = read_scalar_as_f32(weights_buf, UNCP_DTYPE_FP32, (size_t)t * top_k + r);
                float ev = read_scalar_as_f32(expert_out_buf, src_dt, (((size_t)t * top_k + r) * hidden_dim) + d);
                acc += wv * ev;
            }
            if (add_shared) {
                acc += read_scalar_as_f32(shared_buf, src_dt, (size_t)t * hidden_dim + d);
            }
            write_f32_as_scalar(y_buf, dst_dt, (size_t)t * hidden_dim + d, acc, true);
        }
    }
    return 0;
}

int uncp_exec_tensor_concat_core(
    const uint8_t *a_buf,
    uint64_t a_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t outer_count,
    uint32_t a_axis_dim,
    uint32_t b_axis_dim,
    uint32_t inner_count,
    uint8_t dtype,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    uint64_t t1;
    uint64_t a_elems;
    uint64_t b_elems;
    uint64_t y_elems;
    uint64_t req;
    uint32_t elem_bytes;
    uint32_t o;

    if (flags != 0U || outer_count == 0U || a_axis_dim == 0U || b_axis_dim == 0U || inner_count == 0U) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    if (!uncp_dtype_is_valid(dtype) || uncp_dtype_is_block_quant(dtype)) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    uint64_t y_axis_dim = (uint64_t)a_axis_dim + (uint64_t)b_axis_dim;
    if (!mul_u64(outer_count, a_axis_dim, &t1) || !mul_u64(t1, inner_count, &a_elems)
        || !mul_u64(outer_count, b_axis_dim, &t1) || !mul_u64(t1, inner_count, &b_elems)
        || !mul_u64(outer_count, y_axis_dim, &t1) || !mul_u64(t1, inner_count, &y_elems)
        || !uncp_tensor_byte_size(dtype, a_elems, &req) || req > a_bytes
        || !uncp_tensor_byte_size(dtype, b_elems, &req) || req > b_bytes
        || !uncp_tensor_byte_size(dtype, y_elems, &req) || req > y_bytes) {
        return set_err(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    elem_bytes = uncp_dtype_block_bytes(dtype);
    size_t a_chunk = (size_t)a_axis_dim * (size_t)inner_count * (size_t)elem_bytes;
    size_t b_chunk = (size_t)b_axis_dim * (size_t)inner_count * (size_t)elem_bytes;
    size_t y_chunk = a_chunk + b_chunk;
    for (o = 0U; o < outer_count; ++o) {
        memcpy(y_buf + (size_t)o * y_chunk, a_buf + (size_t)o * a_chunk, a_chunk);
        memcpy(y_buf + (size_t)o * y_chunk + a_chunk, b_buf + (size_t)o * b_chunk, b_chunk);
    }
    return 0;
}
