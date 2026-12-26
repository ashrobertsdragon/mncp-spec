/**
 * @file fuzz_rope_scale.c
 * @brief libFuzzer harness targeting UNCP v0.3 parameterized RoPE scaling validation and math.
 */

#include "uncp_abi.h"
#include "uncp_ops.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/** @brief Fuzz uncp_exec_rope_core across all 6 scaling modes, dtypes, flags, and edge floats. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    struct uncp_rope_scale_params sp;
    uint8_t x_buf[512];
    uint8_t y_buf[512];
    uint8_t pos_buf[64];
    uint8_t ff_buf[128];
    uint8_t sct = 0U;
    uint8_t sc = 0U;
    uint8_t dnr = 0U;
    uint32_t theta_bits = 0x461C4000U;
    uint32_t pos_offset = 0U;
    uint16_t rotary_dim = 0U;
    uint8_t batch_size;
    uint8_t seq_len;
    uint8_t num_heads;
    uint8_t head_dim;
    uint8_t dtype;
    uint8_t flags;
    uint8_t pos_dt;
    bool use_scale;
    bool use_ff;
    size_t copy_n;

    if (size < 48U) {
        return 0;
    }
    memset(&sp, 0, sizeof(sp));
    memset(x_buf, 0, sizeof(x_buf));
    memset(y_buf, 0, sizeof(y_buf));
    memset(pos_buf, 0, sizeof(pos_buf));
    memset(ff_buf, 0, sizeof(ff_buf));

    memcpy(&sp, data, sizeof(sp));
    batch_size = (uint8_t)((data[32] % 2U) + 1U);
    seq_len = (uint8_t)((data[33] % 4U) + 1U);
    num_heads = (uint8_t)((data[34] % 2U) + 1U);
    head_dim = (uint8_t)(((data[35] % 8U) + 1U) * 2U);
    dtype = data[36] % 16U;
    flags = data[37];
    pos_dt = (data[38] & 1U) ? UNCP_DTYPE_INT32 : UNCP_DTYPE_FP32;
    use_scale = (data[39] & 1U) != 0U;
    use_ff = (data[39] & 2U) != 0U;

    memcpy(&theta_bits, data + 40U, 4U);
    pos_offset = (uint32_t)data[44] * 16U;
    rotary_dim = (uint16_t)(data[45] & 0x1EU);
    if ((data[46] & 1U) != 0U) {
        sp.magic = UNCP_ROPE_SCALE_MAGIC;
    }

    copy_n = (size - 48U) < sizeof(x_buf) ? (size - 48U) : sizeof(x_buf);
    memcpy(x_buf, data + 48U, copy_n);
    copy_n = (size - 48U) < sizeof(pos_buf) ? (size - 48U) : sizeof(pos_buf);
    memcpy(pos_buf, data + 48U, copy_n);
    copy_n = (size - 48U) < sizeof(ff_buf) ? (size - 48U) : sizeof(ff_buf);
    memcpy(ff_buf, data + 48U, copy_n);

    (void)uncp_exec_rope_core(
        x_buf,
        sizeof(x_buf),
        (flags & UNCP_ROPE_FLAG_POS_IDS) ? pos_buf : NULL,
        (flags & UNCP_ROPE_FLAG_POS_IDS) ? sizeof(pos_buf) : 0U,
        pos_dt,
        y_buf,
        sizeof(y_buf),
        batch_size,
        seq_len,
        num_heads,
        head_dim,
        theta_bits,
        pos_offset,
        rotary_dim,
        dtype,
        flags,
        use_scale ? &sp : NULL,
        use_ff ? ff_buf : NULL,
        use_ff ? sizeof(ff_buf) : 0U,
        &sct,
        &sc,
        &dnr
    );

    return 0;
}
