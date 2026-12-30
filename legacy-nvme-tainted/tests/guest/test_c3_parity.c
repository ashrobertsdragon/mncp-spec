/**
 * @file test_c3_parity.c
 * @brief Transport-independent libuncp parity suite run identically over ipc:// and /dev/accel/accel0.
 */

#include "libuncp.h"
#include "uncp_transport.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define POOL_ITERS       72U
#define POOL_CHUNK_BYTES (512U * 1024U)
#define BIG_XFER_BYTES   (6U * 1024U * 1024U)

/** @brief Verify compact 0x0C capability masks and reserved-bit zeroing against independent table. */
static int verify_query_op_support(struct uncp_device *dev) {
    struct support_case {
        const char *label;
        uint8_t     opcode;
        uint8_t     src_dt;
        uint8_t     dst_dt;
        uint8_t     wt_dt;
        uint8_t     acc_dt;
        uint32_t    op_flags;
        uint64_t    expected;
    };
    const struct support_case cases[] = {
        { "gemm_f32", UNCP_OP_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "gemm_f32_trans_b", UNCP_OP_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_GEMM_FLAG_TRANS_B, 0x0BULL },
        { "gemm_q8_no_trans_b", UNCP_OP_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_GGUF_Q8_0, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "gemm_q8_trans_b", UNCP_OP_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_GGUF_Q8_0, UNCP_DTYPE_FP32, UNCP_GEMM_FLAG_TRANS_B, 0x0BULL },
        { "gemm_rsvd_flag", UNCP_OP_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0x10U, 0ULL },
        { "gemm_bad_acc", UNCP_OP_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP16, 0U, 0ULL },
        { "gemv_q4k_trans_b", UNCP_OP_GEMV, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_GGUF_Q4_K, UNCP_DTYPE_FP32, UNCP_GEMM_FLAG_TRANS_B, 0x0BULL },
        { "gemv_q4k_no_trans_b", UNCP_OP_GEMV, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_GGUF_Q4_K, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "rms_norm_f32", UNCP_OP_RMS_NORM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "rms_norm_wt_mismatch", UNCP_OP_RMS_NORM, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_BF16, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "rms_norm_no_weight", UNCP_OP_RMS_NORM, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_BF16, UNCP_DTYPE_FP32, UNCP_NORM_FLAG_NO_WEIGHT, 0x0BULL },
        { "rms_norm_rsvd", UNCP_OP_RMS_NORM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0x04U, 0ULL },
        { "layer_norm_f32", UNCP_OP_LAYER_NORM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "layer_norm_no_wt_bias", UNCP_OP_LAYER_NORM, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_BF16, UNCP_DTYPE_FP32, UNCP_NORM_FLAG_NO_WEIGHT | UNCP_NORM_FLAG_NO_BIAS, 0x0BULL },
        { "layer_norm_wt_needed", UNCP_OP_LAYER_NORM, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_BF16, UNCP_DTYPE_FP32, UNCP_NORM_FLAG_NO_WEIGHT, 0ULL },
        { "rope_f32", UNCP_OP_ROPE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "rope_scaled_pos_neox", UNCP_OP_ROPE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32, UNCP_ROPE_FLAG_SCALED | UNCP_ROPE_FLAG_POS_IDS | UNCP_ROPE_FLAG_NEOX, 0x0BULL },
        { "rope_mutex_flags", UNCP_OP_ROPE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32, UNCP_ROPE_FLAG_POS_IDS | UNCP_ROPE_FLAG_EXEC_SEQ_POS, 0ULL },
        { "rope_rsvd_flag", UNCP_OP_ROPE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32, 0x10U, 0ULL },
        { "rope_bad_wt", UNCP_OP_ROPE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "sdpa_f32", UNCP_OP_SDPA, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x1BULL },
        { "sdpa_paged_causal", UNCP_OP_SDPA, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_FP16, UNCP_DTYPE_FP32, UNCP_SDPA_FLAG_CAUSAL | UNCP_SDPA_FLAG_PAGED_KV, 0x1BULL },
        { "sdpa_rsvd", UNCP_OP_SDPA, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0x08U, 0ULL },
        { "act_0", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "act_1", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 1U, 0x0BULL },
        { "act_2", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 2U, 0x0BULL },
        { "act_3", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 3U, 0x0BULL },
        { "act_4", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 4U, 0x0BULL },
        { "act_5", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 5U, 0x0BULL },
        { "act_6_bad", UNCP_OP_ACT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 6U, 0ULL },
        { "softmax_f32", UNCP_OP_SOFTMAX, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_SOFTMAX_FLAG_LOG, 0x0BULL },
        { "softmax_rsvd", UNCP_OP_SOFTMAX, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0x02U, 0ULL },
        { "embed_q8", UNCP_OP_EMBED_LOOKUP, UNCP_DTYPE_GGUF_Q8_0, UNCP_DTYPE_FP32, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "embed_nonzero_flag", UNCP_OP_EMBED_LOOKUP, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32, 1U, 0ULL },
        { "elem_0", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "elem_1", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 1U, 0x0BULL },
        { "elem_2", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 2U, 0x0BULL },
        { "elem_3", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 3U, 0x0BULL },
        { "elem_4", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 4U, 0x0BULL },
        { "elem_5", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 5U, 0x0BULL },
        { "elem_6", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 6U, 0x0BULL },
        { "elem_7_bad", UNCP_OP_ELEMWISE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 7U, 0ULL },
        { "moe_route_ok", UNCP_OP_MOE_ROUTE, UNCP_DTYPE_FP16, UNCP_DTYPE_FP32, UNCP_DTYPE_BF16, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "moe_route_bias_bad", UNCP_OP_MOE_ROUTE, UNCP_DTYPE_FP16, UNCP_DTYPE_FP32, UNCP_DTYPE_BF16, UNCP_DTYPE_FP32, UNCP_MOE_FLAG_HAS_BIAS, 0ULL },
        { "moe_route_bias_ok", UNCP_OP_MOE_ROUTE, UNCP_DTYPE_FP16, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_MOE_FLAG_HAS_BIAS | UNCP_MOE_FLAG_SIGMOID, 0x0BULL },
        { "qcast_ok", UNCP_OP_QUANT_CAST, UNCP_DTYPE_GGUF_Q8_0, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_QCAST_FLAG_SATURATE, 0x0BULL },
        { "qcast_q4k_bad", UNCP_OP_QUANT_CAST, UNCP_DTYPE_FP32, UNCP_DTYPE_GGUF_Q4_K, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "moe_ggemm_no_tb", UNCP_OP_MOE_GROUPED_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_GGUF_Q8_0, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "moe_ggemm_tb", UNCP_OP_MOE_GROUPED_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_GGUF_Q8_0, UNCP_DTYPE_FP32, UNCP_GGEMM_FLAG_TRANS_B, 0x0BULL },
        { "moe_ggemm_rsvd", UNCP_OP_MOE_GROUPED_GEMM, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0x04U, 0ULL },
        { "moe_combine_ok", UNCP_OP_MOE_COMBINE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_MOE_COMBINE_FLAG_ADD_SHARED, 0x0BULL },
        { "moe_combine_rsvd", UNCP_OP_MOE_COMBINE, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0x02U, 0ULL },
        { "concat_ok", UNCP_OP_TENSOR_CONCAT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0x0BULL },
        { "concat_bad_flag", UNCP_OP_TENSOR_CONCAT, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 1U, 0ULL },
        { "bad_dtype_99", UNCP_OP_GEMM, 99U, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "bad_opcode_low", 0x1FU, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0ULL },
        { "bad_opcode_high", 0x2FU, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, 0U, 0ULL },
    };
    const size_t n = sizeof(cases) / sizeof(cases[0]);
    size_t i;

    for (i = 0U; i < n; ++i) {
        uint64_t mask = 0xFFFFFFFFFFFFFFFFULL;
        int rc = uncp_query_op_support(
            dev,
            cases[i].opcode,
            cases[i].src_dt,
            cases[i].dst_dt,
            cases[i].wt_dt,
            cases[i].acc_dt,
            cases[i].op_flags,
            &mask
        );
        if (rc != 0 || mask != cases[i].expected || (mask & ~0x1FULL) != 0ULL) {
            fprintf(stderr, "C3_FAIL: query_op_support(%s) rc=%d got=0x%llx exp=0x%llx\n",
                    cases[i].label, rc, (unsigned long long)mask, (unsigned long long)cases[i].expected);
            return 0;
        }
    }
    return 1;
}

/** @brief Entrypoint executing full vertical slice, graph, fence, negative, and staging-pool checks. */
int main(int argc, char **argv) {
    const char *uri;
    struct uncp_device *dev = NULL;
    struct uncp_identify id;
    struct uncp_op_cap_desc gemm_cap;
    struct uncp_op_cap_desc rope_cap;
    uint32_t ctx_id = 0U;
    uint64_t ha = 0ULL;
    uint64_t hb = 0ULL;
    uint64_t hy = 0ULL;
    uint64_t hfill = 0ULL;
    uint64_t hcopy = 0ULL;
    uint64_t gx = 0ULL;
    uint64_t gy = 0ULL;
    uint64_t hpool = 0ULL;
    uint64_t hbig = 0ULL;
    uint64_t gh = 0ULL;
    const float a_mat[4 * 6] = {
        1.0f, -2.0f, 3.0f, 0.5f, -1.5f, 2.0f,
        -0.5f, 4.0f, 1.0f, -2.5f, 3.0f, 0.25f,
        2.0f, 0.0f, -1.0f, 1.5f, 2.5f, -3.0f,
        0.25f, -1.0f, 2.0f, 3.0f, -0.5f, 1.0f
    };
    const float b_mat[5 * 6] = {
        2.0f, 1.0f, -1.0f, 0.5f, 0.0f, 1.5f,
        -1.0f, 0.5f, 2.0f, -1.5f, 3.0f, 0.25f,
        0.5f, -2.0f, 1.5f, 2.0f, -0.5f, 1.0f,
        1.5f, 1.0f, 0.25f, -1.0f, 2.0f, -0.5f,
        -0.25f, 3.0f, -1.5f, 1.0f, 0.5f, 2.0f
    };
    float y_mat[4 * 5];
    uint32_t fill_out[1024];
    const float gx_in[4] = {1.0f, -2.0f, 3.5f, 4.0f};
    float gy_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t dag_buf[32 + 2 * 64 + 56];
    struct uncp_graph_hdr ghdr;
    struct uncp_tensor_desc tdesc[2];
    struct uncp_graph_node gnode;
    struct uncp_graph_exec_args_hdr gargs;
    float scale_val = 2.0f;
    uint32_t scale_bits;
    struct uncp_cmd_result res;
    struct uncp_sqe bad_sqe;
    uint64_t tmp_h = 0ULL;
    uint8_t *tx_buf = NULL;
    uint8_t *rx_buf = NULL;
    size_t pool_total = 0U;
    size_t pool_in_use = 99U;
    uint64_t pool_allocs = 0ULL;
    uint64_t pool_frees = 0ULL;
    uint32_t final_ctxs = 99U;
    uint32_t final_handles = 99U;
    uint64_t final_bytes = 99ULL;
    int caps_ok = 0;
    int op_support_ok = 0;
    int null_guard_ok = 0;
    int fill_copy_ok = 0;
    int graph_ok = 0;
    int fence_ok = 0;
    int neg_ok = 0;
    int nan_err_ok = 0;
    int null_err_ok = 0;
    int drm_sq0_eperm_ok = 0;
    int is_drm = 0;
    int pool_stress_ok = 0;
    int big_chunk_ok = 0;
    int rc_rsvd = 0;
    int rc_bad_h = 0;
    int rc_ovf = 0;
    int rc_zero = 0;
    int rc_nan = 0;
    int rc_null = 0;
    size_t i;
    int exit_code = 1;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s <ipc://path|drm:///dev/accel/accelN|/dev/accel/accelN>\n", argv[0]);
        return 2;
    }
    uri = argv[1];
    is_drm = (strncmp(uri, "drm://", 6) == 0 || strncmp(uri, "/dev/accel/", 11) == 0);

    dev = uncp_open(uri, 16U);
    if (dev == NULL) {
        fprintf(stderr, "C3_FAIL: uncp_open(%s) failed\n", uri);
        return 1;
    }

    if (uncp_identify(dev, &id) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_identify failed\n");
        goto cleanup;
    }
    if (uncp_query_op_caps(dev, UNCP_OP_GEMM, true, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, &gemm_cap) == 0
        && uncp_query_op_caps(dev, UNCP_OP_ROPE, false, 0U, 0U, 0U, 0U, &rope_cap) == 0
        && gemm_cap.magic == UNCP_OP_CAP_MAGIC && gemm_cap.supported == 2U
        && rope_cap.magic == UNCP_OP_CAP_MAGIC && rope_cap.supported == 2U
        && rope_cap.op_feature_flags == 0xFFULL) {
        caps_ok = 1;
    }
    op_support_ok = verify_query_op_support(dev);
    if (dev->ops != NULL && dev->ops->submit_io != NULL) {
        struct uncp_cmd_result null_res;
        int rc_n1;
        int rc_n2;
        memset(&null_res, 0, sizeof(null_res));
        rc_n1 = dev->ops->submit_io(dev->ctx, NULL, NULL, NULL, 0ULL, &null_res);
        if (rc_n1 == -EINVAL && (null_res.sct != 0U || null_res.sc != 0U)) {
            memset(&null_res, 0, sizeof(null_res));
            rc_n2 = dev->ops->submit_io(NULL, NULL, NULL, NULL, 0ULL, &null_res);
            if (rc_n2 == -EINVAL && (null_res.sct != 0U || null_res.sc != 0U)) {
                null_guard_ok = 1;
            }
        }
    }

    if (uncp_create_ctx(dev, &ctx_id) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_create_ctx failed\n");
        goto cleanup;
    }
    if (uncp_mem_alloc(dev, ctx_id, 4096ULL, &ha) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hb) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hy) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hfill) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hcopy) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &gx) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &gy) != 0
        || uncp_mem_alloc(dev, ctx_id, POOL_CHUNK_BYTES, &hpool) != 0
        || uncp_mem_alloc(dev, ctx_id, BIG_XFER_BYTES, &hbig) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_alloc failed\n");
        goto cleanup;
    }

    if (uncp_dma_h2d(dev, ctx_id, ha, 0ULL, a_mat, sizeof(a_mat), &res) != 0
        || uncp_dma_h2d(dev, ctx_id, hb, 0ULL, b_mat, sizeof(b_mat), &res) != 0
        || uncp_dma_h2d(dev, ctx_id, gx, 0ULL, gx_in, sizeof(gx_in), &res) != 0) {
        fprintf(stderr, "C3_FAIL: initial H2D failed\n");
        goto cleanup;
    }

    if (uncp_gemm_f32(dev, ctx_id, hy, ha, hb, 4U, 5U, 6U, 1.0f, UNCP_GEMM_FLAG_TRANS_B, &res) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_gemm_f32 failed\n");
        goto cleanup;
    }
    memset(y_mat, 0, sizeof(y_mat));
    if (uncp_dma_d2h(dev, ctx_id, y_mat, hy, 0ULL, sizeof(y_mat), &res) != 0) {
        fprintf(stderr, "C3_FAIL: GEMM D2H failed\n");
        goto cleanup;
    }

    memset(fill_out, 0, sizeof(fill_out));
    if (uncp_mem_fill(dev, ctx_id, hfill, 0ULL, 4096ULL, 0xCAFEBABEU, &res) == 0
        && uncp_mem_copy_d2d(dev, ctx_id, hcopy, 0ULL, hfill, 0ULL, 4096ULL, &res) == 0
        && uncp_dma_d2h(dev, ctx_id, fill_out, hcopy, 0ULL, sizeof(fill_out), &res) == 0) {
        fill_copy_ok = 1;
        for (i = 0U; i < 1024U; ++i) {
            if (fill_out[i] != 0xCAFEBABEU) {
                fill_copy_ok = 0;
                break;
            }
        }
    }

    memset(&ghdr, 0, sizeof(ghdr));
    ghdr.magic = UNCP_GRAPH_MAGIC;
    ghdr.version = 0x0002U;
    ghdr.num_tensors = 2U;
    ghdr.num_nodes = 1U;
    ghdr.total_bytes = (uint32_t)sizeof(dag_buf);

    memset(tdesc, 0, sizeof(tdesc));
    tdesc[0].tensor_id = 1U;
    tdesc[0].dtype = UNCP_DTYPE_FP32;
    tdesc[0].rank = 2U;
    tdesc[0].role = UNCP_TENSOR_ROLE_INPUT;
    tdesc[0].buf_handle = gx;
    tdesc[0].byte_size = 16ULL;
    tdesc[0].dims[0] = 1U;
    tdesc[0].dims[1] = 4U;
    tdesc[0].strides[0] = 16U;
    tdesc[0].strides[1] = 4U;

    tdesc[1].tensor_id = 2U;
    tdesc[1].dtype = UNCP_DTYPE_FP32;
    tdesc[1].rank = 2U;
    tdesc[1].role = UNCP_TENSOR_ROLE_OUTPUT;
    tdesc[1].buf_handle = gy;
    tdesc[1].byte_size = 16ULL;
    tdesc[1].dims[0] = 1U;
    tdesc[1].dims[1] = 4U;
    tdesc[1].strides[0] = 16U;
    tdesc[1].strides[1] = 4U;

    memcpy(&scale_bits, &scale_val, sizeof(scale_bits));
    memset(&gnode, 0, sizeof(gnode));
    gnode.opcode = UNCP_OP_ELEMWISE;
    gnode.num_inputs = 1U;
    gnode.num_outputs = 1U;
    gnode.inputs[0] = 1U;
    gnode.outputs[0] = 2U;
    gnode.op_params[0] = 4U;
    gnode.op_params[1] = UNCP_ELEM_SCALE;
    gnode.op_params[2] = uncp_pack_2dt(UNCP_DTYPE_FP32, UNCP_DTYPE_FP32);
    gnode.op_params[3] = scale_bits;

    memcpy(dag_buf, &ghdr, sizeof(ghdr));
    memcpy(dag_buf + sizeof(ghdr), tdesc, sizeof(tdesc));
    memcpy(dag_buf + sizeof(ghdr) + sizeof(tdesc), &gnode, sizeof(gnode));

    memset(&gargs, 0, sizeof(gargs));
    gargs.batch_size = 1U;
    gargs.seq_len = 1U;

    if (uncp_graph_compile(dev, ctx_id, dag_buf, sizeof(dag_buf), &gh, &res) == 0
        && uncp_graph_exec(dev, ctx_id, gh, &gargs, sizeof(gargs), &res) == 0
        && uncp_dma_d2h(dev, ctx_id, gy_out, gy, 0ULL, sizeof(gy_out), &res) == 0) {
        graph_ok = 1;
        for (i = 0U; i < 4U; ++i) {
            if (fabsf(gy_out[i] - gx_in[i] * scale_val) > 1e-5f) {
                graph_ok = 0;
            }
        }
    }
    if (gh != 0ULL) {
        (void)uncp_graph_destroy(dev, ctx_id, gh, &res);
        gh = 0ULL;
    }

    if (uncp_fence(dev, ctx_id, 0U, true, 7ULL, &res) == 0
        && uncp_fence(dev, ctx_id, 0U, false, 7ULL, &res) == 0) {
        fence_ok = 1;
    }

    memset(&bad_sqe, 0, sizeof(bad_sqe));
    bad_sqe.opcode = UNCP_OP_NOP;
    bad_sqe.flags = 0x80U;
    rc_rsvd = uncp_submit_raw_sqe(dev, 1U, &bad_sqe, &res);

    memset(&bad_sqe, 0, sizeof(bad_sqe));
    bad_sqe.opcode = UNCP_OP_MEM_FREE;
    bad_sqe.ctx_id = ctx_id;
    bad_sqe.dst_handle = 0xDEADBEEFULL;
    rc_bad_h = uncp_submit_raw_sqe(dev, 1U, &bad_sqe, &res);

    rc_ovf = uncp_dma_h2d(dev, ctx_id, ha, UINT64_MAX - 16ULL, a_mat, 64ULL, &res);
    rc_zero = uncp_mem_alloc(dev, ctx_id, 0ULL, &tmp_h);
    memset(&res, 0, sizeof(res));
    rc_nan = uncp_gemm_f32(dev, ctx_id, hy, ha, hb, 4U, 5U, 6U, NAN, 0U, &res);
    nan_err_ok = (res.sct != 0U || res.sc != 0U);
    memset(&res, 0, sizeof(res));
    rc_null = uncp_dma_h2d(dev, ctx_id, ha, 0ULL, NULL, 16ULL, &res);
    null_err_ok = (res.sct != 0U || res.sc != 0U);

    if (rc_rsvd == -EINVAL && rc_bad_h == -ENOENT
        && (rc_ovf == -EINVAL || rc_ovf == -EFAULT)
        && rc_zero == -EINVAL && rc_nan == -EINVAL && nan_err_ok
        && rc_null == -EINVAL && null_err_ok) {
        neg_ok = 1;
    }

    if (is_drm) {
        struct uncp_sqe admin_sqe;
        struct uncp_cmd_result admin_res;
        int rc_sq0;
        memset(&admin_sqe, 0, sizeof(admin_sqe));
        admin_sqe.opcode = UNCP_OP_ADMIN_IDENTIFY;
        memset(&admin_res, 0, sizeof(admin_res));
        rc_sq0 = uncp_submit_raw_sqe(dev, 0U, &admin_sqe, &admin_res);
        if (rc_sq0 == -EPERM && (admin_res.sct != 0U || admin_res.sc != 0U)) {
            drm_sq0_eperm_ok = 1;
        }
    } else {
        drm_sq0_eperm_ok = 1;
    }

    tx_buf = (uint8_t *)malloc(BIG_XFER_BYTES);
    rx_buf = (uint8_t *)malloc(BIG_XFER_BYTES);
    if (tx_buf == NULL || rx_buf == NULL) {
        fprintf(stderr, "C3_FAIL: malloc failed\n");
        goto cleanup;
    }

    pool_stress_ok = 1;
    for (i = 0U; i < POOL_ITERS; ++i) {
        size_t j;
        uint32_t seed = (uint32_t)(i * 131U + 17U);
        uint32_t *tw = (uint32_t *)tx_buf;
        uint32_t *rw = (uint32_t *)rx_buf;
        for (j = 0U; j < POOL_CHUNK_BYTES / 4U; ++j) {
            tw[j] = (uint32_t)(j * 2654435761U) ^ seed;
        }
        memset(rw, 0, POOL_CHUNK_BYTES);
        if (uncp_dma_h2d(dev, ctx_id, hpool, 0ULL, tx_buf, POOL_CHUNK_BYTES, &res) != 0
            || uncp_dma_d2h(dev, ctx_id, rx_buf, hpool, 0ULL, POOL_CHUNK_BYTES, &res) != 0
            || memcmp(tx_buf, rx_buf, POOL_CHUNK_BYTES) != 0) {
            pool_stress_ok = 0;
            fprintf(stderr, "C3_FAIL: pool stress failed at iter=%zu\n", i);
            break;
        }
    }

    {
        uint32_t *tw = (uint32_t *)tx_buf;
        uint32_t *rw = (uint32_t *)rx_buf;
        for (i = 0U; i < BIG_XFER_BYTES / 4U; ++i) {
            tw[i] = (uint32_t)(i * 1103515245U + 12345U);
        }
        memset(rw, 0, BIG_XFER_BYTES);
        if (uncp_dma_h2d(dev, ctx_id, hbig, 0ULL, tx_buf, BIG_XFER_BYTES, &res) == 0
            && uncp_dma_d2h(dev, ctx_id, rx_buf, hbig, 0ULL, BIG_XFER_BYTES, &res) == 0
            && memcmp(tx_buf, rx_buf, BIG_XFER_BYTES) == 0) {
            big_chunk_ok = 1;
        }
    }

    if (uncp_query_pool_stats(dev, &pool_total, &pool_in_use, &pool_allocs, &pool_frees) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_query_pool_stats failed\n");
        goto cleanup;
    }

    if (uncp_mem_free(dev, ctx_id, hbig) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(hbig) failed\n");
        goto cleanup;
    }
    hbig = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hpool) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(hpool) failed\n");
        goto cleanup;
    }
    hpool = 0ULL;
    if (uncp_mem_free(dev, ctx_id, ha) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(ha) failed\n");
        goto cleanup;
    }
    ha = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hb) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(hb) failed\n");
        goto cleanup;
    }
    hb = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hy) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(hy) failed\n");
        goto cleanup;
    }
    hy = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hfill) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(hfill) failed\n");
        goto cleanup;
    }
    hfill = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hcopy) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(hcopy) failed\n");
        goto cleanup;
    }
    hcopy = 0ULL;
    if (uncp_mem_free(dev, ctx_id, gx) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(gx) failed\n");
        goto cleanup;
    }
    gx = 0ULL;
    if (uncp_mem_free(dev, ctx_id, gy) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_mem_free(gy) failed\n");
        goto cleanup;
    }
    gy = 0ULL;
    if (uncp_destroy_ctx(dev, ctx_id) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_destroy_ctx failed\n");
        goto cleanup;
    }
    ctx_id = 0U;

    if (uncp_query_stats(dev, &final_ctxs, &final_handles, &final_bytes) != 0) {
        fprintf(stderr, "C3_FAIL: uncp_query_stats failed\n");
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    free(tx_buf);
    free(rx_buf);
    if (dev != NULL) {
        if (ctx_id != 0U) {
            if (gh != 0ULL) {
                (void)uncp_graph_destroy(dev, ctx_id, gh, &res);
            }
            (void)uncp_destroy_ctx(dev, ctx_id);
        }
        uncp_close(dev);
    }
    if (exit_code != 0) {
        return exit_code;
    }

    printf("C3_PARITY_JSON={\"spec_version\": %u, \"mem_total_bytes\": %llu, "
           "\"caps_ok\": %d, \"op_support_ok\": %d, \"null_guard_ok\": %d, \"fill_copy_ok\": %d, "
           "\"graph_ok\": %d, \"fence_ok\": %d, \"neg_ok\": %d, \"drm_sq0_eperm_ok\": %d, "
           "\"pool_stress_ok\": %d, \"big_chunk_ok\": %d, "
           "\"pool_total\": %zu, \"pool_in_use\": %zu, \"pool_allocs\": %llu, \"pool_frees\": %llu, "
           "\"final_contexts\": %u, \"final_handles\": %u, \"final_bytes\": %llu, \"gemm_output\": [",
           id.spec_version, (unsigned long long)id.mem_total_bytes,
           caps_ok, op_support_ok, null_guard_ok, fill_copy_ok, graph_ok, fence_ok, neg_ok, drm_sq0_eperm_ok,
           pool_stress_ok, big_chunk_ok,
           pool_total, pool_in_use, (unsigned long long)pool_allocs, (unsigned long long)pool_frees,
           final_ctxs, final_handles, (unsigned long long)final_bytes);
    for (i = 0U; i < 20U; ++i) {
        printf("%.6f%s", y_mat[i], (i + 1U < 20U) ? ", " : "");
    }
    printf("]}\n");
    return 0;
}
