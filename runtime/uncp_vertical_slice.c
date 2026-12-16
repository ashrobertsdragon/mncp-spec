/**
 * @file uncp_vertical_slice.c
 * @brief Q2 minimal executable vertical slice exercising all 13 end-to-end steps and negative paths.
 */

#include "libuncp.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @brief Execute Q2 vertical slice against uncp-devd and print JSON verification summary. */
int main(int argc, char **argv) {
    const char *sock_path;
    struct uncp_device *dev;
    struct uncp_identify id;
    uint32_t ctx_id = 0U;
    uint64_t ha = 0ULL;
    uint64_t hb = 0ULL;
    uint64_t hy = 0ULL;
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
    struct uncp_cmd_result res;
    struct uncp_cmd_result neg_rsvd;
    struct uncp_cmd_result neg_handle;
    struct uncp_cmd_result neg_ovf;
    struct uncp_sqe bad_sqe;
    uint32_t final_ctxs = 99U;
    uint32_t final_handles = 99U;
    uint64_t final_bytes = 99ULL;
    size_t i;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <unix-socket-path>\n", argv[0]);
        return 2;
    }
    sock_path = argv[1];

    dev = uncp_open_ipc(sock_path, 16U);
    if (dev == NULL) {
        fprintf(stderr, "uncp_open_ipc failed\n");
        return 1;
    }

    if (uncp_identify(dev, &id) != 0) {
        uncp_close(dev);
        return 1;
    }
    if (uncp_create_ctx(dev, &ctx_id) != 0) {
        uncp_close(dev);
        return 1;
    }
    if (uncp_mem_alloc(dev, ctx_id, 4096ULL, &ha) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hb) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hy) != 0) {
        uncp_close(dev);
        return 1;
    }

    if (uncp_dma_h2d(dev, ctx_id, ha, 0ULL, a_mat, sizeof(a_mat), &res) != 0
        || uncp_dma_h2d(dev, ctx_id, hb, 0ULL, b_mat, sizeof(b_mat), &res) != 0) {
        uncp_close(dev);
        return 1;
    }

    if (uncp_gemm_f32(dev, ctx_id, hy, ha, hb, 4U, 5U, 6U, 1.0f, UNCP_GEMM_FLAG_TRANS_B, &res) != 0) {
        uncp_close(dev);
        return 1;
    }

    memset(y_mat, 0, sizeof(y_mat));
    if (uncp_dma_d2h(dev, ctx_id, y_mat, hy, 0ULL, sizeof(y_mat), &res) != 0) {
        uncp_close(dev);
        return 1;
    }

    memset(&bad_sqe, 0, sizeof(bad_sqe));
    bad_sqe.opcode = UNCP_OP_NOP;
    bad_sqe.flags = 0x80U;
    (void)uncp_submit_raw_sqe(dev, 1U, &bad_sqe, &neg_rsvd);

    memset(&bad_sqe, 0, sizeof(bad_sqe));
    bad_sqe.opcode = UNCP_OP_DMA_D2H;
    bad_sqe.ctx_id = ctx_id;
    bad_sqe.src_handle = 0xDEADBEEFULL;
    bad_sqe.dst_handle = 0x20000000ULL;
    bad_sqe.length = 16ULL;
    (void)uncp_submit_raw_sqe(dev, 1U, &bad_sqe, &neg_handle);

    memset(&bad_sqe, 0, sizeof(bad_sqe));
    bad_sqe.opcode = UNCP_OP_DMA_H2D;
    bad_sqe.ctx_id = ctx_id;
    bad_sqe.dst_handle = ha;
    bad_sqe.src_handle = 0x20000000ULL;
    bad_sqe.param_addr = UINT64_MAX - 1024ULL;
    bad_sqe.length = 2048ULL;
    (void)uncp_submit_raw_sqe(dev, 1U, &bad_sqe, &neg_ovf);

    if (uncp_mem_free(dev, ctx_id, ha) != 0
        || uncp_mem_free(dev, ctx_id, hb) != 0
        || uncp_mem_free(dev, ctx_id, hy) != 0
        || uncp_destroy_ctx(dev, ctx_id) != 0) {
        uncp_close(dev);
        return 1;
    }

    uncp_query_stats(dev, &final_ctxs, &final_handles, &final_bytes);
    uncp_close(dev);

    printf("{\"spec_version\": %u, \"mem_type\": %u, \"mem_channels\": %u, ",
           id.spec_version, id.mem_type, id.mem_channels);
    printf("\"neg_rsvd_sct\": %u, \"neg_rsvd_sc\": %u, ", neg_rsvd.sct, neg_rsvd.sc);
    printf("\"neg_handle_sct\": %u, \"neg_handle_sc\": %u, ", neg_handle.sct, neg_handle.sc);
    printf("\"neg_ovf_sct\": %u, \"neg_ovf_sc\": %u, ", neg_ovf.sct, neg_ovf.sc);
    printf("\"final_contexts\": %u, \"final_handles\": %u, \"final_bytes\": %llu, ",
           final_ctxs, final_handles, (unsigned long long)final_bytes);
    printf("\"gemm_output\": [");
    for (i = 0U; i < 20U; ++i) {
        printf("%.6f%s", y_mat[i], (i + 1U < 20U) ? ", " : "");
    }
    printf("]}\n");
    return 0;
}
