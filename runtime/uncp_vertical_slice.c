// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_vertical_slice.c
 * @brief Q2+ extended executable vertical slice exercising admin caps, GEMM, graph, fence, and negative paths.
 */

#include "libuncp.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @brief Execute extended vertical slice against uncp-devd and print JSON verification summary. */
int main(int argc, char **argv) {
    const char *sock_path;
    struct uncp_device *dev = NULL;
    struct uncp_identify id;
    struct uncp_op_cap_desc gemm_caps;
    uint32_t ctx_id = 0U;
    uint64_t ha = 0ULL;
    uint64_t hb = 0ULL;
    uint64_t hy = 0ULL;
    uint64_t gx = 0ULL;
    uint64_t gy = 0ULL;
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
    const float gx_in[4] = {1.0f, -2.0f, 3.5f, 4.0f};
    float gy_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t dag_buf[32 + 2 * 64 + 56];
    struct uncp_graph_hdr ghdr;
    struct uncp_tensor_desc tdesc[2];
    struct uncp_graph_node gnode;
    struct uncp_graph_exec_args_hdr gargs;
    float scale_val = 2.0f;
    uint32_t scale_bits;
    uint8_t log_page[64];
    uint32_t applied_mw = 0U;
    bool abort_not_found = false;
    int op_caps_ok = 0;
    int graph_ok = 0;
    int fence_ok = 0;
    int log_page_ok = 0;
    int abort_ok = 0;
    int libuncp_neg_ok = 0;
    uint64_t tmp_h = 0ULL;
    struct uncp_cmd_result res;
    struct uncp_cmd_result neg_rsvd;
    struct uncp_cmd_result neg_handle;
    struct uncp_cmd_result neg_ovf;
    struct uncp_sqe bad_sqe;
    uint32_t final_ctxs = 99U;
    uint32_t final_handles = 99U;
    uint64_t final_bytes = 99ULL;
    size_t i;
    int exit_code = 1;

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
        goto cleanup;
    }
    if (uncp_query_op_caps(dev, UNCP_OP_GEMM, true, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, &gemm_caps) == 0
        && gemm_caps.magic == UNCP_OP_CAP_MAGIC && gemm_caps.supported == 2U) {
        op_caps_ok = 1;
    }
    if (uncp_set_power_limit(dev, 250000U, &applied_mw) != 0) {
        goto cleanup;
    }
    if (uncp_get_log_page(dev, UNCP_LOG_PAGE_THERMAL_PWR, log_page, sizeof(log_page)) == 0) {
        uint32_t read_cap = 0U;
        memcpy(&read_cap, &log_page[8], sizeof(read_cap));
        log_page_ok = (read_cap == applied_mw) ? 1 : 0;
    }
    if (uncp_abort(dev, 1U, 0xFFFFU, &abort_not_found) == 0 && abort_not_found) {
        abort_ok = 1;
    }

    struct uncp_device *bad_dev = uncp_open_ipc(sock_path, 5000U);
    memset(&bad_sqe, 0, sizeof(bad_sqe));
    if (bad_dev != NULL) {
        uncp_close(bad_dev);
    } else if (uncp_submit_raw_sqe(dev, 2U, &bad_sqe, &res) == -EINVAL
               && uncp_mem_alloc(dev, ctx_id, 0ULL, &tmp_h) == -EINVAL
               && uncp_dma_h2d(dev, ctx_id, ha, 0ULL, NULL, 16ULL, &res) == -EINVAL
               && uncp_gemm_f32(dev, ctx_id, hy, ha, hb, 0U, 5U, 6U, 1.0f, 0U, &res) == -EINVAL
               && uncp_gemm_f32(dev, ctx_id, hy, ha, hb, 4U, 5U, 6U, NAN, 0U, &res) == -EINVAL) {
        libuncp_neg_ok = 1;
    }

    if (uncp_create_ctx(dev, &ctx_id) != 0) {
        goto cleanup;
    }
    if (uncp_mem_alloc(dev, ctx_id, 4096ULL, &ha) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hb) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &hy) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &gx) != 0
        || uncp_mem_alloc(dev, ctx_id, 4096ULL, &gy) != 0) {
        goto cleanup;
    }

    if (uncp_dma_h2d(dev, ctx_id, ha, 0ULL, a_mat, sizeof(a_mat), &res) != 0
        || uncp_dma_h2d(dev, ctx_id, hb, 0ULL, b_mat, sizeof(b_mat), &res) != 0
        || uncp_dma_h2d(dev, ctx_id, gx, 0ULL, gx_in, sizeof(gx_in), &res) != 0) {
        goto cleanup;
    }

    if (uncp_gemm_f32(dev, ctx_id, hy, ha, hb, 4U, 5U, 6U, 1.0f, UNCP_GEMM_FLAG_TRANS_B, &res) != 0) {
        goto cleanup;
    }

    memset(y_mat, 0, sizeof(y_mat));
    if (uncp_dma_d2h(dev, ctx_id, y_mat, hy, 0ULL, sizeof(y_mat), &res) != 0) {
        goto cleanup;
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

    if (uncp_mem_free(dev, ctx_id, ha) != 0) {
        goto cleanup;
    }
    ha = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hb) != 0) {
        goto cleanup;
    }
    hb = 0ULL;
    if (uncp_mem_free(dev, ctx_id, hy) != 0) {
        goto cleanup;
    }
    hy = 0ULL;
    if (uncp_mem_free(dev, ctx_id, gx) != 0) {
        goto cleanup;
    }
    gx = 0ULL;
    if (uncp_mem_free(dev, ctx_id, gy) != 0) {
        goto cleanup;
    }
    gy = 0ULL;
    if (uncp_destroy_ctx(dev, ctx_id) != 0) {
        goto cleanup;
    }
    ctx_id = 0U;

    if (uncp_query_stats(dev, &final_ctxs, &final_handles, &final_bytes) != 0) {
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    if (dev != NULL) {
        if (gh != 0ULL && ctx_id != 0U) {
            (void)uncp_graph_destroy(dev, ctx_id, gh, &res);
        }
        if (ha != 0ULL && ctx_id != 0U) {
            (void)uncp_mem_free(dev, ctx_id, ha);
        }
        if (hb != 0ULL && ctx_id != 0U) {
            (void)uncp_mem_free(dev, ctx_id, hb);
        }
        if (hy != 0ULL && ctx_id != 0U) {
            (void)uncp_mem_free(dev, ctx_id, hy);
        }
        if (gx != 0ULL && ctx_id != 0U) {
            (void)uncp_mem_free(dev, ctx_id, gx);
        }
        if (gy != 0ULL && ctx_id != 0U) {
            (void)uncp_mem_free(dev, ctx_id, gy);
        }
        if (ctx_id != 0U) {
            (void)uncp_destroy_ctx(dev, ctx_id);
        }
        uncp_close(dev);
    }

    if (exit_code != 0) {
        return exit_code;
    }

    printf("{\"spec_version\": %u, \"mem_type\": %u, \"mem_channels\": %u, ",
           id.spec_version, id.mem_type, id.mem_channels);
    printf("\"op_caps_ok\": %d, \"graph_ok\": %d, \"fence_ok\": %d, ",
           op_caps_ok, graph_ok, fence_ok);
    printf("\"power_cap_mw\": %u, \"log_page_ok\": %d, \"abort_ok\": %d, \"libuncp_neg_ok\": %d, ",
           applied_mw, log_page_ok, abort_ok, libuncp_neg_ok);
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
