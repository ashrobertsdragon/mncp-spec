// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file libuncp.c
 * @brief Transport-independent C11 UNCP v0.3 host runtime facade.
 */

#include "uncp_transport.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct uncp_device *uncp_open_ipc(const char *socket_path, uint32_t io_depth) {
    return uncp_transport_ipc_open(socket_path, io_depth);
}

struct uncp_device *uncp_open_drm(const char *dev_path) {
    return uncp_transport_drm_open(dev_path);
}

struct uncp_device *uncp_open(const char *uri, uint32_t io_depth) {
    if (uri == NULL || uri[0] == '\0') {
        return NULL;
    }
    if (strncmp(uri, "ipc://", 6U) == 0) {
        return uncp_transport_ipc_open(uri + 6U, io_depth);
    }
    if (strncmp(uri, "drm://", 6U) == 0) {
        return uncp_transport_drm_open(uri + 6U);
    }
    if (strncmp(uri, "/dev/accel/", 11U) == 0) {
        return uncp_transport_drm_open(uri);
    }
    return uncp_transport_ipc_open(uri, io_depth);
}

void uncp_close(struct uncp_device *dev) {
    if (dev == NULL) {
        return;
    }
    if (dev->ops != NULL && dev->ops->close != NULL) {
        dev->ops->close(dev->ctx);
    }
    free(dev);
}

int uncp_query_stats(struct uncp_device *dev, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes) {
    if (dev == NULL || dev->ops == NULL || dev->ops->query_stats == NULL) {
        return -EINVAL;
    }
    return dev->ops->query_stats(dev->ctx, ctxs, handles, bytes);
}

int uncp_query_pool_stats(
    struct uncp_device *dev,
    size_t *out_total_bytes,
    size_t *out_in_use_bytes,
    uint64_t *out_allocs,
    uint64_t *out_frees
) {
    if (dev == NULL || dev->ops == NULL || dev->ops->query_pool_stats == NULL) {
        return -EINVAL;
    }
    return dev->ops->query_pool_stats(dev->ctx, out_total_bytes, out_in_use_bytes, out_allocs, out_frees);
}

int uncp_identify(struct uncp_device *dev, struct uncp_identify *out_id) {
    if (dev == NULL || out_id == NULL || dev->ops == NULL || dev->ops->identify == NULL) {
        return -EINVAL;
    }
    return dev->ops->identify(dev->ctx, out_id);
}

int uncp_query_op_support(
    struct uncp_device *dev,
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t op_flags,
    uint64_t *out_mask
) {
    if (dev == NULL || out_mask == NULL || dev->ops == NULL || dev->ops->query_op_support == NULL) {
        return -EINVAL;
    }
    return dev->ops->query_op_support(dev->ctx, opcode, src_dt, dst_dt, wt_dt, acc_dt, op_flags, out_mask);
}

int uncp_query_op_caps(
    struct uncp_device *dev,
    uint8_t opcode,
    bool filter_dtypes,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    struct uncp_op_cap_desc *out_desc
) {
    if (dev == NULL || out_desc == NULL || dev->ops == NULL || dev->ops->query_op_caps == NULL) {
        return -EINVAL;
    }
    return dev->ops->query_op_caps(dev->ctx, opcode, filter_dtypes, src_dt, dst_dt, wt_dt, acc_dt, out_desc);
}

int uncp_set_power_limit(struct uncp_device *dev, uint32_t target_mw, uint32_t *out_applied_mw) {
    if (dev == NULL || dev->ops == NULL || dev->ops->set_power_limit == NULL) {
        return -EINVAL;
    }
    return dev->ops->set_power_limit(dev->ctx, target_mw, out_applied_mw);
}

int uncp_get_log_page(struct uncp_device *dev, uint32_t page_id, void *host_dst, uint64_t len) {
    if (dev == NULL || host_dst == NULL || len == 0ULL || dev->ops == NULL || dev->ops->get_log_page == NULL) {
        return -EINVAL;
    }
    return dev->ops->get_log_page(dev->ctx, page_id, host_dst, len);
}

int uncp_abort(struct uncp_device *dev, uint16_t target_sqid, uint16_t target_cid, bool *out_not_found) {
    if (dev == NULL || dev->ops == NULL || dev->ops->abort == NULL) {
        return -EINVAL;
    }
    return dev->ops->abort(dev->ctx, target_sqid, target_cid, out_not_found);
}

int uncp_create_ctx(struct uncp_device *dev, uint32_t *out_ctx_id) {
    if (dev == NULL || out_ctx_id == NULL || dev->ops == NULL || dev->ops->create_ctx == NULL) {
        return -EINVAL;
    }
    return dev->ops->create_ctx(dev->ctx, out_ctx_id);
}

int uncp_destroy_ctx(struct uncp_device *dev, uint32_t ctx_id) {
    if (dev == NULL || dev->ops == NULL || dev->ops->destroy_ctx == NULL) {
        return -EINVAL;
    }
    return dev->ops->destroy_ctx(dev->ctx, ctx_id);
}

int uncp_mem_alloc(struct uncp_device *dev, uint32_t ctx_id, uint64_t size, uint64_t *out_handle) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (dev == NULL || out_handle == NULL || size == 0ULL || size > (uint64_t)SIZE_MAX
        || dev->ops == NULL || dev->ops->submit_io == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.ctx_id = ctx_id;
    sqe.length = size;
    rc = dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, &res);
    if (rc == 0) {
        *out_handle = res.value;
    }
    return rc;
}

int uncp_mem_free(struct uncp_device *dev, uint32_t ctx_id, uint64_t handle) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    if (dev == NULL || dev->ops == NULL || dev->ops->submit_io == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_FREE;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = handle;
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, &res);
}

int uncp_dma_h2d(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t dst_offset,
    const void *host_src,
    uint64_t len,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || len > (uint64_t)SIZE_MAX || (len > 0ULL && host_src == NULL)
        || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = dst_handle;
    sqe.param_addr = dst_offset;
    sqe.length = len;
    return dev->ops->submit_io(dev->ctx, &sqe, host_src, NULL, len, out_res);
}

int uncp_dma_d2h(
    struct uncp_device *dev,
    uint32_t ctx_id,
    void *host_dst,
    uint64_t src_handle,
    uint64_t src_offset,
    uint64_t len,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || len > (uint64_t)SIZE_MAX || (len > 0ULL && host_dst == NULL)
        || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_D2H;
    sqe.ctx_id = ctx_id;
    sqe.src_handle = src_handle;
    sqe.param_addr = src_offset;
    sqe.length = len;
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, host_dst, len, out_res);
}

int uncp_mem_copy_d2d(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t dst_offset,
    uint64_t src_handle,
    uint64_t src_offset,
    uint64_t len,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_COPY_D2D;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = dst_handle;
    sqe.src_handle = src_handle;
    sqe.length = len;
    sqe.cdw10 = (uint32_t)(dst_offset & 0xFFFFFFFFULL);
    sqe.cdw11 = (uint32_t)(dst_offset >> 32U);
    sqe.cdw12 = (uint32_t)(src_offset & 0xFFFFFFFFULL);
    sqe.cdw13 = (uint32_t)(src_offset >> 32U);
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, out_res);
}

int uncp_mem_fill(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t offset,
    uint64_t len,
    uint32_t pattern,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_FILL;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = dst_handle;
    sqe.param_addr = offset;
    sqe.length = len;
    sqe.cdw10 = pattern;
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, out_res);
}

int uncp_gemm_f32(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t a_handle,
    uint64_t b_handle,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    float alpha,
    uint32_t flags,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;
    uint32_t alpha_bits;

    if (dev == NULL || m == 0U || n == 0U || k == 0U
        || !isfinite(alpha) || (flags & UNCP_GEMM_FLAG_RSVD_MASK) != 0U
        || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GEMM;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = dst_handle;
    sqe.src_handle = a_handle;
    sqe.param_addr = b_handle;
    sqe.cdw10 = m;
    sqe.cdw11 = n;
    sqe.cdw12 = k;
    sqe.cdw13 = uncp_pack_gemm_dtypes(UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32);
    sqe.cdw14 = alpha_bits;
    sqe.cdw15 = flags;
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, out_res);
}

int uncp_graph_compile(
    struct uncp_device *dev,
    uint32_t ctx_id,
    const void *dag_buf,
    uint64_t dag_len,
    uint64_t *out_graph_handle,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result local_res;
    struct uncp_cmd_result *rp = out_res != NULL ? out_res : &local_res;
    int rc;

    if (dev == NULL || dag_buf == NULL || out_graph_handle == NULL
        || dag_len == 0ULL || dag_len > (uint64_t)SIZE_MAX
        || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GRAPH_COMPILE;
    sqe.ctx_id = ctx_id;
    sqe.length = dag_len;
    rc = dev->ops->submit_io(dev->ctx, &sqe, dag_buf, NULL, dag_len, rp);
    if (rc == 0) {
        *out_graph_handle = rp->value;
    }
    return rc;
}

int uncp_graph_exec(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t graph_handle,
    const void *args_buf,
    uint64_t args_len,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || args_buf == NULL || args_len == 0ULL || args_len > (uint64_t)SIZE_MAX
        || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GRAPH_EXEC;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = graph_handle;
    sqe.length = args_len;
    return dev->ops->submit_io(dev->ctx, &sqe, args_buf, NULL, args_len, out_res);
}

int uncp_graph_destroy(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t graph_handle,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GRAPH_DESTROY;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = graph_handle;
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, out_res);
}

int uncp_fence(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint16_t fence_id,
    bool is_signal,
    uint64_t val,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL || dev->ops == NULL || dev->ops->submit_io == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_FENCE;
    sqe.ctx_id = ctx_id;
    sqe.cdw10 = uncp_pack_fence_cdw10(fence_id, is_signal ? 1U : 0U);
    sqe.cdw11 = (uint32_t)(val & 0xFFFFFFFFULL);
    sqe.cdw12 = (uint32_t)(val >> 32U);
    return dev->ops->submit_io(dev->ctx, &sqe, NULL, NULL, 0ULL, out_res);
}

int uncp_submit_raw_sqe(
    struct uncp_device *dev,
    uint16_t sq_id,
    const struct uncp_sqe *sqe,
    struct uncp_cmd_result *out_res
) {
    if (dev == NULL || sqe == NULL || dev->ops == NULL || dev->ops->submit_raw_sqe == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    return dev->ops->submit_raw_sqe(dev->ctx, sq_id, sqe, out_res);
}

float uncp_yarn_attn_factor(float factor, float mscale_hf) {
    if (factor <= 1.0f) {
        return 1.0f;
    }
    return (float)(0.1 * (double)mscale_hf * log((double)factor) + 1.0);
}

void uncp_rope_scale_init_linear(struct uncp_rope_scale_params *out, float factor, float attn_factor) {
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->magic = UNCP_ROPE_SCALE_MAGIC;
    out->scaling_type = UNCP_ROPE_SCALE_LINEAR;
    out->factor = factor;
    out->attn_factor = attn_factor;
}

void uncp_rope_scale_init_ntk(struct uncp_rope_scale_params *out, float factor, float attn_factor) {
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->magic = UNCP_ROPE_SCALE_MAGIC;
    out->scaling_type = UNCP_ROPE_SCALE_NTK;
    out->factor = factor;
    out->attn_factor = attn_factor;
}

void uncp_rope_scale_init_llama3(
    struct uncp_rope_scale_params *out,
    float factor,
    float low_freq_factor,
    float high_freq_factor,
    uint32_t orig_ctx_len,
    float attn_factor
) {
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->magic = UNCP_ROPE_SCALE_MAGIC;
    out->scaling_type = UNCP_ROPE_SCALE_LLAMA3;
    out->factor = factor;
    out->low_freq_factor = low_freq_factor;
    out->high_freq_factor = high_freq_factor;
    out->orig_ctx_len = orig_ctx_len;
    out->attn_factor = attn_factor;
}

void uncp_rope_scale_init_yarn(
    struct uncp_rope_scale_params *out,
    float factor,
    float beta_slow,
    float beta_fast,
    uint32_t orig_ctx_len,
    float attn_factor
) {
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->magic = UNCP_ROPE_SCALE_MAGIC;
    out->scaling_type = UNCP_ROPE_SCALE_YARN;
    out->factor = factor;
    out->low_freq_factor = beta_slow;
    out->high_freq_factor = beta_fast;
    out->orig_ctx_len = orig_ctx_len;
    out->attn_factor = attn_factor;
}

void uncp_rope_scale_init_freq_factors(struct uncp_rope_scale_params *out, float attn_factor) {
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->magic = UNCP_ROPE_SCALE_MAGIC;
    out->scaling_type = UNCP_ROPE_SCALE_FREQ_FACTORS;
    out->attn_factor = attn_factor;
}
