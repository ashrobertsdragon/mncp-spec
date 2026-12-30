// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file libuncp.h
 * @brief Transport-independent C11 host runtime interface for UNCP v0.3 devices.
 */

#ifndef LIBUNCP_H
#define LIBUNCP_H

#include "uncp_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct uncp_device;

/** @brief Host-side status returned by UNCP command execution. */
struct uncp_cmd_result {
    uint64_t value;
    uint8_t  sct;
    uint8_t  sc;
    uint8_t  dnr;
};

/** @brief Connect to a UNCP device over PCIe-IPC socket, verify VSEC, and initialize queues. */
struct uncp_device *uncp_open_ipc(const char *socket_path, uint32_t io_depth);

/** @brief Open a UNCP device backed by the Linux DRM Compute Accel driver (/dev/accel/accelN). */
struct uncp_device *uncp_open_drm(const char *dev_path);

/** @brief Open a UNCP device via URI (ipc://, drm://, /dev/accel/..., or bare socket path). */
struct uncp_device *uncp_open(const char *uri, uint32_t io_depth);

/** @brief Gracefully shut down queues/transport, release staging pool, and free handle. */
void uncp_close(struct uncp_device *dev);

/** @brief Query live device resource counts (contexts, handles, allocated bytes). */
int uncp_query_stats(struct uncp_device *dev, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes);

/** @brief Query host DMA staging pool metrics (total, in-use, allocations, frees). */
int uncp_query_pool_stats(
    struct uncp_device *dev,
    size_t *out_total_bytes,
    size_t *out_in_use_bytes,
    uint64_t *out_allocs,
    uint64_t *out_frees
);

/** @brief Execute OP_ADMIN_IDENTIFY and populate 4096-byte descriptor. */
int uncp_identify(struct uncp_device *dev, struct uncp_identify *out_id);

/** @brief Query compact operator support bitmask (OP_ADMIN_QUERY_OP_SUPPORT 0x0C). */
int uncp_query_op_support(
    struct uncp_device *dev,
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t op_flags,
    uint64_t *out_mask
);

/** @brief Query extensible 256-byte operator capability descriptor (OP_ADMIN_QUERY_OP_CAPS 0x0D). */
int uncp_query_op_caps(
    struct uncp_device *dev,
    uint8_t opcode,
    bool filter_dtypes,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    struct uncp_op_cap_desc *out_desc
);

/** @brief Set device power limit in milliwatts (OP_ADMIN_SET_POWER_LIMIT 0x09). */
int uncp_set_power_limit(struct uncp_device *dev, uint32_t target_mw, uint32_t *out_applied_mw);

/** @brief Read device log page into host buffer (OP_ADMIN_GET_LOG_PAGE 0x0A). */
int uncp_get_log_page(struct uncp_device *dev, uint32_t page_id, void *host_dst, uint64_t len);

/** @brief Abort an outstanding command on target_sqid matching target_cid (OP_ADMIN_ABORT 0x0B). */
int uncp_abort(struct uncp_device *dev, uint16_t target_sqid, uint16_t target_cid, bool *out_not_found);

/** @brief Create an isolated execution context. */
int uncp_create_ctx(struct uncp_device *dev, uint32_t *out_ctx_id);

/** @brief Destroy an execution context and reclaim all its resources. */
int uncp_destroy_ctx(struct uncp_device *dev, uint32_t ctx_id);

/** @brief Allocate device-resident memory buffer scoped to ctx_id. */
int uncp_mem_alloc(struct uncp_device *dev, uint32_t ctx_id, uint64_t size, uint64_t *out_handle);

/** @brief Free a device-resident memory buffer. */
int uncp_mem_free(struct uncp_device *dev, uint32_t ctx_id, uint64_t handle);

/** @brief Transfer host buffer to device buffer via OP_DMA_H2D. */
int uncp_dma_h2d(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t dst_offset,
    const void *host_src,
    uint64_t len,
    struct uncp_cmd_result *out_res
);

/** @brief Transfer device buffer to host buffer via OP_DMA_D2H. */
int uncp_dma_d2h(
    struct uncp_device *dev,
    uint32_t ctx_id,
    void *host_dst,
    uint64_t src_handle,
    uint64_t src_offset,
    uint64_t len,
    struct uncp_cmd_result *out_res
);

/** @brief Copy device-to-device memory range via OP_MEM_COPY_D2D (0x14). */
int uncp_mem_copy_d2d(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t dst_offset,
    uint64_t src_handle,
    uint64_t src_offset,
    uint64_t len,
    struct uncp_cmd_result *out_res
);

/** @brief Fill device memory range with 32-bit pattern via OP_MEM_FILL (0x15). */
int uncp_mem_fill(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t dst_handle,
    uint64_t offset,
    uint64_t len,
    uint32_t pattern,
    struct uncp_cmd_result *out_res
);

/** @brief Submit standalone FP32 OP_GEMM (Y = alpha * op(A) @ op(B)). */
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
);

/** @brief Compile serialized DAG into a device-side graph handle (OP_GRAPH_COMPILE 0x30). */
int uncp_graph_compile(
    struct uncp_device *dev,
    uint32_t ctx_id,
    const void *dag_buf,
    uint64_t dag_len,
    uint64_t *out_graph_handle,
    struct uncp_cmd_result *out_res
);

/** @brief Execute a compiled graph handle with runtime argument buffer (OP_GRAPH_EXEC 0x31). */
int uncp_graph_exec(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t graph_handle,
    const void *args_buf,
    uint64_t args_len,
    struct uncp_cmd_result *out_res
);

/** @brief Destroy a compiled graph handle (OP_GRAPH_DESTROY 0x32). */
int uncp_graph_destroy(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t graph_handle,
    struct uncp_cmd_result *out_res
);

/** @brief Signal or wait on a per-context timeline fence (OP_FENCE 0x33). */
int uncp_fence(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint16_t fence_id,
    bool is_signal,
    uint64_t val,
    struct uncp_cmd_result *out_res
);

/** @brief Submit raw SQE on Admin (0) or I/O (1) queue for negative-path conformance testing. */
int uncp_submit_raw_sqe(
    struct uncp_device *dev,
    uint16_t sq_id,
    const struct uncp_sqe *sqe,
    struct uncp_cmd_result *out_res
);

/** @brief Compute precomputed linear YaRN attn_factor = 0.1 * mscale_hf * ln(factor) + 1.0. */
float uncp_yarn_attn_factor(float factor, float mscale_hf);

/** @brief Initialize linear RoPE scaling parameters. */
void uncp_rope_scale_init_linear(struct uncp_rope_scale_params *out, float factor, float attn_factor);

/** @brief Initialize NTK RoPE scaling parameters. */
void uncp_rope_scale_init_ntk(struct uncp_rope_scale_params *out, float factor, float attn_factor);

/** @brief Initialize Llama-3 RoPE scaling parameters. */
void uncp_rope_scale_init_llama3(
    struct uncp_rope_scale_params *out,
    float factor,
    float low_freq_factor,
    float high_freq_factor,
    uint32_t orig_ctx_len,
    float attn_factor
);

/** @brief Initialize YaRN RoPE scaling parameters. */
void uncp_rope_scale_init_yarn(
    struct uncp_rope_scale_params *out,
    float factor,
    float beta_slow,
    float beta_fast,
    uint32_t orig_ctx_len,
    float attn_factor
);

/** @brief Initialize explicit per-frequency-factor RoPE scaling parameters. */
void uncp_rope_scale_init_freq_factors(struct uncp_rope_scale_params *out, float attn_factor);

#endif
