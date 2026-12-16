/**
 * @file libuncp.h
 * @brief Independent C11 host runtime interface for UNCP v0.2 devices.
 */

#ifndef LIBUNCP_H
#define LIBUNCP_H

#include "uncp_abi.h"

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

/** @brief Gracefully shut down controller, unmap DMA aperture, and close connection. */
void uncp_close(struct uncp_device *dev);

/** @brief Query live device resource counts (contexts, handles, allocated bytes). */
void uncp_query_stats(struct uncp_device *dev, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes);

/** @brief Execute OP_ADMIN_IDENTIFY and populate 4096-byte descriptor. */
int uncp_identify(struct uncp_device *dev, struct uncp_identify *out_id);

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

/** @brief Submit raw SQE on Admin (0) or I/O (1) queue for negative-path conformance testing. */
int uncp_submit_raw_sqe(
    struct uncp_device *dev,
    uint16_t sq_id,
    const struct uncp_sqe *sqe,
    struct uncp_cmd_result *out_res
);

#endif
