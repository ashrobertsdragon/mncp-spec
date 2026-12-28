// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_drm.h
 * @brief Userspace/kernel UAPI definitions for the UNCP v0.3 DRM Compute Accel driver.
 */

#ifndef UNCP_DRM_UAPI_H
#define UNCP_DRM_UAPI_H

#ifdef __KERNEL__
#include <drm/drm.h>
#include <linux/types.h>
#else
#include <linux/ioctl.h>
#include <linux/types.h>
#ifndef DRM_IOCTL_BASE
#define DRM_IOCTL_BASE 'd'
#define DRM_COMMAND_BASE 0x40
#define DRM_IOWR(nr, type) _IOWR(DRM_IOCTL_BASE, nr, type)
#endif
#endif

#define UNCP_DRM_MAX_BO_SIZE      (256ULL * 1024ULL * 1024ULL)
#define UNCP_DRM_MAX_SGL_DESCS    1024U
#define UNCP_DRM_DEFAULT_TIMEOUT  10000U
#define UNCP_DRM_MAX_TIMEOUT      60000U

#define UNCP_SUBMIT_FLAG_SYNC     0U
#define UNCP_SUBMIT_FLAG_MASK     0U

/** @brief Device metadata and live driver accounting snapshot (DRM_UNCP_GET_INFO). */
struct drm_uncp_get_info {
    __u32 spec_version;
    __u32 dev_gen;
    __u32 transport_caps;
    __u32 active_contexts;
    __u32 active_dma_mappings;
    __u32 max_sgl_descs;
    __u64 sgl_chunks_submitted;
    __u64 irq_count;
    __u64 identify_ptr;
};

/** @brief Create a GEM shmem buffer object (DRM_UNCP_BO_CREATE). */
struct drm_uncp_bo_create {
    __u64 size;
    __u32 flags;
    __u32 handle;
    __u64 aligned_size;
};

/** @brief Query mmap offset for a GEM shmem buffer object (DRM_UNCP_BO_MMAP_OFFSET). */
struct drm_uncp_bo_mmap_offset {
    __u32 handle;
    __u32 pad;
    __u64 offset;
};

/** @brief Create a per-FD UNCP execution context (DRM_UNCP_CTX_CREATE). */
struct drm_uncp_ctx_create {
    __u32 flags;
    __u32 ctx_id;
};

/** @brief Destroy a per-FD UNCP execution context (DRM_UNCP_CTX_DESTROY). */
struct drm_uncp_ctx_destroy {
    __u32 ctx_id;
    __u32 pad;
};

/** @brief Submit a validated UNCP I/O SQE with optional GEM BO DMA and drm_syncobj out-fence. */
struct drm_uncp_submit {
    __u8  sqe[64];
    __u32 bo_handle;
    __u32 out_syncobj;
    __u64 bo_offset;
    __u32 timeout_ms;
    __u32 flags;
    __u64 out_result;
    __u64 out_seq;
    __u8  out_sct;
    __u8  out_sc;
    __u8  out_dnr;
    __u8  pad;
    __u32 chunks_used;
};

/** @brief Wait for completion of a previously submitted sequence number (DRM_UNCP_WAIT). */
struct drm_uncp_wait {
    __u64 seq;
    __u32 timeout_ms;
    __u32 flags;
    __u32 status;
    __u32 pad;
};

/** @brief Query 256-byte operator capability descriptor via Admin 0x0D (DRM_UNCP_QUERY_OP_CAPS). */
struct drm_uncp_query_op_caps {
    __u8  opcode;
    __u8  filter_dtypes;
    __u8  src_dt;
    __u8  dst_dt;
    __u8  wt_dt;
    __u8  acc_dt;
    __u8  pad[2];
    __u8  desc[256];
};

/** @brief Query compact operator support bitmask via Admin 0x0C (DRM_UNCP_QUERY_OP_SUPPORT). */
struct drm_uncp_query_op_support {
    __u8  opcode;
    __u8  src_dt;
    __u8  dst_dt;
    __u8  wt_dt;
    __u8  acc_dt;
    __u8  pad[3];
    __u32 op_flags;
    __u32 reserved;
    __u64 out_mask;
};

#define DRM_UNCP_GET_INFO         0x00
#define DRM_UNCP_BO_CREATE        0x01
#define DRM_UNCP_BO_MMAP_OFFSET   0x02
#define DRM_UNCP_CTX_CREATE       0x03
#define DRM_UNCP_CTX_DESTROY      0x04
#define DRM_UNCP_SUBMIT           0x05
#define DRM_UNCP_WAIT             0x06
#define DRM_UNCP_QUERY_OP_CAPS    0x07
#define DRM_UNCP_QUERY_OP_SUPPORT 0x08

#define DRM_IOCTL_UNCP_GET_INFO \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_GET_INFO, struct drm_uncp_get_info)
#define DRM_IOCTL_UNCP_BO_CREATE \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_BO_CREATE, struct drm_uncp_bo_create)
#define DRM_IOCTL_UNCP_BO_MMAP_OFFSET \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_BO_MMAP_OFFSET, struct drm_uncp_bo_mmap_offset)
#define DRM_IOCTL_UNCP_CTX_CREATE \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_CTX_CREATE, struct drm_uncp_ctx_create)
#define DRM_IOCTL_UNCP_CTX_DESTROY \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_CTX_DESTROY, struct drm_uncp_ctx_destroy)
#define DRM_IOCTL_UNCP_SUBMIT \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_SUBMIT, struct drm_uncp_submit)
#define DRM_IOCTL_UNCP_WAIT \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_WAIT, struct drm_uncp_wait)
#define DRM_IOCTL_UNCP_QUERY_OP_CAPS \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_QUERY_OP_CAPS, struct drm_uncp_query_op_caps)
#define DRM_IOCTL_UNCP_QUERY_OP_SUPPORT \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_UNCP_QUERY_OP_SUPPORT, struct drm_uncp_query_op_support)

#endif
