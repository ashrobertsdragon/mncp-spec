// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_transport.h
 * @brief Internal transport vtable and coalescing DMA staging pool shared by IPC and DRM backends.
 */

#ifndef UNCP_TRANSPORT_H
#define UNCP_TRANSPORT_H

#include "libuncp.h"

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define UNCP_STAGING_POOL_BYTES     (4ULL * 1024ULL * 1024ULL)
#define UNCP_STAGING_POOL_MIN_BYTES (256ULL * 1024ULL)
#define UNCP_STAGING_POOL_MAX_BYTES (64ULL * 1024ULL * 1024ULL)
#define UNCP_STAGING_MAX_CHUNK      (1024ULL * 1024ULL)
#define UNCP_STAGING_ALIGN          4096U

/** @brief Sorted contiguous free span for the zero-alloc-on-free DMA staging pool. */
struct uncp_pool_span {
    size_t offset;
    size_t size;
};

/** @brief Thread-safe page-aligned coalescing DMA staging pool. */
struct uncp_dma_pool {
    pthread_mutex_t        lock;
    bool                   lock_init;
    size_t                 base_off;
    size_t                 total_bytes;
    size_t                 in_use_bytes;
    uint64_t               alloc_count;
    uint64_t               free_count;
    struct uncp_pool_span *spans;
    size_t                 span_count;
    size_t                 max_spans;
};

/**
 * @brief Internal transport operations vtable implemented by IPC and DRM backends.
 *
 * Facade-boundary precondition contract (private to runtime/libuncp.c and
 * runtime/uncp_transport_{ipc,drm}.c; never exported in include/ or libuncp.h):
 * - Device handle invariant: every handle returned by uncp_transport_ipc_open()
 *   or uncp_transport_drm_open() carries non-NULL ops with all 13 hooks
 *   populated and non-NULL initialized ctx until uncp_close().
 * - Caller preconditions enforced by runtime/libuncp.c before dispatching:
 *   dev != NULL, dev->ops != NULL, dev->ops->fn != NULL, and all mandatory
 *   pointer/size arguments (out_id, out_mask, out_desc, host_dst with len > 0,
 *   out_ctx_id, sqe, and transfer buffers when len > 0) are non-NULL and valid.
 *   Only close(ctx) (for partial-open teardown) and white-box-tested
 *   submit_io(ctx, sqe, ...) accept ctx == NULL.
 * - Optional output pointers (query_stats ctxs/handles/bytes, query_pool_stats
 *   out_*, set_power_limit out_applied_mw, abort out_not_found, and submit_io /
 *   submit_raw_sqe out_res) may be NULL and are checked by each transport.
 */
struct uncp_transport_ops {
    void (*close)(void *ctx);
    int (*query_stats)(void *ctx, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes);
    int (*identify)(void *ctx, struct uncp_identify *out_id);
    int (*query_op_support)(
        void *ctx,
        uint8_t opcode,
        uint8_t src_dt,
        uint8_t dst_dt,
        uint8_t wt_dt,
        uint8_t acc_dt,
        uint32_t op_flags,
        uint64_t *out_mask
    );
    int (*query_op_caps)(
        void *ctx,
        uint8_t opcode,
        bool filter_dtypes,
        uint8_t src_dt,
        uint8_t dst_dt,
        uint8_t wt_dt,
        uint8_t acc_dt,
        struct uncp_op_cap_desc *out_desc
    );
    int (*set_power_limit)(void *ctx, uint32_t target_mw, uint32_t *out_applied_mw);
    int (*get_log_page)(void *ctx, uint32_t page_id, void *host_dst, uint64_t len);
    int (*abort)(void *ctx, uint16_t target_sqid, uint16_t target_cid, bool *out_not_found);
    int (*create_ctx)(void *ctx, uint32_t *out_ctx_id);
    int (*destroy_ctx)(void *ctx, uint32_t ctx_id);
    int (*submit_io)(
        void *ctx,
        const struct uncp_sqe *sqe,
        const void *h2d_src,
        void *d2h_dst,
        uint64_t host_len,
        struct uncp_cmd_result *out_res
    );
    int (*submit_raw_sqe)(
        void *ctx,
        uint16_t sq_id,
        const struct uncp_sqe *sqe,
        struct uncp_cmd_result *out_res
    );
    int (*query_pool_stats)(
        void *ctx,
        size_t *out_total_bytes,
        size_t *out_in_use_bytes,
        uint64_t *out_allocs,
        uint64_t *out_frees
    );
};

/** @brief Transport-independent UNCP device handle. */
struct uncp_device {
    const struct uncp_transport_ops *ops;
    void                            *ctx;
};

/** @brief Map UNCP (SCT, SC) completion status into a distinct negative errno value. */
static inline int uncp_status_to_errno(uint8_t sct, uint8_t sc) {
    if (sct == UNCP_SCT_GENERIC) {
        switch (sc) {
        case UNCP_SC_SUCCESS:
            return 0;
        case UNCP_SC_INVALID_OPCODE:
            return -ENOTSUP;
        case UNCP_SC_INVALID_FIELD:
            return -EINVAL;
        case UNCP_SC_DATA_XFER_ERR:
            return -EIO;
        case UNCP_SC_ABORTED:
            return -ECANCELED;
        default:
            return -EIO;
        }
    }
    if (sct == UNCP_SCT_CMD_SPEC) {
        switch (sc) {
        case UNCP_SC_UNSUPPORTED_OP:
            return -ENOTSUP;
        case UNCP_SC_OUT_OF_MEMORY:
            return -ENOMEM;
        case UNCP_SC_HANDLE_BUSY:
            return -EBUSY;
        case UNCP_SC_BOUNDS_VIOLATION:
            return -EFAULT;
        case UNCP_SC_INVALID_CTX:
        case UNCP_SC_INVALID_HANDLE:
            return -ENOENT;
        case UNCP_SC_CRC_MISMATCH:
        case UNCP_SC_GRAPH_INVALID:
        case UNCP_SC_SGL_INVALID:
            return -EBADMSG;
        default:
            return -EIO;
        }
    }
    return -EIO;
}

/** @brief Populate out_res with non-zero host-side error status so stale SUCCESS cannot survive. */
static inline void uncp_set_host_err_res(struct uncp_cmd_result *out_res, int rc) {
    if (out_res == NULL) {
        return;
    }
    memset(out_res, 0, sizeof(*out_res));
    if (rc == 0) {
        return;
    }
    out_res->dnr = 1U;
    switch (rc) {
    case -ENOMEM:
        out_res->sct = UNCP_SCT_CMD_SPEC;
        out_res->sc = UNCP_SC_OUT_OF_MEMORY;
        break;
    case -EINVAL:
        out_res->sct = UNCP_SCT_GENERIC;
        out_res->sc = UNCP_SC_INVALID_FIELD;
        break;
    case -EPERM:
        out_res->sct = UNCP_SCT_GENERIC;
        out_res->sc = UNCP_SC_INVALID_OPCODE;
        break;
    case -ENOENT:
        out_res->sct = UNCP_SCT_CMD_SPEC;
        out_res->sc = UNCP_SC_INVALID_HANDLE;
        break;
    case -EFAULT:
        out_res->sct = UNCP_SCT_CMD_SPEC;
        out_res->sc = UNCP_SC_BOUNDS_VIOLATION;
        break;
    default:
        out_res->sct = UNCP_SCT_GENERIC;
        out_res->sc = UNCP_SC_DATA_XFER_ERR;
        break;
    }
}

/** @brief Read validated staging pool byte size from UNCP_STAGING_POOL_BYTES env var. */
static inline size_t uncp_staging_pool_bytes_from_env(void) {
    const char *env = getenv("UNCP_STAGING_POOL_BYTES");
    char *end = NULL;
    unsigned long long val;

    if (env == NULL || env[0] == '\0') {
        return (size_t)UNCP_STAGING_POOL_BYTES;
    }
    for (const char *p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return (size_t)UNCP_STAGING_POOL_BYTES;
        }
    }
    errno = 0;
    val = strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return (size_t)UNCP_STAGING_POOL_BYTES;
    }
    if (val < UNCP_STAGING_POOL_MIN_BYTES || val > UNCP_STAGING_POOL_MAX_BYTES) {
        return (size_t)UNCP_STAGING_POOL_BYTES;
    }
    if ((val % (unsigned long long)UNCP_STAGING_ALIGN) != 0ULL) {
        return (size_t)UNCP_STAGING_POOL_BYTES;
    }
    return (size_t)val;
}

/** @brief Compute per-chunk DMA staging cap for a pool of total_bytes. */
static inline size_t uncp_pool_chunk_cap(size_t pool_total_bytes) {
    size_t half;

    if (pool_total_bytes >= (size_t)(2ULL * UNCP_STAGING_MAX_CHUNK)) {
        return (size_t)UNCP_STAGING_MAX_CHUNK;
    }
    half = (pool_total_bytes / 2U) & ~((size_t)UNCP_STAGING_ALIGN - 1U);
    return half >= UNCP_STAGING_ALIGN ? half : UNCP_STAGING_ALIGN;
}

/** @brief Round positive size up to UNCP_STAGING_ALIGN bytes without overflow. */
static inline bool uncp_pool_align(size_t size, size_t *out_aligned) {
    if (size == 0U || size > SIZE_MAX - (UNCP_STAGING_ALIGN - 1U)) {
        return false;
    }
    *out_aligned = (size + (UNCP_STAGING_ALIGN - 1U)) & ~((size_t)UNCP_STAGING_ALIGN - 1U);
    return true;
}

/** @brief Initialize zero-alloc-on-free coalescing DMA staging pool over [base_off, base_off + total_bytes). */
static inline int uncp_pool_init(struct uncp_dma_pool *pool, size_t base_off, size_t total_bytes) {
    size_t max_spans;
    struct uncp_pool_span *spans;

    if (pool == NULL || total_bytes < UNCP_STAGING_ALIGN
        || (base_off % UNCP_STAGING_ALIGN) != 0U
        || (total_bytes % UNCP_STAGING_ALIGN) != 0U
        || base_off > SIZE_MAX - total_bytes) {
        return -EINVAL;
    }
    memset(pool, 0, sizeof(*pool));
    max_spans = total_bytes / UNCP_STAGING_ALIGN;
    spans = (struct uncp_pool_span *)calloc(max_spans, sizeof(*spans));
    if (spans == NULL) {
        return -ENOMEM;
    }
    if (pthread_mutex_init(&pool->lock, NULL) != 0) {
        free(spans);
        return -ENOMEM;
    }
    spans[0].offset = base_off;
    spans[0].size = total_bytes;
    pool->lock_init = true;
    pool->base_off = base_off;
    pool->total_bytes = total_bytes;
    pool->in_use_bytes = 0U;
    pool->alloc_count = 0U;
    pool->free_count = 0U;
    pool->spans = spans;
    pool->span_count = 1U;
    pool->max_spans = max_spans;
    return 0;
}

/** @brief Destroy coalescing DMA staging pool, release span array, and clear all state. */
static inline void uncp_pool_destroy(struct uncp_dma_pool *pool) {
    if (pool == NULL) {
        return;
    }
    if (pool->lock_init) {
        pthread_mutex_lock(&pool->lock);
        free(pool->spans);
        pool->spans = NULL;
        pthread_mutex_unlock(&pool->lock);
        pthread_mutex_destroy(&pool->lock);
    } else {
        free(pool->spans);
    }
    memset(pool, 0, sizeof(*pool));
}

/** @brief Allocate an aligned staging span from pool using first-fit. */
static inline int uncp_pool_alloc(
    struct uncp_dma_pool *pool,
    size_t req_size,
    size_t *out_off,
    size_t *out_aligned_size
) {
    size_t aligned;
    size_t i;

    if (pool == NULL || !pool->lock_init || out_off == NULL || out_aligned_size == NULL) {
        return -EINVAL;
    }
    if (!uncp_pool_align(req_size, &aligned)) {
        return -EINVAL;
    }
    pthread_mutex_lock(&pool->lock);
    if (pool->spans == NULL) {
        pthread_mutex_unlock(&pool->lock);
        return -EINVAL;
    }
    for (i = 0U; i < pool->span_count; ++i) {
        if (pool->spans[i].size >= aligned) {
            size_t off = pool->spans[i].offset;
            if (pool->spans[i].size == aligned) {
                if (i + 1U < pool->span_count) {
                    memmove(
                        &pool->spans[i],
                        &pool->spans[i + 1U],
                        (pool->span_count - i - 1U) * sizeof(pool->spans[0])
                    );
                }
                pool->span_count -= 1U;
            } else {
                pool->spans[i].offset += aligned;
                pool->spans[i].size -= aligned;
            }
            pool->in_use_bytes += aligned;
            pool->alloc_count += 1U;
            pthread_mutex_unlock(&pool->lock);
            *out_off = off;
            *out_aligned_size = aligned;
            return 0;
        }
    }
    pthread_mutex_unlock(&pool->lock);
    return -ENOMEM;
}

/** @brief Validate and return a staging span to pool with zero-alloc left and right coalescing. */
static inline int uncp_pool_free(struct uncp_dma_pool *pool, size_t off, size_t aligned_size) {
    size_t end;
    size_t pool_end;
    size_t idx = 0U;
    bool merge_left = false;
    bool merge_right = false;

    if (pool == NULL || !pool->lock_init || aligned_size == 0U
        || (off % UNCP_STAGING_ALIGN) != 0U
        || (aligned_size % UNCP_STAGING_ALIGN) != 0U
        || off > SIZE_MAX - aligned_size) {
        return -EINVAL;
    }
    end = off + aligned_size;
    pthread_mutex_lock(&pool->lock);
    if (pool->spans == NULL || pool->total_bytes == 0U
        || pool->base_off > SIZE_MAX - pool->total_bytes) {
        pthread_mutex_unlock(&pool->lock);
        return -EINVAL;
    }
    pool_end = pool->base_off + pool->total_bytes;
    if (off < pool->base_off || end > pool_end || aligned_size > pool->in_use_bytes) {
        pthread_mutex_unlock(&pool->lock);
        return -EINVAL;
    }
    while (idx < pool->span_count && pool->spans[idx].offset < off) {
        idx += 1U;
    }
    if (idx > 0U) {
        size_t prev_end = pool->spans[idx - 1U].offset + pool->spans[idx - 1U].size;
        if (prev_end > off) {
            pthread_mutex_unlock(&pool->lock);
            return -EINVAL;
        }
        merge_left = (prev_end == off);
    }
    if (idx < pool->span_count) {
        if (end > pool->spans[idx].offset) {
            pthread_mutex_unlock(&pool->lock);
            return -EINVAL;
        }
        merge_right = (end == pool->spans[idx].offset);
    }

    if (merge_left && merge_right) {
        pool->spans[idx - 1U].size += aligned_size + pool->spans[idx].size;
        if (idx + 1U < pool->span_count) {
            memmove(
                &pool->spans[idx],
                &pool->spans[idx + 1U],
                (pool->span_count - idx - 1U) * sizeof(pool->spans[0])
            );
        }
        pool->span_count -= 1U;
    } else if (merge_left) {
        pool->spans[idx - 1U].size += aligned_size;
    } else if (merge_right) {
        pool->spans[idx].offset = off;
        pool->spans[idx].size += aligned_size;
    } else {
        if (pool->span_count >= pool->max_spans) {
            pthread_mutex_unlock(&pool->lock);
            return -EINVAL;
        }
        if (idx < pool->span_count) {
            memmove(
                &pool->spans[idx + 1U],
                &pool->spans[idx],
                (pool->span_count - idx) * sizeof(pool->spans[0])
            );
        }
        pool->spans[idx].offset = off;
        pool->spans[idx].size = aligned_size;
        pool->span_count += 1U;
    }

    pool->in_use_bytes -= aligned_size;
    pool->free_count += 1U;
    pthread_mutex_unlock(&pool->lock);
    return 0;
}

/** @brief Read live staging pool accounting snapshot. */
static inline int uncp_pool_stats(
    struct uncp_dma_pool *pool,
    size_t *out_total_bytes,
    size_t *out_in_use_bytes,
    uint64_t *out_allocs,
    uint64_t *out_frees
) {
    if (pool == NULL || !pool->lock_init) {
        return -EINVAL;
    }
    pthread_mutex_lock(&pool->lock);
    if (out_total_bytes != NULL) {
        *out_total_bytes = pool->total_bytes;
    }
    if (out_in_use_bytes != NULL) {
        *out_in_use_bytes = pool->in_use_bytes;
    }
    if (out_allocs != NULL) {
        *out_allocs = pool->alloc_count;
    }
    if (out_frees != NULL) {
        *out_frees = pool->free_count;
    }
    pthread_mutex_unlock(&pool->lock);
    return 0;
}

/** @brief Open PCIe-IPC transport backend targeting socket_path. */
struct uncp_device *uncp_transport_ipc_open(const char *socket_path, uint32_t io_depth);

/** @brief Open Linux DRM Compute Accel transport backend targeting /dev/accel/accelN. */
struct uncp_device *uncp_transport_drm_open(const char *dev_path);

#endif
