// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_transport_drm.c
 * @brief Linux DRM Compute Accel transport backend for libuncp with reusable GEM staging pool.
 */

#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "uncp_transport.h"

#include <drm/drm.h>
#include <drm/uncp_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

/** @brief Linux DRM transport backend state. */
struct uncp_drm_ctx {
    int                  fd;
    uint32_t             bo_handle;
    size_t               bo_size;
    uint8_t             *bo_map;
    struct uncp_dma_pool pool;
};

/** @brief Release GEM staging BO and close /dev/accel/accelN fd. */
static void drm_close_op(void *ctx) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;

    if (dc == NULL) {
        return;
    }
    uncp_pool_destroy(&dc->pool);
    if (dc->bo_map != NULL && dc->bo_map != MAP_FAILED) {
        munmap(dc->bo_map, dc->bo_size);
    }
    if (dc->fd >= 0 && dc->bo_handle != 0U) {
        struct drm_gem_close gc;
        memset(&gc, 0, sizeof(gc));
        gc.handle = dc->bo_handle;
        (void)ioctl(dc->fd, DRM_IOCTL_GEM_CLOSE, &gc);
    }
    if (dc->fd >= 0) {
        close(dc->fd);
    }
    free(dc);
}

/** @brief Query live device resource stats via GET_INFO + IDENTIFY; *handles is 0 because GET_INFO UAPI does not expose handle counts. */
static int drm_query_stats_op(void *ctx, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct drm_uncp_get_info info;
    struct uncp_identify id;

    memset(&info, 0, sizeof(info));
    memset(&id, 0, sizeof(id));
    info.identify_ptr = (uint64_t)(uintptr_t)&id;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
        return -errno;
    }
    if (ctxs != NULL) {
        *ctxs = info.active_contexts;
    }
    if (handles != NULL) {
        *handles = 0U;
    }
    if (bytes != NULL) {
        *bytes = id.mem_total_bytes >= id.mem_avail_bytes
                 ? (id.mem_total_bytes - id.mem_avail_bytes)
                 : 0ULL;
    }
    return 0;
}

/** @brief Execute OP_ADMIN_IDENTIFY via DRM_IOCTL_UNCP_GET_INFO. */
static int drm_identify_op(void *ctx, struct uncp_identify *out_id) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct drm_uncp_get_info info;

    memset(&info, 0, sizeof(info));
    memset(out_id, 0, sizeof(*out_id));
    info.identify_ptr = (uint64_t)(uintptr_t)out_id;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
        return -errno;
    }
    return 0;
}

/** @brief Query 256-byte operator capability descriptor via DRM_IOCTL_UNCP_QUERY_OP_CAPS. */
static int drm_query_op_caps_op(
    void *ctx,
    uint8_t opcode,
    bool filter_dtypes,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    struct uncp_op_cap_desc *out_desc
) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct drm_uncp_query_op_caps qc;

    memset(&qc, 0, sizeof(qc));
    qc.opcode = opcode;
    qc.filter_dtypes = filter_dtypes ? 1U : 0U;
    qc.src_dt = src_dt;
    qc.dst_dt = dst_dt;
    qc.wt_dt = wt_dt;
    qc.acc_dt = acc_dt;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_QUERY_OP_CAPS, &qc) != 0) {
        return -errno;
    }
    memcpy(out_desc, qc.desc, sizeof(*out_desc));
    return 0;
}

/** @brief Query compact operator support bitmask via DRM_IOCTL_UNCP_QUERY_OP_SUPPORT (0x0C). */
static int drm_query_op_support_op(
    void *ctx,
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t op_flags,
    uint64_t *out_mask
) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct drm_uncp_query_op_support qs;

    if (dc == NULL || out_mask == NULL) {
        return -EINVAL;
    }
    memset(&qs, 0, sizeof(qs));
    qs.opcode = opcode;
    qs.src_dt = src_dt;
    qs.dst_dt = dst_dt;
    qs.wt_dt = wt_dt;
    qs.acc_dt = acc_dt;
    qs.op_flags = op_flags;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) != 0) {
        return -errno;
    }
    *out_mask = qs.out_mask;
    return 0;
}

/** @brief Reject privileged power-limit Admin command over unprivileged DRM FD. */
static int drm_set_power_limit_op(void *ctx, uint32_t target_mw, uint32_t *out_applied_mw) {
    (void)ctx;
    (void)target_mw;
    (void)out_applied_mw;
    return -ENOTSUP;
}

/** @brief Reject privileged log-page Admin command over unprivileged DRM FD. */
static int drm_get_log_page_op(void *ctx, uint32_t page_id, void *host_dst, uint64_t len) {
    (void)ctx;
    (void)page_id;
    (void)host_dst;
    (void)len;
    return -ENOTSUP;
}

/** @brief Reject privileged abort Admin command over unprivileged DRM FD. */
static int drm_abort_op(void *ctx, uint16_t target_sqid, uint16_t target_cid, bool *out_not_found) {
    (void)ctx;
    (void)target_sqid;
    (void)target_cid;
    (void)out_not_found;
    return -ENOTSUP;
}

/** @brief Create a per-FD execution context via DRM_IOCTL_UNCP_CTX_CREATE. */
static int drm_create_ctx_op(void *ctx, uint32_t *out_ctx_id) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct drm_uncp_ctx_create cc;

    memset(&cc, 0, sizeof(cc));
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_CTX_CREATE, &cc) != 0) {
        return -errno;
    }
    *out_ctx_id = cc.ctx_id;
    return 0;
}

/** @brief Destroy a per-FD execution context via DRM_IOCTL_UNCP_CTX_DESTROY. */
static int drm_destroy_ctx_op(void *ctx, uint32_t ctx_id) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct drm_uncp_ctx_destroy cd;

    memset(&cd, 0, sizeof(cd));
    cd.ctx_id = ctx_id;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_CTX_DESTROY, &cd) != 0) {
        return -errno;
    }
    return 0;
}

/** @brief Submit one validated I/O SQE through DRM_IOCTL_UNCP_SUBMIT. */
static int drm_submit_ioctl(
    struct uncp_drm_ctx *dc,
    const struct uncp_sqe *sqe,
    uint32_t bo_handle,
    uint64_t bo_offset,
    struct uncp_cmd_result *out_res
) {
    struct drm_uncp_submit sub;
    int rc = 0;

    if (out_res != NULL) {
        memset(out_res, 0, sizeof(*out_res));
    }
    memset(&sub, 0, sizeof(sub));
    memcpy(sub.sqe, sqe, sizeof(*sqe));
    sub.bo_handle = bo_handle;
    sub.bo_offset = bo_offset;
    sub.timeout_ms = 10000U;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_SUBMIT, &sub) != 0) {
        rc = -errno;
    }
    if (out_res != NULL) {
        out_res->value = sub.out_result;
        out_res->sct = sub.out_sct;
        out_res->sc = sub.out_sc;
        out_res->dnr = sub.out_dnr;
        if (rc != 0 && out_res->sct == 0U && out_res->sc == 0U) {
            uncp_set_host_err_res(out_res, rc);
        }
    }
    return rc;
}

/** @brief Submit I/O SQE using reusable GEM staging BO with automatic chunking for H2D/D2H. */
static int drm_submit_io_op(
    void *ctx,
    const struct uncp_sqe *in_sqe,
    const void *h2d_src,
    void *d2h_dst,
    uint64_t host_len,
    struct uncp_cmd_result *out_res
) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    struct uncp_sqe sqe;
    size_t off = 0U;
    size_t aligned = 0U;
    size_t chunk_cap;
    int rc;

    if (out_res != NULL) {
        memset(out_res, 0, sizeof(*out_res));
    }
    if (dc == NULL || in_sqe == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    sqe = *in_sqe;
    if (host_len == 0ULL && h2d_src == NULL && d2h_dst == NULL) {
        return drm_submit_ioctl(dc, &sqe, 0U, 0ULL, out_res);
    }

    chunk_cap = uncp_pool_chunk_cap(dc->pool.total_bytes);
    if (sqe.opcode == UNCP_OP_DMA_H2D || sqe.opcode == UNCP_OP_DMA_D2H) {
        bool is_h2d = (sqe.opcode == UNCP_OP_DMA_H2D);
        uint64_t done = 0ULL;
        uint64_t base_dev_off = sqe.param_addr;

        if (host_len == 0ULL) {
            return drm_submit_ioctl(dc, &sqe, 0U, 0ULL, out_res);
        }
        if ((is_h2d && h2d_src == NULL) || (!is_h2d && d2h_dst == NULL)) {
            uncp_set_host_err_res(out_res, -EINVAL);
            return -EINVAL;
        }

        while (done < host_len) {
            uint64_t rem = host_len - done;
            size_t chunk = rem > (uint64_t)chunk_cap ? chunk_cap : (size_t)rem;

            if (out_res != NULL) {
                memset(out_res, 0, sizeof(*out_res));
            }
            rc = uncp_pool_alloc(&dc->pool, chunk, &off, &aligned);
            if (rc != 0) {
                uncp_set_host_err_res(out_res, rc);
                return rc;
            }
            if (is_h2d) {
                memcpy(dc->bo_map + off, (const uint8_t *)h2d_src + done, chunk);
            }
            sqe.param_addr = base_dev_off + done;
            sqe.length = (uint64_t)chunk;
            rc = drm_submit_ioctl(dc, &sqe, dc->bo_handle, (uint64_t)off, out_res);
            if (rc == 0 && !is_h2d) {
                memcpy((uint8_t *)d2h_dst + done, dc->bo_map + off, chunk);
            }
            (void)uncp_pool_free(&dc->pool, off, aligned);
            if (rc != 0) {
                return rc;
            }
            done += (uint64_t)chunk;
        }
        return 0;
    }

    if (host_len > (uint64_t)SIZE_MAX || (host_len > 0ULL && h2d_src == NULL)) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    rc = uncp_pool_alloc(&dc->pool, (size_t)host_len, &off, &aligned);
    if (rc != 0) {
        uncp_set_host_err_res(out_res, rc);
        return rc;
    }
    memcpy(dc->bo_map + off, h2d_src, (size_t)host_len);
    sqe.length = host_len;
    rc = drm_submit_ioctl(dc, &sqe, dc->bo_handle, (uint64_t)off, out_res);
    (void)uncp_pool_free(&dc->pool, off, aligned);
    return rc;
}

/** @brief Submit raw I/O SQE on sq_id=1; reject privileged Admin queue sq_id=0 with -EPERM. */
static int drm_submit_raw_sqe_op(
    void *ctx,
    uint16_t sq_id,
    const struct uncp_sqe *sqe,
    struct uncp_cmd_result *out_res
) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;

    if (out_res != NULL) {
        memset(out_res, 0, sizeof(*out_res));
    }
    if (sq_id == 0U) {
        uncp_set_host_err_res(out_res, -EPERM);
        return -EPERM;
    }
    if (sq_id != 1U || sqe == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    return drm_submit_ioctl(dc, sqe, 0U, 0ULL, out_res);
}

/** @brief Query GEM staging pool counters. */
static int drm_query_pool_stats_op(
    void *ctx,
    size_t *out_total_bytes,
    size_t *out_in_use_bytes,
    uint64_t *out_allocs,
    uint64_t *out_frees
) {
    struct uncp_drm_ctx *dc = (struct uncp_drm_ctx *)ctx;
    return uncp_pool_stats(&dc->pool, out_total_bytes, out_in_use_bytes, out_allocs, out_frees);
}

static const struct uncp_transport_ops g_drm_ops = {
    .close            = drm_close_op,
    .query_stats      = drm_query_stats_op,
    .identify         = drm_identify_op,
    .query_op_support = drm_query_op_support_op,
    .query_op_caps    = drm_query_op_caps_op,
    .set_power_limit  = drm_set_power_limit_op,
    .get_log_page     = drm_get_log_page_op,
    .abort            = drm_abort_op,
    .create_ctx       = drm_create_ctx_op,
    .destroy_ctx      = drm_destroy_ctx_op,
    .submit_io        = drm_submit_io_op,
    .submit_raw_sqe   = drm_submit_raw_sqe_op,
    .query_pool_stats = drm_query_pool_stats_op,
};

struct uncp_device *uncp_transport_drm_open(const char *dev_path) {
    struct uncp_device *dev;
    struct uncp_drm_ctx *dc;
    struct drm_uncp_get_info info;
    struct drm_uncp_bo_create bc;
    struct drm_uncp_bo_mmap_offset mo;

    if (dev_path == NULL || dev_path[0] == '\0') {
        return NULL;
    }
    dev = (struct uncp_device *)calloc(1U, sizeof(*dev));
    dc = (struct uncp_drm_ctx *)calloc(1U, sizeof(*dc));
    if (dev == NULL || dc == NULL) {
        free(dev);
        free(dc);
        return NULL;
    }
    dev->ops = &g_drm_ops;
    dev->ctx = dc;
    dc->fd = open(dev_path, O_RDWR | O_CLOEXEC);
    if (dc->fd < 0) {
        drm_close_op(dc);
        free(dev);
        return NULL;
    }

    memset(&info, 0, sizeof(info));
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0
        || (info.spec_version >> 8U) != (UNCP_SPEC_VERSION_0_3 >> 8U)) {
        drm_close_op(dc);
        free(dev);
        return NULL;
    }

    memset(&bc, 0, sizeof(bc));
    bc.size = uncp_staging_pool_bytes_from_env();
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_BO_CREATE, &bc) != 0) {
        drm_close_op(dc);
        free(dev);
        return NULL;
    }
    dc->bo_handle = bc.handle;
    dc->bo_size = (size_t)bc.aligned_size;

    memset(&mo, 0, sizeof(mo));
    mo.handle = dc->bo_handle;
    if (ioctl(dc->fd, DRM_IOCTL_UNCP_BO_MMAP_OFFSET, &mo) != 0) {
        drm_close_op(dc);
        free(dev);
        return NULL;
    }
    dc->bo_map = (uint8_t *)mmap(NULL, dc->bo_size, PROT_READ | PROT_WRITE, MAP_SHARED, dc->fd, (off_t)mo.offset);
    if (dc->bo_map == MAP_FAILED) {
        dc->bo_map = NULL;
        drm_close_op(dc);
        free(dev);
        return NULL;
    }

    if (uncp_pool_init(&dc->pool, 0U, dc->bo_size) != 0) {
        drm_close_op(dc);
        free(dev);
        return NULL;
    }
    return dev;
}
