// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_transport_ipc.c
 * @brief PCIe-IPC transport backend for libuncp with reusable coalescing DMA staging pool.
 */

#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "uncp_pci_bridge.h"
#include "uncp_transport.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define UNCP_HOST_IOVA_BASE  0x20000000ULL
#define UNCP_MAX_IO_DEPTH    4096U

/** @brief Host-side IPC queue ring state. */
struct uncp_ipc_queue {
    bool     active;
    uint32_t depth;
    uint32_t sq_head;
    uint32_t sq_tail;
    uint32_t cq_head;
    uint8_t  cq_phase;
    uint64_t sq_iova;
    uint64_t cq_iova;
    size_t   sq_shm_off;
    size_t   cq_shm_off;
};

/** @brief IPC transport backend state. */
struct uncp_ipc_ctx {
    int                   sock_fd;
    int                   shm_fd;
    uint8_t              *shm_base;
    size_t                shm_size;
    size_t                ring_bump;
    uint32_t              dstrd;
    uint32_t              timeout_ms;
    uint16_t              next_cid;
    pthread_mutex_t       io_lock;
    bool                  io_lock_init;
    struct uncp_dma_pool  pool;
    struct uncp_ipc_queue queues[2];
};

/** @brief Read monotonic clock timestamp in nanoseconds. */
static bool ipc_monotonic_now_ns(uint64_t *out_ns) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return false;
    }
    *out_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    return true;
}

/** @brief Send IPC request with optional memfd via SCM_RIGHTS and receive response. */
static int ipc_call(
    struct uncp_ipc_ctx *ic,
    uint32_t op,
    uint32_t size,
    uint64_t addr,
    uint64_t value,
    int fd_to_send,
    struct uncp_ipc_resp *out_resp
) {
    struct uncp_ipc_req req;
    struct msghdr msg;
    struct iovec iov;
    char cbuf[CMSG_SPACE(sizeof(int))];
    ssize_t n;
    uint8_t *rp;
    size_t got = 0U;

    if (ic == NULL || ic->sock_fd < 0 || out_resp == NULL) {
        return -EINVAL;
    }

    memset(&req, 0, sizeof(req));
    req.magic = UNCP_IPC_MAGIC;
    req.op = op;
    req.size = size;
    req.addr = addr;
    req.value = value;

    memset(&msg, 0, sizeof(msg));
    iov.iov_base = &req;
    iov.iov_len = sizeof(req);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    if (fd_to_send >= 0) {
        struct cmsghdr *cmsg;
        memset(cbuf, 0, sizeof(cbuf));
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cmsg), &fd_to_send, sizeof(int));
    }

    size_t sent = 0U;
    const uint8_t *req_bytes = (const uint8_t *)&req;
    for (;;) {
        iov.iov_base = (void *)(req_bytes + sent);
        iov.iov_len = sizeof(req) - sent;
        if (sent > 0U) {
            msg.msg_control = NULL;
            msg.msg_controllen = 0U;
        }
        n = sendmsg(ic->sock_fd, &msg, 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return -EIO;
        }
        sent += (size_t)n;
        if (sent == sizeof(req)) {
            break;
        }
    }

    rp = (uint8_t *)out_resp;
    while (got < sizeof(*out_resp)) {
        ssize_t r = recv(ic->sock_fd, rp + got, sizeof(*out_resp) - got, 0);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            return -EIO;
        }
        got += (size_t)r;
    }
    return out_resp->status == 0 ? 0 : -EIO;
}

/** @brief Carve page-aligned queue ring memory during open before pool initialization. */
static int ipc_ring_alloc(struct uncp_ipc_ctx *ic, size_t size, size_t *out_off, uint64_t *out_iova) {
    size_t aligned_off;
    size_t aligned_sz;

    if (ic == NULL || size > SIZE_MAX - 4095U) {
        return -EINVAL;
    }
    aligned_off = (ic->ring_bump + 4095U) & ~4095U;
    aligned_sz = (size + 4095U) & ~4095U;
    if (aligned_off > ic->shm_size || aligned_sz > (ic->shm_size - aligned_off)) {
        return -ENOMEM;
    }
    memset(ic->shm_base + aligned_off, 0, aligned_sz);
    ic->ring_bump = aligned_off + aligned_sz;
    *out_off = aligned_off;
    *out_iova = UNCP_HOST_IOVA_BASE + (uint64_t)aligned_off;
    return 0;
}

/** @brief Read 32-bit or 64-bit BAR0 register via IPC. */
static int ipc_bar0_read(struct uncp_ipc_ctx *ic, uint64_t off, uint32_t size, uint64_t *out_val) {
    struct uncp_ipc_resp resp;
    int rc = ipc_call(ic, UNCP_IPC_BAR0_READ, size, off, 0ULL, -1, &resp);
    if (rc == 0) {
        *out_val = resp.value;
    }
    return rc;
}

/** @brief Write 32-bit or 64-bit BAR0 register via IPC. */
static int ipc_bar0_write(struct uncp_ipc_ctx *ic, uint64_t off, uint64_t val, uint32_t size) {
    struct uncp_ipc_resp resp;
    return ipc_call(ic, UNCP_IPC_BAR0_WRITE, size, off, val, -1, &resp);
}

/** @brief Read 32-bit PCIe config space dword via IPC. */
static int ipc_cfg_read32(struct uncp_ipc_ctx *ic, uint32_t off, uint32_t *out_val) {
    struct uncp_ipc_resp resp;
    int rc = ipc_call(ic, UNCP_IPC_CFG_READ, 4U, off, 0ULL, -1, &resp);
    if (rc == 0) {
        *out_val = (uint32_t)resp.value;
    }
    return rc;
}

/** @brief Submit one SQE on Admin (0) or I/O (1) queue and consume matching CQE. */
static int ipc_submit_wait(
    struct uncp_ipc_ctx *ic,
    uint16_t sq_id,
    const struct uncp_sqe *in_sqe,
    struct uncp_cmd_result *out_res
) {
    struct uncp_ipc_queue *q;
    struct uncp_sqe sqe;
    struct uncp_sqe *sq_ring;
    volatile struct uncp_cqe *cq_ring;
    uint16_t cid;
    uint32_t next_tail;
    uint64_t db_sq;
    uint64_t db_cq;
    volatile struct uncp_cqe *cqe;
    uint16_t status;
    uint16_t cqe_cid;
    uint16_t cqe_sq_head;
    uint64_t now_ns = 0ULL;
    uint64_t deadline_ns;
    int rc;

    if (out_res != NULL) {
        memset(out_res, 0, sizeof(*out_res));
    }
    if (ic == NULL || in_sqe == NULL || sq_id >= 2U) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    pthread_mutex_lock(&ic->io_lock);
    q = &ic->queues[sq_id];
    if (!q->active || q->depth < 2U) {
        pthread_mutex_unlock(&ic->io_lock);
        uncp_set_host_err_res(out_res, -ENODEV);
        return -ENODEV;
    }
    next_tail = (q->sq_tail + 1U) % q->depth;
    if (next_tail == q->sq_head) {
        pthread_mutex_unlock(&ic->io_lock);
        uncp_set_host_err_res(out_res, -EBUSY);
        return -EBUSY;
    }

    sq_ring = (struct uncp_sqe *)(ic->shm_base + q->sq_shm_off);
    cq_ring = (volatile struct uncp_cqe *)(ic->shm_base + q->cq_shm_off);
    cid = ic->next_cid++;
    if (ic->next_cid == 0U) {
        ic->next_cid = 1U;
    }
    sqe = *in_sqe;
    sqe.cid = cid;
    sq_ring[q->sq_tail] = sqe;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    db_sq = UNCP_REG_DOORBELL_BASE + (2ULL * sq_id) * (4ULL << ic->dstrd);
    db_cq = UNCP_REG_DOORBELL_BASE + (2ULL * sq_id + 1ULL) * (4ULL << ic->dstrd);
    rc = ipc_bar0_write(ic, db_sq, next_tail, 4U);
    if (rc != 0) {
        pthread_mutex_unlock(&ic->io_lock);
        uncp_set_host_err_res(out_res, rc);
        return rc;
    }
    q->sq_tail = next_tail;

    cqe = &cq_ring[q->cq_head];
    if (!ipc_monotonic_now_ns(&now_ns)) {
        pthread_mutex_unlock(&ic->io_lock);
        uncp_set_host_err_res(out_res, -EIO);
        return -EIO;
    }
    deadline_ns = now_ns + (uint64_t)ic->timeout_ms * 1000000ULL;
    for (;;) {
        status = cqe->status;
        if ((status & 1U) == q->cq_phase) {
            break;
        }
        if (!ipc_monotonic_now_ns(&now_ns) || now_ns >= deadline_ns) {
            pthread_mutex_unlock(&ic->io_lock);
            uncp_set_host_err_res(out_res, -ETIMEDOUT);
            return -ETIMEDOUT;
        }
        usleep(100U);
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    cqe_cid = cqe->cid;
    cqe_sq_head = cqe->sq_head;
    if (cqe_cid != cid) {
        pthread_mutex_unlock(&ic->io_lock);
        uncp_set_host_err_res(out_res, -EPROTO);
        return -EPROTO;
    }
    q->sq_head = (uint32_t)cqe_sq_head % q->depth;

    if (out_res != NULL) {
        out_res->value = cqe->result;
        out_res->sct = uncp_cqe_sct(status);
        out_res->sc = uncp_cqe_sc(status);
        out_res->dnr = (uint8_t)((status >> 15U) & 0x1U);
    }

    q->cq_head = (q->cq_head + 1U) % q->depth;
    if (q->cq_head == 0U) {
        q->cq_phase ^= 1U;
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    rc = ipc_bar0_write(ic, db_cq, q->cq_head, 4U);
    pthread_mutex_unlock(&ic->io_lock);
    if (rc != 0) {
        if (out_res != NULL && out_res->sct == 0U && out_res->sc == 0U) {
            uncp_set_host_err_res(out_res, rc);
        }
        return rc;
    }
    return uncp_status_to_errno(uncp_cqe_sct(status), uncp_cqe_sc(status));
}

/** @brief Tear down IPC queues, controller, staging pool, and socket. */
static void ipc_close_op(void *ctx) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    uint64_t csts = 0ULL;

    if (ic == NULL) {
        return;
    }
    if (ic->sock_fd >= 0) {
        if (ic->queues[0].active && ic->queues[1].active) {
            struct uncp_sqe sqe;
            struct uncp_cmd_result res;
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = UNCP_OP_ADMIN_DELETE_SQ;
            sqe.cdw10 = 1U;
            (void)ipc_submit_wait(ic, 0U, &sqe, &res);
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = UNCP_OP_ADMIN_DELETE_CQ;
            sqe.cdw10 = 1U;
            (void)ipc_submit_wait(ic, 0U, &sqe, &res);
            ic->queues[1].active = false;
        }
        (void)ipc_bar0_write(ic, UNCP_REG_CC, 0ULL, 4U);
        (void)ipc_bar0_read(ic, UNCP_REG_CSTS, 4U, &csts);
        close(ic->sock_fd);
    }
    uncp_pool_destroy(&ic->pool);
    if (ic->io_lock_init) {
        pthread_mutex_destroy(&ic->io_lock);
    }
    if (ic->shm_base != NULL && ic->shm_base != MAP_FAILED) {
        munmap(ic->shm_base, ic->shm_size);
    }
    if (ic->shm_fd >= 0) {
        close(ic->shm_fd);
    }
    free(ic);
}

/** @brief Query live device resource counters via IPC with socket serialization. */
static int ipc_query_stats_op(void *ctx, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_ipc_resp resp;
    int rc;

    if (ic == NULL) {
        return -EINVAL;
    }
    pthread_mutex_lock(&ic->io_lock);
    rc = ipc_call(ic, UNCP_IPC_STATS, 0U, 0ULL, 0ULL, -1, &resp);
    pthread_mutex_unlock(&ic->io_lock);
    if (rc != 0) {
        return rc;
    }
    if (ctxs != NULL) {
        *ctxs = resp.ctx_count;
    }
    if (handles != NULL) {
        *handles = resp.handle_count;
    }
    if (bytes != NULL) {
        *bytes = resp.allocated_bytes;
    }
    return 0;
}

/** @brief Execute OP_ADMIN_IDENTIFY using reusable staging pool. */
static int ipc_identify_op(void *ctx, struct uncp_identify *out_id) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off = 0U;
    size_t aligned = 0U;
    int rc;

    rc = uncp_pool_alloc(&ic->pool, sizeof(*out_id), &off, &aligned);
    if (rc != 0) {
        return rc;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_IDENTIFY;
    sqe.dst_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
    sqe.length = sizeof(*out_id);
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0) {
        memcpy(out_id, ic->shm_base + off, sizeof(*out_id));
    }
    uncp_pool_free(&ic->pool, off, aligned);
    return rc;
}

/** @brief Execute OP_ADMIN_QUERY_OP_SUPPORT (0x0C). */
static int ipc_query_op_support_op(
    void *ctx,
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t op_flags,
    uint64_t *out_mask
) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (ic == NULL || out_mask == NULL) {
        return -EINVAL;
    }
    *out_mask = 0ULL;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_SUPPORT;
    sqe.cdw10 = opcode;
    sqe.cdw11 = uncp_pack_gemm_dtypes(src_dt, dst_dt, wt_dt, acc_dt);
    sqe.cdw12 = op_flags;
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0) {
        *out_mask = res.value;
    }
    return rc;
}

/** @brief Execute OP_ADMIN_QUERY_OP_CAPS (0x0D) using reusable staging pool. */
static int ipc_query_op_caps_op(
    void *ctx,
    uint8_t opcode,
    bool filter_dtypes,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    struct uncp_op_cap_desc *out_desc
) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off = 0U;
    size_t aligned = 0U;
    int rc;

    if (ic == NULL || out_desc == NULL) {
        return -EINVAL;
    }
    rc = uncp_pool_alloc(&ic->pool, sizeof(*out_desc), &off, &aligned);
    if (rc != 0) {
        return rc;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_CAPS;
    sqe.dst_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
    sqe.length = sizeof(*out_desc);
    sqe.cdw10 = opcode;
    sqe.cdw11 = uncp_pack_gemm_dtypes(src_dt, dst_dt, wt_dt, acc_dt);
    sqe.cdw12 = filter_dtypes ? 1U : 0U;
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0) {
        memcpy(out_desc, ic->shm_base + off, sizeof(*out_desc));
    }
    uncp_pool_free(&ic->pool, off, aligned);
    return rc;
}

/** @brief Execute OP_ADMIN_SET_POWER_LIMIT (0x09). */
static int ipc_set_power_limit_op(void *ctx, uint32_t target_mw, uint32_t *out_applied_mw) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_SET_POWER_LIMIT;
    sqe.cdw10 = target_mw;
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0 && out_applied_mw != NULL) {
        *out_applied_mw = (uint32_t)res.value;
    }
    return rc;
}

/** @brief Execute OP_ADMIN_GET_LOG_PAGE (0x0A) using reusable staging pool. */
static int ipc_get_log_page_op(void *ctx, uint32_t page_id, void *host_dst, uint64_t len) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off = 0U;
    size_t aligned = 0U;
    int rc;

    if (ic == NULL || (len > 0ULL && host_dst == NULL) || len > (uint64_t)SIZE_MAX) {
        return -EINVAL;
    }
    rc = uncp_pool_alloc(&ic->pool, (size_t)len, &off, &aligned);
    if (rc != 0) {
        return rc;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_GET_LOG_PAGE;
    sqe.dst_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
    sqe.length = len;
    sqe.cdw10 = page_id;
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0) {
        memcpy(host_dst, ic->shm_base + off, (size_t)len);
    }
    uncp_pool_free(&ic->pool, off, aligned);
    return rc;
}

/** @brief Execute OP_ADMIN_ABORT (0x0B). */
static int ipc_abort_op(void *ctx, uint16_t target_sqid, uint16_t target_cid, bool *out_not_found) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_ABORT;
    sqe.cdw10 = uncp_pack_abort_cdw10(target_sqid, target_cid);
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0 && out_not_found != NULL) {
        *out_not_found = (res.value != 0ULL);
    }
    return rc;
}

/** @brief Execute OP_ADMIN_CREATE_CTX (0x05). */
static int ipc_create_ctx_op(void *ctx, uint32_t *out_ctx_id) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
    rc = ipc_submit_wait(ic, 0U, &sqe, &res);
    if (rc == 0) {
        *out_ctx_id = (uint32_t)res.value;
    }
    return rc;
}

/** @brief Execute OP_ADMIN_DESTROY_CTX (0x06). */
static int ipc_destroy_ctx_op(void *ctx, uint32_t ctx_id) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_DESTROY_CTX;
    sqe.cdw10 = ctx_id;
    return ipc_submit_wait(ic, 0U, &sqe, &res);
}

/** @brief Execute I/O SQE with reusable staging pool and automatic chunking for H2D/D2H. */
static int ipc_submit_io_op(
    void *ctx,
    const struct uncp_sqe *in_sqe,
    const void *h2d_src,
    void *d2h_dst,
    uint64_t host_len,
    struct uncp_cmd_result *out_res
) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    struct uncp_sqe sqe;
    size_t off = 0U;
    size_t aligned = 0U;
    size_t chunk_cap;
    int rc;

    if (out_res != NULL) {
        memset(out_res, 0, sizeof(*out_res));
    }
    if (ic == NULL || in_sqe == NULL) {
        uncp_set_host_err_res(out_res, -EINVAL);
        return -EINVAL;
    }
    sqe = *in_sqe;
    if (host_len == 0ULL && h2d_src == NULL && d2h_dst == NULL) {
        return ipc_submit_wait(ic, 1U, &sqe, out_res);
    }

    chunk_cap = uncp_pool_chunk_cap(ic->pool.total_bytes);
    if (sqe.opcode == UNCP_OP_DMA_H2D || sqe.opcode == UNCP_OP_DMA_D2H) {
        bool is_h2d = (sqe.opcode == UNCP_OP_DMA_H2D);
        uint64_t done = 0ULL;
        uint64_t base_dev_off = sqe.param_addr;

        if (host_len == 0ULL) {
            rc = uncp_pool_alloc(&ic->pool, 1U, &off, &aligned);
            if (rc != 0) {
                uncp_set_host_err_res(out_res, rc);
                return rc;
            }
            if (is_h2d) {
                sqe.src_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
            } else {
                sqe.dst_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
            }
            rc = ipc_submit_wait(ic, 1U, &sqe, out_res);
            (void)uncp_pool_free(&ic->pool, off, aligned);
            return rc;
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
            rc = uncp_pool_alloc(&ic->pool, chunk, &off, &aligned);
            if (rc != 0) {
                uncp_set_host_err_res(out_res, rc);
                return rc;
            }
            if (is_h2d) {
                memcpy(ic->shm_base + off, (const uint8_t *)h2d_src + done, chunk);
                sqe.src_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
            } else {
                sqe.dst_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
            }
            sqe.param_addr = base_dev_off + done;
            sqe.length = (uint64_t)chunk;
            rc = ipc_submit_wait(ic, 1U, &sqe, out_res);
            if (rc == 0 && !is_h2d) {
                memcpy((uint8_t *)d2h_dst + done, ic->shm_base + off, chunk);
            }
            (void)uncp_pool_free(&ic->pool, off, aligned);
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
    rc = uncp_pool_alloc(&ic->pool, (size_t)host_len, &off, &aligned);
    if (rc != 0) {
        uncp_set_host_err_res(out_res, rc);
        return rc;
    }
    memcpy(ic->shm_base + off, h2d_src, (size_t)host_len);
    if (sqe.opcode == UNCP_OP_GRAPH_COMPILE) {
        sqe.src_handle = UNCP_HOST_IOVA_BASE + (uint64_t)off;
    } else if (sqe.opcode == UNCP_OP_GRAPH_EXEC) {
        sqe.param_addr = UNCP_HOST_IOVA_BASE + (uint64_t)off;
    }
    sqe.length = host_len;
    rc = ipc_submit_wait(ic, 1U, &sqe, out_res);
    (void)uncp_pool_free(&ic->pool, off, aligned);
    return rc;
}

/** @brief Submit raw SQE on Admin (0) or I/O (1) queue. */
static int ipc_submit_raw_sqe_op(
    void *ctx,
    uint16_t sq_id,
    const struct uncp_sqe *sqe,
    struct uncp_cmd_result *out_res
) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    return ipc_submit_wait(ic, sq_id, sqe, out_res);
}

/** @brief Query IPC staging pool counters. */
static int ipc_query_pool_stats_op(
    void *ctx,
    size_t *out_total_bytes,
    size_t *out_in_use_bytes,
    uint64_t *out_allocs,
    uint64_t *out_frees
) {
    struct uncp_ipc_ctx *ic = (struct uncp_ipc_ctx *)ctx;
    return uncp_pool_stats(&ic->pool, out_total_bytes, out_in_use_bytes, out_allocs, out_frees);
}

static const struct uncp_transport_ops g_ipc_ops = {
    .close            = ipc_close_op,
    .query_stats      = ipc_query_stats_op,
    .identify         = ipc_identify_op,
    .query_op_support = ipc_query_op_support_op,
    .query_op_caps    = ipc_query_op_caps_op,
    .set_power_limit  = ipc_set_power_limit_op,
    .get_log_page     = ipc_get_log_page_op,
    .abort            = ipc_abort_op,
    .create_ctx       = ipc_create_ctx_op,
    .destroy_ctx      = ipc_destroy_ctx_op,
    .submit_io        = ipc_submit_io_op,
    .submit_raw_sqe   = ipc_submit_raw_sqe_op,
    .query_pool_stats = ipc_query_pool_stats_op,
};

struct uncp_device *uncp_transport_ipc_open(const char *socket_path, uint32_t io_depth) {
    struct uncp_device *dev;
    struct uncp_ipc_ctx *ic;
    struct sockaddr_un addr;
    struct uncp_ipc_resp resp;
    uint32_t class_reg = 0U;
    uint32_t vsec_magic = 0U;
    uint32_t vsec_ver = 0U;
    uint64_t cap = 0ULL;
    uint64_t csts = 0ULL;
    uint32_t admin_depth = 16U;
    uint32_t to_ticks;
    uint64_t rdy_now = 0ULL;
    uint64_t rdy_deadline = 0ULL;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t ring_reserve;
    size_t pool_bytes;
    size_t pool_base;

    if (socket_path == NULL || io_depth < 2U || io_depth > UNCP_MAX_IO_DEPTH) {
        return NULL;
    }
    pool_bytes = uncp_staging_pool_bytes_from_env();
    ring_reserve = (((size_t)admin_depth * 64U + 4095U) & ~4095U)
                   + (((size_t)admin_depth * 16U + 4095U) & ~4095U)
                   + (((size_t)io_depth * 64U + 4095U) & ~4095U)
                   + (((size_t)io_depth * 16U + 4095U) & ~4095U);
    dev = (struct uncp_device *)calloc(1U, sizeof(*dev));
    ic = (struct uncp_ipc_ctx *)calloc(1U, sizeof(*ic));
    if (dev == NULL || ic == NULL) {
        free(dev);
        free(ic);
        return NULL;
    }
    dev->ops = &g_ipc_ops;
    dev->ctx = ic;
    ic->sock_fd = -1;
    ic->shm_fd = -1;
    ic->next_cid = 1U;
    ic->timeout_ms = 5000U;
    if (pthread_mutex_init(&ic->io_lock, NULL) != 0) {
        free(ic);
        free(dev);
        return NULL;
    }
    ic->io_lock_init = true;

    ic->sock_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (ic->sock_fd < 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(socket_path) >= sizeof(addr.sun_path)) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    memcpy(addr.sun_path, socket_path, strlen(socket_path) + 1U);
    if (connect(ic->sock_fd, (const struct sockaddr *)&addr, sizeof(addr)) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    ic->shm_fd = memfd_create("uncp_host_dma", MFD_CLOEXEC);
    if (ic->shm_fd < 0 || ftruncate(ic->shm_fd, (off_t)(ring_reserve + pool_bytes)) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    ic->shm_size = ring_reserve + pool_bytes;
    ic->shm_base = (uint8_t *)mmap(NULL, ic->shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, ic->shm_fd, 0);
    if (ic->shm_base == MAP_FAILED) {
        ic->shm_base = NULL;
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    if (ipc_call(ic, UNCP_IPC_INIT_SHM, 0U, UNCP_HOST_IOVA_BASE, ic->shm_size, ic->shm_fd, &resp) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    if (ipc_cfg_read32(ic, 0x08U, &class_reg) != 0
        || ipc_cfg_read32(ic, 0x108U, &vsec_magic) != 0
        || ipc_cfg_read32(ic, 0x10CU, &vsec_ver) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    if ((class_reg >> 8U) != UNCP_PCIE_CLASS_ACCEL || vsec_magic != UNCP_VSEC_MAGIC
        || (vsec_ver >> 8U) != (UNCP_SPEC_VERSION_0_3 >> 8U)) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    if (ipc_bar0_read(ic, UNCP_REG_CAP, 8U, &cap) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    ic->dstrd = (uint32_t)((cap >> 32U) & 0xFU);
    to_ticks = (uint32_t)((cap >> 24U) & 0xFFU);
    ic->timeout_ms = to_ticks > 0U ? (to_ticks * 500U) : 500U;

    ic->queues[0].depth = admin_depth;
    ic->queues[0].cq_phase = 1U;
    if (ipc_ring_alloc(ic, admin_depth * 64U, &ic->queues[0].sq_shm_off, &ic->queues[0].sq_iova) != 0
        || ipc_ring_alloc(ic, admin_depth * 16U, &ic->queues[0].cq_shm_off, &ic->queues[0].cq_iova) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    if (ipc_bar0_write(ic, UNCP_REG_CC, 0ULL, 4U) != 0
        || ipc_bar0_read(ic, UNCP_REG_CSTS, 4U, &csts) != 0
        || ipc_bar0_write(ic, UNCP_REG_AQA, ((uint64_t)(admin_depth - 1U) << 16U) | (admin_depth - 1U), 4U) != 0
        || ipc_bar0_write(ic, UNCP_REG_ASQ, ic->queues[0].sq_iova, 8U) != 0
        || ipc_bar0_write(ic, UNCP_REG_ACQ, ic->queues[0].cq_iova, 8U) != 0
        || ipc_bar0_write(
            ic,
            UNCP_REG_CC,
            UNCP_CC_EN | (6ULL << UNCP_CC_IOSQES_SHIFT) | (4ULL << UNCP_CC_IOCQES_SHIFT),
            4U
        ) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    if (!ipc_monotonic_now_ns(&rdy_now)) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    rdy_deadline = rdy_now + (uint64_t)ic->timeout_ms * 1000000ULL;
    for (;;) {
        if (ipc_bar0_read(ic, UNCP_REG_CSTS, 4U, &csts) != 0) {
            ipc_close_op(ic);
            free(dev);
            return NULL;
        }
        if ((csts & UNCP_CSTS_RDY) != 0ULL) {
            break;
        }
        if (!ipc_monotonic_now_ns(&rdy_now) || rdy_now >= rdy_deadline) {
            ipc_close_op(ic);
            free(dev);
            return NULL;
        }
        usleep(1000U);
    }
    ic->queues[0].active = true;

    ic->queues[1].depth = io_depth;
    ic->queues[1].cq_phase = 1U;
    if (ipc_ring_alloc(ic, io_depth * 64U, &ic->queues[1].sq_shm_off, &ic->queues[1].sq_iova) != 0
        || ipc_ring_alloc(ic, io_depth * 16U, &ic->queues[1].cq_shm_off, &ic->queues[1].cq_iova) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    pool_base = (ic->ring_bump + 4095U) & ~4095U;
    if (pool_base >= ic->shm_size || uncp_pool_init(&ic->pool, pool_base, ic->shm_size - pool_base) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CQ;
    sqe.dst_handle = ic->queues[1].cq_iova;
    sqe.cdw10 = uncp_pack_q_cdw10(1U, io_depth);
    sqe.cdw11 = (1U << 16U) | (1U << 1U) | 1U;
    if (ipc_submit_wait(ic, 0U, &sqe, &res) != 0) {
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_SQ;
    sqe.dst_handle = ic->queues[1].sq_iova;
    sqe.cdw10 = uncp_pack_q_cdw10(1U, io_depth);
    sqe.cdw11 = (1U << 16U) | 1U;
    if (ipc_submit_wait(ic, 0U, &sqe, &res) != 0) {
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = UNCP_OP_ADMIN_DELETE_CQ;
        sqe.cdw10 = 1U;
        (void)ipc_submit_wait(ic, 0U, &sqe, &res);
        ipc_close_op(ic);
        free(dev);
        return NULL;
    }
    ic->queues[1].active = true;
    return dev;
}
