/**
 * @file libuncp.c
 * @brief Independent C11 UNCP v0.3 host runtime (PCIe-IPC client, zero device-core linkage).
 */

#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "libuncp.h"
#include "uncp_pci_bridge.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define UNCP_HOST_IOVA_BASE  0x20000000ULL
#define UNCP_HOST_SHM_SIZE   (4ULL * 1024ULL * 1024ULL)
#define UNCP_MAX_IO_DEPTH    4096U

/** @brief Host-side queue ring state. */
struct uncp_host_queue {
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

/** @brief Independent host UNCP device handle. */
struct uncp_device {
    int                    sock_fd;
    int                    shm_fd;
    uint8_t               *shm_base;
    size_t                 shm_size;
    size_t                 shm_bump;
    uint32_t               dstrd;
    uint32_t               timeout_ms;
    uint16_t               next_cid;
    struct uncp_host_queue queues[2];
};

/** @brief Map UNCP (SCT, SC) completion status into a distinct negative errno value. */
static int uncp_status_to_errno(uint8_t sct, uint8_t sc) {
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

/** @brief Compute monotonic deadline timestamp in nanoseconds, returning 0 on clock failure. */
static bool monotonic_now_ns(uint64_t *out_ns) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return false;
    }
    *out_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    return true;
}

/** @brief Send IPC request with optional memfd via SCM_RIGHTS and receive response. */
static int ipc_call(
    struct uncp_device *dev,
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

    if (dev == NULL || dev->sock_fd < 0 || out_resp == NULL) {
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

    n = sendmsg(dev->sock_fd, &msg, 0);
    if (n != (ssize_t)sizeof(req)) {
        return -EIO;
    }

    rp = (uint8_t *)out_resp;
    while (got < sizeof(*out_resp)) {
        ssize_t r = recv(dev->sock_fd, rp + got, sizeof(*out_resp) - got, 0);
        if (r <= 0) {
            return -EIO;
        }
        got += (size_t)r;
    }
    return out_resp->status == 0 ? 0 : -EIO;
}

/** @brief Allocate aligned region from host DMA aperture. */
static int host_dma_alloc(struct uncp_device *dev, size_t size, size_t *out_off, uint64_t *out_iova) {
    size_t aligned_off;
    size_t aligned_sz;
    if (dev == NULL || size > SIZE_MAX - 4095U) {
        return -EINVAL;
    }
    aligned_off = (dev->shm_bump + 4095U) & ~4095U;
    aligned_sz = (size + 4095U) & ~4095U;
    if (aligned_off > dev->shm_size || aligned_sz > (dev->shm_size - aligned_off)) {
        return -ENOMEM;
    }
    memset(dev->shm_base + aligned_off, 0, aligned_sz);
    dev->shm_bump = aligned_off + aligned_sz;
    *out_off = aligned_off;
    *out_iova = UNCP_HOST_IOVA_BASE + (uint64_t)aligned_off;
    return 0;
}

/** @brief Read 32-bit or 64-bit BAR0 register, propagating IPC errors. */
static int bar0_read(struct uncp_device *dev, uint64_t off, uint32_t size, uint64_t *out_val) {
    struct uncp_ipc_resp resp;
    int rc;
    if (out_val == NULL) {
        return -EINVAL;
    }
    rc = ipc_call(dev, UNCP_IPC_BAR0_READ, size, off, 0ULL, -1, &resp);
    if (rc != 0) {
        return rc;
    }
    *out_val = resp.value;
    return 0;
}

/** @brief Write 32-bit or 64-bit BAR0 register, propagating IPC errors. */
static int bar0_write(struct uncp_device *dev, uint64_t off, uint64_t val, uint32_t size) {
    struct uncp_ipc_resp resp;
    return ipc_call(dev, UNCP_IPC_BAR0_WRITE, size, off, val, -1, &resp);
}

/** @brief Read 32-bit PCIe config space dword, propagating IPC errors. */
static int cfg_read32(struct uncp_device *dev, uint32_t off, uint32_t *out_val) {
    struct uncp_ipc_resp resp;
    int rc;
    if (out_val == NULL) {
        return -EINVAL;
    }
    rc = ipc_call(dev, UNCP_IPC_CFG_READ, 4U, off, 0ULL, -1, &resp);
    if (rc != 0) {
        return rc;
    }
    *out_val = (uint32_t)resp.value;
    return 0;
}

/** @brief Submit an SQE on Admin (0) or I/O (1) queue and consume its matching CQE. */
static int submit_and_wait(
    struct uncp_device *dev,
    uint16_t sq_id,
    const struct uncp_sqe *in_sqe,
    struct uncp_cmd_result *out_res
) {
    struct uncp_host_queue *q;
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
    uint64_t deadline_ns;
    int rc;

    if (dev == NULL || in_sqe == NULL || sq_id >= 2U) {
        return -EINVAL;
    }
    q = &dev->queues[sq_id];
    if (!q->active || q->depth < 2U) {
        return -ENODEV;
    }
    next_tail = (q->sq_tail + 1U) % q->depth;
    if (next_tail == q->sq_head) {
        return -EBUSY;
    }

    sq_ring = (struct uncp_sqe *)(dev->shm_base + q->sq_shm_off);
    cq_ring = (volatile struct uncp_cqe *)(dev->shm_base + q->cq_shm_off);
    cid = dev->next_cid++;
    if (dev->next_cid == 0U) {
        dev->next_cid = 1U;
    }
    sqe = *in_sqe;
    sqe.cid = cid;
    sq_ring[q->sq_tail] = sqe;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    db_sq = UNCP_REG_DOORBELL_BASE + (2ULL * sq_id) * (4ULL << dev->dstrd);
    db_cq = UNCP_REG_DOORBELL_BASE + (2ULL * sq_id + 1ULL) * (4ULL << dev->dstrd);
    rc = bar0_write(dev, db_sq, next_tail, 4U);
    if (rc != 0) {
        return rc;
    }
    q->sq_tail = next_tail;

    cqe = &cq_ring[q->cq_head];
    uint64_t now_ns = 0ULL;
    if (!monotonic_now_ns(&now_ns)) {
        return -EIO;
    }
    deadline_ns = now_ns + (uint64_t)dev->timeout_ms * 1000000ULL;
    for (;;) {
        status = cqe->status;
        if ((status & 1U) == q->cq_phase) {
            break;
        }
        if (!monotonic_now_ns(&now_ns) || now_ns >= deadline_ns) {
            return -ETIMEDOUT;
        }
        usleep(100U);
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    cqe_cid = cqe->cid;
    cqe_sq_head = cqe->sq_head;
    if (cqe_cid != cid) {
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
    rc = bar0_write(dev, db_cq, q->cq_head, 4U);
    if (rc != 0) {
        return rc;
    }
    return uncp_status_to_errno(uncp_cqe_sct(status), uncp_cqe_sc(status));
}

struct uncp_device *uncp_open_ipc(const char *socket_path, uint32_t io_depth) {
    struct uncp_device *dev;
    struct sockaddr_un addr;
    struct uncp_ipc_resp resp;
    uint32_t class_reg = 0U;
    uint32_t vsec_magic = 0U;
    uint32_t vsec_ver = 0U;
    uint64_t cap = 0ULL;
    uint64_t csts = 0ULL;
    uint32_t admin_depth = 16U;
    uint32_t to_ticks;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    if (socket_path == NULL || io_depth < 2U || io_depth > UNCP_MAX_IO_DEPTH) {
        return NULL;
    }
    dev = (struct uncp_device *)calloc(1U, sizeof(*dev));
    if (dev == NULL) {
        return NULL;
    }
    dev->sock_fd = -1;
    dev->shm_fd = -1;
    dev->next_cid = 1U;
    dev->timeout_ms = 5000U;
    dev->sock_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (dev->sock_fd < 0) {
        free(dev);
        return NULL;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(socket_path) >= sizeof(addr.sun_path)) {
        close(dev->sock_fd);
        free(dev);
        return NULL;
    }
    memcpy(addr.sun_path, socket_path, strlen(socket_path) + 1U);
    if (connect(dev->sock_fd, (const struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(dev->sock_fd);
        free(dev);
        return NULL;
    }

    dev->shm_fd = memfd_create("uncp_host_dma", MFD_CLOEXEC);
    if (dev->shm_fd < 0 || ftruncate(dev->shm_fd, (off_t)UNCP_HOST_SHM_SIZE) != 0) {
        if (dev->shm_fd >= 0) {
            close(dev->shm_fd);
        }
        close(dev->sock_fd);
        free(dev);
        return NULL;
    }
    dev->shm_size = (size_t)UNCP_HOST_SHM_SIZE;
    dev->shm_base = (uint8_t *)mmap(NULL, dev->shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->shm_fd, 0);
    if (dev->shm_base == MAP_FAILED) {
        dev->shm_base = NULL;
        close(dev->shm_fd);
        close(dev->sock_fd);
        free(dev);
        return NULL;
    }

    if (ipc_call(dev, UNCP_IPC_INIT_SHM, 0U, UNCP_HOST_IOVA_BASE, dev->shm_size, dev->shm_fd, &resp) != 0) {
        uncp_close(dev);
        return NULL;
    }

    if (cfg_read32(dev, 0x08U, &class_reg) != 0
        || cfg_read32(dev, 0x108U, &vsec_magic) != 0
        || cfg_read32(dev, 0x10CU, &vsec_ver) != 0) {
        uncp_close(dev);
        return NULL;
    }
    if ((class_reg >> 8U) != UNCP_PCIE_CLASS_ACCEL || vsec_magic != UNCP_VSEC_MAGIC
        || (vsec_ver >> 8U) != (UNCP_SPEC_VERSION_0_3 >> 8U)) {
        uncp_close(dev);
        return NULL;
    }

    if (bar0_read(dev, UNCP_REG_CAP, 8U, &cap) != 0) {
        uncp_close(dev);
        return NULL;
    }
    dev->dstrd = (uint32_t)((cap >> 32U) & 0xFU);
    to_ticks = (uint32_t)((cap >> 24U) & 0xFFU);
    dev->timeout_ms = to_ticks > 0U ? (to_ticks * 500U) : 500U;

    dev->queues[0].depth = admin_depth;
    dev->queues[0].cq_phase = 1U;
    if (host_dma_alloc(dev, admin_depth * 64U, &dev->queues[0].sq_shm_off, &dev->queues[0].sq_iova) != 0
        || host_dma_alloc(dev, admin_depth * 16U, &dev->queues[0].cq_shm_off, &dev->queues[0].cq_iova) != 0) {
        uncp_close(dev);
        return NULL;
    }

    if (bar0_write(dev, UNCP_REG_CC, 0ULL, 4U) != 0
        || bar0_read(dev, UNCP_REG_CSTS, 4U, &csts) != 0
        || bar0_write(dev, UNCP_REG_AQA, ((uint64_t)(admin_depth - 1U) << 16U) | (admin_depth - 1U), 4U) != 0
        || bar0_write(dev, UNCP_REG_ASQ, dev->queues[0].sq_iova, 8U) != 0
        || bar0_write(dev, UNCP_REG_ACQ, dev->queues[0].cq_iova, 8U) != 0
        || bar0_write(
            dev,
            UNCP_REG_CC,
            UNCP_CC_EN | (6ULL << UNCP_CC_IOSQES_SHIFT) | (4ULL << UNCP_CC_IOCQES_SHIFT),
            4U
        ) != 0) {
        uncp_close(dev);
        return NULL;
    }
    uint64_t rdy_now = 0ULL;
    uint64_t rdy_deadline = 0ULL;
    if (!monotonic_now_ns(&rdy_now)) {
        uncp_close(dev);
        return NULL;
    }
    rdy_deadline = rdy_now + (uint64_t)dev->timeout_ms * 1000000ULL;
    for (;;) {
        if (bar0_read(dev, UNCP_REG_CSTS, 4U, &csts) != 0) {
            uncp_close(dev);
            return NULL;
        }
        if ((csts & UNCP_CSTS_RDY) != 0ULL) {
            break;
        }
        if (!monotonic_now_ns(&rdy_now) || rdy_now >= rdy_deadline) {
            uncp_close(dev);
            return NULL;
        }
        usleep(1000U);
    }
    dev->queues[0].active = true;

    dev->queues[1].depth = io_depth;
    dev->queues[1].cq_phase = 1U;
    if (host_dma_alloc(dev, io_depth * 64U, &dev->queues[1].sq_shm_off, &dev->queues[1].sq_iova) != 0
        || host_dma_alloc(dev, io_depth * 16U, &dev->queues[1].cq_shm_off, &dev->queues[1].cq_iova) != 0) {
        uncp_close(dev);
        return NULL;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CQ;
    sqe.dst_handle = dev->queues[1].cq_iova;
    sqe.cdw10 = uncp_pack_q_cdw10(1U, io_depth);
    sqe.cdw11 = (1U << 16U) | (1U << 1U) | 1U;
    if (submit_and_wait(dev, 0U, &sqe, &res) != 0) {
        uncp_close(dev);
        return NULL;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_SQ;
    sqe.dst_handle = dev->queues[1].sq_iova;
    sqe.cdw10 = uncp_pack_q_cdw10(1U, io_depth);
    sqe.cdw11 = (1U << 16U) | 1U;
    if (submit_and_wait(dev, 0U, &sqe, &res) != 0) {
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = UNCP_OP_ADMIN_DELETE_CQ;
        sqe.cdw10 = 1U;
        (void)submit_and_wait(dev, 0U, &sqe, &res);
        uncp_close(dev);
        return NULL;
    }
    dev->queues[1].active = true;

    return dev;
}

void uncp_close(struct uncp_device *dev) {
    uint64_t csts = 0ULL;
    if (dev == NULL) {
        return;
    }
    if (dev->sock_fd >= 0) {
        if (dev->queues[0].active && dev->queues[1].active) {
            struct uncp_sqe sqe;
            struct uncp_cmd_result res;
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = UNCP_OP_ADMIN_DELETE_SQ;
            sqe.cdw10 = 1U;
            (void)submit_and_wait(dev, 0U, &sqe, &res);
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = UNCP_OP_ADMIN_DELETE_CQ;
            sqe.cdw10 = 1U;
            (void)submit_and_wait(dev, 0U, &sqe, &res);
            dev->queues[1].active = false;
        }
        (void)bar0_write(dev, UNCP_REG_CC, 0ULL, 4U);
        (void)bar0_read(dev, UNCP_REG_CSTS, 4U, &csts);
        close(dev->sock_fd);
    }
    if (dev->shm_base != NULL && dev->shm_base != MAP_FAILED) {
        munmap(dev->shm_base, dev->shm_size);
    }
    if (dev->shm_fd >= 0) {
        close(dev->shm_fd);
    }
    free(dev);
}

int uncp_query_stats(struct uncp_device *dev, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes) {
    struct uncp_ipc_resp resp;
    int rc;
    if (dev == NULL) {
        return -EINVAL;
    }
    rc = ipc_call(dev, UNCP_IPC_STATS, 0U, 0ULL, 0ULL, -1, &resp);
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

int uncp_identify(struct uncp_device *dev, struct uncp_identify *out_id) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || out_id == NULL) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, sizeof(*out_id), &off, &iova) != 0) {
        return -ENOMEM;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_IDENTIFY;
    sqe.dst_handle = iova;
    sqe.length = sizeof(*out_id);
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0) {
        memcpy(out_id, dev->shm_base + off, sizeof(*out_id));
    }
    dev->shm_bump = saved_bump;
    return rc;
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
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (dev == NULL || out_mask == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_SUPPORT;
    sqe.cdw10 = opcode;
    sqe.cdw11 = uncp_pack_gemm_dtypes(src_dt, dst_dt, wt_dt, acc_dt);
    sqe.cdw12 = op_flags;
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0) {
        *out_mask = res.value;
    }
    return rc;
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
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || out_desc == NULL) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, sizeof(*out_desc), &off, &iova) != 0) {
        return -ENOMEM;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_CAPS;
    sqe.dst_handle = iova;
    sqe.length = sizeof(*out_desc);
    sqe.cdw10 = opcode;
    sqe.cdw11 = uncp_pack_gemm_dtypes(src_dt, dst_dt, wt_dt, acc_dt);
    sqe.cdw12 = filter_dtypes ? 1U : 0U;
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0) {
        memcpy(out_desc, dev->shm_base + off, sizeof(*out_desc));
    }
    dev->shm_bump = saved_bump;
    return rc;
}

int uncp_set_power_limit(struct uncp_device *dev, uint32_t target_mw, uint32_t *out_applied_mw) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_SET_POWER_LIMIT;
    sqe.cdw10 = target_mw;
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0 && out_applied_mw != NULL) {
        *out_applied_mw = (uint32_t)res.value;
    }
    return rc;
}

int uncp_get_log_page(struct uncp_device *dev, uint32_t page_id, void *host_dst, uint64_t len) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || host_dst == NULL || len == 0ULL || len > (uint64_t)SIZE_MAX) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, (size_t)len, &off, &iova) != 0) {
        return -ENOMEM;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_GET_LOG_PAGE;
    sqe.dst_handle = iova;
    sqe.length = len;
    sqe.cdw10 = page_id;
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0) {
        memcpy(host_dst, dev->shm_base + off, (size_t)len);
    }
    dev->shm_bump = saved_bump;
    return rc;
}

int uncp_abort(struct uncp_device *dev, uint16_t target_sqid, uint16_t target_cid, bool *out_not_found) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_ABORT;
    sqe.cdw10 = uncp_pack_abort_cdw10(target_sqid, target_cid);
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0 && out_not_found != NULL) {
        *out_not_found = (res.value != 0ULL);
    }
    return rc;
}

int uncp_create_ctx(struct uncp_device *dev, uint32_t *out_ctx_id) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (dev == NULL || out_ctx_id == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0) {
        *out_ctx_id = (uint32_t)res.value;
    }
    return rc;
}

int uncp_destroy_ctx(struct uncp_device *dev, uint32_t ctx_id) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_DESTROY_CTX;
    sqe.cdw10 = ctx_id;
    return submit_and_wait(dev, 0U, &sqe, &res);
}

int uncp_mem_alloc(struct uncp_device *dev, uint32_t ctx_id, uint64_t size, uint64_t *out_handle) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    if (dev == NULL || out_handle == NULL || size == 0ULL || size > (uint64_t)SIZE_MAX) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.ctx_id = ctx_id;
    sqe.length = size;
    rc = submit_and_wait(dev, 1U, &sqe, &res);
    if (rc == 0) {
        *out_handle = res.value;
    }
    return rc;
}

int uncp_mem_free(struct uncp_device *dev, uint32_t ctx_id, uint64_t handle) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_FREE;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = handle;
    return submit_and_wait(dev, 1U, &sqe, &res);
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
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || len > (uint64_t)SIZE_MAX || (len > 0ULL && host_src == NULL)) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, len > 0ULL ? (size_t)len : 1U, &off, &iova) != 0) {
        return -ENOMEM;
    }
    if (len > 0ULL) {
        memcpy(dev->shm_base + off, host_src, (size_t)len);
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = dst_handle;
    sqe.src_handle = iova;
    sqe.param_addr = dst_offset;
    sqe.length = len;
    rc = submit_and_wait(dev, 1U, &sqe, out_res);
    dev->shm_bump = saved_bump;
    return rc;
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
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || len > (uint64_t)SIZE_MAX || (len > 0ULL && host_dst == NULL)) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, len > 0ULL ? (size_t)len : 1U, &off, &iova) != 0) {
        return -ENOMEM;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_D2H;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = iova;
    sqe.src_handle = src_handle;
    sqe.param_addr = src_offset;
    sqe.length = len;
    rc = submit_and_wait(dev, 1U, &sqe, out_res);
    if (rc == 0 && len > 0ULL) {
        memcpy(host_dst, dev->shm_base + off, (size_t)len);
    }
    dev->shm_bump = saved_bump;
    return rc;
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

    if (dev == NULL) {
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
    return submit_and_wait(dev, 1U, &sqe, out_res);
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

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_FILL;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = dst_handle;
    sqe.param_addr = offset;
    sqe.length = len;
    sqe.cdw10 = pattern;
    return submit_and_wait(dev, 1U, &sqe, out_res);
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
        || !isfinite(alpha) || (flags & UNCP_GEMM_FLAG_RSVD_MASK) != 0U) {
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
    return submit_and_wait(dev, 1U, &sqe, out_res);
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
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || dag_buf == NULL || out_graph_handle == NULL
        || dag_len == 0ULL || dag_len > (uint64_t)SIZE_MAX) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, (size_t)dag_len, &off, &iova) != 0) {
        return -ENOMEM;
    }
    memcpy(dev->shm_base + off, dag_buf, (size_t)dag_len);
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GRAPH_COMPILE;
    sqe.ctx_id = ctx_id;
    sqe.src_handle = iova;
    sqe.length = dag_len;
    rc = submit_and_wait(dev, 1U, &sqe, rp);
    if (rc == 0) {
        *out_graph_handle = rp->value;
    }
    dev->shm_bump = saved_bump;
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
    size_t off;
    uint64_t iova;
    size_t saved_bump;
    int rc;

    if (dev == NULL || args_buf == NULL || args_len == 0ULL || args_len > (uint64_t)SIZE_MAX) {
        return -EINVAL;
    }
    saved_bump = dev->shm_bump;
    if (host_dma_alloc(dev, (size_t)args_len, &off, &iova) != 0) {
        return -ENOMEM;
    }
    memcpy(dev->shm_base + off, args_buf, (size_t)args_len);
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GRAPH_EXEC;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = graph_handle;
    sqe.param_addr = iova;
    sqe.length = args_len;
    rc = submit_and_wait(dev, 1U, &sqe, out_res);
    dev->shm_bump = saved_bump;
    return rc;
}

int uncp_graph_destroy(
    struct uncp_device *dev,
    uint32_t ctx_id,
    uint64_t graph_handle,
    struct uncp_cmd_result *out_res
) {
    struct uncp_sqe sqe;

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GRAPH_DESTROY;
    sqe.ctx_id = ctx_id;
    sqe.dst_handle = graph_handle;
    return submit_and_wait(dev, 1U, &sqe, out_res);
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

    if (dev == NULL) {
        return -EINVAL;
    }
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_FENCE;
    sqe.ctx_id = ctx_id;
    sqe.cdw10 = uncp_pack_fence_cdw10(fence_id, is_signal ? 1U : 0U);
    sqe.cdw11 = (uint32_t)(val & 0xFFFFFFFFULL);
    sqe.cdw12 = (uint32_t)(val >> 32U);
    return submit_and_wait(dev, 1U, &sqe, out_res);
}

int uncp_submit_raw_sqe(
    struct uncp_device *dev,
    uint16_t sq_id,
    const struct uncp_sqe *sqe,
    struct uncp_cmd_result *out_res
) {
    return submit_and_wait(dev, sq_id, sqe, out_res);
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
