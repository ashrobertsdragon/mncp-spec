/**
 * @file libuncp.c
 * @brief Independent C11 UNCP v0.2 host runtime (PCIe-IPC client, zero device-core linkage).
 */

#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "libuncp.h"
#include "uncp_pci_bridge.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define UNCP_HOST_IOVA_BASE  0x20000000ULL
#define UNCP_HOST_SHM_SIZE   (4ULL * 1024ULL * 1024ULL)

/** @brief Host-side queue ring state. */
struct uncp_host_queue {
    uint32_t depth;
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
    uint16_t               next_cid;
    struct uncp_host_queue queues[2];
};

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
    return out_resp->status;
}

/** @brief Allocate aligned region from host DMA aperture. */
static int host_dma_alloc(struct uncp_device *dev, size_t size, size_t *out_off, uint64_t *out_iova) {
    size_t aligned_off = (dev->shm_bump + 4095U) & ~4095U;
    size_t aligned_sz = (size + 4095U) & ~4095U;
    if (aligned_off > dev->shm_size || aligned_sz > (dev->shm_size - aligned_off)) {
        return -ENOMEM;
    }
    memset(dev->shm_base + aligned_off, 0, aligned_sz);
    dev->shm_bump = aligned_off + aligned_sz;
    *out_off = aligned_off;
    *out_iova = UNCP_HOST_IOVA_BASE + (uint64_t)aligned_off;
    return 0;
}

/** @brief Read 32-bit or 64-bit BAR0 register. */
static uint64_t bar0_read(struct uncp_device *dev, uint64_t off, uint32_t size) {
    struct uncp_ipc_resp resp;
    if (ipc_call(dev, UNCP_IPC_BAR0_READ, size, off, 0ULL, -1, &resp) != 0) {
        return 0ULL;
    }
    return resp.value;
}

/** @brief Write 32-bit or 64-bit BAR0 register. */
static void bar0_write(struct uncp_device *dev, uint64_t off, uint64_t val, uint32_t size) {
    struct uncp_ipc_resp resp;
    ipc_call(dev, UNCP_IPC_BAR0_WRITE, size, off, val, -1, &resp);
}

/** @brief Read 32-bit PCIe config space dword. */
static uint32_t cfg_read32(struct uncp_device *dev, uint32_t off) {
    struct uncp_ipc_resp resp;
    if (ipc_call(dev, UNCP_IPC_CFG_READ, 4U, off, 0ULL, -1, &resp) != 0) {
        return 0xFFFFFFFFU;
    }
    return (uint32_t)resp.value;
}

/** @brief Submit an SQE on Admin (0) or I/O (1) queue and consume its CQE with release/acquire fences. */
static int submit_and_wait(
    struct uncp_device *dev,
    uint16_t sq_id,
    const struct uncp_sqe *in_sqe,
    struct uncp_cmd_result *out_res
) {
    struct uncp_host_queue *q = &dev->queues[sq_id];
    struct uncp_sqe sqe = *in_sqe;
    struct uncp_sqe *sq_ring = (struct uncp_sqe *)(dev->shm_base + q->sq_shm_off);
    volatile struct uncp_cqe *cq_ring = (volatile struct uncp_cqe *)(dev->shm_base + q->cq_shm_off);
    uint16_t cid = dev->next_cid++;
    uint32_t next_tail = (q->sq_tail + 1U) % q->depth;
    uint64_t db_sq = UNCP_REG_DOORBELL_BASE + (2ULL * sq_id) * (4ULL << dev->dstrd);
    uint64_t db_cq = UNCP_REG_DOORBELL_BASE + (2ULL * sq_id + 1ULL) * (4ULL << dev->dstrd);
    volatile struct uncp_cqe *cqe;
    uint16_t status;

    if (dev->next_cid == 0U) {
        dev->next_cid = 1U;
    }
    sqe.cid = cid;
    sq_ring[q->sq_tail] = sqe;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    q->sq_tail = next_tail;
    bar0_write(dev, db_sq, next_tail, 4U);

    cqe = &cq_ring[q->cq_head];
    status = cqe->status;
    if ((status & 1U) != q->cq_phase) {
        return -ETIMEDOUT;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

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
    bar0_write(dev, db_cq, q->cq_head, 4U);
    return (uncp_cqe_sct(status) == 0U && uncp_cqe_sc(status) == 0U) ? 0 : -EIO;
}

struct uncp_device *uncp_open_ipc(const char *socket_path, uint32_t io_depth) {
    struct uncp_device *dev;
    struct sockaddr_un addr;
    struct uncp_ipc_resp resp;
    uint32_t class_reg;
    uint32_t vsec_magic;
    uint32_t vsec_ver;
    uint64_t cap;
    uint32_t admin_depth = 16U;
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    if (socket_path == NULL || io_depth < 2U) {
        return NULL;
    }
    dev = (struct uncp_device *)calloc(1U, sizeof(*dev));
    if (dev == NULL) {
        return NULL;
    }
    dev->next_cid = 1U;
    dev->sock_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (dev->sock_fd < 0) {
        free(dev);
        return NULL;
    }
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", socket_path);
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
        close(dev->shm_fd);
        close(dev->sock_fd);
        free(dev);
        return NULL;
    }

    if (ipc_call(dev, UNCP_IPC_INIT_SHM, 0U, UNCP_HOST_IOVA_BASE, dev->shm_size, dev->shm_fd, &resp) != 0) {
        uncp_close(dev);
        return NULL;
    }

    class_reg = cfg_read32(dev, 0x08U);
    vsec_magic = cfg_read32(dev, 0x108U);
    vsec_ver = cfg_read32(dev, 0x10CU);
    if ((class_reg >> 8U) != UNCP_PCIE_CLASS_ACCEL || vsec_magic != UNCP_VSEC_MAGIC
        || (vsec_ver >> 8U) != (UNCP_SPEC_VERSION_0_2 >> 8U)) {
        uncp_close(dev);
        return NULL;
    }

    cap = bar0_read(dev, UNCP_REG_CAP, 8U);
    dev->dstrd = (uint32_t)((cap >> 32U) & 0xFU);

    dev->queues[0].depth = admin_depth;
    dev->queues[0].cq_phase = 1U;
    if (host_dma_alloc(dev, admin_depth * 64U, &dev->queues[0].sq_shm_off, &dev->queues[0].sq_iova) != 0
        || host_dma_alloc(dev, admin_depth * 16U, &dev->queues[0].cq_shm_off, &dev->queues[0].cq_iova) != 0) {
        uncp_close(dev);
        return NULL;
    }

    bar0_write(dev, UNCP_REG_CC, 0ULL, 4U);
    (void)bar0_read(dev, UNCP_REG_CSTS, 4U);
    bar0_write(dev, UNCP_REG_AQA, ((uint64_t)(admin_depth - 1U) << 16U) | (admin_depth - 1U), 4U);
    bar0_write(dev, UNCP_REG_ASQ, dev->queues[0].sq_iova, 8U);
    bar0_write(dev, UNCP_REG_ACQ, dev->queues[0].cq_iova, 8U);
    bar0_write(
        dev,
        UNCP_REG_CC,
        UNCP_CC_EN | (6ULL << UNCP_CC_IOSQES_SHIFT) | (4ULL << UNCP_CC_IOCQES_SHIFT),
        4U
    );
    if ((bar0_read(dev, UNCP_REG_CSTS, 4U) & UNCP_CSTS_RDY) == 0ULL) {
        uncp_close(dev);
        return NULL;
    }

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
    sqe.cdw10 = ((io_depth - 1U) << 16U) | 1U;
    sqe.cdw11 = (1U << 16U) | (1U << 1U) | 1U;
    if (submit_and_wait(dev, 0U, &sqe, &res) != 0) {
        uncp_close(dev);
        return NULL;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_SQ;
    sqe.dst_handle = dev->queues[1].sq_iova;
    sqe.cdw10 = ((io_depth - 1U) << 16U) | 1U;
    sqe.cdw11 = (1U << 16U) | 1U;
    if (submit_and_wait(dev, 0U, &sqe, &res) != 0) {
        uncp_close(dev);
        return NULL;
    }

    return dev;
}

void uncp_close(struct uncp_device *dev) {
    if (dev == NULL) {
        return;
    }
    if (dev->sock_fd >= 0) {
        bar0_write(dev, UNCP_REG_CC, 0ULL, 4U);
        (void)bar0_read(dev, UNCP_REG_CSTS, 4U);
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

void uncp_query_stats(struct uncp_device *dev, uint32_t *ctxs, uint32_t *handles, uint64_t *bytes) {
    struct uncp_ipc_resp resp;
    if (ipc_call(dev, UNCP_IPC_STATS, 0U, 0ULL, 0ULL, -1, &resp) == 0) {
        if (ctxs != NULL) {
            *ctxs = resp.ctx_count;
        }
        if (handles != NULL) {
            *handles = resp.handle_count;
        }
        if (bytes != NULL) {
            *bytes = resp.allocated_bytes;
        }
    }
}

int uncp_identify(struct uncp_device *dev, struct uncp_identify *out_id) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    size_t off;
    uint64_t iova;
    size_t saved_bump = dev->shm_bump;
    int rc;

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

int uncp_create_ctx(struct uncp_device *dev, uint32_t *out_ctx_id) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
    rc = submit_and_wait(dev, 0U, &sqe, &res);
    if (rc == 0 && out_ctx_id != NULL) {
        *out_ctx_id = (uint32_t)res.value;
    }
    return rc;
}

int uncp_destroy_ctx(struct uncp_device *dev, uint32_t ctx_id) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_DESTROY_CTX;
    sqe.cdw10 = ctx_id;
    return submit_and_wait(dev, 0U, &sqe, &res);
}

int uncp_mem_alloc(struct uncp_device *dev, uint32_t ctx_id, uint64_t size, uint64_t *out_handle) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;
    int rc;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.ctx_id = ctx_id;
    sqe.length = size;
    rc = submit_and_wait(dev, 1U, &sqe, &res);
    if (rc == 0 && out_handle != NULL) {
        *out_handle = res.value;
    }
    return rc;
}

int uncp_mem_free(struct uncp_device *dev, uint32_t ctx_id, uint64_t handle) {
    struct uncp_sqe sqe;
    struct uncp_cmd_result res;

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
    size_t saved_bump = dev->shm_bump;
    int rc;

    if (host_dma_alloc(dev, (size_t)len, &off, &iova) != 0) {
        return -ENOMEM;
    }
    memcpy(dev->shm_base + off, host_src, (size_t)len);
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
    size_t saved_bump = dev->shm_bump;
    int rc;

    if (host_dma_alloc(dev, (size_t)len, &off, &iova) != 0) {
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
    if (rc == 0) {
        memcpy(host_dst, dev->shm_base + off, (size_t)len);
    }
    dev->shm_bump = saved_bump;
    return rc;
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
    sqe.cdw13 = (UNCP_DTYPE_FP32 << 24U)
                | (UNCP_DTYPE_FP32 << 16U)
                | (UNCP_DTYPE_FP32 << 8U)
                | UNCP_DTYPE_FP32;
    sqe.cdw14 = alpha_bits;
    sqe.cdw15 = flags;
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
