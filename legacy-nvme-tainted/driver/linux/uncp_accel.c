// SPDX-License-Identifier: GPL-2.0-only
/**
 * @file uncp_accel.c
 * @brief Production Linux 6.8 PCIe + DRM Compute Accel driver for UNCP v0.3.
 */

#include <drm/drm_accel.h>
#include <drm/drm_drv.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>
#include <drm/drm_gem_shmem_helper.h>
#include <drm/drm_ioctl.h>
#include <drm/drm_syncobj.h>
#include <drm/uncp_drm.h>
#include <linux/atomic.h>
#include <linux/completion.h>
#include <linux/dma-fence.h>
#include <linux/dma-mapping.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/iopoll.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/uaccess.h>
#include <linux/wait.h>

#include "uncp_abi.h"
#include "uncp_ioctl_validate.h"

#define UNCP_ADMIN_DEPTH          32U
#define UNCP_IO_DEPTH             64U
#define UNCP_NUM_QUEUES           2U
#define UNCP_MAX_CONTEXTS         64U
#define UNCP_MAX_TRACKED_GRAPHS   128U
#define UNCP_MAX_INFLIGHT             64U
#define UNCP_SGL_BUF_BYTES            (UNCP_DRM_MAX_SGL_DESCS * sizeof(struct uncp_sgl_desc))
#define UNCP_QUERY_OP_SUPPORT_RSVD_MASK 0x00000000FFFFFFE0ULL

struct uncp_kdev;

/** @brief Per-command completion waiter paired with an optional dma_fence. */
struct uncp_pending_req {
    bool               active;
    uint16_t           qid;
    uint16_t           cid;
    int                err;
    uint64_t           seq;
    struct uncp_cqe    cqe;
    struct completion  done;
    struct dma_fence  *fence;
};

/** @brief Driver dma_fence wrapper signaled from the MSI-X/IRQ completion path. */
struct uncp_hw_fence {
    struct dma_fence base;
    spinlock_t       lock;
};

/** @brief Tracked compiled graph handle owned by a DRM file descriptor. */
struct uncp_graph_entry {
    bool     active;
    uint32_t ctx_id;
    uint64_t graph_handle;
};

/** @brief Per-file-descriptor context and graph ownership tracking. */
struct uncp_file_priv {
    struct mutex            lock;
    bool                    owns_ctx[UNCP_MAX_CONTEXTS];
    uint32_t                ctx_ids[UNCP_MAX_CONTEXTS];
    struct uncp_graph_entry graphs[UNCP_MAX_TRACKED_GRAPHS];
};

/** @brief Device-wide context-to-owner table preventing cross-FD access. */
struct uncp_ctx_owner {
    bool                   active;
    uint32_t               ctx_id;
    struct uncp_file_priv *owner;
};

/** @brief Per-queue DMA ring metadata. */
struct uncp_kqueue {
    bool             active;
    uint32_t         depth;
    uint32_t         sq_tail;
    uint32_t         cq_head;
    uint8_t          cq_phase;
    struct uncp_sqe *sq;
    struct uncp_cqe *cq;
    dma_addr_t       sq_dma;
    dma_addr_t       cq_dma;
};

/** @brief Per-device kernel state for UNCP v0.3 PCIe accelerator. */
struct uncp_kdev {
    struct drm_device       drm;
    struct pci_dev         *pdev;
    void __iomem           *bar0;
    atomic_t                dead;
    atomic_t                quiesced;
    uint32_t                spec_version;
    uint32_t                transport_caps;
    int                     num_irqs;
    struct mutex            q_lock[UNCP_NUM_QUEUES];
    struct mutex            sgl_lock;
    struct mutex            admin_buf_lock;
    struct mutex            ctx_lock;
    spinlock_t              req_lock;
    struct uncp_kqueue      q[UNCP_NUM_QUEUES];
    uint16_t                next_cid;
    uint64_t                next_seq;
    uint64_t                completed_seq;
    uint64_t                fence_ctx;
    wait_queue_head_t       seq_wq;
    struct uncp_pending_req *inflight[UNCP_MAX_INFLIGHT];
    struct uncp_ctx_owner   ctx_owners[UNCP_MAX_CONTEXTS];
    struct uncp_sgl_desc   *sgl_buf;
    dma_addr_t              sgl_dma;
    struct uncp_identify   *id_buf;
    dma_addr_t              id_dma;
    struct uncp_op_cap_desc *cap_buf;
    dma_addr_t              cap_dma;
    atomic_t                active_dma_mappings;
    atomic64_t              sgl_chunks_submitted;
    atomic64_t              irq_count;
    atomic64_t              drained_irqs;
    atomic64_t              post_quiesce_irqs;
};

/** @brief Return driver name for dma_fence trace reporting. */
static const char *uncp_fence_driver_name(struct dma_fence *fence) {
    return "uncp";
}

/** @brief Return timeline name for dma_fence trace reporting. */
static const char *uncp_fence_timeline_name(struct dma_fence *fence) {
    return "uncp_io_sq1";
}

static const struct dma_fence_ops uncp_fence_ops = {
    .get_driver_name   = uncp_fence_driver_name,
    .get_timeline_name = uncp_fence_timeline_name,
};

/** @brief Allocate and initialize an unsignaled dma_fence on an explicit fence context. */
static struct dma_fence *uncp_create_fence_on_ctx(uint64_t fence_ctx, uint64_t seq) {
    struct uncp_hw_fence *hf;

    hf = kzalloc(sizeof(*hf), GFP_KERNEL);
    if (!hf) {
        return NULL;
    }
    spin_lock_init(&hf->lock);
    dma_fence_init(&hf->base, &uncp_fence_ops, &hf->lock, fence_ctx, seq);
    return &hf->base;
}

/** @brief Map UNCP completion queue (SCT, SC) into a Linux negative errno. */
static int uncp_cqe_to_errno(uint8_t sct, uint8_t sc) {
    if (sct == UNCP_SCT_GENERIC) {
        switch (sc) {
        case UNCP_SC_SUCCESS:
            return 0;
        case UNCP_SC_INVALID_OPCODE:
            return -ENOTSUPP;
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
            return -ENOTSUPP;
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

/** @brief Complete all in-flight waiters with err during removal/teardown and return aborted count. */
static uint32_t uncp_abort_all_inflight(struct uncp_kdev *uk, int err) {
    unsigned long flags;
    uint32_t aborted = 0U;
    uint32_t i;

    spin_lock_irqsave(&uk->req_lock, flags);
    for (i = 0U; i < UNCP_MAX_INFLIGHT; ++i) {
        struct uncp_pending_req *req = uk->inflight[i];
        if (!req || !req->active) {
            continue;
        }
        req->active = false;
        req->err = err;
        if (req->fence) {
            dma_fence_set_error(req->fence, err);
            dma_fence_signal(req->fence);
        }
        complete(&req->done);
        uk->inflight[i] = NULL;
        aborted += 1U;
    }
    spin_unlock_irqrestore(&uk->req_lock, flags);
    wake_up_all(&uk->seq_wq);
    return aborted;
}

/** @brief Reap completed CQEs from one queue under req_lock. */
static bool uncp_reap_cq_locked(struct uncp_kdev *uk, uint16_t qid) {
    struct uncp_kqueue *kq = &uk->q[qid];
    bool reaped = false;

    if (!kq->active || !kq->cq) {
        return false;
    }

    for (;;) {
        volatile struct uncp_cqe *cqe = &kq->cq[kq->cq_head];
        uint16_t status = READ_ONCE(cqe->status);
        struct uncp_cqe snap;
        uint32_t i;

        if ((status & 1U) != kq->cq_phase) {
            break;
        }
        dma_rmb();
        snap.result = READ_ONCE(cqe->result);
        snap.sq_head = READ_ONCE(cqe->sq_head);
        snap.sq_id = READ_ONCE(cqe->sq_id);
        snap.cid = READ_ONCE(cqe->cid);
        snap.status = status;

        for (i = 0U; i < UNCP_MAX_INFLIGHT; ++i) {
            struct uncp_pending_req *req = uk->inflight[i];
            if (!req || !req->active) {
                continue;
            }
            if (req->qid == qid && req->cid == snap.cid) {
                uint8_t sct = uncp_cqe_sct(snap.status);
                uint8_t sc = uncp_cqe_sc(snap.status);
                int cerr = uncp_cqe_to_errno(sct, sc);

                req->cqe = snap;
                req->err = cerr;
                req->active = false;
                if (qid == 1U && req->seq > uk->completed_seq) {
                    uk->completed_seq = req->seq;
                }
                if (req->fence) {
                    if (cerr != 0) {
                        dma_fence_set_error(req->fence, cerr);
                    }
                    dma_fence_signal(req->fence);
                }
                complete(&req->done);
                uk->inflight[i] = NULL;
                break;
            }
        }

        kq->cq_head = (kq->cq_head + 1U) % kq->depth;
        if (kq->cq_head == 0U) {
            kq->cq_phase ^= 1U;
        }
        reaped = true;
    }

    if (reaped) {
        writel(kq->cq_head, uk->bar0 + UNCP_REG_DOORBELL_BASE + (2U * qid + 1U) * 4U);
    }
    return reaped;
}

/** @brief IRQ handler respecting Q0.4 UNCP_DEV_DEAD state before touching BAR0 or CQ rings. */
static irqreturn_t uncp_irq_handler(int irq, void *opaque) {
    struct uncp_kdev *uk = opaque;
    unsigned long flags;
    bool handled = false;

    if (atomic_read(&uk->quiesced) != 0) {
        atomic64_inc(&uk->post_quiesce_irqs);
        return IRQ_NONE;
    }
    if (atomic_read(&uk->dead) != 0) {
        atomic64_inc(&uk->drained_irqs);
        return IRQ_NONE;
    }

    spin_lock_irqsave(&uk->req_lock, flags);
    if (atomic_read(&uk->dead) == 0) {
        handled |= uncp_reap_cq_locked(uk, 0U);
        handled |= uncp_reap_cq_locked(uk, 1U);
    } else if (atomic_read(&uk->quiesced) != 0) {
        atomic64_inc(&uk->post_quiesce_irqs);
    } else {
        atomic64_inc(&uk->drained_irqs);
    }
    spin_unlock_irqrestore(&uk->req_lock, flags);

    if (handled) {
        atomic64_inc(&uk->irq_count);
        wake_up_all(&uk->seq_wq);
        return IRQ_HANDLED;
    }
    return IRQ_NONE;
}

/** @brief Submit one SQE on Admin (0) or I/O (1) queue with explicit interruptibility control. */
static int uncp_submit_wait_mode(
    struct uncp_kdev *uk,
    uint16_t qid,
    const struct uncp_sqe *in_sqe,
    uint32_t timeout_ms,
    struct drm_syncobj *syncobj,
    bool *out_syncobj_attached,
    struct uncp_cqe *out_cqe,
    uint64_t *out_seq,
    bool interruptible
) {
    struct uncp_kqueue *kq;
    struct uncp_pending_req *req;
    struct uncp_hw_fence *hf = NULL;
    struct dma_fence *fence = NULL;
    unsigned long flags;
    long wait_rc;
    uint32_t next_tail;
    uint32_t slot;
    uint32_t i;
    int rc = 0;

    if (out_syncobj_attached) {
        *out_syncobj_attached = false;
    }
    if (qid >= UNCP_NUM_QUEUES || !in_sqe) {
        return -EINVAL;
    }
    if (timeout_ms == 0U) {
        timeout_ms = UNCP_DRM_DEFAULT_TIMEOUT;
    }

    req = kzalloc(sizeof(*req), GFP_KERNEL);
    if (!req) {
        return -ENOMEM;
    }
    init_completion(&req->done);
    if (syncobj) {
        hf = kzalloc(sizeof(*hf), GFP_KERNEL);
        if (!hf) {
            kfree(req);
            return -ENOMEM;
        }
        spin_lock_init(&hf->lock);
    }

    if (interruptible) {
        if (mutex_lock_interruptible(&uk->q_lock[qid]) != 0) {
            kfree(hf);
            kfree(req);
            return -ERESTARTSYS;
        }
    } else {
        mutex_lock(&uk->q_lock[qid]);
    }

    kq = &uk->q[qid];
    if (atomic_read(&uk->dead) != 0 || !kq->active || !kq->sq) {
        mutex_unlock(&uk->q_lock[qid]);
        kfree(hf);
        kfree(req);
        return -ENODEV;
    }

    spin_lock_irqsave(&uk->req_lock, flags);
    if (atomic_read(&uk->dead) != 0) {
        spin_unlock_irqrestore(&uk->req_lock, flags);
        mutex_unlock(&uk->q_lock[qid]);
        kfree(hf);
        kfree(req);
        return -ENODEV;
    }
    slot = UNCP_MAX_INFLIGHT;
    for (i = 0U; i < UNCP_MAX_INFLIGHT; ++i) {
        if (!uk->inflight[i]) {
            slot = i;
            break;
        }
    }
    if (slot == UNCP_MAX_INFLIGHT) {
        spin_unlock_irqrestore(&uk->req_lock, flags);
        mutex_unlock(&uk->q_lock[qid]);
        kfree(hf);
        kfree(req);
        return -EBUSY;
    }

    uk->next_cid += 1U;
    if (uk->next_cid == 0U) {
        uk->next_cid = 1U;
    }
    req->active = true;
    req->qid = qid;
    req->cid = uk->next_cid;
    if (qid == 1U) {
        uk->next_seq += 1U;
        req->seq = uk->next_seq;
    }
    if (hf) {
        dma_fence_init(&hf->base, &uncp_fence_ops, &hf->lock, uk->fence_ctx, req->seq);
        fence = &hf->base;
        dma_fence_get(fence);
        req->fence = fence;
    }
    uk->inflight[slot] = req;
    spin_unlock_irqrestore(&uk->req_lock, flags);

    if (syncobj && fence) {
        drm_syncobj_replace_fence(syncobj, fence);
        if (out_syncobj_attached) {
            *out_syncobj_attached = true;
        }
    }

    next_tail = (kq->sq_tail + 1U) % kq->depth;
    kq->sq[kq->sq_tail] = *in_sqe;
    kq->sq[kq->sq_tail].cid = req->cid;
    dma_wmb();

    if (atomic_read(&uk->dead) != 0) {
        spin_lock_irqsave(&uk->req_lock, flags);
        if (uk->inflight[slot] == req) {
            uk->inflight[slot] = NULL;
            req->active = false;
            if (req->fence) {
                dma_fence_set_error(req->fence, -ENODEV);
                dma_fence_signal(req->fence);
            }
        }
        spin_unlock_irqrestore(&uk->req_lock, flags);
        if (fence) {
            dma_fence_put(fence);
            dma_fence_put(fence);
        }
        mutex_unlock(&uk->q_lock[qid]);
        kfree(req);
        return -ENODEV;
    }

    writel(next_tail, uk->bar0 + UNCP_REG_DOORBELL_BASE + (2U * qid) * 4U);
    kq->sq_tail = next_tail;

    if (interruptible) {
        wait_rc = wait_for_completion_interruptible_timeout(&req->done, msecs_to_jiffies(timeout_ms));
        if (wait_rc < 0) {
            if (atomic_read(&uk->dead) == 0) {
                wait_rc = wait_for_completion_timeout(&req->done, msecs_to_jiffies(2000U));
            } else {
                wait_rc = 0;
            }
        }
    } else {
        wait_rc = wait_for_completion_timeout(&req->done, msecs_to_jiffies(timeout_ms));
    }

    spin_lock_irqsave(&uk->req_lock, flags);
    if (req->active) {
        req->active = false;
        if (uk->inflight[slot] == req) {
            uk->inflight[slot] = NULL;
        }
        rc = (atomic_read(&uk->dead) != 0) ? -ENODEV : -ETIMEDOUT;
        if (req->fence) {
            dma_fence_set_error(req->fence, rc);
            dma_fence_signal(req->fence);
        }
    } else {
        rc = req->err;
        if (out_cqe) {
            *out_cqe = req->cqe;
        }
        if (out_seq) {
            *out_seq = req->seq;
        }
    }
    spin_unlock_irqrestore(&uk->req_lock, flags);

    if (fence) {
        dma_fence_put(fence);
        dma_fence_put(fence);
    }
    mutex_unlock(&uk->q_lock[qid]);
    kfree(req);
    return rc;
}

/** @brief Interruptible wrapper for submitting one SQE on Admin (0) or I/O (1) queue. */
static int uncp_submit_wait(
    struct uncp_kdev *uk,
    uint16_t qid,
    const struct uncp_sqe *in_sqe,
    uint32_t timeout_ms,
    struct drm_syncobj *syncobj,
    bool *out_syncobj_attached,
    struct uncp_cqe *out_cqe,
    uint64_t *out_seq
) {
    return uncp_submit_wait_mode(uk, qid, in_sqe, timeout_ms, syncobj, out_syncobj_attached, out_cqe, out_seq, true);
}

/** @brief Validate ownership of ctx_id by file_priv, distinguishing -ENOENT vs -EPERM. */
static int uncp_check_ctx_owner(
    struct uncp_kdev *uk,
    struct uncp_file_priv *fp,
    uint32_t ctx_id
) {
    uint32_t i;
    int rc = -ENOENT;

    if (ctx_id == 0U) {
        return -EINVAL;
    }
    mutex_lock(&uk->ctx_lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (uk->ctx_owners[i].active && uk->ctx_owners[i].ctx_id == ctx_id) {
            rc = (uk->ctx_owners[i].owner == fp) ? 0 : -EPERM;
            break;
        }
    }
    mutex_unlock(&uk->ctx_lock);
    return rc;
}

/** @brief Record a compiled graph handle on file_priv for postclose reclamation. */
static void uncp_track_graph(struct uncp_file_priv *fp, uint32_t ctx_id, uint64_t graph_handle) {
    uint32_t i;

    mutex_lock(&fp->lock);
    for (i = 0U; i < UNCP_MAX_TRACKED_GRAPHS; ++i) {
        if (!fp->graphs[i].active) {
            fp->graphs[i].active = true;
            fp->graphs[i].ctx_id = ctx_id;
            fp->graphs[i].graph_handle = graph_handle;
            break;
        }
    }
    mutex_unlock(&fp->lock);
}

/** @brief Remove a destroyed graph handle from file_priv tracking. */
static void uncp_untrack_graph(struct uncp_file_priv *fp, uint32_t ctx_id, uint64_t graph_handle) {
    uint32_t i;

    mutex_lock(&fp->lock);
    for (i = 0U; i < UNCP_MAX_TRACKED_GRAPHS; ++i) {
        if (fp->graphs[i].active
            && fp->graphs[i].ctx_id == ctx_id
            && fp->graphs[i].graph_handle == graph_handle) {
            fp->graphs[i].active = false;
            fp->graphs[i].ctx_id = 0U;
            fp->graphs[i].graph_handle = 0ULL;
            break;
        }
    }
    mutex_unlock(&fp->lock);
}

/** @brief Release a ctx_id from both global ownership table and file_priv. */
static void uncp_remove_ctx_owner(
    struct uncp_kdev *uk,
    struct uncp_file_priv *fp,
    uint32_t ctx_id
) {
    uint32_t i;

    mutex_lock(&uk->ctx_lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (uk->ctx_owners[i].active && uk->ctx_owners[i].ctx_id == ctx_id) {
            uk->ctx_owners[i].active = false;
            uk->ctx_owners[i].ctx_id = 0U;
            uk->ctx_owners[i].owner = NULL;
            break;
        }
    }
    mutex_unlock(&uk->ctx_lock);

    mutex_lock(&fp->lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (fp->owns_ctx[i] && fp->ctx_ids[i] == ctx_id) {
            fp->owns_ctx[i] = false;
            fp->ctx_ids[i] = 0U;
            break;
        }
    }
    mutex_unlock(&fp->lock);
}

/** @brief Execute a chunked/coalesced SGL DMA submission for H2D, D2H, GRAPH_COMPILE, or GRAPH_EXEC. */
static int uncp_submit_with_bo(
    struct uncp_kdev *uk,
    struct drm_file *drm_file,
    const struct drm_uncp_submit *args,
    const struct uncp_sqe *base_sqe,
    const struct uncp_submit_plan *plan,
    struct drm_syncobj *syncobj,
    bool *out_syncobj_attached,
    struct uncp_cqe *out_cqe,
    uint64_t *out_seq,
    uint32_t *out_chunks
) {
    struct drm_gem_object *gem_obj;
    struct drm_gem_shmem_object *shmem;
    struct sg_table *sgt = NULL;
    struct scatterlist *sg;
    enum dma_data_direction dir;
    uint64_t skip;
    uint64_t remaining;
    uint64_t dev_off;
    uint32_t desc_count = 0U;
    uint64_t chunk_bytes = 0ULL;
    uint32_t chunks_used = 0U;
    bool chunkable;
    bool mapped = false;
    bool pinned = false;
    unsigned int i;
    int rc;

    gem_obj = drm_gem_object_lookup(drm_file, args->bo_handle);
    if (!gem_obj) {
        return -ENOENT;
    }

    rc = uncp_validate_submit_args(
        base_sqe, args->bo_handle, args->bo_offset, (uint64_t)gem_obj->size,
        args->flags, args->timeout_ms, &(struct uncp_submit_plan){ 0 }
    );
    if (rc != 0) {
        drm_gem_object_put(gem_obj);
        return rc;
    }

    shmem = to_drm_gem_shmem_obj(gem_obj);
    rc = drm_gem_shmem_pin(shmem);
    if (rc != 0) {
        drm_gem_object_put(gem_obj);
        return rc;
    }
    pinned = true;

    sgt = drm_gem_shmem_get_sg_table(shmem);
    if (IS_ERR(sgt)) {
        rc = PTR_ERR(sgt);
        sgt = NULL;
        goto out_unpin;
    }

    dir = plan->dma_to_device ? DMA_TO_DEVICE : DMA_FROM_DEVICE;
    rc = dma_map_sgtable(&uk->pdev->dev, sgt, dir, 0);
    if (rc != 0) {
        goto out_free_sgt;
    }
    mapped = true;
    atomic_inc(&uk->active_dma_mappings);

    rc = mutex_lock_interruptible(&uk->sgl_lock);
    if (rc != 0) {
        goto out_unmap;
    }
    if (atomic_read(&uk->dead) != 0) {
        rc = -ENODEV;
        goto out_unlock_sgl;
    }

    chunkable = (plan->dma_kind == UNCP_DMA_H2D_CHUNKABLE || plan->dma_kind == UNCP_DMA_D2H_CHUNKABLE);
    skip = args->bo_offset;
    remaining = base_sqe->length;
    dev_off = base_sqe->param_addr;

    for_each_sgtable_dma_sg(sgt, sg, i) {
        dma_addr_t addr = sg_dma_address(sg);
        uint64_t len = (uint64_t)sg_dma_len(sg);

        if (remaining == 0ULL) {
            break;
        }
        if (skip >= len) {
            skip -= len;
            continue;
        }
        addr += skip;
        len -= skip;
        skip = 0ULL;
        if (len > remaining) {
            len = remaining;
        }

        while (len > 0ULL) {
            uint64_t take = len > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : len;
            bool coalesced = false;

            if (desc_count > 0U) {
                struct uncp_sgl_desc *prev = &uk->sgl_buf[desc_count - 1U];
                uint64_t prev_end = prev->addr + (uint64_t)prev->length;
                if (prev_end == (uint64_t)addr && ((uint64_t)prev->length + take) <= 0xFFFFFFFFULL) {
                    prev->length += (uint32_t)take;
                    coalesced = true;
                }
            }

            if (!coalesced) {
                if (desc_count >= UNCP_DRM_MAX_SGL_DESCS) {
                    struct uncp_sqe sub_sqe = *base_sqe;
                    if (!chunkable) {
                        rc = -E2BIG;
                        goto out_unlock_sgl;
                    }
                    uk->sgl_buf[desc_count - 1U].type_sub = 0x08U;
                    if (plan->dma_kind == UNCP_DMA_H2D_CHUNKABLE) {
                        sub_sqe.flags |= UNCP_SQE_FLAG_SRC_SGL;
                        sub_sqe.src_handle = (uint64_t)uk->sgl_dma;
                    } else {
                        sub_sqe.flags |= UNCP_SQE_FLAG_DST_SGL;
                        sub_sqe.dst_handle = (uint64_t)uk->sgl_dma;
                    }
                    sub_sqe.param_addr = dev_off;
                    sub_sqe.length = chunk_bytes;
                    dma_wmb();
                    chunks_used += 1U;
                    atomic64_inc(&uk->sgl_chunks_submitted);
                    rc = uncp_submit_wait(uk, 1U, &sub_sqe, args->timeout_ms, NULL, NULL, out_cqe, out_seq);
                    if (rc != 0) {
                        goto out_unlock_sgl;
                    }
                    dev_off += chunk_bytes;
                    desc_count = 0U;
                    chunk_bytes = 0ULL;
                }
                memset(&uk->sgl_buf[desc_count], 0, sizeof(struct uncp_sgl_desc));
                uk->sgl_buf[desc_count].addr = (uint64_t)addr;
                uk->sgl_buf[desc_count].length = (uint32_t)take;
                uk->sgl_buf[desc_count].type_sub = 0x00U;
                desc_count += 1U;
            }

            chunk_bytes += take;
            addr += take;
            len -= take;
            remaining -= take;
        }
    }

    if (remaining != 0ULL) {
        rc = -EIO;
        goto out_unlock_sgl;
    }

    if (desc_count > 0U) {
        struct uncp_sqe sub_sqe = *base_sqe;
        uk->sgl_buf[desc_count - 1U].type_sub = 0x08U;
        if (plan->dma_kind == UNCP_DMA_H2D_CHUNKABLE) {
            sub_sqe.flags |= UNCP_SQE_FLAG_SRC_SGL;
            sub_sqe.src_handle = (uint64_t)uk->sgl_dma;
            sub_sqe.param_addr = dev_off;
        } else if (plan->dma_kind == UNCP_DMA_D2H_CHUNKABLE) {
            sub_sqe.flags |= UNCP_SQE_FLAG_DST_SGL;
            sub_sqe.dst_handle = (uint64_t)uk->sgl_dma;
            sub_sqe.param_addr = dev_off;
        } else if (plan->dma_kind == UNCP_DMA_GRAPH_COMPILE_H2D) {
            sub_sqe.flags |= UNCP_SQE_FLAG_SRC_SGL;
            sub_sqe.src_handle = (uint64_t)uk->sgl_dma;
        } else {
            sub_sqe.flags |= UNCP_SQE_FLAG_SGL_IN_PARAM;
            sub_sqe.param_addr = (uint64_t)uk->sgl_dma;
        }
        sub_sqe.length = chunk_bytes;
        dma_wmb();
        chunks_used += 1U;
        atomic64_inc(&uk->sgl_chunks_submitted);
        rc = uncp_submit_wait(uk, 1U, &sub_sqe, args->timeout_ms, syncobj, out_syncobj_attached, out_cqe, out_seq);
    }

out_unlock_sgl:
    mutex_unlock(&uk->sgl_lock);
out_unmap:
    if (mapped) {
        dma_unmap_sgtable(&uk->pdev->dev, sgt, dir, 0);
        atomic_dec(&uk->active_dma_mappings);
    }
out_free_sgt:
    if (sgt) {
        sg_free_table(sgt);
        kfree(sgt);
    }
out_unpin:
    if (pinned) {
        drm_gem_shmem_unpin(shmem);
    }
    drm_gem_object_put(gem_obj);
    if (out_chunks) {
        *out_chunks = chunks_used;
    }
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_GET_INFO. */
static int uncp_ioctl_get_info(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct drm_uncp_get_info *args = data;
    uint32_t active_ctxs = 0U;
    uint32_t i;
    int idx;
    int rc = 0;

    (void)file_priv;
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    mutex_lock(&uk->ctx_lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (uk->ctx_owners[i].active) {
            active_ctxs += 1U;
        }
    }
    mutex_unlock(&uk->ctx_lock);

    args->spec_version = uk->spec_version;
    args->dev_gen = readl(uk->bar0 + UNCP_REG_DEV_GEN);
    args->transport_caps = uk->transport_caps;
    args->active_contexts = active_ctxs;
    args->active_dma_mappings = (uint32_t)atomic_read(&uk->active_dma_mappings);
    args->max_sgl_descs = UNCP_DRM_MAX_SGL_DESCS;
    args->sgl_chunks_submitted = (uint64_t)atomic64_read(&uk->sgl_chunks_submitted);
    args->irq_count = (uint64_t)atomic64_read(&uk->irq_count);

    if (args->identify_ptr != 0ULL) {
        struct uncp_sqe sqe;
        struct uncp_cqe cqe;
        rc = mutex_lock_interruptible(&uk->admin_buf_lock);
        if (rc == 0) {
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = UNCP_OP_ADMIN_IDENTIFY;
            sqe.dst_handle = (uint64_t)uk->id_dma;
            sqe.length = sizeof(struct uncp_identify);
            rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
            if (rc == 0) {
                if (copy_to_user((void __user *)(uintptr_t)args->identify_ptr, uk->id_buf, sizeof(struct uncp_identify)) != 0) {
                    rc = -EFAULT;
                }
            }
            mutex_unlock(&uk->admin_buf_lock);
        }
    }

    drm_dev_exit(idx);
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_BO_CREATE. */
static int uncp_ioctl_bo_create(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct drm_uncp_bo_create *args = data;
    struct drm_gem_shmem_object *shmem;
    uint64_t aligned;
    int idx;
    int rc;

    if (args->flags != 0U || args->size == 0ULL || args->size > UNCP_DRM_MAX_BO_SIZE) {
        return -EINVAL;
    }
    if (args->size > (U64_MAX - (PAGE_SIZE - 1ULL))) {
        return -EINVAL;
    }
    aligned = PAGE_ALIGN(args->size);
    if (aligned == 0ULL || aligned > UNCP_DRM_MAX_BO_SIZE) {
        return -EINVAL;
    }

    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    shmem = drm_gem_shmem_create(dev, (size_t)aligned);
    if (IS_ERR(shmem)) {
        rc = PTR_ERR(shmem);
        goto out;
    }

    rc = drm_gem_handle_create(file_priv, &shmem->base, &args->handle);
    drm_gem_object_put(&shmem->base);
    if (rc == 0) {
        args->aligned_size = aligned;
    }

out:
    drm_dev_exit(idx);
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_BO_MMAP_OFFSET. */
static int uncp_ioctl_bo_mmap_offset(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct drm_uncp_bo_mmap_offset *args = data;
    struct drm_gem_object *obj;
    int idx;
    int rc;

    if (args->handle == 0U || args->pad != 0U) {
        return -EINVAL;
    }
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    obj = drm_gem_object_lookup(file_priv, args->handle);
    if (!obj) {
        rc = -ENOENT;
        goto out;
    }
    rc = drm_gem_create_mmap_offset(obj);
    if (rc == 0) {
        args->offset = drm_vma_node_offset_addr(&obj->vma_node);
    }
    drm_gem_object_put(obj);

out:
    drm_dev_exit(idx);
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_CTX_CREATE. */
static int uncp_ioctl_ctx_create(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct uncp_file_priv *fp = file_priv->driver_priv;
    struct drm_uncp_ctx_create *args = data;
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    bool global_tracked = false;
    bool file_tracked = false;
    uint32_t i;
    int idx;
    int rc;

    if (args->flags != 0U) {
        return -EINVAL;
    }
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
    rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
    if (rc != 0) {
        goto out;
    }

    args->ctx_id = (uint32_t)cqe.result;

    mutex_lock(&uk->ctx_lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (!uk->ctx_owners[i].active) {
            uk->ctx_owners[i].active = true;
            uk->ctx_owners[i].ctx_id = args->ctx_id;
            uk->ctx_owners[i].owner = fp;
            global_tracked = true;
            break;
        }
    }
    mutex_unlock(&uk->ctx_lock);

    mutex_lock(&fp->lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (!fp->owns_ctx[i]) {
            fp->owns_ctx[i] = true;
            fp->ctx_ids[i] = args->ctx_id;
            file_tracked = true;
            break;
        }
    }
    mutex_unlock(&fp->lock);

    if (!global_tracked || !file_tracked) {
        uncp_remove_ctx_owner(uk, fp, args->ctx_id);
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = UNCP_OP_ADMIN_DESTROY_CTX;
        sqe.cdw10 = args->ctx_id;
        (void)uncp_submit_wait_mode(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL, false);
        args->ctx_id = 0U;
        rc = -ENOSPC;
    }

out:
    drm_dev_exit(idx);
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_CTX_DESTROY. */
static int uncp_ioctl_ctx_destroy(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct uncp_file_priv *fp = file_priv->driver_priv;
    struct drm_uncp_ctx_destroy *args = data;
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    uint32_t i;
    int idx;
    int rc;

    if (args->pad != 0U) {
        return -EINVAL;
    }
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    rc = uncp_check_ctx_owner(uk, fp, args->ctx_id);
    if (rc != 0) {
        goto out;
    }

    mutex_lock(&fp->lock);
    for (i = 0U; i < UNCP_MAX_TRACKED_GRAPHS; ++i) {
        if (fp->graphs[i].active && fp->graphs[i].ctx_id == args->ctx_id) {
            uint64_t gh = fp->graphs[i].graph_handle;
            fp->graphs[i].active = false;
            fp->graphs[i].ctx_id = 0U;
            fp->graphs[i].graph_handle = 0ULL;
            mutex_unlock(&fp->lock);
            memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = UNCP_OP_GRAPH_DESTROY;
            sqe.ctx_id = args->ctx_id;
            sqe.dst_handle = gh;
            (void)uncp_submit_wait(uk, 1U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
            mutex_lock(&fp->lock);
        }
    }
    mutex_unlock(&fp->lock);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_DESTROY_CTX;
    sqe.cdw10 = args->ctx_id;
    rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
    if (rc == 0) {
        uncp_remove_ctx_owner(uk, fp, args->ctx_id);
    }

out:
    drm_dev_exit(idx);
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_SUBMIT. */
static int uncp_ioctl_submit(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct uncp_file_priv *fp = file_priv->driver_priv;
    struct drm_uncp_submit *args = data;
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    struct uncp_submit_plan plan;
    struct drm_syncobj *syncobj = NULL;
    uint64_t seq = 0ULL;
    uint32_t chunks_used = 0U;
    int idx;
    int rc;

    if (args->pad != 0U) {
        return -EINVAL;
    }
    memcpy(&sqe, args->sqe, sizeof(sqe));
    rc = uncp_validate_submit_args(
        &sqe, args->bo_handle, args->bo_offset,
        args->bo_handle != 0U ? UNCP_DRM_MAX_BO_SIZE : 0ULL,
        args->flags, args->timeout_ms, &plan
    );
    if (rc != 0) {
        return rc;
    }

    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    if (plan.requires_ctx) {
        rc = uncp_check_ctx_owner(uk, fp, sqe.ctx_id);
        if (rc != 0) {
            goto out_exit;
        }
    }

    if (args->out_syncobj != 0U) {
        syncobj = drm_syncobj_find(file_priv, args->out_syncobj);
        if (!syncobj) {
            rc = -ENOENT;
            goto out_exit;
        }
    }

    bool syncobj_attached = false;

    memset(&cqe, 0, sizeof(cqe));
    if (plan.dma_kind != UNCP_DMA_NONE && sqe.length > 0ULL) {
        rc = uncp_submit_with_bo(
            uk, file_priv, args, &sqe, &plan, syncobj,
            &syncobj_attached, &cqe, &seq, &chunks_used
        );
    } else {
        rc = uncp_submit_wait(uk, 1U, &sqe, args->timeout_ms, syncobj, &syncobj_attached, &cqe, &seq);
    }

    if (rc != 0 && syncobj && !syncobj_attached) {
        struct dma_fence *err_fence;
        uint64_t err_ctx = dma_fence_context_alloc(1U);

        err_fence = uncp_create_fence_on_ctx(err_ctx, 1ULL);
        if (err_fence) {
            dma_fence_set_error(err_fence, rc);
            dma_fence_signal(err_fence);
            drm_syncobj_replace_fence(syncobj, err_fence);
            dma_fence_put(err_fence);
        }
    }

    if (rc == 0) {
        if (sqe.opcode == UNCP_OP_GRAPH_COMPILE && cqe.result != 0ULL) {
            uncp_track_graph(fp, sqe.ctx_id, cqe.result);
        } else if (sqe.opcode == UNCP_OP_GRAPH_DESTROY) {
            uncp_untrack_graph(fp, sqe.ctx_id, sqe.dst_handle);
        }
    }

    args->out_result = cqe.result;
    args->out_seq = seq;
    args->out_sct = uncp_cqe_sct(cqe.status);
    args->out_sc = uncp_cqe_sc(cqe.status);
    args->out_dnr = (uint8_t)((cqe.status >> 15U) & 0x1U);
    args->chunks_used = chunks_used;

    if (syncobj) {
        drm_syncobj_put(syncobj);
    }
out_exit:
    drm_dev_exit(idx);
    return rc;
}

/** @brief Read completed_seq safely under req_lock. */
static uint64_t uncp_read_completed_seq(struct uncp_kdev *uk) {
    unsigned long flags;
    uint64_t val;

    spin_lock_irqsave(&uk->req_lock, flags);
    val = uk->completed_seq;
    spin_unlock_irqrestore(&uk->req_lock, flags);
    return val;
}

/** @brief DRM ioctl handler: DRM_UNCP_WAIT. */
static int uncp_ioctl_wait(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct drm_uncp_wait *args = data;
    uint32_t timeout_ms;
    long wrc;
    int idx;

    (void)file_priv;
    if (args->flags != 0U || args->pad != 0U || args->timeout_ms > UNCP_DRM_MAX_TIMEOUT) {
        return -EINVAL;
    }
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    timeout_ms = args->timeout_ms == 0U ? UNCP_DRM_DEFAULT_TIMEOUT : args->timeout_ms;
    wrc = wait_event_interruptible_timeout(
        uk->seq_wq,
        atomic_read(&uk->dead) != 0 || uncp_read_completed_seq(uk) >= args->seq,
        msecs_to_jiffies(timeout_ms)
    );

    if (atomic_read(&uk->dead) != 0) {
        drm_dev_exit(idx);
        return -ENODEV;
    }
    if (wrc < 0) {
        drm_dev_exit(idx);
        return -ERESTARTSYS;
    }
    if (wrc == 0 && uncp_read_completed_seq(uk) < args->seq) {
        drm_dev_exit(idx);
        return -ETIMEDOUT;
    }

    args->status = 0U;
    drm_dev_exit(idx);
    return 0;
}

/** @brief DRM ioctl handler: DRM_UNCP_QUERY_OP_CAPS. */
static int uncp_ioctl_query_op_caps(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct drm_uncp_query_op_caps *args = data;
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    int idx;
    int rc;

    (void)file_priv;
    if (args->pad[0] != 0U || args->pad[1] != 0U) {
        return -EINVAL;
    }
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    rc = mutex_lock_interruptible(&uk->admin_buf_lock);
    if (rc != 0) {
        drm_dev_exit(idx);
        return rc;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_CAPS;
    sqe.dst_handle = (uint64_t)uk->cap_dma;
    sqe.length = sizeof(struct uncp_op_cap_desc);
    sqe.cdw10 = (uint32_t)args->opcode;
    sqe.cdw11 = (uint32_t)args->src_dt
                | ((uint32_t)args->dst_dt << 8U)
                | ((uint32_t)args->wt_dt << 16U)
                | ((uint32_t)args->acc_dt << 24U);
    sqe.cdw12 = args->filter_dtypes ? 1U : 0U;

    rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
    if (rc == 0) {
        memcpy(args->desc, uk->cap_buf, sizeof(struct uncp_op_cap_desc));
    }

    mutex_unlock(&uk->admin_buf_lock);
    drm_dev_exit(idx);
    return rc;
}

/** @brief DRM ioctl handler: DRM_UNCP_QUERY_OP_SUPPORT. */
static int uncp_ioctl_query_op_support(struct drm_device *dev, void *data, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct drm_uncp_query_op_support *args = data;
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    int idx;
    int rc;

    (void)file_priv;
    if (args->pad[0] != 0U || args->pad[1] != 0U || args->pad[2] != 0U || args->reserved != 0U) {
        return -EINVAL;
    }
    if (!drm_dev_enter(dev, &idx)) {
        return -ENODEV;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_SUPPORT;
    sqe.cdw10 = (uint32_t)args->opcode;
    sqe.cdw11 = (uint32_t)args->src_dt
                | ((uint32_t)args->dst_dt << 8U)
                | ((uint32_t)args->wt_dt << 16U)
                | ((uint32_t)args->acc_dt << 24U);
    sqe.cdw12 = args->op_flags;

    memset(&cqe, 0, sizeof(cqe));
    rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
    if (rc == 0) {
        args->out_mask = cqe.result & ~UNCP_QUERY_OP_SUPPORT_RSVD_MASK;
    }

    drm_dev_exit(idx);
    return rc;
}

static const struct drm_ioctl_desc uncp_ioctls[] = {
    DRM_IOCTL_DEF_DRV(UNCP_GET_INFO, uncp_ioctl_get_info, 0),
    DRM_IOCTL_DEF_DRV(UNCP_BO_CREATE, uncp_ioctl_bo_create, 0),
    DRM_IOCTL_DEF_DRV(UNCP_BO_MMAP_OFFSET, uncp_ioctl_bo_mmap_offset, 0),
    DRM_IOCTL_DEF_DRV(UNCP_CTX_CREATE, uncp_ioctl_ctx_create, 0),
    DRM_IOCTL_DEF_DRV(UNCP_CTX_DESTROY, uncp_ioctl_ctx_destroy, 0),
    DRM_IOCTL_DEF_DRV(UNCP_SUBMIT, uncp_ioctl_submit, 0),
    DRM_IOCTL_DEF_DRV(UNCP_WAIT, uncp_ioctl_wait, 0),
    DRM_IOCTL_DEF_DRV(UNCP_QUERY_OP_CAPS, uncp_ioctl_query_op_caps, 0),
    DRM_IOCTL_DEF_DRV(UNCP_QUERY_OP_SUPPORT, uncp_ioctl_query_op_support, 0),
};

/** @brief Allocate per-FD tracking struct on /dev/accel/accelN open. */
static int uncp_drm_open(struct drm_device *dev, struct drm_file *file_priv) {
    struct uncp_file_priv *fp;

    (void)dev;
    fp = kzalloc(sizeof(*fp), GFP_KERNEL);
    if (!fp) {
        return -ENOMEM;
    }
    mutex_init(&fp->lock);
    file_priv->driver_priv = fp;
    return 0;
}

/** @brief Reclaim orphan graphs before destroying owned contexts on FD close or SIGKILL. */
static void uncp_drm_postclose(struct drm_device *dev, struct drm_file *file_priv) {
    struct uncp_kdev *uk = container_of(dev, struct uncp_kdev, drm);
    struct uncp_file_priv *fp = file_priv->driver_priv;
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    uint32_t i;
    int idx;

    if (!fp) {
        return;
    }

    if (drm_dev_enter(dev, &idx)) {
        if (atomic_read(&uk->dead) == 0) {
            for (i = 0U; i < UNCP_MAX_TRACKED_GRAPHS; ++i) {
                if (fp->graphs[i].active) {
                    memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = UNCP_OP_GRAPH_DESTROY;
                    sqe.ctx_id = fp->graphs[i].ctx_id;
                    sqe.dst_handle = fp->graphs[i].graph_handle;
                    (void)uncp_submit_wait_mode(uk, 1U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL, false);
                    fp->graphs[i].active = false;
                }
            }
            for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
                if (fp->owns_ctx[i]) {
                    uint32_t cid = fp->ctx_ids[i];
                    memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = UNCP_OP_ADMIN_DESTROY_CTX;
                    sqe.cdw10 = cid;
                    (void)uncp_submit_wait_mode(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL, false);
                    uncp_remove_ctx_owner(uk, fp, cid);
                }
            }
        }
        drm_dev_exit(idx);
    }

    mutex_lock(&uk->ctx_lock);
    for (i = 0U; i < UNCP_MAX_CONTEXTS; ++i) {
        if (uk->ctx_owners[i].owner == fp) {
            uk->ctx_owners[i].active = false;
            uk->ctx_owners[i].ctx_id = 0U;
            uk->ctx_owners[i].owner = NULL;
        }
    }
    mutex_unlock(&uk->ctx_lock);

    kfree(fp);
    file_priv->driver_priv = NULL;
}

DEFINE_DRM_ACCEL_FOPS(uncp_accel_fops);

static const struct drm_driver uncp_drm_driver = {
    .driver_features = DRIVER_COMPUTE_ACCEL | DRIVER_GEM | DRIVER_SYNCOBJ,
    .open            = uncp_drm_open,
    .postclose       = uncp_drm_postclose,
    .ioctls          = uncp_ioctls,
    .num_ioctls      = ARRAY_SIZE(uncp_ioctls),
    .fops            = &uncp_accel_fops,
    .name            = "uncp",
    .desc            = "Universal Neural Compute Protocol (UNCP) v0.3 Accelerator",
    .date            = "20261221",
    .major           = 0,
    .minor           = 3,
};

/** @brief Verify UNCP 24-byte VSEC in PCIe extended config space. */
static int uncp_verify_vsec(struct pci_dev *pdev, u32 *out_ver, u32 *out_caps) {
    int pos = 0;
    u32 magic = 0U;
    u32 ver = 0U;
    u32 caps = 0U;

    while ((pos = pci_find_next_ext_capability(pdev, pos, UNCP_VSEC_EXT_CAP_ID)) != 0) {
        pci_read_config_dword(pdev, pos + 0x08, &magic);
        pci_read_config_dword(pdev, pos + 0x0C, &ver);
        if (magic == UNCP_VSEC_MAGIC && (ver >> 8U) == (UNCP_SPEC_VERSION_0_3 >> 8U)) {
            pci_read_config_dword(pdev, pos + 0x14, &caps);
            *out_ver = ver;
            *out_caps = caps;
            return 0;
        }
    }
    return -ENODEV;
}

/** @brief Free coherent DMA ring buffers allocated for Admin and I/O queues. */
static void uncp_free_dma_resources(struct uncp_kdev *uk) {
    struct pci_dev *pdev = uk->pdev;
    uint32_t i;

    if (uk->cap_buf) {
        dma_free_coherent(&pdev->dev, sizeof(struct uncp_op_cap_desc), uk->cap_buf, uk->cap_dma);
        uk->cap_buf = NULL;
    }
    if (uk->id_buf) {
        dma_free_coherent(&pdev->dev, sizeof(struct uncp_identify), uk->id_buf, uk->id_dma);
        uk->id_buf = NULL;
    }
    if (uk->sgl_buf) {
        dma_free_coherent(&pdev->dev, UNCP_SGL_BUF_BYTES, uk->sgl_buf, uk->sgl_dma);
        uk->sgl_buf = NULL;
    }
    for (i = 0U; i < UNCP_NUM_QUEUES; ++i) {
        struct uncp_kqueue *kq = &uk->q[i];
        if (kq->cq) {
            dma_free_coherent(&pdev->dev, kq->depth * sizeof(struct uncp_cqe), kq->cq, kq->cq_dma);
            kq->cq = NULL;
        }
        if (kq->sq) {
            dma_free_coherent(&pdev->dev, kq->depth * sizeof(struct uncp_sqe), kq->sq, kq->sq_dma);
            kq->sq = NULL;
        }
        kq->active = false;
    }
}

/** @brief Create I/O CQ1 and SQ1 via Admin queue after controller enable. */
static int uncp_create_io_queues(struct uncp_kdev *uk) {
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    uint16_t iv = uk->num_irqs > 1 ? 1U : 0U;
    int rc;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CQ;
    sqe.dst_handle = (uint64_t)uk->q[1].cq_dma;
    sqe.cdw10 = uncp_pack_q_cdw10(1U, UNCP_IO_DEPTH);
    sqe.cdw11 = (1U << 1U) | ((uint32_t)iv << 16U);
    rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
    if (rc != 0) {
        return rc;
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_SQ;
    sqe.dst_handle = (uint64_t)uk->q[1].sq_dma;
    sqe.cdw10 = uncp_pack_q_cdw10(1U, UNCP_IO_DEPTH);
    sqe.cdw11 = (1U << 16U);
    rc = uncp_submit_wait(uk, 0U, &sqe, UNCP_DRM_DEFAULT_TIMEOUT, NULL, NULL, &cqe, NULL);
    if (rc != 0) {
        return rc;
    }

    uk->q[1].active = true;
    return 0;
}

/** @brief Check whether device or any upstream bridge is hot-plug or tunneled. */
static bool uncp_is_hotplug_or_tunneled(struct pci_dev *pdev, u32 transport_caps) {
    struct pci_dev *bridge;

    if ((transport_caps & UNCP_VSEC_CAP_TUNNELED_PCIE) != 0U) {
        return true;
    }
    for (bridge = pdev; bridge != NULL; bridge = pci_upstream_bridge(bridge)) {
        if (bridge->is_hotplug_bridge || bridge->is_thunderbolt) {
            return true;
        }
    }
    return false;
}

/** @brief Verify active translating IOMMU DMA-API domain (reject NULL, IDENTITY, or BLOCKED). */
static bool uncp_has_translating_iommu(struct pci_dev *pdev) {
    struct iommu_domain *dom = iommu_get_domain_for_dev(&pdev->dev);

    if (!dom) {
        return false;
    }
    if (dom->type == IOMMU_DOMAIN_IDENTITY || dom->type == IOMMU_DOMAIN_BLOCKED) {
        return false;
    }
    return (dom->type & __IOMMU_DOMAIN_DMA_API) != 0U;
}

/** @brief Probe Class 0x12 device, enforce IOMMU mandate, init Admin + I/O queues, and register accel. */
static int uncp_pci_probe(struct pci_dev *pdev, const struct pci_device_id *id) {
    struct uncp_kdev *uk;
    unsigned long irq_flags;
    u32 spec_ver = 0U;
    u32 transport_caps = 0U;
    u32 csts = 0U;
    int nvecs;
    int i;
    int rc;

    (void)id;
    rc = uncp_verify_vsec(pdev, &spec_ver, &transport_caps);
    if (rc != 0) {
        return rc;
    }

    if (uncp_is_hotplug_or_tunneled(pdev, transport_caps) && !uncp_has_translating_iommu(pdev)) {
        dev_err(&pdev->dev, "Rejecting hot-plug/tunneled UNCP device without active translating IOMMU domain\n");
        return -EPERM;
    }

    uk = devm_drm_dev_alloc(&pdev->dev, &uncp_drm_driver, struct uncp_kdev, drm);
    if (IS_ERR(uk)) {
        return PTR_ERR(uk);
    }
    uk->pdev = pdev;
    uk->spec_version = spec_ver;
    uk->transport_caps = transport_caps;
    uk->fence_ctx = dma_fence_context_alloc(1U);
    atomic_set(&uk->dead, 0);
    atomic_set(&uk->quiesced, 0);
    atomic_set(&uk->active_dma_mappings, 0);
    atomic64_set(&uk->sgl_chunks_submitted, 0);
    atomic64_set(&uk->irq_count, 0);
    atomic64_set(&uk->drained_irqs, 0);
    atomic64_set(&uk->post_quiesce_irqs, 0);
    mutex_init(&uk->q_lock[0]);
    mutex_init(&uk->q_lock[1]);
    mutex_init(&uk->sgl_lock);
    mutex_init(&uk->admin_buf_lock);
    mutex_init(&uk->ctx_lock);
    spin_lock_init(&uk->req_lock);
    init_waitqueue_head(&uk->seq_wq);
    pci_set_drvdata(pdev, uk);

    rc = pcim_enable_device(pdev);
    if (rc != 0) {
        return rc;
    }
    pci_set_master(pdev);

    rc = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(64));
    if (rc != 0) {
        return rc;
    }

    uk->bar0 = pcim_iomap(pdev, 0, UNCP_BAR0_MIN_SIZE);
    if (!uk->bar0) {
        return -ENOMEM;
    }

    uk->q[0].depth = UNCP_ADMIN_DEPTH;
    uk->q[0].cq_phase = 1U;
    uk->q[1].depth = UNCP_IO_DEPTH;
    uk->q[1].cq_phase = 1U;

    uk->q[0].sq = dma_alloc_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_sqe), &uk->q[0].sq_dma, GFP_KERNEL);
    uk->q[0].cq = dma_alloc_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_cqe), &uk->q[0].cq_dma, GFP_KERNEL);
    uk->q[1].sq = dma_alloc_coherent(&pdev->dev, UNCP_IO_DEPTH * sizeof(struct uncp_sqe), &uk->q[1].sq_dma, GFP_KERNEL);
    uk->q[1].cq = dma_alloc_coherent(&pdev->dev, UNCP_IO_DEPTH * sizeof(struct uncp_cqe), &uk->q[1].cq_dma, GFP_KERNEL);
    uk->sgl_buf = dma_alloc_coherent(&pdev->dev, UNCP_SGL_BUF_BYTES, &uk->sgl_dma, GFP_KERNEL);
    uk->id_buf = dma_alloc_coherent(&pdev->dev, sizeof(struct uncp_identify), &uk->id_dma, GFP_KERNEL);
    uk->cap_buf = dma_alloc_coherent(&pdev->dev, sizeof(struct uncp_op_cap_desc), &uk->cap_dma, GFP_KERNEL);
    if (!uk->q[0].sq || !uk->q[0].cq || !uk->q[1].sq || !uk->q[1].cq
        || !uk->sgl_buf || !uk->id_buf || !uk->cap_buf) {
        rc = -ENOMEM;
        goto err_free_dma;
    }

    nvecs = pci_alloc_irq_vectors(pdev, 1, 2, PCI_IRQ_MSIX | PCI_IRQ_MSI | PCI_IRQ_INTX);
    if (nvecs < 0) {
        rc = nvecs;
        goto err_free_dma;
    }
    uk->num_irqs = nvecs;
    irq_flags = (pdev->msix_enabled || pdev->msi_enabled) ? 0UL : IRQF_SHARED;
    for (i = 0; i < nvecs; ++i) {
        rc = request_irq(pci_irq_vector(pdev, i), uncp_irq_handler, irq_flags, "uncp", uk);
        if (rc != 0) {
            while (--i >= 0) {
                free_irq(pci_irq_vector(pdev, i), uk);
            }
            goto err_free_irq_vecs;
        }
    }

    writel(0, uk->bar0 + UNCP_REG_CC);
    rc = readl_poll_timeout(uk->bar0 + UNCP_REG_CSTS, csts, (csts & UNCP_CSTS_RDY) == 0U, 1000, 1000000);
    if (rc != 0) {
        goto err_free_irqs;
    }
    writel(((UNCP_ADMIN_DEPTH - 1U) << 16U) | (UNCP_ADMIN_DEPTH - 1U), uk->bar0 + UNCP_REG_AQA);
    writel((u32)uk->q[0].sq_dma, uk->bar0 + UNCP_REG_ASQ);
    writel((u32)(uk->q[0].sq_dma >> 32U), uk->bar0 + UNCP_REG_ASQ + 4U);
    writel((u32)uk->q[0].cq_dma, uk->bar0 + UNCP_REG_ACQ);
    writel((u32)(uk->q[0].cq_dma >> 32U), uk->bar0 + UNCP_REG_ACQ + 4U);
    writel(UNCP_CC_EN | (6U << UNCP_CC_IOSQES_SHIFT) | (4U << UNCP_CC_IOCQES_SHIFT), uk->bar0 + UNCP_REG_CC);
    rc = readl_poll_timeout(
        uk->bar0 + UNCP_REG_CSTS,
        csts,
        (csts & (UNCP_CSTS_RDY | UNCP_CSTS_CFS)) != 0U,
        1000,
        1000000
    );
    if (rc != 0 || (csts & UNCP_CSTS_CFS) != 0U) {
        rc = -EIO;
        goto err_disable_ctrl;
    }
    uk->q[0].active = true;

    rc = uncp_create_io_queues(uk);
    if (rc != 0) {
        goto err_disable_ctrl;
    }

    rc = drm_dev_register(&uk->drm, 0);
    if (rc != 0) {
        goto err_disable_ctrl;
    }
    return 0;

err_disable_ctrl:
    uk->q[0].active = false;
    uk->q[1].active = false;
    writel(0, uk->bar0 + UNCP_REG_CC);
    (void)readl(uk->bar0 + UNCP_REG_CSTS);
err_free_irqs:
    pci_clear_master(pdev);
    for (i = 0; i < uk->num_irqs; ++i) {
        free_irq(pci_irq_vector(pdev, i), uk);
    }
err_free_irq_vecs:
    pci_free_irq_vectors(pdev);
err_free_dma:
    uncp_free_dma_resources(uk);
    return rc;
}

/** @brief Execute deadlock-free Q0.4 ordered surprise removal and DMA quiescence. */
static void uncp_pci_remove(struct pci_dev *pdev) {
    struct uncp_kdev *uk = pci_get_drvdata(pdev);
    uint32_t active_reqs_at_dead;
    int active_dma_at_dead;
    int i;

    if (!uk) {
        return;
    }
    atomic_set(&uk->dead, 1);
    smp_mb();
    active_dma_at_dead = atomic_read(&uk->active_dma_mappings);
    active_reqs_at_dead = uncp_abort_all_inflight(uk, -ENODEV);
    drm_dev_unplug(&uk->drm);
    active_reqs_at_dead += uncp_abort_all_inflight(uk, -ENODEV);

    if (pci_device_is_present(pdev)) {
        writel(0xFFFFFFFFU, uk->bar0 + UNCP_REG_INTMS);
        writel(0, uk->bar0 + UNCP_REG_CC);
        (void)readl(uk->bar0 + UNCP_REG_CSTS);
    }
    pci_clear_master(pdev);
    for (i = 0; i < uk->num_irqs; ++i) {
        synchronize_irq(pci_irq_vector(pdev, i));
    }
    atomic_set(&uk->quiesced, 1);
    smp_mb();
    for (i = 0; i < uk->num_irqs; ++i) {
        free_irq(pci_irq_vector(pdev, i), uk);
    }
    pci_free_irq_vectors(pdev);
    mutex_lock(&uk->q_lock[0]);
    mutex_lock(&uk->q_lock[1]);
    uncp_free_dma_resources(uk);
    mutex_unlock(&uk->q_lock[1]);
    mutex_unlock(&uk->q_lock[0]);

    dev_info(&pdev->dev,
             "UNCP_REMOVE_DONE post_quiesce_irqs=%lld drained_irqs=%lld leaked_dma=%d active_reqs_at_dead=%u active_dma_at_dead=%d\n",
             (long long)atomic64_read(&uk->post_quiesce_irqs),
             (long long)atomic64_read(&uk->drained_irqs),
             atomic_read(&uk->active_dma_mappings),
             active_reqs_at_dead,
             active_dma_at_dead);
    if (atomic_read(&uk->active_dma_mappings) != 0) {
        dev_err(&pdev->dev, "Leaked DMA mappings on remove: %d\n",
                atomic_read(&uk->active_dma_mappings));
    }
}

static const struct pci_device_id uncp_pci_ids[] = {
    { PCI_DEVICE_CLASS(UNCP_PCIE_CLASS_ACCEL, 0xFFFFFFU) },
    { 0, }
};
MODULE_DEVICE_TABLE(pci, uncp_pci_ids);

static struct pci_driver uncp_pci_driver = {
    .name     = "uncp_accel",
    .id_table = uncp_pci_ids,
    .probe    = uncp_pci_probe,
    .remove   = uncp_pci_remove,
};

module_pci_driver(uncp_pci_driver);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("MNCP / UNCP Working Group");
MODULE_DESCRIPTION("UNCP v0.3 PCIe Processing Accelerator Driver");
