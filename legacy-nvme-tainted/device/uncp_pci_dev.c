/**
 * @file uncp_pci_dev.c
 * @brief Standalone C11 UNCP v0.3 PCIe Class 0x12 reference device implementation.
 */

#include "uncp_pci_dev.h"
#include "uncp_ops.h"
#include "uncp_graph.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define UNCP_MAX_PENDING_CQES    4096U
#define UNCP_MAX_SGL_DEPTH       16U
#define UNCP_MAX_SGL_DESCS       1024U
#define UNCP_MAX_AER_SLOTS       4U

/** @brief Outstanding OP_ADMIN_ASYNC_EVENT_REQ slot. */
struct uncp_aer_slot {
    bool     active;
    uint16_t cid;
    uint16_t sq_id;
    uint32_t sq_head;
};

/** @brief Device-internal Submission Queue metadata. */
struct uncp_sq_state {
    bool     active;
    bool     stalled;
    uint16_t cq_id;
    uint32_t depth;
    uint32_t head;
    uint32_t tail;
    uint64_t base_addr;
    uint32_t wait_ctx_id;
    uint16_t wait_fence_id;
    uint16_t wait_cid;
    uint64_t wait_val;
};

/** @brief Buffered CQE waiting for CQ space under Q0.1 backpressure. */
struct uncp_pending_cqe {
    struct uncp_cqe cqe;
};

/** @brief Device-internal Completion Queue metadata. */
struct uncp_cq_state {
    bool     active;
    bool     ien;
    uint16_t iv;
    uint32_t depth;
    uint32_t head;
    uint32_t tail;
    uint8_t  phase;
    uint64_t base_addr;
    struct uncp_pending_cqe *pending;
    uint32_t pending_head;
    uint32_t pending_count;
};

/** @brief Device-internal execution context. */
struct uncp_ctx_state {
    bool     active;
    uint32_t ctx_id;
    uint64_t fences[UNCP_MAX_FENCES];
};

/** @brief Device-internal memory allocation handle. */
struct uncp_handle_state {
    bool     active;
    uint64_t handle;
    uint32_t ctx_id;
    uint64_t size;
    uint32_t refcount;
    uint8_t  *data;
};

/** @brief SGL segment span captured during Q0.3 snapshot validation. */
struct uncp_sgl_chunk {
    uint64_t host_addr;
    uint32_t length;
    bool     is_bit_bucket;
};

/** @brief Complete internal state of the UNCP PCIe reference device. */
struct uncp_pci_dev {
    struct uncp_bus_ops      bus;
    uint8_t                  cfg[UNCP_DEV_CFG_SPACE_SIZE];
    uint64_t                 device_ram_bytes;
    uint64_t                 used_ram_bytes;
    uint64_t                 cap;
    uint32_t                 intms;
    uint32_t                 cc;
    uint32_t                 csts;
    uint32_t                 aqa;
    uint64_t                 asq;
    uint64_t                 acq;
    uint32_t                   fault_code;
    uint32_t                   error_count;
    uint32_t                   last_error_code;
    bool                       has_pending_aer;
    uint64_t                   pending_aer_payload;
    struct uncp_aer_slot       aer_slots[UNCP_MAX_AER_SLOTS];
    uint32_t                   dev_gen;
    uint32_t                 pwr_cap_mw;
    uint32_t                   next_ctx_seq;
    uint32_t                   next_handle_seq;
    uint32_t                   next_graph_seq;
    struct uncp_sq_state       sqs[UNCP_DEV_MAX_QUEUES];
    struct uncp_cq_state       cqs[UNCP_DEV_MAX_QUEUES];
    struct uncp_ctx_state      ctxs[UNCP_DEV_MAX_CONTEXTS];
    struct uncp_handle_state   handles[UNCP_DEV_MAX_HANDLES];
    struct uncp_compiled_graph graphs[UNCP_DEV_MAX_GRAPHS];
};

/** @brief Write a 16-bit little-endian value into a byte buffer. */
static void write_le16(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
}

/** @brief Write a 32-bit little-endian value into a byte buffer. */
static void write_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8U) & 0xFFU);
    dst[2] = (uint8_t)((v >> 16U) & 0xFFU);
    dst[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

/** @brief Initialize PCIe configuration space including Class 0x120000 and 24B VSEC. */
static void init_cfg_space(struct uncp_pci_dev *dev) {
    struct uncp_vsec vsec;

    memset(dev->cfg, 0, sizeof(dev->cfg));
    write_le16(&dev->cfg[0x00], UNCP_REF_VID);
    write_le16(&dev->cfg[0x02], UNCP_REF_DID);
    write_le16(&dev->cfg[0x04], 0x0006U);
    write_le16(&dev->cfg[0x06], 0x0010U);
    dev->cfg[0x08] = 0x02U;
    dev->cfg[0x09] = 0x00U;
    dev->cfg[0x0A] = 0x00U;
    dev->cfg[0x0B] = 0x12U;
    write_le32(&dev->cfg[0x10], 0x00000004U);
    write_le32(&dev->cfg[0x14], 0x00000000U);
    write_le16(&dev->cfg[0x2C], UNCP_REF_VID);
    write_le16(&dev->cfg[0x2E], UNCP_REF_DID);
    dev->cfg[0x34] = 0x40U;

    dev->cfg[0x40] = 0x10U;
    dev->cfg[0x41] = 0x00U;
    write_le16(&dev->cfg[0x42], 0x0002U);
    write_le32(&dev->cfg[0x44], (1U << 28U));

    memset(&vsec, 0, sizeof(vsec));
    vsec.pcie_ext_cap_id = UNCP_VSEC_EXT_CAP_ID;
    vsec.cap_ver_next = 0x0001U;
    vsec.vsec_hdr = ((uint32_t)UNCP_VSEC_LEN << 20U)
                    | ((uint32_t)UNCP_VSEC_REV << 16U)
                    | (uint32_t)UNCP_VSEC_ID;
    vsec.magic = UNCP_VSEC_MAGIC;
    vsec.spec_version = UNCP_SPEC_VERSION_0_3;
    vsec.bar_map = 0U;
    vsec.transport_caps = UNCP_VSEC_CAP_NATIVE_PCIE
                          | UNCP_VSEC_CAP_TUNNELED_PCIE
                          | UNCP_VSEC_CAP_SURPRISE_SAFE
                          | UNCP_VSEC_CAP_FLR;
    memcpy(&dev->cfg[0x100], &vsec, sizeof(vsec));
}

static void enqueue_cqe(
    struct uncp_pci_dev *dev,
    uint16_t cq_id,
    uint16_t sq_id,
    uint32_t sq_head,
    uint16_t cid,
    uint64_t result,
    uint8_t sct,
    uint8_t sc,
    uint8_t dnr
);

static void abort_sq_head_entry(struct uncp_pci_dev *dev, uint16_t sq_id) {
    struct uncp_sq_state *sq = &dev->sqs[sq_id];
    uint16_t cid = sq->wait_cid;
    uint32_t d = sq->depth;

    if (!sq->active || d == 0U || sq->head == sq->tail) {
        sq->stalled = false;
        return;
    }
    if (!sq->stalled) {
        struct uncp_sqe sqe_tmp;
        if (dev->bus.dma_read(dev->bus.opaque, sq->base_addr + (uint64_t)sq->head * 64ULL, &sqe_tmp, 64U) == 0) {
            cid = sqe_tmp.cid;
        } else {
            cid = 0U;
        }
    }
    sq->stalled = false;
    sq->wait_cid = 0U;
    sq->head = (sq->head + 1U) % d;
    enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, cid, 0ULL, UNCP_SCT_GENERIC, UNCP_SC_ABORTED, 0U);
}

static void abort_all_sq_entries(struct uncp_pci_dev *dev, uint16_t sq_id) {
    struct uncp_sq_state *sq = &dev->sqs[sq_id];
    if (!sq->active || sq->depth == 0U) {
        return;
    }
    while (sq->head != sq->tail) {
        abort_sq_head_entry(dev, sq_id);
    }
    sq->stalled = false;
}

/** @brief Release and zero-scrub all handles, contexts, and queues on reset/FLR/surprise removal. */
static void reset_internal_state(struct uncp_pci_dev *dev, bool advance_gen, bool emit_aborts) {
    uint32_t i;

    if (advance_gen && emit_aborts) {
        for (i = 0U; i < UNCP_MAX_AER_SLOTS; ++i) {
            if (dev->aer_slots[i].active) {
                enqueue_cqe(
                    dev, 0U, dev->aer_slots[i].sq_id, dev->aer_slots[i].sq_head,
                    dev->aer_slots[i].cid, 0ULL, UNCP_SCT_GENERIC, UNCP_SC_ABORTED, 0U
                );
                dev->aer_slots[i].active = false;
            }
        }
        for (i = 1U; i < UNCP_DEV_MAX_QUEUES; ++i) {
            if (dev->sqs[i].active) {
                abort_all_sq_entries(dev, (uint16_t)i);
            }
        }
    }

    for (i = 0U; i < UNCP_DEV_MAX_GRAPHS; ++i) {
        if (dev->graphs[i].active) {
            uncp_graph_free(&dev->graphs[i], NULL, NULL);
        }
    }

    for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
        if (dev->handles[i].active) {
            if (dev->handles[i].data != NULL) {
                memset(dev->handles[i].data, 0, (size_t)dev->handles[i].size);
                free(dev->handles[i].data);
            }
            dev->handles[i].data = NULL;
            dev->handles[i].active = false;
            dev->handles[i].handle = 0ULL;
            dev->handles[i].ctx_id = 0U;
            dev->handles[i].size = 0ULL;
            dev->handles[i].refcount = 0U;
        }
    }
    dev->used_ram_bytes = 0ULL;

    for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
        dev->ctxs[i].active = false;
        dev->ctxs[i].ctx_id = 0U;
        memset(dev->ctxs[i].fences, 0, sizeof(dev->ctxs[i].fences));
    }

    for (i = 0U; i < UNCP_DEV_MAX_QUEUES; ++i) {
        dev->sqs[i].active = false;
        dev->sqs[i].stalled = false;
        dev->sqs[i].head = 0U;
        dev->sqs[i].tail = 0U;
        dev->sqs[i].wait_cid = 0U;
        if (dev->cqs[i].pending != NULL) {
            free(dev->cqs[i].pending);
            dev->cqs[i].pending = NULL;
        }
        dev->cqs[i].active = false;
        dev->cqs[i].head = 0U;
        dev->cqs[i].tail = 0U;
        dev->cqs[i].pending_head = 0U;
        dev->cqs[i].pending_count = 0U;
        dev->cqs[i].phase = 1U;
    }

    memset(dev->aer_slots, 0, sizeof(dev->aer_slots));
    dev->has_pending_aer = false;
    dev->pending_aer_payload = 0ULL;
    dev->cc = 0U;
    dev->csts = 0U;
    dev->intms = 0U;
    dev->fault_code = UNCP_FAULT_NONE;

    if (advance_gen) {
        dev->dev_gen = (dev->dev_gen + 1U);
        if (dev->dev_gen == 0U) {
            dev->dev_gen = 1U;
        }
    }
}

struct uncp_pci_dev *uncp_pci_dev_create(const struct uncp_bus_ops *bus, uint64_t device_ram_bytes) {
    struct uncp_pci_dev *dev;

    if (bus == NULL || bus->dma_read == NULL || bus->dma_write == NULL) {
        return NULL;
    }
    dev = (struct uncp_pci_dev *)calloc(1U, sizeof(*dev));
    if (dev == NULL) {
        return NULL;
    }
    dev->bus = *bus;
    dev->device_ram_bytes = device_ram_bytes > 0ULL ? device_ram_bytes : UNCP_DEV_DEFAULT_MEM;
    dev->cap = 4095ULL
               | UNCP_CAP_CQR
               | (20ULL << 24U)
               | UNCP_CAP_FLRS
               | UNCP_CAP_SRMS
               | UNCP_CAP_ATOMIC_CQE16
               | (16ULL << 48U);
    dev->dev_gen = 1U;
    dev->pwr_cap_mw = 350000U;
    dev->next_ctx_seq = 1U;
    dev->next_handle_seq = 1U;
    dev->next_graph_seq = 1U;
    init_cfg_space(dev);
    return dev;
}

void uncp_pci_dev_destroy(struct uncp_pci_dev *dev) {
    if (dev == NULL) {
        return;
    }
    reset_internal_state(dev, false, false);
    free(dev);
}

/** @brief Overflow-safe 64-bit bounds check matching UNCP v0.3 Section 4.5. */
static bool check_bounds_u64(uint64_t offset, uint64_t length, uint64_t alloc_size) {
    return offset <= alloc_size && length <= (alloc_size - offset);
}

static struct uncp_ctx_state *lookup_ctx(struct uncp_pci_dev *dev, uint32_t ctx_id) {
    uint32_t i;

    if (ctx_id == 0U) {
        return NULL;
    }
    for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
        if (dev->ctxs[i].active && dev->ctxs[i].ctx_id == ctx_id) {
            return &dev->ctxs[i];
        }
    }
    return NULL;
}

/** @brief Look up an active context by ctx_id. */
static bool find_ctx(const struct uncp_pci_dev *dev, uint32_t ctx_id) {
    uint32_t i;

    if (ctx_id == 0U) {
        return false;
    }
    for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
        if (dev->ctxs[i].active && dev->ctxs[i].ctx_id == ctx_id) {
            return true;
        }
    }
    return false;
}

/** @brief Look up an active handle and distinguish invalid vs. cross-context access. */
static struct uncp_handle_state *lookup_handle(
    struct uncp_pci_dev *dev,
    uint64_t handle,
    uint32_t ctx_id,
    uint8_t *err_sct,
    uint8_t *err_sc
) {
    uint32_t i;

    if (handle == 0ULL) {
        *err_sct = UNCP_SCT_CMD_SPEC;
        *err_sc = UNCP_SC_INVALID_HANDLE;
        return NULL;
    }
    for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
        if (dev->handles[i].active && dev->handles[i].handle == handle) {
            if (dev->handles[i].ctx_id != ctx_id) {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_INVALID_CTX;
                return NULL;
            }
            return &dev->handles[i];
        }
    }
    *err_sct = UNCP_SCT_CMD_SPEC;
    *err_sc = UNCP_SC_INVALID_HANDLE;
    return NULL;
}

/** @brief Post an asynchronous event to a queued AER slot or latch as pending. */
static void post_async_event(
    struct uncp_pci_dev *dev,
    uint8_t event_type,
    uint8_t severity,
    uint64_t event_info
) {
    uint64_t payload = uncp_pack_aer_payload(event_type, severity, event_info);
    uint32_t i;

    for (i = 0U; i < UNCP_MAX_AER_SLOTS; ++i) {
        if (dev->aer_slots[i].active) {
            uint16_t cid = dev->aer_slots[i].cid;
            uint16_t sq_id = dev->aer_slots[i].sq_id;
            uint32_t sq_head = dev->aer_slots[i].sq_head;
            dev->aer_slots[i].active = false;
            enqueue_cqe(dev, 0U, sq_id, sq_head, cid, payload, UNCP_SCT_GENERIC, UNCP_SC_SUCCESS, 0U);
            return;
        }
    }
    dev->has_pending_aer = true;
    dev->pending_aer_payload = payload;
}

/** @brief Latch FAULT_INVALID_DOORBELL, assert CSTS.CFS, and emit NPU_FAULT async event. */
static void latch_doorbell_fault(struct uncp_pci_dev *dev) {
    dev->fault_code = UNCP_FAULT_INVALID_DOORBELL;
    dev->last_error_code = UNCP_FAULT_INVALID_DOORBELL;
    dev->error_count += 1U;
    dev->csts |= UNCP_CSTS_CFS;
    post_async_event(dev, UNCP_AER_EVENT_NPU_FAULT, UNCP_AER_SEV_CRITICAL, UNCP_FAULT_INVALID_DOORBELL);
}

/** @brief Drain pending CQEs into CQ[cq_id] using Q0.2 ordered two-write publication. */
static void drain_cq(struct uncp_pci_dev *dev, uint16_t cq_id) {
    struct uncp_cq_state *cq;
    bool published_any = false;

    if (cq_id >= UNCP_DEV_MAX_QUEUES) {
        return;
    }
    cq = &dev->cqs[cq_id];
    if (!cq->active || cq->pending == NULL) {
        return;
    }
    while (cq->pending_count > 0U && ((cq->tail + 1U) % cq->depth) != cq->head) {
        struct uncp_cqe cqe = cq->pending[cq->pending_head].cqe;
        uint8_t sct = uncp_cqe_sct(cqe.status);
        uint8_t sc = uncp_cqe_sc(cqe.status);
        uint8_t dnr = (uint8_t)((cqe.status >> 15U) & 0x1U);
        uint64_t slot_addr = cq->base_addr + (uint64_t)cq->tail * 16ULL;
        const uint8_t *raw = (const uint8_t *)&cqe;

        cqe.status = uncp_encode_cqe_status(sct, sc, cq->phase, 0U, dnr);
        if (dev->bus.dma_write(dev->bus.opaque, slot_addr, raw, 12U) != 0
            || dev->bus.dma_write(dev->bus.opaque, slot_addr + 12U, raw + 12U, 4U) != 0) {
            dev->fault_code = UNCP_FAULT_DMA_FATAL;
            dev->csts |= UNCP_CSTS_CFS;
            return;
        }

        cq->tail = (cq->tail + 1U) % cq->depth;
        if (cq->tail == 0U) {
            cq->phase ^= 1U;
        }
        cq->pending_head = (cq->pending_head + 1U) % UNCP_MAX_PENDING_CQES;
        cq->pending_count -= 1U;
        published_any = true;
    }

    if (published_any && cq->ien && dev->bus.raise_irq != NULL) {
        if (cq->iv < 32U && (dev->intms & (1U << cq->iv)) == 0U) {
            dev->bus.raise_irq(dev->bus.opaque, cq->iv);
        }
    }
}

/** @brief Enqueue a CQE onto CQ[cq_id], buffering under CQ backpressure if full. */
static void enqueue_cqe(
    struct uncp_pci_dev *dev,
    uint16_t cq_id,
    uint16_t sq_id,
    uint32_t sq_head,
    uint16_t cid,
    uint64_t result,
    uint8_t sct,
    uint8_t sc,
    uint8_t dnr
) {
    struct uncp_cq_state *cq;
    uint32_t tail_idx;

    if (cq_id >= UNCP_DEV_MAX_QUEUES || !dev->cqs[cq_id].active) {
        return;
    }
    cq = &dev->cqs[cq_id];
    if (cq->pending_count >= UNCP_MAX_PENDING_CQES) {
        dev->fault_code = UNCP_FAULT_DMA_FATAL;
        dev->csts |= UNCP_CSTS_CFS;
        return;
    }
    tail_idx = (cq->pending_head + cq->pending_count) % UNCP_MAX_PENDING_CQES;
    cq->pending[tail_idx].cqe.result = result;
    cq->pending[tail_idx].cqe.sq_head = (uint16_t)sq_head;
    cq->pending[tail_idx].cqe.sq_id = sq_id;
    cq->pending[tail_idx].cqe.cid = cid;
    cq->pending[tail_idx].cqe.status = uncp_encode_cqe_status(sct, sc, 0U, 0U, dnr);
    cq->pending_count += 1U;
    drain_cq(dev, cq_id);
}

/** @brief Snapshot and validate chained SGL descriptors from host RAM (Q0.3). */
static int snapshot_and_validate_sgl(
    struct uncp_pci_dev *dev,
    uint64_t root_addr,
    uint64_t total_len,
    struct uncp_sgl_chunk *chunks,
    uint32_t *out_count,
    uint8_t *err_sct,
    uint8_t *err_sc
) {
    uint64_t accum = 0ULL;
    uint64_t seen_segs[UNCP_MAX_SGL_DEPTH + 1U];
    uint32_t seen_count = 0U;
    uint32_t depth = 0U;
    uint32_t total_descs = 0U;
    uint32_t chunk_count = 0U;
    uint64_t curr_addr = root_addr;
    bool last_segment = false;

    if (total_len == 0ULL) {
        *err_sct = UNCP_SCT_CMD_SPEC;
        *err_sc = UNCP_SC_SGL_INVALID;
        return -1;
    }

    for (;;) {
        uint32_t i;
        uint32_t idx = 0U;
        bool advanced = false;

        for (i = 0U; i < seen_count; ++i) {
            if (seen_segs[i] == curr_addr) {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_SGL_INVALID;
                return -1;
            }
        }
        if (seen_count > UNCP_MAX_SGL_DEPTH) {
            *err_sct = UNCP_SCT_CMD_SPEC;
            *err_sc = UNCP_SC_SGL_INVALID;
            return -1;
        }
        seen_segs[seen_count++] = curr_addr;

        for (;;) {
            struct uncp_sgl_desc desc;
            uint8_t dtype;
            bool is_last_desc;

            if (total_descs >= UNCP_MAX_SGL_DESCS) {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_SGL_INVALID;
                return -1;
            }
            if (curr_addr > UINT64_MAX - (uint64_t)idx * 16ULL) {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_SGL_INVALID;
                return -1;
            }
            if (dev->bus.dma_read(dev->bus.opaque, curr_addr + (uint64_t)idx * 16ULL, &desc, sizeof(desc)) != 0) {
                *err_sct = UNCP_SCT_GENERIC;
                *err_sc = UNCP_SC_DATA_XFER_ERR;
                return -1;
            }
            idx += 1U;
            total_descs += 1U;

            if (desc.reserved[0] != 0U || desc.reserved[1] != 0U || desc.reserved[2] != 0U
                || (desc.type_sub & 0x07U) != 0U || desc.length == 0U) {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_SGL_INVALID;
                return -1;
            }
            if (desc.addr > UINT64_MAX - (uint64_t)desc.length) {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_SGL_INVALID;
                return -1;
            }
            dtype = (uint8_t)((desc.type_sub >> 4U) & 0x0FU);
            is_last_desc = (desc.type_sub & 0x08U) != 0U;

            if (dtype == 0x0U || dtype == 0x1U) {
                if ((uint64_t)desc.length > (total_len - accum)) {
                    *err_sct = UNCP_SCT_GENERIC;
                    *err_sc = UNCP_SC_DATA_XFER_ERR;
                    return -1;
                }
                chunks[chunk_count].host_addr = desc.addr;
                chunks[chunk_count].length = desc.length;
                chunks[chunk_count].is_bit_bucket = (dtype == 0x1U);
                chunk_count += 1U;
                accum += (uint64_t)desc.length;
                if (accum == total_len) {
                    *out_count = chunk_count;
                    return 0;
                }
                if (is_last_desc) {
                    *err_sct = UNCP_SCT_GENERIC;
                    *err_sc = UNCP_SC_DATA_XFER_ERR;
                    return -1;
                }
            } else if (dtype == 0x2U || dtype == 0x3U) {
                if (last_segment || (desc.length % 16U) != 0U || depth >= UNCP_MAX_SGL_DEPTH) {
                    *err_sct = UNCP_SCT_CMD_SPEC;
                    *err_sc = UNCP_SC_SGL_INVALID;
                    return -1;
                }
                last_segment = (dtype == 0x3U);
                curr_addr = desc.addr;
                depth += 1U;
                advanced = true;
                break;
            } else {
                *err_sct = UNCP_SCT_CMD_SPEC;
                *err_sc = UNCP_SC_SGL_INVALID;
                return -1;
            }
        }
        if (!advanced) {
            break;
        }
    }
    *out_count = chunk_count;
    return 0;
}

/** @brief Copy contiguous or SGL-backed host memory into device buffer using heap SGL storage. */
static int dma_read_from_host(
    struct uncp_pci_dev *dev,
    uint64_t addr,
    bool is_sgl,
    uint8_t *dst_buf,
    uint64_t length,
    uint8_t *out_sct,
    uint8_t *out_sc
) {
    if (length == 0ULL) {
        return 0;
    }
    if (!is_sgl) {
        if (dev->bus.dma_read(dev->bus.opaque, addr, dst_buf, (size_t)length) != 0) {
            *out_sct = UNCP_SCT_GENERIC;
            *out_sc = UNCP_SC_DATA_XFER_ERR;
            return -1;
        }
        return 0;
    }
    struct uncp_sgl_chunk *chunks = (struct uncp_sgl_chunk *)calloc(UNCP_MAX_SGL_DESCS, sizeof(*chunks));
    uint32_t count = 0U;
    uint32_t c;
    uint64_t off = 0ULL;
    if (chunks == NULL) {
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_OUT_OF_MEMORY;
        return -1;
    }
    if (snapshot_and_validate_sgl(dev, addr, length, chunks, &count, out_sct, out_sc) != 0) {
        free(chunks);
        return -1;
    }
    for (c = 0U; c < count; ++c) {
        if (chunks[c].is_bit_bucket) {
            memset(dst_buf + off, 0, chunks[c].length);
        } else if (dev->bus.dma_read(dev->bus.opaque, chunks[c].host_addr, dst_buf + off, chunks[c].length) != 0) {
            free(chunks);
            *out_sct = UNCP_SCT_GENERIC;
            *out_sc = UNCP_SC_DATA_XFER_ERR;
            return -1;
        }
        off += chunks[c].length;
    }
    free(chunks);
    return 0;
}

/** @brief Copy device buffer into contiguous or SGL-backed host memory using heap SGL storage. */
static int dma_write_to_host(
    struct uncp_pci_dev *dev,
    uint64_t addr,
    bool is_sgl,
    const uint8_t *src_buf,
    uint64_t length,
    uint8_t *out_sct,
    uint8_t *out_sc
) {
    if (length == 0ULL) {
        return 0;
    }
    if (!is_sgl) {
        if (dev->bus.dma_write(dev->bus.opaque, addr, src_buf, (size_t)length) != 0) {
            *out_sct = UNCP_SCT_GENERIC;
            *out_sc = UNCP_SC_DATA_XFER_ERR;
            return -1;
        }
        return 0;
    }
    struct uncp_sgl_chunk *chunks = (struct uncp_sgl_chunk *)calloc(UNCP_MAX_SGL_DESCS, sizeof(*chunks));
    uint32_t count = 0U;
    uint32_t c;
    uint64_t off = 0ULL;
    if (chunks == NULL) {
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_OUT_OF_MEMORY;
        return -1;
    }
    if (snapshot_and_validate_sgl(dev, addr, length, chunks, &count, out_sct, out_sc) != 0) {
        free(chunks);
        return -1;
    }
    for (c = 0U; c < count; ++c) {
        if (!chunks[c].is_bit_bucket) {
            if (dev->bus.dma_write(dev->bus.opaque, chunks[c].host_addr, src_buf + off, chunks[c].length) != 0) {
                free(chunks);
                *out_sct = UNCP_SCT_GENERIC;
                *out_sc = UNCP_SC_DATA_XFER_ERR;
                return -1;
            }
        }
        off += chunks[c].length;
    }
    free(chunks);
    return 0;
}

static void graph_handle_ref(void *opaque, uint64_t handle, int delta);
static void drain_sq(struct uncp_pci_dev *dev, uint16_t sq_id);

/** @brief Populate the 4096-byte IDENTIFY descriptor for OP_ADMIN_IDENTIFY. */
static void fill_identify_descriptor(const struct uncp_pci_dev *dev, struct uncp_identify *id) {
    memset(id, 0, sizeof(*id));
    id->bridge_vid = UNCP_REF_VID;
    id->bridge_did = UNCP_REF_DID;
    id->bridge_fw_rev = 0x00030000U;
    id->spec_version = UNCP_SPEC_VERSION_0_3;
    id->bridge_caps = 0x0000003FU;
    id->bridge_sram_bytes = 8U * 1024U * 1024U;
    id->max_host_link_gen = 5U;
    id->max_host_link_width = 16U;
    id->cur_host_link_gen = 5U;
    id->cur_host_link_width = 16U;
    id->internal_link_gen = 5U;
    id->internal_link_width = 16U;
    id->max_io_queues = 16U;
    id->max_queue_entries = 4096U;
    memcpy(id->bridge_name, "UNCP-REF-BRIDGE-C11", 19U);

    id->npu_vid = 0xCAFEU;
    id->npu_did = 0x0001U;
    id->npu_rev = 1U;
    id->active_profile_id = 1U;
    id->active_profile_ver = 1U;
    id->npu_sram_bytes = 64U * 1024U * 1024U;
    id->npu_peak_tops_fp8 = 250U;
    id->npu_peak_tops_int4 = 500U;
    id->npu_vector_gops = 20000U;
    memcpy(id->npu_name, "UNCP-GENERIC-NPU-V1", 19U);

    id->mem_total_bytes = dev->device_ram_bytes;
    id->mem_avail_bytes = dev->device_ram_bytes - dev->used_ram_bytes;
    id->mem_type = 1U;
    id->mem_channels = 12U;
    id->mem_bus_width_bits = 768U;
    id->mem_ecc_flags = 1U;
    id->mem_peak_bw_mbs = 614400U;
    id->mem_sustained_bw_mbs = 480000U;
    id->mem_min_alloc_align = 4096U;
    id->mem_max_handles = UNCP_DEV_MAX_HANDLES;

    id->dtype_mask = 0x3FFFULL;
    id->op_profile_mask = 1ULL;
    id->llm_v1_op_mask = 0x7FFFULL;
    id->max_graph_nodes = 8192U;
    id->max_graph_tensors = 16384U;
    id->max_compiled_graphs = UNCP_DEV_MAX_GRAPHS;
    id->max_tensor_rank = 4U;
    id->max_ctx_count = UNCP_DEV_MAX_CONTEXTS;

    id->nominal_tdp_mw = 350000U;
    id->max_tdp_mw = 350000U;
    id->min_tdp_mw = 150000U;
    id->pwr_caps_flags = 0x3BU;
    id->npu_throttle_c = 85U;
    id->npu_crit_c = 95U;
    id->mem_throttle_c = 80U;
    id->mem_crit_c = 90U;
    id->vrm_throttle_c = 100U;
    id->vrm_crit_c = 110U;
    id->fan_count = 2U;
    id->cooling_type = 4U;
}

/** @brief Execute an Admin queue command from immutable SQE snapshot. */
static void exec_admin_sqe(
    struct uncp_pci_dev *dev,
    const struct uncp_sqe *sqe,
    uint64_t *out_res,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    *out_res = 0ULL;
    *out_sct = UNCP_SCT_GENERIC;
    *out_sc = UNCP_SC_SUCCESS;
    *out_dnr = 0U;

    switch (sqe->opcode) {
    case UNCP_OP_ADMIN_IDENTIFY: {
        struct uncp_identify id;
        if (sqe->length != sizeof(id)) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        fill_identify_descriptor(dev, &id);
        if (dma_write_to_host(
                dev, sqe->dst_handle, (sqe->flags & UNCP_SQE_FLAG_DST_SGL) != 0U,
                (const uint8_t *)&id, sizeof(id), out_sct, out_sc) != 0) {
            *out_dnr = 1U;
        }
        return;
    }
    case UNCP_OP_ADMIN_CREATE_CQ: {
        uint16_t qid = (uint16_t)(sqe->cdw10 & 0xFFFFU);
        uint32_t depth = ((sqe->cdw10 >> 16U) & 0xFFFFU) + 1U;
        uint16_t iv = (uint16_t)((sqe->cdw11 >> 16U) & 0xFFFFU);
        bool ien = ((sqe->cdw11 >> 1U) & 0x1U) != 0U;
        if (qid == 0U || qid >= UNCP_DEV_MAX_QUEUES || dev->cqs[qid].active
            || depth < 2U || depth > 4096U || (sqe->dst_handle % 4096ULL) != 0ULL) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        dev->cqs[qid].pending = (struct uncp_pending_cqe *)calloc(
            UNCP_MAX_PENDING_CQES,
            sizeof(struct uncp_pending_cqe)
        );
        if (dev->cqs[qid].pending == NULL) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_OUT_OF_MEMORY;
            return;
        }
        dev->cqs[qid].active = true;
        dev->cqs[qid].ien = ien;
        dev->cqs[qid].iv = iv;
        dev->cqs[qid].depth = depth;
        dev->cqs[qid].head = 0U;
        dev->cqs[qid].tail = 0U;
        dev->cqs[qid].phase = 1U;
        dev->cqs[qid].pending_head = 0U;
        dev->cqs[qid].pending_count = 0U;
        dev->cqs[qid].base_addr = sqe->dst_handle;
        return;
    }
    case UNCP_OP_ADMIN_DELETE_CQ: {
        uint16_t qid = (uint16_t)(sqe->cdw10 & 0xFFFFU);
        uint32_t i;
        if (qid == 0U || qid >= UNCP_DEV_MAX_QUEUES || !dev->cqs[qid].active) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        for (i = 1U; i < UNCP_DEV_MAX_QUEUES; ++i) {
            if (dev->sqs[i].active && dev->sqs[i].cq_id == qid) {
                *out_sct = UNCP_SCT_CMD_SPEC;
                *out_sc = UNCP_SC_HANDLE_BUSY;
                *out_dnr = 1U;
                return;
            }
        }
        free(dev->cqs[qid].pending);
        dev->cqs[qid].pending = NULL;
        dev->cqs[qid].active = false;
        return;
    }
    case UNCP_OP_ADMIN_CREATE_SQ: {
        uint16_t qid = (uint16_t)(sqe->cdw10 & 0xFFFFU);
        uint32_t depth = ((sqe->cdw10 >> 16U) & 0xFFFFU) + 1U;
        uint16_t cqid = (uint16_t)((sqe->cdw11 >> 16U) & 0xFFFFU);
        if (qid == 0U || qid >= UNCP_DEV_MAX_QUEUES || dev->sqs[qid].active
            || cqid == 0U || cqid >= UNCP_DEV_MAX_QUEUES || !dev->cqs[cqid].active
            || depth < 2U || depth > 4096U || (sqe->dst_handle % 4096ULL) != 0ULL) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        dev->sqs[qid].active = true;
        dev->sqs[qid].stalled = false;
        dev->sqs[qid].cq_id = cqid;
        dev->sqs[qid].depth = depth;
        dev->sqs[qid].head = 0U;
        dev->sqs[qid].tail = 0U;
        dev->sqs[qid].base_addr = sqe->dst_handle;
        return;
    }
    case UNCP_OP_ADMIN_DELETE_SQ: {
        uint16_t qid = (uint16_t)(sqe->cdw10 & 0xFFFFU);
        if (qid == 0U || qid >= UNCP_DEV_MAX_QUEUES || !dev->sqs[qid].active) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        abort_all_sq_entries(dev, qid);
        dev->sqs[qid].active = false;
        dev->sqs[qid].stalled = false;
        return;
    }
    case UNCP_OP_ADMIN_CREATE_CTX: {
        uint32_t i;
        for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
            if (!dev->ctxs[i].active) {
                uint32_t cid = dev->next_ctx_seq++;
                if (cid == 0U) {
                    cid = dev->next_ctx_seq++;
                }
                dev->ctxs[i].active = true;
                dev->ctxs[i].ctx_id = cid;
                memset(dev->ctxs[i].fences, 0, sizeof(dev->ctxs[i].fences));
                *out_res = (uint64_t)cid;
                return;
            }
        }
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_OUT_OF_MEMORY;
        return;
    }
    case UNCP_OP_ADMIN_DESTROY_CTX: {
        uint32_t cid = sqe->cdw10;
        uint32_t i;
        int ctx_idx = -1;
        for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
            if (dev->ctxs[i].active && dev->ctxs[i].ctx_id == cid) {
                ctx_idx = (int)i;
                break;
            }
        }
        if (ctx_idx < 0) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_INVALID_CTX;
            *out_dnr = 1U;
            return;
        }
        for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
            if (dev->handles[i].active && dev->handles[i].ctx_id == cid && dev->handles[i].refcount > 0U) {
                *out_sct = UNCP_SCT_CMD_SPEC;
                *out_sc = UNCP_SC_HANDLE_BUSY;
                *out_dnr = 1U;
                return;
            }
        }
        dev->ctxs[ctx_idx].active = false;
        dev->ctxs[ctx_idx].ctx_id = 0U;
        memset(dev->ctxs[ctx_idx].fences, 0, sizeof(dev->ctxs[ctx_idx].fences));
        for (i = 0U; i < UNCP_DEV_MAX_GRAPHS; ++i) {
            if (dev->graphs[i].active && dev->graphs[i].ctx_id == cid) {
                uncp_graph_free(&dev->graphs[i], graph_handle_ref, dev);
            }
        }
        for (i = 1U; i < UNCP_DEV_MAX_QUEUES; ++i) {
            if (dev->sqs[i].active && dev->sqs[i].stalled && dev->sqs[i].wait_ctx_id == cid) {
                abort_sq_head_entry(dev, (uint16_t)i);
                drain_sq(dev, (uint16_t)i);
            }
        }
        for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
            if (dev->handles[i].active && dev->handles[i].ctx_id == cid) {
                memset(dev->handles[i].data, 0, (size_t)dev->handles[i].size);
                free(dev->handles[i].data);
                dev->used_ram_bytes -= dev->handles[i].size;
                dev->handles[i].data = NULL;
                dev->handles[i].active = false;
                dev->handles[i].refcount = 0U;
            }
        }
        return;
    }
    case UNCP_OP_ADMIN_PROFILE_LOAD: {
        uint32_t i;
        for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
            if (dev->ctxs[i].active) {
                *out_sct = UNCP_SCT_CMD_SPEC;
                *out_sc = UNCP_SC_HANDLE_BUSY;
                *out_dnr = 1U;
                return;
            }
        }
        for (i = 0U; i < UNCP_DEV_MAX_GRAPHS; ++i) {
            if (dev->graphs[i].active) {
                *out_sct = UNCP_SCT_CMD_SPEC;
                *out_sc = UNCP_SC_HANDLE_BUSY;
                *out_dnr = 1U;
                return;
            }
        }
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_UNSUPPORTED_OP;
        *out_dnr = 1U;
        return;
    }
    case UNCP_OP_ADMIN_SET_POWER_LIMIT: {
        uint32_t target = sqe->cdw10;
        if (target < 150000U) {
            target = 150000U;
        }
        if (target > 350000U) {
            target = 350000U;
        }
        dev->pwr_cap_mw = target;
        *out_res = (uint64_t)target;
        return;
    }
    case UNCP_OP_ADMIN_GET_LOG_PAGE: {
        uint32_t page_id = sqe->cdw10;
        uint8_t log_buf[64];
        uint64_t xfer_len;
        if ((page_id != UNCP_LOG_PAGE_ERROR && page_id != UNCP_LOG_PAGE_THERMAL_PWR)
            || sqe->length < 8U || sqe->length > 4096U) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        memset(log_buf, 0, sizeof(log_buf));
        if (page_id == UNCP_LOG_PAGE_ERROR) {
            write_le32(&log_buf[0], dev->error_count);
            write_le32(&log_buf[4], dev->last_error_code);
            write_le32(&log_buf[8], dev->fault_code);
            write_le32(&log_buf[12], dev->dev_gen);
        } else {
            write_le32(&log_buf[0], 0x28322B30U);
            write_le32(&log_buf[4], 210000U);
            write_le32(&log_buf[8], dev->pwr_cap_mw);
            write_le32(&log_buf[12], 1800U);
        }
        xfer_len = sqe->length < sizeof(log_buf) ? sqe->length : sizeof(log_buf);
        if (dma_write_to_host(
                dev, sqe->dst_handle, (sqe->flags & UNCP_SQE_FLAG_DST_SGL) != 0U,
                log_buf, xfer_len, out_sct, out_sc) != 0) {
            *out_dnr = 1U;
            return;
        }
        *out_res = xfer_len;
        return;
    }
    case UNCP_OP_ADMIN_ABORT: {
        uint16_t target_sqid = (uint16_t)(sqe->cdw10 & 0xFFFFU);
        uint16_t target_cid = (uint16_t)((sqe->cdw10 >> 16U) & 0xFFFFU);
        uint32_t i;
        if (target_sqid == 0U) {
            for (i = 0U; i < UNCP_MAX_AER_SLOTS; ++i) {
                if (dev->aer_slots[i].active && dev->aer_slots[i].cid == target_cid) {
                    uint16_t sq_id = dev->aer_slots[i].sq_id;
                    uint32_t sq_head = dev->aer_slots[i].sq_head;
                    dev->aer_slots[i].active = false;
                    enqueue_cqe(dev, 0U, sq_id, sq_head, target_cid, 0ULL, UNCP_SCT_GENERIC, UNCP_SC_ABORTED, 0U);
                    *out_res = 0ULL;
                    return;
                }
            }
        } else if (target_sqid < UNCP_DEV_MAX_QUEUES && dev->sqs[target_sqid].active
                   && dev->sqs[target_sqid].stalled && dev->sqs[target_sqid].wait_cid == target_cid) {
            abort_sq_head_entry(dev, target_sqid);
            drain_sq(dev, target_sqid);
            *out_res = 0ULL;
            return;
        }
        *out_res = 1ULL;
        return;
    }
    case UNCP_OP_ADMIN_QUERY_OP_SUPPORT: {
        uint8_t qop = (uint8_t)(sqe->cdw10 & 0xFFU);
        uint8_t src_dt = (uint8_t)(sqe->cdw11 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw11 >> 8U) & 0xFFU);
        uint8_t wt_dt = (uint8_t)((sqe->cdw11 >> 16U) & 0xFFU);
        uint8_t acc_dt = (uint8_t)((sqe->cdw11 >> 24U) & 0xFFU);
        if ((sqe->cdw10 & 0xFFFFFF00U) != 0U || sqe->length != 0ULL
            || (sqe->flags & UNCP_SQE_FLAG_RSVD_MASK) != 0U) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        *out_res = uncp_query_op_support_mask_flags(qop, src_dt, dst_dt, wt_dt, acc_dt, sqe->cdw12);
        return;
    }
    case UNCP_OP_ADMIN_QUERY_OP_CAPS: {
        uint8_t qop = (uint8_t)(sqe->cdw10 & 0xFFU);
        uint8_t cap_page = (uint8_t)((sqe->cdw10 >> 8U) & 0xFFU);
        uint16_t rsvd_top = (uint16_t)((sqe->cdw10 >> 16U) & 0xFFFFU);
        bool filter_dt = (sqe->cdw12 & 0x1U) != 0U;
        uint8_t src_dt = (uint8_t)(sqe->cdw11 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw11 >> 8U) & 0xFFU);
        uint8_t wt_dt = (uint8_t)((sqe->cdw11 >> 16U) & 0xFFU);
        uint8_t acc_dt = (uint8_t)((sqe->cdw11 >> 24U) & 0xFFU);
        struct uncp_op_cap_desc desc;

        if (sqe->length < sizeof(desc) || cap_page != 0U || rsvd_top != 0U
            || (sqe->cdw12 & 0xFFFFFFFEU) != 0U
            || qop < UNCP_OP_GEMM || qop > UNCP_OP_TENSOR_CONCAT) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_fill_op_cap_desc(qop, filter_dt, src_dt, dst_dt, wt_dt, acc_dt, &desc);
        if (dma_write_to_host(
                dev, sqe->dst_handle, (sqe->flags & UNCP_SQE_FLAG_DST_SGL) != 0U,
                (const uint8_t *)&desc, sizeof(desc), out_sct, out_sc) != 0) {
            *out_dnr = 1U;
            return;
        }
        *out_res = (uint64_t)sizeof(desc);
        return;
    }
    default:
        *out_sc = UNCP_SC_INVALID_OPCODE;
        *out_dnr = 1U;
        return;
    }
}

/** @brief Graph compiler/executor handle lookup callback. */
static int graph_handle_lookup(
    void *opaque,
    uint64_t handle,
    uint32_t ctx_id,
    struct uncp_handle_view *out_view,
    uint8_t *err_sct,
    uint8_t *err_sc
) {
    struct uncp_pci_dev *dev = (struct uncp_pci_dev *)opaque;
    struct uncp_handle_state *h = lookup_handle(dev, handle, ctx_id, err_sct, err_sc);
    if (h == NULL) {
        return -1;
    }
    out_view->data = h->data;
    out_view->size = h->size;
    return 0;
}

/** @brief Graph compiler/executor handle refcount adjustment callback. */
static void graph_handle_ref(void *opaque, uint64_t handle, int delta) {
    struct uncp_pci_dev *dev = (struct uncp_pci_dev *)opaque;
    uint32_t i;
    for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
        if (dev->handles[i].active && dev->handles[i].handle == handle) {
            if (delta > 0) {
                dev->handles[i].refcount += (uint32_t)delta;
            } else if (delta < 0 && dev->handles[i].refcount >= (uint32_t)(-delta)) {
                dev->handles[i].refcount -= (uint32_t)(-delta);
            }
            return;
        }
    }
}

/** @brief Read contiguous or SGL-backed host payload into a malloc'd snapshot buffer. */
static uint8_t *read_host_payload_snap(
    struct uncp_pci_dev *dev,
    uint64_t addr,
    uint64_t length,
    bool is_sgl,
    uint8_t *out_sct,
    uint8_t *out_sc
) {
    uint8_t *buf;
    if (length == 0ULL || length > (16ULL * 1024ULL * 1024ULL)) {
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_GRAPH_INVALID;
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)length);
    if (buf == NULL) {
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_OUT_OF_MEMORY;
        return NULL;
    }
    if (dma_read_from_host(dev, addr, is_sgl, buf, length, out_sct, out_sc) != 0) {
        free(buf);
        return NULL;
    }
    return buf;
}

/** @brief Execute an I/O queue command from immutable SQE snapshot. */
static void exec_io_sqe(
    struct uncp_pci_dev *dev,
    const struct uncp_sqe *sqe,
    uint64_t *out_res,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    *out_res = 0ULL;
    *out_sct = UNCP_SCT_GENERIC;
    *out_sc = UNCP_SC_SUCCESS;
    *out_dnr = 0U;

    if (sqe->opcode == UNCP_OP_NOP) {
        *out_res = ((uint64_t)sqe->cdw11 << 32U) | (uint64_t)sqe->cdw10;
        return;
    }

    if (!find_ctx(dev, sqe->ctx_id)) {
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_INVALID_CTX;
        *out_dnr = 1U;
        return;
    }

    switch (sqe->opcode) {
    case UNCP_OP_MEM_ALLOC: {
        uint64_t align = sqe->cdw10 == 0U ? 4096ULL : (uint64_t)sqe->cdw10;
        uint64_t aligned;
        uint32_t i;
        if (sqe->length == 0ULL || align < 4096ULL || align > (1ULL << 30U)
            || (align & (align - 1ULL)) != 0ULL || sqe->length > (UINT64_MAX - (align - 1ULL))) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        aligned = (sqe->length + (align - 1ULL)) & ~(align - 1ULL);
        if (aligned > (dev->device_ram_bytes - dev->used_ram_bytes)) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_OUT_OF_MEMORY;
            return;
        }
        for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
            if (!dev->handles[i].active) {
                uint8_t *buf = (uint8_t *)calloc(1U, (size_t)aligned);
                uint64_t h;
                if (buf == NULL) {
                    *out_sct = UNCP_SCT_CMD_SPEC;
                    *out_sc = UNCP_SC_OUT_OF_MEMORY;
                    return;
                }
                h = ((uint64_t)dev->dev_gen << 32U) | (uint64_t)(dev->next_handle_seq++);
                dev->handles[i].active = true;
                dev->handles[i].handle = h;
                dev->handles[i].ctx_id = sqe->ctx_id;
                dev->handles[i].size = aligned;
                dev->handles[i].refcount = 0U;
                dev->handles[i].data = buf;
                dev->used_ram_bytes += aligned;
                *out_res = h;
                return;
            }
        }
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_OUT_OF_MEMORY;
        return;
    }
    case UNCP_OP_MEM_FREE: {
        struct uncp_handle_state *h = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (h == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (h->refcount > 0U) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_HANDLE_BUSY;
            *out_dnr = 1U;
            return;
        }
        memset(h->data, 0, (size_t)h->size);
        free(h->data);
        dev->used_ram_bytes -= h->size;
        h->data = NULL;
        h->active = false;
        h->handle = 0ULL;
        return;
    }
    case UNCP_OP_DMA_H2D: {
        struct uncp_handle_state *dst = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (dst == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (!check_bounds_u64(sqe->param_addr, sqe->length, dst->size)) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_BOUNDS_VIOLATION;
            *out_dnr = 1U;
            return;
        }
        if (dma_read_from_host(
                dev, sqe->src_handle, (sqe->flags & UNCP_SQE_FLAG_SRC_SGL) != 0U,
                dst->data + sqe->param_addr, sqe->length, out_sct, out_sc) != 0) {
            *out_dnr = 1U;
        }
        return;
    }
    case UNCP_OP_DMA_D2H: {
        struct uncp_handle_state *src = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        if (src == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (!check_bounds_u64(sqe->param_addr, sqe->length, src->size)) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_BOUNDS_VIOLATION;
            *out_dnr = 1U;
            return;
        }
        if (dma_write_to_host(
                dev, sqe->dst_handle, (sqe->flags & UNCP_SQE_FLAG_DST_SGL) != 0U,
                src->data + sqe->param_addr, sqe->length, out_sct, out_sc) != 0) {
            *out_dnr = 1U;
        }
        return;
    }
    case UNCP_OP_MEM_COPY_D2D: {
        struct uncp_handle_state *dst = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *src;
        uint64_t dst_off = ((uint64_t)sqe->cdw11 << 32U) | (uint64_t)sqe->cdw10;
        uint64_t src_off = ((uint64_t)sqe->cdw13 << 32U) | (uint64_t)sqe->cdw12;
        if (dst == NULL) {
            *out_dnr = 1U;
            return;
        }
        src = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        if (src == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (!check_bounds_u64(dst_off, sqe->length, dst->size)
            || !check_bounds_u64(src_off, sqe->length, src->size)) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_BOUNDS_VIOLATION;
            *out_dnr = 1U;
            return;
        }
        if (sqe->length > 0ULL) {
            memmove(dst->data + dst_off, src->data + src_off, (size_t)sqe->length);
        }
        return;
    }
    case UNCP_OP_MEM_FILL: {
        struct uncp_handle_state *dst = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        uint32_t pat = sqe->cdw10;
        uint8_t pat_bytes[4];
        uint64_t off;
        if (dst == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (!check_bounds_u64(sqe->param_addr, sqe->length, dst->size)) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_BOUNDS_VIOLATION;
            *out_dnr = 1U;
            return;
        }
        pat_bytes[0] = (uint8_t)(pat & 0xFFU);
        pat_bytes[1] = (uint8_t)((pat >> 8U) & 0xFFU);
        pat_bytes[2] = (uint8_t)((pat >> 16U) & 0xFFU);
        pat_bytes[3] = (uint8_t)((pat >> 24U) & 0xFFU);
        for (off = 0ULL; off < sqe->length; ++off) {
            dst->data[sqe->param_addr + off] = pat_bytes[off & 3ULL];
        }
        return;
    }
    case UNCP_OP_GEMM:
    case UNCP_OP_GEMV: {
        struct uncp_handle_state *ha = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hb;
        struct uncp_handle_state *hy;
        uint32_t m = sqe->cdw10;
        uint32_t n = sqe->cdw11;
        uint32_t k = sqe->cdw12;
        uint8_t src_dt = (uint8_t)(sqe->cdw13 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw13 >> 8U) & 0xFFU);
        uint8_t wt_dt = (uint8_t)((sqe->cdw13 >> 16U) & 0xFFU);
        uint8_t acc_dt = (uint8_t)((sqe->cdw13 >> 24U) & 0xFFU);
        if (ha == NULL) {
            *out_dnr = 1U;
            return;
        }
        hb = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
        if (hb == NULL) {
            *out_dnr = 1U;
            return;
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (hy == ha || hy == hb || (sqe->opcode == UNCP_OP_GEMV && m != 1U)
            || (sqe->cdw15 & UNCP_GEMM_FLAG_HAS_BIAS) != 0U) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_gemm_core(
            ha->data, ha->size,
            hb->data, hb->size,
            NULL, 0ULL,
            hy->data, hy->size,
            m, n, k,
            src_dt, dst_dt, wt_dt, acc_dt,
            sqe->cdw14, sqe->cdw15,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_RMS_NORM: {
        struct uncp_handle_state *hx = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hw = NULL;
        struct uncp_handle_state *hy;
        bool no_weight = (sqe->cdw14 & UNCP_NORM_FLAG_NO_WEIGHT) != 0U;
        uint8_t src_dt = (uint8_t)(sqe->cdw13 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw13 >> 8U) & 0xFFU);
        if (hx == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (!no_weight) {
            hw = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
            if (hw == NULL) {
                *out_dnr = 1U;
                return;
            }
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if ((hy == hx && src_dt != dst_dt) || (!no_weight && hy == hw)) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_rms_norm_core(
            hx->data, hx->size,
            hw != NULL ? hw->data : NULL, hw != NULL ? hw->size : 0ULL,
            hy->data, hy->size,
            sqe->cdw10, sqe->cdw11, sqe->cdw12,
            src_dt, dst_dt, src_dt, sqe->cdw14,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_LAYER_NORM: {
        struct uncp_handle_state *hx = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hp = NULL;
        struct uncp_handle_state *hy;
        bool no_weight = (sqe->cdw14 & UNCP_NORM_FLAG_NO_WEIGHT) != 0U;
        bool no_bias = (sqe->cdw14 & UNCP_NORM_FLAG_NO_BIAS) != 0U;
        uint8_t src_dt = (uint8_t)(sqe->cdw13 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw13 >> 8U) & 0xFFU);
        if (hx == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (!no_weight && !no_bias) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        if (!no_weight || !no_bias) {
            hp = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
            if (hp == NULL) {
                *out_dnr = 1U;
                return;
            }
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if ((hy == hx && src_dt != dst_dt) || (hp != NULL && hy == hp)) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_layer_norm_core(
            hx->data, hx->size,
            (!no_weight && hp != NULL) ? hp->data : NULL, (!no_weight && hp != NULL) ? hp->size : 0ULL,
            (!no_bias && hp != NULL) ? hp->data : NULL, (!no_bias && hp != NULL) ? hp->size : 0ULL,
            hy->data, hy->size,
            sqe->cdw10, sqe->cdw11, sqe->cdw12,
            src_dt, dst_dt, src_dt, src_dt, sqe->cdw14,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_ROPE: {
        struct uncp_handle_state *hx = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hpos = NULL;
        struct uncp_handle_state *hy;
        uint8_t flags = (uint8_t)(sqe->cdw15 & 0xFFU);
        uint8_t dtype = (uint8_t)((sqe->cdw15 >> 8U) & 0xFFU);
        uint16_t rotary_dim = (uint16_t)((sqe->cdw15 >> 16U) & 0xFFFFU);
        if (hx == NULL) {
            *out_dnr = 1U;
            return;
        }
        if ((flags & (UNCP_ROPE_FLAG_EXEC_SEQ_POS | UNCP_ROPE_FLAG_SCALED)) != 0U
            || sqe->length != 0ULL) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        if ((flags & UNCP_ROPE_FLAG_POS_IDS) != 0U) {
            hpos = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
            if (hpos == NULL) {
                *out_dnr = 1U;
                return;
            }
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (hpos != NULL && hy == hpos) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_rope_core(
            hx->data, hx->size,
            hpos != NULL ? hpos->data : NULL, hpos != NULL ? hpos->size : 0ULL, UNCP_DTYPE_INT32,
            hy->data, hy->size,
            1U, sqe->cdw10, sqe->cdw11, sqe->cdw12,
            sqe->cdw13, sqe->cdw14, rotary_dim, dtype, flags,
            NULL, NULL, 0ULL,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_ACT: {
        struct uncp_handle_state *hx = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hup = NULL;
        struct uncp_handle_state *hy;
        bool is_gated = (sqe->cdw11 == UNCP_ACT_SWIGLU_GATED || sqe->cdw11 == UNCP_ACT_GEGLU_GATED);
        uint8_t src_dt = (uint8_t)(sqe->cdw12 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw12 >> 8U) & 0xFFU);
        if (hx == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (is_gated) {
            hup = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
            if (hup == NULL) {
                *out_dnr = 1U;
                return;
            }
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if ((is_gated && (hy == hx || hy == hup)) || (!is_gated && hy == hx && src_dt != dst_dt)) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_act_core(
            hx->data, hx->size,
            hup != NULL ? hup->data : NULL, hup != NULL ? hup->size : 0ULL,
            hy->data, hy->size,
            sqe->cdw10, sqe->cdw11, src_dt, dst_dt,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_SOFTMAX: {
        struct uncp_handle_state *hx = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hy;
        uint8_t src_dt = (uint8_t)(sqe->cdw12 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw12 >> 8U) & 0xFFU);
        if (hx == NULL) {
            *out_dnr = 1U;
            return;
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (hy == hx && src_dt != dst_dt) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_softmax_core(
            hx->data, hx->size,
            hy->data, hy->size,
            sqe->cdw10, sqe->cdw11, src_dt, dst_dt, sqe->cdw13,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_EMBED_LOOKUP: {
        struct uncp_handle_state *hids = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *htbl;
        struct uncp_handle_state *hy;
        uint8_t tbl_dt = (uint8_t)(sqe->cdw13 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw13 >> 8U) & 0xFFU);
        if (hids == NULL) {
            *out_dnr = 1U;
            return;
        }
        htbl = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
        if (htbl == NULL) {
            *out_dnr = 1U;
            return;
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (hy == hids || hy == htbl) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_embed_lookup_core(
            hids->data, hids->size,
            htbl->data, htbl->size,
            hy->data, hy->size,
            sqe->cdw10, sqe->cdw11, sqe->cdw12,
            UNCP_DTYPE_INT32, tbl_dt, dst_dt,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_ELEMWISE: {
        struct uncp_handle_state *ha = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hb = NULL;
        struct uncp_handle_state *hy;
        uint8_t src_dt = (uint8_t)(sqe->cdw12 & 0xFFU);
        uint8_t dst_dt = (uint8_t)((sqe->cdw12 >> 8U) & 0xFFU);
        if (ha == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (sqe->cdw11 != UNCP_ELEM_SCALE) {
            hb = lookup_handle(dev, sqe->param_addr, sqe->ctx_id, out_sct, out_sc);
            if (hb == NULL) {
                *out_dnr = 1U;
                return;
            }
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if ((hy == ha || (hb != NULL && hy == hb)) && src_dt != dst_dt) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_elemwise_core(
            ha->data, ha->size,
            hb != NULL ? hb->data : NULL, hb != NULL ? hb->size : 0ULL,
            hy->data, hy->size,
            sqe->cdw10, sqe->cdw11, src_dt, dst_dt, sqe->cdw13,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_QUANT_CAST: {
        struct uncp_handle_state *hx = lookup_handle(dev, sqe->src_handle, sqe->ctx_id, out_sct, out_sc);
        struct uncp_handle_state *hy;
        if (hx == NULL) {
            *out_dnr = 1U;
            return;
        }
        hy = lookup_handle(dev, sqe->dst_handle, sqe->ctx_id, out_sct, out_sc);
        if (hy == NULL) {
            *out_dnr = 1U;
            return;
        }
        if (hy == hx) {
            *out_sc = UNCP_SC_INVALID_FIELD;
            *out_dnr = 1U;
            return;
        }
        uncp_exec_quant_cast_core(
            hx->data, hx->size,
            hy->data, hy->size,
            sqe->cdw10, (uint8_t)sqe->cdw11, (uint8_t)sqe->cdw12,
            sqe->cdw13, sqe->cdw14,
            out_sct, out_sc, out_dnr
        );
        return;
    }
    case UNCP_OP_SDPA:
    case UNCP_OP_MOE_ROUTE:
    case UNCP_OP_MOE_GROUPED_GEMM:
    case UNCP_OP_MOE_COMBINE:
    case UNCP_OP_TENSOR_CONCAT: {
        *out_sc = UNCP_SC_INVALID_FIELD;
        *out_dnr = 1U;
        return;
    }
    case UNCP_OP_GRAPH_COMPILE: {
        uint8_t *dag_snap;
        uint32_t g_slot = UNCP_DEV_MAX_GRAPHS;
        uint32_t i;
        uint64_t new_gh;
        for (i = 0U; i < UNCP_DEV_MAX_GRAPHS; ++i) {
            if (!dev->graphs[i].active) {
                g_slot = i;
                break;
            }
        }
        if (g_slot == UNCP_DEV_MAX_GRAPHS) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_OUT_OF_MEMORY;
            return;
        }
        dag_snap = read_host_payload_snap(
            dev, sqe->src_handle, sqe->length, (sqe->flags & UNCP_SQE_FLAG_SRC_SGL) != 0U, out_sct, out_sc
        );
        if (dag_snap == NULL) {
            *out_dnr = 1U;
            return;
        }
        new_gh = ((uint64_t)dev->dev_gen << 32U) | (uint64_t)(dev->next_graph_seq++);
        if (uncp_graph_compile_from_buf(
                dag_snap, sqe->length, sqe->ctx_id, new_gh,
                graph_handle_lookup, graph_handle_ref, dev,
                &dev->graphs[g_slot], out_res, out_sct, out_sc, out_dnr) == 0) {
            *out_res = new_gh;
        }
        free(dag_snap);
        return;
    }
    case UNCP_OP_GRAPH_EXEC: {
        struct uncp_compiled_graph *g = NULL;
        uint8_t *args_snap;
        uint32_t i;
        if (sqe->dst_handle == 0ULL) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_INVALID_HANDLE;
            *out_dnr = 1U;
            return;
        }
        for (i = 0U; i < UNCP_DEV_MAX_GRAPHS; ++i) {
            if (dev->graphs[i].active && dev->graphs[i].graph_handle == sqe->dst_handle) {
                g = &dev->graphs[i];
                break;
            }
        }
        if (g == NULL) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_INVALID_HANDLE;
            *out_dnr = 1U;
            return;
        }
        if (g->ctx_id != sqe->ctx_id) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_INVALID_CTX;
            *out_dnr = 1U;
            return;
        }
        args_snap = read_host_payload_snap(
            dev, sqe->param_addr, sqe->length, (sqe->flags & UNCP_SQE_FLAG_SGL_PARAM) != 0U, out_sct, out_sc
        );
        if (args_snap == NULL) {
            *out_dnr = 1U;
            return;
        }
        uncp_graph_exec_from_buf(
            g, args_snap, sqe->length, graph_handle_lookup, dev, out_sct, out_sc, out_dnr
        );
        free(args_snap);
        return;
    }
    case UNCP_OP_GRAPH_DESTROY: {
        uint32_t i;
        if (sqe->dst_handle == 0ULL) {
            *out_sct = UNCP_SCT_CMD_SPEC;
            *out_sc = UNCP_SC_INVALID_HANDLE;
            *out_dnr = 1U;
            return;
        }
        for (i = 0U; i < UNCP_DEV_MAX_GRAPHS; ++i) {
            if (dev->graphs[i].active && dev->graphs[i].graph_handle == sqe->dst_handle) {
                if (dev->graphs[i].ctx_id != sqe->ctx_id) {
                    *out_sct = UNCP_SCT_CMD_SPEC;
                    *out_sc = UNCP_SC_INVALID_CTX;
                    *out_dnr = 1U;
                    return;
                }
                uncp_graph_free(&dev->graphs[i], graph_handle_ref, dev);
                return;
            }
        }
        *out_sct = UNCP_SCT_CMD_SPEC;
        *out_sc = UNCP_SC_INVALID_HANDLE;
        *out_dnr = 1U;
        return;
    }
    default:
        *out_sc = UNCP_SC_INVALID_OPCODE;
        *out_dnr = 1U;
        return;
    }
}

static void drain_sq(struct uncp_pci_dev *dev, uint16_t sq_id);

/** @brief Wake any SQs stalled on OP_FENCE WAIT whose timeline condition is now met. */
static void resume_stalled_sqs(struct uncp_pci_dev *dev, uint32_t ctx_id, uint16_t fence_id) {
    uint16_t q;
    struct uncp_ctx_state *ctx = lookup_ctx(dev, ctx_id);
    if (ctx == NULL || fence_id >= UNCP_MAX_FENCES) {
        return;
    }
    for (q = 1U; q < UNCP_DEV_MAX_QUEUES; ++q) {
        struct uncp_sq_state *sq = &dev->sqs[q];
        if (sq->active && sq->stalled && sq->wait_ctx_id == ctx_id
            && sq->wait_fence_id == fence_id && ctx->fences[fence_id] >= sq->wait_val) {
            sq->stalled = false;
            drain_sq(dev, q);
        }
    }
}

/** @brief Drain pending SQEs from SQ[sq_id] until empty or stalled on OP_FENCE WAIT. */
static void drain_sq(struct uncp_pci_dev *dev, uint16_t sq_id) {
    struct uncp_sq_state *sq = &dev->sqs[sq_id];
    uint32_t d = sq->depth;

    while (sq->active && !sq->stalled && sq->head != sq->tail) {
        uint32_t slot = sq->head;
        struct uncp_sqe sqe_snap;
        uint64_t res = 0ULL;
        uint8_t sct = UNCP_SCT_GENERIC;
        uint8_t sc = UNCP_SC_SUCCESS;
        uint8_t dnr = 0U;

        if (dev->bus.dma_read(dev->bus.opaque, sq->base_addr + (uint64_t)slot * 64ULL, &sqe_snap, 64U) != 0) {
            dev->fault_code = UNCP_FAULT_DMA_FATAL;
            dev->csts |= UNCP_CSTS_CFS;
            return;
        }
        if ((sqe_snap.flags & UNCP_SQE_FLAG_RSVD_MASK) != 0U) {
            sq->head = (slot + 1U) % d;
            sc = UNCP_SC_INVALID_FIELD;
            dnr = 1U;
            enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, res, sct, sc, dnr);
            continue;
        }
        if (sq_id == 0U && sqe_snap.opcode == UNCP_OP_ADMIN_ASYNC_EVENT_REQ) {
            uint32_t ai;
            sq->head = (slot + 1U) % d;
            if (dev->has_pending_aer) {
                uint64_t ev = dev->pending_aer_payload;
                dev->has_pending_aer = false;
                dev->pending_aer_payload = 0ULL;
                enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, ev, UNCP_SCT_GENERIC, UNCP_SC_SUCCESS, 0U);
                continue;
            }
            for (ai = 0U; ai < UNCP_MAX_AER_SLOTS; ++ai) {
                if (!dev->aer_slots[ai].active) {
                    dev->aer_slots[ai].active = true;
                    dev->aer_slots[ai].cid = sqe_snap.cid;
                    dev->aer_slots[ai].sq_id = sq_id;
                    dev->aer_slots[ai].sq_head = sq->head;
                    break;
                }
            }
            if (ai == UNCP_MAX_AER_SLOTS) {
                enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, 0ULL, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
            }
            continue;
        }
        if (sq_id != 0U && sqe_snap.opcode == UNCP_OP_FENCE) {
            uint16_t fid = (uint16_t)(sqe_snap.cdw10 & 0xFFFFU);
            uint32_t fop = (sqe_snap.cdw10 >> 16U) & 0xFFFFU;
            uint64_t fval = ((uint64_t)sqe_snap.cdw12 << 32U) | (uint64_t)sqe_snap.cdw11;
            struct uncp_ctx_state *ctx = lookup_ctx(dev, sqe_snap.ctx_id);
            if (ctx == NULL) {
                sq->head = (slot + 1U) % d;
                enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, 0ULL, UNCP_SCT_CMD_SPEC, UNCP_SC_INVALID_CTX, 1U);
                continue;
            }
            if (fid >= UNCP_MAX_FENCES || fop > 1U) {
                sq->head = (slot + 1U) % d;
                enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, 0ULL, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                continue;
            }
            if (fop == 0U && ctx->fences[fid] < fval) {
                sq->stalled = true;
                sq->wait_ctx_id = sqe_snap.ctx_id;
                sq->wait_fence_id = fid;
                sq->wait_cid = sqe_snap.cid;
                sq->wait_val = fval;
                return;
            }
            sq->head = (slot + 1U) % d;
            if (fop == 1U && fval > ctx->fences[fid]) {
                ctx->fences[fid] = fval;
            }
            enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, 0ULL, UNCP_SCT_GENERIC, UNCP_SC_SUCCESS, 0U);
            if (fop == 1U) {
                resume_stalled_sqs(dev, sqe_snap.ctx_id, fid);
            }
            continue;
        }

        sq->head = (slot + 1U) % d;
        if (sq_id == 0U) {
            exec_admin_sqe(dev, &sqe_snap, &res, &sct, &sc, &dnr);
        } else {
            exec_io_sqe(dev, &sqe_snap, &res, &sct, &sc, &dnr);
        }
        enqueue_cqe(dev, sq->cq_id, sq_id, sq->head, sqe_snap.cid, res, sct, sc, dnr);
    }
}

/** @brief Process newly published modular SQ interval on doorbell write (Q0.1 + Q0.3). */
static void process_sq_doorbell(struct uncp_pci_dev *dev, uint16_t sq_id, uint32_t new_tail) {
    struct uncp_sq_state *sq;
    uint32_t d;
    uint32_t old_tail;
    uint32_t free_slots;
    uint32_t delta;

    if (sq_id >= UNCP_DEV_MAX_QUEUES || !dev->sqs[sq_id].active) {
        latch_doorbell_fault(dev);
        return;
    }
    sq = &dev->sqs[sq_id];
    d = sq->depth;
    if (new_tail >= d) {
        latch_doorbell_fault(dev);
        return;
    }
    old_tail = sq->tail;
    free_slots = (d - 1U) - ((old_tail - sq->head + d) % d);
    delta = (new_tail - old_tail + d) % d;
    if (delta > free_slots) {
        latch_doorbell_fault(dev);
        return;
    }
    sq->tail = new_tail;
    drain_sq(dev, sq_id);
}

uint32_t uncp_pci_dev_cfg_read(struct uncp_pci_dev *dev, uint32_t offset, unsigned size) {
    uint32_t val = 0U;
    unsigned i;

    if (dev == NULL || offset >= UNCP_DEV_CFG_SPACE_SIZE || (size != 1U && size != 2U && size != 4U)
        || (offset + size) > UNCP_DEV_CFG_SPACE_SIZE) {
        return 0xFFFFFFFFU;
    }
    for (i = 0U; i < size; ++i) {
        val |= ((uint32_t)dev->cfg[offset + i]) << (8U * i);
    }
    return val;
}

void uncp_pci_dev_cfg_write(struct uncp_pci_dev *dev, uint32_t offset, uint32_t val, unsigned size) {
    unsigned i;

    if (dev == NULL || offset >= UNCP_DEV_CFG_SPACE_SIZE || (size != 1U && size != 2U && size != 4U)
        || (offset + size) > UNCP_DEV_CFG_SPACE_SIZE) {
        return;
    }
    if (offset == 0x48U && (val & (1U << 15U)) != 0U) {
        uncp_pci_dev_flr(dev);
        return;
    }
    if (offset == 0x04U && size >= 2U) {
        for (i = 0U; i < size; ++i) {
            dev->cfg[offset + i] = (uint8_t)((val >> (8U * i)) & 0xFFU);
        }
    }
}

uint64_t uncp_pci_dev_bar0_read(struct uncp_pci_dev *dev, uint64_t offset, unsigned size) {
    if (dev == NULL || (size != 4U && size != 8U)) {
        return 0xFFFFFFFFFFFFFFFFULL;
    }
    switch (offset) {
    case UNCP_REG_CAP:
        return dev->cap;
    case UNCP_REG_CAP + 4U:
        return dev->cap >> 32U;
    case UNCP_REG_VS:
        return UNCP_SPEC_VERSION_0_3;
    case UNCP_REG_INTMS:
    case UNCP_REG_INTMC:
        return dev->intms;
    case UNCP_REG_CC:
        return dev->cc;
    case UNCP_REG_CSTS:
        return dev->csts;
    case UNCP_REG_AQA:
        return dev->aqa;
    case UNCP_REG_ASQ:
        return size == 8U ? dev->asq : (dev->asq & 0xFFFFFFFFULL);
    case UNCP_REG_ASQ + 4U:
        return dev->asq >> 32U;
    case UNCP_REG_ACQ:
        return size == 8U ? dev->acq : (dev->acq & 0xFFFFFFFFULL);
    case UNCP_REG_ACQ + 4U:
        return dev->acq >> 32U;
    case UNCP_REG_LINK_STAT:
        return 5ULL | (16ULL << 4U) | (5ULL << 11U) | (16ULL << 15U) | (1ULL << 21U) | (2048ULL << 32U);
    case UNCP_REG_NPU_STAT:
        return 0x0001000FU;
    case UNCP_REG_THERM:
        return 0x28322B30U;
    case UNCP_REG_PWR_NOW:
        return 210000U;
    case UNCP_REG_PWR_CAP:
        return dev->pwr_cap_mw;
    case UNCP_REG_THROT_STAT:
        return (1800ULL << 16U);
    case UNCP_REG_FAULT_CODE:
        return dev->fault_code;
    case UNCP_REG_DEV_GEN:
        return dev->dev_gen;
    default:
        return 0ULL;
    }
}

void uncp_pci_dev_bar0_write(struct uncp_pci_dev *dev, uint64_t offset, uint64_t val, unsigned size) {
    if (dev == NULL || (size != 4U && size != 8U)) {
        return;
    }
    if (offset >= UNCP_REG_DOORBELL_BASE) {
        uint64_t db_rel = offset - UNCP_REG_DOORBELL_BASE;
        uint64_t idx;
        if ((db_rel % 4ULL) != 0ULL) {
            latch_doorbell_fault(dev);
            return;
        }
        idx = db_rel / 4ULL;
        if (idx >= (uint64_t)(UNCP_DEV_MAX_QUEUES * 2U)) {
            latch_doorbell_fault(dev);
            return;
        }
        if ((idx % 2ULL) == 1ULL) {
            uint16_t cq_id = (uint16_t)(idx / 2ULL);
            struct uncp_cq_state *cq = &dev->cqs[cq_id];
            uint32_t new_head = (uint32_t)val;
            uint32_t pending_cqes;
            uint32_t delta_cq;
            if (!cq->active || new_head >= cq->depth) {
                latch_doorbell_fault(dev);
                return;
            }
            pending_cqes = (cq->tail - cq->head + cq->depth) % cq->depth;
            delta_cq = (new_head - cq->head + cq->depth) % cq->depth;
            if (delta_cq > pending_cqes) {
                latch_doorbell_fault(dev);
                return;
            }
            cq->head = new_head;
            drain_cq(dev, cq_id);
        } else {
            process_sq_doorbell(dev, (uint16_t)(idx / 2ULL), (uint32_t)val);
        }
        return;
    }

    switch (offset) {
    case UNCP_REG_INTMS:
        dev->intms |= (uint32_t)val;
        break;
    case UNCP_REG_INTMC:
        dev->intms &= ~(uint32_t)val;
        break;
    case UNCP_REG_AQA:
        dev->aqa = (uint32_t)val;
        break;
    case UNCP_REG_ASQ:
        if (size == 8U) {
            dev->asq = val;
        } else {
            dev->asq = (dev->asq & 0xFFFFFFFF00000000ULL) | (val & 0xFFFFFFFFULL);
        }
        break;
    case UNCP_REG_ASQ + 4U:
        dev->asq = (dev->asq & 0x00000000FFFFFFFFULL) | ((val & 0xFFFFFFFFULL) << 32U);
        break;
    case UNCP_REG_ACQ:
        if (size == 8U) {
            dev->acq = val;
        } else {
            dev->acq = (dev->acq & 0xFFFFFFFF00000000ULL) | (val & 0xFFFFFFFFULL);
        }
        break;
    case UNCP_REG_ACQ + 4U:
        dev->acq = (dev->acq & 0x00000000FFFFFFFFULL) | ((val & 0xFFFFFFFFULL) << 32U);
        break;
    case UNCP_REG_NSSR:
        if ((uint32_t)val == UNCP_NSSR_TRIGGER) {
            reset_internal_state(dev, true, true);
        }
        break;
    case UNCP_REG_CC: {
        uint32_t old_en = dev->cc & UNCP_CC_EN;
        uint32_t new_cc = (uint32_t)val;
        uint32_t new_en = new_cc & UNCP_CC_EN;
        bool bad_cc_bits = ((new_cc & 0xFE00000EU) != 0U)
            || ((new_cc & 0x00003870U) != 0U)
            || ((new_cc & 0x00000780U) != 0U)
            || ((new_cc & UNCP_CC_SHN_MASK) == UNCP_CC_SHN_MASK);
        if (bad_cc_bits) {
            dev->csts |= UNCP_CSTS_CFS;
            dev->fault_code = UNCP_FAULT_DMA_FATAL;
            return;
        }
        if (old_en == 0U && new_en == 1U) {
            uint32_t asqs = (dev->aqa & 0xFFFU) + 1U;
            uint32_t acqs = ((dev->aqa >> 16U) & 0xFFFU) + 1U;
            uint32_t iosqes = (new_cc >> UNCP_CC_IOSQES_SHIFT) & 0xFU;
            uint32_t iocqes = (new_cc >> UNCP_CC_IOCQES_SHIFT) & 0xFU;
            if ((new_cc & UNCP_CC_SHN_MASK) != 0U
                || asqs < 2U || acqs < 2U || (dev->asq % 4096ULL) != 0ULL
                || (dev->acq % 4096ULL) != 0ULL || iosqes != 6U || iocqes != 4U) {
                dev->csts |= UNCP_CSTS_CFS;
                dev->fault_code = UNCP_FAULT_DMA_FATAL;
                return;
            }
            dev->cqs[0].pending = (struct uncp_pending_cqe *)calloc(
                UNCP_MAX_PENDING_CQES,
                sizeof(struct uncp_pending_cqe)
            );
            if (dev->cqs[0].pending == NULL) {
                dev->csts |= UNCP_CSTS_CFS;
                dev->fault_code = UNCP_FAULT_DMA_FATAL;
                return;
            }
            dev->cqs[0].active = true;
            dev->cqs[0].ien = true;
            dev->cqs[0].iv = 0U;
            dev->cqs[0].depth = acqs;
            dev->cqs[0].head = 0U;
            dev->cqs[0].tail = 0U;
            dev->cqs[0].phase = 1U;
            dev->cqs[0].base_addr = dev->acq;

            dev->sqs[0].active = true;
            dev->sqs[0].cq_id = 0U;
            dev->sqs[0].depth = asqs;
            dev->sqs[0].head = 0U;
            dev->sqs[0].tail = 0U;
            dev->sqs[0].base_addr = dev->asq;

            dev->cc = new_cc;
            dev->csts = UNCP_CSTS_RDY | UNCP_CSTS_NPU_RDY;
        } else if (old_en == 1U && new_en == 0U) {
            bool is_shn = (new_cc & UNCP_CC_SHN_MASK) != 0U;
            reset_internal_state(dev, true, true);
            if (is_shn) {
                dev->csts |= UNCP_CSTS_SHST_COMPLETE;
            }
        } else {
            if (old_en == 1U && new_en == 1U) {
                uint32_t iosqes = (new_cc >> UNCP_CC_IOSQES_SHIFT) & 0xFU;
                uint32_t iocqes = (new_cc >> UNCP_CC_IOCQES_SHIFT) & 0xFU;
                if (iosqes != 6U || iocqes != 4U) {
                    dev->csts |= UNCP_CSTS_CFS;
                    dev->fault_code = UNCP_FAULT_DMA_FATAL;
                    return;
                }
            }
            if ((new_cc & UNCP_CC_SHN_MASK) != 0U) {
                dev->csts |= UNCP_CSTS_SHST_COMPLETE;
            }
            dev->cc = new_cc;
        }
        break;
    }
    default:
        break;
    }
}

void uncp_pci_dev_flr(struct uncp_pci_dev *dev) {
    if (dev == NULL) {
        return;
    }
    reset_internal_state(dev, true, true);
}

void uncp_pci_dev_controller_reset(struct uncp_pci_dev *dev) {
    if (dev == NULL) {
        return;
    }
    reset_internal_state(dev, true, true);
}

void uncp_pci_dev_surprise_remove(struct uncp_pci_dev *dev) {
    if (dev == NULL) {
        return;
    }
    reset_internal_state(dev, true, false);
    dev->csts |= UNCP_CSTS_SURPRISE_RST;
}

struct uncp_resource_stats uncp_pci_dev_stats(const struct uncp_pci_dev *dev) {
    struct uncp_resource_stats st;
    uint32_t i;

    memset(&st, 0, sizeof(st));
    if (dev == NULL) {
        return st;
    }
    for (i = 0U; i < UNCP_DEV_MAX_CONTEXTS; ++i) {
        if (dev->ctxs[i].active) {
            st.contexts += 1U;
        }
    }
    for (i = 0U; i < UNCP_DEV_MAX_HANDLES; ++i) {
        if (dev->handles[i].active) {
            st.handles += 1U;
        }
    }
    st.allocated_bytes = dev->used_ram_bytes;
    return st;
}
