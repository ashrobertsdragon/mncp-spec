/**
 * @file fuzz_sgl_dma.c
 * @brief libFuzzer harness targeting SGL chain walking, cycles, depth limits, and DMA bounds.
 */

#include "uncp_abi.h"
#include "uncp_pci_dev.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Simulated guest DMA arena backing SGL descriptor chains and payload buffers. */
struct sgl_dma_state {
    uint8_t mem[65536];
};

static struct sgl_dma_state g_dma;
static struct uncp_bus_ops g_bus;
static struct uncp_pci_dev *g_dev = NULL;

/** @brief Bounds-checked read callback over simulated guest RAM. */
static int sgl_dma_read(void *opaque, uint64_t iova, void *dst, size_t len) {
    struct sgl_dma_state *st = (struct sgl_dma_state *)opaque;
    if (len > sizeof(st->mem) || iova > sizeof(st->mem) - len) {
        return -1;
    }
    memcpy(dst, st->mem + iova, len);
    return 0;
}

/** @brief Bounds-checked write callback over simulated guest RAM. */
static int sgl_dma_write(void *opaque, uint64_t iova, const void *src, size_t len) {
    struct sgl_dma_state *st = (struct sgl_dma_state *)opaque;
    if (len > sizeof(st->mem) || iova > sizeof(st->mem) - len) {
        return -1;
    }
    memcpy(st->mem + iova, src, len);
    return 0;
}

/** @brief Discard interrupt notifications during fuzzing. */
static void sgl_raise_irq(void *opaque, uint16_t vector) {
    (void)opaque;
    (void)vector;
}

/** @brief Release singleton fuzzer device cleanly on process exit for LSan. */
static void sgl_cleanup(void) {
    if (g_dev != NULL) {
        uncp_pci_dev_destroy(g_dev);
        g_dev = NULL;
    }
}

/** @brief Helper submitting an SQE to queue 0 or 1 and advancing doorbell. */
static struct uncp_cqe submit_sqe(
    struct uncp_pci_dev *dev,
    struct sgl_dma_state *dma,
    uint16_t qid,
    uint16_t slot,
    const struct uncp_sqe *sqe,
    uint64_t sq_base,
    uint64_t cq_base
) {
    struct uncp_cqe cqe;
    memcpy(dma->mem + sq_base + (size_t)slot * sizeof(*sqe), sqe, sizeof(*sqe));
    uncp_pci_dev_bar0_write(dev, 0x1000ULL + (uint64_t)qid * 8ULL, (uint64_t)((slot + 1U) & 15U), 4U);
    memcpy(&cqe, dma->mem + cq_base + (size_t)slot * sizeof(cqe), sizeof(cqe));
    return cqe;
}

/** @brief Fuzz SGL DMA_H2D, DMA_D2H, and SGL_IN_PARAM paths against cyclic and malformed chains. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    struct uncp_sqe sqe;
    struct uncp_cqe cqe;
    uint32_t ctx_id = 0U;
    uint64_t handle = 0ULL;

    if (size < 32U) {
        return 0;
    }
    if (g_dev == NULL) {
        g_bus.opaque = &g_dma;
        g_bus.dma_read = sgl_dma_read;
        g_bus.dma_write = sgl_dma_write;
        g_bus.raise_irq = sgl_raise_irq;
        g_dev = uncp_pci_dev_create(&g_bus, 64ULL * 1024ULL);
        if (g_dev == NULL) {
            return 0;
        }
        atexit(sgl_cleanup);
    }

    uncp_pci_dev_flr(g_dev);
    memset(&g_dma, 0, sizeof(g_dma));

    uncp_pci_dev_bar0_write(g_dev, UNCP_REG_ASQ, 0x0000ULL, 8U);
    uncp_pci_dev_bar0_write(g_dev, UNCP_REG_ACQ, 0x1000ULL, 8U);
    uncp_pci_dev_bar0_write(g_dev, UNCP_REG_AQA, (15ULL << 16U) | 15ULL, 4U);
    uncp_pci_dev_bar0_write(
        g_dev,
        UNCP_REG_CC,
        UNCP_CC_EN | (6ULL << UNCP_CC_IOSQES_SHIFT) | (4ULL << UNCP_CC_IOCQES_SHIFT),
        4U
    );

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CQ;
    sqe.cid = 1U;
    sqe.dst_handle = 0x3000ULL;
    sqe.cdw10 = (15U << 16U) | 1U;
    sqe.cdw11 = (1U << 1U) | 1U;
    (void)submit_sqe(g_dev, &g_dma, 0U, 0U, &sqe, 0x0000ULL, 0x1000ULL);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_SQ;
    sqe.cid = 2U;
    sqe.dst_handle = 0x2000ULL;
    sqe.cdw10 = (15U << 16U) | 1U;
    sqe.cdw11 = (1U << 16U) | 1U;
    (void)submit_sqe(g_dev, &g_dma, 0U, 1U, &sqe, 0x0000ULL, 0x1000ULL);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
    sqe.cid = 3U;
    cqe = submit_sqe(g_dev, &g_dma, 0U, 2U, &sqe, 0x0000ULL, 0x1000ULL);
    ctx_id = (uint32_t)cqe.result;

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.cid = 4U;
    sqe.ctx_id = ctx_id;
    sqe.length = 4096ULL;
    cqe = submit_sqe(g_dev, &g_dma, 1U, 0U, &sqe, 0x2000ULL, 0x3000ULL);
    handle = cqe.result;

    if ((data[0] & 8U) != 0U && size >= 32U) {
        uint32_t n_segs = (uint32_t)((data[5] % 6U) + 1U);
        uint32_t i;
        uint32_t total_len = 0U;
        uint64_t list_off = 0x4000ULL;
        uint64_t next_list_off = 0x4800ULL;
        for (i = 0U; i < n_segs; ++i) {
            struct uncp_sgl_desc d;
            memset(&d, 0, sizeof(d));
            if (i == 2U && n_segs >= 4U && (data[6] & 1U) != 0U) {
                uint8_t seg_type = (data[6] & 8U) ? UNCP_SGL_TYPE_LAST_SEGMENT : UNCP_SGL_TYPE_SEGMENT;
                d.addr = (data[6] & 4U) ? list_off : next_list_off;
                d.length = (uint32_t)((n_segs - i) * sizeof(d));
                d.type_sub = (uint8_t)(seg_type << UNCP_SGL_TYPE_SHIFT);
                memcpy(g_dma.mem + list_off + (size_t)i * sizeof(d), &d, sizeof(d));
                if ((data[6] & 4U) != 0U) {
                    break;
                }
                list_off = next_list_off;
                for (; i < n_segs; ++i) {
                    struct uncp_sgl_desc cd;
                    uint32_t seg_len = (uint32_t)(((data[7 + (i % 16U)] % 16U) + 1U) * 16U);
                    uint8_t dtype = ((data[6] & 16U) != 0U && i == 2U)
                                    ? UNCP_SGL_TYPE_BIT_BUCKET
                                    : UNCP_SGL_TYPE_DATA_BLOCK;
                    memset(&cd, 0, sizeof(cd));
                    cd.addr = 0x6000ULL + (uint64_t)((i - 2U) * 256U);
                    cd.length = seg_len;
                    cd.type_sub = (uint8_t)((dtype << UNCP_SGL_TYPE_SHIFT)
                                            | ((i + 1U == n_segs) ? UNCP_SGL_LAST_DESC : 0U));
                    memcpy(g_dma.mem + list_off + (size_t)(i - 2U) * sizeof(cd), &cd, sizeof(cd));
                    total_len += seg_len;
                }
                break;
            }
            {
                uint32_t seg_len = (uint32_t)(((data[7 + (i % 16U)] % 16U) + 1U) * 16U);
                d.addr = 0x6000ULL + (uint64_t)(i * 256U);
                d.length = seg_len;
                d.type_sub = (i + 1U == n_segs) ? UNCP_SGL_LAST_DESC : 0x00U;
                memcpy(g_dma.mem + list_off + (size_t)i * sizeof(d), &d, sizeof(d));
                total_len += seg_len;
            }
        }
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = (data[0] & 1U) ? UNCP_OP_DMA_D2H : UNCP_OP_DMA_H2D;
        sqe.flags = (uint8_t)(sqe.opcode == UNCP_OP_DMA_H2D ? UNCP_SQE_FLAG_SRC_SGL : UNCP_SQE_FLAG_DST_SGL);
        sqe.cid = 5U;
        sqe.ctx_id = ctx_id;
        sqe.length = (data[6] & 2U) ? (uint64_t)(total_len + 64U) : (uint64_t)total_len;
        if (sqe.opcode == UNCP_OP_DMA_H2D) {
            sqe.src_handle = 0x4000ULL;
            sqe.dst_handle = handle;
        } else {
            sqe.src_handle = handle;
            sqe.dst_handle = 0x4000ULL;
        }
        (void)submit_sqe(g_dev, &g_dma, 1U, 1U, &sqe, 0x2000ULL, 0x3000ULL);
        return 0;
    }

    {
        size_t sgl_bytes = size - 16U;
        if (sgl_bytes > 0x4000U) {
            sgl_bytes = 0x4000U;
        }
        memcpy(g_dma.mem + 0x4000ULL, data + 16U, sgl_bytes);
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = (data[0] & 1U) ? UNCP_OP_DMA_D2H : UNCP_OP_DMA_H2D;
    sqe.flags = (uint8_t)((data[0] & 2U) ? UNCP_SQE_FLAG_DST_SGL : UNCP_SQE_FLAG_SRC_SGL);
    if (data[0] & 4U) {
        sqe.flags |= UNCP_SQE_FLAG_SGL_IN_PARAM;
    }
    sqe.cid = 5U;
    sqe.ctx_id = ctx_id;
    if ((data[0] & 0x20U) == 0U) {
        sqe.length = (uint64_t)(((data[1] % 64U) + 1U) * 16U);
    } else {
        sqe.length = (uint64_t)((uint32_t)data[1] | ((uint32_t)data[2] << 8U));
    }
    if ((data[0] & 0x10U) == 0U) {
        sqe.param_addr = (uint64_t)(data[3] & 0xF0U);
    } else {
        sqe.param_addr = 0x4000ULL + (uint64_t)(data[3] & 0xF0U);
    }
    if (sqe.opcode == UNCP_OP_DMA_H2D) {
        sqe.src_handle = 0x4000ULL + (uint64_t)(data[3] & 0xF0U);
        sqe.dst_handle = handle;
    } else {
        sqe.src_handle = handle;
        sqe.dst_handle = 0x4000ULL + (uint64_t)(data[3] & 0xF0U);
    }
    sqe.cdw10 = (uint32_t)data[4];
    (void)submit_sqe(g_dev, &g_dma, 1U, 1U, &sqe, 0x2000ULL, 0x3000ULL);
    return 0;
}
