/**
 * @file fuzz_bar0_sqe.c
 * @brief libFuzzer harness exercising BAR0 MMIO, queue setup, and SQE doorbell submission.
 */

#include "uncp_abi.h"
#include "uncp_pci_dev.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Fixed-size simulated guest DMA buffer backing fuzzed bus callbacks. */
struct fuzz_dma_state {
    uint8_t mem[65536];
};

static struct fuzz_dma_state g_dma;
static struct uncp_bus_ops g_bus;
static struct uncp_pci_dev *g_dev = NULL;

/** @brief Read bytes from bounded simulated guest DMA RAM. */
static int fuzz_dma_read(void *opaque, uint64_t iova, void *dst, size_t len) {
    struct fuzz_dma_state *st = (struct fuzz_dma_state *)opaque;
    if (len > sizeof(st->mem) || iova > sizeof(st->mem) - len) {
        return -1;
    }
    memcpy(dst, st->mem + iova, len);
    return 0;
}

/** @brief Write bytes into bounded simulated guest DMA RAM. */
static int fuzz_dma_write(void *opaque, uint64_t iova, const void *src, size_t len) {
    struct fuzz_dma_state *st = (struct fuzz_dma_state *)opaque;
    if (len > sizeof(st->mem) || iova > sizeof(st->mem) - len) {
        return -1;
    }
    memcpy(st->mem + iova, src, len);
    return 0;
}

/** @brief Discard raised MSI-X interrupt vector notifications. */
static void fuzz_raise_irq(void *opaque, uint16_t vector) {
    (void)opaque;
    (void)vector;
}

/** @brief Release singleton fuzzer device cleanly on process exit for LSan. */
static void fuzz_cleanup(void) {
    if (g_dev != NULL) {
        uncp_pci_dev_destroy(g_dev);
        g_dev = NULL;
    }
}

/** @brief Helper submitting one SQE on Admin (0) or I/O (1) queue and advancing doorbell. */
static struct uncp_cqe fuzz_submit_sqe(
    struct uncp_pci_dev *dev,
    struct fuzz_dma_state *dma,
    uint16_t qid,
    uint16_t slot,
    const struct uncp_sqe *sqe,
    uint64_t sq_base,
    uint64_t cq_base
) {
    struct uncp_cqe cqe;
    memcpy(dma->mem + sq_base + (size_t)(slot & 15U) * sizeof(*sqe), sqe, sizeof(*sqe));
    uncp_pci_dev_bar0_write(dev, 0x1000ULL + (uint64_t)qid * 8ULL, (uint64_t)((slot + 1U) & 15U), 4U);
    memcpy(&cqe, dma->mem + cq_base + (size_t)(slot & 15U) * sizeof(cqe), sizeof(cqe));
    return cqe;
}

/** @brief Fuzz PCIe config space, BAR0 register ops, admin queue enablement, and SQE rings. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    size_t pos = 0U;
    size_t copy_len;

    if (size < 16U) {
        return 0;
    }
    if (g_dev == NULL) {
        g_bus.opaque = &g_dma;
        g_bus.dma_read = fuzz_dma_read;
        g_bus.dma_write = fuzz_dma_write;
        g_bus.raise_irq = fuzz_raise_irq;
        g_dev = uncp_pci_dev_create(&g_bus, 64ULL * 1024ULL);
        if (g_dev == NULL) {
            return 0;
        }
        atexit(fuzz_cleanup);
    }

    uncp_pci_dev_flr(g_dev);
    memset(&g_dma, 0, sizeof(g_dma));
    copy_len = size < (sizeof(g_dma.mem) - 0x4000U) ? size : (sizeof(g_dma.mem) - 0x4000U);
    memcpy(g_dma.mem + 0x4000U, data, copy_len);

    uncp_pci_dev_bar0_write(g_dev, UNCP_REG_ASQ, 0x0000ULL, 8U);
    uncp_pci_dev_bar0_write(g_dev, UNCP_REG_ACQ, 0x1000ULL, 8U);
    uncp_pci_dev_bar0_write(g_dev, UNCP_REG_AQA, (15ULL << 16U) | 15ULL, 4U);
    if ((data[0] & 7U) == 0U) {
        uint64_t raw_cc = 0ULL;
        memcpy(&raw_cc, data + 4U, 4U);
        uncp_pci_dev_bar0_write(g_dev, UNCP_REG_CC, raw_cc, 4U);
        (void)uncp_pci_dev_bar0_read(g_dev, UNCP_REG_CSTS, 4U);
    } else {
        struct uncp_sqe setup_sqe;
        struct uncp_cqe cqe;
        uint32_t ctx_id = 0U;
        uint64_t buf_handle = 0ULL;
        uint16_t admin_slot = 0U;
        uint16_t io_slot = 0U;
        uint32_t i;

        uncp_pci_dev_bar0_write(
            g_dev,
            UNCP_REG_CC,
            UNCP_CC_EN | (6ULL << UNCP_CC_IOSQES_SHIFT) | (4ULL << UNCP_CC_IOCQES_SHIFT),
            4U
        );
        if ((uncp_pci_dev_bar0_read(g_dev, UNCP_REG_CSTS, 4U) & UNCP_CSTS_RDY) != 0ULL) {
            memset(&setup_sqe, 0, sizeof(setup_sqe));
            setup_sqe.opcode = UNCP_OP_ADMIN_CREATE_CQ;
            setup_sqe.cid = 1U;
            setup_sqe.dst_handle = 0x3000ULL;
            setup_sqe.cdw10 = (15U << 16U) | 1U;
            setup_sqe.cdw11 = (1U << 1U) | 1U;
            (void)fuzz_submit_sqe(g_dev, &g_dma, 0U, admin_slot++, &setup_sqe, 0x0000ULL, 0x1000ULL);

            memset(&setup_sqe, 0, sizeof(setup_sqe));
            setup_sqe.opcode = UNCP_OP_ADMIN_CREATE_SQ;
            setup_sqe.cid = 2U;
            setup_sqe.dst_handle = 0x2000ULL;
            setup_sqe.cdw10 = (15U << 16U) | 1U;
            setup_sqe.cdw11 = (1U << 16U) | 1U;
            (void)fuzz_submit_sqe(g_dev, &g_dma, 0U, admin_slot++, &setup_sqe, 0x0000ULL, 0x1000ULL);

            memset(&setup_sqe, 0, sizeof(setup_sqe));
            setup_sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
            setup_sqe.cid = 3U;
            cqe = fuzz_submit_sqe(g_dev, &g_dma, 0U, admin_slot++, &setup_sqe, 0x0000ULL, 0x1000ULL);
            ctx_id = (uint32_t)cqe.result;

            memset(&setup_sqe, 0, sizeof(setup_sqe));
            setup_sqe.opcode = UNCP_OP_MEM_ALLOC;
            setup_sqe.cid = 4U;
            setup_sqe.ctx_id = ctx_id;
            setup_sqe.length = 4096ULL;
            cqe = fuzz_submit_sqe(g_dev, &g_dma, 1U, io_slot++, &setup_sqe, 0x2000ULL, 0x3000ULL);
            buf_handle = cqe.result;

            for (i = 0U; i < 6U && (pos + sizeof(struct uncp_sqe)) <= size; ++i) {
                struct uncp_sqe fsqe;
                uint16_t target_q = (uint16_t)((data[0] >> (i & 7U)) & 1U);
                memcpy(&fsqe, data + pos, sizeof(fsqe));
                pos += sizeof(fsqe);
                if ((data[1] & (1U << (i & 7U))) != 0U) {
                    fsqe.ctx_id = ctx_id;
                }
                if ((data[2] & (1U << (i & 7U))) != 0U) {
                    fsqe.src_handle = buf_handle;
                    fsqe.dst_handle = buf_handle;
                }
                if (target_q == 0U) {
                    (void)fuzz_submit_sqe(g_dev, &g_dma, 0U, admin_slot++, &fsqe, 0x0000ULL, 0x1000ULL);
                } else {
                    (void)fuzz_submit_sqe(g_dev, &g_dma, 1U, io_slot++, &fsqe, 0x2000ULL, 0x3000ULL);
                }
            }
        }
    }

    while (pos + 11U <= size && pos < 1024U) {
        uint8_t op = data[pos];
        uint16_t off = (uint16_t)((uint16_t)data[pos + 1U] | ((uint16_t)data[pos + 2U] << 8U));
        uint64_t val = 0ULL;
        memcpy(&val, data + pos + 3U, 8U);
        pos += 11U;
        if ((op & 3U) == 0U) {
            (void)uncp_pci_dev_bar0_read(g_dev, (uint64_t)(off & 0x1FF8U), (op & 4U) ? 8U : 4U);
        } else if ((op & 3U) == 1U) {
            uncp_pci_dev_bar0_write(g_dev, (uint64_t)(off & 0x1FF8U), val, (op & 4U) ? 8U : 4U);
        } else if ((op & 3U) == 2U) {
            (void)uncp_pci_dev_cfg_read(g_dev, (uint32_t)(off & 0x0FFCU), 4U);
        } else if ((op & 3U) == 3U) {
            uncp_pci_dev_cfg_write(g_dev, (uint32_t)(off & 0x0FFCU), (uint32_t)val, 4U);
        }
    }

    if ((data[0] & 0xF0U) == 0xA0U) {
        uncp_pci_dev_flr(g_dev);
    } else if ((data[0] & 0xF0U) == 0xB0U) {
        uncp_pci_dev_controller_reset(g_dev);
    } else if ((data[0] & 0xF0U) == 0xC0U) {
        uncp_pci_dev_surprise_remove(g_dev);
        uncp_pci_dev_flr(g_dev);
    }

    (void)uncp_pci_dev_stats(g_dev);
    return 0;
}
