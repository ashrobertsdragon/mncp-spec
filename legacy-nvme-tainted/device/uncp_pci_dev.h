/**
 * @file uncp_pci_dev.h
 * @brief Transport-agnostic C11 UNCP v0.3 PCIe Class 0x12 reference device core.
 */

#ifndef UNCP_PCI_DEV_H
#define UNCP_PCI_DEV_H

#include "uncp_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define UNCP_DEV_MAX_QUEUES      32U
#define UNCP_DEV_MAX_CONTEXTS    64U
#define UNCP_DEV_MAX_HANDLES     2048U
#define UNCP_DEV_CFG_SPACE_SIZE  4096U
#define UNCP_DEV_DEFAULT_MEM     (64ULL * 1024ULL * 1024ULL)
#define UNCP_DEV_MAX_MEM         (1024ULL * 1024ULL * 1024ULL)

/** @brief Abstract PCIe bus callbacks implemented by QEMU or IPC daemon. */
struct uncp_bus_ops {
    void *opaque;
    int (*dma_read)(void *opaque, uint64_t iova, void *dst, size_t len);
    int (*dma_write)(void *opaque, uint64_t iova, const void *src, size_t len);
    void (*raise_irq)(void *opaque, uint16_t vector);
};

/** @brief Device-side resource accounting snapshot. */
struct uncp_resource_stats {
    uint32_t contexts;
    uint32_t handles;
    uint64_t allocated_bytes;
};

struct uncp_pci_dev;

/** @brief Allocate and cold-initialize a UNCP PCIe reference device. */
struct uncp_pci_dev *uncp_pci_dev_create(const struct uncp_bus_ops *bus, uint64_t device_ram_bytes);

/** @brief Destroy a UNCP PCIe device and free all internal allocations. */
void uncp_pci_dev_destroy(struct uncp_pci_dev *dev);

/** @brief Read 1, 2, or 4 bytes from 4 KB PCIe configuration space. */
uint32_t uncp_pci_dev_cfg_read(struct uncp_pci_dev *dev, uint32_t offset, unsigned size);

/** @brief Write 1, 2, or 4 bytes to 4 KB PCIe configuration space. */
void uncp_pci_dev_cfg_write(struct uncp_pci_dev *dev, uint32_t offset, uint32_t val, unsigned size);

/** @brief Read 4 or 8 bytes from BAR0 MMIO aperture. */
uint64_t uncp_pci_dev_bar0_read(struct uncp_pci_dev *dev, uint64_t offset, unsigned size);

/** @brief Write 4 or 8 bytes to BAR0 MMIO aperture. */
void uncp_pci_dev_bar0_write(struct uncp_pci_dev *dev, uint64_t offset, uint64_t val, unsigned size);

/** @brief Execute PCIe Function-Level Reset (FLR), incrementing DEV_GEN. */
void uncp_pci_dev_flr(struct uncp_pci_dev *dev);

/** @brief Execute controller reset (CC.EN 1 -> 0), incrementing DEV_GEN. */
void uncp_pci_dev_controller_reset(struct uncp_pci_dev *dev);

/** @brief Simulate hot-plug/tunneled-PCIe surprise removal, asserting CSTS.SURPRISE_RST. */
void uncp_pci_dev_surprise_remove(struct uncp_pci_dev *dev);

/** @brief Query active device contexts, handles, and allocated bytes. */
struct uncp_resource_stats uncp_pci_dev_stats(const struct uncp_pci_dev *dev);

#endif
