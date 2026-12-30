// SPDX-License-Identifier: GPL-2.0-or-later
/**
 * @file uncp_pci.c
 * @brief QEMU 8.2 PCIe Class 0x12 UNCP device adapter delegating to uncp_pci_dev.
 */

#include "qemu/osdep.h"
#include "hw/pci/pci_device.h"
#include "hw/pci/pcie.h"
#include "hw/pci/msix.h"
#include "hw/qdev-properties.h"
#include "qapi/error.h"
#include "qemu/module.h"

#include "uncp_abi.h"
#include "uncp_pci_dev.h"

#ifndef PCI_CLASS_PROCESSOR_ACCEL
#define PCI_CLASS_PROCESSOR_ACCEL 0x1200
#endif

#define UNCP_MSIX_VECTORS 17U
#define TYPE_UNCP_PCI "uncp-pci"
OBJECT_DECLARE_SIMPLE_TYPE(UncpPciState, UNCP_PCI)

/** @brief QEMU PCIDevice state wrapping transport-agnostic uncp_pci_dev core. */
struct UncpPciState {
    PCIDevice           parent_obj;
    MemoryRegion        bar0;
    struct uncp_pci_dev *core;
    uint64_t            ram_bytes;
    bool                tunneled;
    uint32_t            vsec_version;
};

/** @brief QEMU DMA read callback into guest RAM. */
static int qemu_uncp_dma_read(void *opaque, uint64_t iova, void *dst, size_t len) {
    PCIDevice *pdev = PCI_DEVICE(opaque);
    return pci_dma_read(pdev, iova, dst, len);
}

/** @brief QEMU DMA write callback into guest RAM. */
static int qemu_uncp_dma_write(void *opaque, uint64_t iova, const void *src, size_t len) {
    PCIDevice *pdev = PCI_DEVICE(opaque);
    return pci_dma_write(pdev, iova, src, len);
}

/** @brief QEMU MSI-X / INTx interrupt raise callback. */
static void qemu_uncp_raise_irq(void *opaque, uint16_t vector) {
    PCIDevice *pdev = PCI_DEVICE(opaque);
    if (msix_enabled(pdev)) {
        msix_notify(pdev, vector);
    } else {
        pci_irq_assert(pdev);
    }
}

/** @brief QEMU BAR0 MMIO read handler. */
static uint64_t uncp_bar0_read(void *opaque, hwaddr addr, unsigned size) {
    UncpPciState *s = UNCP_PCI(opaque);
    return uncp_pci_dev_bar0_read(s->core, (uint64_t)addr, size);
}

/** @brief QEMU BAR0 MMIO write handler. */
static void uncp_bar0_write(void *opaque, hwaddr addr, uint64_t val, unsigned size) {
    UncpPciState *s = UNCP_PCI(opaque);
    uncp_pci_dev_bar0_write(s->core, (uint64_t)addr, val, size);
}

static const MemoryRegionOps uncp_bar0_ops = {
    .read = uncp_bar0_read,
    .write = uncp_bar0_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = {
        .min_access_size = 4,
        .max_access_size = 8,
    },
};

/** @brief QEMU PCIe device realize callback registering Class 0x12, VSEC, FLR, MSI-X, and BAR0. */
static void uncp_pci_realize(PCIDevice *pdev, Error **errp) {
    UncpPciState *s = UNCP_PCI(pdev);
    struct uncp_bus_ops bus;
    struct uncp_vsec vsec;
    uint32_t vsec_rev;
    int rc;

    if (s->ram_bytes == 0ULL || s->ram_bytes > UNCP_DEV_MAX_MEM) {
        error_setg(errp, "Invalid UNCP ram-bytes value: must be in [1, %llu]",
                   (unsigned long long)UNCP_DEV_MAX_MEM);
        return;
    }
    if (s->vsec_version != UNCP_SPEC_VERSION_0_2 && s->vsec_version != UNCP_SPEC_VERSION_0_3) {
        error_setg(errp, "Invalid UNCP vsec-version: 0x%08x (must be 0x%08x or 0x%08x)",
                   s->vsec_version, UNCP_SPEC_VERSION_0_2, UNCP_SPEC_VERSION_0_3);
        return;
    }

    bus.opaque = pdev;
    bus.dma_read = qemu_uncp_dma_read;
    bus.dma_write = qemu_uncp_dma_write;
    bus.raise_irq = qemu_uncp_raise_irq;

    s->core = uncp_pci_dev_create(&bus, s->ram_bytes);
    if (s->core == NULL) {
        error_setg(errp, "Failed to allocate UNCP device core");
        return;
    }

    pci_config_set_interrupt_pin(pdev->config, 1);
    memory_region_init_io(&s->bar0, OBJECT(s), &uncp_bar0_ops, s, "uncp-bar0", UNCP_BAR0_MIN_SIZE);
    pci_register_bar(pdev, 0, PCI_BASE_ADDRESS_SPACE_MEMORY | PCI_BASE_ADDRESS_MEM_TYPE_64, &s->bar0);

    rc = pcie_endpoint_cap_init(pdev, 0x70);
    if (rc < 0) {
        error_setg_errno(errp, -rc, "Failed to initialize PCIe capability");
        uncp_pci_dev_destroy(s->core);
        s->core = NULL;
        return;
    }
    pcie_cap_flr_init(pdev);
    rc = msix_init_exclusive_bar(pdev, UNCP_MSIX_VECTORS, 2, errp);
    if (rc < 0) {
        uncp_pci_dev_destroy(s->core);
        s->core = NULL;
        return;
    }
    for (uint16_t v = 0U; v < UNCP_MSIX_VECTORS; ++v) {
        msix_vector_use(pdev, v);
    }

    vsec_rev = (s->vsec_version == UNCP_SPEC_VERSION_0_2) ? 0x2U : UNCP_VSEC_REV;
    memset(&vsec, 0, sizeof(vsec));
    vsec.vsec_hdr = ((uint32_t)UNCP_VSEC_LEN << 20U)
                    | (vsec_rev << 16U)
                    | (uint32_t)UNCP_VSEC_ID;
    vsec.magic = UNCP_VSEC_MAGIC;
    vsec.spec_version = s->vsec_version;
    vsec.bar_map = 0U;
    vsec.transport_caps = UNCP_VSEC_CAP_NATIVE_PCIE | UNCP_VSEC_CAP_FLR;
    if (s->tunneled) {
        vsec.transport_caps |= UNCP_VSEC_CAP_TUNNELED_PCIE | UNCP_VSEC_CAP_SURPRISE_SAFE;
    }
    pcie_add_capability(pdev, UNCP_VSEC_EXT_CAP_ID, 1, 0x100, UNCP_VSEC_LEN);
    memcpy(pdev->config + 0x104, &vsec.vsec_hdr, sizeof(vsec) - 4U);
}

/** @brief QEMU PCIe device exit callback executing surprise-removal quiescence before teardown. */
static void uncp_pci_exit(PCIDevice *pdev) {
    UncpPciState *s = UNCP_PCI(pdev);
    if (s->core != NULL) {
        uncp_pci_dev_surprise_remove(s->core);
    }
    msix_unuse_all_vectors(pdev);
    msix_uninit_exclusive_bar(pdev);
    if (s->core != NULL) {
        uncp_pci_dev_destroy(s->core);
        s->core = NULL;
    }
}

/** @brief QEMU PCIe reset callback handling FLR and bus resets. */
static void uncp_pci_reset(DeviceState *dev) {
    UncpPciState *s = UNCP_PCI(dev);
    if (s->core != NULL) {
        uncp_pci_dev_flr(s->core);
    }
}

static Property uncp_pci_props[] = {
    DEFINE_PROP_UINT64("ram-bytes", UncpPciState, ram_bytes, UNCP_DEV_DEFAULT_MEM),
    DEFINE_PROP_BOOL("tunneled", UncpPciState, tunneled, false),
    DEFINE_PROP_UINT32("vsec-version", UncpPciState, vsec_version, UNCP_SPEC_VERSION_0_3),
    DEFINE_PROP_END_OF_LIST(),
};

/** @brief QEMU ClassInit registering PCIe Class 0x1200 Processing Accelerator. */
static void uncp_pci_class_init(ObjectClass *klass, void *data) {
    DeviceClass *dc = DEVICE_CLASS(klass);
    PCIDeviceClass *k = PCI_DEVICE_CLASS(klass);

    k->realize = uncp_pci_realize;
    k->exit = uncp_pci_exit;
    k->vendor_id = UNCP_REF_VID;
    k->device_id = UNCP_REF_DID;
    k->revision = 0x03;
    k->class_id = PCI_CLASS_PROCESSOR_ACCEL;
    dc->reset = uncp_pci_reset;
    dc->desc = "UNCP v0.3 Neural Compute Accelerator";
    device_class_set_props(dc, uncp_pci_props);
    set_bit(DEVICE_CATEGORY_MISC, dc->categories);
}

static const TypeInfo uncp_pci_info = {
    .name = TYPE_UNCP_PCI,
    .parent = TYPE_PCI_DEVICE,
    .instance_size = sizeof(UncpPciState),
    .class_init = uncp_pci_class_init,
    .interfaces = (InterfaceInfo[]) {
        { INTERFACE_PCIE_DEVICE },
        { },
    },
};

/** @brief Register UNCP QEMU PCIe type. */
static void uncp_pci_register_types(void) {
    type_register_static(&uncp_pci_info);
}

type_init(uncp_pci_register_types)
