/**
 * @file uncp_accel.c
 * @brief Linux 6.8 PCIe + DRM Accel driver skeleton implementing UNCP v0.3 Q0.1-Q0.4 contracts.
 */

#include <drm/drm_accel.h>
#include <drm/drm_drv.h>
#include <drm/drm_gem.h>
#include <drm/drm_ioctl.h>
#include <linux/atomic.h>
#include <linux/dma-mapping.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/iopoll.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/workqueue.h>

#include "uncp_abi.h"

#define UNCP_ADMIN_DEPTH 16U

/** @brief Per-device kernel state for UNCP PCIe accelerator. */
struct uncp_kdev {
    struct drm_device     drm;
    struct pci_dev       *pdev;
    void __iomem         *bar0;
    atomic_t              dead;
    struct uncp_sqe      *asq;
    struct uncp_cqe      *acq;
    dma_addr_t            asq_dma;
    dma_addr_t            acq_dma;
    struct work_struct    reset_work;
    int                   irq;
};

DEFINE_DRM_ACCEL_FOPS(uncp_accel_fops);

static const struct drm_driver uncp_drm_driver = {
    .driver_features = DRIVER_COMPUTE_ACCEL,
    .fops            = &uncp_accel_fops,
    .name            = "uncp",
    .desc            = "Universal Neural Compute Protocol (UNCP) v0.3 Accelerator",
    .date            = "20261216",
    .major           = 0,
    .minor           = 2,
};

/** @brief IRQ handler respecting Q0.4 UNCP_DEV_DEAD state. */
static irqreturn_t uncp_irq_handler(int irq, void *opaque) {
    struct uncp_kdev *uk = opaque;

    if (atomic_read(&uk->dead) != 0) {
        return IRQ_NONE;
    }
    return IRQ_HANDLED;
}

/** @brief Deferred recovery work item cancelled synchronously on removal. */
static void uncp_reset_work_fn(struct work_struct *work) {
    struct uncp_kdev *uk = container_of(work, struct uncp_kdev, reset_work);
    if (atomic_read(&uk->dead) != 0) {
        return;
    }
    (void)readl(uk->bar0 + UNCP_REG_CSTS);
}

/** @brief Verify UNCP 24-byte VSEC in PCIe extended config space. */
static int uncp_verify_vsec(struct pci_dev *pdev, u32 *out_caps) {
    int pos = 0;
    u32 magic = 0U;
    u32 ver = 0U;
    u32 caps = 0U;

    while ((pos = pci_find_next_ext_capability(pdev, pos, UNCP_VSEC_EXT_CAP_ID)) != 0) {
        pci_read_config_dword(pdev, pos + 0x08, &magic);
        pci_read_config_dword(pdev, pos + 0x0C, &ver);
        if (magic == UNCP_VSEC_MAGIC && (ver >> 8U) == (UNCP_SPEC_VERSION_0_3 >> 8U)) {
            pci_read_config_dword(pdev, pos + 0x14, &caps);
            *out_caps = caps;
            return 0;
        }
    }
    return -ENODEV;
}

/** @brief Probe Class 0x12 device, enforce Q0.4 IOMMU mandate for hot-plug/tunneled PCIe, and init Admin queues. */
static int uncp_pci_probe(struct pci_dev *pdev, const struct pci_device_id *id) {
    struct uncp_kdev *uk;
    u32 transport_caps = 0U;
    u32 csts = 0U;
    int rc;

    (void)id;
    rc = uncp_verify_vsec(pdev, &transport_caps);
    if (rc != 0) {
        return rc;
    }

    if (((transport_caps & UNCP_VSEC_CAP_TUNNELED_PCIE) != 0U || pdev->is_hotplug_bridge)
        && iommu_get_domain_for_dev(&pdev->dev) == NULL) {
        dev_err(&pdev->dev, "Rejecting hot-plug/tunneled UNCP device without active hardware IOMMU\n");
        return -EPERM;
    }

    uk = devm_drm_dev_alloc(&pdev->dev, &uncp_drm_driver, struct uncp_kdev, drm);
    if (IS_ERR(uk)) {
        return PTR_ERR(uk);
    }
    uk->pdev = pdev;
    atomic_set(&uk->dead, 0);
    INIT_WORK(&uk->reset_work, uncp_reset_work_fn);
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

    uk->asq = dma_alloc_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_sqe), &uk->asq_dma, GFP_KERNEL);
    uk->acq = dma_alloc_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_cqe), &uk->acq_dma, GFP_KERNEL);
    if (!uk->asq || !uk->acq) {
        rc = -ENOMEM;
        goto err_free_rings;
    }

    rc = pci_alloc_irq_vectors(pdev, 1, 1, PCI_IRQ_MSIX | PCI_IRQ_MSI | PCI_IRQ_INTX);
    if (rc < 0) {
        goto err_free_rings;
    }
    uk->irq = pci_irq_vector(pdev, 0);
    rc = request_irq(uk->irq, uncp_irq_handler, IRQF_SHARED, "uncp", uk);
    if (rc != 0) {
        goto err_free_irq_vecs;
    }

    writel(0, uk->bar0 + UNCP_REG_CC);
    rc = readl_poll_timeout(uk->bar0 + UNCP_REG_CSTS, csts, (csts & UNCP_CSTS_RDY) == 0U, 1000, 1000000);
    if (rc != 0) {
        goto err_free_irq;
    }
    writel(((UNCP_ADMIN_DEPTH - 1U) << 16U) | (UNCP_ADMIN_DEPTH - 1U), uk->bar0 + UNCP_REG_AQA);
    writel((u32)uk->asq_dma, uk->bar0 + UNCP_REG_ASQ);
    writel((u32)(uk->asq_dma >> 32U), uk->bar0 + UNCP_REG_ASQ + 4U);
    writel((u32)uk->acq_dma, uk->bar0 + UNCP_REG_ACQ);
    writel((u32)(uk->acq_dma >> 32U), uk->bar0 + UNCP_REG_ACQ + 4U);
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

    rc = drm_dev_register(&uk->drm, 0);
    if (rc != 0) {
        goto err_disable_ctrl;
    }
    return 0;

err_disable_ctrl:
    writel(0, uk->bar0 + UNCP_REG_CC);
    (void)readl(uk->bar0 + UNCP_REG_CSTS);
err_free_irq:
    pci_clear_master(pdev);
    free_irq(uk->irq, uk);
err_free_irq_vecs:
    pci_free_irq_vectors(pdev);
err_free_rings:
    if (uk->acq) {
        dma_free_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_cqe), uk->acq, uk->acq_dma);
    }
    if (uk->asq) {
        dma_free_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_sqe), uk->asq, uk->asq_dma);
    }
    return rc;
}

/** @brief Execute Q0.4 ordered DMA quiescence and teardown on removal/surprise-unplug. */
static void uncp_pci_remove(struct pci_dev *pdev) {
    struct uncp_kdev *uk = pci_get_drvdata(pdev);

    if (!uk) {
        return;
    }
    atomic_set(&uk->dead, 1);
    drm_dev_unplug(&uk->drm);
    if (pci_device_is_present(pdev)) {
        writel(0, uk->bar0 + UNCP_REG_CC);
        (void)readl(uk->bar0 + UNCP_REG_CSTS);
    }
    pci_clear_master(pdev);
    cancel_work_sync(&uk->reset_work);
    free_irq(uk->irq, uk);
    pci_free_irq_vectors(pdev);
    if (uk->acq) {
        dma_free_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_cqe), uk->acq, uk->acq_dma);
    }
    if (uk->asq) {
        dma_free_coherent(&pdev->dev, UNCP_ADMIN_DEPTH * sizeof(struct uncp_sqe), uk->asq, uk->asq_dma);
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
