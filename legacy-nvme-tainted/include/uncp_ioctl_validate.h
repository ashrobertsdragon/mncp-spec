// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_ioctl_validate.h
 * @brief Pure kernel/userspace submission validation shared between uncp_accel.ko and libFuzzer.
 */

#ifndef UNCP_IOCTL_VALIDATE_H
#define UNCP_IOCTL_VALIDATE_H

#ifdef __KERNEL__
#include <linux/errno.h>
#include <linux/limits.h>
#include <linux/types.h>
#else
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#ifndef UINT64_MAX
#define UINT64_MAX (~0ULL)
#endif
#ifndef U64_MAX
#define U64_MAX UINT64_MAX
#endif
#endif

#include "uncp_abi.h"

#define UNCP_MAX_HOST_GRAPH_BYTES (16ULL * 1024ULL * 1024ULL)

/** @brief Host DMA classification for a validated UNCP I/O opcode. */
enum uncp_dma_kind {
    UNCP_DMA_NONE = 0,
    UNCP_DMA_H2D_CHUNKABLE = 1,
    UNCP_DMA_D2H_CHUNKABLE = 2,
    UNCP_DMA_GRAPH_COMPILE_H2D = 3,
    UNCP_DMA_GRAPH_EXEC_H2D = 4,
};

/** @brief Result of pure submission validation. */
struct uncp_submit_plan {
    enum uncp_dma_kind dma_kind;
    bool               requires_ctx;
    bool               dma_to_device;
};

/** @brief Classify a UNCP I/O opcode and reject Admin or unknown opcodes. */
static inline int uncp_classify_io_opcode(uint8_t opcode, struct uncp_submit_plan *out_plan) {
    if (opcode < UNCP_OP_MEM_ALLOC) {
        return -EINVAL;
    }
    out_plan->dma_kind = UNCP_DMA_NONE;
    out_plan->requires_ctx = true;
    out_plan->dma_to_device = false;

    switch (opcode) {
    case UNCP_OP_DMA_H2D:
        out_plan->dma_kind = UNCP_DMA_H2D_CHUNKABLE;
        out_plan->dma_to_device = true;
        return 0;
    case UNCP_OP_DMA_D2H:
        out_plan->dma_kind = UNCP_DMA_D2H_CHUNKABLE;
        out_plan->dma_to_device = false;
        return 0;
    case UNCP_OP_GRAPH_COMPILE:
        out_plan->dma_kind = UNCP_DMA_GRAPH_COMPILE_H2D;
        out_plan->dma_to_device = true;
        return 0;
    case UNCP_OP_GRAPH_EXEC:
        out_plan->dma_kind = UNCP_DMA_GRAPH_EXEC_H2D;
        out_plan->dma_to_device = true;
        return 0;
    case UNCP_OP_NOP:
        out_plan->requires_ctx = false;
        return 0;
    case UNCP_OP_MEM_ALLOC:
    case UNCP_OP_MEM_FREE:
    case UNCP_OP_MEM_COPY_D2D:
    case UNCP_OP_MEM_FILL:
    case UNCP_OP_GEMM:
    case UNCP_OP_GEMV:
    case UNCP_OP_RMS_NORM:
    case UNCP_OP_LAYER_NORM:
    case UNCP_OP_ROPE:
    case UNCP_OP_SDPA:
    case UNCP_OP_ACT:
    case UNCP_OP_SOFTMAX:
    case UNCP_OP_EMBED_LOOKUP:
    case UNCP_OP_ELEMWISE:
    case UNCP_OP_MOE_ROUTE:
    case UNCP_OP_QUANT_CAST:
    case UNCP_OP_MOE_GROUPED_GEMM:
    case UNCP_OP_MOE_COMBINE:
    case UNCP_OP_TENSOR_CONCAT:
    case UNCP_OP_GRAPH_DESTROY:
    case UNCP_OP_FENCE:
        return 0;
    default:
        return -EINVAL;
    }
}

/** @brief Validate raw submit SQE, BO bounds, flags, and overflow-safety without kernel side effects. */
static inline int uncp_validate_submit_args(
    const struct uncp_sqe *sqe,
    uint32_t bo_handle,
    uint64_t bo_offset,
    uint64_t bo_size,
    uint32_t submit_flags,
    uint32_t timeout_ms,
    struct uncp_submit_plan *out_plan
) {
    struct uncp_submit_plan plan;
    uint8_t sgl_mask = (uint8_t)(UNCP_SQE_FLAG_SGL_IN_PARAM | UNCP_SQE_FLAG_SRC_SGL | UNCP_SQE_FLAG_DST_SGL);
    int rc;

    if (sqe == NULL || out_plan == NULL) {
        return -EINVAL;
    }
    if (submit_flags != 0U) {
        return -EINVAL;
    }
    if (timeout_ms > 60000U) {
        return -EINVAL;
    }
    if ((sqe->flags & UNCP_SQE_FLAG_RSVD_MASK) != 0U) {
        return -EINVAL;
    }
    if ((sqe->flags & sgl_mask) != 0U) {
        return -EINVAL;
    }
    rc = uncp_classify_io_opcode(sqe->opcode, &plan);
    if (rc != 0) {
        return rc;
    }

    if (plan.dma_kind == UNCP_DMA_NONE) {
        if (bo_handle != 0U || bo_offset != 0ULL) {
            return -EINVAL;
        }
        *out_plan = plan;
        return 0;
    }

    if (plan.dma_kind == UNCP_DMA_H2D_CHUNKABLE || plan.dma_kind == UNCP_DMA_D2H_CHUNKABLE) {
        if (sqe->param_addr > (uint64_t)(~0ULL) - sqe->length) {
            return -EINVAL;
        }
    } else {
        if (sqe->length == 0ULL || sqe->length > UNCP_MAX_HOST_GRAPH_BYTES) {
            return -EINVAL;
        }
    }

    if (sqe->length == 0ULL) {
        if (bo_handle != 0U || bo_offset != 0ULL) {
            return -EINVAL;
        }
        *out_plan = plan;
        return 0;
    }

    if (bo_handle == 0U) {
        return -EINVAL;
    }
    if (bo_offset > bo_size || sqe->length > (bo_size - bo_offset)) {
        return -EINVAL;
    }
    *out_plan = plan;
    return 0;
}

#endif
