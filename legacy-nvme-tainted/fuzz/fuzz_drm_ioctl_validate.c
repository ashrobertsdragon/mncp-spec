/**
 * @file fuzz_drm_ioctl_validate.c
 * @brief libFuzzer harness exercising kernel/userspace shared submission validator.
 */

#include "uncp_abi.h"
#include "uncp_ioctl_validate.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/** @brief Fuzz uncp_validate_submit_args and uncp_classify_io_opcode across arbitrary inputs. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    struct uncp_sqe sqe;
    struct uncp_submit_plan plan;
    uint32_t bo_handle = 0U;
    uint64_t bo_offset = 0ULL;
    uint64_t bo_size = 0ULL;
    uint32_t submit_flags = 0U;
    uint32_t timeout_ms = 0U;

    if (size < sizeof(sqe) + 28U) {
        return 0;
    }
    memcpy(&sqe, data, sizeof(sqe));
    memcpy(&bo_handle, data + sizeof(sqe), 4U);
    memcpy(&bo_offset, data + sizeof(sqe) + 4U, 8U);
    memcpy(&bo_size, data + sizeof(sqe) + 12U, 8U);
    memcpy(&submit_flags, data + sizeof(sqe) + 20U, 4U);
    memcpy(&timeout_ms, data + sizeof(sqe) + 24U, 4U);

    memset(&plan, 0, sizeof(plan));
    (void)uncp_classify_io_opcode(sqe.opcode, &plan);
    (void)uncp_validate_submit_args(&sqe, bo_handle, bo_offset, bo_size, submit_flags, timeout_ms, &plan);

    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.flags = 0U;
    (void)uncp_validate_submit_args(&sqe, bo_handle, bo_offset, bo_size, 0U, timeout_ms, &plan);

    sqe.opcode = UNCP_OP_GRAPH_COMPILE;
    (void)uncp_validate_submit_args(&sqe, bo_handle, bo_offset, bo_size, 0U, timeout_ms, &plan);

    sqe.opcode = UNCP_OP_GRAPH_EXEC;
    (void)uncp_validate_submit_args(&sqe, bo_handle, bo_offset, bo_size, 0U, timeout_ms, &plan);

    return 0;
}
