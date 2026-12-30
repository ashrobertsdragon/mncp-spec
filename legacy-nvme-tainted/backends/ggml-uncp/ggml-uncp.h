/**
 * @file ggml-uncp.h
 * @brief Public interface for the capability-driven GGML UNCP v0.3 backend plugin.
 */

#ifndef GGML_UNCP_H
#define GGML_UNCP_H

#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Per-backend execution, transfer, and rejection telemetry counters.
 *
 * Two-layer node accounting contract:
 * - total_meta_nodes counts zero-command tensor alias/view nodes
 *   (GGML_OP_NONE, VIEW, RESHAPE, PERMUTE, TRANSPOSE) that emit no UNCP SQEs.
 * - total_compute_nodes counts every device-dispatched node executed on UNCP
 *   device memory, intentionally including GGML_OP_CONT (strided-to-contiguous
 *   materialization via exec_cpy_dup_cont / UNCP_OP_MEM_COPY_D2D).
 */
struct ggml_uncp_stats {
    uint64_t op_counts[GGML_OP_COUNT];
    uint64_t total_compute_nodes;
    uint64_t total_meta_nodes;
    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    uint64_t d2d_bytes;
    uint64_t graph_compiles;
    uint64_t graph_execs;
    uint64_t rejected_ops;
    uint64_t rejected_rope_mrope;
    uint64_t rejected_rope_vision;
    uint64_t rejected_rope_partial_ext;
    uint64_t rejected_rope_n_offs;
};

/** @brief Return the GGML backend registry handle for UNCP devices. */
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_uncp_reg(void);

/** @brief Copy live telemetry counters for an initialized UNCP backend stream. */
GGML_BACKEND_API int ggml_backend_uncp_get_stats(ggml_backend_t backend, struct ggml_uncp_stats *out);

/** @brief Reset all telemetry counters for an initialized UNCP backend stream. */
GGML_BACKEND_API int ggml_backend_uncp_reset_stats(ggml_backend_t backend);

/** @brief Serialize live telemetry counters as JSON to path. */
GGML_BACKEND_API int ggml_backend_uncp_dump_stats(ggml_backend_t backend, const char *path);

#ifdef __cplusplus
}
#endif

#endif
