/**
 * @file uncp_graph.h
 * @brief C11 UNCP v0.3 dynamic graph compiler, Paged KV-cache SDPA, and executor.
 */

#ifndef UNCP_GRAPH_H
#define UNCP_GRAPH_H

#include "uncp_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define UNCP_DEV_MAX_GRAPHS     128U
#define UNCP_MAX_FENCES         16U

/** @brief Device buffer slice returned by handle lookup callback. */
struct uncp_handle_view {
    uint8_t  *data;
    uint64_t size;
};

/** @brief Callback to resolve a context-owned device buffer handle. */
typedef int (*uncp_handle_lookup_fn)(
    void *opaque,
    uint64_t handle,
    uint32_t ctx_id,
    struct uncp_handle_view *out_view,
    uint8_t *err_sct,
    uint8_t *err_sc
);

/** @brief Callback to adjust reference count on a device buffer handle. */
typedef void (*uncp_handle_ref_fn)(
    void *opaque,
    uint64_t handle,
    int delta
);

/** @brief Immutable compiled graph state owned by the device. */
struct uncp_compiled_graph {
    bool                    active;
    uint64_t                graph_handle;
    uint32_t                ctx_id;
    uint32_t                num_tensors;
    uint32_t                num_nodes;
    struct uncp_tensor_desc *tensors;
    struct uncp_graph_node  *nodes;
};

/** @brief Compute Castagnoli CRC32C over byte buffer. */
uint32_t uncp_crc32c(const uint8_t *data, size_t len);

/** @brief Validate and compile serialized DAG snapshot into an immutable graph. */
int uncp_graph_compile_from_buf(
    const uint8_t *dag_buf,
    uint64_t dag_len,
    uint32_t ctx_id,
    uint64_t new_graph_handle,
    uncp_handle_lookup_fn lookup,
    uncp_handle_ref_fn ref_fn,
    void *opaque,
    struct uncp_compiled_graph *out_graph,
    uint64_t *out_res,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Release compiled graph resources and decrement static handle refcounts. */
void uncp_graph_free(
    struct uncp_compiled_graph *g,
    uncp_handle_ref_fn ref_fn,
    void *opaque
);

/** @brief Execute compiled graph against immutable runtime args and paged KV snapshot. */
int uncp_graph_exec_from_buf(
    const struct uncp_compiled_graph *g,
    const uint8_t *args_buf,
    uint64_t args_len,
    uncp_handle_lookup_fn lookup,
    void *opaque,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

#endif
