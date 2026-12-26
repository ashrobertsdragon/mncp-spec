/**
 * @file fuzz_graph_kv.c
 * @brief libFuzzer harness exercising DAG compiler, CRC32C, cycle checks, and paged KV validation.
 */

#include "uncp_abi.h"
#include "uncp_graph.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/** @brief Fixed scratch buffers backing simulated device tensor handles. */
struct graph_fuzz_ctx {
    uint8_t bufs[4][4096];
    int refs[4];
};

/** @brief Resolve handle IDs 1..4 to context-owned 4 KB buffers. */
static int fuzz_lookup(
    void *opaque,
    uint64_t handle,
    uint32_t ctx_id,
    struct uncp_handle_view *out_view,
    uint8_t *err_sct,
    uint8_t *err_sc
) {
    struct graph_fuzz_ctx *fc = (struct graph_fuzz_ctx *)opaque;
    if (ctx_id != 1U || handle == 0ULL || handle > 4ULL) {
        if (err_sct != NULL) {
            *err_sct = UNCP_SCT_CMD_SPEC;
        }
        if (err_sc != NULL) {
            *err_sc = UNCP_SC_INVALID_HANDLE;
        }
        return -1;
    }
    out_view->data = fc->bufs[handle - 1ULL];
    out_view->size = sizeof(fc->bufs[0]);
    return 0;
}

/** @brief Track reference count deltas across simulated handles. */
static void fuzz_ref(void *opaque, uint64_t handle, int delta) {
    struct graph_fuzz_ctx *fc = (struct graph_fuzz_ctx *)opaque;
    if (handle >= 1ULL && handle <= 4ULL) {
        fc->refs[handle - 1ULL] += delta;
    }
}

/** @brief Fuzz graph compilation, CRC32C computation, and optional execution against arbitrary inputs. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    struct graph_fuzz_ctx fc;
    struct uncp_compiled_graph g;
    uint8_t dag_copy[8192];
    uint64_t res = 0ULL;
    uint8_t sct = 0U;
    uint8_t sc = 0U;
    uint8_t dnr = 0U;
    size_t split;

    if (size < 4U) {
        return 0;
    }
    memset(&fc, 0, sizeof(fc));
    memset(&g, 0, sizeof(g));

    split = size > sizeof(dag_copy) ? sizeof(dag_copy) : size;
    memcpy(dag_copy, data, split);
    if (split >= sizeof(struct uncp_graph_hdr) && (data[0] & 1U) != 0U) {
        struct uncp_graph_hdr hdr;
        memcpy(&hdr, dag_copy, sizeof(hdr));
        hdr.magic = UNCP_GRAPH_MAGIC;
        hdr.version = 0x0002U;
        hdr.total_bytes = (uint32_t)split;
        hdr.crc32c = 0U;
        memcpy(dag_copy, &hdr, sizeof(hdr));
        hdr.crc32c = uncp_crc32c(dag_copy, split);
        memcpy(dag_copy, &hdr, sizeof(hdr));
    }

    (void)uncp_crc32c(data, size);

    if (uncp_graph_compile_from_buf(
            dag_copy,
            (uint64_t)split,
            1U,
            77ULL,
            fuzz_lookup,
            fuzz_ref,
            &fc,
            &g,
            &res,
            &sct,
            &sc,
            &dnr
        ) == 0) {
        uint8_t args_buf[256];
        size_t args_len = size < sizeof(args_buf) ? size : sizeof(args_buf);
        memcpy(args_buf, data, args_len);
        (void)uncp_graph_exec_from_buf(&g, args_buf, (uint64_t)args_len, fuzz_lookup, &fc, &sct, &sc, &dnr);
        uncp_graph_free(&g, fuzz_ref, &fc);
    }

    return 0;
}
