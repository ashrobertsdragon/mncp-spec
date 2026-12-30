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
        hdr.crc32c = uncp_crc32c(dag_copy + sizeof(hdr), split - sizeof(hdr));
        memcpy(dag_copy, &hdr, sizeof(hdr));
    }

    if ((data[0] & 2U) != 0U && size >= 24U) {
        struct uncp_graph_hdr hdr;
        struct uncp_tensor_desc tds[4];
        struct uncp_graph_node nd;
        struct uncp_rope_scale_params sp;
        uint32_t n_tensors = 0U;
        uint32_t n_nodes = 1U;
        uint8_t mode = (uint8_t)(data[1] & 3U);
        size_t pos;
        memset(&hdr, 0, sizeof(hdr));
        memset(tds, 0, sizeof(tds));
        memset(&nd, 0, sizeof(nd));
        memset(&sp, 0, sizeof(sp));

        tds[0].tensor_id = 1U;
        tds[0].dtype = UNCP_DTYPE_FP32;
        tds[0].rank = 4U;
        tds[0].role = 2U;
        tds[0].buf_handle = 1ULL;
        tds[0].dims[0] = 1U;
        tds[0].dims[1] = 2U;
        tds[0].dims[2] = 2U;
        tds[0].dims[3] = 8U;
        tds[0].strides[0] = 128U;
        tds[0].strides[1] = 64U;
        tds[0].strides[2] = 32U;
        tds[0].strides[3] = 4U;
        tds[0].byte_size = 128ULL;

        if (mode == 0U) {
            tds[1] = tds[0];
            tds[1].tensor_id = 2U;
            tds[1].role = 3U;
            tds[1].buf_handle = 2ULL;
            n_tensors = 2U;
            nd.opcode = UNCP_OP_ACT;
            nd.num_inputs = 1U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.outputs[0] = 2U;
            nd.op_params[0] = 1U;
            nd.op_params[1] = data[2] & 3U;
            nd.op_params[2] = (uint32_t)UNCP_DTYPE_FP32;
        } else if (mode == 1U) {
            tds[1].tensor_id = 2U;
            tds[1].dtype = UNCP_DTYPE_FP32;
            tds[1].rank = 1U;
            tds[1].role = 0U;
            tds[1].buf_handle = 2ULL;
            tds[1].dims[0] = 8U;
            tds[1].strides[0] = 4U;
            tds[1].byte_size = 32ULL;
            tds[2] = tds[0];
            tds[2].tensor_id = 3U;
            tds[2].role = 3U;
            tds[2].buf_handle = 3ULL;
            n_tensors = 3U;
            nd.opcode = UNCP_OP_RMS_NORM;
            nd.num_inputs = 2U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.inputs[1] = 2U;
            nd.outputs[0] = 3U;
            nd.op_params[0] = 8U;
            nd.op_params[1] = 0x3727C5ACU;
            nd.op_params[2] = (uint32_t)UNCP_DTYPE_FP32;
        } else if (mode == 2U) {
            uint32_t stype = (uint32_t)(data[3] % 5U);
            sp.magic = UNCP_ROPE_SCALE_MAGIC;
            sp.scaling_type = (uint8_t)stype;
            sp.factor = stype == UNCP_ROPE_SCALE_NONE ? 1.0f : 2.0f;
            sp.low_freq_factor = 1.0f;
            sp.high_freq_factor = 4.0f;
            sp.orig_ctx_len = 2048U;
            sp.attn_factor = (data[4] & 1U) ? 1.1f : 0.0f;
            memcpy(fc.bufs[1], &sp, sizeof(sp));
            tds[1].tensor_id = 2U;
            tds[1].dtype = UNCP_DTYPE_UINT32;
            tds[1].rank = 1U;
            tds[1].role = 0U;
            tds[1].buf_handle = 2ULL;
            tds[1].dims[0] = 8U;
            tds[1].strides[0] = 4U;
            tds[1].byte_size = 32ULL;
            tds[2] = tds[0];
            tds[2].tensor_id = 3U;
            tds[2].role = 3U;
            tds[2].buf_handle = 3ULL;
            n_tensors = 3U;
            nd.opcode = UNCP_OP_ROPE;
            nd.num_inputs = 2U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.inputs[1] = 2U;
            nd.outputs[0] = 3U;
            nd.op_params[0] = 2U;
            nd.op_params[1] = 2U;
            nd.op_params[2] = 8U;
            nd.op_params[3] = 0x461C4000U;
            nd.op_params[4] = (uint32_t)(data[5] & 0x0FU);
            nd.op_params[5] = UNCP_ROPE_FLAG_SCALED
                | ((uint32_t)UNCP_DTYPE_FP32 << 8U)
                | (8U << 16U)
                | ((data[6] & 1U) ? UNCP_ROPE_FLAG_NEOX : 0U);
        } else {
            struct uncp_kv_page_table_hdr kvh;
            struct uncp_kv_seq_desc ksd;
            uint32_t tbl[2] = {0U, 1U};
            memset(&kvh, 0, sizeof(kvh));
            memset(&ksd, 0, sizeof(ksd));
            kvh.magic = UNCP_KV_MAGIC;
            kvh.version = 2U;
            kvh.block_tokens = 4U;
            kvh.num_seqs = 1U;
            kvh.max_blocks_per_seq = 2U;
            kvh.k_pool_handle = 3ULL;
            kvh.v_pool_handle = 4ULL;
            ksd.seq_kv_len = (uint32_t)((data[3] % 4U) + 1U);
            ksd.num_blocks = 1U;
            ksd.block_table_offset = 0U;
            ksd.flags = 0U;
            memcpy(fc.bufs[3], &kvh, sizeof(kvh));
            memcpy(fc.bufs[3] + sizeof(kvh), &ksd, sizeof(ksd));
            memcpy(fc.bufs[3] + sizeof(kvh) + sizeof(ksd), tbl, sizeof(tbl));
            tds[1] = tds[0];
            tds[1].tensor_id = 2U;
            tds[1].role = 2U;
            tds[1].buf_handle = 2ULL;
            tds[2] = tds[0];
            tds[2].tensor_id = 3U;
            tds[2].role = 2U;
            tds[2].buf_handle = 2ULL;
            tds[3] = tds[0];
            tds[3].tensor_id = 4U;
            tds[3].role = 3U;
            tds[3].buf_handle = 3ULL;
            n_tensors = 4U;
            nd.opcode = UNCP_OP_SDPA;
            nd.num_inputs = 3U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.inputs[1] = 2U;
            nd.inputs[2] = 3U;
            nd.outputs[0] = 4U;
            nd.op_params[0] = 2U;
            nd.op_params[1] = 2U;
            nd.op_params[2] = (8U << 16U) | 8U;
            nd.op_params[3] = 0U;
            nd.op_params[4] = 2U;
            nd.op_params[5] = UNCP_SDPA_FLAG_PAGED_KV | UNCP_SDPA_FLAG_CAUSAL;
        }

        if (data[7] & 1U) {
            tds[0].dims[1] = (uint32_t)((data[8] & 3U) + 1U);
        }
        if (data[7] & 2U) {
            nd.opcode = data[9];
        }
        pos = sizeof(hdr);
        memcpy(dag_copy + pos, tds, (size_t)n_tensors * sizeof(tds[0]));
        pos += (size_t)n_tensors * sizeof(tds[0]);
        memcpy(dag_copy + pos, &nd, sizeof(nd));
        pos += sizeof(nd);
        hdr.magic = UNCP_GRAPH_MAGIC;
        hdr.version = 0x0002U;
        hdr.flags = 1U;
        hdr.num_tensors = n_tensors;
        hdr.num_nodes = n_nodes;
        hdr.total_bytes = (uint32_t)pos;
        hdr.crc32c = uncp_crc32c(dag_copy + sizeof(hdr), pos - sizeof(hdr));
        memcpy(dag_copy, &hdr, sizeof(hdr));
        split = pos;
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
        memset(args_buf, 0, sizeof(args_buf));
        if ((data[0] & 2U) != 0U) {
            struct uncp_graph_exec_args_hdr ah;
            memset(&ah, 0, sizeof(ah));
            ah.batch_size = 1U;
            ah.seq_len = 2U;
            if ((data[1] & 3U) == 3U) {
                ah.kv_page_table_handle = 4ULL;
                ah.kv_page_table_bytes = (uint32_t)(sizeof(struct uncp_kv_page_table_hdr)
                    + sizeof(struct uncp_kv_seq_desc) + 8U);
            }
            memcpy(args_buf, &ah, sizeof(ah));
            args_len = sizeof(ah);
        } else {
            memcpy(args_buf, data, args_len);
        }
        (void)uncp_graph_exec_from_buf(&g, args_buf, (uint64_t)args_len, fuzz_lookup, &fc, &sct, &sc, &dnr);
        uncp_graph_free(&g, fuzz_ref, &fc);
    }

    return 0;
}
