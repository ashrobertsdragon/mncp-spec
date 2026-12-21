/**
 * @file uncp_graph.c
 * @brief C11 UNCP v0.2 dynamic graph compiler, Paged KV-cache SDPA, and executor.
 */

#include "uncp_graph.h"
#include "uncp_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int set_gerr(
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr,
    uint8_t sct,
    uint8_t sc,
    uint8_t dnr
) {
    *out_sct = sct;
    *out_sc = sc;
    *out_dnr = dnr;
    return -1;
}

static bool gmul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool gbounds_u64(uint64_t off, uint64_t len, uint64_t sz) {
    return off <= sz && len <= (sz - off);
}

static float gbits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t gread_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
           | ((uint32_t)p[1] << 8U)
           | ((uint32_t)p[2] << 16U)
           | ((uint32_t)p[3] << 24U);
}

uint32_t uncp_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    size_t i;
    uint32_t b;

    for (i = 0U; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (b = 0U; b < 8U; ++b) {
            uint32_t mask = (crc & 1U) ? 0x82F63B78U : 0U;
            crc = (crc >> 1U) ^ mask;
        }
    }
    return ~crc;
}

static int find_tensor_index(const struct uncp_tensor_desc *tensors, uint32_t count, uint32_t tid) {
    uint32_t i;
    for (i = 0U; i < count; ++i) {
        if (tensors[i].tensor_id == tid) {
            return (int)i;
        }
    }
    return -1;
}

static bool op_allows_inplace(uint8_t opcode, uint32_t flags, uint32_t param1, uint32_t input_idx) {
    if (opcode == UNCP_OP_ROPE) {
        return input_idx == 0U;
    }
    if (opcode == UNCP_OP_RMS_NORM || opcode == UNCP_OP_LAYER_NORM
        || opcode == UNCP_OP_SOFTMAX) {
        return true;
    }
    if (opcode == UNCP_OP_ACT) {
        return param1 <= UNCP_ACT_RELU;
    }
    if (opcode == UNCP_OP_ELEMWISE) {
        return (flags & 0x1U) == 0U;
    }
    return false;
}

static bool validate_tensor_strides_and_span(
    const struct uncp_tensor_desc *td,
    bool require_bijective
) {
    uint8_t d;
    uint8_t r;
    uint32_t blk_elems;
    uint32_t blk_bytes;
    uint64_t span;
    uint32_t ext[4];
    uint64_t str[4];
    uint32_t active_n = 0U;
    uint32_t i;
    uint32_t j;

    if (td->rank < 1U || td->rank > 4U || !uncp_dtype_is_valid(td->dtype)) {
        return false;
    }
    r = td->rank;
    for (d = 0U; d < r; ++d) {
        if (td->dims[d] == 0U) {
            return false;
        }
    }
    for (d = r; d < 4U; ++d) {
        if (td->dims[d] != 0U || td->strides[d] != 0U) {
            return false;
        }
        if ((td->flags & UNCP_TENSOR_FLAG_DYN_DIM(d)) != 0U) {
            return false;
        }
    }

    blk_elems = uncp_dtype_block_elems(td->dtype);
    blk_bytes = uncp_dtype_block_bytes(td->dtype);
    if (blk_bytes == 0U) {
        return false;
    }

    if (blk_elems > 1U) {
        uint32_t inner_blocks;
        uint64_t add_b;
        if ((td->dims[r - 1U] % blk_elems) != 0U) {
            return false;
        }
        inner_blocks = td->dims[r - 1U] / blk_elems;
        if (td->strides[r - 1U] != blk_bytes) {
            return false;
        }
        span = blk_bytes;
        if (inner_blocks > 1U) {
            if (!gmul_u64((uint64_t)(inner_blocks - 1U), blk_bytes, &add_b)
                || add_b > UINT64_MAX - span) {
                return false;
            }
            span += add_b;
            ext[active_n] = inner_blocks;
            str[active_n] = blk_bytes;
            active_n += 1U;
        }
        for (d = 0U; d < r - 1U; ++d) {
            if ((td->strides[d] % blk_bytes) != 0U) {
                return false;
            }
            if (td->dims[d] > 1U) {
                if (td->strides[d] != 0U) {
                    if (!gmul_u64((uint64_t)(td->dims[d] - 1U), td->strides[d], &add_b)
                        || add_b > UINT64_MAX - span) {
                        return false;
                    }
                    span += add_b;
                }
                ext[active_n] = td->dims[d];
                str[active_n] = td->strides[d];
                active_n += 1U;
            }
        }
    } else {
        uint64_t add_b;
        span = blk_bytes;
        for (d = 0U; d < r; ++d) {
            if (td->dims[d] > 1U) {
                if (td->strides[d] != 0U) {
                    if (!gmul_u64((uint64_t)(td->dims[d] - 1U), td->strides[d], &add_b)
                        || add_b > UINT64_MAX - span) {
                        return false;
                    }
                    span += add_b;
                }
                ext[active_n] = td->dims[d];
                str[active_n] = td->strides[d];
                active_n += 1U;
            }
        }
    }

    if (span > td->byte_size) {
        return false;
    }

    if (require_bijective && active_n > 0U) {
        for (i = 0U; i < active_n; ++i) {
            if (str[i] < blk_bytes) {
                return false;
            }
        }
        for (i = 0U; i < active_n; ++i) {
            for (j = i + 1U; j < active_n; ++j) {
                if (str[j] < str[i]) {
                    uint64_t ts = str[i];
                    uint32_t te = ext[i];
                    str[i] = str[j];
                    ext[i] = ext[j];
                    str[j] = ts;
                    ext[j] = te;
                }
            }
        }
        for (i = 0U; i + 1U < active_n; ++i) {
            uint64_t needed;
            if (!gmul_u64(ext[i], str[i], &needed) || str[i + 1U] < needed) {
                return false;
            }
        }
    }
    return true;
}

static bool check_tensor_desc_inplace(const struct uncp_tensor_desc *a, const struct uncp_tensor_desc *b) {
    uint8_t d;
    if (a->dtype != b->dtype || a->rank != b->rank) {
        return false;
    }
    for (d = 0U; d < a->rank; ++d) {
        if (a->dims[d] != b->dims[d]) {
            return false;
        }
        if (a->dims[d] > 1U && a->strides[d] != b->strides[d]) {
            return false;
        }
    }
    return validate_tensor_strides_and_span(a, true)
           && validate_tensor_strides_and_span(b, true);
}

static bool compute_tensor_eff_dims(
    const struct uncp_tensor_desc *td,
    const struct uncp_graph_exec_args_hdr *args,
    uint32_t dyn_m,
    uint32_t eff_dims[4]
) {
    uint8_t d;
    uint8_t r = td->rank;
    for (d = 0U; d < 4U; ++d) {
        eff_dims[d] = td->dims[d];
    }
    for (d = 0U; d < r; ++d) {
        uint32_t val;
        if ((td->flags & UNCP_TENSOR_FLAG_DYN_DIM(d)) == 0U) {
            continue;
        }
        if (r == 4U) {
            if (d == 0U) {
                val = args->batch_size;
            } else if (d == 1U) {
                val = args->seq_len;
            } else {
                return false;
            }
        } else if (r == 3U) {
            if (d == 0U) {
                if ((td->flags & UNCP_TENSOR_FLAG_DYN_DIM(1U)) != 0U) {
                    val = args->batch_size;
                } else {
                    if (args->batch_size != 1U) {
                        return false;
                    }
                    val = args->seq_len;
                }
            } else if (d == 1U) {
                val = args->seq_len;
            } else {
                return false;
            }
        } else {
            if (d == 0U) {
                val = dyn_m;
            } else {
                return false;
            }
        }
        if (val == 0U || val > td->dims[d]) {
            return false;
        }
        eff_dims[d] = val;
    }
    return true;
}

static bool prod_dims_u64(const uint32_t dims[4], uint8_t rank, uint64_t *out) {
    uint64_t p = 1ULL;
    uint8_t d;
    for (d = 0U; d < rank; ++d) {
        if (!gmul_u64(p, dims[d], &p)) {
            return false;
        }
    }
    *out = p;
    return true;
}

static bool tensor_is_packed_row_major(
    const struct uncp_tensor_desc *td,
    const uint32_t eff_dims[4]
) {
    uint32_t blk_elems = uncp_dtype_block_elems(td->dtype);
    uint32_t blk_bytes = uncp_dtype_block_bytes(td->dtype);
    uint64_t expected_stride = blk_bytes;
    int d;

    for (d = (int)td->rank - 1; d >= 0; --d) {
        uint32_t units = (d == (int)td->rank - 1 && blk_elems > 1U)
                             ? (eff_dims[d] / blk_elems)
                             : eff_dims[d];
        if (units > 1U && (uint64_t)td->strides[d] != expected_stride) {
            return false;
        }
        if (!gmul_u64(expected_stride, units, &expected_stride)) {
            return false;
        }
    }
    return true;
}

static int gather_strided_tensor(
    const uint8_t *src,
    uint64_t src_bytes,
    const struct uncp_tensor_desc *td,
    const uint32_t eff_dims[4],
    uint8_t **out_packed,
    uint64_t *out_bytes,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    uint32_t blk_elems = uncp_dtype_block_elems(td->dtype);
    uint32_t blk_bytes = uncp_dtype_block_bytes(td->dtype);
    uint32_t u_dims[4] = {1U, 1U, 1U, 1U};
    uint64_t u_str[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t total_units = 1ULL;
    uint64_t total_bytes = 0ULL;
    uint8_t *buf;
    uint8_t d;
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    uint32_t i3;
    uint64_t dst_idx = 0ULL;

    for (d = 0U; d < td->rank; ++d) {
        uint8_t off = (uint8_t)(4U - td->rank + d);
        if (d == td->rank - 1U && blk_elems > 1U) {
            if ((eff_dims[d] % blk_elems) != 0U) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
            }
            u_dims[off] = eff_dims[d] / blk_elems;
        } else {
            u_dims[off] = eff_dims[d];
        }
        u_str[off] = td->strides[d];
        if (!gmul_u64(total_units, u_dims[off], &total_units)) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }
    if (!gmul_u64(total_units, blk_bytes, &total_bytes)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    buf = (uint8_t *)malloc((size_t)(total_bytes > 0ULL ? total_bytes : 1ULL));
    if (buf == NULL) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }

    for (i0 = 0U; i0 < u_dims[0]; ++i0) {
        uint64_t o0 = (uint64_t)i0 * u_str[0];
        for (i1 = 0U; i1 < u_dims[1]; ++i1) {
            uint64_t o1 = o0 + (uint64_t)i1 * u_str[1];
            for (i2 = 0U; i2 < u_dims[2]; ++i2) {
                uint64_t o2 = o1 + (uint64_t)i2 * u_str[2];
                for (i3 = 0U; i3 < u_dims[3]; ++i3) {
                    uint64_t o3 = o2 + (uint64_t)i3 * u_str[3];
                    if (!gbounds_u64(o3, blk_bytes, src_bytes)) {
                        free(buf);
                        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                    }
                    memcpy(buf + dst_idx * blk_bytes, src + o3, blk_bytes);
                    dst_idx += 1ULL;
                }
            }
        }
    }
    *out_packed = buf;
    *out_bytes = total_bytes;
    return 0;
}

static int scatter_strided_tensor(
    const uint8_t *packed,
    uint8_t *dst,
    uint64_t dst_bytes,
    const struct uncp_tensor_desc *td,
    const uint32_t eff_dims[4],
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    uint32_t blk_elems = uncp_dtype_block_elems(td->dtype);
    uint32_t blk_bytes = uncp_dtype_block_bytes(td->dtype);
    uint32_t u_dims[4] = {1U, 1U, 1U, 1U};
    uint64_t u_str[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint8_t d;
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    uint32_t i3;
    uint64_t src_idx = 0ULL;

    for (d = 0U; d < td->rank; ++d) {
        uint8_t off = (uint8_t)(4U - td->rank + d);
        if (d == td->rank - 1U && blk_elems > 1U) {
            if ((eff_dims[d] % blk_elems) != 0U) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
            }
            u_dims[off] = eff_dims[d] / blk_elems;
        } else {
            u_dims[off] = eff_dims[d];
        }
        u_str[off] = td->strides[d];
    }

    for (i0 = 0U; i0 < u_dims[0]; ++i0) {
        uint64_t o0 = (uint64_t)i0 * u_str[0];
        for (i1 = 0U; i1 < u_dims[1]; ++i1) {
            uint64_t o1 = o0 + (uint64_t)i1 * u_str[1];
            for (i2 = 0U; i2 < u_dims[2]; ++i2) {
                uint64_t o2 = o1 + (uint64_t)i2 * u_str[2];
                for (i3 = 0U; i3 < u_dims[3]; ++i3) {
                    uint64_t o3 = o2 + (uint64_t)i3 * u_str[3];
                    if (!gbounds_u64(o3, blk_bytes, dst_bytes)) {
                        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                    }
                    memcpy(dst + o3, packed + src_idx * blk_bytes, blk_bytes);
                    src_idx += 1ULL;
                }
            }
        }
    }
    return 0;
}

static bool dims_match_exact(const uint32_t a[4], uint8_t ra, const uint32_t b[4], uint8_t rb) {
    uint8_t d;
    if (ra != rb) {
        return false;
    }
    for (d = 0U; d < ra; ++d) {
        if (a[d] != b[d]) {
            return false;
        }
    }
    return true;
}

static int gather_broadcast_tensor(
    const uint8_t *src,
    uint64_t src_bytes,
    const struct uncp_tensor_desc *td,
    const uint32_t in_eff[4],
    const uint32_t out_eff[4],
    uint8_t out_rank,
    uint8_t **out_packed,
    uint64_t *out_bytes,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    uint32_t elem_b = uncp_dtype_block_bytes(td->dtype);
    uint32_t t_dims[4] = {1U, 1U, 1U, 1U};
    uint32_t s_dims[4] = {1U, 1U, 1U, 1U};
    uint64_t s_str[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t total_elems = 1ULL;
    uint64_t total_bytes = 0ULL;
    uint8_t *buf;
    uint8_t d;
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    uint32_t i3;
    uint64_t dst_idx = 0ULL;

    if (uncp_dtype_is_block_quant(td->dtype) || td->rank > out_rank) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    for (d = 0U; d < out_rank; ++d) {
        uint8_t off = (uint8_t)(4U - out_rank + d);
        t_dims[off] = out_eff[d];
        if (!gmul_u64(total_elems, t_dims[off], &total_elems)) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
        }
    }
    for (d = 0U; d < td->rank; ++d) {
        uint8_t off = (uint8_t)(4U - td->rank + d);
        s_dims[off] = in_eff[d];
        s_str[off] = td->strides[d];
        if (s_dims[off] != 1U && s_dims[off] != t_dims[off]) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
    }
    if (!gmul_u64(total_elems, elem_b, &total_bytes)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }
    buf = (uint8_t *)malloc((size_t)(total_bytes > 0ULL ? total_bytes : 1ULL));
    if (buf == NULL) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }
    for (i0 = 0U; i0 < t_dims[0]; ++i0) {
        uint64_t o0 = (s_dims[0] == 1U ? 0ULL : (uint64_t)i0) * s_str[0];
        for (i1 = 0U; i1 < t_dims[1]; ++i1) {
            uint64_t o1 = o0 + (s_dims[1] == 1U ? 0ULL : (uint64_t)i1) * s_str[1];
            for (i2 = 0U; i2 < t_dims[2]; ++i2) {
                uint64_t o2 = o1 + (s_dims[2] == 1U ? 0ULL : (uint64_t)i2) * s_str[2];
                for (i3 = 0U; i3 < t_dims[3]; ++i3) {
                    uint64_t o3 = o2 + (s_dims[3] == 1U ? 0ULL : (uint64_t)i3) * s_str[3];
                    if (!gbounds_u64(o3, elem_b, src_bytes)) {
                        free(buf);
                        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                    }
                    memcpy(buf + dst_idx * elem_b, src + o3, elem_b);
                    dst_idx += 1ULL;
                }
            }
        }
    }
    *out_packed = buf;
    *out_bytes = total_bytes;
    return 0;
}

static void right_align_mask_dims(const struct uncp_tensor_desc *mt, uint32_t out_dims[4]) {
    uint8_t d;
    out_dims[0] = 1U;
    out_dims[1] = 1U;
    out_dims[2] = 1U;
    out_dims[3] = 1U;
    for (d = 0U; d < mt->rank; ++d) {
        out_dims[4U - mt->rank + d] = mt->dims[d];
    }
}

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
) {
    struct uncp_graph_hdr hdr;
    uint64_t t_bytes;
    uint64_t n_bytes;
    uint64_t expected_total;
    struct uncp_tensor_desc *tensors = NULL;
    struct uncp_graph_node *nodes = NULL;
    int32_t *produced_by = NULL;
    uint32_t i;

    *out_res = 0ULL;
    memset(out_graph, 0, sizeof(*out_graph));
    if (dag_len < sizeof(hdr)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    memcpy(&hdr, dag_buf, sizeof(hdr));
    if (hdr.magic != UNCP_GRAPH_MAGIC || hdr.version != 0x0002U
        || (hdr.flags & 0xFFFEU) != 0U || hdr.reserved != 0ULL
        || hdr.num_tensors == 0U || hdr.num_nodes == 0U
        || hdr.num_tensors > 16384U || hdr.num_nodes > 8192U) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if (!gmul_u64(hdr.num_tensors, sizeof(struct uncp_tensor_desc), &t_bytes)
        || !gmul_u64(hdr.num_nodes, sizeof(struct uncp_graph_node), &n_bytes)
        || t_bytes > UINT64_MAX - sizeof(hdr) - n_bytes) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    expected_total = sizeof(hdr) + t_bytes + n_bytes;
    if ((uint64_t)hdr.total_bytes != expected_total || expected_total != dag_len) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if ((hdr.flags & 1U) != 0U) {
        uint32_t calc = uncp_crc32c(dag_buf + sizeof(hdr), (size_t)(expected_total - sizeof(hdr)));
        if (calc != hdr.crc32c) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_CRC_MISMATCH, 1U);
        }
    }

    tensors = (struct uncp_tensor_desc *)malloc((size_t)t_bytes);
    nodes = (struct uncp_graph_node *)malloc((size_t)n_bytes);
    produced_by = (int32_t *)malloc((size_t)hdr.num_tensors * sizeof(int32_t));
    if (tensors == NULL || nodes == NULL || produced_by == NULL) {
        free(tensors);
        free(nodes);
        free(produced_by);
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }
    memcpy(tensors, dag_buf + sizeof(hdr), (size_t)t_bytes);
    memcpy(nodes, dag_buf + sizeof(hdr) + (size_t)t_bytes, (size_t)n_bytes);

    for (i = 0U; i < hdr.num_tensors; ++i) {
        const struct uncp_tensor_desc *td = &tensors[i];
        uint32_t j;

        produced_by[i] = -1;
        if (td->role > UNCP_TENSOR_ROLE_SCRATCH
            || (td->flags & UNCP_TENSOR_FLAG_RSVD_MASK) != 0U
            || !validate_tensor_strides_and_span(td, false)) {
            free(tensors);
            free(nodes);
            free(produced_by);
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
        for (j = 0U; j < i; ++j) {
            if (tensors[j].tensor_id == td->tensor_id) {
                free(tensors);
                free(nodes);
                free(produced_by);
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            }
        }
        if (td->buf_handle != 0ULL) {
            struct uncp_handle_view view;
            if (lookup(opaque, td->buf_handle, ctx_id, &view, out_sct, out_sc) != 0) {
                free(tensors);
                free(nodes);
                free(produced_by);
                *out_dnr = 1U;
                return -1;
            }
            if (!gbounds_u64(td->byte_offset, td->byte_size, view.size)) {
                free(tensors);
                free(nodes);
                free(produced_by);
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            }
        } else if ((td->flags & UNCP_TENSOR_FLAG_DYN_BIND) == 0U) {
            free(tensors);
            free(nodes);
            free(produced_by);
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
    }

    for (i = 0U; i < hdr.num_nodes; ++i) {
        const struct uncp_graph_node *nd = &nodes[i];
        uint32_t k;
        uint32_t o;
        if (nd->opcode < UNCP_OP_GEMM || nd->opcode > UNCP_OP_TENSOR_CONCAT) {
            *out_res = (uint64_t)i;
            free(tensors);
            free(nodes);
            free(produced_by);
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
        }
        if (nd->reserved != 0U || nd->num_inputs < 1U || nd->num_inputs > 4U
            || nd->num_outputs < 1U || nd->num_outputs > 2U) {
            free(tensors);
            free(nodes);
            free(produced_by);
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
        for (k = 0U; k < nd->num_inputs; ++k) {
            int idx = find_tensor_index(tensors, hdr.num_tensors, nd->inputs[k]);
            if (idx < 0 || produced_by[idx] >= (int32_t)i) {
                free(tensors);
                free(nodes);
                free(produced_by);
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            }
        }
        for (o = 0U; o < nd->num_outputs; ++o) {
            int oidx = find_tensor_index(tensors, hdr.num_tensors, nd->outputs[o]);
            bool is_inplace = false;
            if (oidx < 0 || !validate_tensor_strides_and_span(&tensors[oidx], true)) {
                free(tensors);
                free(nodes);
                free(produced_by);
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            }
            for (k = 0U; k < nd->num_inputs; ++k) {
                int iidx = find_tensor_index(tensors, hdr.num_tensors, nd->inputs[k]);
                if (iidx == oidx) {
                    if (!op_allows_inplace(nd->opcode, nd->flags, nd->op_params[1], k)
                        || !check_tensor_desc_inplace(&tensors[oidx], &tensors[iidx])) {
                        free(tensors);
                        free(nodes);
                        free(produced_by);
                        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                    }
                    is_inplace = true;
                }
            }
            if (!is_inplace
                && (tensors[oidx].role == UNCP_TENSOR_ROLE_WEIGHT
                    || tensors[oidx].role == UNCP_TENSOR_ROLE_INPUT
                    || produced_by[oidx] >= 0)) {
                free(tensors);
                free(nodes);
                free(produced_by);
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            }
            produced_by[oidx] = (int32_t)i;
        }
    }

    for (i = 0U; i < hdr.num_tensors; ++i) {
        if (tensors[i].buf_handle != 0ULL && ref_fn != NULL) {
            ref_fn(opaque, tensors[i].buf_handle, 1);
        }
    }
    free(produced_by);

    out_graph->active = true;
    out_graph->graph_handle = new_graph_handle;
    out_graph->ctx_id = ctx_id;
    out_graph->num_tensors = hdr.num_tensors;
    out_graph->num_nodes = hdr.num_nodes;
    out_graph->tensors = tensors;
    out_graph->nodes = nodes;
    return 0;
}

void uncp_graph_free(
    struct uncp_compiled_graph *g,
    uncp_handle_ref_fn ref_fn,
    void *opaque
) {
    uint32_t i;
    if (g == NULL || !g->active) {
        return;
    }
    if (g->tensors != NULL && ref_fn != NULL) {
        for (i = 0U; i < g->num_tensors; ++i) {
            if (g->tensors[i].buf_handle != 0ULL) {
                ref_fn(opaque, g->tensors[i].buf_handle, -1);
            }
        }
    }
    free(g->tensors);
    free(g->nodes);
    memset(g, 0, sizeof(*g));
}

static bool ptrs_overlap(const uint8_t *a, uint64_t a_sz, const uint8_t *b, uint64_t b_sz) {
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    if (a_sz == 0ULL || b_sz == 0ULL) {
        return false;
    }
    return (a0 < b0 + (uintptr_t)b_sz) && (b0 < a0 + (uintptr_t)a_sz);
}

static int exec_sdpa_paged_node(
    const struct uncp_graph_node *nd,
    const struct uncp_tensor_desc *qt,
    const uint8_t *q_ptr,
    uint64_t q_bytes,
    const struct uncp_tensor_desc *kt,
    const uint8_t *k_new_ptr,
    uint64_t k_new_bytes,
    const struct uncp_tensor_desc *vt,
    const uint8_t *v_new_ptr,
    uint64_t v_new_bytes,
    const struct uncp_tensor_desc *mt,
    const uint8_t *mask_ptr,
    uint64_t mask_bytes,
    const struct uncp_tensor_desc *ot,
    uint8_t *o_ptr,
    uint64_t o_bytes,
    const struct uncp_graph_exec_args_hdr *args,
    const struct uncp_seq_exec_desc *seq_descs,
    const uint8_t *kv_table_snap,
    uint64_t kv_table_bytes,
    uint32_t ctx_id,
    uncp_handle_lookup_fn lookup,
    void *opaque,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    struct uncp_kv_page_table_hdr khdr;
    struct uncp_handle_view k_pool;
    struct uncp_handle_view v_pool;
    uint32_t num_q_heads = nd->op_params[0];
    uint32_t num_kv_heads = nd->op_params[1];
    uint32_t qk_dim = nd->op_params[2] & 0xFFFFU;
    uint32_t v_dim = (nd->op_params[2] >> 16U) & 0xFFFFU;
    uint32_t eff_v_dim = v_dim == 0U ? qk_dim : v_dim;
    float scale = (nd->op_params[3] == 0U) ? (1.0f / sqrtf((float)qk_dim)) : gbits_to_f32(nd->op_params[3]);
    uint32_t flags = nd->op_params[5];
    bool causal = (flags & UNCP_SDPA_FLAG_CAUSAL) != 0U;
    bool has_mask = (flags & UNCP_SDPA_FLAG_HAS_MASK) != 0U;
    bool hetero = (args->flags & UNCP_EXEC_FLAG_HETERO_BATCH) != 0U;
    uint64_t seqs_bytes;
    uint64_t rem;
    uint32_t total_entries;
    bool unified_pool;
    uint64_t k_blk_bytes = 0ULL;
    uint64_t v_blk_bytes = 0ULL;
    uint64_t pool_stride = 0ULL;
    uint64_t k_elem_b = 0ULL;
    uint64_t v_elem_b = 0ULL;
    uint32_t m_dims[4] = {1U, 1U, 1U, 1U};
    const struct uncp_kv_seq_desc *kv_seqs;
    const uint32_t *phys_ids;
    uint32_t b;
    uint32_t b2;

    if (!uncp_dtype_is_scalar_float(qt->dtype)
        || !uncp_dtype_is_scalar_float(kt->dtype)
        || !uncp_dtype_is_scalar_float(vt->dtype)
        || !uncp_dtype_is_scalar_float(ot->dtype)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
    }
    if (has_mask) {
        if (mt == NULL || mask_ptr == NULL || !uncp_dtype_is_scalar_float(mt->dtype)) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
        }
        right_align_mask_dims(mt, m_dims);
    }
    if (num_q_heads == 0U || num_kv_heads == 0U || (num_q_heads % num_kv_heads) != 0U
        || qk_dim == 0U || eff_v_dim == 0U || !isfinite(scale)
        || kv_table_snap == NULL || kv_table_bytes < sizeof(khdr)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    memcpy(&khdr, kv_table_snap, sizeof(khdr));
    if (khdr.magic != UNCP_KV_MAGIC || khdr.version != 0x0002U
        || khdr.block_tokens == 0U || (khdr.block_tokens & (khdr.block_tokens - 1U)) != 0U
        || khdr.num_seqs != args->batch_size || khdr.max_blocks_per_seq == 0U) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if (!gmul_u64(khdr.num_seqs, sizeof(struct uncp_kv_seq_desc), &seqs_bytes)
        || seqs_bytes > kv_table_bytes - sizeof(khdr)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    rem = kv_table_bytes - sizeof(khdr) - seqs_bytes;
    if ((rem % 4ULL) != 0ULL) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    total_entries = (uint32_t)(rem / 4ULL);
    if (lookup(opaque, khdr.k_pool_handle, ctx_id, &k_pool, out_sct, out_sc) != 0
        || lookup(opaque, khdr.v_pool_handle, ctx_id, &v_pool, out_sct, out_sc) != 0) {
        *out_dnr = 1U;
        return -1;
    }
    unified_pool = (khdr.k_pool_handle == khdr.v_pool_handle);

    uint64_t k_blk_elems = 0ULL;
    uint64_t v_blk_elems = 0ULL;
    uint64_t t_tmp = 0ULL;
    if (!gmul_u64(num_kv_heads, khdr.block_tokens, &t_tmp)
        || !gmul_u64(t_tmp, qk_dim, &k_blk_elems)
        || !gmul_u64(t_tmp, eff_v_dim, &v_blk_elems)
        || !uncp_tensor_byte_size(kt->dtype, k_blk_elems, &k_blk_bytes)
        || !uncp_tensor_byte_size(vt->dtype, v_blk_elems, &v_blk_bytes)
        || !uncp_tensor_byte_size(kt->dtype, 1ULL, &k_elem_b)
        || !uncp_tensor_byte_size(vt->dtype, 1ULL, &v_elem_b)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if (unified_pool) {
        if (k_blk_bytes > UINT64_MAX - v_blk_bytes) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
        pool_stride = k_blk_bytes + v_blk_bytes;
    } else {
        pool_stride = k_blk_bytes;
    }

    kv_seqs = (const struct uncp_kv_seq_desc *)(kv_table_snap + sizeof(khdr));
    phys_ids = (const uint32_t *)(kv_table_snap + sizeof(khdr) + seqs_bytes);

    for (b = 0U; b < khdr.num_seqs; ++b) {
        uint32_t q_len_b = hetero ? seq_descs[b].q_len : args->seq_len;
        uint32_t seq_pos_b = hetero ? seq_descs[b].seq_pos : args->seq_pos;
        uint32_t expected_blks;
        uint32_t blk_i;
        if ((kv_seqs[b].flags & UNCP_KV_SEQ_FLAG_RSVD_MASK) != 0U || kv_seqs[b].seq_kv_len == 0U) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
        if (hetero && kv_seqs[b].seq_kv_len != seq_descs[b].kv_len) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
        expected_blks = ((kv_seqs[b].seq_kv_len - 1U) / khdr.block_tokens) + 1U;
        if (kv_seqs[b].num_blocks != expected_blks || kv_seqs[b].num_blocks > khdr.max_blocks_per_seq
            || kv_seqs[b].block_table_offset > total_entries
            || kv_seqs[b].num_blocks > total_entries - kv_seqs[b].block_table_offset) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        }
        if ((kv_seqs[b].flags & UNCP_KV_SEQ_FLAG_WRITE_NEW) != 0U) {
            if ((uint64_t)seq_pos_b + (uint64_t)q_len_b > (uint64_t)kv_seqs[b].seq_kv_len) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            }
        }
        for (blk_i = 0U; blk_i < kv_seqs[b].num_blocks; ++blk_i) {
            uint32_t pid = gread_u32_le((const uint8_t *)&phys_ids[kv_seqs[b].block_table_offset + blk_i]);
            uint64_t k_off = 0ULL;
            uint64_t v_off = 0ULL;
            if (!gmul_u64(pid, pool_stride, &k_off)) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            }
            if (unified_pool) {
                if (k_off > UINT64_MAX - k_blk_bytes) {
                    return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                }
                v_off = k_off + k_blk_bytes;
            } else if (!gmul_u64(pid, v_blk_bytes, &v_off)) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            }
            if (!gbounds_u64(k_off, k_blk_bytes, k_pool.size)
                || !gbounds_u64(v_off, v_blk_bytes, v_pool.size)) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            }
        }
    }

    for (b = 0U; b < khdr.num_seqs; ++b) {
        if ((kv_seqs[b].flags & UNCP_KV_SEQ_FLAG_WRITE_NEW) == 0U) {
            continue;
        }
        uint32_t q_len_b = hetero ? seq_descs[b].q_len : args->seq_len;
        uint32_t pos_b = hetero ? seq_descs[b].seq_pos : args->seq_pos;
        uint32_t lo_a = pos_b / khdr.block_tokens;
        uint32_t hi_a = (pos_b + q_len_b - 1U) / khdr.block_tokens;
        for (b2 = 0U; b2 < khdr.num_seqs; ++b2) {
            uint32_t ia;
            uint32_t ib;
            if (b2 == b) {
                continue;
            }
            for (ia = lo_a; ia <= hi_a; ++ia) {
                uint32_t pid_a = gread_u32_le((const uint8_t *)&phys_ids[kv_seqs[b].block_table_offset + ia]);
                for (ib = 0U; ib < kv_seqs[b2].num_blocks; ++ib) {
                    uint32_t pid_b = gread_u32_le((const uint8_t *)&phys_ids[kv_seqs[b2].block_table_offset + ib]);
                    if (pid_a == pid_b) {
                        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                    }
                }
            }
        }
    }

    uint64_t bs_prod = 0ULL;
    uint64_t q_base_e = 0ULL;
    uint64_t k_base_e = 0ULL;
    uint64_t q_elems = 0ULL;
    uint64_t o_elems = 0ULL;
    uint64_t k_elems = 0ULL;
    uint64_t v_elems = 0ULL;
    uint64_t q_req = 0ULL;
    uint64_t o_req = 0ULL;
    uint64_t k_new_req = 0ULL;
    uint64_t v_new_req = 0ULL;
    if (!gmul_u64(args->batch_size, args->seq_len, &bs_prod)
        || !gmul_u64(bs_prod, num_q_heads, &q_base_e)
        || !gmul_u64(bs_prod, num_kv_heads, &k_base_e)
        || !gmul_u64(q_base_e, qk_dim, &q_elems)
        || !gmul_u64(q_base_e, eff_v_dim, &o_elems)
        || !gmul_u64(k_base_e, qk_dim, &k_elems)
        || !gmul_u64(k_base_e, eff_v_dim, &v_elems)
        || !uncp_tensor_byte_size(qt->dtype, q_elems, &q_req)
        || q_req > q_bytes
        || !uncp_tensor_byte_size(ot->dtype, o_elems, &o_req)
        || o_req > o_bytes
        || !uncp_tensor_byte_size(kt->dtype, k_elems, &k_new_req)
        || k_new_req > k_new_bytes
        || !uncp_tensor_byte_size(vt->dtype, v_elems, &v_new_req)
        || v_new_req > v_new_bytes) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
    }

    for (b = 0U; b < khdr.num_seqs; ++b) {
        if ((kv_seqs[b].flags & UNCP_KV_SEQ_FLAG_WRITE_NEW) == 0U) {
            continue;
        }
        uint32_t q_len_b = hetero ? seq_descs[b].q_len : args->seq_len;
        uint32_t pos_b = hetero ? seq_descs[b].seq_pos : args->seq_pos;
        uint32_t qi;
        uint32_t hk;
        uint32_t d;
        for (qi = 0U; qi < q_len_b; ++qi) {
            uint32_t tok_pos = pos_b + qi;
            uint32_t l_blk = tok_pos / khdr.block_tokens;
            uint32_t blk_off = tok_pos % khdr.block_tokens;
            uint32_t pid = gread_u32_le((const uint8_t *)&phys_ids[kv_seqs[b].block_table_offset + l_blk]);
            uint64_t k_blk_base = (uint64_t)pid * pool_stride;
            uint64_t v_blk_base = unified_pool ? (k_blk_base + k_blk_bytes) : ((uint64_t)pid * v_blk_bytes);
            for (hk = 0U; hk < num_kv_heads; ++hk) {
                size_t k_src = (((size_t)b * args->seq_len + qi) * num_kv_heads + hk) * qk_dim;
                size_t k_dst = (size_t)k_blk_base + (((size_t)hk * khdr.block_tokens + blk_off) * qk_dim) * (size_t)k_elem_b;
                size_t v_src = (((size_t)b * args->seq_len + qi) * num_kv_heads + hk) * eff_v_dim;
                size_t v_dst = (size_t)v_blk_base + (((size_t)hk * khdr.block_tokens + blk_off) * eff_v_dim) * (size_t)v_elem_b;
                for (d = 0U; d < qk_dim; ++d) {
                    uncp_write_scalar_f32(k_pool.data + k_dst, kt->dtype, d, uncp_read_scalar_f32(k_new_ptr, kt->dtype, k_src + d), true);
                }
                for (d = 0U; d < eff_v_dim; ++d) {
                    uncp_write_scalar_f32(v_pool.data + v_dst, vt->dtype, d, uncp_read_scalar_f32(v_new_ptr, vt->dtype, v_src + d), true);
                }
            }
        }
    }

    uint32_t gqa = num_q_heads / num_kv_heads;
    for (b = 0U; b < khdr.num_seqs; ++b) {
        uint32_t q_len_b = hetero ? seq_descs[b].q_len : args->seq_len;
        uint32_t pos_b = hetero ? seq_descs[b].seq_pos : args->seq_pos;
        uint32_t kv_len_b = kv_seqs[b].seq_kv_len;
        float *scores;
        uint32_t hq;
        uint32_t qi;
        uint32_t kj;
        uint32_t d;
        uint64_t m_req = 0ULL;
        if (has_mask) {
            uint64_t m_e0 = 0ULL;
            uint64_t m_e1 = 0ULL;
            uint64_t m_elems = 0ULL;
            if ((m_dims[0] != 1U && m_dims[0] != args->batch_size)
                || (m_dims[1] != 1U && m_dims[1] != num_q_heads)
                || (m_dims[2] != 1U && m_dims[2] < q_len_b)
                || (m_dims[3] != 1U && m_dims[3] < kv_len_b)
                || !gmul_u64(m_dims[0], m_dims[1], &m_e0)
                || !gmul_u64(m_e0, m_dims[2], &m_e1)
                || !gmul_u64(m_e1, m_dims[3], &m_elems)
                || !uncp_tensor_byte_size(mt->dtype, m_elems, &m_req)
                || m_req > mask_bytes) {
                return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
            }
        }
        scores = (float *)malloc((size_t)kv_len_b * sizeof(float));
        if (scores == NULL) {
            return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
        }
        for (hq = 0U; hq < num_q_heads; ++hq) {
            uint32_t hk = hq / gqa;
            for (qi = 0U; qi < q_len_b; ++qi) {
                float mx = -INFINITY;
                bool has_bad = false;
                uint64_t q_abs = (uint64_t)pos_b + (uint64_t)qi;
                for (kj = 0U; kj < kv_len_b; ++kj) {
                    if (causal && (uint64_t)kj > q_abs) {
                        scores[kj] = -INFINITY;
                        continue;
                    }
                    uint32_t l_blk = kj / khdr.block_tokens;
                    uint32_t blk_off = kj % khdr.block_tokens;
                    uint32_t pid = gread_u32_le((const uint8_t *)&phys_ids[kv_seqs[b].block_table_offset + l_blk]);
                    uint64_t k_blk_base = (uint64_t)pid * pool_stride;
                    size_t k_slot = (size_t)k_blk_base + (((size_t)hk * khdr.block_tokens + blk_off) * qk_dim) * (size_t)k_elem_b;
                    size_t q_off = (((size_t)b * args->seq_len + qi) * num_q_heads + hq) * qk_dim;
                    float dot = 0.0f;
                    for (d = 0U; d < qk_dim; ++d) {
                        dot += uncp_read_scalar_f32(q_ptr, qt->dtype, q_off + d)
                               * uncp_read_scalar_f32(k_pool.data + k_slot, kt->dtype, d);
                    }
                    float sc = dot * scale;
                    if (has_mask) {
                        size_t mb = (m_dims[0] == 1U) ? 0U : (size_t)b;
                        size_t mh = (m_dims[1] == 1U) ? 0U : (size_t)hq;
                        size_t mq = (m_dims[2] == 1U) ? 0U : (size_t)qi;
                        size_t mk = (m_dims[3] == 1U) ? 0U : (size_t)kj;
                        size_t m_idx = (((mb * m_dims[1] + mh) * m_dims[2] + mq) * m_dims[3] + mk);
                        sc += uncp_read_scalar_f32(mask_ptr, mt->dtype, m_idx);
                    }
                    scores[kj] = sc;
                    if (isnan(sc) || (isinf(sc) && sc > 0.0f)) {
                        has_bad = true;
                    } else if (sc > mx) {
                        mx = sc;
                    }
                }
                size_t o_off = (((size_t)b * args->seq_len + qi) * num_q_heads + hq) * eff_v_dim;
                if (has_bad || (isinf(mx) && mx < 0.0f)) {
                    float fill = has_bad ? NAN : 0.0f;
                    for (d = 0U; d < eff_v_dim; ++d) {
                        uncp_write_scalar_f32(o_ptr, ot->dtype, o_off + d, fill, true);
                    }
                    continue;
                }
                float sum = 0.0f;
                for (kj = 0U; kj < kv_len_b; ++kj) {
                    scores[kj] = expf(scores[kj] - mx);
                    sum += scores[kj];
                }
                for (kj = 0U; kj < kv_len_b; ++kj) {
                    scores[kj] /= sum;
                }
                for (d = 0U; d < eff_v_dim; ++d) {
                    float acc = 0.0f;
                    for (kj = 0U; kj < kv_len_b; ++kj) {
                        uint32_t l_blk = kj / khdr.block_tokens;
                        uint32_t blk_off = kj % khdr.block_tokens;
                        uint32_t pid = gread_u32_le((const uint8_t *)&phys_ids[kv_seqs[b].block_table_offset + l_blk]);
                        uint64_t v_blk_base = unified_pool
                                                  ? ((uint64_t)pid * pool_stride + k_blk_bytes)
                                                  : ((uint64_t)pid * v_blk_bytes);
                        size_t v_slot = (size_t)v_blk_base + (((size_t)hk * khdr.block_tokens + blk_off) * eff_v_dim) * (size_t)v_elem_b;
                        acc += scores[kj] * uncp_read_scalar_f32(v_pool.data + v_slot, vt->dtype, d);
                    }
                    uncp_write_scalar_f32(o_ptr, ot->dtype, o_off + d, acc, true);
                }
            }
        }
        free(scores);
    }
    return 0;
}

int uncp_graph_exec_from_buf(
    const struct uncp_compiled_graph *g,
    const uint8_t *args_buf,
    uint64_t args_len,
    uncp_handle_lookup_fn lookup,
    void *opaque,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
) {
    struct uncp_graph_exec_args_hdr args;
    uint64_t bind_bytes;
    uint64_t seq_desc_bytes = 0ULL;
    uint64_t expected_args_len;
    bool hetero;
    uint8_t **t_ptrs = NULL;
    uint64_t *t_sizes = NULL;
    struct uncp_binding_entry *bindings = NULL;
    struct uncp_seq_exec_desc *seq_descs = NULL;
    uint8_t *kv_table_snap = NULL;
    uint32_t i;
    uint32_t j;
    int rc = 0;

    if (g == NULL || !g->active || args_len < sizeof(args)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    memcpy(&args, args_buf, sizeof(args));
    if ((args.flags & UNCP_EXEC_FLAG_RSVD_MASK) != 0U) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
    }
    hetero = (args.flags & UNCP_EXEC_FLAG_HETERO_BATCH) != 0U;
    if (args.batch_size == 0U || args.seq_len == 0U || args.num_bindings > g->num_tensors) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if (!gmul_u64(args.num_bindings, sizeof(struct uncp_binding_entry), &bind_bytes)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if (hetero && !gmul_u64(args.batch_size, sizeof(struct uncp_seq_exec_desc), &seq_desc_bytes)) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    if (bind_bytes > UINT64_MAX - sizeof(args) - seq_desc_bytes) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }
    expected_args_len = sizeof(args) + bind_bytes + seq_desc_bytes;
    if (args_len != expected_args_len) {
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
    }

    t_ptrs = (uint8_t **)calloc(g->num_tensors, sizeof(uint8_t *));
    t_sizes = (uint64_t *)calloc(g->num_tensors, sizeof(uint64_t));
    if (t_ptrs == NULL || t_sizes == NULL) {
        free(t_ptrs);
        free(t_sizes);
        return set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
    }

    if (args.num_bindings > 0U) {
        bindings = (struct uncp_binding_entry *)malloc((size_t)bind_bytes);
        if (bindings == NULL) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
            goto cleanup;
        }
        memcpy(bindings, args_buf + sizeof(args), (size_t)bind_bytes);
        for (i = 0U; i < args.num_bindings; ++i) {
            for (j = i + 1U; j < args.num_bindings; ++j) {
                if (bindings[i].tensor_id == bindings[j].tensor_id) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                    goto cleanup;
                }
            }
        }
    }

    if (hetero) {
        seq_descs = (struct uncp_seq_exec_desc *)malloc((size_t)seq_desc_bytes);
        if (seq_descs == NULL) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
            goto cleanup;
        }
        memcpy(seq_descs, args_buf + sizeof(args) + (size_t)bind_bytes, (size_t)seq_desc_bytes);
        for (i = 0U; i < args.batch_size; ++i) {
            if (seq_descs[i].flags != 0U || seq_descs[i].q_len == 0U
                || seq_descs[i].q_len > args.seq_len || seq_descs[i].kv_len == 0U) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                goto cleanup;
            }
        }
    }

    if (args.kv_page_table_handle != 0ULL) {
        struct uncp_handle_view kvt_view;
        if (args.kv_page_table_bytes < sizeof(struct uncp_kv_page_table_hdr)) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            goto cleanup;
        }
        if (lookup(opaque, args.kv_page_table_handle, g->ctx_id, &kvt_view, out_sct, out_sc) != 0) {
            *out_dnr = 1U;
            rc = -1;
            goto cleanup;
        }
        if ((uint64_t)args.kv_page_table_bytes > kvt_view.size) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            goto cleanup;
        }
        kv_table_snap = (uint8_t *)malloc((size_t)args.kv_page_table_bytes);
        if (kv_table_snap == NULL) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
            goto cleanup;
        }
        memcpy(kv_table_snap, kvt_view.data, (size_t)args.kv_page_table_bytes);
    }

    uint64_t bs64;
    if (!gmul_u64(args.batch_size, args.seq_len, &bs64) || bs64 > UINT32_MAX) {
        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
        goto cleanup;
    }
    uint32_t dyn_m = (uint32_t)bs64;

    for (i = 0U; i < g->num_tensors; ++i) {
        const struct uncp_tensor_desc *td = &g->tensors[i];
        uint32_t dummy_eff[4];
        if (td->buf_handle != 0ULL) {
            struct uncp_handle_view view;
            if (lookup(opaque, td->buf_handle, g->ctx_id, &view, out_sct, out_sc) != 0) {
                *out_dnr = 1U;
                rc = -1;
                goto cleanup;
            }
            t_ptrs[i] = view.data + td->byte_offset;
            t_sizes[i] = td->byte_size;
        }
        if (!compute_tensor_eff_dims(td, &args, dyn_m, dummy_eff)) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            goto cleanup;
        }
    }

    for (i = 0U; i < args.num_bindings; ++i) {
        int tidx = find_tensor_index(g->tensors, g->num_tensors, bindings[i].tensor_id);
        struct uncp_handle_view view;
        if (bindings[i].reserved != 0U || tidx < 0
            || (g->tensors[tidx].flags & UNCP_TENSOR_FLAG_DYN_BIND) == 0U) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            goto cleanup;
        }
        if (lookup(opaque, bindings[i].buf_handle, g->ctx_id, &view, out_sct, out_sc) != 0) {
            *out_dnr = 1U;
            rc = -1;
            goto cleanup;
        }
        if (!gbounds_u64(bindings[i].byte_offset, g->tensors[tidx].byte_size, view.size)) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
            goto cleanup;
        }
        t_ptrs[tidx] = view.data + bindings[i].byte_offset;
        t_sizes[tidx] = g->tensors[tidx].byte_size;
    }

    for (i = 0U; i < g->num_tensors; ++i) {
        if (t_ptrs[i] == NULL) {
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
            goto cleanup;
        }
    }

    for (i = 0U; i < g->num_nodes; ++i) {
        const struct uncp_graph_node *nd = &g->nodes[i];
        int in_idx[4] = {-1, -1, -1, -1};
        int out_idx[2] = {-1, -1};
        uint32_t in_eff[4][4];
        uint32_t out_eff[2][4];
        uint8_t *in_tmp[4] = {NULL, NULL, NULL, NULL};
        uint8_t *out_tmp[2] = {NULL, NULL};
        const uint8_t *in_p[4] = {NULL, NULL, NULL, NULL};
        uint64_t in_s[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint8_t *out_p[2] = {NULL, NULL};
        uint64_t out_s[2] = {0ULL, 0ULL};
        uint32_t k;
        uint32_t o;

        for (k = 0U; k < nd->num_inputs; ++k) {
            in_idx[k] = find_tensor_index(g->tensors, g->num_tensors, nd->inputs[k]);
            if (!compute_tensor_eff_dims(&g->tensors[in_idx[k]], &args, dyn_m, in_eff[k])) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                goto node_cleanup;
            }
        }
        for (o = 0U; o < nd->num_outputs; ++o) {
            out_idx[o] = find_tensor_index(g->tensors, g->num_tensors, nd->outputs[o]);
            if (!compute_tensor_eff_dims(&g->tensors[out_idx[o]], &args, dyn_m, out_eff[o])) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                goto node_cleanup;
            }
            for (k = 0U; k < nd->num_inputs; ++k) {
                bool overlap = ptrs_overlap(
                    t_ptrs[out_idx[o]], t_sizes[out_idx[o]], t_ptrs[in_idx[k]], t_sizes[in_idx[k]]
                );
                if (overlap) {
                    bool elem_any_bcast = (nd->opcode == UNCP_OP_ELEMWISE && nd->num_inputs >= 2U
                                           && (!dims_match_exact(in_eff[0], g->tensors[in_idx[0]].rank, out_eff[o], g->tensors[out_idx[o]].rank)
                                               || !dims_match_exact(in_eff[1], g->tensors[in_idx[1]].rank, out_eff[o], g->tensors[out_idx[o]].rank)));
                    bool exact_same = (t_ptrs[out_idx[o]] == t_ptrs[in_idx[k]]
                                       && t_sizes[out_idx[o]] == t_sizes[in_idx[k]]);
                    if (!exact_same || elem_any_bcast
                        || !op_allows_inplace(nd->opcode, nd->flags, nd->op_params[1], k)
                        || !check_tensor_desc_inplace(&g->tensors[out_idx[o]], &g->tensors[in_idx[k]])) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                        goto node_cleanup;
                    }
                }
            }
        }

        for (k = 0U; k < nd->num_inputs; ++k) {
            const struct uncp_tensor_desc *itd = &g->tensors[in_idx[k]];
            bool need_bcast = (nd->opcode == UNCP_OP_ELEMWISE
                               && nd->num_inputs >= 2U
                               && !dims_match_exact(in_eff[k], itd->rank, out_eff[0], g->tensors[out_idx[0]].rank));
            if (need_bcast) {
                rc = gather_broadcast_tensor(
                    t_ptrs[in_idx[k]], t_sizes[in_idx[k]], itd,
                    in_eff[k], out_eff[0], g->tensors[out_idx[0]].rank,
                    &in_tmp[k], &in_s[k], out_sct, out_sc, out_dnr
                );
                if (rc != 0) {
                    goto node_cleanup;
                }
                in_p[k] = in_tmp[k];
            } else if (!tensor_is_packed_row_major(itd, in_eff[k])) {
                rc = gather_strided_tensor(
                    t_ptrs[in_idx[k]], t_sizes[in_idx[k]], itd, in_eff[k],
                    &in_tmp[k], &in_s[k], out_sct, out_sc, out_dnr
                );
                if (rc != 0) {
                    goto node_cleanup;
                }
                in_p[k] = in_tmp[k];
            } else {
                in_p[k] = t_ptrs[in_idx[k]];
                in_s[k] = t_sizes[in_idx[k]];
            }
        }

        for (o = 0U; o < nd->num_outputs; ++o) {
            const struct uncp_tensor_desc *otd = &g->tensors[out_idx[o]];
            if (!tensor_is_packed_row_major(otd, out_eff[o])) {
                uint64_t o_elems = 1ULL;
                uint64_t o_req = 0ULL;
                if (!prod_dims_u64(out_eff[o], otd->rank, &o_elems)
                    || !uncp_tensor_byte_size(otd->dtype, o_elems, &o_req)) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                    goto node_cleanup;
                }
                out_tmp[o] = (uint8_t *)calloc(1U, (size_t)(o_req > 0ULL ? o_req : 1ULL));
                if (out_tmp[o] == NULL) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_OUT_OF_MEMORY, 0U);
                    goto node_cleanup;
                }
                out_p[o] = out_tmp[o];
                out_s[o] = o_req;
            } else {
                out_p[o] = t_ptrs[out_idx[o]];
                out_s[o] = t_sizes[out_idx[o]];
            }
        }

        switch (nd->opcode) {
        case UNCP_OP_GEMV:
        case UNCP_OP_GEMM: {
            bool has_bias = (nd->op_params[5] & UNCP_GEMM_FLAG_HAS_BIAS) != 0U;
            if (nd->num_inputs < (has_bias ? 3U : 2U)) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                break;
            }
            bool a_dyn = (g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U;
            uint32_t m_eff = a_dyn ? dyn_m : nd->op_params[0];
            if (nd->opcode == UNCP_OP_GEMV && m_eff != 1U) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                break;
            }
            uint32_t p3 = nd->op_params[3];
            rc = uncp_exec_gemm_core(
                in_p[0], in_s[0],
                in_p[1], in_s[1],
                has_bias ? in_p[2] : NULL, has_bias ? in_s[2] : 0ULL,
                out_p[0], out_s[0],
                m_eff, nd->op_params[1], nd->op_params[2],
                (uint8_t)(p3 & 0xFFU), (uint8_t)((p3 >> 8U) & 0xFFU),
                (uint8_t)((p3 >> 16U) & 0xFFU), (uint8_t)((p3 >> 24U) & 0xFFU),
                nd->op_params[4], nd->op_params[5],
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_RMS_NORM: {
            bool no_w = (nd->op_params[4] & UNCP_NORM_FLAG_NO_WEIGHT) != 0U;
            bool x_dyn = (g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U;
            uint32_t rows_eff = nd->op_params[0];
            if (x_dyn) {
                uint64_t r64 = 1ULL;
                uint8_t ax;
                for (ax = 0U; ax + 1U < g->tensors[in_idx[0]].rank; ++ax) {
                    if (!gmul_u64(r64, in_eff[0][ax], &r64) || r64 > UINT32_MAX) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                        goto node_cleanup;
                    }
                }
                rows_eff = (uint32_t)r64;
            }
            uint8_t src_dt = (uint8_t)(nd->op_params[3] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[3] >> 8U) & 0xFFU);
            uint8_t w_dt = (!no_w && nd->num_inputs >= 2U) ? g->tensors[in_idx[1]].dtype : src_dt;
            rc = uncp_exec_rms_norm_core(
                in_p[0], in_s[0],
                (!no_w && nd->num_inputs >= 2U) ? in_p[1] : NULL,
                (!no_w && nd->num_inputs >= 2U) ? in_s[1] : 0ULL,
                out_p[0], out_s[0],
                rows_eff, nd->op_params[1], nd->op_params[2],
                src_dt, dst_dt, w_dt, nd->op_params[4],
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_LAYER_NORM: {
            bool no_w = (nd->op_params[4] & UNCP_NORM_FLAG_NO_WEIGHT) != 0U;
            bool no_b = (nd->op_params[4] & UNCP_NORM_FLAG_NO_BIAS) != 0U;
            bool x_dyn = (g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U;
            uint32_t rows_eff = nd->op_params[0];
            if (x_dyn) {
                uint64_t r64 = 1ULL;
                uint8_t ax;
                for (ax = 0U; ax + 1U < g->tensors[in_idx[0]].rank; ++ax) {
                    if (!gmul_u64(r64, in_eff[0][ax], &r64) || r64 > UINT32_MAX) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                        goto node_cleanup;
                    }
                }
                rows_eff = (uint32_t)r64;
            }
            uint8_t src_dt = (uint8_t)(nd->op_params[3] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[3] >> 8U) & 0xFFU);
            uint32_t next_in = 1U;
            const uint8_t *wp = NULL;
            uint64_t ws = 0ULL;
            uint8_t wdt = src_dt;
            const uint8_t *bp = NULL;
            uint64_t bs = 0ULL;
            uint8_t bdt = src_dt;
            if (!no_w && next_in < nd->num_inputs) {
                wp = in_p[next_in];
                ws = in_s[next_in];
                wdt = g->tensors[in_idx[next_in]].dtype;
                next_in += 1U;
            }
            if (!no_b && next_in < nd->num_inputs) {
                bp = in_p[next_in];
                bs = in_s[next_in];
                bdt = g->tensors[in_idx[next_in]].dtype;
            }
            rc = uncp_exec_layer_norm_core(
                in_p[0], in_s[0],
                wp, ws, bp, bs,
                out_p[0], out_s[0],
                rows_eff, nd->op_params[1], nd->op_params[2],
                src_dt, dst_dt, wdt, bdt, nd->op_params[4],
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_ROPE: {
            uint8_t rflags = (uint8_t)(nd->op_params[5] & 0xFFU);
            uint8_t rdt = (uint8_t)((nd->op_params[5] >> 8U) & 0xFFU);
            uint16_t rdim = (uint16_t)((nd->op_params[5] >> 16U) & 0xFFFFU);
            bool use_exec = (rflags & UNCP_ROPE_FLAG_EXEC_SEQ_POS) != 0U;
            bool use_pids = (rflags & UNCP_ROPE_FLAG_POS_IDS) != 0U;
            bool use_scaled = (rflags & UNCP_ROPE_FLAG_SCALED) != 0U;
            struct uncp_rope_scale_params sp_snap;
            const struct uncp_rope_scale_params *sp_ptr = NULL;
            const uint8_t *ff_buf = NULL;
            uint64_t ff_bytes = 0ULL;
            uint32_t scale_in_slot = use_pids ? 2U : 1U;
            uint32_t d_r_eff = (rdim == 0U) ? nd->op_params[2] : (uint32_t)rdim;
            if ((rflags & UNCP_ROPE_FLAG_RSVD_MASK) != 0U || (use_exec && use_pids)) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                break;
            }
            if (use_scaled) {
                const struct uncp_tensor_desc *std_td;
                if (nd->num_inputs < scale_in_slot + 1U) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                    break;
                }
                std_td = &g->tensors[in_idx[scale_in_slot]];
                if (std_td->dtype != UNCP_DTYPE_UINT32 || std_td->rank != 1U
                    || std_td->dims[0] != 8U
                    || (std_td->strides[0] != 0U && std_td->strides[0] != 4U)
                    || std_td->byte_size != sizeof(sp_snap)
                    || in_s[scale_in_slot] != sizeof(sp_snap)) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                    break;
                }
                memcpy(&sp_snap, in_p[scale_in_slot], sizeof(sp_snap));
                sp_ptr = &sp_snap;
                if (sp_snap.scaling_type == UNCP_ROPE_SCALE_FREQ_FACTORS) {
                    uint32_t ff_slot = scale_in_slot + 1U;
                    const struct uncp_tensor_desc *ff_td;
                    if (nd->num_inputs != ff_slot + 1U || d_r_eff == 0U || (d_r_eff % 2U) != 0U) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                        break;
                    }
                    ff_td = &g->tensors[in_idx[ff_slot]];
                    if (ff_td->dtype != UNCP_DTYPE_FP32 || ff_td->rank != 1U
                        || ff_td->dims[0] != (d_r_eff / 2U)
                        || (ff_td->strides[0] != 0U && ff_td->strides[0] != 4U)
                        || ff_td->byte_size != (uint64_t)(d_r_eff / 2U) * 4ULL
                        || in_s[ff_slot] != (uint64_t)(d_r_eff / 2U) * 4ULL) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                        break;
                    }
                    ff_buf = in_p[ff_slot];
                    ff_bytes = in_s[ff_slot];
                } else if (nd->num_inputs != scale_in_slot + 1U) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                    break;
                }
            } else if (nd->num_inputs != scale_in_slot) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_GENERIC, UNCP_SC_INVALID_FIELD, 1U);
                break;
            }
            if (hetero) {
                uint32_t b;
                uint64_t elem_sz = 0ULL;
                uint64_t pid_elem_sz = 4ULL;
                uint8_t pid_dt = UNCP_DTYPE_INT32;
                uint32_t x_seq_dim = (g->tensors[in_idx[0]].rank == 4U) ? in_eff[0][1] : in_eff[0][0];
                uint32_t pid_seq_dim = (use_pids && nd->num_inputs >= 2U)
                                           ? ((g->tensors[in_idx[1]].rank >= 2U) ? in_eff[1][1] : in_eff[1][0])
                                           : 0U;
                uint64_t s0 = 0ULL;
                uint64_t s1 = 0ULL;
                uint64_t slice_stride64 = 0ULL;
                if (!uncp_tensor_byte_size(rdt, 1ULL, &elem_sz)
                    || !gmul_u64(x_seq_dim, nd->op_params[1], &s0)
                    || !gmul_u64(s0, nd->op_params[2], &s1)
                    || !gmul_u64(s1, elem_sz, &slice_stride64)) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                    break;
                }
                if (use_pids && nd->num_inputs >= 2U) {
                    pid_dt = g->tensors[in_idx[1]].dtype;
                    if (!uncp_tensor_byte_size(pid_dt, 1ULL, &pid_elem_sz)) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                        break;
                    }
                }
                for (b = 0U; b < args.batch_size; ++b) {
                    const uint8_t *pb = NULL;
                    uint64_t ps = 0ULL;
                    uint64_t b_off64 = 0ULL;
                    uint32_t p_off = use_exec ? seq_descs[b].seq_pos : nd->op_params[4];
                    if (!gmul_u64(b, slice_stride64, &b_off64)
                        || !gbounds_u64(b_off64, slice_stride64, in_s[0])
                        || !gbounds_u64(b_off64, slice_stride64, out_s[0])) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                        break;
                    }
                    if (use_pids && nd->num_inputs >= 2U) {
                        uint64_t p_row_stride = 0ULL;
                        uint64_t poff64 = 0ULL;
                        uint64_t plen64 = 0ULL;
                        if (!gmul_u64(pid_seq_dim, pid_elem_sz, &p_row_stride)
                            || !gmul_u64(b, p_row_stride, &poff64)
                            || !gmul_u64(seq_descs[b].q_len, pid_elem_sz, &plen64)
                            || !gbounds_u64(poff64, plen64, in_s[1])) {
                            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_BOUNDS_VIOLATION, 1U);
                            break;
                        }
                        pb = in_p[1] + poff64;
                        ps = plen64;
                    }
                    rc = uncp_exec_rope_core(
                        in_p[0] + b_off64, slice_stride64,
                        pb, ps, pid_dt,
                        out_p[0] + b_off64, slice_stride64,
                        1U, seq_descs[b].q_len, nd->op_params[1], nd->op_params[2],
                        nd->op_params[3], p_off, rdim, rdt,
                        (uint8_t)(rflags & ~UNCP_ROPE_FLAG_EXEC_SEQ_POS),
                        sp_ptr, ff_buf, ff_bytes,
                        out_sct, out_sc, out_dnr
                    );
                    if (rc != 0) {
                        break;
                    }
                }
            } else {
                uint32_t p_off = use_exec ? args.seq_pos : nd->op_params[4];
                rc = uncp_exec_rope_core(
                    in_p[0], in_s[0],
                    (use_pids && nd->num_inputs >= 2U) ? in_p[1] : NULL,
                    (use_pids && nd->num_inputs >= 2U) ? in_s[1] : 0ULL,
                    (use_pids && nd->num_inputs >= 2U) ? g->tensors[in_idx[1]].dtype : UNCP_DTYPE_INT32,
                    out_p[0], out_s[0],
                    args.batch_size, args.seq_len, nd->op_params[1], nd->op_params[2],
                    nd->op_params[3], p_off, rdim, rdt,
                    (uint8_t)(rflags & ~UNCP_ROPE_FLAG_EXEC_SEQ_POS),
                    sp_ptr, ff_buf, ff_bytes,
                    out_sct, out_sc, out_dnr
                );
            }
            break;
        }
        case UNCP_OP_SDPA: {
            if (nd->num_inputs < 3U) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                break;
            }
            bool paged = (nd->op_params[5] & UNCP_SDPA_FLAG_PAGED_KV) != 0U;
            bool has_m = (nd->op_params[5] & UNCP_SDPA_FLAG_HAS_MASK) != 0U;
            if (paged) {
                rc = exec_sdpa_paged_node(
                    nd,
                    &g->tensors[in_idx[0]], in_p[0], in_s[0],
                    &g->tensors[in_idx[1]], in_p[1], in_s[1],
                    &g->tensors[in_idx[2]], in_p[2], in_s[2],
                    (has_m && nd->num_inputs >= 4U) ? &g->tensors[in_idx[3]] : NULL,
                    (has_m && nd->num_inputs >= 4U) ? in_p[3] : NULL,
                    (has_m && nd->num_inputs >= 4U) ? in_s[3] : 0ULL,
                    &g->tensors[out_idx[0]], out_p[0], out_s[0],
                    &args, seq_descs, kv_table_snap, args.kv_page_table_bytes,
                    g->ctx_id, lookup, opaque, out_sct, out_sc, out_dnr
                );
            } else {
                uint32_t qk_d = nd->op_params[2] & 0xFFFFU;
                uint32_t v_d = (nd->op_params[2] >> 16U) & 0xFFFFU;
                uint32_t k_rank = g->tensors[in_idx[1]].rank;
                uint32_t k_seq_ax = (k_rank == 4U) ? 1U : 0U;
                uint32_t kv_len_eff = ((g->tensors[in_idx[1]].flags & UNCP_TENSOR_FLAG_DYN_DIM(k_seq_ax)) != 0U)
                                          ? in_eff[1][k_seq_ax]
                                          : nd->op_params[4];
                uint32_t m_dims[4] = {1U, 1U, args.seq_len, kv_len_eff};
                uint8_t m_dt = g->tensors[in_idx[0]].dtype;
                if (has_m && nd->num_inputs >= 4U) {
                    uint8_t mr = g->tensors[in_idx[3]].rank;
                    uint8_t md;
                    m_dims[0] = 1U;
                    m_dims[1] = 1U;
                    m_dims[2] = 1U;
                    m_dims[3] = 1U;
                    for (md = 0U; md < mr; ++md) {
                        m_dims[4U - mr + md] = in_eff[3][md];
                    }
                    m_dt = g->tensors[in_idx[3]].dtype;
                }
                rc = uncp_exec_sdpa_core(
                    in_p[0], in_s[0],
                    in_p[1], in_s[1],
                    in_p[2], in_s[2],
                    (has_m && nd->num_inputs >= 4U) ? in_p[3] : NULL,
                    (has_m && nd->num_inputs >= 4U) ? in_s[3] : 0ULL,
                    (has_m && nd->num_inputs >= 4U) ? m_dims : NULL,
                    m_dt,
                    out_p[0], out_s[0],
                    args.batch_size, args.seq_len, kv_len_eff,
                    nd->op_params[0], nd->op_params[1], qk_d, v_d,
                    nd->op_params[3], args.seq_pos,
                    g->tensors[in_idx[0]].dtype, g->tensors[in_idx[1]].dtype,
                    g->tensors[in_idx[2]].dtype, g->tensors[out_idx[0]].dtype,
                    nd->op_params[5], out_sct, out_sc, out_dnr
                );
            }
            break;
        }
        case UNCP_OP_ACT: {
            uint8_t src_dt = (uint8_t)(nd->op_params[2] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[2] >> 8U) & 0xFFU);
            uint32_t elem_eff = nd->op_params[0];
            if ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) {
                uint64_t e64 = 1ULL;
                if (!prod_dims_u64(out_eff[0], g->tensors[out_idx[0]].rank, &e64) || e64 > UINT32_MAX) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                    break;
                }
                elem_eff = (uint32_t)e64;
            }
            rc = uncp_exec_act_core(
                in_p[0], in_s[0],
                nd->num_inputs >= 2U ? in_p[1] : NULL,
                nd->num_inputs >= 2U ? in_s[1] : 0ULL,
                out_p[0], out_s[0],
                elem_eff, nd->op_params[1], src_dt, dst_dt,
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_SOFTMAX: {
            uint8_t src_dt = (uint8_t)(nd->op_params[2] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[2] >> 8U) & 0xFFU);
            uint32_t rows_eff = nd->op_params[0];
            uint32_t cols_eff = nd->op_params[1];
            if ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) {
                uint64_t r64 = 1ULL;
                uint8_t ax;
                for (ax = 0U; ax + 1U < g->tensors[in_idx[0]].rank; ++ax) {
                    if (!gmul_u64(r64, in_eff[0][ax], &r64) || r64 > UINT32_MAX) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                        goto node_cleanup;
                    }
                }
                rows_eff = (uint32_t)r64;
                cols_eff = in_eff[0][g->tensors[in_idx[0]].rank - 1U];
            }
            rc = uncp_exec_softmax_core(
                in_p[0], in_s[0],
                out_p[0], out_s[0],
                rows_eff, cols_eff, src_dt, dst_dt, nd->op_params[3],
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_EMBED_LOOKUP: {
            uint8_t tbl_dt = (uint8_t)(nd->op_params[3] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[3] >> 8U) & 0xFFU);
            uint32_t toks = ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) ? dyn_m : nd->op_params[0];
            rc = uncp_exec_embed_lookup_core(
                in_p[0], in_s[0],
                in_p[1], in_s[1],
                out_p[0], out_s[0],
                toks, nd->op_params[1], nd->op_params[2],
                g->tensors[in_idx[0]].dtype, tbl_dt, dst_dt,
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_ELEMWISE: {
            uint8_t src_dt = (uint8_t)(nd->op_params[2] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[2] >> 8U) & 0xFFU);
            uint32_t elem_eff = nd->op_params[0];
            if ((g->tensors[out_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U
                || (g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) {
                uint64_t e64 = 1ULL;
                if (!prod_dims_u64(out_eff[0], g->tensors[out_idx[0]].rank, &e64) || e64 > UINT32_MAX) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                    break;
                }
                elem_eff = (uint32_t)e64;
            }
            rc = uncp_exec_elemwise_core(
                in_p[0], in_s[0],
                nd->num_inputs >= 2U ? in_p[1] : NULL,
                nd->num_inputs >= 2U ? in_s[1] : 0ULL,
                out_p[0], out_s[0],
                elem_eff, nd->op_params[1], src_dt, dst_dt, nd->op_params[3],
                out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_MOE_ROUTE: {
            if (nd->num_outputs < 2U) {
                rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                break;
            }
            bool has_bias = (nd->op_params[3] & UNCP_MOE_FLAG_HAS_BIAS) != 0U;
            uint32_t top_k = nd->op_params[2] & 0xFFFFU;
            uint32_t n_grp = (nd->op_params[2] >> 16U) & 0xFFU;
            uint32_t tk_grp = (nd->op_params[2] >> 24U) & 0xFFU;
            uint32_t toks = ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) ? dyn_m : nd->op_params[0];
            rc = uncp_exec_moe_route_core(
                in_p[0], in_s[0],
                (has_bias && nd->num_inputs >= 2U) ? in_p[1] : NULL,
                (has_bias && nd->num_inputs >= 2U) ? in_s[1] : 0ULL,
                (has_bias && nd->num_inputs >= 2U) ? g->tensors[in_idx[1]].dtype : UNCP_DTYPE_FP32,
                out_p[0], out_s[0],
                out_p[1], out_s[1],
                toks, nd->op_params[1], top_k, n_grp, tk_grp,
                nd->op_params[3], nd->op_params[4], nd->op_params[5],
                g->tensors[in_idx[0]].dtype, out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_QUANT_CAST: {
            uint32_t elem_eff = nd->op_params[0];
            if ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) {
                uint64_t e64 = 1ULL;
                if (!prod_dims_u64(out_eff[0], g->tensors[out_idx[0]].rank, &e64) || e64 > UINT32_MAX) {
                    rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                    break;
                }
                elem_eff = (uint32_t)e64;
            }
            rc = uncp_exec_quant_cast_core(
                in_p[0], in_s[0],
                out_p[0], out_s[0],
                elem_eff, (uint8_t)nd->op_params[1], (uint8_t)nd->op_params[2],
                nd->op_params[3], nd->op_params[4], out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_MOE_GROUPED_GEMM: {
            uint32_t p3 = nd->op_params[3];
            uint32_t num_e = (nd->op_params[4] >> 16U) & 0xFFFFU;
            uint32_t tk = nd->op_params[4] & 0xFFFFU;
            bool fixed_b = (nd->op_params[5] & UNCP_GGEMM_FLAG_FIXED_BATCH) != 0U;
            uint32_t m_eff = nd->op_params[0];
            if ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) {
                m_eff = fixed_b ? in_eff[0][1] : dyn_m;
            }
            rc = uncp_exec_moe_grouped_gemm_core(
                in_p[0], in_s[0],
                in_p[1], in_s[1],
                nd->num_inputs >= 3U ? in_p[2] : NULL,
                nd->num_inputs >= 3U ? in_s[2] : 0ULL,
                out_p[0], out_s[0],
                m_eff, nd->op_params[1], nd->op_params[2],
                num_e, tk,
                (uint8_t)(p3 & 0xFFU), (uint8_t)((p3 >> 8U) & 0xFFU),
                (uint8_t)((p3 >> 16U) & 0xFFU), (uint8_t)((p3 >> 24U) & 0xFFU),
                nd->op_params[5], out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_MOE_COMBINE: {
            bool add_sh = (nd->op_params[4] & UNCP_MOE_COMBINE_FLAG_ADD_SHARED) != 0U;
            uint8_t src_dt = (uint8_t)(nd->op_params[3] & 0xFFU);
            uint8_t dst_dt = (uint8_t)((nd->op_params[3] >> 8U) & 0xFFU);
            uint32_t toks = ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U) ? dyn_m : nd->op_params[0];
            rc = uncp_exec_moe_combine_core(
                in_p[0], in_s[0],
                in_p[1], in_s[1],
                (add_sh && nd->num_inputs >= 3U) ? in_p[2] : NULL,
                (add_sh && nd->num_inputs >= 3U) ? in_s[2] : 0ULL,
                out_p[0], out_s[0],
                toks, nd->op_params[1], nd->op_params[2],
                src_dt, dst_dt, nd->op_params[4], out_sct, out_sc, out_dnr
            );
            break;
        }
        case UNCP_OP_TENSOR_CONCAT: {
            uint8_t dt = (uint8_t)((nd->op_params[4] >> 8U) & 0xFFU);
            uint8_t c_axis = (uint8_t)(nd->op_params[4] & 0xFFU);
            uint32_t outer_eff = nd->op_params[0];
            uint32_t a_ax_eff = nd->op_params[1];
            uint32_t b_ax_eff = nd->op_params[2];
            uint32_t inner_eff = nd->op_params[3];
            bool any_dyn = ((g->tensors[in_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U)
                           || (nd->num_inputs >= 2U && (g->tensors[in_idx[1]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U)
                           || ((g->tensors[out_idx[0]].flags & UNCP_TENSOR_FLAG_DYN_DIM_MASK) != 0U);
            if (any_dyn && c_axis < g->tensors[out_idx[0]].rank) {
                uint64_t o64 = 1ULL;
                uint64_t i64 = 1ULL;
                uint8_t ax;
                for (ax = 0U; ax < c_axis; ++ax) {
                    if (!gmul_u64(o64, out_eff[0][ax], &o64) || o64 > UINT32_MAX) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                        goto node_cleanup;
                    }
                }
                for (ax = (uint8_t)(c_axis + 1U); ax < g->tensors[out_idx[0]].rank; ++ax) {
                    if (!gmul_u64(i64, out_eff[0][ax], &i64) || i64 > UINT32_MAX) {
                        rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_GRAPH_INVALID, 1U);
                        goto node_cleanup;
                    }
                }
                outer_eff = (uint32_t)o64;
                a_ax_eff = in_eff[0][c_axis];
                b_ax_eff = nd->num_inputs >= 2U ? in_eff[1][c_axis] : b_ax_eff;
                inner_eff = (uint32_t)i64;
            }
            rc = uncp_exec_tensor_concat_core(
                in_p[0], in_s[0],
                in_p[1], in_s[1],
                out_p[0], out_s[0],
                outer_eff, a_ax_eff, b_ax_eff, inner_eff,
                dt, nd->op_params[5], out_sct, out_sc, out_dnr
            );
            break;
        }
        default:
            rc = set_gerr(out_sct, out_sc, out_dnr, UNCP_SCT_CMD_SPEC, UNCP_SC_UNSUPPORTED_OP, 1U);
            break;
        }

        if (rc == 0) {
            for (o = 0U; o < nd->num_outputs; ++o) {
                if (out_tmp[o] != NULL) {
                    rc = scatter_strided_tensor(
                        out_tmp[o], t_ptrs[out_idx[o]], t_sizes[out_idx[o]],
                        &g->tensors[out_idx[o]], out_eff[o], out_sct, out_sc, out_dnr
                    );
                    if (rc != 0) {
                        break;
                    }
                }
            }
        }

node_cleanup:
        for (k = 0U; k < 4U; ++k) {
            free(in_tmp[k]);
        }
        for (o = 0U; o < 2U; ++o) {
            free(out_tmp[o]);
        }
        if (rc != 0) {
            break;
        }
    }

cleanup:
    free(kv_table_snap);
    free(seq_descs);
    free(bindings);
    free(t_ptrs);
    free(t_sizes);
    return rc;
}
