/**
 * @file ggml-uncp.cpp
 * @brief Capability-driven GGML dynamic backend plugin targeting UNCP v0.3 via libuncp.
 */

#include "ggml-uncp.h"

#include "ggml-backend-impl.h"

#ifdef __cplusplus
extern "C" {
#define _Static_assert static_assert
#endif
#include "libuncp.h"
#ifdef __cplusplus
#undef _Static_assert
}
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <atomic>
#include <sys/mman.h>
#include <vector>

namespace {

constexpr size_t UNCP_BUF_ALIGN = 16U;
constexpr uint32_t UNCP_DEFAULT_IO_DEPTH = 64U;

/** @brief Pack four 8-bit dtype IDs into one 32-bit op_params word. */
static inline uint32_t pack_4dt(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint32_t)a | ((uint32_t)b << 8U) | ((uint32_t)c << 16U) | ((uint32_t)d << 24U);
}

/** @brief Align size up to alignment (power of two). */
static inline size_t align_up(size_t val, size_t align) {
    return (val + align - 1U) & ~(align - 1U);
}

/** @brief Reinterpret float as uint32_t bit pattern. */
static inline uint32_t f32_bits(float v) {
    uint32_t u = 0U;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

/** @brief Map GGML type to UNCP v0.3 dtype ID, returning false when unsupported. */
static bool ggml_to_uncp_dtype(ggml_type t, uint8_t * out) {
    switch (t) {
        case GGML_TYPE_F32:  *out = UNCP_DTYPE_FP32;      return true;
        case GGML_TYPE_F16:  *out = UNCP_DTYPE_FP16;      return true;
        case GGML_TYPE_BF16: *out = UNCP_DTYPE_BF16;      return true;
        case GGML_TYPE_Q8_0: *out = UNCP_DTYPE_GGUF_Q8_0; return true;
        case GGML_TYPE_Q4_K: *out = UNCP_DTYPE_GGUF_Q4_K; return true;
        case GGML_TYPE_Q5_K: *out = UNCP_DTYPE_GGUF_Q5_K; return true;
        case GGML_TYPE_Q6_K: *out = UNCP_DTYPE_GGUF_Q6_K; return true;
        case GGML_TYPE_I8:   *out = UNCP_DTYPE_INT8;      return true;
        case GGML_TYPE_I32:  *out = UNCP_DTYPE_INT32;     return true;
        default:             return false;
    }
}

/** @brief Return true when GGML type is a scalar float supported by UNCP v0.3. */
static bool is_uncp_scalar_float(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

/** @brief Return element count per block for supported UNCP quantized weight types. */
static size_t uncp_block_elems(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: return 32U;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K: return 256U;
        default:             return 1U;
    }
}

/** @brief Return true when a GGML op is a zero-command tensor alias emitting no UNCP SQEs or copies. */
static bool is_meta_op(enum ggml_op op) {
    return op == GGML_OP_NONE
        || op == GGML_OP_VIEW
        || op == GGML_OP_RESHAPE
        || op == GGML_OP_PERMUTE
        || op == GGML_OP_TRANSPOSE;
}

/** @brief Return true when all elements of t lie contiguously in memory. */
static bool tensor_is_flat_contig(const ggml_tensor * t) {
    return t != nullptr && ggml_is_contiguous(t);
}

/** @brief Return true when innermost dimension (ne[0]) is contiguous. */
static bool tensor_is_inner_contig(const ggml_tensor * t) {
    return t != nullptr && t->nb[0] == ggml_type_size(t->type);
}

/** @brief Parsed GGML_OP_ROPE configuration mapped to UNCP v0.3 semantics. */
struct rope_plan {
    bool valid = false;
    bool neox = false;
    bool scaled = false;
    bool use_freq_factors_buf = false;
    uint32_t n_dims = 0U;
    float freq_base = 10000.0f;
    float freq_scale = 1.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int32_t n_ctx_orig = 0;
    bool truncate = true;
    struct uncp_rope_scale_params scale_params;
};

/** @brief Atomic device-wide telemetry counters safe across concurrent backend streams. */
struct ggml_uncp_atomic_stats {
    std::atomic<uint64_t> total_compute_nodes{0U};
    std::atomic<uint64_t> total_meta_nodes{0U};
    std::atomic<uint64_t> h2d_bytes{0U};
    std::atomic<uint64_t> d2h_bytes{0U};
    std::atomic<uint64_t> d2d_bytes{0U};
    std::atomic<uint64_t> graph_compiles{0U};
    std::atomic<uint64_t> graph_execs{0U};
    std::atomic<uint64_t> rejected_ops{0U};
    std::atomic<uint64_t> rejected_rope_mrope{0U};
    std::atomic<uint64_t> rejected_rope_vision{0U};
    std::atomic<uint64_t> rejected_rope_partial_ext{0U};
    std::atomic<uint64_t> rejected_rope_n_offs{0U};
    std::atomic<uint64_t> op_counts[GGML_OP_COUNT];

    void reset() {
        total_compute_nodes.store(0U, std::memory_order_relaxed);
        total_meta_nodes.store(0U, std::memory_order_relaxed);
        h2d_bytes.store(0U, std::memory_order_relaxed);
        d2h_bytes.store(0U, std::memory_order_relaxed);
        d2d_bytes.store(0U, std::memory_order_relaxed);
        graph_compiles.store(0U, std::memory_order_relaxed);
        graph_execs.store(0U, std::memory_order_relaxed);
        rejected_ops.store(0U, std::memory_order_relaxed);
        rejected_rope_mrope.store(0U, std::memory_order_relaxed);
        rejected_rope_vision.store(0U, std::memory_order_relaxed);
        rejected_rope_partial_ext.store(0U, std::memory_order_relaxed);
        rejected_rope_n_offs.store(0U, std::memory_order_relaxed);
        for (int i = 0; i < GGML_OP_COUNT; ++i) {
            op_counts[i].store(0U, std::memory_order_relaxed);
        }
    }
};

/** @brief Shared UNCP device state owned by the GGML device handle. */
struct ggml_uncp_device_ctx {
    struct uncp_device * dev = nullptr;
    uint32_t ctx_id = 0U;
    struct uncp_identify identify;
    struct uncp_op_cap_desc caps[64];
    bool caps_valid[64];
    char name[32];
    char description[128];
    struct ggml_uncp_atomic_stats stats;
};

/** @brief Device-resident UNCP buffer paired with a PROT_NONE host address reservation. */
struct ggml_uncp_buffer_ctx {
    ggml_uncp_device_ctx * dev_ctx = nullptr;
    uint64_t handle = 0ULL;
    size_t size = 0U;
    size_t alloc_size = 0U;
    void * vbase = nullptr;
};

/** @brief Stream/backend handle bound to a UNCP device context. */
struct ggml_uncp_backend_ctx {
    ggml_uncp_device_ctx * dev_ctx = nullptr;
    struct ggml_uncp_stats stats;
};

static ggml_backend_reg g_uncp_reg;
static ggml_backend_device g_uncp_dev;
static ggml_backend_buffer_type g_uncp_buft;
static ggml_uncp_device_ctx g_uncp_dev_ctx;
static std::mutex g_uncp_init_mutex;
static std::atomic<bool> g_uncp_initialized{false};

/** @brief Check whether UNCP device advertises support for opcode and optional dtype tuple. */
static bool dev_supports_uncp_op(
    const ggml_uncp_device_ctx * dc,
    uint8_t opcode,
    bool check_dtypes,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt
) {
    if (dc == nullptr || opcode >= 64U || !dc->caps_valid[opcode] || dc->caps[opcode].supported == 0U) {
        return false;
    }
    if (!check_dtypes) {
        return true;
    }
    if ((dc->caps[opcode].src_dtype_mask & (1ULL << src_dt)) == 0ULL) {
        return false;
    }
    if ((dc->caps[opcode].dst_dtype_mask & (1ULL << dst_dt)) == 0ULL) {
        return false;
    }
    if ((dc->caps[opcode].wt_dtype_mask & (1ULL << wt_dt)) == 0ULL) {
        return false;
    }
    if ((dc->caps[opcode].accum_dtype_mask & (1ULL << acc_dt)) == 0ULL) {
        return false;
    }
    if (opcode == UNCP_OP_RMS_NORM && wt_dt != UNCP_DTYPE_FP32 && wt_dt != src_dt) {
        return false;
    }
    if (opcode == UNCP_OP_QUANT_CAST && src_dt != dst_dt) {
        if ((dst_dt == UNCP_DTYPE_GGUF_Q4_K || dst_dt == UNCP_DTYPE_GGUF_Q5_K || dst_dt == UNCP_DTYPE_GGUF_Q6_K)) {
            return false;
        }
    }
    return true;
}

/** @brief Resolve a GGML tensor's UNCP device handle and byte offset. */
static bool resolve_tensor(
    const ggml_tensor * t,
    uint64_t * out_handle,
    uint64_t * out_offset
) {
    if (t == nullptr || t->buffer == nullptr || t->buffer->context == nullptr || t->data == nullptr) {
        return false;
    }
    const auto * bc = static_cast<const ggml_uncp_buffer_ctx *>(t->buffer->context);
    if (bc->vbase == nullptr || bc->handle == 0ULL) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(bc->vbase);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(t->data);
    if (addr < base || (addr - base) > bc->alloc_size) {
        return false;
    }
    *out_handle = bc->handle;
    *out_offset = static_cast<uint64_t>(addr - base);
    return true;
}

/** @brief Allocate a temporary device-resident scratch buffer. */
static bool alloc_scratch(ggml_uncp_device_ctx * dc, uint64_t bytes, uint64_t * out_handle) {
    const uint64_t req = align_up(std::max<uint64_t>(bytes, 16ULL), 16U);
    return uncp_mem_alloc(dc->dev, dc->ctx_id, req, out_handle) == 0;
}

/** @brief Free a temporary device-resident scratch buffer. */
static void free_scratch(ggml_uncp_device_ctx * dc, uint64_t handle) {
    if (handle != 0ULL) {
        (void)uncp_mem_free(dc->dev, dc->ctx_id, handle);
    }
}

/** @brief Populate a contiguous row-major uncp_tensor_desc. */
static uncp_tensor_desc make_tensor_desc(
    uint32_t id,
    uint8_t dtype,
    uint8_t rank,
    uint8_t role,
    uint64_t handle,
    uint64_t offset,
    uint64_t byte_size,
    const uint32_t dims[4]
) {
    uncp_tensor_desc td;
    std::memset(&td, 0, sizeof(td));
    td.tensor_id = id;
    td.dtype = dtype;
    td.rank = rank;
    td.role = role;
    td.buf_handle = handle;
    td.byte_offset = offset;
    td.byte_size = byte_size;
    for (uint8_t i = 0U; i < rank && i < 4U; ++i) {
        td.dims[i] = dims[i];
    }
    if (rank > 0U) {
        uint64_t blk_elems = 1ULL;
        uint64_t blk_bytes = 0ULL;
        switch (dtype) {
            case UNCP_DTYPE_FP32:
            case UNCP_DTYPE_INT32:
            case UNCP_DTYPE_UINT32:  blk_elems = 1ULL;   blk_bytes = 4ULL;   break;
            case UNCP_DTYPE_FP16:
            case UNCP_DTYPE_BF16:    blk_elems = 1ULL;   blk_bytes = 2ULL;   break;
            case UNCP_DTYPE_INT8:    blk_elems = 1ULL;   blk_bytes = 1ULL;   break;
            case UNCP_DTYPE_GGUF_Q8_0: blk_elems = 32ULL;  blk_bytes = 34ULL;  break;
            case UNCP_DTYPE_GGUF_Q4_K: blk_elems = 256ULL; blk_bytes = 144ULL; break;
            case UNCP_DTYPE_GGUF_Q5_K: blk_elems = 256ULL; blk_bytes = 176ULL; break;
            case UNCP_DTYPE_GGUF_Q6_K: blk_elems = 256ULL; blk_bytes = 210ULL; break;
            default:                 blk_elems = 1ULL;   blk_bytes = 0ULL;   break;
        }
        if (blk_bytes > 0ULL) {
            uint64_t stride = blk_bytes;
            td.strides[rank - 1U] = static_cast<uint32_t>(stride);
            stride *= (static_cast<uint64_t>(dims[rank - 1U]) / blk_elems);
            for (int i = static_cast<int>(rank) - 2; i >= 0; --i) {
                td.strides[i] = static_cast<uint32_t>(stride);
                stride *= static_cast<uint64_t>(dims[i]);
            }
        }
    }
    return td;
}

/** @brief Compile, execute, and destroy a single-node UNCP v0.3 execution graph. */
static bool exec_single_node_graph(
    ggml_uncp_backend_ctx * bc,
    const std::vector<uncp_tensor_desc> & tensors,
    const uncp_graph_node & node,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t seq_pos
) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const size_t total = sizeof(uncp_graph_hdr) + tensors.size() * sizeof(uncp_tensor_desc) + sizeof(uncp_graph_node);
    std::vector<uint8_t> dag(total, 0U);
    uncp_graph_hdr hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = UNCP_GRAPH_MAGIC;
    hdr.version = 0x0002U;
    hdr.num_tensors = static_cast<uint32_t>(tensors.size());
    hdr.num_nodes = 1U;
    hdr.total_bytes = static_cast<uint32_t>(total);

    std::memcpy(dag.data(), &hdr, sizeof(hdr));
    std::memcpy(dag.data() + sizeof(hdr), tensors.data(), tensors.size() * sizeof(uncp_tensor_desc));
    std::memcpy(dag.data() + sizeof(hdr) + tensors.size() * sizeof(uncp_tensor_desc), &node, sizeof(node));

    uint64_t gh = 0ULL;
    uncp_cmd_result res;
    std::memset(&res, 0, sizeof(res));
    if (uncp_graph_compile(dc->dev, dc->ctx_id, dag.data(), dag.size(), &gh, &res) != 0) {
        return false;
    }
    bc->stats.graph_compiles += 1U;
    dc->stats.graph_compiles += 1U;

    uncp_graph_exec_args_hdr args;
    std::memset(&args, 0, sizeof(args));
    args.seq_pos = seq_pos;
    args.batch_size = batch_size > 0U ? batch_size : 1U;
    args.seq_len = seq_len > 0U ? seq_len : 1U;
    const int rc = uncp_graph_exec(dc->dev, dc->ctx_id, gh, &args, sizeof(args), &res);
    (void)uncp_graph_destroy(dc->dev, dc->ctx_id, gh, &res);
    if (rc != 0) {
        return false;
    }
    bc->stats.graph_execs += 1U;
    dc->stats.graph_execs += 1U;
    return true;
}

/** @brief Compute YaRN correction dimension matching pinned llama.cpp ggml_rope_yarn_corr_dims. */
static float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return static_cast<float>(n_dims) * std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * 3.14159265358979323846f))
           / (2.0f * std::log(base));
}

/** @brief Parse and validate GGML_OP_ROPE mapping per Stage 2C plan Section 4.1. */
static bool plan_rope_op(
    const ggml_uncp_device_ctx * dc,
    const ggml_tensor * op,
    rope_plan * out,
    bool count_reject
) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * src2 = op->src[2];
    uint8_t dt = 0U;

    if (src0 == nullptr || src1 == nullptr || !is_uncp_scalar_float(src0->type) || !is_uncp_scalar_float(op->type)
        || src0->type != op->type || src1->type != GGML_TYPE_I32
        || (src2 != nullptr && src2->type != GGML_TYPE_F32)
        || !ggml_to_uncp_dtype(src0->type, &dt)
        || !dev_supports_uncp_op(dc, UNCP_OP_ROPE, true, dt, dt, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32)) {
        return false;
    }

    const int32_t n_dims = op->op_params[1];
    const int32_t mode = op->op_params[2];
    const bool truncate = (op->op_params[3] == 0);
    const int32_t n_ctx_orig = op->op_params[4];
    float freq_base = 0.0f;
    float freq_scale = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast = 0.0f;
    float beta_slow = 0.0f;
    std::memcpy(&freq_base, op->op_params + 5, sizeof(float));
    std::memcpy(&freq_scale, op->op_params + 6, sizeof(float));
    std::memcpy(&ext_factor, op->op_params + 7, sizeof(float));
    std::memcpy(&attn_factor, op->op_params + 8, sizeof(float));
    std::memcpy(&beta_fast, op->op_params + 9, sizeof(float));
    std::memcpy(&beta_slow, op->op_params + 10, sizeof(float));
    const int32_t n_offs = op->op_params[15];

    if (mode == GGML_ROPE_TYPE_VISION) {
        if (count_reject) {
            const_cast<ggml_uncp_device_ctx *>(dc)->stats.rejected_rope_vision += 1U;
            std::fprintf(stderr, "ggml-uncp: rejecting GGML_OP_ROPE mode VISION (out of UNCP_LLM_V1 scope)\n");
        }
        return false;
    }
    if ((mode & GGML_ROPE_TYPE_MROPE) != 0) {
        if (count_reject) {
            const_cast<ggml_uncp_device_ctx *>(dc)->stats.rejected_rope_mrope += 1U;
            std::fprintf(stderr, "ggml-uncp: rejecting GGML_OP_ROPE mode MROPE/IMROPE (out of UNCP_LLM_V1 scope)\n");
        }
        return false;
    }
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }
    if (n_offs != 0) {
        if (count_reject) {
            const_cast<ggml_uncp_device_ctx *>(dc)->stats.rejected_rope_n_offs += 1U;
            std::fprintf(stderr, "ggml-uncp: rejecting GGML_OP_ROPE with n_offs=%d\n", n_offs);
        }
        return false;
    }
    if (n_dims <= 0 || (n_dims % 2) != 0 || n_dims > src0->ne[0] || !std::isfinite(freq_base) || freq_base <= 0.0f
        || !std::isfinite(freq_scale) || freq_scale <= 0.0f || !std::isfinite(ext_factor) || ext_factor < 0.0f
        || !std::isfinite(attn_factor) || attn_factor <= 0.0f) {
        return false;
    }
    if (src2 != nullptr && src2->ne[0] < (n_dims / 2)) {
        return false;
    }
    if (!tensor_is_inner_contig(src0) || !tensor_is_inner_contig(op) || !tensor_is_flat_contig(src1)) {
        return false;
    }

    *out = rope_plan{};
    out->neox = (mode == GGML_ROPE_TYPE_NEOX);
    out->n_dims = static_cast<uint32_t>(n_dims);
    out->freq_base = freq_base;
    out->freq_scale = freq_scale;
    out->ext_factor = ext_factor;
    out->attn_factor = attn_factor;
    out->beta_fast = beta_fast;
    out->beta_slow = beta_slow;
    out->n_ctx_orig = n_ctx_orig;
    out->truncate = truncate;

    const uint64_t ff = dc->caps[UNCP_OP_ROPE].op_feature_flags;
    if (out->neox && (ff & UNCP_ROPE_CAP_NEOX) == 0ULL) {
        return false;
    }
    if ((ff & UNCP_ROPE_CAP_POS_IDS) == 0ULL) {
        return false;
    }

    if (ext_factor > 0.0f && ext_factor != 1.0f && src2 == nullptr) {
        if (count_reject) {
            const_cast<ggml_uncp_device_ctx *>(dc)->stats.rejected_rope_partial_ext += 1U;
            std::fprintf(stderr, "ggml-uncp: rejecting GGML_OP_ROPE partial ext_factor=%.6f\n", ext_factor);
        }
        return false;
    }

    if (src2 != nullptr || (ext_factor == 1.0f && !truncate)) {
        if ((ff & UNCP_ROPE_CAP_SCALE_FREQ_FACTORS) == 0ULL) {
            return false;
        }
        if (ext_factor != 0.0f && (freq_base <= 1.0f || n_ctx_orig <= 0 || !std::isfinite(beta_fast) || !std::isfinite(beta_slow))) {
            return false;
        }
        const float eff_attn = attn_factor * (ext_factor != 0.0f ? (1.0f + 0.1f * std::log(1.0f / freq_scale)) : 1.0f);
        uncp_rope_scale_init_freq_factors(&out->scale_params, eff_attn);
        out->scaled = true;
        out->use_freq_factors_buf = true;
        out->valid = true;
        return true;
    }

    if (ext_factor == 0.0f && freq_scale == 1.0f && attn_factor == 1.0f) {
        out->scaled = false;
        out->valid = true;
        return true;
    }
    if (ext_factor == 0.0f && freq_scale == 1.0f && attn_factor != 1.0f) {
        std::memset(&out->scale_params, 0, sizeof(out->scale_params));
        out->scale_params.magic = UNCP_ROPE_SCALE_MAGIC;
        out->scale_params.scaling_type = UNCP_ROPE_SCALE_NONE;
        out->scale_params.factor = 1.0f;
        out->scale_params.attn_factor = attn_factor;
        out->scaled = true;
        out->valid = true;
        return true;
    }
    if (ext_factor == 0.0f && freq_scale != 1.0f) {
        if ((ff & UNCP_ROPE_CAP_SCALE_LINEAR) == 0ULL) {
            return false;
        }
        uncp_rope_scale_init_linear(&out->scale_params, 1.0f / freq_scale, attn_factor);
        out->scaled = true;
        out->valid = true;
        return true;
    }
    if (ext_factor == 1.0f) {
        if ((ff & UNCP_ROPE_CAP_SCALE_YARN) == 0ULL) {
            return false;
        }
        if (freq_base <= 1.0f || n_ctx_orig <= 0 || !std::isfinite(beta_slow) || !std::isfinite(beta_fast)
            || beta_slow <= 0.0f || beta_fast <= beta_slow) {
            return false;
        }
        const float eff_attn = attn_factor * (1.0f + 0.1f * std::log(1.0f / freq_scale));
        uncp_rope_scale_init_yarn(
            &out->scale_params,
            1.0f / freq_scale,
            beta_slow,
            beta_fast,
            static_cast<uint32_t>(n_ctx_orig),
            eff_attn
        );
        out->scaled = true;
        out->valid = true;
        return true;
    }
    return false;
}

/** @brief Copy an arbitrary-stride GGML tensor on UNCP device into a flat contiguous destination handle. */
static bool copy_tensor_to_contig_dev(
    ggml_uncp_backend_ctx * bc,
    const ggml_tensor * src,
    uint64_t dst_handle,
    uint64_t dst_off
) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    uint64_t src_h = 0ULL;
    uint64_t src_o = 0ULL;
    if (!resolve_tensor(src, &src_h, &src_o)) {
        return false;
    }
    const size_t tsz = ggml_type_size(src->type);
    const size_t blck = ggml_blck_size(src->type);
    if (blck > 1U && src->nb[0] != tsz) {
        return false;
    }
    if (ggml_is_contiguous(src)) {
        const uint64_t nbytes = ggml_nbytes(src);
        uncp_cmd_result res;
        if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, dst_handle, dst_off, src_h, src_o, nbytes, &res) != 0) {
            return false;
        }
        bc->stats.d2d_bytes += nbytes;
        dc->stats.d2d_bytes += nbytes;
        return true;
    }
    const size_t row_bytes = (static_cast<size_t>(src->ne[0]) / blck) * tsz;
    const bool inner_contig = (src->nb[0] == tsz);
    uint64_t cur_dst = dst_off;
    uncp_cmd_result res;
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                const uint64_t row_src = src_o
                                         + static_cast<uint64_t>(i3) * src->nb[3]
                                         + static_cast<uint64_t>(i2) * src->nb[2]
                                         + static_cast<uint64_t>(i1) * src->nb[1];
                if (inner_contig) {
                    if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, dst_handle, cur_dst, src_h, row_src, row_bytes, &res) != 0) {
                        return false;
                    }
                    bc->stats.d2d_bytes += row_bytes;
                    dc->stats.d2d_bytes += row_bytes;
                    cur_dst += row_bytes;
                } else {
                    for (int64_t i0 = 0; i0 < src->ne[0]; ++i0) {
                        const uint64_t esrc = row_src + static_cast<uint64_t>(i0) * src->nb[0];
                        if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, dst_handle, cur_dst, src_h, esrc, tsz, &res) != 0) {
                            return false;
                        }
                        bc->stats.d2d_bytes += tsz;
                        dc->stats.d2d_bytes += tsz;
                        cur_dst += tsz;
                    }
                }
            }
        }
    }
    return true;
}

/** @brief Scatter a flat contiguous source handle into an arbitrary-stride GGML destination tensor on UNCP device. */
static bool copy_contig_dev_to_tensor(
    ggml_uncp_backend_ctx * bc,
    uint64_t src_handle,
    uint64_t src_off,
    ggml_tensor * dst
) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    uint64_t dst_h = 0ULL;
    uint64_t dst_o = 0ULL;
    if (!resolve_tensor(dst, &dst_h, &dst_o)) {
        return false;
    }
    const size_t tsz = ggml_type_size(dst->type);
    const size_t blck = ggml_blck_size(dst->type);
    if (blck > 1U && dst->nb[0] != tsz) {
        return false;
    }
    if (ggml_is_contiguous(dst)) {
        const uint64_t nbytes = ggml_nbytes(dst);
        uncp_cmd_result res;
        if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, dst_h, dst_o, src_handle, src_off, nbytes, &res) != 0) {
            return false;
        }
        bc->stats.d2d_bytes += nbytes;
        dc->stats.d2d_bytes += nbytes;
        return true;
    }
    const size_t row_bytes = (static_cast<size_t>(dst->ne[0]) / blck) * tsz;
    const bool inner_contig = (dst->nb[0] == tsz);
    uint64_t cur_src = src_off;
    uncp_cmd_result res;
    for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                const uint64_t row_dst = dst_o
                                         + static_cast<uint64_t>(i3) * dst->nb[3]
                                         + static_cast<uint64_t>(i2) * dst->nb[2]
                                         + static_cast<uint64_t>(i1) * dst->nb[1];
                if (inner_contig) {
                    if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, dst_h, row_dst, src_handle, cur_src, row_bytes, &res) != 0) {
                        return false;
                    }
                    bc->stats.d2d_bytes += row_bytes;
                    dc->stats.d2d_bytes += row_bytes;
                    cur_src += row_bytes;
                } else {
                    for (int64_t i0 = 0; i0 < dst->ne[0]; ++i0) {
                        const uint64_t edst = row_dst + static_cast<uint64_t>(i0) * dst->nb[0];
                        if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, dst_h, edst, src_handle, cur_src, tsz, &res) != 0) {
                            return false;
                        }
                        bc->stats.d2d_bytes += tsz;
                        dc->stats.d2d_bytes += tsz;
                        cur_src += tsz;
                    }
                }
            }
        }
    }
    return true;
}

/** @brief Execute GGML_OP_QUANT_CAST-backed dtype cast on UNCP device. */
static bool exec_cast_dev(
    ggml_uncp_backend_ctx * bc,
    uint64_t src_h,
    uint64_t src_o,
    uint8_t src_dt,
    uint64_t src_bytes,
    uint64_t dst_h,
    uint64_t dst_o,
    uint8_t dst_dt,
    uint64_t dst_bytes,
    uint32_t elems
) {
    if (src_dt == dst_dt) {
        uncp_cmd_result res;
        if (uncp_mem_copy_d2d(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, dst_h, dst_o, src_h, src_o, src_bytes, &res) != 0) {
            return false;
        }
        bc->stats.d2d_bytes += src_bytes;
        bc->dev_ctx->stats.d2d_bytes += src_bytes;
        return true;
    }
    const uint32_t dims[4] = {elems, 0U, 0U, 0U};
    std::vector<uncp_tensor_desc> ts = {
        make_tensor_desc(1U, src_dt, 1U, UNCP_TENSOR_ROLE_INPUT, src_h, src_o, src_bytes, dims),
        make_tensor_desc(2U, dst_dt, 1U, UNCP_TENSOR_ROLE_OUTPUT, dst_h, dst_o, dst_bytes, dims),
    };
    uncp_graph_node nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.opcode = UNCP_OP_QUANT_CAST;
    nd.num_inputs = 1U;
    nd.num_outputs = 1U;
    nd.inputs[0] = 1U;
    nd.outputs[0] = 2U;
    nd.op_params[0] = elems;
    nd.op_params[1] = src_dt;
    nd.op_params[2] = dst_dt;
    nd.op_params[3] = f32_bits(1.0f);
    nd.op_params[4] = 0U;
    return exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
}

/** @brief Execute GGML_OP_MUL_MAT on UNCP device with GQA/batched broadcasting. */
static bool exec_mul_mat(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    uint8_t wt_dt = 0U;
    uint8_t src_dt = 0U;
    uint8_t dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &wt_dt) || !ggml_to_uncp_dtype(src1->type, &src_dt)
        || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }

    uint64_t h0 = 0ULL, o0 = 0ULL, h1 = 0ULL, o1 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(src1, &h1, &o1) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }

    const uint32_t k = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t n = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t m = static_cast<uint32_t>(src1->ne[1]);
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const size_t blck0 = ggml_blck_size(src0->type);
    const size_t s0_row_bytes = (static_cast<size_t>(k) / blck0) * ggml_type_size(src0->type);
    const size_t s1_row_bytes = static_cast<size_t>(k) * ggml_type_size(src1->type);
    const size_t d_row_bytes = static_cast<size_t>(n) * ggml_type_size(dst->type);
    const uint64_t s0_slice_bytes = static_cast<uint64_t>(n) * s0_row_bytes;
    const uint64_t s1_slice_bytes = static_cast<uint64_t>(m) * s1_row_bytes;
    const uint64_t d_slice_bytes = static_cast<uint64_t>(m) * d_row_bytes;

    const bool s0_slice_contig = (src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] == s0_row_bytes);
    const bool s1_slice_contig = (src1->nb[0] == ggml_type_size(src1->type) && src1->nb[1] == s1_row_bytes);
    const bool d_slice_contig = (dst->nb[0] == ggml_type_size(dst->type) && dst->nb[1] == d_row_bytes);

    uint64_t scratch_b = 0ULL;
    uint64_t scratch_a = 0ULL;
    uint64_t scratch_y = 0ULL;
    bool ok = true;

    for (int64_t i3 = 0; i3 < ne13 && ok; ++i3) {
        for (int64_t i2 = 0; i2 < ne12 && ok; ++i2) {
            const int64_t i02 = i2 / r2;
            const int64_t i03 = i3 / r3;
            uint64_t bh = h0;
            uint64_t bo = o0 + static_cast<uint64_t>(i03) * src0->nb[3] + static_cast<uint64_t>(i02) * src0->nb[2];
            uint64_t ah = h1;
            uint64_t ao = o1 + static_cast<uint64_t>(i3) * src1->nb[3] + static_cast<uint64_t>(i2) * src1->nb[2];
            uint64_t yh = hd;
            uint64_t yo = od + static_cast<uint64_t>(i3) * dst->nb[3] + static_cast<uint64_t>(i2) * dst->nb[2];

            if (!s0_slice_contig) {
                if (scratch_b == 0ULL && !alloc_scratch(dc, s0_slice_bytes, &scratch_b)) {
                    ok = false;
                    break;
                }
                uncp_cmd_result res;
                for (uint32_t r = 0U; r < n && ok; ++r) {
                    const uint64_t rsrc = bo + static_cast<uint64_t>(r) * src0->nb[1];
                    const uint64_t rdst = static_cast<uint64_t>(r) * s0_row_bytes;
                    if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, scratch_b, rdst, h0, rsrc, s0_row_bytes, &res) != 0) {
                        ok = false;
                    }
                    bc->stats.d2d_bytes += s0_row_bytes;
                    dc->stats.d2d_bytes += s0_row_bytes;
                }
                bh = scratch_b;
                bo = 0ULL;
            }
            if (!s1_slice_contig && ok) {
                if (scratch_a == 0ULL && !alloc_scratch(dc, s1_slice_bytes, &scratch_a)) {
                    ok = false;
                    break;
                }
                uncp_cmd_result res;
                for (uint32_t r = 0U; r < m && ok; ++r) {
                    const uint64_t rsrc = ao + static_cast<uint64_t>(r) * src1->nb[1];
                    const uint64_t rdst = static_cast<uint64_t>(r) * s1_row_bytes;
                    if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, scratch_a, rdst, h1, rsrc, s1_row_bytes, &res) != 0) {
                        ok = false;
                    }
                    bc->stats.d2d_bytes += s1_row_bytes;
                    dc->stats.d2d_bytes += s1_row_bytes;
                }
                ah = scratch_a;
                ao = 0ULL;
            }
            const bool alias_y = (yh == ah && yo == ao) || (yh == bh && yo == bo);
            if ((!d_slice_contig || alias_y) && ok) {
                if (scratch_y == 0ULL && !alloc_scratch(dc, d_slice_bytes, &scratch_y)) {
                    ok = false;
                    break;
                }
                yh = scratch_y;
                yo = 0ULL;
            }
            if (!ok) {
                break;
            }

            const uint32_t a_dims[4] = {m, k, 0U, 0U};
            const uint32_t b_dims[4] = {n, k, 0U, 0U};
            const uint32_t y_dims[4] = {m, n, 0U, 0U};
            std::vector<uncp_tensor_desc> ts = {
                make_tensor_desc(1U, src_dt, 2U, UNCP_TENSOR_ROLE_INPUT, ah, ao, s1_slice_bytes, a_dims),
                make_tensor_desc(2U, wt_dt, 2U, UNCP_TENSOR_ROLE_WEIGHT, bh, bo, s0_slice_bytes, b_dims),
                make_tensor_desc(3U, dst_dt, 2U, UNCP_TENSOR_ROLE_OUTPUT, yh, yo, d_slice_bytes, y_dims),
            };
            uncp_graph_node nd;
            std::memset(&nd, 0, sizeof(nd));
            nd.opcode = UNCP_OP_GEMM;
            nd.num_inputs = 2U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.inputs[1] = 2U;
            nd.outputs[0] = 3U;
            nd.op_params[0] = m;
            nd.op_params[1] = n;
            nd.op_params[2] = k;
            nd.op_params[3] = pack_4dt(src_dt, dst_dt, wt_dt, UNCP_DTYPE_FP32);
            nd.op_params[4] = f32_bits(1.0f);
            nd.op_params[5] = UNCP_GEMM_FLAG_TRANS_B;
            ok = exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);

            if (ok && (!d_slice_contig || alias_y)) {
                const uint64_t final_yo = od + static_cast<uint64_t>(i3) * dst->nb[3] + static_cast<uint64_t>(i2) * dst->nb[2];
                uncp_cmd_result res;
                for (uint32_t r = 0U; r < m && ok; ++r) {
                    const uint64_t rdst = final_yo + static_cast<uint64_t>(r) * dst->nb[1];
                    const uint64_t rsrc = static_cast<uint64_t>(r) * d_row_bytes;
                    if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, hd, rdst, scratch_y, rsrc, d_row_bytes, &res) != 0) {
                        ok = false;
                    }
                    bc->stats.d2d_bytes += d_row_bytes;
                    dc->stats.d2d_bytes += d_row_bytes;
                }
            }
        }
    }

    free_scratch(dc, scratch_b);
    free_scratch(dc, scratch_a);
    free_scratch(dc, scratch_y);
    return ok;
}

/** @brief Execute GGML_OP_RMS_NORM on UNCP device. */
static bool exec_rms_norm(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    uint8_t src_dt = 0U;
    uint8_t dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &src_dt) || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }
    const uint32_t cols = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t rows = static_cast<uint32_t>(ggml_nrows(src0));
    const uint64_t xbytes = static_cast<uint64_t>(rows) * cols * ggml_type_size(src0->type);
    const uint64_t ybytes = static_cast<uint64_t>(rows) * cols * ggml_type_size(dst->type);
    float eps = 0.0f;
    std::memcpy(&eps, dst->op_params, sizeof(float));

    uint64_t xh = 0ULL, xo = 0ULL, yh = 0ULL, yo = 0ULL;
    uint64_t sx = 0ULL, sy = 0ULL;
    if (!resolve_tensor(src0, &xh, &xo) || !resolve_tensor(dst, &yh, &yo)) {
        return false;
    }
    if (!ggml_is_contiguous(src0)) {
        if (!alloc_scratch(dc, xbytes, &sx) || !copy_tensor_to_contig_dev(bc, src0, sx, 0ULL)) {
            free_scratch(dc, sx);
            return false;
        }
        xh = sx;
        xo = 0ULL;
    }
    if (!ggml_is_contiguous(dst)) {
        if (!alloc_scratch(dc, ybytes, &sy)) {
            free_scratch(dc, sx);
            return false;
        }
        yh = sy;
        yo = 0ULL;
    }

    const uint32_t dims[4] = {rows, cols, 0U, 0U};
    std::vector<uncp_tensor_desc> ts = {
        make_tensor_desc(1U, src_dt, 2U, UNCP_TENSOR_ROLE_INPUT, xh, xo, xbytes, dims),
        make_tensor_desc(2U, dst_dt, 2U, UNCP_TENSOR_ROLE_OUTPUT, yh, yo, ybytes, dims),
    };
    uncp_graph_node nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.opcode = UNCP_OP_RMS_NORM;
    nd.num_inputs = 1U;
    nd.num_outputs = 1U;
    nd.inputs[0] = 1U;
    nd.outputs[0] = 2U;
    nd.op_params[0] = rows;
    nd.op_params[1] = cols;
    nd.op_params[2] = f32_bits(eps);
    nd.op_params[3] = pack_4dt(src_dt, dst_dt, 0U, 0U);
    nd.op_params[4] = UNCP_NORM_FLAG_NO_WEIGHT;
    bool ok = exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
    if (ok && sy != 0ULL) {
        ok = copy_contig_dev_to_tensor(bc, sy, 0ULL, dst);
    }
    free_scratch(dc, sx);
    free_scratch(dc, sy);
    return ok;
}

/** @brief Execute GGML_OP_ROPE on UNCP device with exact v0.3 scaling translation. */
static bool exec_rope(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    rope_plan plan;
    if (!plan_rope_op(dc, dst, &plan, false)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];
    uint8_t dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &dt)) {
        return false;
    }

    const uint32_t head_dim = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t num_heads = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t seq_len = static_cast<uint32_t>(src0->ne[2]);
    const uint32_t batch = static_cast<uint32_t>(src0->ne[3]);
    const uint64_t xbytes = static_cast<uint64_t>(batch) * seq_len * num_heads * head_dim * ggml_type_size(src0->type);
    const uint64_t pbytes = static_cast<uint64_t>(batch) * seq_len * sizeof(int32_t);

    uint64_t xh = 0ULL, xo = 0ULL, ph = 0ULL, po = 0ULL, yh = 0ULL, yo = 0ULL;
    if (!resolve_tensor(src0, &xh, &xo) || !resolve_tensor(src1, &ph, &po) || !resolve_tensor(dst, &yh, &yo)) {
        return false;
    }

    uint64_t sx = 0ULL, sy = 0ULL, sp_pos = 0ULL, sp_scale = 0ULL, sp_ff = 0ULL;
    bool ok = true;

    if (!ggml_is_contiguous(src0)) {
        if (!alloc_scratch(dc, xbytes, &sx) || !copy_tensor_to_contig_dev(bc, src0, sx, 0ULL)) {
            ok = false;
        } else {
            xh = sx;
            xo = 0ULL;
        }
    }
    if (ok && !ggml_is_contiguous(dst)) {
        if (!alloc_scratch(dc, xbytes, &sy)) {
            ok = false;
        } else {
            yh = sy;
            yo = 0ULL;
        }
    }
    if (ok && batch > 1U) {
        if (!alloc_scratch(dc, pbytes, &sp_pos)) {
            ok = false;
        } else {
            uncp_cmd_result res;
            const uint64_t row_p = static_cast<uint64_t>(seq_len) * sizeof(int32_t);
            for (uint32_t b = 0U; b < batch && ok; ++b) {
                if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, sp_pos, static_cast<uint64_t>(b) * row_p, ph, po, row_p, &res) != 0) {
                    ok = false;
                }
                bc->stats.d2d_bytes += row_p;
                dc->stats.d2d_bytes += row_p;
            }
            ph = sp_pos;
            po = 0ULL;
        }
    }
    if (ok && plan.scaled) {
        uncp_cmd_result res;
        if (!alloc_scratch(dc, sizeof(plan.scale_params), &sp_scale)
            || uncp_dma_h2d(dc->dev, dc->ctx_id, sp_scale, 0ULL, &plan.scale_params, sizeof(plan.scale_params), &res) != 0) {
            ok = false;
        } else {
            bc->stats.h2d_bytes += sizeof(plan.scale_params);
            dc->stats.h2d_bytes += sizeof(plan.scale_params);
        }
    }
    if (ok && plan.use_freq_factors_buf) {
        const size_t half_r = plan.n_dims / 2U;
        std::vector<float> eff_ff(half_r, 1.0f);
        if (src2 != nullptr) {
            uint64_t s2h = 0ULL, s2o = 0ULL;
            uncp_cmd_result res;
            if (!resolve_tensor(src2, &s2h, &s2o)
                || uncp_dma_d2h(dc->dev, dc->ctx_id, eff_ff.data(), s2h, s2o, half_r * sizeof(float), &res) != 0) {
                ok = false;
            } else {
                bc->stats.d2h_bytes += half_r * sizeof(float);
                dc->stats.d2h_bytes += half_r * sizeof(float);
            }
        }
        if (ok) {
            float corr_low = 0.0f;
            float corr_high = 0.0f;
            float denom = 1.0f;
            if (plan.ext_factor != 0.0f) {
                corr_low = yarn_corr_dim(static_cast<int>(plan.n_dims), plan.n_ctx_orig, plan.beta_fast, plan.freq_base);
                corr_high = yarn_corr_dim(static_cast<int>(plan.n_dims), plan.n_ctx_orig, plan.beta_slow, plan.freq_base);
                if (plan.truncate) {
                    corr_low = std::floor(corr_low);
                    corr_high = std::ceil(corr_high);
                }
                corr_low = std::max(0.0f, corr_low);
                corr_high = std::min(static_cast<float>(plan.n_dims - 1U), corr_high);
                denom = std::max(0.001f, corr_high - corr_low);
            }

            for (size_t j = 0U; j < half_r; ++j) {
                const double base_ff = static_cast<double>(eff_ff[j]);
                if (base_ff <= 0.0 || !std::isfinite(base_ff)) {
                    ok = false;
                    break;
                }
                double mult = static_cast<double>(plan.freq_scale);
                if (plan.ext_factor != 0.0f) {
                    const float y = (static_cast<float>(j) - corr_low) / denom;
                    const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
                    const float ramp_mix = ramp * plan.ext_factor;
                    mult = static_cast<double>(plan.freq_scale) * (1.0 - ramp_mix) + static_cast<double>(ramp_mix);
                }
                if (mult <= 0.0 || !std::isfinite(mult)) {
                    ok = false;
                    break;
                }
                eff_ff[j] = static_cast<float>(base_ff / mult);
            }
        }
        if (ok) {
            uncp_cmd_result res;
            const uint64_t ff_bytes = static_cast<uint64_t>(half_r) * sizeof(float);
            if (!alloc_scratch(dc, ff_bytes, &sp_ff)
                || uncp_dma_h2d(dc->dev, dc->ctx_id, sp_ff, 0ULL, eff_ff.data(), ff_bytes, &res) != 0) {
                ok = false;
            } else {
                bc->stats.h2d_bytes += ff_bytes;
                dc->stats.h2d_bytes += ff_bytes;
            }
        }
    }

    if (ok) {
        const uint32_t xdims[4] = {batch, seq_len, num_heads, head_dim};
        const uint32_t pdims[4] = {batch, seq_len, 0U, 0U};
        std::vector<uncp_tensor_desc> ts;
        ts.push_back(make_tensor_desc(1U, dt, 4U, UNCP_TENSOR_ROLE_INPUT, xh, xo, xbytes, xdims));
        ts.push_back(make_tensor_desc(2U, UNCP_DTYPE_INT32, 2U, UNCP_TENSOR_ROLE_INPUT, ph, po, pbytes, pdims));

        uncp_graph_node nd;
        std::memset(&nd, 0, sizeof(nd));
        nd.opcode = UNCP_OP_ROPE;
        nd.inputs[0] = 1U;
        nd.inputs[1] = 2U;
        nd.num_inputs = 2U;

        uint32_t next_id = 3U;
        if (plan.scaled) {
            const uint32_t sdims[4] = {8U, 0U, 0U, 0U};
            ts.push_back(make_tensor_desc(next_id, UNCP_DTYPE_UINT32, 1U, UNCP_TENSOR_ROLE_INPUT, sp_scale, 0ULL, sizeof(plan.scale_params), sdims));
            nd.inputs[nd.num_inputs++] = next_id++;
        }
        if (plan.use_freq_factors_buf) {
            const uint32_t half_r = plan.n_dims / 2U;
            const uint32_t fdims[4] = {half_r, 0U, 0U, 0U};
            ts.push_back(make_tensor_desc(next_id, UNCP_DTYPE_FP32, 1U, UNCP_TENSOR_ROLE_INPUT, sp_ff, 0ULL, static_cast<uint64_t>(half_r) * sizeof(float), fdims));
            nd.inputs[nd.num_inputs++] = next_id++;
        }

        const uint32_t out_id = next_id;
        ts.push_back(make_tensor_desc(out_id, dt, 4U, UNCP_TENSOR_ROLE_OUTPUT, yh, yo, xbytes, xdims));
        nd.num_outputs = 1U;
        nd.outputs[0] = out_id;

        uint8_t rflags = UNCP_ROPE_FLAG_POS_IDS;
        if (plan.neox) {
            rflags |= UNCP_ROPE_FLAG_NEOX;
        }
        if (plan.scaled) {
            rflags |= UNCP_ROPE_FLAG_SCALED;
        }
        nd.op_params[1] = num_heads;
        nd.op_params[2] = head_dim;
        nd.op_params[3] = f32_bits(plan.freq_base);
        nd.op_params[4] = 0U;
        nd.op_params[5] = static_cast<uint32_t>(rflags)
                          | (static_cast<uint32_t>(dt) << 8U)
                          | (static_cast<uint32_t>(plan.n_dims) << 16U);
        ok = exec_single_node_graph(bc, ts, nd, batch, seq_len, 0U);
    }

    if (ok && sy != 0ULL) {
        ok = copy_contig_dev_to_tensor(bc, sy, 0ULL, dst);
    }

    free_scratch(dc, sp_ff);
    free_scratch(dc, sp_scale);
    free_scratch(dc, sp_pos);
    free_scratch(dc, sy);
    free_scratch(dc, sx);
    return ok;
}

/** @brief Execute GGML_OP_GET_ROWS via UNCP_OP_EMBED_LOOKUP. */
static bool exec_get_rows(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    uint8_t tbl_dt = 0U, dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &tbl_dt) || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, h1 = 0ULL, o1 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(src1, &h1, &o1) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    const uint32_t hidden = static_cast<uint32_t>(src0->ne[0]);
    const uint32_t vocab = static_cast<uint32_t>(src0->ne[1]);
    const uint32_t n_tok = static_cast<uint32_t>(src1->ne[0]);
    const size_t blck = ggml_blck_size(src0->type);
    const uint64_t tbl_bytes = static_cast<uint64_t>(vocab) * (static_cast<uint64_t>(hidden) / blck) * ggml_type_size(src0->type);
    const uint64_t id_bytes = static_cast<uint64_t>(n_tok) * sizeof(int32_t);
    const uint64_t y_bytes = static_cast<uint64_t>(n_tok) * hidden * ggml_type_size(dst->type);

    for (int64_t i3 = 0; i3 < src1->ne[2]; ++i3) {
        for (int64_t i2 = 0; i2 < src1->ne[1]; ++i2) {
            const uint64_t so0 = o0 + static_cast<uint64_t>(i3) * src0->nb[3] + static_cast<uint64_t>(i2) * src0->nb[2];
            const uint64_t so1 = o1 + static_cast<uint64_t>(i3) * src1->nb[2] + static_cast<uint64_t>(i2) * src1->nb[1];
            const uint64_t yoff = od + static_cast<uint64_t>(i3) * dst->nb[3] + static_cast<uint64_t>(i2) * dst->nb[2];
            const uint32_t id_dims[4] = {n_tok, 0U, 0U, 0U};
            const uint32_t t_dims[4] = {vocab, hidden, 0U, 0U};
            const uint32_t y_dims[4] = {n_tok, hidden, 0U, 0U};
            std::vector<uncp_tensor_desc> ts = {
                make_tensor_desc(1U, UNCP_DTYPE_INT32, 1U, UNCP_TENSOR_ROLE_INPUT, h1, so1, id_bytes, id_dims),
                make_tensor_desc(2U, tbl_dt, 2U, UNCP_TENSOR_ROLE_WEIGHT, h0, so0, tbl_bytes, t_dims),
                make_tensor_desc(3U, dst_dt, 2U, UNCP_TENSOR_ROLE_OUTPUT, hd, yoff, y_bytes, y_dims),
            };
            uncp_graph_node nd;
            std::memset(&nd, 0, sizeof(nd));
            nd.opcode = UNCP_OP_EMBED_LOOKUP;
            nd.num_inputs = 2U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.inputs[1] = 2U;
            nd.outputs[0] = 3U;
            nd.op_params[0] = n_tok;
            nd.op_params[1] = hidden;
            nd.op_params[2] = vocab;
            nd.op_params[3] = pack_4dt(tbl_dt, dst_dt, 0U, 0U);
            if (!exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U)) {
                return false;
            }
        }
    }
    return true;
}

/** @brief Execute GGML_OP_SET_ROWS using UNCP D2D copy and batched device cast. */
static bool exec_set_rows(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    uint8_t src_dt = 0U, dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &src_dt) || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, h1 = 0ULL, o1 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(src1, &h1, &o1) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    const size_t n_rows = static_cast<size_t>(src0->ne[1]);
    const size_t row_elems = static_cast<size_t>(src0->ne[0]);
    const size_t s_row_bytes = row_elems * ggml_type_size(src0->type);
    const size_t d_row_bytes = row_elems * ggml_type_size(dst->type);
    const int64_t idx_ne1 = src1->ne[1];
    const int64_t idx_ne2 = src1->ne[2];
    const size_t idx_total = static_cast<size_t>(src1->ne[0]) * static_cast<size_t>(idx_ne1) * static_cast<size_t>(idx_ne2);
    std::vector<int64_t> row_idx(idx_total, 0);
    uncp_cmd_result res;
    if (uncp_dma_d2h(dc->dev, dc->ctx_id, row_idx.data(), h1, o1, idx_total * sizeof(int64_t), &res) != 0) {
        return false;
    }
    bc->stats.d2h_bytes += idx_total * sizeof(int64_t);
    dc->stats.d2h_bytes += idx_total * sizeof(int64_t);

    const bool s0_contig = ggml_is_contiguous(src0);
    const bool dst_row_contig = (dst->nb[1] == d_row_bytes);
    uint64_t scratch_cast = 0ULL;
    bool use_precast = false;
    if (src_dt != dst_dt && s0_contig && ggml_nelements(src0) > 0) {
        const uint64_t total_elems = static_cast<uint64_t>(ggml_nelements(src0));
        const uint64_t total_sb = total_elems * ggml_type_size(src0->type);
        const uint64_t total_db = total_elems * ggml_type_size(dst->type);
        if (total_elems <= UINT32_MAX && alloc_scratch(dc, total_db, &scratch_cast)) {
            if (!exec_cast_dev(bc, h0, o0, src_dt, total_sb, scratch_cast, 0ULL, dst_dt, total_db, static_cast<uint32_t>(total_elems))) {
                free_scratch(dc, scratch_cast);
                return false;
            }
            use_precast = true;
        }
    }

    bool ok = true;
    for (int64_t i3 = 0; i3 < src0->ne[3] && ok; ++i3) {
        const int64_t j3 = i3 % idx_ne2;
        for (int64_t i2 = 0; i2 < src0->ne[2] && ok; ++i2) {
            const int64_t j2 = i2 % idx_ne1;
            const size_t idx_base = static_cast<size_t>((j3 * idx_ne1 + j2) * src1->ne[0]);
            size_t i1 = 0U;
            while (i1 < n_rows && ok) {
                const int64_t target_row = row_idx[idx_base + i1];
                if (target_row < 0 || target_row >= dst->ne[1]) {
                    ok = false;
                    break;
                }
                const uint64_t rdst = od + static_cast<uint64_t>(i3) * dst->nb[3]
                                      + static_cast<uint64_t>(i2) * dst->nb[2]
                                      + static_cast<uint64_t>(target_row) * dst->nb[1];
                if (use_precast || src_dt == dst_dt) {
                    const uint64_t copy_h = use_precast ? scratch_cast : h0;
                    const uint64_t copy_o = use_precast
                                            ? (static_cast<uint64_t>((i3 * src0->ne[2] + i2) * n_rows + i1) * d_row_bytes)
                                            : (o0 + static_cast<uint64_t>(i3) * src0->nb[3]
                                               + static_cast<uint64_t>(i2) * src0->nb[2]
                                               + static_cast<uint64_t>(i1) * src0->nb[1]);
                    size_t run = 1U;
                    if ((use_precast || s0_contig) && dst_row_contig) {
                        while (i1 + run < n_rows) {
                            const int64_t next_row = row_idx[idx_base + i1 + run];
                            if (next_row < 0 || next_row >= dst->ne[1]
                                || next_row != target_row + static_cast<int64_t>(run)) {
                                break;
                            }
                            run += 1U;
                        }
                    }
                    const uint64_t copy_bytes = static_cast<uint64_t>(run) * d_row_bytes;
                    if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, hd, rdst, copy_h, copy_o, copy_bytes, &res) != 0) {
                        ok = false;
                        break;
                    }
                    bc->stats.d2d_bytes += copy_bytes;
                    dc->stats.d2d_bytes += copy_bytes;
                    i1 += run;
                } else {
                    const uint64_t rsrc = o0 + static_cast<uint64_t>(i3) * src0->nb[3]
                                          + static_cast<uint64_t>(i2) * src0->nb[2]
                                          + static_cast<uint64_t>(i1) * src0->nb[1];
                    if (!exec_cast_dev(bc, h0, rsrc, src_dt, s_row_bytes, hd, rdst, dst_dt, d_row_bytes, static_cast<uint32_t>(row_elems))) {
                        ok = false;
                        break;
                    }
                    i1 += 1U;
                }
            }
        }
    }
    free_scratch(dc, scratch_cast);
    return ok;
}

/** @brief Execute UNCP_OP_ELEMWISE single node for matching contiguous segments. */
static bool exec_elemwise_raw(
    ggml_uncp_backend_ctx * bc,
    uint32_t subop,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint64_t ah, uint64_t ao, uint64_t abytes,
    uint64_t bh, uint64_t bo, uint64_t bbytes,
    uint64_t yh, uint64_t yo, uint64_t ybytes,
    uint32_t elems,
    uint32_t scalar_bits
) {
    const uint32_t dims[4] = {elems, 0U, 0U, 0U};
    std::vector<uncp_tensor_desc> ts;
    ts.push_back(make_tensor_desc(1U, src_dt, 1U, UNCP_TENSOR_ROLE_INPUT, ah, ao, abytes, dims));
    uncp_graph_node nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.opcode = UNCP_OP_ELEMWISE;
    nd.inputs[0] = 1U;
    nd.num_inputs = 1U;
    uint32_t out_id = 2U;
    if (subop != UNCP_ELEM_SCALE) {
        ts.push_back(make_tensor_desc(2U, src_dt, 1U, UNCP_TENSOR_ROLE_INPUT, bh, bo, bbytes, dims));
        nd.inputs[1] = 2U;
        nd.num_inputs = 2U;
        out_id = 3U;
    }
    ts.push_back(make_tensor_desc(out_id, dst_dt, 1U, UNCP_TENSOR_ROLE_OUTPUT, yh, yo, ybytes, dims));
    nd.num_outputs = 1U;
    nd.outputs[0] = out_id;
    nd.op_params[0] = elems;
    nd.op_params[1] = subop;
    nd.op_params[2] = pack_4dt(src_dt, dst_dt, 0U, 0U);
    nd.op_params[3] = scalar_bits;
    return exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
}

/** @brief Execute GGML_OP_ADD/SUB/MUL/DIV with broadcast over rows/heads/batches on UNCP device. */
static bool exec_binary_elemwise(ggml_uncp_backend_ctx * bc, ggml_tensor * dst, uint32_t subop) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    uint8_t src_dt = 0U, dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &src_dt) || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, h1 = 0ULL, o1 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(src1, &h1, &o1) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }

    const size_t tsz = ggml_type_size(src0->type);
    const size_t dsz = ggml_type_size(dst->type);
    const bool same_shape = ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst);
    const bool all_contig = ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst);
    const bool alias_s1 = (hd == h1 && od == o1 && !(hd == h0 && od == o0));

    if (same_shape && all_contig && !alias_s1) {
        const uint32_t elems = static_cast<uint32_t>(ggml_nelements(dst));
        return exec_elemwise_raw(
            bc, subop, src_dt, dst_dt,
            h0, o0, static_cast<uint64_t>(elems) * tsz,
            h1, o1, static_cast<uint64_t>(elems) * tsz,
            hd, od, static_cast<uint64_t>(elems) * dsz,
            elems, 0U
        );
    }

    const uint32_t row_elems = static_cast<uint32_t>(dst->ne[0]);
    const uint64_t row_sb = static_cast<uint64_t>(row_elems) * tsz;
    const uint64_t row_db = static_cast<uint64_t>(row_elems) * dsz;
    uint64_t sb = 0ULL;
    bool ok = true;
    const bool s1_row_bcast = (src1->ne[0] == dst->ne[0]);
    const bool s1_scalar_bcast = (ggml_nelements(src1) == 1);

    if (s1_scalar_bcast) {
        uint8_t sbuf[4] = {0U, 0U, 0U, 0U};
        uncp_cmd_result res;
        if (uncp_dma_d2h(dc->dev, dc->ctx_id, sbuf, h1, o1, tsz, &res) != 0) {
            return false;
        }
        bc->stats.d2h_bytes += tsz;
        dc->stats.d2h_bytes += tsz;
        if (!alloc_scratch(dc, row_sb, &sb)) {
            return false;
        }
        std::vector<uint8_t> fill_buf(static_cast<size_t>(row_sb), 0U);
        for (uint32_t i = 0U; i < row_elems; ++i) {
            std::memcpy(fill_buf.data() + static_cast<size_t>(i) * tsz, sbuf, tsz);
        }
        if (uncp_dma_h2d(dc->dev, dc->ctx_id, sb, 0ULL, fill_buf.data(), fill_buf.size(), &res) != 0) {
            free_scratch(dc, sb);
            return false;
        }
        bc->stats.h2d_bytes += fill_buf.size();
        dc->stats.h2d_bytes += fill_buf.size();
    } else if (!s1_row_bcast) {
        return false;
    } else if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)
               && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1
               && ggml_nrows(dst) > 1 && !(hd == h1 && od == o1)) {
        const uint64_t total_rows = static_cast<uint64_t>(ggml_nrows(dst));
        const uint64_t total_elems = total_rows * static_cast<uint64_t>(row_elems);
        if (total_elems <= UINT32_MAX && alloc_scratch(dc, total_rows * row_sb, &sb)) {
            uncp_cmd_result res;
            ok = (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, sb, 0ULL, h1, o1, row_sb, &res) == 0);
            bc->stats.d2d_bytes += row_sb;
            dc->stats.d2d_bytes += row_sb;
            uint64_t filled = 1ULL;
            while (ok && filled < total_rows) {
                const uint64_t copy_rows = std::min(filled, total_rows - filled);
                const uint64_t copy_bytes = copy_rows * row_sb;
                ok = (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, sb, filled * row_sb, sb, 0ULL, copy_bytes, &res) == 0);
                bc->stats.d2d_bytes += copy_bytes;
                dc->stats.d2d_bytes += copy_bytes;
                filled += copy_rows;
            }
            if (ok) {
                ok = exec_elemwise_raw(
                    bc, subop, src_dt, dst_dt,
                    h0, o0, total_rows * row_sb,
                    sb, 0ULL, total_rows * row_sb,
                    hd, od, total_rows * row_db,
                    static_cast<uint32_t>(total_elems), 0U
                );
            }
            free_scratch(dc, sb);
            return ok;
        }
    }

    for (int64_t i3 = 0; i3 < dst->ne[3] && ok; ++i3) {
        for (int64_t i2 = 0; i2 < dst->ne[2] && ok; ++i2) {
            for (int64_t i1 = 0; i1 < dst->ne[1] && ok; ++i1) {
                const uint64_t ro0 = o0 + static_cast<uint64_t>(i3) * src0->nb[3]
                                     + static_cast<uint64_t>(i2) * src0->nb[2]
                                     + static_cast<uint64_t>(i1) * src0->nb[1];
                const uint64_t rod = od + static_cast<uint64_t>(i3) * dst->nb[3]
                                     + static_cast<uint64_t>(i2) * dst->nb[2]
                                     + static_cast<uint64_t>(i1) * dst->nb[1];
                uint64_t bh = sb;
                uint64_t bo = 0ULL;
                if (!s1_scalar_bcast) {
                    const int64_t j1 = i1 % src1->ne[1];
                    const int64_t j2 = i2 % src1->ne[2];
                    const int64_t j3 = i3 % src1->ne[3];
                    bh = h1;
                    bo = o1 + static_cast<uint64_t>(j3) * src1->nb[3]
                         + static_cast<uint64_t>(j2) * src1->nb[2]
                         + static_cast<uint64_t>(j1) * src1->nb[1];
                }
                ok = exec_elemwise_raw(
                    bc, subop, src_dt, dst_dt,
                    h0, ro0, row_sb,
                    bh, bo, row_sb,
                    hd, rod, row_db,
                    row_elems, 0U
                );
            }
        }
    }
    free_scratch(dc, sb);
    return ok;
}

/** @brief Execute GGML_OP_SCALE (y = scale * x + bias) on UNCP device. */
static bool exec_scale(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    uint8_t src_dt = 0U, dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &src_dt) || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    float scale = 1.0f;
    float bias = 0.0f;
    std::memcpy(&scale, dst->op_params, sizeof(float));
    std::memcpy(&bias, dst->op_params + 1, sizeof(float));
    const uint32_t elems = static_cast<uint32_t>(ggml_nelements(dst));
    const uint64_t sb = static_cast<uint64_t>(elems) * ggml_type_size(src0->type);
    const uint64_t db = static_cast<uint64_t>(elems) * ggml_type_size(dst->type);

    bool ok = exec_elemwise_raw(
        bc, UNCP_ELEM_SCALE, src_dt, dst_dt,
        h0, o0, sb, 0ULL, 0ULL, 0ULL, hd, od, db, elems, f32_bits(scale)
    );
    if (ok && bias != 0.0f) {
        std::vector<float> bvec(elems, bias);
        uint64_t bh = 0ULL;
        uncp_cmd_result res;
        if (!alloc_scratch(dc, static_cast<uint64_t>(elems) * sizeof(float), &bh)
            || uncp_dma_h2d(dc->dev, dc->ctx_id, bh, 0ULL, bvec.data(), bvec.size() * sizeof(float), &res) != 0) {
            free_scratch(dc, bh);
            return false;
        }
        bc->stats.h2d_bytes += bvec.size() * sizeof(float);
        dc->stats.h2d_bytes += bvec.size() * sizeof(float);
        uint64_t cast_h = bh;
        if (dst_dt != UNCP_DTYPE_FP32) {
            uint64_t ch = 0ULL;
            if (!alloc_scratch(dc, db, &ch)
                || !exec_cast_dev(bc, bh, 0ULL, UNCP_DTYPE_FP32, bvec.size() * sizeof(float), ch, 0ULL, dst_dt, db, elems)) {
                free_scratch(dc, ch);
                free_scratch(dc, bh);
                return false;
            }
            free_scratch(dc, bh);
            cast_h = ch;
        }
        ok = exec_elemwise_raw(bc, UNCP_ELEM_ADD, dst_dt, dst_dt, hd, od, db, cast_h, 0ULL, db, hd, od, db, elems, 0U);
        free_scratch(dc, cast_h);
    }
    return ok;
}

/** @brief Execute GGML_OP_SOFT_MAX with optional scale and additive mask on UNCP device. */
static bool exec_soft_max(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    uint8_t dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &dt)) {
        return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    float scale = 1.0f;
    std::memcpy(&scale, dst->op_params, sizeof(float));

    const uint32_t cols = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t rows = static_cast<uint32_t>(ggml_nrows(dst));
    const uint32_t total = rows * cols;
    const uint64_t nbytes = static_cast<uint64_t>(total) * ggml_type_size(src0->type);
    uint64_t xh = h0;
    uint64_t xo = o0;
    uint64_t scratch_x = 0ULL;
    uint64_t scratch_m = 0ULL;
    bool ok = true;

    if (scale != 1.0f || src1 != nullptr) {
        if (!alloc_scratch(dc, nbytes, &scratch_x)) {
            return false;
        }
        if (scale != 1.0f) {
            ok = exec_elemwise_raw(bc, UNCP_ELEM_SCALE, dt, dt, h0, o0, nbytes, 0ULL, 0ULL, 0ULL, scratch_x, 0ULL, nbytes, total, f32_bits(scale));
        } else {
            uncp_cmd_result res;
            ok = (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, scratch_x, 0ULL, h0, o0, nbytes, &res) == 0);
            bc->stats.d2d_bytes += nbytes;
            dc->stats.d2d_bytes += nbytes;
        }
        xh = scratch_x;
        xo = 0ULL;
    }

    if (ok && src1 != nullptr) {
        uint8_t mdt = 0U;
        uint64_t mh = 0ULL, mo = 0ULL;
        if (!ggml_to_uncp_dtype(src1->type, &mdt) || !resolve_tensor(src1, &mh, &mo)) {
            ok = false;
        } else {
            const uint64_t row_sb = static_cast<uint64_t>(cols) * ggml_type_size(src0->type);
            const uint64_t row_mb = static_cast<uint64_t>(cols) * ggml_type_size(src1->type);
            const uint64_t q_len = static_cast<uint64_t>(dst->ne[1]);
            const uint64_t plane_elems = q_len * static_cast<uint64_t>(cols);
            const bool mask_plane_contig = (src1->nb[0] == ggml_type_size(src1->type)
                                            && src1->nb[1] == row_mb
                                            && plane_elems <= UINT32_MAX);
            if (mask_plane_contig) {
                const uint64_t plane_sb = q_len * row_sb;
                const uint64_t plane_mb = q_len * row_mb;
                if (mdt != dt && !alloc_scratch(dc, plane_sb, &scratch_m)) {
                    ok = false;
                }
                int64_t cached_m3 = -1;
                int64_t cached_m2 = -1;
                for (int64_t i3 = 0; i3 < dst->ne[3] && ok; ++i3) {
                    for (int64_t i2 = 0; i2 < dst->ne[2] && ok; ++i2) {
                        const int64_t m2 = i2 % src1->ne[2];
                        const int64_t m3 = i3 % src1->ne[3];
                        const uint64_t moff = mo + static_cast<uint64_t>(m3) * src1->nb[3]
                                              + static_cast<uint64_t>(m2) * src1->nb[2];
                        uint64_t rh = mh;
                        uint64_t ro = moff;
                        if (mdt != dt) {
                            if (m3 != cached_m3 || m2 != cached_m2) {
                                ok = exec_cast_dev(
                                    bc, mh, moff, mdt, plane_mb,
                                    scratch_m, 0ULL, dt, plane_sb,
                                    static_cast<uint32_t>(plane_elems)
                                );
                                cached_m3 = m3;
                                cached_m2 = m2;
                            }
                            rh = scratch_m;
                            ro = 0ULL;
                        }
                        if (ok) {
                            const uint64_t head_off = static_cast<uint64_t>(i3 * dst->ne[2] + i2) * plane_sb;
                            ok = exec_elemwise_raw(
                                bc, UNCP_ELEM_ADD, dt, dt,
                                xh, xo + head_off, plane_sb,
                                rh, ro, plane_sb,
                                xh, xo + head_off, plane_sb,
                                static_cast<uint32_t>(plane_elems), 0U
                            );
                        }
                    }
                }
            } else {
                if (mdt != dt && !alloc_scratch(dc, row_sb, &scratch_m)) {
                    ok = false;
                }
                for (int64_t i3 = 0; i3 < dst->ne[3] && ok; ++i3) {
                    for (int64_t i2 = 0; i2 < dst->ne[2] && ok; ++i2) {
                        const int64_t m2 = i2 % src1->ne[2];
                        const int64_t m3 = i3 % src1->ne[3];
                        for (int64_t i1 = 0; i1 < dst->ne[1] && ok; ++i1) {
                            const uint64_t ridx = static_cast<uint64_t>((i3 * dst->ne[2] + i2) * dst->ne[1] + i1);
                            const uint64_t roff = ridx * row_sb;
                            const uint64_t moff = mo + static_cast<uint64_t>(m3) * src1->nb[3]
                                                  + static_cast<uint64_t>(m2) * src1->nb[2]
                                                  + static_cast<uint64_t>(i1) * src1->nb[1];
                            uint64_t rh = mh;
                            uint64_t ro = moff;
                            if (mdt != dt) {
                                ok = exec_cast_dev(bc, mh, moff, mdt, row_mb, scratch_m, 0ULL, dt, row_sb, cols);
                                rh = scratch_m;
                                ro = 0ULL;
                            }
                            if (ok) {
                                ok = exec_elemwise_raw(bc, UNCP_ELEM_ADD, dt, dt, xh, xo + roff, row_sb, rh, ro, row_sb, xh, xo + roff, row_sb, cols, 0U);
                            }
                        }
                    }
                }
            }
        }
    }

    if (ok) {
        const uint32_t dims[4] = {rows, cols, 0U, 0U};
        std::vector<uncp_tensor_desc> ts = {
            make_tensor_desc(1U, dt, 2U, UNCP_TENSOR_ROLE_INPUT, xh, xo, nbytes, dims),
            make_tensor_desc(2U, dt, 2U, UNCP_TENSOR_ROLE_OUTPUT, hd, od, nbytes, dims),
        };
        uncp_graph_node nd;
        std::memset(&nd, 0, sizeof(nd));
        nd.opcode = UNCP_OP_SOFTMAX;
        nd.num_inputs = 1U;
        nd.num_outputs = 1U;
        nd.inputs[0] = 1U;
        nd.outputs[0] = 2U;
        nd.op_params[0] = rows;
        nd.op_params[1] = cols;
        nd.op_params[2] = pack_4dt(dt, dt, 0U, 0U);
        nd.op_params[3] = 0U;
        ok = exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
    }

    free_scratch(dc, scratch_m);
    free_scratch(dc, scratch_x);
    return ok;
}

/** @brief Execute GGML_OP_UNARY (SILU/GELU/GELU_ERF/RELU) via UNCP_OP_ACT. */
static bool exec_unary(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    uint8_t dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &dt)) {
        return false;
    }
    uint32_t act_type = 0U;
    switch (ggml_get_unary_op(dst)) {
        case GGML_UNARY_OP_SILU:     act_type = UNCP_ACT_SILU;       break;
        case GGML_UNARY_OP_GELU:     act_type = UNCP_ACT_GELU_TANH;  break;
        case GGML_UNARY_OP_GELU_ERF: act_type = UNCP_ACT_GELU_EXACT; break;
        case GGML_UNARY_OP_RELU:     act_type = UNCP_ACT_RELU;       break;
        default:                     return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    const uint32_t elems = static_cast<uint32_t>(ggml_nelements(dst));
    const uint64_t nbytes = static_cast<uint64_t>(elems) * ggml_type_size(src0->type);
    const uint32_t dims[4] = {elems, 0U, 0U, 0U};
    std::vector<uncp_tensor_desc> ts = {
        make_tensor_desc(1U, dt, 1U, UNCP_TENSOR_ROLE_INPUT, h0, o0, nbytes, dims),
        make_tensor_desc(2U, dt, 1U, UNCP_TENSOR_ROLE_OUTPUT, hd, od, nbytes, dims),
    };
    uncp_graph_node nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.opcode = UNCP_OP_ACT;
    nd.num_inputs = 1U;
    nd.num_outputs = 1U;
    nd.inputs[0] = 1U;
    nd.outputs[0] = 2U;
    nd.op_params[0] = elems;
    nd.op_params[1] = act_type;
    nd.op_params[2] = pack_4dt(dt, dt, 0U, 0U);
    return exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
}

/** @brief Execute GGML_OP_GLU (SWIGLU/GEGLU) via UNCP_OP_ACT. */
static bool exec_glu(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    uint8_t dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &dt)) {
        return false;
    }
    uint32_t act_type = 0U;
    switch (ggml_get_glu_op(dst)) {
        case GGML_GLU_OP_SWIGLU: act_type = UNCP_ACT_SWIGLU_GATED; break;
        case GGML_GLU_OP_GEGLU:  act_type = UNCP_ACT_GEGLU_GATED;  break;
        default:                 return false;
    }
    uint64_t h0 = 0ULL, o0 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    int32_t swapped = 0;
    std::memcpy(&swapped, dst->op_params + 1, sizeof(swapped));
    const uint32_t nc = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t nr = static_cast<uint32_t>(ggml_nrows(dst));
    const size_t tsz = ggml_type_size(src0->type);
    const uint64_t row_bytes = static_cast<uint64_t>(nc) * tsz;
    const uint64_t total_bytes = static_cast<uint64_t>(nr) * row_bytes;

    uint64_t h1 = 0ULL, o1 = 0ULL;
    uint64_t sg = 0ULL, su = 0ULL;
    bool ok = true;
    if (src1 != nullptr) {
        if (!resolve_tensor(src1, &h1, &o1)) {
            return false;
        }
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
            const uint32_t dims[4] = {nr * nc, 0U, 0U, 0U};
            std::vector<uncp_tensor_desc> ts = {
                make_tensor_desc(1U, dt, 1U, UNCP_TENSOR_ROLE_INPUT, h0, o0, total_bytes, dims),
                make_tensor_desc(2U, dt, 1U, UNCP_TENSOR_ROLE_INPUT, h1, o1, total_bytes, dims),
                make_tensor_desc(3U, dt, 1U, UNCP_TENSOR_ROLE_OUTPUT, hd, od, total_bytes, dims),
            };
            uncp_graph_node nd;
            std::memset(&nd, 0, sizeof(nd));
            nd.opcode = UNCP_OP_ACT;
            nd.num_inputs = 2U;
            nd.num_outputs = 1U;
            nd.inputs[0] = 1U;
            nd.inputs[1] = 2U;
            nd.outputs[0] = 3U;
            nd.op_params[0] = nr * nc;
            nd.op_params[1] = act_type;
            nd.op_params[2] = pack_4dt(dt, dt, 0U, 0U);
            return exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
        }
    }
    if (!alloc_scratch(dc, total_bytes, &sg) || !alloc_scratch(dc, total_bytes, &su)) {
        free_scratch(dc, sg);
        free_scratch(dc, su);
        return false;
    }
    uncp_cmd_result res;
    uint32_t r_idx = 0U;
    for (int64_t i3 = 0; i3 < dst->ne[3] && ok; ++i3) {
        for (int64_t i2 = 0; i2 < dst->ne[2] && ok; ++i2) {
            for (int64_t i1 = 0; i1 < dst->ne[1] && ok; ++i1) {
                const uint64_t dst_off = static_cast<uint64_t>(r_idx++) * row_bytes;
                uint64_t g_src_h = h0;
                uint64_t g_src_o = o0 + static_cast<uint64_t>(i3) * src0->nb[3]
                                   + static_cast<uint64_t>(i2) * src0->nb[2]
                                   + static_cast<uint64_t>(i1) * src0->nb[1];
                uint64_t u_src_h = src1 ? h1 : h0;
                uint64_t u_src_o = src1
                                   ? (o1 + static_cast<uint64_t>(i3) * src1->nb[3]
                                      + static_cast<uint64_t>(i2) * src1->nb[2]
                                      + static_cast<uint64_t>(i1) * src1->nb[1])
                                   : (g_src_o + row_bytes);
                if (src1 == nullptr && swapped != 0) {
                    std::swap(g_src_o, u_src_o);
                }
                if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, sg, dst_off, g_src_h, g_src_o, row_bytes, &res) != 0
                    || uncp_mem_copy_d2d(dc->dev, dc->ctx_id, su, dst_off, u_src_h, u_src_o, row_bytes, &res) != 0) {
                    ok = false;
                }
                bc->stats.d2d_bytes += 2ULL * row_bytes;
                dc->stats.d2d_bytes += 2ULL * row_bytes;
            }
        }
    }
    if (ok) {
        const uint32_t dims[4] = {nr * nc, 0U, 0U, 0U};
        std::vector<uncp_tensor_desc> ts = {
            make_tensor_desc(1U, dt, 1U, UNCP_TENSOR_ROLE_INPUT, sg, 0ULL, total_bytes, dims),
            make_tensor_desc(2U, dt, 1U, UNCP_TENSOR_ROLE_INPUT, su, 0ULL, total_bytes, dims),
            make_tensor_desc(3U, dt, 1U, UNCP_TENSOR_ROLE_OUTPUT, hd, od, total_bytes, dims),
        };
        uncp_graph_node nd;
        std::memset(&nd, 0, sizeof(nd));
        nd.opcode = UNCP_OP_ACT;
        nd.num_inputs = 2U;
        nd.num_outputs = 1U;
        nd.inputs[0] = 1U;
        nd.inputs[1] = 2U;
        nd.outputs[0] = 3U;
        nd.op_params[0] = nr * nc;
        nd.op_params[1] = act_type;
        nd.op_params[2] = pack_4dt(dt, dt, 0U, 0U);
        ok = exec_single_node_graph(bc, ts, nd, 1U, 1U, 0U);
    }
    free_scratch(dc, su);
    free_scratch(dc, sg);
    return ok;
}

/** @brief Execute GGML_OP_CPY/DUP/CONT via D2D copy and/or UNCP_OP_QUANT_CAST. */
static bool exec_cpy_dup_cont(ggml_uncp_backend_ctx * bc, ggml_tensor * dst) {
    ggml_uncp_device_ctx * dc = bc->dev_ctx;
    const ggml_tensor * src0 = dst->src[0];
    uint8_t src_dt = 0U, dst_dt = 0U;
    if (!ggml_to_uncp_dtype(src0->type, &src_dt) || !ggml_to_uncp_dtype(dst->type, &dst_dt)) {
        return false;
    }
    const uint32_t elems = static_cast<uint32_t>(ggml_nelements(src0));
    const uint64_t sb = ggml_nbytes(src0);
    const uint64_t db = ggml_nbytes(dst);
    uint64_t h0 = 0ULL, o0 = 0ULL, hd = 0ULL, od = 0ULL;
    if (!resolve_tensor(src0, &h0, &o0) || !resolve_tensor(dst, &hd, &od)) {
        return false;
    }
    if (src_dt == dst_dt && ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (h0 == hd && o0 == od) {
            return true;
        }
        uncp_cmd_result res;
        if (uncp_mem_copy_d2d(dc->dev, dc->ctx_id, hd, od, h0, o0, sb, &res) != 0) {
            return false;
        }
        bc->stats.d2d_bytes += sb;
        dc->stats.d2d_bytes += sb;
        return true;
    }
    if (src_dt == dst_dt && ggml_is_contiguous(dst)) {
        return copy_tensor_to_contig_dev(bc, src0, hd, od);
    }
    if (src_dt == dst_dt && ggml_is_contiguous(src0)) {
        return copy_contig_dev_to_tensor(bc, h0, o0, dst);
    }
    uint64_t stmp_s = 0ULL;
    uint64_t stmp_d = 0ULL;
    bool ok = true;
    uint64_t sh = h0, so = o0;
    if (!ggml_is_contiguous(src0)) {
        ok = alloc_scratch(dc, sb, &stmp_s) && copy_tensor_to_contig_dev(bc, src0, stmp_s, 0ULL);
        sh = stmp_s;
        so = 0ULL;
    }
    uint64_t yh = hd, yo = od;
    if (ok && !ggml_is_contiguous(dst)) {
        ok = alloc_scratch(dc, db, &stmp_d);
        yh = stmp_d;
        yo = 0ULL;
    }
    if (ok) {
        ok = exec_cast_dev(bc, sh, so, src_dt, sb, yh, yo, dst_dt, db, elems);
    }
    if (ok && stmp_d != 0ULL) {
        ok = copy_contig_dev_to_tensor(bc, stmp_d, 0ULL, dst);
    }
    free_scratch(dc, stmp_d);
    free_scratch(dc, stmp_s);
    return ok;
}

static void uncp_buf_free(ggml_backend_buffer_t buffer) {
    auto * bc = static_cast<ggml_uncp_buffer_ctx *>(buffer->context);
    if (bc != nullptr) {
        if (bc->dev_ctx != nullptr && bc->dev_ctx->dev != nullptr && bc->handle != 0ULL) {
            (void)uncp_mem_free(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, bc->handle);
        }
        if (bc->vbase != nullptr && bc->vbase != MAP_FAILED) {
            munmap(bc->vbase, bc->alloc_size);
        }
        delete bc;
        buffer->context = nullptr;
    }
}

static void * uncp_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<ggml_uncp_buffer_ctx *>(buffer->context)->vbase;
}

static enum ggml_status uncp_buf_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    (void)buffer;
    (void)tensor;
    return GGML_STATUS_SUCCESS;
}

static void uncp_buf_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (size == 0U) {
        return;
    }
    auto * bc = static_cast<ggml_uncp_buffer_ctx *>(buffer->context);
    uint64_t h = 0ULL, o = 0ULL;
    if (!resolve_tensor(tensor, &h, &o)) {
        GGML_ABORT("ggml-uncp: memset_tensor invalid handle");
    }
    uncp_cmd_result res;
    if (((o + offset) % 4U) == 0U && (size % 4U) == 0U) {
        const uint32_t pat = static_cast<uint32_t>(value) * 0x01010101U;
        const int rc = uncp_mem_fill(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, h, o + offset, size, pat, &res);
        if (rc != 0) {
            GGML_ABORT("ggml-uncp: uncp_mem_fill failed rc=%d", rc);
        }
    } else {
        std::vector<uint8_t> tmp(size, value);
        const int rc = uncp_dma_h2d(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, h, o + offset, tmp.data(), size, &res);
        if (rc != 0) {
            GGML_ABORT("ggml-uncp: memset uncp_dma_h2d failed rc=%d", rc);
        }
        bc->dev_ctx->stats.h2d_bytes += size;
    }
}

static void uncp_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (size == 0U) {
        return;
    }
    auto * bc = static_cast<ggml_uncp_buffer_ctx *>(buffer->context);
    uint64_t h = 0ULL, o = 0ULL;
    if (!resolve_tensor(tensor, &h, &o)) {
        GGML_ABORT("ggml-uncp: set_tensor invalid handle");
    }
    uncp_cmd_result res;
    const int rc = uncp_dma_h2d(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, h, o + offset, data, size, &res);
    if (rc != 0) {
        GGML_ABORT("ggml-uncp: uncp_dma_h2d failed rc=%d", rc);
    }
    bc->dev_ctx->stats.h2d_bytes += size;
}

static void uncp_buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (size == 0U) {
        return;
    }
    auto * bc = static_cast<ggml_uncp_buffer_ctx *>(buffer->context);
    uint64_t h = 0ULL, o = 0ULL;
    if (!resolve_tensor(tensor, &h, &o)) {
        GGML_ABORT("ggml-uncp: get_tensor invalid handle");
    }
    uncp_cmd_result res;
    const int rc = uncp_dma_d2h(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, data, h, o + offset, size, &res);
    if (rc != 0) {
        GGML_ABORT("ggml-uncp: uncp_dma_d2h failed rc=%d", rc);
    }
    bc->dev_ctx->stats.d2h_bytes += size;
}

static bool uncp_buf_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    auto * bc = static_cast<ggml_uncp_buffer_ctx *>(buffer->context);
    uint64_t sh = 0ULL, so = 0ULL, dh = 0ULL, doff = 0ULL;
    if (!resolve_tensor(src, &sh, &so) || !resolve_tensor(dst, &dh, &doff)) {
        return false;
    }
    if (src->buffer->buft != &g_uncp_buft || dst->buffer->buft != &g_uncp_buft) {
        return false;
    }
    const uint64_t nbytes = ggml_nbytes(src);
    uncp_cmd_result res;
    if (uncp_mem_copy_d2d(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, dh, doff, sh, so, nbytes, &res) != 0) {
        return false;
    }
    bc->dev_ctx->stats.d2d_bytes += nbytes;
    return true;
}

static void uncp_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bc = static_cast<ggml_uncp_buffer_ctx *>(buffer->context);
    const uint64_t fill_sz = bc->alloc_size & ~3ULL;
    if (fill_sz > 0U) {
        uncp_cmd_result res;
        const uint32_t pat = static_cast<uint32_t>(value) * 0x01010101U;
        const int rc = uncp_mem_fill(bc->dev_ctx->dev, bc->dev_ctx->ctx_id, bc->handle, 0ULL, fill_sz, pat, &res);
        if (rc != 0) {
            GGML_ABORT("ggml-uncp: clear uncp_mem_fill failed rc=%d", rc);
        }
    }
}

static const ggml_backend_buffer_i g_uncp_buf_i = {
    uncp_buf_free,
    uncp_buf_get_base,
    uncp_buf_init_tensor,
    uncp_buf_memset_tensor,
    uncp_buf_set_tensor,
    uncp_buf_get_tensor,
    nullptr,
    nullptr,
    uncp_buf_cpy_tensor,
    uncp_buf_clear,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

static const char * uncp_buft_get_name(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return "UNCP0";
}

static ggml_backend_buffer_t uncp_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * dc = static_cast<ggml_uncp_device_ctx *>(buft->context);
    const size_t alloc_sz = align_up(std::max<size_t>(size, 16U), UNCP_BUF_ALIGN);
    uint64_t handle = 0ULL;
    if (uncp_mem_alloc(dc->dev, dc->ctx_id, alloc_sz, &handle) != 0) {
        return nullptr;
    }
    void * vbase = mmap(nullptr, alloc_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (vbase == MAP_FAILED) {
        (void)uncp_mem_free(dc->dev, dc->ctx_id, handle);
        return nullptr;
    }
    auto * bc = new ggml_uncp_buffer_ctx();
    bc->dev_ctx = dc;
    bc->handle = handle;
    bc->size = size;
    bc->alloc_size = alloc_sz;
    bc->vbase = vbase;
    return ggml_backend_buffer_init(buft, g_uncp_buf_i, bc, size);
}

static size_t uncp_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return UNCP_BUF_ALIGN;
}

static size_t uncp_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * dc = static_cast<ggml_uncp_device_ctx *>(buft->context);
    return static_cast<size_t>(dc->identify.mem_total_bytes);
}

static size_t uncp_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    (void)buft;
    return ggml_nbytes(tensor);
}

static bool uncp_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void)buft;
    return false;
}

static const char * uncp_backend_get_name(ggml_backend_t backend) {
    (void)backend;
    return "UNCP0";
}

static void uncp_backend_free(ggml_backend_t backend) {
    auto * bc = static_cast<ggml_uncp_backend_ctx *>(backend->context);
    const char * stats_path = std::getenv("UNCP_STATS_FILE");
    if (stats_path != nullptr && stats_path[0] != '\0') {
        (void)ggml_backend_uncp_dump_stats(backend, stats_path);
    }
    delete bc;
    delete backend;
}

static void uncp_backend_synchronize(ggml_backend_t backend) {
    const char * stats_path = std::getenv("UNCP_STATS_FILE");
    if (stats_path != nullptr && stats_path[0] != '\0') {
        (void)ggml_backend_uncp_dump_stats(backend, stats_path);
    }
}

/** @brief Execute scheduled graph nodes on UNCP, counting zero-command aliases in total_meta_nodes and device-dispatched ops (including GGML_OP_CONT) in total_compute_nodes. */
static enum ggml_status uncp_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * bc = static_cast<ggml_uncp_backend_ctx *>(backend->context);
    ggml_uncp_device_ctx * dc = bc->dev_ctx;

    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (node == nullptr || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        bool ok = false;
        if (is_meta_op(node->op)) {
            bc->stats.op_counts[node->op] += 1U;
            dc->stats.op_counts[node->op] += 1U;
            bc->stats.total_meta_nodes += 1U;
            dc->stats.total_meta_nodes += 1U;
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:  ok = exec_mul_mat(bc, node);                          break;
            case GGML_OP_RMS_NORM: ok = exec_rms_norm(bc, node);                         break;
            case GGML_OP_ROPE:     ok = exec_rope(bc, node);                             break;
            case GGML_OP_GET_ROWS: ok = exec_get_rows(bc, node);                         break;
            case GGML_OP_SET_ROWS: ok = exec_set_rows(bc, node);                         break;
            case GGML_OP_SOFT_MAX: ok = exec_soft_max(bc, node);                         break;
            case GGML_OP_UNARY:    ok = exec_unary(bc, node);                            break;
            case GGML_OP_GLU:      ok = exec_glu(bc, node);                              break;
            case GGML_OP_ADD:      ok = exec_binary_elemwise(bc, node, UNCP_ELEM_ADD);   break;
            case GGML_OP_SUB:      ok = exec_binary_elemwise(bc, node, UNCP_ELEM_SUB);   break;
            case GGML_OP_MUL:      ok = exec_binary_elemwise(bc, node, UNCP_ELEM_MUL);   break;
            case GGML_OP_DIV:      ok = exec_binary_elemwise(bc, node, UNCP_ELEM_DIV);   break;
            case GGML_OP_SCALE:    ok = exec_scale(bc, node);                            break;
            case GGML_OP_CPY:
            case GGML_OP_DUP:
            case GGML_OP_CONT:     ok = exec_cpy_dup_cont(bc, node);                     break;
            default:
                std::fprintf(stderr, "ggml-uncp: unsupported op in graph_compute: %s\n", ggml_op_name(node->op));
                return GGML_STATUS_FAILED;
        }

        if (!ok) {
            std::fprintf(stderr, "ggml-uncp: op execution failed: %s\n", ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        bc->stats.op_counts[node->op] += 1U;
        dc->stats.op_counts[node->op] += 1U;
        bc->stats.total_compute_nodes += 1U;
        dc->stats.total_compute_nodes += 1U;
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i g_uncp_backend_i = {
    uncp_backend_get_name,
    uncp_backend_free,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    uncp_backend_synchronize,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    uncp_backend_graph_compute,
    nullptr,
    nullptr,
    nullptr,
};

static const char * uncp_dev_get_name(ggml_backend_dev_t dev) {
    return static_cast<ggml_uncp_device_ctx *>(dev->context)->name;
}

static const char * uncp_dev_get_description(ggml_backend_dev_t dev) {
    return static_cast<ggml_uncp_device_ctx *>(dev->context)->description;
}

static void uncp_dev_get_memory(ggml_backend_dev_t dev, size_t * free_mem, size_t * total_mem) {
    auto * dc = static_cast<ggml_uncp_device_ctx *>(dev->context);
    struct uncp_identify id;
    std::memset(&id, 0, sizeof(id));
    if (uncp_identify(dc->dev, &id) == 0) {
        dc->identify = id;
    }
    if (free_mem != nullptr) {
        *free_mem = static_cast<size_t>(dc->identify.mem_avail_bytes);
    }
    if (total_mem != nullptr) {
        *total_mem = static_cast<size_t>(dc->identify.mem_total_bytes);
    }
}

static enum ggml_backend_dev_type uncp_dev_get_type(ggml_backend_dev_t dev) {
    (void)dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void uncp_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    auto * dc = static_cast<ggml_uncp_device_ctx *>(dev->context);
    size_t free_m = 0U, total_m = 0U;
    uncp_dev_get_memory(dev, &free_m, &total_m);
    std::memset(props, 0, sizeof(*props));
    props->name = dc->name;
    props->description = dc->description;
    props->memory_free = free_m;
    props->memory_total = total_m;
    props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id = nullptr;
    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

static ggml_backend_t uncp_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    (void)params;
    auto * dc = static_cast<ggml_uncp_device_ctx *>(dev->context);
    auto * bc = new ggml_uncp_backend_ctx();
    bc->dev_ctx = dc;
    std::memset(&bc->stats, 0, sizeof(bc->stats));

    auto * backend = new ggml_backend();
    std::memset(backend, 0, sizeof(*backend));
    static ggml_guid k_guid = {0x55U, 0x4EU, 0x43U, 0x50U, 0x00U, 0x03U, 0x00U, 0x00U,
                               0x47U, 0x47U, 0x4DU, 0x4CU, 0x55U, 0x4EU, 0x43U, 0x50U};
    backend->guid = &k_guid;
    backend->iface = g_uncp_backend_i;
    backend->device = dev;
    backend->context = bc;
    return backend;
}

static ggml_backend_buffer_type_t uncp_dev_get_buft(ggml_backend_dev_t dev) {
    (void)dev;
    return &g_uncp_buft;
}

static bool uncp_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto * dc = static_cast<ggml_uncp_device_ctx *>(dev->context);
    if (op == nullptr) {
        return false;
    }
    if (is_meta_op(op->op)) {
        return true;
    }
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];
    uint8_t dt0 = 0U, dt1 = 0U, dtd = 0U;

    switch (op->op) {
        case GGML_OP_MUL_MAT: {
            if (s0 == nullptr || s1 == nullptr || !ggml_to_uncp_dtype(s0->type, &dt0)
                || !ggml_to_uncp_dtype(s1->type, &dt1) || !ggml_to_uncp_dtype(op->type, &dtd)) {
                return false;
            }
            if (!is_uncp_scalar_float(s1->type) || !is_uncp_scalar_float(op->type)) {
                return false;
            }
            if (s0->type == GGML_TYPE_I8 || s0->type == GGML_TYPE_I32) {
                return false;
            }
            const size_t blk = uncp_block_elems(s0->type);
            if (blk > 1U && (static_cast<size_t>(s0->ne[0]) % blk) != 0U) {
                return false;
            }
            if (s0->ne[0] != s1->ne[0] || s0->ne[2] == 0 || s0->ne[3] == 0
                || (s1->ne[2] % s0->ne[2]) != 0 || (s1->ne[3] % s0->ne[3]) != 0) {
                return false;
            }
            if (s0->nb[0] != ggml_type_size(s0->type) || s1->nb[0] != ggml_type_size(s1->type)
                || op->nb[0] != ggml_type_size(op->type)) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_GEMM, true, dt1, dtd, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_RMS_NORM: {
            if (s0 == nullptr || !is_uncp_scalar_float(s0->type) || !is_uncp_scalar_float(op->type)
                || !ggml_to_uncp_dtype(s0->type, &dt0) || !ggml_to_uncp_dtype(op->type, &dtd)) {
                return false;
            }
            float eps = 0.0f;
            std::memcpy(&eps, op->op_params, sizeof(float));
            if (!std::isfinite(eps) || eps <= 0.0f) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_RMS_NORM, true, dt0, dtd, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32);
        }
        case GGML_OP_ROPE: {
            rope_plan plan;
            const bool ok = plan_rope_op(dc, op, &plan, true);
            if (!ok) {
                dc->stats.rejected_ops += 1U;
            }
            return ok;
        }
        case GGML_OP_GET_ROWS: {
            if (s0 == nullptr || s1 == nullptr || s1->type != GGML_TYPE_I32
                || !is_uncp_scalar_float(op->type) || !ggml_to_uncp_dtype(s0->type, &dt0)
                || !ggml_to_uncp_dtype(op->type, &dtd) || s0->type == GGML_TYPE_I8 || s0->type == GGML_TYPE_I32) {
                return false;
            }
            const size_t blk = uncp_block_elems(s0->type);
            if (blk > 1U && (static_cast<size_t>(s0->ne[0]) % blk) != 0U) {
                return false;
            }
            if (!tensor_is_flat_contig(s0) || !tensor_is_flat_contig(s1) || !tensor_is_flat_contig(op)) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_EMBED_LOOKUP, true, dt0, dtd, UNCP_DTYPE_INT32, UNCP_DTYPE_FP32);
        }
        case GGML_OP_SET_ROWS: {
            if (s0 == nullptr || s1 == nullptr || s1->type != GGML_TYPE_I64
                || !is_uncp_scalar_float(s0->type) || !is_uncp_scalar_float(op->type)
                || !ggml_to_uncp_dtype(s0->type, &dt0) || !ggml_to_uncp_dtype(op->type, &dtd)) {
                return false;
            }
            if (!tensor_is_inner_contig(s0) || !tensor_is_inner_contig(op) || !tensor_is_flat_contig(s1)) {
                return false;
            }
            return s0->type == op->type || dev_supports_uncp_op(dc, UNCP_OP_QUANT_CAST, true, dt0, dtd, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_SOFT_MAX: {
            if (s0 == nullptr || op->src[2] != nullptr || !is_uncp_scalar_float(s0->type)
                || s0->type != op->type || !ggml_to_uncp_dtype(s0->type, &dt0)) {
                return false;
            }
            if (!tensor_is_flat_contig(s0) || !tensor_is_flat_contig(op)) {
                return false;
            }
            float max_bias = 0.0f;
            float scale = 1.0f;
            std::memcpy(&scale, op->op_params, sizeof(float));
            std::memcpy(&max_bias, op->op_params + 1, sizeof(float));
            if (max_bias != 0.0f || !std::isfinite(scale)) {
                return false;
            }
            if (s1 != nullptr && (!is_uncp_scalar_float(s1->type) || !tensor_is_inner_contig(s1)
                || s1->ne[0] != op->ne[0] || s1->ne[1] < op->ne[1]
                || (op->ne[2] % s1->ne[2]) != 0 || (op->ne[3] % s1->ne[3]) != 0)) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_SOFTMAX, true, dt0, dt0, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_UNARY: {
            if (s0 == nullptr || !is_uncp_scalar_float(s0->type) || s0->type != op->type
                || !tensor_is_flat_contig(s0) || !tensor_is_flat_contig(op)
                || !ggml_to_uncp_dtype(s0->type, &dt0)) {
                return false;
            }
            const ggml_unary_op u = ggml_get_unary_op(op);
            if (u != GGML_UNARY_OP_SILU && u != GGML_UNARY_OP_GELU
                && u != GGML_UNARY_OP_GELU_ERF && u != GGML_UNARY_OP_RELU) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_ACT, true, dt0, dt0, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_GLU: {
            if (s0 == nullptr || !is_uncp_scalar_float(s0->type) || s0->type != op->type
                || !tensor_is_inner_contig(s0) || !tensor_is_flat_contig(op)
                || !ggml_to_uncp_dtype(s0->type, &dt0)) {
                return false;
            }
            if (s1 != nullptr && (s1->type != s0->type || !tensor_is_inner_contig(s1)
                || s0->ne[0] != op->ne[0] || !ggml_are_same_shape(s0, s1) || !ggml_are_same_shape(s0, op))) {
                return false;
            }
            if (s1 == nullptr && s0->ne[0] != 2 * op->ne[0]) {
                return false;
            }
            const ggml_glu_op g = ggml_get_glu_op(op);
            if (g != GGML_GLU_OP_SWIGLU && g != GGML_GLU_OP_GEGLU) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_ACT, true, dt0, dt0, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            if (s0 == nullptr || s1 == nullptr || s0->type != s1->type
                || !is_uncp_scalar_float(s0->type) || !is_uncp_scalar_float(op->type)
                || !ggml_to_uncp_dtype(s0->type, &dt0) || !ggml_to_uncp_dtype(op->type, &dtd)) {
                return false;
            }
            if (!tensor_is_inner_contig(s0) || !tensor_is_inner_contig(s1) || !tensor_is_inner_contig(op)) {
                return false;
            }
            if (!ggml_are_same_shape(s0, op)) {
                return false;
            }
            if (!ggml_are_same_shape(s0, s1) && ggml_nelements(s1) != 1 && s1->ne[0] != op->ne[0]) {
                return false;
            }
            if (!ggml_are_same_shape(s0, s1) && s1->ne[0] == op->ne[0]
                && ((op->ne[1] % s1->ne[1]) != 0 || (op->ne[2] % s1->ne[2]) != 0 || (op->ne[3] % s1->ne[3]) != 0)) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_ELEMWISE, true, dt0, dtd, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_SCALE: {
            if (s0 == nullptr || !is_uncp_scalar_float(s0->type) || s0->type != op->type
                || !tensor_is_flat_contig(s0) || !tensor_is_flat_contig(op)
                || !ggml_to_uncp_dtype(s0->type, &dt0)) {
                return false;
            }
            float s = 1.0f, b = 0.0f;
            std::memcpy(&s, op->op_params, sizeof(float));
            std::memcpy(&b, op->op_params + 1, sizeof(float));
            if (!std::isfinite(s) || !std::isfinite(b)) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_ELEMWISE, true, dt0, dt0, dt0, UNCP_DTYPE_FP32);
        }
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT: {
            if (s0 == nullptr || !ggml_to_uncp_dtype(s0->type, &dt0) || !ggml_to_uncp_dtype(op->type, &dtd)) {
                return false;
            }
            if (!tensor_is_inner_contig(s0) || !tensor_is_inner_contig(op)) {
                return false;
            }
            if (s0->type == op->type) {
                return true;
            }
            if (!is_uncp_scalar_float(op->type)) {
                return false;
            }
            return dev_supports_uncp_op(dc, UNCP_OP_QUANT_CAST, true, dt0, dtd, dt0, UNCP_DTYPE_FP32);
        }
        default:
            return false;
    }
}

static bool uncp_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    (void)dev;
    return buft == &g_uncp_buft;
}

static bool uncp_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return uncp_dev_supports_op(dev, op);
}

static const ggml_backend_device_i g_uncp_dev_i = {
    uncp_dev_get_name,
    uncp_dev_get_description,
    uncp_dev_get_memory,
    uncp_dev_get_type,
    uncp_dev_get_props,
    uncp_dev_init_backend,
    uncp_dev_get_buft,
    nullptr,
    nullptr,
    uncp_dev_supports_op,
    uncp_dev_supports_buft,
    uncp_dev_offload_op,
    nullptr,
    nullptr,
    nullptr,
};

static const char * uncp_reg_get_name(ggml_backend_reg_t reg) {
    (void)reg;
    return "UNCP";
}

static size_t uncp_reg_get_dev_count(ggml_backend_reg_t reg) {
    (void)reg;
    return g_uncp_initialized.load(std::memory_order_acquire) ? 1U : 0U;
}

static ggml_backend_dev_t uncp_reg_get_dev(ggml_backend_reg_t reg, size_t index) {
    (void)reg;
    if (!g_uncp_initialized.load(std::memory_order_acquire) || index != 0U) {
        return nullptr;
    }
    return &g_uncp_dev;
}

static void * uncp_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void)reg;
    if (name == nullptr) {
        return nullptr;
    }
    if (std::strcmp(name, "ggml_backend_uncp_get_stats") == 0) {
        return reinterpret_cast<void *>(ggml_backend_uncp_get_stats);
    }
    if (std::strcmp(name, "ggml_backend_uncp_reset_stats") == 0) {
        return reinterpret_cast<void *>(ggml_backend_uncp_reset_stats);
    }
    if (std::strcmp(name, "ggml_backend_uncp_dump_stats") == 0) {
        return reinterpret_cast<void *>(ggml_backend_uncp_dump_stats);
    }
    return nullptr;
}

static const ggml_backend_reg_i g_uncp_reg_i = {
    uncp_reg_get_name,
    uncp_reg_get_dev_count,
    uncp_reg_get_dev,
    uncp_reg_get_proc_address,
};

static ggml_backend_reg g_uncp_empty_reg = {
    GGML_BACKEND_API_VERSION,
    g_uncp_reg_i,
    nullptr,
};

/** @brief Initialize singleton UNCP device and query 0x0D capability descriptors. */
static void uncp_ensure_init(void) {
    std::lock_guard<std::mutex> lock(g_uncp_init_mutex);
    if (g_uncp_initialized.load(std::memory_order_relaxed)) {
        return;
    }
    const char * uri = std::getenv("UNCP_DEVICE_URI");
    if (uri == nullptr || uri[0] == '\0') {
        return;
    }
    struct uncp_device * dev = uncp_open(uri, UNCP_DEFAULT_IO_DEPTH);
    if (dev == nullptr) {
        std::fprintf(stderr, "ggml-uncp: failed to open UNCP_DEVICE_URI=%s\n", uri);
        return;
    }
    uint32_t ctx_id = 0U;
    if (uncp_create_ctx(dev, &ctx_id) != 0) {
        uncp_close(dev);
        return;
    }
    g_uncp_dev_ctx.dev = dev;
    g_uncp_dev_ctx.ctx_id = ctx_id;
    std::memset(&g_uncp_dev_ctx.identify, 0, sizeof(g_uncp_dev_ctx.identify));
    std::memset(g_uncp_dev_ctx.caps, 0, sizeof(g_uncp_dev_ctx.caps));
    std::memset(g_uncp_dev_ctx.caps_valid, 0, sizeof(g_uncp_dev_ctx.caps_valid));
    g_uncp_dev_ctx.stats.reset();
    if (uncp_identify(dev, &g_uncp_dev_ctx.identify) != 0) {
        (void)uncp_destroy_ctx(dev, ctx_id);
        uncp_close(dev);
        g_uncp_dev_ctx.dev = nullptr;
        g_uncp_dev_ctx.ctx_id = 0U;
        return;
    }
    for (uint8_t op = UNCP_OP_GEMM; op <= UNCP_OP_TENSOR_CONCAT; ++op) {
        if (uncp_query_op_caps(dev, op, false, 0U, 0U, 0U, 0U, &g_uncp_dev_ctx.caps[op]) == 0
            && g_uncp_dev_ctx.caps[op].magic == UNCP_OP_CAP_MAGIC) {
            g_uncp_dev_ctx.caps_valid[op] = true;
        }
    }
    std::snprintf(g_uncp_dev_ctx.name, sizeof(g_uncp_dev_ctx.name), "UNCP0");
    std::snprintf(
        g_uncp_dev_ctx.description,
        sizeof(g_uncp_dev_ctx.description),
        "UNCP v0.3 (%s)",
        g_uncp_dev_ctx.identify.npu_name
    );

    std::memset(&g_uncp_buft, 0, sizeof(g_uncp_buft));
    g_uncp_buft.iface.get_name = uncp_buft_get_name;
    g_uncp_buft.iface.alloc_buffer = uncp_buft_alloc_buffer;
    g_uncp_buft.iface.get_alignment = uncp_buft_get_alignment;
    g_uncp_buft.iface.get_max_size = uncp_buft_get_max_size;
    g_uncp_buft.iface.get_alloc_size = uncp_buft_get_alloc_size;
    g_uncp_buft.iface.is_host = uncp_buft_is_host;
    g_uncp_buft.device = &g_uncp_dev;
    g_uncp_buft.context = &g_uncp_dev_ctx;

    std::memset(&g_uncp_dev, 0, sizeof(g_uncp_dev));
    g_uncp_dev.iface = g_uncp_dev_i;
    g_uncp_dev.reg = &g_uncp_reg;
    g_uncp_dev.context = &g_uncp_dev_ctx;

    std::memset(&g_uncp_reg, 0, sizeof(g_uncp_reg));
    g_uncp_reg.api_version = GGML_BACKEND_API_VERSION;
    g_uncp_reg.iface = g_uncp_reg_i;
    g_uncp_reg.context = &g_uncp_dev_ctx;

    g_uncp_initialized.store(true, std::memory_order_release);
}

}

ggml_backend_reg_t ggml_backend_uncp_reg(void) {
    uncp_ensure_init();
    if (!g_uncp_initialized.load(std::memory_order_acquire)) {
        return &g_uncp_empty_reg;
    }
    return &g_uncp_reg;
}

int ggml_backend_uncp_get_stats(ggml_backend_t backend, struct ggml_uncp_stats * out) {
    if (backend == nullptr || out == nullptr || backend->device != &g_uncp_dev || backend->context == nullptr) {
        return -1;
    }
    const auto * bc = static_cast<const ggml_uncp_backend_ctx *>(backend->context);
    *out = bc->stats;
    out->h2d_bytes = bc->dev_ctx->stats.h2d_bytes.load(std::memory_order_relaxed);
    out->d2h_bytes = bc->dev_ctx->stats.d2h_bytes.load(std::memory_order_relaxed);
    out->d2d_bytes = bc->dev_ctx->stats.d2d_bytes.load(std::memory_order_relaxed);
    out->rejected_ops = bc->dev_ctx->stats.rejected_ops.load(std::memory_order_relaxed);
    out->rejected_rope_mrope = bc->dev_ctx->stats.rejected_rope_mrope.load(std::memory_order_relaxed);
    out->rejected_rope_vision = bc->dev_ctx->stats.rejected_rope_vision.load(std::memory_order_relaxed);
    out->rejected_rope_partial_ext = bc->dev_ctx->stats.rejected_rope_partial_ext.load(std::memory_order_relaxed);
    out->rejected_rope_n_offs = bc->dev_ctx->stats.rejected_rope_n_offs.load(std::memory_order_relaxed);
    return 0;
}

int ggml_backend_uncp_reset_stats(ggml_backend_t backend) {
    if (backend == nullptr || backend->device != &g_uncp_dev || backend->context == nullptr) {
        return -1;
    }
    auto * bc = static_cast<ggml_uncp_backend_ctx *>(backend->context);
    std::memset(&bc->stats, 0, sizeof(bc->stats));
    bc->dev_ctx->stats.reset();
    return 0;
}

int ggml_backend_uncp_dump_stats(ggml_backend_t backend, const char * path) {
    struct ggml_uncp_stats st;
    if (path == nullptr || ggml_backend_uncp_get_stats(backend, &st) != 0) {
        return -1;
    }
    FILE * f = std::fopen(path, "w");
    if (f == nullptr) {
        return -1;
    }
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"total_compute_nodes\": %llu,\n", (unsigned long long)st.total_compute_nodes);
    std::fprintf(f, "  \"total_meta_nodes\": %llu,\n", (unsigned long long)st.total_meta_nodes);
    std::fprintf(f, "  \"h2d_bytes\": %llu,\n", (unsigned long long)st.h2d_bytes);
    std::fprintf(f, "  \"d2h_bytes\": %llu,\n", (unsigned long long)st.d2h_bytes);
    std::fprintf(f, "  \"d2d_bytes\": %llu,\n", (unsigned long long)st.d2d_bytes);
    std::fprintf(f, "  \"graph_compiles\": %llu,\n", (unsigned long long)st.graph_compiles);
    std::fprintf(f, "  \"graph_execs\": %llu,\n", (unsigned long long)st.graph_execs);
    std::fprintf(f, "  \"rejected_ops\": %llu,\n", (unsigned long long)st.rejected_ops);
    std::fprintf(f, "  \"rejected_rope_mrope\": %llu,\n", (unsigned long long)st.rejected_rope_mrope);
    std::fprintf(f, "  \"rejected_rope_vision\": %llu,\n", (unsigned long long)st.rejected_rope_vision);
    std::fprintf(f, "  \"rejected_rope_partial_ext\": %llu,\n", (unsigned long long)st.rejected_rope_partial_ext);
    std::fprintf(f, "  \"rejected_rope_n_offs\": %llu,\n", (unsigned long long)st.rejected_rope_n_offs);
    std::fprintf(f, "  \"op_counts\": {\n");
    bool first = true;
    for (int i = 0; i < GGML_OP_COUNT; ++i) {
        if (st.op_counts[i] > 0U) {
            std::fprintf(f, "%s    \"%s\": %llu", first ? "" : ",\n", ggml_op_name(static_cast<ggml_op>(i)), (unsigned long long)st.op_counts[i]);
            first = false;
        }
    }
    std::fprintf(f, "\n  }\n}\n");
    std::fclose(f);
    return 0;
}

/** @brief Release singleton UNCP context and device handle cleanly at library unload/exit. */
__attribute__((destructor))
static void uncp_plugin_cleanup(void) {
    std::lock_guard<std::mutex> lock(g_uncp_init_mutex);
    if (g_uncp_initialized.load(std::memory_order_relaxed) && g_uncp_dev_ctx.dev != nullptr) {
        if (g_uncp_dev_ctx.ctx_id != 0U) {
            (void)uncp_destroy_ctx(g_uncp_dev_ctx.dev, g_uncp_dev_ctx.ctx_id);
            g_uncp_dev_ctx.ctx_id = 0U;
        }
        uncp_close(g_uncp_dev_ctx.dev);
        g_uncp_dev_ctx.dev = nullptr;
        g_uncp_initialized.store(false, std::memory_order_release);
    }
}

GGML_BACKEND_DL_IMPL(ggml_backend_uncp_reg)
