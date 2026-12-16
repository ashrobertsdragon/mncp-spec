/**
 * @file uncp_ops.h
 * @brief C11 UNCP_LLM_V1 computational primitive and quantization kernels.
 */

#ifndef UNCP_OPS_H
#define UNCP_OPS_H

#include "uncp_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/** @brief Return true if dtype ID is defined in UNCP v0.2 (0..13). */
bool uncp_dtype_is_valid(uint8_t dt);

/** @brief Return true if dtype ID is block-packed (INT4, MXFP4, GGUF_*). */
bool uncp_dtype_is_block_quant(uint8_t dt);

/** @brief Return elements per storage block (1 for scalar, 2 for INT4, 32 or 256). */
uint32_t uncp_dtype_block_elems(uint8_t dt);

/** @brief Return bytes per storage block. */
uint32_t uncp_dtype_block_bytes(uint8_t dt);

/** @brief Compute overflow-safe byte size for a contiguous tensor of `elems`. */
bool uncp_tensor_byte_size(uint8_t dt, uint64_t elems, uint64_t *out_bytes);

/** @brief Query whether an (op, src_dt, dst_dt, wt_dt, acc_dt) tuple is supported. */
uint64_t uncp_query_op_support_mask(
    uint8_t opcode,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt
);

/** @brief Execute OP_GEMM / OP_GEMV core with optional bias pointer. */
int uncp_exec_gemm_core(
    const uint8_t *a_buf,
    uint64_t a_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    const uint8_t *bias_buf,
    uint64_t bias_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t wt_dt,
    uint8_t acc_dt,
    uint32_t alpha_bits,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_RMS_NORM core. */
int uncp_exec_rms_norm_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *w_buf,
    uint64_t w_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t rows,
    uint32_t hidden_dim,
    uint32_t eps_bits,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t w_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_LAYER_NORM core. */
int uncp_exec_layer_norm_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *w_buf,
    uint64_t w_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t rows,
    uint32_t hidden_dim,
    uint32_t eps_bits,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t w_dt,
    uint8_t b_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_ROPE core. */
int uncp_exec_rope_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *pos_buf,
    uint64_t pos_bytes,
    uint8_t pos_dt,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t theta_bits,
    uint32_t pos_offset,
    uint16_t rotary_dim,
    uint8_t dtype,
    uint8_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_ACT core (all 6 unary and binary-gated variants). */
int uncp_exec_act_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    const uint8_t *up_buf,
    uint64_t up_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t elem_count,
    uint32_t act_type,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_SOFTMAX core. */
int uncp_exec_softmax_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t rows,
    uint32_t cols,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_EMBED_LOOKUP core (supports quantized embedding tables). */
int uncp_exec_embed_lookup_core(
    const uint8_t *ids_buf,
    uint64_t ids_bytes,
    const uint8_t *table_buf,
    uint64_t table_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t num_tokens,
    uint32_t hidden_dim,
    uint32_t vocab_size,
    uint8_t ids_dt,
    uint8_t table_dt,
    uint8_t dst_dt,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_ELEMWISE core (contiguous or broadcasted). */
int uncp_exec_elemwise_core(
    const uint8_t *a_buf,
    uint64_t a_bytes,
    const uint8_t *b_buf,
    uint64_t b_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t elem_count,
    uint32_t subop,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t scalar_bits,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_QUANT_CAST core (scalar casts and block quant/dequant). */
int uncp_exec_quant_cast_core(
    const uint8_t *x_buf,
    uint64_t x_bytes,
    uint8_t *y_buf,
    uint64_t y_bytes,
    uint32_t elem_count,
    uint8_t src_dt,
    uint8_t dst_dt,
    uint32_t scale_bits,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_SDPA core (contiguous Q/K/V with optional causal & attn mask). */
int uncp_exec_sdpa_core(
    const uint8_t *q_buf,
    uint64_t q_bytes,
    const uint8_t *k_buf,
    uint64_t k_bytes,
    const uint8_t *v_buf,
    uint64_t v_bytes,
    const uint8_t *mask_buf,
    uint64_t mask_bytes,
    uint8_t *o_buf,
    uint64_t o_bytes,
    uint32_t batch,
    uint32_t q_len,
    uint32_t kv_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t qk_head_dim,
    uint32_t v_head_dim,
    uint32_t scale_bits,
    uint32_t seq_pos,
    uint8_t q_dt,
    uint8_t k_dt,
    uint8_t v_dt,
    uint8_t o_dt,
    uint32_t flags,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

/** @brief Execute OP_MOE_ROUTE core. */
int uncp_exec_moe_route_core(
    const uint8_t *logits_buf,
    uint64_t logits_bytes,
    uint8_t *weights_buf,
    uint64_t weights_bytes,
    uint8_t *indices_buf,
    uint64_t indices_bytes,
    uint32_t num_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t flags,
    uint32_t eps_bits,
    uint8_t logits_dt,
    uint8_t *out_sct,
    uint8_t *out_sc,
    uint8_t *out_dnr
);

#endif
