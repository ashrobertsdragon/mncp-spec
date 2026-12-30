// SPDX-License-Identifier: Apache-2.0 OR MIT
/**
 * @file uncp_abi.h
 * @brief Normative UNCP v0.3 C11 binary wire ABI definitions.
 */

#ifndef UNCP_ABI_H
#define UNCP_ABI_H

#ifdef __KERNEL__
#include <linux/stddef.h>
#include <linux/types.h>
#else
#include <stddef.h>
#include <stdint.h>
#endif

#define UNCP_PCIE_CLASS_ACCEL       0x120000U
#define UNCP_REF_VID                0x1D0FU
#define UNCP_REF_DID                0x0200U

#define UNCP_VSEC_EXT_CAP_ID        0x000BU
#define UNCP_VSEC_ID                0x554EU
#define UNCP_VSEC_REV               0x3U
#define UNCP_VSEC_LEN               0x018U
#define UNCP_VSEC_MAGIC             0x50434E55U
#define UNCP_SPEC_VERSION_0_2       0x00000200U
#define UNCP_SPEC_VERSION_0_3       0x00000300U
#define UNCP_GRAPH_MAGIC            0x47504355U
#define UNCP_KV_MAGIC               0x50564B55U
#define UNCP_OP_CAP_MAGIC           0x43504355U
#define UNCP_ROPE_SCALE_MAGIC       0x52504355U

#define UNCP_BAR0_MIN_SIZE          0x4000U

#define UNCP_REG_CAP                0x0000U
#define UNCP_REG_VS                 0x0008U
#define UNCP_REG_INTMS              0x000CU
#define UNCP_REG_INTMC              0x0010U
#define UNCP_REG_CC                 0x0014U
#define UNCP_REG_RSVD0              0x0018U
#define UNCP_REG_CSTS               0x001CU
#define UNCP_REG_NSSR               0x0020U
#define UNCP_REG_AQA                0x0024U
#define UNCP_REG_ASQ                0x0028U
#define UNCP_REG_ACQ                0x0030U
#define UNCP_REG_LINK_STAT          0x0038U
#define UNCP_REG_NPU_STAT           0x0040U
#define UNCP_REG_THERM              0x0044U
#define UNCP_REG_PWR_NOW            0x0048U
#define UNCP_REG_PWR_CAP            0x004CU
#define UNCP_REG_THROT_STAT         0x0050U
#define UNCP_REG_FAULT_CODE         0x0054U
#define UNCP_REG_DEV_GEN            0x0058U
#define UNCP_REG_DOORBELL_BASE      0x1000U

#define UNCP_CAP_ATOMIC_CQE16       (1ULL << 38)
#define UNCP_CAP_FLRS               (1ULL << 36)
#define UNCP_CAP_SRMS               (1ULL << 37)
#define UNCP_CAP_CQR                (1ULL << 16)

#define UNCP_CC_EN                  (1U << 0)
#define UNCP_CC_SHN_MASK            (3U << 14)
#define UNCP_CC_IOSQES_SHIFT        16U
#define UNCP_CC_IOCQES_SHIFT        20U
#define UNCP_CC_EN_ATOMIC_CQE16     (1U << 24)

#define UNCP_CSTS_RDY               (1U << 0)
#define UNCP_CSTS_CFS               (1U << 1)
#define UNCP_CSTS_SHST_COMPLETE     (2U << 2)
#define UNCP_CSTS_NPU_RDY           (1U << 4)
#define UNCP_CSTS_LINK_TUNNELED     (1U << 5)
#define UNCP_CSTS_SURPRISE_RST      (1U << 6)

#define UNCP_FAULT_NONE             0x0000U
#define UNCP_FAULT_NPU_WATCHDOG     0x0001U
#define UNCP_FAULT_ECC_UE           0x0002U
#define UNCP_FAULT_INVALID_DOORBELL 0x0003U
#define UNCP_FAULT_DMA_FATAL        0x0004U
#define UNCP_FAULT_AUX_PWR_LOSS     0x0005U
#define UNCP_NSSR_TRIGGER           0x50434E55U

#define UNCP_SGL_TYPE_DATA_BLOCK    0x0U
#define UNCP_SGL_TYPE_BIT_BUCKET    0x1U
#define UNCP_SGL_TYPE_SEGMENT       0x2U
#define UNCP_SGL_TYPE_LAST_SEGMENT  0x3U
#define UNCP_SGL_LAST_DESC          (1U << 3)
#define UNCP_SGL_TYPE_SHIFT         4U
#define UNCP_SGL_SUBTYPE_MASK       0x07U

#define UNCP_BRIDGE_CAP_DISCRETE_BRIDGE        (1U << 0)
#define UNCP_BRIDGE_CAP_SOCKETED_COMPUTE       (1U << 1)
#define UNCP_BRIDGE_CAP_PROFILE_LOAD_SUPPORTED (1U << 2)
#define UNCP_BRIDGE_CAP_INTERNAL_FABRIC_PCIE   (1U << 3)
#define UNCP_BRIDGE_CAP_SRAM_PINNING_SUPPORTED (1U << 4)
#define UNCP_BRIDGE_CAP_EXTERNAL_HOST_XPORT    (1U << 5)
#define UNCP_BRIDGE_CAP_FTZ_SUBNORMALS         (1U << 6)

#define UNCP_MEM_TYPE_UNKNOWN           0U
#define UNCP_MEM_TYPE_DDR5_RDIMM        1U
#define UNCP_MEM_TYPE_MRDIMM            2U
#define UNCP_MEM_TYPE_SOCAMM2_LP5X      3U
#define UNCP_MEM_TYPE_LPDDR5X_SOLDERED  4U
#define UNCP_MEM_TYPE_DDR5_UDIMM_CUDIMM 5U
#define UNCP_MEM_TYPE_HBM3_HBM3E        6U
#define UNCP_MEM_TYPE_HBM4              7U
#define UNCP_MEM_TYPE_GDDR6_GDDR7       8U
#define UNCP_MEM_TYPE_UNIFIED_SHARED    9U
#define UNCP_MEM_TYPE_SRAM_ONLY         10U
#define UNCP_MEM_TYPE_VENDOR_DEFINED    0xFFFFU

#define UNCP_COOLING_UNKNOWN        0U
#define UNCP_COOLING_AIR_OPEN       1U
#define UNCP_COOLING_AIR_DUCTED     2U
#define UNCP_COOLING_AIO_ONLY       3U
#define UNCP_COOLING_AIO_DUCTED     4U
#define UNCP_COOLING_PASSIVE        5U
#define UNCP_COOLING_DIRECT_LIQUID  6U
#define UNCP_COOLING_IMMERSION      7U

#define UNCP_AER_EVENT_THERMAL_THROTTLE 1U
#define UNCP_AER_EVENT_ECC_UE           2U
#define UNCP_AER_EVENT_AUX_PWR_FAULT    3U
#define UNCP_AER_EVENT_NPU_FAULT        4U
#define UNCP_AER_EVENT_LINK_DEGRADED    5U
#define UNCP_AER_EVENT_PROFILE_CHANGED  6U

#define UNCP_AER_SEV_INFO           0U
#define UNCP_AER_SEV_WARN           1U
#define UNCP_AER_SEV_CRITICAL       2U

#define UNCP_LOG_PAGE_ERROR         1U
#define UNCP_LOG_PAGE_THERMAL_PWR   2U

#define UNCP_VSEC_CAP_NATIVE_PCIE   (1U << 0)
#define UNCP_VSEC_CAP_TUNNELED_PCIE (1U << 1)
#define UNCP_VSEC_CAP_SURPRISE_SAFE (1U << 2)
#define UNCP_VSEC_CAP_FLR           (1U << 3)
#define UNCP_VSEC_CAP_COHERENT_EXT  (1U << 4)
#define UNCP_VSEC_CAP_INTEGRATED    (1U << 5)

#define UNCP_OP_ADMIN_IDENTIFY          0x00U
#define UNCP_OP_ADMIN_CREATE_CQ         0x01U
#define UNCP_OP_ADMIN_DELETE_CQ         0x02U
#define UNCP_OP_ADMIN_CREATE_SQ         0x03U
#define UNCP_OP_ADMIN_DELETE_SQ         0x04U
#define UNCP_OP_ADMIN_CREATE_CTX        0x05U
#define UNCP_OP_ADMIN_DESTROY_CTX       0x06U
#define UNCP_OP_ADMIN_ASYNC_EVENT_REQ   0x07U
#define UNCP_OP_ADMIN_PROFILE_LOAD      0x08U
#define UNCP_OP_ADMIN_SET_POWER_LIMIT   0x09U
#define UNCP_OP_ADMIN_GET_LOG_PAGE      0x0AU
#define UNCP_OP_ADMIN_ABORT             0x0BU
#define UNCP_OP_ADMIN_QUERY_OP_SUPPORT  0x0CU
#define UNCP_OP_ADMIN_QUERY_OP_CAPS     0x0DU

#define UNCP_OP_MEM_ALLOC               0x10U
#define UNCP_OP_MEM_FREE                0x11U
#define UNCP_OP_DMA_H2D                 0x12U
#define UNCP_OP_DMA_D2H                 0x13U
#define UNCP_OP_MEM_COPY_D2D            0x14U
#define UNCP_OP_MEM_FILL                0x15U

#define UNCP_OP_GEMM                    0x20U
#define UNCP_OP_GEMV                    0x21U
#define UNCP_OP_RMS_NORM                0x22U
#define UNCP_OP_LAYER_NORM              0x23U
#define UNCP_OP_ROPE                    0x24U
#define UNCP_OP_SDPA                    0x25U
#define UNCP_OP_ACT                     0x26U
#define UNCP_OP_SOFTMAX                 0x27U
#define UNCP_OP_EMBED_LOOKUP            0x28U
#define UNCP_OP_ELEMWISE                0x29U
#define UNCP_OP_MOE_ROUTE               0x2AU
#define UNCP_OP_QUANT_CAST              0x2BU
#define UNCP_OP_MOE_GROUPED_GEMM        0x2CU
#define UNCP_OP_MOE_COMBINE             0x2DU
#define UNCP_OP_TENSOR_CONCAT           0x2EU

#define UNCP_OP_GRAPH_COMPILE           0x30U
#define UNCP_OP_GRAPH_EXEC              0x31U
#define UNCP_OP_GRAPH_DESTROY           0x32U
#define UNCP_OP_FENCE                   0x33U
#define UNCP_OP_NOP                     0x34U

#define UNCP_SCT_GENERIC                0x0U
#define UNCP_SCT_CMD_SPEC               0x1U
#define UNCP_SCT_HW_MEDIA               0x2U

#define UNCP_SC_SUCCESS                 0x00U
#define UNCP_SC_INVALID_OPCODE          0x01U
#define UNCP_SC_INVALID_FIELD           0x02U
#define UNCP_SC_DATA_XFER_ERR           0x04U
#define UNCP_SC_ABORTED                 0x07U

#define UNCP_SC_UNSUPPORTED_OP          0x01U
#define UNCP_SC_OUT_OF_MEMORY           0x02U
#define UNCP_SC_HANDLE_BUSY             0x03U
#define UNCP_SC_BOUNDS_VIOLATION        0x04U
#define UNCP_SC_INVALID_CTX             0x05U
#define UNCP_SC_CRC_MISMATCH            0x06U
#define UNCP_SC_GRAPH_INVALID           0x07U
#define UNCP_SC_INVALID_HANDLE          0x08U
#define UNCP_SC_SGL_INVALID             0x09U

#define UNCP_SC_NPU_FAULT               0x01U
#define UNCP_SC_AUX_PWR_FAULT           0x02U

#define UNCP_DTYPE_FP32                 0U
#define UNCP_DTYPE_BF16                 1U
#define UNCP_DTYPE_FP16                 2U
#define UNCP_DTYPE_FP8_E4M3             3U
#define UNCP_DTYPE_FP8_E5M2             4U
#define UNCP_DTYPE_INT8                 5U
#define UNCP_DTYPE_INT4                 6U
#define UNCP_DTYPE_MXFP4                7U
#define UNCP_DTYPE_GGUF_Q4_K            8U
#define UNCP_DTYPE_GGUF_Q8_0            9U
#define UNCP_DTYPE_GGUF_Q6_K            10U
#define UNCP_DTYPE_GGUF_Q5_K            11U
#define UNCP_DTYPE_INT32                12U
#define UNCP_DTYPE_UINT32               13U

#define UNCP_SQE_FLAG_FENCE             (1U << 0)
#define UNCP_SQE_FLAG_SGL_IN_PARAM      (1U << 1)
#define UNCP_SQE_FLAG_SGL_PARAM         UNCP_SQE_FLAG_SGL_IN_PARAM
#define UNCP_SQE_FLAG_SRC_SGL           (1U << 2)
#define UNCP_SQE_FLAG_DST_SGL           (1U << 3)
#define UNCP_SQE_PRIO_SHIFT             4U
#define UNCP_SQE_PRIO_MASK              0x30U
#define UNCP_SQE_FLAG_RSVD_MASK         0xC0U

#define UNCP_GEMM_FLAG_TRANS_A          (1U << 0)
#define UNCP_GEMM_FLAG_TRANS_B          (1U << 1)
#define UNCP_GEMM_FLAG_HAS_BIAS         (1U << 2)
#define UNCP_GEMM_FLAG_SATURATE         (1U << 3)
#define UNCP_GEMM_FLAG_RSVD_MASK        0xFFFFFFF0U

#define UNCP_NORM_FLAG_NO_WEIGHT        (1U << 0)
#define UNCP_NORM_FLAG_UNIT_OFFSET      (1U << 1)
#define UNCP_NORM_FLAG_NO_BIAS          (1U << 1)
#define UNCP_NORM_FLAG_RSVD_MASK        0xFFFFFFFCU

#define UNCP_ROPE_FLAG_NEOX             (1U << 0)
#define UNCP_ROPE_FLAG_POS_IDS          (1U << 1)
#define UNCP_ROPE_FLAG_EXEC_SEQ_POS     (1U << 2)
#define UNCP_ROPE_FLAG_SCALED           (1U << 3)
#define UNCP_ROPE_FLAG_RSVD_MASK        0xF0U

#define UNCP_ROPE_SCALE_NONE            0U
#define UNCP_ROPE_SCALE_LINEAR          1U
#define UNCP_ROPE_SCALE_NTK             2U
#define UNCP_ROPE_SCALE_LLAMA3          3U
#define UNCP_ROPE_SCALE_YARN            4U
#define UNCP_ROPE_SCALE_FREQ_FACTORS    5U

#define UNCP_ROPE_CAP_NEOX              (1ULL << 0)
#define UNCP_ROPE_CAP_POS_IDS           (1ULL << 1)
#define UNCP_ROPE_CAP_EXEC_SEQ_POS      (1ULL << 2)
#define UNCP_ROPE_CAP_SCALE_LINEAR      (1ULL << 3)
#define UNCP_ROPE_CAP_SCALE_NTK         (1ULL << 4)
#define UNCP_ROPE_CAP_SCALE_LLAMA3      (1ULL << 5)
#define UNCP_ROPE_CAP_SCALE_YARN        (1ULL << 6)
#define UNCP_ROPE_CAP_SCALE_FREQ_FACTORS (1ULL << 7)

#define UNCP_SDPA_FLAG_CAUSAL           (1U << 0)
#define UNCP_SDPA_FLAG_PAGED_KV         (1U << 1)
#define UNCP_SDPA_FLAG_HAS_MASK         (1U << 2)
#define UNCP_SDPA_FLAG_RSVD_MASK        0xFFFFFFF8U

#define UNCP_ACT_SILU                   0U
#define UNCP_ACT_GELU_EXACT             1U
#define UNCP_ACT_GELU_TANH              2U
#define UNCP_ACT_RELU                   3U
#define UNCP_ACT_SWIGLU_GATED           4U
#define UNCP_ACT_GEGLU_GATED            5U

#define UNCP_SOFTMAX_FLAG_LOG           (1U << 0)
#define UNCP_SOFTMAX_FLAG_RSVD_MASK     0xFFFFFFFEU

#define UNCP_ELEM_ADD                   0U
#define UNCP_ELEM_SUB                   1U
#define UNCP_ELEM_MUL                   2U
#define UNCP_ELEM_SCALE                 3U
#define UNCP_ELEM_DIV                   4U
#define UNCP_ELEM_MAX                   5U
#define UNCP_ELEM_MIN                   6U

#define UNCP_MOE_FLAG_RENORM            (1U << 0)
#define UNCP_MOE_FLAG_SIGMOID           (1U << 1)
#define UNCP_MOE_FLAG_HAS_BIAS          (1U << 2)
#define UNCP_MOE_FLAG_RSVD_MASK         0xFFFFFFF8U

#define UNCP_GGEMM_FLAG_TRANS_A         UNCP_GEMM_FLAG_TRANS_A
#define UNCP_GGEMM_FLAG_TRANS_B         UNCP_GEMM_FLAG_TRANS_B
#define UNCP_GGEMM_FLAG_SATURATE        UNCP_GEMM_FLAG_SATURATE
#define UNCP_GGEMM_FLAG_FIXED_BATCH     (1U << 4)
#define UNCP_GGEMM_FLAG_INPUT_PER_TOPK  (1U << 5)
#define UNCP_GGEMM_FLAG_RSVD_MASK       0xFFFFFFC4U

#define UNCP_MOE_COMBINE_FLAG_ADD_SHARED (1U << 0)
#define UNCP_MOE_COMBINE_FLAG_RSVD_MASK  0xFFFFFFFEU

#define UNCP_TENSOR_ROLE_WEIGHT         0U
#define UNCP_TENSOR_ROLE_ACT            1U
#define UNCP_TENSOR_ROLE_INPUT          2U
#define UNCP_TENSOR_ROLE_OUTPUT         3U
#define UNCP_TENSOR_ROLE_KV_CACHE       4U
#define UNCP_TENSOR_ROLE_SCRATCH        5U

#define UNCP_TENSOR_FLAG_DYN_BIND       (1U << 0)
#define UNCP_TENSOR_FLAG_DYN_DIM_MASK   0x1EU
#define UNCP_TENSOR_FLAG_DYN_DIM(d)     (1U << (1U + (d)))
#define UNCP_TENSOR_FLAG_RSVD_MASK      0xE0U

#define UNCP_EXEC_FLAG_HETERO_BATCH     (1U << 0)
#define UNCP_EXEC_FLAG_RSVD_MASK        0xFFFFFFFEU

#define UNCP_KV_SEQ_FLAG_WRITE_NEW      (1U << 0)
#define UNCP_KV_SEQ_FLAG_RSVD_MASK      0xFFFFFFFEU

#define UNCP_QCAST_FLAG_SATURATE        (1U << 0)
#define UNCP_QCAST_FLAG_RSVD_MASK       0xFFFFFFFEU

/** @brief 24-byte PCIe Vendor-Specific Extended Capability (VSEC). */
struct uncp_vsec {
    uint16_t pcie_ext_cap_id;
    uint16_t cap_ver_next;
    uint32_t vsec_hdr;
    uint32_t magic;
    uint32_t spec_version;
    uint32_t bar_map;
    uint32_t transport_caps;
};
_Static_assert(sizeof(struct uncp_vsec) == 24, "uncp_vsec must be 24 bytes");

/** @brief 64-byte UNCP Submission Queue Entry (SQE). */
struct uncp_sqe {
    uint8_t  opcode;
    uint8_t  flags;
    uint16_t cid;
    uint32_t ctx_id;
    uint64_t dst_handle;
    uint64_t src_handle;
    uint64_t param_addr;
    uint64_t length;
    uint32_t cdw10;
    uint32_t cdw11;
    uint32_t cdw12;
    uint32_t cdw13;
    uint32_t cdw14;
    uint32_t cdw15;
};
_Static_assert(sizeof(struct uncp_sqe) == 64, "uncp_sqe must be 64 bytes");

/** @brief 16-byte UNCP Completion Queue Entry (CQE). */
struct uncp_cqe {
    uint64_t result;
    uint16_t sq_head;
    uint16_t sq_id;
    uint16_t cid;
    uint16_t status;
};
_Static_assert(sizeof(struct uncp_cqe) == 16, "uncp_cqe must be 16 bytes");

/** @brief 16-byte UNCP Scatter-Gather List Descriptor. */
struct uncp_sgl_desc {
    uint64_t addr;
    uint32_t length;
    uint8_t  reserved[3];
    uint8_t  type_sub;
};
_Static_assert(sizeof(struct uncp_sgl_desc) == 16, "uncp_sgl_desc must be 16 bytes");

/** @brief 4096-byte IDENTIFY Capability Descriptor. */
struct uncp_identify {
    uint16_t bridge_vid;
    uint16_t bridge_did;
    uint32_t bridge_fw_rev;
    uint32_t spec_version;
    uint32_t bridge_caps;
    uint32_t bridge_sram_bytes;
    uint8_t  max_host_link_gen;
    uint8_t  max_host_link_width;
    uint8_t  cur_host_link_gen;
    uint8_t  cur_host_link_width;
    uint8_t  internal_link_gen;
    uint8_t  internal_link_width;
    uint16_t max_io_queues;
    uint32_t max_queue_entries;
    char     bridge_name[64];
    uint8_t  rsvd_bridge[160];

    uint16_t npu_vid;
    uint16_t npu_did;
    uint32_t npu_rev;
    uint32_t active_profile_id;
    uint32_t active_profile_ver;
    uint32_t npu_sram_bytes;
    uint32_t npu_peak_tops_fp8;
    uint32_t npu_peak_tops_int4;
    uint32_t npu_vector_gops;
    uint32_t rsvd_npu0;
    char     npu_name[64];
    uint8_t  rsvd_npu1[156];

    uint64_t mem_total_bytes;
    uint64_t mem_avail_bytes;
    uint32_t mem_type;
    uint32_t mem_channels;
    uint32_t mem_bus_width_bits;
    uint32_t mem_ecc_flags;
    uint32_t mem_peak_bw_mbs;
    uint32_t mem_sustained_bw_mbs;
    uint32_t mem_min_alloc_align;
    uint32_t mem_max_handles;
    uint8_t  rsvd_mem[208];

    uint64_t dtype_mask;
    uint64_t op_profile_mask;
    uint64_t llm_v1_op_mask;
    uint32_t max_graph_nodes;
    uint32_t max_graph_tensors;
    uint32_t max_compiled_graphs;
    uint32_t max_tensor_rank;
    uint32_t max_ctx_count;
    uint32_t rsvd_comp0;
    uint8_t  rsvd_comp1[208];

    uint32_t nominal_tdp_mw;
    uint32_t max_tdp_mw;
    uint32_t min_tdp_mw;
    uint32_t pwr_caps_flags;
    uint8_t  npu_throttle_c;
    uint8_t  npu_crit_c;
    uint8_t  mem_throttle_c;
    uint8_t  mem_crit_c;
    uint8_t  vrm_throttle_c;
    uint8_t  vrm_crit_c;
    uint8_t  fan_count;
    uint8_t  cooling_type;
    uint8_t  rsvd_therm[232];

    uint8_t  rsvd_tail[2816];
};
_Static_assert(sizeof(struct uncp_identify) == 4096, "uncp_identify must be 4096 bytes");

/** @brief 32-byte Graph Header for OP_GRAPH_COMPILE. */
struct uncp_graph_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint32_t num_tensors;
    uint32_t num_nodes;
    uint32_t total_bytes;
    uint32_t crc32c;
    uint64_t reserved;
};
_Static_assert(sizeof(struct uncp_graph_hdr) == 32, "uncp_graph_hdr must be 32 bytes");

/** @brief 64-byte Tensor Descriptor for OP_GRAPH_COMPILE. */
struct uncp_tensor_desc {
    uint32_t tensor_id;
    uint8_t  dtype;
    uint8_t  rank;
    uint8_t  role;
    uint8_t  flags;
    uint64_t buf_handle;
    uint64_t byte_offset;
    uint64_t byte_size;
    uint32_t dims[4];
    uint32_t strides[4];
};
_Static_assert(sizeof(struct uncp_tensor_desc) == 64, "uncp_tensor_desc must be 64 bytes");

/** @brief 56-byte Graph Node Descriptor for OP_GRAPH_COMPILE. */
struct uncp_graph_node {
    uint8_t  opcode;
    uint8_t  flags;
    uint16_t num_inputs;
    uint16_t num_outputs;
    uint16_t reserved;
    uint32_t inputs[4];
    uint32_t outputs[2];
    uint32_t op_params[6];
};
_Static_assert(sizeof(struct uncp_graph_node) == 56, "uncp_graph_node must be 56 bytes");

/** @brief 32-byte Runtime Argument Header for OP_GRAPH_EXEC. */
struct uncp_graph_exec_args_hdr {
    uint32_t seq_pos;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t num_bindings;
    uint64_t kv_page_table_handle;
    uint32_t kv_page_table_bytes;
    uint32_t flags;
};
_Static_assert(sizeof(struct uncp_graph_exec_args_hdr) == 32, "uncp_graph_exec_args_hdr must be 32 bytes");

/** @brief 24-byte Dynamic Tensor Binding Entry for OP_GRAPH_EXEC. */
struct uncp_binding_entry {
    uint32_t tensor_id;
    uint32_t reserved;
    uint64_t buf_handle;
    uint64_t byte_offset;
};
_Static_assert(sizeof(struct uncp_binding_entry) == 24, "uncp_binding_entry must be 24 bytes");

/** @brief 16-byte Per-Sequence Execution Descriptor (EXEC_FLAG_HETERO_BATCH=1). */
struct uncp_seq_exec_desc {
    uint32_t seq_pos;
    uint32_t q_len;
    uint32_t kv_len;
    uint32_t flags;
};
_Static_assert(sizeof(struct uncp_seq_exec_desc) == 16, "uncp_seq_exec_desc must be 16 bytes");

/** @brief 32-byte Paged KV-Cache Page Table Header. */
struct uncp_kv_page_table_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t block_tokens;
    uint32_t num_seqs;
    uint32_t max_blocks_per_seq;
    uint64_t k_pool_handle;
    uint64_t v_pool_handle;
};
_Static_assert(sizeof(struct uncp_kv_page_table_hdr) == 32, "uncp_kv_page_table_hdr must be 32 bytes");

/** @brief 16-byte Per-Sequence KV Descriptor. */
struct uncp_kv_seq_desc {
    uint32_t seq_kv_len;
    uint32_t num_blocks;
    uint32_t block_table_offset;
    uint32_t flags;
};
_Static_assert(sizeof(struct uncp_kv_seq_desc) == 16, "uncp_kv_seq_desc must be 16 bytes");

/** @brief 32-byte Parameterized RoPE Scaling Descriptor (UNCP v0.3, graph-only). */
struct uncp_rope_scale_params {
    uint32_t magic;
    uint8_t  scaling_type;
    uint8_t  flags;
    uint16_t reserved0;
    float    factor;
    float    low_freq_factor;
    float    high_freq_factor;
    uint32_t orig_ctx_len;
    float    attn_factor;
    uint32_t reserved1;
};
_Static_assert(sizeof(struct uncp_rope_scale_params) == 32, "uncp_rope_scale_params must be 32 bytes");

/** @brief 256-byte Extensible Per-Operator Capability Descriptor (OP_ADMIN_QUERY_OP_CAPS). */
struct uncp_op_cap_desc {
    uint32_t magic;
    uint16_t struct_ver;
    uint16_t desc_bytes;
    uint8_t  opcode;
    uint8_t  supported;
    uint8_t  max_rank;
    uint8_t  layout_flags;
    uint32_t min_buf_align_bytes;
    uint32_t min_stride_align;
    uint32_t dynamic_cap_flags;
    uint32_t max_dims[4];
    uint32_t max_batch_size;
    uint32_t quant_block_mask;
    uint64_t src_dtype_mask;
    uint64_t dst_dtype_mask;
    uint64_t wt_dtype_mask;
    uint64_t accum_dtype_mask;
    uint64_t op_feature_flags;
    uint64_t reserved[21];
};
_Static_assert(sizeof(struct uncp_op_cap_desc) == 256, "uncp_op_cap_desc must be 256 bytes");

/** @brief Encode a 16-bit CQE status word from SCT, SC, phase, more, and DNR. */
static inline uint16_t uncp_encode_cqe_status(
    uint8_t sct,
    uint8_t sc,
    uint8_t phase,
    uint8_t more,
    uint8_t dnr
) {
    return (uint16_t)((phase & 0x1U)
                      | (((uint16_t)sc & 0xFFU) << 1U)
                      | (((uint16_t)sct & 0x7U) << 9U)
                      | (((uint16_t)more & 0x1U) << 14U)
                      | (((uint16_t)dnr & 0x1U) << 15U));
}

/** @brief Extract SCT from a 16-bit CQE status word. */
static inline uint8_t uncp_cqe_sct(uint16_t status) {
    return (uint8_t)((status >> 9U) & 0x7U);
}

/** @brief Extract SC from a 16-bit CQE status word. */
static inline uint8_t uncp_cqe_sc(uint16_t status) {
    return (uint8_t)((status >> 1U) & 0xFFU);
}

/** @brief Pack four dtypes into cdw13 for OP_GEMM / OP_GEMV / OP_MOE_GROUPED_GEMM. */
static inline uint32_t uncp_pack_gemm_dtypes(uint8_t src, uint8_t dst, uint8_t wt, uint8_t acc) {
    return (uint32_t)src
           | ((uint32_t)dst << 8U)
           | ((uint32_t)wt << 16U)
           | ((uint32_t)acc << 24U);
}

/** @brief Pack src and dst dtypes into a single cdw field. */
static inline uint32_t uncp_pack_2dt(uint8_t lo_dt, uint8_t hi_dt) {
    return (uint32_t)lo_dt | ((uint32_t)hi_dt << 8U);
}

/** @brief Pack queue ID and (depth - 1) into cdw10 for CREATE_SQ / CREATE_CQ. */
static inline uint32_t uncp_pack_q_cdw10(uint16_t qid, uint32_t depth) {
    return (uint32_t)qid | (((depth - 1U) & 0xFFFFU) << 16U);
}

/** @brief Pack fence_id and op (0=WAIT, 1=SIGNAL) into cdw10 for OP_FENCE. */
static inline uint32_t uncp_pack_fence_cdw10(uint16_t fence_id, uint8_t is_signal) {
    return (uint32_t)fence_id | (((uint32_t)(is_signal & 1U)) << 16U);
}

/** @brief Pack target SQID and CID into cdw10 for OP_ADMIN_ABORT. */
static inline uint32_t uncp_pack_abort_cdw10(uint16_t target_sqid, uint16_t target_cid) {
    return (uint32_t)target_sqid | ((uint32_t)target_cid << 16U);
}

/** @brief Pack AER event payload into 64-bit cqe.result. */
static inline uint64_t uncp_pack_aer_payload(uint8_t event_type, uint8_t severity, uint64_t info) {
    return (uint64_t)event_type
           | ((uint64_t)severity << 8U)
           | ((info & 0x0000FFFFFFFFFFFFULL) << 16U);
}

#endif
