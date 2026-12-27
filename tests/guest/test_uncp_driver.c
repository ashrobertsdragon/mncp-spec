/**
 * @file test_uncp_driver.c
 * @brief Static Linux 6.8 guest verification suite for the C2 UNCP DRM Accel driver.
 */

#define _GNU_SOURCE

#include <drm/drm.h>
#include <drm/uncp_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "uncp_abi.h"

#define ACCEL_DEV_PATH "/dev/accel/accel0"
#define MB_16          (16ULL * 1024ULL * 1024ULL)
#define MB_4           (4ULL * 1024ULL * 1024ULL)
#define MB_1           (1ULL * 1024ULL * 1024ULL)

/** @brief Print a fatal failure message and exit non-zero. */
static void fail_msg(const char *msg, int err) {
    fprintf(stderr, "TEST_FAIL: %s (errno=%d: %s)\n", msg, err, err ? strerror(err) : "none");
    fflush(stderr);
    exit(1);
}

/** @brief Deterministic CRC32C (Castagnoli) matching device/uncp_graph.c. */
static uint32_t crc32c_calc(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    size_t i;
    int b;
    for (i = 0U; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1U);
            crc = (crc >> 1U) ^ (0x82F63B78U & mask);
        }
    }
    return ~crc;
}

/** @brief Deterministic xorshift32 PRNG seeded with seed=2026. */
static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13U;
    x ^= x >> 17U;
    x ^= x << 5U;
    *state = x;
    return x;
}

/** @brief Helper to create and mmap a GEM shmem BO. */
static void create_mapped_bo(int fd, uint64_t size, uint32_t *out_handle, void **out_ptr) {
    struct drm_uncp_bo_create bc;
    struct drm_uncp_bo_mmap_offset mo;
    void *ptr;

    memset(&bc, 0, sizeof(bc));
    bc.size = size;
    if (ioctl(fd, DRM_IOCTL_UNCP_BO_CREATE, &bc) != 0) {
        fail_msg("BO_CREATE failed", errno);
    }
    memset(&mo, 0, sizeof(mo));
    mo.handle = bc.handle;
    if (ioctl(fd, DRM_IOCTL_UNCP_BO_MMAP_OFFSET, &mo) != 0) {
        fail_msg("BO_MMAP_OFFSET failed", errno);
    }
    ptr = mmap(NULL, (size_t)bc.aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)mo.offset);
    if (ptr == MAP_FAILED) {
        fail_msg("mmap GEM BO failed", errno);
    }
    *out_handle = bc.handle;
    *out_ptr = ptr;
}

/** @brief Helper to close a GEM handle via DRM_IOCTL_GEM_CLOSE. */
static void close_bo(int fd, uint32_t handle, void *ptr, uint64_t size) {
    struct drm_gem_close gc;
    if (ptr != NULL) {
        munmap(ptr, (size_t)size);
    }
    memset(&gc, 0, sizeof(gc));
    gc.handle = handle;
    (void)ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
}

/** @brief Helper to create a UNCP context. */
static uint32_t create_ctx(int fd) {
    struct drm_uncp_ctx_create cc;
    memset(&cc, 0, sizeof(cc));
    if (ioctl(fd, DRM_IOCTL_UNCP_CTX_CREATE, &cc) != 0) {
        fail_msg("CTX_CREATE failed", errno);
    }
    return cc.ctx_id;
}

/** @brief Helper to destroy a UNCP context. */
static void destroy_ctx(int fd, uint32_t ctx_id) {
    struct drm_uncp_ctx_destroy cd;
    memset(&cd, 0, sizeof(cd));
    cd.ctx_id = ctx_id;
    if (ioctl(fd, DRM_IOCTL_UNCP_CTX_DESTROY, &cd) != 0) {
        fail_msg("CTX_DESTROY failed", errno);
    }
}

/** @brief Submit a raw SQE via DRM_UNCP_SUBMIT. */
static int submit_sqe(
    int fd,
    const struct uncp_sqe *sqe,
    uint32_t bo_handle,
    uint64_t bo_offset,
    uint32_t out_syncobj,
    struct drm_uncp_submit *out_sub
) {
    struct drm_uncp_submit sub;
    memset(&sub, 0, sizeof(sub));
    memcpy(sub.sqe, sqe, sizeof(*sqe));
    sub.bo_handle = bo_handle;
    sub.bo_offset = bo_offset;
    sub.out_syncobj = out_syncobj;
    sub.timeout_ms = 10000U;
    int rc = ioctl(fd, DRM_IOCTL_UNCP_SUBMIT, &sub);
    if (out_sub != NULL) {
        *out_sub = sub;
    }
    return rc;
}

/** @brief Allocate device-resident memory in ctx_id. */
static uint64_t dev_mem_alloc(int fd, uint32_t ctx_id, uint64_t size) {
    struct uncp_sqe sqe;
    struct drm_uncp_submit sub;
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.ctx_id = ctx_id;
    sqe.length = size;
    sqe.cdw10 = 4096U;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) != 0) {
        fail_msg("OP_MEM_ALLOC failed", errno);
    }
    return sub.out_result;
}

/** @brief Build a minimal valid 1-node SILU graph DAG targeting h_x -> h_y (16 FP32 elements). */
static size_t build_silu_dag(uint8_t *buf, uint64_t h_x, uint64_t h_y) {
    struct uncp_graph_hdr hdr;
    struct uncp_tensor_desc tds[2];
    struct uncp_graph_node node;
    size_t total = sizeof(hdr) + sizeof(tds) + sizeof(node);

    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = UNCP_GRAPH_MAGIC;
    hdr.version = 0x0002U;
    hdr.num_tensors = 2U;
    hdr.num_nodes = 1U;
    hdr.total_bytes = (uint32_t)total;

    memset(tds, 0, sizeof(tds));
    tds[0].tensor_id = 0U;
    tds[0].dtype = UNCP_DTYPE_FP32;
    tds[0].rank = 1U;
    tds[0].role = UNCP_TENSOR_ROLE_INPUT;
    tds[0].buf_handle = h_x;
    tds[0].byte_size = 64ULL;
    tds[0].dims[0] = 16U;
    tds[0].strides[0] = 4U;

    tds[1].tensor_id = 1U;
    tds[1].dtype = UNCP_DTYPE_FP32;
    tds[1].rank = 1U;
    tds[1].role = UNCP_TENSOR_ROLE_OUTPUT;
    tds[1].buf_handle = h_y;
    tds[1].byte_size = 64ULL;
    tds[1].dims[0] = 16U;
    tds[1].strides[0] = 4U;

    memset(&node, 0, sizeof(node));
    node.opcode = UNCP_OP_ACT;
    node.num_inputs = 1U;
    node.num_outputs = 1U;
    node.inputs[0] = 0U;
    node.outputs[0] = 1U;
    node.op_params[0] = UNCP_ACT_SILU;

    memcpy(buf, &hdr, sizeof(hdr));
    memcpy(buf + sizeof(hdr), tds, sizeof(tds));
    memcpy(buf + sizeof(hdr) + sizeof(tds), &node, sizeof(node));
    hdr.crc32c = crc32c_calc(buf + sizeof(hdr), total - sizeof(hdr));
    memcpy(buf, &hdr, sizeof(hdr));
    return total;
}

/** @brief Run full IOMMU driver suite: info, CAPS, GEM mmap, GEMM, syncobj, 16MB, isolation, negative security. */
static void run_driver_suite(void) {
    int fd = open(ACCEL_DEV_PATH, O_RDWR);
    int fd2;
    struct drm_uncp_get_info info;
    struct uncp_identify id;
    struct drm_uncp_query_op_caps qc;
    struct uncp_op_cap_desc cap;
    struct drm_syncobj_create sc;
    struct drm_syncobj_wait sw;
    struct drm_syncobj_destroy sd;
    struct drm_uncp_wait wr;
    struct uncp_sqe sqe;
    struct drm_uncp_submit sub;
    uint32_t bo_a, bo_b, bo_y, bo_big_in, bo_big_out;
    void *ptr_a, *ptr_b, *ptr_y, *ptr_big_in, *ptr_big_out;
    uint32_t ctx, ctx2;
    uint64_t h_a, h_b, h_y, h_big;
    float a_vals[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float b_vals[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float exp_y[4] = {50.0f, 60.0f, 114.0f, 140.0f};
    float got_y[4];
    uint32_t *w_in, *w_out;
    uint32_t alpha_bits;
    uint64_t sync_handles[1];
    size_t i;

    if (fd < 0) {
        fail_msg("open accel0 failed", errno);
    }

    memset(&info, 0, sizeof(info));
    memset(&id, 0, sizeof(id));
    info.identify_ptr = (uint64_t)(uintptr_t)&id;
    if (ioctl(fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
        fail_msg("GET_INFO failed", errno);
    }
    if (info.spec_version != UNCP_SPEC_VERSION_0_3 || info.max_sgl_descs != 1024U) {
        fail_msg("GET_INFO version/max_sgl mismatch", 0);
    }
    if (id.spec_version != UNCP_SPEC_VERSION_0_3 || id.mem_total_bytes != 64ULL * MB_1) {
        fail_msg("IDENTIFY spec/mem mismatch", 0);
    }

    memset(&qc, 0, sizeof(qc));
    qc.opcode = UNCP_OP_ROPE;
    if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_CAPS, &qc) != 0) {
        fail_msg("QUERY_OP_CAPS failed", errno);
    }
    memcpy(&cap, qc.desc, sizeof(cap));
    if (cap.magic != UNCP_OP_CAP_MAGIC || cap.supported != 2U || cap.op_feature_flags != 0xFFULL) {
        fail_msg("QUERY_OP_CAPS(OP_ROPE) mismatch", 0);
    }

    {
        struct drm_uncp_query_op_support qs;
        memset(&qs, 0, sizeof(qs));
        qs.opcode = UNCP_OP_GEMM;
        qs.src_dt = UNCP_DTYPE_FP32;
        qs.dst_dt = UNCP_DTYPE_FP32;
        qs.wt_dt = UNCP_DTYPE_FP32;
        qs.acc_dt = UNCP_DTYPE_FP32;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) != 0 || qs.out_mask != 0x0BULL) {
            fail_msg("QUERY_OP_SUPPORT(GEMM) mismatch", errno);
        }
        qs.opcode = UNCP_OP_SDPA;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) != 0 || qs.out_mask != 0x1BULL) {
            fail_msg("QUERY_OP_SUPPORT(SDPA) mismatch", errno);
        }
        qs.opcode = UNCP_OP_ROPE;
        qs.wt_dt = UNCP_DTYPE_INT32;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) != 0 || qs.out_mask != 0x0BULL) {
            fail_msg("QUERY_OP_SUPPORT(ROPE) mismatch", errno);
        }
        qs.opcode = UNCP_OP_GEMM;
        qs.wt_dt = UNCP_DTYPE_GGUF_Q8_0;
        qs.op_flags = 0U;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) != 0 || qs.out_mask != 0ULL) {
            fail_msg("QUERY_OP_SUPPORT(GEMM Q8 no TRANS_B) mismatch", errno);
        }
        qs.op_flags = UNCP_GEMM_FLAG_TRANS_B;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) != 0 || qs.out_mask != 0x0BULL) {
            fail_msg("QUERY_OP_SUPPORT(GEMM Q8 TRANS_B) mismatch", errno);
        }
        qs.pad[0] = 1U;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) == 0 || errno != EINVAL) {
            fail_msg("QUERY_OP_SUPPORT non-zero pad not rejected", errno);
        }
        qs.pad[0] = 0U;
        qs.reserved = 1U;
        if (ioctl(fd, DRM_IOCTL_UNCP_QUERY_OP_SUPPORT, &qs) == 0 || errno != EINVAL) {
            fail_msg("QUERY_OP_SUPPORT non-zero reserved not rejected", errno);
        }
    }

    ctx = create_ctx(fd);
    create_mapped_bo(fd, 4096ULL, &bo_a, &ptr_a);
    create_mapped_bo(fd, 4096ULL, &bo_b, &ptr_b);
    create_mapped_bo(fd, 4096ULL, &bo_y, &ptr_y);
    memcpy(ptr_a, a_vals, sizeof(a_vals));
    memcpy(ptr_b, b_vals, sizeof(b_vals));

    h_a = dev_mem_alloc(fd, ctx, 4096ULL);
    h_b = dev_mem_alloc(fd, ctx, 4096ULL);
    h_y = dev_mem_alloc(fd, ctx, 4096ULL);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx;
    sqe.dst_handle = h_a;
    sqe.length = sizeof(a_vals);
    if (submit_sqe(fd, &sqe, bo_a, 0ULL, 0U, &sub) != 0) {
        fail_msg("DMA_H2D A failed", errno);
    }

    sqe.dst_handle = h_b;
    sqe.length = sizeof(b_vals);
    if (submit_sqe(fd, &sqe, bo_b, 0ULL, 0U, &sub) != 0) {
        fail_msg("DMA_H2D B failed", errno);
    }

    memset(&sc, 0, sizeof(sc));
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) != 0) {
        fail_msg("SYNCOBJ_CREATE failed", errno);
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GEMM;
    sqe.ctx_id = ctx;
    sqe.dst_handle = h_y;
    sqe.src_handle = h_a;
    sqe.param_addr = h_b;
    sqe.cdw10 = 2U;
    sqe.cdw11 = 2U;
    sqe.cdw12 = 4U;
    sqe.cdw13 = uncp_pack_gemm_dtypes(UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32, UNCP_DTYPE_FP32);
    {
        float alpha = 1.0f;
        memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    }
    sqe.cdw14 = alpha_bits;
    sqe.cdw15 = 0U;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, sc.handle, &sub) != 0) {
        fail_msg("OP_GEMM failed", errno);
    }

    sync_handles[0] = sc.handle;
    memset(&sw, 0, sizeof(sw));
    sw.handles = (uint64_t)(uintptr_t)sync_handles;
    sw.count_handles = 1U;
    sw.timeout_nsec = 5000000000LL;
    sw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) != 0) {
        fail_msg("SYNCOBJ_WAIT failed", errno);
    }

    memset(&wr, 0, sizeof(wr));
    wr.seq = sub.out_seq;
    wr.timeout_ms = 5000U;
    if (ioctl(fd, DRM_IOCTL_UNCP_WAIT, &wr) != 0) {
        fail_msg("DRM_UNCP_WAIT failed", errno);
    }

    memset(&sd, 0, sizeof(sd));
    sd.handle = sc.handle;
    (void)ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_D2H;
    sqe.ctx_id = ctx;
    sqe.src_handle = h_y;
    sqe.length = sizeof(got_y);
    if (submit_sqe(fd, &sqe, bo_y, 0ULL, 0U, &sub) != 0) {
        fail_msg("DMA_D2H Y failed", errno);
    }
    memcpy(got_y, ptr_y, sizeof(got_y));
    for (i = 0U; i < 4U; ++i) {
        if (got_y[i] != exp_y[i]) {
            fprintf(stderr, "GEMM mismatch idx=%zu got=%f exp=%f\n", i, got_y[i], exp_y[i]);
            fail_msg("GEMM FP32 parity failed", 0);
        }
    }

    create_mapped_bo(fd, MB_16, &bo_big_in, &ptr_big_in);
    create_mapped_bo(fd, MB_16, &bo_big_out, &ptr_big_out);
    w_in = (uint32_t *)ptr_big_in;
    w_out = (uint32_t *)ptr_big_out;
    for (i = 0U; i < MB_16 / 4ULL; ++i) {
        w_in[i] = (uint32_t)(i * 2654435761U) ^ 0xA5A55A5AU;
    }
    h_big = dev_mem_alloc(fd, ctx, MB_16);
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx;
    sqe.dst_handle = h_big;
    sqe.length = MB_16;
    if (submit_sqe(fd, &sqe, bo_big_in, 0ULL, 0U, &sub) != 0) {
        fail_msg("16MB IOMMU H2D failed", errno);
    }
    printf("IOMMU_16MB_H2D_CHUNKS=%u\n", sub.chunks_used);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_D2H;
    sqe.ctx_id = ctx;
    sqe.src_handle = h_big;
    sqe.length = MB_16;
    if (submit_sqe(fd, &sqe, bo_big_out, 0ULL, 0U, &sub) != 0) {
        fail_msg("16MB IOMMU D2H failed", errno);
    }
    if (memcmp(w_in, w_out, (size_t)MB_16) != 0) {
        fail_msg("16MB IOMMU round-trip mismatch", 0);
    }

    fd2 = open(ACCEL_DEV_PATH, O_RDWR);
    if (fd2 < 0) {
        fail_msg("open fd2 failed", errno);
    }
    ctx2 = create_ctx(fd2);
    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.ctx_id = ctx;
    sqe.length = 4096ULL;
    if (submit_sqe(fd2, &sqe, 0U, 0ULL, 0U, &sub) == 0 || errno != EPERM) {
        fail_msg("cross-FD submit was not rejected with EPERM", errno);
    }
    {
        struct drm_uncp_ctx_destroy cd;
        memset(&cd, 0, sizeof(cd));
        cd.ctx_id = ctx;
        if (ioctl(fd2, DRM_IOCTL_UNCP_CTX_DESTROY, &cd) == 0 || errno != EPERM) {
            fail_msg("cross-FD ctx_destroy was not rejected with EPERM", errno);
        }
    }
    destroy_ctx(fd2, ctx2);
    close(fd2);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_ADMIN_IDENTIFY;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("forged Admin opcode 0x00 not rejected", errno);
    }
    sqe.opcode = UNCP_OP_ADMIN_CREATE_CTX;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("forged Admin opcode 0x05 not rejected", errno);
    }
    sqe.opcode = UNCP_OP_ADMIN_QUERY_OP_CAPS;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("forged Admin opcode 0x0D not rejected", errno);
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_MEM_ALLOC;
    sqe.ctx_id = 0xDEADU;
    sqe.length = 4096ULL;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) == 0 || errno != ENOENT) {
        fail_msg("forged ctx_id not rejected with ENOENT", errno);
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx;
    sqe.dst_handle = h_a;
    sqe.length = 4096ULL;
    if (submit_sqe(fd, &sqe, bo_a, 4096ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("offset+len > bo_size not rejected", errno);
    }

    if (submit_sqe(fd, &sqe, bo_a, UINT64_MAX - 16ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("UINT64_MAX bo_offset overflow not rejected", errno);
    }

    sqe.param_addr = UINT64_MAX - 16ULL;
    if (submit_sqe(fd, &sqe, bo_a, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("UINT64_MAX param_addr overflow not rejected", errno);
    }

    sqe.param_addr = 0ULL;
    sqe.flags = UNCP_SQE_FLAG_SRC_SGL;
    if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("raw SRC_SGL with bo_handle=0 not rejected", errno);
    }

    sqe.flags = 0U;
    if (submit_sqe(fd, &sqe, 99999U, 0ULL, 0U, &sub) == 0 || errno != ENOENT) {
        fail_msg("invalid bo_handle not rejected with ENOENT", errno);
    }

    if (submit_sqe(fd, &sqe, bo_a, 0ULL, 99999U, &sub) == 0 || errno != ENOENT) {
        fail_msg("invalid out_syncobj not rejected with ENOENT", errno);
    }

    {
        struct drm_uncp_bo_create bc;
        memset(&bc, 0, sizeof(bc));
        bc.size = 0ULL;
        if (ioctl(fd, DRM_IOCTL_UNCP_BO_CREATE, &bc) == 0 || errno != EINVAL) {
            fail_msg("zero-size BO_CREATE not rejected", errno);
        }
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_GEMM;
    sqe.ctx_id = ctx;
    if (submit_sqe(fd, &sqe, bo_a, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("non-DMA opcode with bo_handle != 0 not rejected", errno);
    }

    {
        struct drm_uncp_submit bad_sub;
        memset(&bad_sub, 0, sizeof(bad_sub));
        sqe.opcode = UNCP_OP_NOP;
        memcpy(bad_sub.sqe, &sqe, sizeof(sqe));
        bad_sub.flags = 1U;
        if (ioctl(fd, DRM_IOCTL_UNCP_SUBMIT, &bad_sub) == 0 || errno != EINVAL) {
            fail_msg("unsupported submit flag=1 not rejected", errno);
        }
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx;
    sqe.dst_handle = h_a;
    sqe.length = 0ULL;
    if (submit_sqe(fd, &sqe, bo_a, 0ULL, 0U, &sub) == 0 || errno != EINVAL) {
        fail_msg("length==0 DMA with bo_handle != 0 not rejected", errno);
    }

    {
        pid_t w0, w1;
        int st0 = 0, st1 = 0;
        w0 = fork();
        if (w0 == 0) {
            int f = open(ACCEL_DEV_PATH, O_RDWR);
            struct drm_syncobj_create wsc;
            struct drm_syncobj_wait wsw;
            struct drm_syncobj_destroy wsd;
            struct uncp_sqe wsqe;
            struct drm_uncp_submit wsub;
            uint64_t sh[1];
            uint64_t prev_seq = 0ULL;
            int k;
            if (f < 0) _exit(1);
            memset(&wsc, 0, sizeof(wsc));
            if (ioctl(f, DRM_IOCTL_SYNCOBJ_CREATE, &wsc) != 0) _exit(2);
            sh[0] = wsc.handle;
            for (k = 0; k < 20; ++k) {
                memset(&wsqe, 0, sizeof(wsqe));
                wsqe.opcode = UNCP_OP_NOP;
                wsqe.cdw10 = (uint32_t)k;
                if (submit_sqe(f, &wsqe, 0U, 0ULL, wsc.handle, &wsub) != 0) _exit(3);
                if (wsub.out_seq <= prev_seq) _exit(4);
                prev_seq = wsub.out_seq;
                memset(&wsw, 0, sizeof(wsw));
                wsw.handles = (uint64_t)(uintptr_t)sh;
                wsw.count_handles = 1U;
                wsw.timeout_nsec = 5000000000LL;
                wsw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
                if (ioctl(f, DRM_IOCTL_SYNCOBJ_WAIT, &wsw) != 0) _exit(5);
            }
            memset(&wsd, 0, sizeof(wsd));
            wsd.handle = wsc.handle;
            (void)ioctl(f, DRM_IOCTL_SYNCOBJ_DESTROY, &wsd);
            close(f);
            _exit(0);
        }
        w1 = fork();
        if (w1 == 0) {
            int f = open(ACCEL_DEV_PATH, O_RDWR);
            struct drm_syncobj_create wsc;
            struct drm_syncobj_wait wsw;
            struct drm_syncobj_destroy wsd;
            struct uncp_sqe wsqe;
            struct drm_uncp_submit wsub;
            uint64_t sh[1];
            uint64_t prev_seq = 0ULL;
            int k;
            if (f < 0) _exit(1);
            memset(&wsc, 0, sizeof(wsc));
            if (ioctl(f, DRM_IOCTL_SYNCOBJ_CREATE, &wsc) != 0) _exit(2);
            sh[0] = wsc.handle;
            for (k = 0; k < 20; ++k) {
                memset(&wsqe, 0, sizeof(wsqe));
                wsqe.opcode = UNCP_OP_NOP;
                wsqe.cdw10 = (uint32_t)(100 + k);
                if (submit_sqe(f, &wsqe, 0U, 0ULL, wsc.handle, &wsub) != 0) _exit(3);
                if (wsub.out_seq <= prev_seq) _exit(4);
                prev_seq = wsub.out_seq;
                memset(&wsw, 0, sizeof(wsw));
                wsw.handles = (uint64_t)(uintptr_t)sh;
                wsw.count_handles = 1U;
                wsw.timeout_nsec = 5000000000LL;
                wsw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
                if (ioctl(f, DRM_IOCTL_SYNCOBJ_WAIT, &wsw) != 0) _exit(5);
            }
            memset(&wsd, 0, sizeof(wsd));
            wsd.handle = wsc.handle;
            (void)ioctl(f, DRM_IOCTL_SYNCOBJ_DESTROY, &wsd);
            close(f);
            _exit(0);
        }
        waitpid(w0, &st0, 0);
        waitpid(w1, &st1, 0);
        if (!WIFEXITED(st0) || WEXITSTATUS(st0) != 0 || !WIFEXITED(st1) || WEXITSTATUS(st1) != 0) {
            fail_msg("concurrent dual-process submit/syncobj stress failed", 0);
        }
    }

    close_bo(fd, bo_a, ptr_a, 4096ULL);
    close_bo(fd, bo_b, ptr_b, 4096ULL);
    close_bo(fd, bo_y, ptr_y, 4096ULL);
    close_bo(fd, bo_big_in, ptr_big_in, MB_16);
    close_bo(fd, bo_big_out, ptr_big_out, MB_16);
    destroy_ctx(fd, ctx);

    memset(&info, 0, sizeof(info));
    memset(&id, 0, sizeof(id));
    info.identify_ptr = (uint64_t)(uintptr_t)&id;
    if (ioctl(fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
        fail_msg("final GET_INFO failed", errno);
    }
    printf("DRIVER_SUITE_STATS irqs=%llu chunks=%llu active_ctxs=%u active_dma=%u mem_avail=%llu mem_total=%llu\n",
           (unsigned long long)info.irq_count,
           (unsigned long long)info.sgl_chunks_submitted,
           info.active_contexts,
           info.active_dma_mappings,
           (unsigned long long)id.mem_avail_bytes,
           (unsigned long long)id.mem_total_bytes);
    if (info.irq_count == 0ULL || info.active_contexts != 0U || info.active_dma_mappings != 0U) {
        fail_msg("post-suite IRQ/context/DMA accounting invalid", 0);
    }
    if (id.mem_avail_bytes != id.mem_total_bytes) {
        fail_msg("device RAM leaked after CTX_DESTROY", 0);
    }
    close(fd);
    printf("TEST_MODE_PASS=driver_suite\n");
}

/** @brief Read MemFree in KiB from /proc/meminfo. */
static uint64_t read_memfree_kb(void) {
    FILE *fp = fopen("/proc/meminfo", "r");
    char line[128];
    uint64_t kb = 0ULL;
    if (fp == NULL) {
        fail_msg("open /proc/meminfo failed", errno);
    }
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        if (sscanf(line, "MemFree: %llu kB", (unsigned long long *)&kb) == 1) {
            break;
        }
    }
    fclose(fp);
    if (kb == 0ULL) {
        fail_msg("could not parse MemFree from /proc/meminfo", 0);
    }
    return kb;
}

/** @brief Run non-IOMMU 16MB SGL chunking and mid-chunk failure abort verification. */
static void run_sgl_chunk_native(void) {
    int fd = open(ACCEL_DEV_PATH, O_RDWR);
    struct drm_uncp_get_info info;
    struct uncp_sqe sqe;
    struct drm_uncp_submit sub;
    uint32_t bo_in, bo_out, ctx;
    uint32_t bo_drain = 0U;
    void *ptr_in, *ptr_out;
    void *ptr_drain = NULL;
    void *filler, *frag;
    uint32_t *w_in, *w_out;
    uint64_t h_16, h_6;
    uint32_t h2d_chunks, d2h_chunks, fail_chunks;
    uint64_t free_mb = read_memfree_kb() / 1024ULL;
    uint64_t frag_mb = 416ULL;
    uint64_t target_mb = free_mb > 64ULL ? (free_mb - 32ULL) : 256ULL;
    uint64_t filler_mb = target_mb > (frag_mb + 64ULL) ? (target_mb - frag_mb) : 64ULL;
    size_t filler_bytes = (size_t)(filler_mb * MB_1);
    size_t frag_bytes = (size_t)(frag_mb * MB_1);
    FILE *wbf;
    size_t p;
    size_t i;

    if (fd < 0) {
        fail_msg("open accel0 failed", errno);
    }
    wbf = fopen("/proc/sys/vm/watermark_boost_factor", "w");
    if (wbf != NULL) {
        (void)fputs("0\n", wbf);
        (void)fclose(wbf);
    }
    filler = mmap(NULL, filler_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (filler == MAP_FAILED) {
        fail_msg("mmap filler arena failed", errno);
    }
    for (p = 0U; p < filler_bytes / 4096ULL; ++p) {
        ((volatile uint8_t *)filler)[p * 4096ULL] = (uint8_t)(p & 0xFFU);
    }

    frag = mmap(NULL, frag_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (frag == MAP_FAILED) {
        fail_msg("mmap fragmentation arena failed", errno);
    }
    for (p = 0U; p < frag_bytes / 4096ULL; ++p) {
        ((volatile uint8_t *)frag)[p * 4096ULL] = (uint8_t)(p & 0xFFU);
    }
    for (p = 0U; p < frag_bytes / 4096ULL; p += 2U) {
        if (munmap((uint8_t *)frag + p * 4096ULL, 4096ULL) != 0) {
            fail_msg("munmap even page failed", errno);
        }
    }

    ctx = create_ctx(fd);
    create_mapped_bo(fd, 48ULL * MB_1, &bo_drain, &ptr_drain);
    create_mapped_bo(fd, MB_16, &bo_in, &ptr_in);
    create_mapped_bo(fd, MB_16, &bo_out, &ptr_out);
    close_bo(fd, bo_drain, ptr_drain, 48ULL * MB_1);
    (void)munmap(filler, filler_bytes);
    (void)munmap(frag, frag_bytes);

    w_in = (uint32_t *)ptr_in;
    w_out = (uint32_t *)ptr_out;
    for (i = 0U; i < MB_16 / 4ULL; ++i) {
        w_in[i] = (uint32_t)(i * 1103515245U + 12345U);
    }
    h_16 = dev_mem_alloc(fd, ctx, MB_16);
    h_6 = dev_mem_alloc(fd, ctx, 6ULL * MB_1);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_H2D;
    sqe.ctx_id = ctx;
    sqe.dst_handle = h_16;
    sqe.length = MB_16;
    if (submit_sqe(fd, &sqe, bo_in, 0ULL, 0U, &sub) != 0) {
        fail_msg("native 16MB H2D failed", errno);
    }
    h2d_chunks = sub.chunks_used;
    printf("NATIVE_16MB_H2D_CHUNKS=%u\n", h2d_chunks);
    if (h2d_chunks < 2U) {
        fail_msg("expected >=2 SGL chunks for fragmented 16MB H2D", 0);
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_D2H;
    sqe.ctx_id = ctx;
    sqe.src_handle = h_16;
    sqe.length = MB_16;
    if (submit_sqe(fd, &sqe, bo_out, 0ULL, 0U, &sub) != 0) {
        fail_msg("native 16MB D2H failed", errno);
    }
    d2h_chunks = sub.chunks_used;
    printf("NATIVE_16MB_D2H_CHUNKS=%u\n", d2h_chunks);
    if (d2h_chunks < 2U) {
        fail_msg("expected >=2 SGL chunks for fragmented 16MB D2H", 0);
    }
    if (memcmp(w_in, w_out, (size_t)MB_16) != 0) {
        fail_msg("native 16MB round-trip mismatch", 0);
    }

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_DMA_D2H;
    sqe.ctx_id = ctx;
    sqe.src_handle = h_6;
    sqe.length = MB_16;
    if (submit_sqe(fd, &sqe, bo_out, 0ULL, 0U, &sub) == 0 || errno != EFAULT) {
        fail_msg("mid-chunk 6MB->16MB D2H did not fail with EFAULT", errno);
    }
    fail_chunks = sub.chunks_used;
    printf("MID_CHUNK_FAIL_CHUNKS=%u sct=%u sc=%u errno=%d\n",
           fail_chunks, sub.out_sct, sub.out_sc, errno);
    if (fail_chunks < 2U || fail_chunks >= d2h_chunks) {
        fail_msg("mid-chunk abort chunk count out of expected range", 0);
    }

    close_bo(fd, bo_in, ptr_in, MB_16);
    close_bo(fd, bo_out, ptr_out, MB_16);
    destroy_ctx(fd, ctx);

    memset(&info, 0, sizeof(info));
    if (ioctl(fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
        fail_msg("GET_INFO after sgl_chunk_native failed", errno);
    }
    printf("SGL_CHUNK_STATS active_ctxs=%u active_dma=%u\n", info.active_contexts, info.active_dma_mappings);
    if (info.active_contexts != 0U || info.active_dma_mappings != 0U) {
        fail_msg("leaked ctx/dma after sgl_chunk_native", 0);
    }
    close(fd);
    printf("TEST_MODE_PASS=sgl_chunk_native\n");
}

/** @brief Run 100-cycle seeded randomized-phase SIGKILL zero-leak stress test. */
static void run_sigkill_stress(void) {
    uint32_t rng = 2026U;
    uint32_t iter;
    int fd_check;
    struct drm_uncp_get_info info;
    struct uncp_identify id;

    for (iter = 0U; iter < 100U; ++iter) {
        int pipefd[2];
        pid_t pid;
        uint32_t phase = xorshift32(&rng) % 5U;
        uint32_t delay_us = xorshift32(&rng) % 500U;

        if (pipe(pipefd) != 0) {
            fail_msg("pipe failed", errno);
        }
        pid = fork();
        if (pid < 0) {
            fail_msg("fork failed", errno);
        }
        if (pid == 0) {
            int fd = open(ACCEL_DEV_PATH, O_RDWR);
            uint32_t bo = 0U;
            void *ptr = NULL;
            uint32_t ctx;
            uint64_t h_x, h_y, gh = 0ULL;
            struct uncp_sqe sqe;
            struct drm_uncp_submit sub;
            uint8_t b = 1U;

            close(pipefd[0]);
            if (fd < 0) {
                _exit(2);
            }
            ctx = create_ctx(fd);
            if (phase == 0U) {
                create_mapped_bo(fd, 65536ULL, &bo, &ptr);
                if (write(pipefd[1], &b, 1U) != 1) {
                    _exit(3);
                }
                pause();
            } else if (phase == 1U) {
                create_mapped_bo(fd, 65536ULL, &bo, &ptr);
                h_x = dev_mem_alloc(fd, ctx, 65536ULL);
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = UNCP_OP_DMA_H2D;
                sqe.ctx_id = ctx;
                sqe.dst_handle = h_x;
                sqe.length = 65536ULL;
                (void)submit_sqe(fd, &sqe, bo, 0ULL, 0U, &sub);
                if (write(pipefd[1], &b, 1U) != 1) {
                    _exit(3);
                }
                for (;;) {
                    (void)submit_sqe(fd, &sqe, bo, 0ULL, 0U, &sub);
                }
            } else if (phase == 2U || phase == 3U) {
                uint8_t dag[256];
                size_t dag_len;
                create_mapped_bo(fd, 4096ULL, &bo, &ptr);
                h_x = dev_mem_alloc(fd, ctx, 4096ULL);
                h_y = dev_mem_alloc(fd, ctx, 4096ULL);
                dag_len = build_silu_dag(dag, h_x, h_y);
                memcpy(ptr, dag, dag_len);
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = UNCP_OP_GRAPH_COMPILE;
                sqe.ctx_id = ctx;
                sqe.length = dag_len;
                if (submit_sqe(fd, &sqe, bo, 0ULL, 0U, &sub) == 0) {
                    gh = sub.out_result;
                }
                if (write(pipefd[1], &b, 1U) != 1) {
                    _exit(3);
                }
                if (phase == 2U) {
                    pause();
                } else {
                    struct uncp_graph_exec_args_hdr ah;
                    memset(&ah, 0, sizeof(ah));
                    ah.batch_size = 1U;
                    ah.seq_len = 1U;
                    memcpy(ptr, &ah, sizeof(ah));
                    memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = UNCP_OP_GRAPH_EXEC;
                    sqe.ctx_id = ctx;
                    sqe.dst_handle = gh;
                    sqe.length = sizeof(ah);
                    for (;;) {
                        (void)submit_sqe(fd, &sqe, bo, 0ULL, 0U, &sub);
                    }
                }
            } else {
                create_mapped_bo(fd, MB_1, &bo, &ptr);
                h_x = dev_mem_alloc(fd, ctx, MB_1);
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = UNCP_OP_DMA_H2D;
                sqe.ctx_id = ctx;
                sqe.dst_handle = h_x;
                sqe.length = MB_1;
                if (write(pipefd[1], &b, 1U) != 1) {
                    _exit(3);
                }
                for (;;) {
                    (void)submit_sqe(fd, &sqe, bo, 0ULL, 0U, &sub);
                }
            }
            _exit(0);
        }

        close(pipefd[1]);
        {
            uint8_t ack = 0U;
            int status = 0;
            ssize_t r = read(pipefd[0], &ack, 1U);
            close(pipefd[0]);
            if (r != 1 || ack != 1U) {
                fail_msg("invalid child ack in sigkill_stress", errno);
            }
            if (delay_us > 0U) {
                usleep(delay_us);
            }
            if (kill(pid, SIGKILL) != 0) {
                fail_msg("kill(SIGKILL) failed in sigkill_stress", errno);
            }
            if (waitpid(pid, &status, 0) != pid) {
                fail_msg("waitpid failed", errno);
            }
            if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
                fail_msg("child did not terminate via SIGKILL", 0);
            }
        }
    }

    fd_check = open(ACCEL_DEV_PATH, O_RDWR);
    if (fd_check < 0) {
        fail_msg("open accel0 after sigkill_stress failed", errno);
    }
    memset(&info, 0, sizeof(info));
    memset(&id, 0, sizeof(id));
    info.identify_ptr = (uint64_t)(uintptr_t)&id;
    if (ioctl(fd_check, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
        fail_msg("GET_INFO after sigkill_stress failed", errno);
    }
    printf("SIGKILL_STRESS_STATS cycles=100 active_ctxs=%u active_dma=%u mem_avail=%llu mem_total=%llu\n",
           info.active_contexts,
           info.active_dma_mappings,
           (unsigned long long)id.mem_avail_bytes,
           (unsigned long long)id.mem_total_bytes);
    if (info.active_contexts != 0U || info.active_dma_mappings != 0U
        || id.mem_avail_bytes != id.mem_total_bytes) {
        fail_msg("resource leak detected after 100 SIGKILL cycles", 0);
    }
    close(fd_check);
    printf("TEST_MODE_PASS=sigkill_stress\n");
}

/** @brief Deterministically lock an in-flight request and active DMA mapping across QMP device_del. */
static void run_surprise_remove(void) {
    int fd = open(ACCEL_DEV_PATH, O_RDWR);
    int dma_ready_pipe[2];
    int dma_go_pipe[2];
    struct drm_syncobj_create sc_create;
    struct drm_syncobj_handle sh_exp;
    struct drm_syncobj_wait sw;
    struct drm_syncobj_destroy sd;
    uint32_t wait_handle;
    pid_t fence_pid;
    pid_t dma_pid;
    pid_t close_pid;
    int fence_st = 0;
    int dma_st = 0;
    int close_st = 0;
    uint8_t ack = 0U;
    uint8_t go = 1U;
    struct drm_uncp_get_info info;
    struct uncp_sqe sqe;
    struct drm_uncp_submit sub;
    int fence_attached = 0;
    int consecutive_dma = 0;
    int iter;
    int saw_enodev = 0;
    struct stat st;

    if (fd < 0) {
        fail_msg("open accel0 failed", errno);
    }
    if (pipe(dma_ready_pipe) != 0 || pipe(dma_go_pipe) != 0) {
        fail_msg("pipe failed in surprise_remove", errno);
    }

    dma_pid = fork();
    if (dma_pid < 0) {
        fail_msg("fork dma_pid failed", errno);
    }
    if (dma_pid == 0) {
        int df;
        uint32_t dctx;
        uint32_t dbo = 0U;
        void *dptr = NULL;
        uint64_t dh;
        uint8_t ready_b = 1U;
        uint8_t go_b = 0U;
        struct uncp_sqe dsqe;
        struct drm_uncp_submit dsub;
        int k;

        close(fd);
        close(dma_ready_pipe[0]);
        close(dma_go_pipe[1]);
        df = open(ACCEL_DEV_PATH, O_RDWR);
        if (df < 0) {
            _exit(1);
        }
        dctx = create_ctx(df);
        create_mapped_bo(df, MB_16, &dbo, &dptr);
        memset(dptr, 0x5A, (size_t)MB_16);
        dh = dev_mem_alloc(df, dctx, MB_16);
        if (write(dma_ready_pipe[1], &ready_b, 1U) != 1) {
            _exit(4);
        }
        close(dma_ready_pipe[1]);
        if (read(dma_go_pipe[0], &go_b, 1U) != 1 || go_b != 1U) {
            _exit(5);
        }
        close(dma_go_pipe[0]);
        memset(&dsqe, 0, sizeof(dsqe));
        dsqe.opcode = UNCP_OP_DMA_H2D;
        dsqe.ctx_id = dctx;
        dsqe.dst_handle = dh;
        dsqe.length = MB_16;
        for (k = 0; k < 1000; ++k) {
            memset(&dsub, 0, sizeof(dsub));
            memcpy(dsub.sqe, &dsqe, sizeof(dsqe));
            dsub.bo_handle = dbo;
            dsub.timeout_ms = 30000U;
            if (ioctl(df, DRM_IOCTL_UNCP_SUBMIT, &dsub) != 0) {
                if (errno == ENODEV) {
                    close(df);
                    _exit(0);
                }
                close(df);
                _exit(2);
            }
        }
        close(df);
        _exit(3);
    }

    close(dma_ready_pipe[1]);
    close(dma_go_pipe[0]);
    if (read(dma_ready_pipe[0], &ack, 1U) != 1 || ack != 1U) {
        fail_msg("dma_pid ready ack failed", errno);
    }
    close(dma_ready_pipe[0]);

    memset(&sc_create, 0, sizeof(sc_create));
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_create) != 0) {
        fail_msg("SYNCOBJ_CREATE failed in surprise_remove", errno);
    }
    memset(&sh_exp, 0, sizeof(sh_exp));
    sh_exp.handle = sc_create.handle;
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh_exp) != 0) {
        fail_msg("SYNCOBJ_HANDLE_TO_FD failed in surprise_remove", errno);
    }

    fence_pid = fork();
    if (fence_pid < 0) {
        fail_msg("fork fence_pid failed", errno);
    }
    if (fence_pid == 0) {
        int ff;
        struct drm_syncobj_handle sh_imp;
        uint32_t fctx;
        struct uncp_sqe fsqe;
        struct drm_uncp_submit fsub;

        close(fd);
        close(dma_go_pipe[1]);
        ff = open(ACCEL_DEV_PATH, O_RDWR);
        if (ff < 0) {
            close(sh_exp.fd);
            _exit(1);
        }
        memset(&sh_imp, 0, sizeof(sh_imp));
        sh_imp.fd = sh_exp.fd;
        if (ioctl(ff, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sh_imp) != 0) {
            close(sh_exp.fd);
            close(ff);
            _exit(2);
        }
        close(sh_exp.fd);
        fctx = create_ctx(ff);
        memset(&fsqe, 0, sizeof(fsqe));
        fsqe.opcode = UNCP_OP_FENCE;
        fsqe.ctx_id = fctx;
        fsqe.cdw10 = 0U;
        fsqe.cdw11 = 1U;
        fsqe.cdw12 = 0U;
        memset(&fsub, 0, sizeof(fsub));
        memcpy(fsub.sqe, &fsqe, sizeof(fsqe));
        fsub.out_syncobj = sh_imp.handle;
        fsub.timeout_ms = 30000U;
        if (ioctl(ff, DRM_IOCTL_UNCP_SUBMIT, &fsub) != 0 && errno == ENODEV) {
            close(ff);
            _exit(0);
        }
        close(ff);
        _exit(3);
    }

    close(sh_exp.fd);
    wait_handle = sc_create.handle;
    for (iter = 0; iter < 500; ++iter) {
        memset(&sw, 0, sizeof(sw));
        sw.handles = (uint64_t)(uintptr_t)&wait_handle;
        sw.count_handles = 1U;
        sw.timeout_nsec = 0;
        sw.flags = 0U;
        if (ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) != 0) {
            if (errno == ETIME) {
                fence_attached = 1;
                break;
            }
            if (errno != EINVAL) {
                fail_msg("SYNCOBJ_WAIT while awaiting fence_pid attachment failed", errno);
            }
        } else {
            fail_msg("OP_FENCE unexpectedly signaled before surprise_remove", 0);
        }
        usleep(10000U);
    }
    if (!fence_attached) {
        fail_msg("timed out waiting for fence_pid to attach syncobj fence", 0);
    }

    if (write(dma_go_pipe[1], &go, 1U) != 1) {
        fail_msg("dma_go_pipe write failed", errno);
    }
    close(dma_go_pipe[1]);

    for (iter = 0; iter < 500; ++iter) {
        memset(&info, 0, sizeof(info));
        if (ioctl(fd, DRM_IOCTL_UNCP_GET_INFO, &info) != 0) {
            fail_msg("GET_INFO while waiting for active DMA failed", errno);
        }
        if (info.active_dma_mappings >= 1U) {
            consecutive_dma += 1;
            if (consecutive_dma >= 2) {
                break;
            }
        } else {
            consecutive_dma = 0;
        }
        usleep(10000U);
    }
    if (consecutive_dma < 2) {
        fail_msg("did not confirm active in-flight DMA mapping before device_del", 0);
    }

    close_pid = fork();
    if (close_pid < 0) {
        fail_msg("fork close_pid failed", errno);
    }
    if (close_pid == 0) {
        int c_iter;
        close(fd);
        for (c_iter = 0; c_iter < 10000; ++c_iter) {
            int f2 = open(ACCEL_DEV_PATH, O_RDWR);
            struct drm_uncp_ctx_create cc;
            if (f2 < 0) {
                if (errno == ENOENT || errno == ENODEV) {
                    _exit(0);
                }
                _exit(1);
            }
            memset(&cc, 0, sizeof(cc));
            if (ioctl(f2, DRM_IOCTL_UNCP_CTX_CREATE, &cc) != 0 && errno != ENODEV) {
                close(f2);
                _exit(2);
            }
            close(f2);
        }
        _exit(0);
    }

    printf("READY_FOR_SURPRISE_DEL active_dma=%u\n", info.active_dma_mappings);
    fflush(stdout);

    memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = UNCP_OP_NOP;
    for (iter = 0; iter < 50000; ++iter) {
        if (submit_sqe(fd, &sqe, 0U, 0ULL, 0U, &sub) != 0) {
            if (errno == ENODEV) {
                saw_enodev = 1;
                printf("SURPRISE_ENODEV_OK iter=%d\n", iter);
                fflush(stdout);
                break;
            }
            fail_msg("unexpected error during surprise removal loop", errno);
        }
        usleep(500U);
    }

    if (waitpid(fence_pid, &fence_st, 0) != fence_pid || !WIFEXITED(fence_st) || WEXITSTATUS(fence_st) != 0) {
        fail_msg("fence_pid did not exit cleanly with ENODEV", 0);
    }
    if (waitpid(dma_pid, &dma_st, 0) != dma_pid || !WIFEXITED(dma_st) || WEXITSTATUS(dma_st) != 0) {
        fail_msg("dma_pid did not exit cleanly with ENODEV", 0);
    }
    if (waitpid(close_pid, &close_st, 0) != close_pid || !WIFEXITED(close_st) || WEXITSTATUS(close_st) != 0) {
        fail_msg("concurrent postclose child failed during surprise removal", 0);
    }

    if (!saw_enodev) {
        fail_msg("did not observe ENODEV after surprise removal", 0);
    }

    memset(&sd, 0, sizeof(sd));
    sd.handle = sc_create.handle;
    (void)ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
    close(fd);
    for (iter = 0; iter < 50; ++iter) {
        if (stat(ACCEL_DEV_PATH, &st) != 0) {
            printf("ACCEL0_REMOVED\n");
            fflush(stdout);
            printf("TEST_MODE_PASS=surprise_remove\n");
            fflush(stdout);
            return;
        }
        usleep(100000U);
    }
    fail_msg("accel0 node did not disappear", 0);
}

/** @brief Entrypoint selecting a named C2 guest verification mode. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <driver_suite|sgl_chunk_native|sigkill_stress|surprise_remove>\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "driver_suite") == 0) {
        run_driver_suite();
    } else if (strcmp(argv[1], "sgl_chunk_native") == 0) {
        run_sgl_chunk_native();
    } else if (strcmp(argv[1], "sigkill_stress") == 0) {
        run_sigkill_stress();
    } else if (strcmp(argv[1], "surprise_remove") == 0) {
        run_surprise_remove();
    } else {
        fprintf(stderr, "Unknown mode: %s\n", argv[1]);
        return 2;
    }
    return 0;
}
