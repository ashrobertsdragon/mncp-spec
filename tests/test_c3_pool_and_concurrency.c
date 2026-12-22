/**
 * @file test_c3_pool_and_concurrency.c
 * @brief Adversarial unit and live-IPC tests for uncp_dma_pool, partial-chunk errors, URI routing, and concurrency.
 */

#include "uncp_transport.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CONC_THREADS 4U
#define CONC_ITERS   40U

struct worker_arg {
    struct uncp_device *dev;
    uint32_t            ctx_id;
    uint32_t            tid;
    int                 failed;
};

/** @brief Assert condition and print diagnostic on failure. */
static int check_cond(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 0;
    }
    return 1;
}

/** @brief Exhaustively verify zero-alloc pool alignment, coalescing, double-free, OOB, overflow, and destroy invariants. */
static int test_pool_unit(void) {
    struct uncp_dma_pool pool;
    size_t off[4];
    size_t sz[4];
    size_t big_off = 0U;
    size_t big_sz = 0U;
    size_t total = 0U;
    size_t in_use = 0U;
    uint64_t allocs = 0ULL;
    uint64_t frees = 0ULL;
    const size_t pool_sz = 256U * 1024U;
    const size_t base = 4096U;
    int ok = 1;

    ok &= check_cond(uncp_pool_init(&pool, base + 1U, pool_sz) == -EINVAL, "unaligned base rejected");
    ok &= check_cond(uncp_pool_init(&pool, base, pool_sz + 1U) == -EINVAL, "unaligned size rejected");
    ok &= check_cond(uncp_pool_init(&pool, SIZE_MAX - 4095U, 8192U) == -EINVAL, "base overflow rejected");
    ok &= check_cond(uncp_pool_init(&pool, base, pool_sz) == 0, "pool init succeeds");

    ok &= check_cond(uncp_pool_alloc(&pool, 0U, &big_off, &big_sz) == -EINVAL, "zero-size alloc rejected");
    ok &= check_cond(uncp_pool_alloc(&pool, SIZE_MAX, &big_off, &big_sz) == -EINVAL, "SIZE_MAX alloc rejected");
    ok &= check_cond(uncp_pool_alloc(&pool, pool_sz + 4096U, &big_off, &big_sz) == -ENOMEM, "oversized alloc returns ENOMEM");

    for (size_t i = 0U; i < 4U; ++i) {
        ok &= check_cond(uncp_pool_alloc(&pool, 64U * 1024U, &off[i], &sz[i]) == 0, "quarter alloc succeeds");
        ok &= check_cond((off[i] % UNCP_STAGING_ALIGN) == 0U && sz[i] == 64U * 1024U, "aligned quarter span");
    }
    ok &= check_cond(uncp_pool_alloc(&pool, 4096U, &big_off, &big_sz) == -ENOMEM, "full pool returns ENOMEM");

    ok &= check_cond(uncp_pool_free(&pool, off[1], sz[1]) == 0, "free slot 1");
    ok &= check_cond(uncp_pool_free(&pool, off[1], sz[1]) == -EINVAL, "double-free slot 1 rejected");
    ok &= check_cond(uncp_pool_free(&pool, off[1] + 4096U, 4096U) == -EINVAL, "overlapping free rejected");
    ok &= check_cond(uncp_pool_free(&pool, off[0] - 4096U, 4096U) == -EINVAL, "underflow OOB free rejected");
    ok &= check_cond(uncp_pool_free(&pool, base + pool_sz, 4096U) == -EINVAL, "upper OOB free rejected");
    ok &= check_cond(uncp_pool_free(&pool, off[0] + 1U, 4096U) == -EINVAL, "unaligned free rejected");
    ok &= check_cond(uncp_pool_free(&pool, SIZE_MAX - 4095U, 8192U) == -EINVAL, "free overflow rejected");
    ok &= check_cond(uncp_pool_stats(&pool, &total, &in_use, &allocs, &frees) == 0, "stats ok mid-fragment");
    ok &= check_cond(total == pool_sz && in_use == 192U * 1024U && allocs == 4ULL && frees == 1ULL,
                     "rejected frees preserve accounting");

    ok &= check_cond(uncp_pool_free(&pool, off[3], sz[3]) == 0, "free slot 3");
    ok &= check_cond(uncp_pool_free(&pool, off[0], sz[0]) == 0, "free slot 0 (merge right)");
    ok &= check_cond(uncp_pool_free(&pool, off[2], sz[2]) == 0, "free slot 2 (merge left and right)");
    ok &= check_cond(uncp_pool_stats(&pool, &total, &in_use, &allocs, &frees) == 0, "stats ok after coalesce");
    ok &= check_cond(in_use == 0U && allocs == 4ULL && frees == 4ULL && pool.span_count == 1U,
                     "fragmented frees coalesce to 1 span");

    ok &= check_cond(uncp_pool_alloc(&pool, pool_sz, &big_off, &big_sz) == 0, "full coalesced realloc succeeds");
    ok &= check_cond(big_off == base && big_sz == pool_sz, "coalesced span covers full pool");
    ok &= check_cond(uncp_pool_free(&pool, big_off, big_sz) == 0, "free full realloc succeeds");
    ok &= check_cond(uncp_pool_free(&pool, big_off, big_sz) == -EINVAL, "double-free full pool rejected");

    uncp_pool_destroy(&pool);
    ok &= check_cond(!pool.lock_init && pool.total_bytes == 0U && pool.spans == NULL && pool.span_count == 0U,
                     "destroy resets all fields");
    ok &= check_cond(uncp_pool_alloc(&pool, 4096U, &big_off, &big_sz) == -EINVAL, "post-destroy alloc rejected");
    ok &= check_cond(uncp_pool_free(&pool, base, 4096U) == -EINVAL, "post-destroy free rejected");
    ok &= check_cond(uncp_pool_stats(&pool, &total, &in_use, &allocs, &frees) == -EINVAL, "post-destroy stats rejected");
    return ok;
}

/** @brief Concurrent worker calling query_stats, H2D, D2H, and GEMM on a shared IPC device handle. */
static void *conc_worker(void *arg) {
    struct worker_arg *wa = (struct worker_arg *)arg;
    uint64_t ha = 0ULL;
    uint64_t hb = 0ULL;
    uint64_t hy = 0ULL;
    uint64_t hbuf = 0ULL;
    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float exp_y[4] = {17.0f, 23.0f, 39.0f, 53.0f};
    uint8_t tx[8192];
    uint8_t rx[8192];
    struct uncp_cmd_result res;
    uint32_t ctxs = 0U;
    uint32_t handles = 0U;
    uint64_t bytes = 0ULL;

    if (uncp_mem_alloc(wa->dev, wa->ctx_id, 4096ULL, &ha) != 0
        || uncp_mem_alloc(wa->dev, wa->ctx_id, 4096ULL, &hb) != 0
        || uncp_mem_alloc(wa->dev, wa->ctx_id, 4096ULL, &hy) != 0
        || uncp_mem_alloc(wa->dev, wa->ctx_id, sizeof(tx), &hbuf) != 0) {
        wa->failed = 1;
        return NULL;
    }

    for (uint32_t i = 0U; i < CONC_ITERS; ++i) {
        memset(tx, (int)((wa->tid * 31U + i) & 0xFFU), sizeof(tx));
        memset(rx, 0, sizeof(rx));
        memset(y, 0, sizeof(y));
        if (uncp_query_stats(wa->dev, &ctxs, &handles, &bytes) != 0
            || uncp_dma_h2d(wa->dev, wa->ctx_id, hbuf, 0ULL, tx, sizeof(tx), &res) != 0
            || uncp_dma_d2h(wa->dev, wa->ctx_id, rx, hbuf, 0ULL, sizeof(rx), &res) != 0
            || memcmp(tx, rx, sizeof(tx)) != 0
            || uncp_dma_h2d(wa->dev, wa->ctx_id, ha, 0ULL, a, sizeof(a), &res) != 0
            || uncp_dma_h2d(wa->dev, wa->ctx_id, hb, 0ULL, b, sizeof(b), &res) != 0
            || uncp_gemm_f32(wa->dev, wa->ctx_id, hy, ha, hb, 2U, 2U, 2U, 1.0f, UNCP_GEMM_FLAG_TRANS_B, &res) != 0
            || uncp_dma_d2h(wa->dev, wa->ctx_id, y, hy, 0ULL, sizeof(y), &res) != 0) {
            wa->failed = 1;
            break;
        }
        for (size_t k = 0U; k < 4U; ++k) {
            if (fabsf(y[k] - exp_y[k]) > 1e-5f) {
                wa->failed = 1;
                break;
            }
        }
        if (wa->failed) {
            break;
        }
    }

    (void)uncp_mem_free(wa->dev, wa->ctx_id, hbuf);
    (void)uncp_mem_free(wa->dev, wa->ctx_id, hy);
    (void)uncp_mem_free(wa->dev, wa->ctx_id, hb);
    (void)uncp_mem_free(wa->dev, wa->ctx_id, ha);
    return NULL;
}

/** @brief Test env-configured 512 KB pool, partial-chunk error propagation, pool exhaustion, URI routing, and concurrency. */
static int test_live_ipc(const char *sock_path) {
    struct uncp_device *dev = NULL;
    struct uncp_identify id;
    struct uncp_cmd_result res;
    uint32_t ctx_id = 0U;
    uint64_t h1m = 0ULL;
    uint64_t gh = 0ULL;
    uint8_t *big = NULL;
    uint8_t *oversized_dag = NULL;
    size_t pool_total = 0U;
    size_t pool_in_use = 0U;
    uint64_t allocs = 0ULL;
    uint64_t frees = 0ULL;
    uint32_t final_ctxs = 99U;
    uint32_t final_handles = 99U;
    uint64_t final_bytes = 99ULL;
    pthread_t threads[CONC_THREADS];
    struct worker_arg args[CONC_THREADS];
    int ok = 1;
    int rc;

    ok &= check_cond(uncp_open(NULL, 16U) == NULL, "NULL URI rejected");
    ok &= check_cond(uncp_open("", 16U) == NULL, "empty URI rejected");
    ok &= check_cond(uncp_open("drm:///dev/nonexistent_uncp", 16U) == NULL, "bad drm:// URI rejected");

    dev = uncp_open(sock_path, 16U);
    if (!check_cond(dev != NULL, "bare socket URI opens")) {
        return 0;
    }
    ok &= check_cond(uncp_identify(dev, &id) == 0 && id.spec_version == UNCP_SPEC_VERSION_0_3,
                     "bare URI identify ok");
    ok &= check_cond(uncp_query_pool_stats(dev, &pool_total, &pool_in_use, &allocs, &frees) == 0,
                     "pool stats ok");
    ok &= check_cond(pool_total == 524288U, "UNCP_STAGING_POOL_BYTES=524288 applied to IPC");

    ok &= check_cond(uncp_create_ctx(dev, &ctx_id) == 0, "create_ctx ok");
    ok &= check_cond(uncp_mem_alloc(dev, ctx_id, 1024ULL * 1024ULL, &h1m) == 0, "alloc 1MB ok");

    big = (uint8_t *)calloc(1U, 1536U * 1024U);
    oversized_dag = (uint8_t *)calloc(1U, 600U * 1024U);
    if (!check_cond(big != NULL && oversized_dag != NULL, "host test buffers alloc")) {
        goto done;
    }

    memset(&res, 0, sizeof(res));
    rc = uncp_dma_h2d(dev, ctx_id, h1m, 0ULL, big, 1536U * 1024U, &res);
    ok &= check_cond(rc != 0 && (res.sct != 0U || res.sc != 0U),
                     "multi-chunk H2D OOB clears stale SUCCESS in out_res");

    memset(&res, 0, sizeof(res));
    rc = uncp_graph_compile(dev, ctx_id, oversized_dag, 600U * 1024U, &gh, &res);
    ok &= check_cond(rc == -ENOMEM && res.sct == UNCP_SCT_CMD_SPEC && res.sc == UNCP_SC_OUT_OF_MEMORY,
                     "pool exhaustion returns ENOMEM with non-zero out_res");

    for (uint32_t i = 0U; i < CONC_THREADS; ++i) {
        args[i].dev = dev;
        args[i].ctx_id = ctx_id;
        args[i].tid = i;
        args[i].failed = 0;
        if (!check_cond(pthread_create(&threads[i], NULL, conc_worker, &args[i]) == 0, "pthread_create")) {
            ok = 0;
        }
    }
    for (uint32_t i = 0U; i < CONC_THREADS; ++i) {
        pthread_join(threads[i], NULL);
        ok &= check_cond(args[i].failed == 0, "concurrent worker succeeded");
    }

    (void)uncp_mem_free(dev, ctx_id, h1m);
    (void)uncp_destroy_ctx(dev, ctx_id);
    ctx_id = 0U;

    ok &= check_cond(uncp_query_pool_stats(dev, &pool_total, &pool_in_use, &allocs, &frees) == 0,
                     "final pool stats ok");
    ok &= check_cond(pool_in_use == 0U && allocs == frees, "zero pool leak after stress");
    ok &= check_cond(uncp_query_stats(dev, &final_ctxs, &final_handles, &final_bytes) == 0,
                     "final device stats ok");
    ok &= check_cond(final_ctxs == 0U && final_handles == 0U && final_bytes == 0ULL,
                     "zero device leak after stress");

done:
    free(big);
    free(oversized_dag);
    if (ctx_id != 0U) {
        (void)uncp_destroy_ctx(dev, ctx_id);
    }
    uncp_close(dev);
    return ok;
}

/** @brief Entrypoint executing C3 adversarial pool, error-propagation, URI, and concurrency tests. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <ipc-socket-path>\n", argv[0]);
        return 2;
    }
    if (!test_pool_unit()) {
        return 1;
    }
    if (!test_live_ipc(argv[1])) {
        return 1;
    }
    printf("C3_POOL_CONC_PASS\n");
    return 0;
}
