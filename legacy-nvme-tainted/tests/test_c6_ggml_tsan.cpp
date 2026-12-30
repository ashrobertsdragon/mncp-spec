/**
 * @file test_c6_ggml_tsan.cpp
 * @brief ThreadSanitizer concurrency harness exercising multiple ggml-uncp backend streams.
 */

#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-uncp.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

/** @brief Worker executing concurrent ADD and RoPE graphs on an independent UNCP0 backend handle. */
static void run_stream_worker(ggml_backend_dev_t dev, int tid, std::atomic<int> * failures) {
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (be == nullptr) {
        failures->fetch_add(1);
        return;
    }
    const int64_t n = 64;
    std::vector<float> a_vals(static_cast<size_t>(n), 0.0f);
    std::vector<float> b_vals(static_cast<size_t>(n), 0.0f);
    std::vector<float> y_vals(static_cast<size_t>(n), 0.0f);
    std::vector<float> rope_vals(static_cast<size_t>(n), 0.0f);
    std::vector<int32_t> pos_vals(2, 0);
    pos_vals[0] = tid * 3;
    pos_vals[1] = tid * 3 + 1;

    for (int iter = 0; iter < 12; ++iter) {
        for (int64_t i = 0; i < n; ++i) {
            a_vals[static_cast<size_t>(i)] = static_cast<float>(tid * 10 + iter) + static_cast<float>(i) * 0.25f;
            b_vals[static_cast<size_t>(i)] = static_cast<float>(i) * -0.5f + 1.0f;
        }
        ggml_init_params params = { 2U * 1024U * 1024U, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        if (ctx == nullptr) {
            failures->fetch_add(1);
            break;
        }
        ggml_tensor * ta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 2, 2, 1);
        ggml_tensor * tb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 2, 2, 1);
        ggml_tensor * tsum = ggml_add(ctx, ta, tb);
        ggml_tensor * tpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        ggml_tensor * trope = ggml_rope_ext(
            ctx, tsum, tpos, nullptr, 16, GGML_ROPE_TYPE_NEOX, 4096,
            10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f
        );
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (buf == nullptr) {
            ggml_free(ctx);
            failures->fetch_add(1);
            break;
        }
        ggml_backend_tensor_set(ta, a_vals.data(), 0U, a_vals.size() * sizeof(float));
        ggml_backend_tensor_set(tb, b_vals.data(), 0U, b_vals.size() * sizeof(float));
        ggml_backend_tensor_set(tpos, pos_vals.data(), 0U, pos_vals.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, trope);
        const ggml_status st = ggml_backend_graph_compute(be, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            failures->fetch_add(1);
            break;
        }
        ggml_backend_tensor_get(tsum, y_vals.data(), 0U, y_vals.size() * sizeof(float));
        ggml_backend_tensor_get(trope, rope_vals.data(), 0U, rope_vals.size() * sizeof(float));
        for (int64_t i = 0; i < n; ++i) {
            const float exp = a_vals[static_cast<size_t>(i)] + b_vals[static_cast<size_t>(i)];
            if (!std::isfinite(y_vals[static_cast<size_t>(i)])
                || std::fabs(y_vals[static_cast<size_t>(i)] - exp) > 1e-5f) {
                failures->fetch_add(1);
                break;
            }
        }
        for (int64_t s = 0; s < 2; ++s) {
            const double pos = static_cast<double>(pos_vals[static_cast<size_t>(s)]);
            for (int64_t h = 0; h < 2; ++h) {
                const size_t base = static_cast<size_t>((s * 2 + h) * 16);
                for (int64_t j = 0; j < 8; ++j) {
                    const double angle = pos * std::pow(10000.0, -2.0 * static_cast<double>(j) / 16.0);
                    const double c = std::cos(angle);
                    const double sn = std::sin(angle);
                    const double xa = static_cast<double>(a_vals[base + static_cast<size_t>(j)])
                                      + static_cast<double>(b_vals[base + static_cast<size_t>(j)]);
                    const double xb = static_cast<double>(a_vals[base + static_cast<size_t>(j + 8)])
                                      + static_cast<double>(b_vals[base + static_cast<size_t>(j + 8)]);
                    const float exp0 = static_cast<float>(xa * c - xb * sn);
                    const float exp1 = static_cast<float>(xa * sn + xb * c);
                    const float got0 = rope_vals[base + static_cast<size_t>(j)];
                    const float got1 = rope_vals[base + static_cast<size_t>(j + 8)];
                    if (!std::isfinite(got0) || !std::isfinite(got1)
                        || std::fabs(got0 - exp0) > 1e-4f || std::fabs(got1 - exp1) > 1e-4f) {
                        failures->fetch_add(1);
                        s = 2;
                        h = 2;
                        break;
                    }
                }
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get_stats = reinterpret_cast<int (*)(ggml_backend_t, ggml_uncp_stats *)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_uncp_get_stats"));
    if (get_stats != nullptr) {
        ggml_uncp_stats st;
        if (get_stats(be, &st) != 0 || st.total_compute_nodes < 24U) {
            failures->fetch_add(1);
        }
    }
    ggml_backend_free(be);
}

/** @brief Spawn 4 concurrent threads exercising ggml-uncp under ThreadSanitizer. */
int main(int argc, char ** argv) {
    const char * backend_dir = (argc >= 2) ? argv[1] : nullptr;
    if (backend_dir != nullptr && backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(backend_dir);
    } else {
        ggml_backend_load_all();
    }
    ggml_backend_dev_t uncp_dev = ggml_backend_dev_by_name("UNCP0");
    if (uncp_dev == nullptr) {
        std::fprintf(stderr, "GGML_TSAN_FAIL: UNCP0 device missing\n");
        return 1;
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back(run_stream_worker, uncp_dev, t, &failures);
    }
    for (auto & th : threads) {
        th.join();
    }
    if (failures.load() != 0) {
        std::fprintf(stderr, "GGML_TSAN_FAIL: failures=%d\n", failures.load());
        return 1;
    }
    std::printf("GGML_UNCP_TSAN_PASS\n");
    return 0;
}
