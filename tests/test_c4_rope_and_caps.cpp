/**
 * @file test_c4_rope_and_caps.cpp
 * @brief Dedicated C4 verification for scaled GGML_OP_ROPE parity vs ggml-cpu, capability gating, and telemetry.
 */

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml-uncp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/** @brief Print diagnostic and fail test when condition is false. */
static bool check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "C4_TEST_FAIL: %s\n", msg);
        return false;
    }
    return true;
}

/** @brief Run a single GGML_OP_ROPE case on both CPU and UNCP0 and verify max abs error. */
static bool run_rope_case(
    ggml_backend_t cpu,
    ggml_backend_t uncp,
    const char * label,
    int mode,
    int n_dims,
    int n_ctx_orig,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow,
    bool truncate,
    bool use_ff,
    float tol
) {
    const int64_t head_dim = 64;
    const int64_t n_heads = 4;
    const int64_t seq_len = 8;
    const int64_t batch = 2;
    const size_t x_elems = static_cast<size_t>(head_dim * n_heads * seq_len * batch);
    std::vector<float> x_data(x_elems, 0.0f);
    for (size_t i = 0U; i < x_elems; ++i) {
        x_data[i] = std::sin(static_cast<float>(i) * 0.13f) * 1.5f;
    }
    std::vector<int32_t> pos_data(static_cast<size_t>(seq_len), 0);
    for (int64_t i = 0; i < seq_len; ++i) {
        pos_data[static_cast<size_t>(i)] = static_cast<int32_t>(i * 17 + 128);
    }
    std::vector<float> ff_data(static_cast<size_t>(n_dims / 2), 1.0f);
    for (size_t j = 0U; j < ff_data.size(); ++j) {
        ff_data[j] = 1.0f + 0.05f * static_cast<float>(j);
    }

    auto eval_on = [&](ggml_backend_t be, std::vector<float> * out_y) -> bool {
        ggml_init_params params = { 4U * 1024U * 1024U, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        if (ctx == nullptr) {
            return false;
        }
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_heads, seq_len, batch);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
        ggml_tensor * ff = use_ff ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims / 2) : nullptr;
        ggml_tensor * y = ggml_rope_ext(
            ctx, x, pos, ff, n_dims, mode, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
        );
        ggml_rope_set_truncate(y, truncate);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (buf == nullptr) {
            ggml_free(ctx);
            return false;
        }
        ggml_backend_tensor_set(x, x_data.data(), 0U, x_data.size() * sizeof(float));
        ggml_backend_tensor_set(pos, pos_data.data(), 0U, pos_data.size() * sizeof(int32_t));
        if (ff != nullptr) {
            ggml_backend_tensor_set(ff, ff_data.data(), 0U, ff_data.size() * sizeof(float));
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        const enum ggml_status st = ggml_backend_graph_compute(be, gf);
        out_y->resize(x_elems);
        if (st == GGML_STATUS_SUCCESS) {
            ggml_backend_tensor_get(y, out_y->data(), 0U, x_elems * sizeof(float));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return st == GGML_STATUS_SUCCESS;
    };

    std::vector<float> y_cpu;
    std::vector<float> y_uncp;
    if (!eval_on(cpu, &y_cpu) || !eval_on(uncp, &y_uncp)) {
        std::fprintf(stderr, "C4_TEST_FAIL: %s execution failed\n", label);
        return false;
    }
    float max_diff = 0.0f;
    for (size_t i = 0U; i < x_elems; ++i) {
        if (!std::isfinite(y_uncp[i])) {
            std::fprintf(stderr, "C4_TEST_FAIL: %s produced non-finite value at %zu\n", label, i);
            return false;
        }
        const float d = std::fabs(y_cpu[i] - y_uncp[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    std::printf("ROPE_CASE %s max_abs_diff=%.8f tol=%.8f\n", label, max_diff, tol);
    if (max_diff > tol) {
        std::fprintf(stderr, "C4_TEST_FAIL: %s exceeded tolerance\n", label);
        return false;
    }
    return true;
}

/** @brief Entrypoint executing scaled RoPE parity, rejection gating, and telemetry checks. */
int main(int argc, char ** argv) {
    const char * stats_out = (argc >= 2) ? argv[1] : "/tmp/uncp_c4_stats.json";
    const char * backend_dir = (argc >= 3) ? argv[2] : nullptr;
    if (backend_dir != nullptr && backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(backend_dir);
    } else {
        ggml_backend_load_all();
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_name("CPU");
    ggml_backend_dev_t uncp_dev = ggml_backend_dev_by_name("UNCP0");
    if (!check(cpu_dev != nullptr && uncp_dev != nullptr, "CPU and UNCP0 devices enumerated")) {
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    ggml_backend_t uncp = ggml_backend_dev_init(uncp_dev, nullptr);
    if (!check(cpu != nullptr && uncp != nullptr, "CPU and UNCP0 backends initialized")) {
        return 1;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(uncp_dev);
    auto get_stats = reinterpret_cast<int (*)(ggml_backend_t, ggml_uncp_stats *)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_uncp_get_stats"));
    auto reset_stats = reinterpret_cast<int (*)(ggml_backend_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_uncp_reset_stats"));
    auto dump_stats = reinterpret_cast<int (*)(ggml_backend_t, const char *)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_uncp_dump_stats"));
    if (!check(get_stats != nullptr && reset_stats != nullptr && dump_stats != nullptr, "stats proc addresses exported")) {
        return 1;
    }
    reset_stats(uncp);

    bool ok = true;
    ok &= run_rope_case(cpu, uncp, "unscaled_norm", GGML_ROPE_TYPE_NORMAL, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "unscaled_neox", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "attn_factor_only", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.25f, 32.0f, 1.0f, true, false, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "linear_pi", GGML_ROPE_TYPE_NORMAL, 64, 4096, 10000.0f, 0.25f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "yarn_truncated", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.025f, 1.0f, 1.0f, 32.0f, 1.0f, true, false, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "yarn_untruncated", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.025f, 1.0f, 1.0f, 32.0f, 1.0f, false, false, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "freq_factors_only", GGML_ROPE_TYPE_NORMAL, 32, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, true, 5e-5f);
    ok &= run_rope_case(cpu, uncp, "freq_factors_yarn", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.5f, 1.0f, 1.1f, 32.0f, 1.0f, true, true, 5e-5f);

    ggml_init_params neg_params = { 2U * 1024U * 1024U, nullptr, true };
    ggml_context * nctx = ggml_init(neg_params);
    ggml_tensor * nx = ggml_new_tensor_4d(nctx, GGML_TYPE_F32, 64, 2, 4, 1);
    ggml_tensor * npos = ggml_new_tensor_1d(nctx, GGML_TYPE_I32, 4);
    ggml_tensor * mpos = ggml_new_tensor_1d(nctx, GGML_TYPE_I32, 16);
    int sections[4] = { 16, 8, 8, 0 };

    ggml_tensor * r_mrope = ggml_rope_multi(nctx, nx, mpos, nullptr, 64, sections, GGML_ROPE_TYPE_MROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * r_imrope = ggml_rope_multi(nctx, nx, mpos, nullptr, 64, sections, GGML_ROPE_TYPE_IMROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * r_vision = ggml_rope_multi(nctx, nx, mpos, nullptr, 32, sections, GGML_ROPE_TYPE_VISION, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * r_partial = ggml_rope_ext(nctx, nx, npos, nullptr, 64, GGML_ROPE_TYPE_NORMAL, 4096, 10000.0f, 0.5f, 0.5f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * r_offs = ggml_rope_ext(nctx, nx, npos, nullptr, 32, GGML_ROPE_TYPE_NORMAL, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_rope_set_offset(r_offs, 2);

    ggml_tensor * w_q50 = ggml_new_tensor_2d(nctx, GGML_TYPE_Q5_0, 64, 16);
    ggml_tensor * a_f32 = ggml_new_tensor_2d(nctx, GGML_TYPE_F32, 64, 4);
    ggml_tensor * mm_q50 = ggml_mul_mat(nctx, w_q50, a_f32);

    ok &= check(!ggml_backend_dev_supports_op(uncp_dev, r_mrope), "MROPE rejected");
    ok &= check(!ggml_backend_dev_supports_op(uncp_dev, r_imrope), "IMROPE rejected");
    ok &= check(!ggml_backend_dev_supports_op(uncp_dev, r_vision), "VISION rejected");
    ok &= check(!ggml_backend_dev_supports_op(uncp_dev, r_partial), "partial ext_factor rejected");
    ok &= check(!ggml_backend_dev_supports_op(uncp_dev, r_offs), "n_offs != 0 rejected");
    ok &= check(!ggml_backend_dev_supports_op(uncp_dev, mm_q50), "Q5_0 MUL_MAT rejected");
    ggml_free(nctx);

    ggml_uncp_stats st;
    ok &= check(get_stats(uncp, &st) == 0, "get_stats succeeded");
    ok &= check(st.total_compute_nodes == 8U, "8 RoPE compute nodes executed");
    ok &= check(st.graph_execs == 8U, "8 UNCP graph execs recorded");
    ok &= check(st.rejected_rope_mrope == 2U, "rejected_rope_mrope == 2");
    ok &= check(st.rejected_rope_vision == 1U, "rejected_rope_vision == 1");
    ok &= check(st.rejected_rope_partial_ext == 1U, "rejected_rope_partial_ext == 1");
    ok &= check(st.rejected_rope_n_offs == 1U, "rejected_rope_n_offs == 1");
    ok &= check(dump_stats(uncp, stats_out) == 0, "dump_stats succeeded");

    ggml_backend_free(uncp);
    ggml_backend_free(cpu);
    if (!ok) {
        return 1;
    }
    std::printf("C4_ROPE_AND_CAPS_PASS\n");
    return 0;
}
