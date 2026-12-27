/**
 * @file test_c4_rope_and_caps.cpp
 * @brief Dedicated C4 verification for scaled GGML_OP_ROPE parity, NTK/Llama-3, high-position FP64 accuracy, and gating.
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

/** @brief Compute independent FP64 ggml YaRN correction dimension matching upstream llama.cpp. */
static double fp64_yarn_corr_dim(int n_dims, int n_ctx_orig, double n_rot, double base) {
    constexpr double kPi = 3.14159265358979323846;
    return static_cast<double>(n_dims) * std::log(static_cast<double>(n_ctx_orig) / (n_rot * 2.0 * kPi))
           / (2.0 * std::log(base));
}

/** @brief Compute Llama-3 wavelength-blended frequency divisors matching llama.cpp converter output. */
static std::vector<float> make_llama3_freq_factors(
    int n_dims,
    double theta,
    double factor,
    double low_freq_factor,
    double high_freq_factor,
    int orig_ctx_len
) {
    constexpr double kPi = 3.14159265358979323846;
    const int half = n_dims / 2;
    const double low_w = static_cast<double>(orig_ctx_len) / low_freq_factor;
    const double high_w = static_cast<double>(orig_ctx_len) / high_freq_factor;
    std::vector<float> ff(static_cast<size_t>(half), 1.0f);
    for (int j = 0; j < half; ++j) {
        const double inv_f = std::pow(theta, -2.0 * static_cast<double>(j) / static_cast<double>(n_dims));
        const double wl = (2.0 * kPi) / inv_f;
        if (wl < high_w) {
            ff[static_cast<size_t>(j)] = 1.0f;
        } else if (wl > low_w) {
            ff[static_cast<size_t>(j)] = static_cast<float>(factor);
        } else {
            const double smooth = (static_cast<double>(orig_ctx_len) / wl - low_freq_factor)
                                  / (high_freq_factor - low_freq_factor);
            const double eff_inv = (1.0 - smooth) * (inv_f / factor) + smooth * inv_f;
            ff[static_cast<size_t>(j)] = static_cast<float>(inv_f / eff_inv);
        }
    }
    return ff;
}

/** @brief Compute independent FP64 reference output for GGML_OP_ROPE. */
static std::vector<float> eval_rope_fp64(
    const std::vector<float> & x_data,
    const std::vector<int32_t> & pos_data,
    const std::vector<float> * ff_ptr,
    int64_t head_dim,
    int64_t n_heads,
    int64_t seq_len,
    int64_t batch,
    int mode,
    int n_dims,
    int n_ctx_orig,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow,
    bool truncate
) {
    std::vector<float> out(x_data.size(), 0.0f);
    const int half = n_dims / 2;
    const double base = static_cast<double>(freq_base);
    const double fscale = static_cast<double>(freq_scale);
    const double ext_f = static_cast<double>(ext_factor);
    double mscale = static_cast<double>(attn_factor);
    if (ext_f != 0.0) {
        mscale *= 1.0 + 0.1 * std::log(1.0 / fscale);
    }

    double low = 0.0;
    double high = 0.0;
    if (ext_f != 0.0) {
        low = fp64_yarn_corr_dim(n_dims, n_ctx_orig, static_cast<double>(beta_fast), base);
        high = fp64_yarn_corr_dim(n_dims, n_ctx_orig, static_cast<double>(beta_slow), base);
        if (truncate) {
            low = std::floor(low);
            high = std::ceil(high);
        }
        if (low < 0.0) {
            low = 0.0;
        }
        if (high > static_cast<double>(n_dims - 1)) {
            high = static_cast<double>(n_dims - 1);
        }
    }
    const double denom = (high == low) ? 0.001 : (high - low);

    std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
    for (int j = 0; j < half; ++j) {
        double theta_extrap = std::pow(base, -2.0 * static_cast<double>(j) / static_cast<double>(n_dims));
        if (ff_ptr != nullptr) {
            theta_extrap /= static_cast<double>((*ff_ptr)[static_cast<size_t>(j)]);
        }
        const double theta_interp = theta_extrap * fscale;
        if (ext_f == 0.0) {
            inv_freq[static_cast<size_t>(j)] = theta_interp;
        } else {
            double y = (static_cast<double>(j) - low) / denom;
            if (y < 0.0) {
                y = 0.0;
            } else if (y > 1.0) {
                y = 1.0;
            }
            const double ramp = ext_f * (1.0 - y);
            inv_freq[static_cast<size_t>(j)] = theta_interp * (1.0 - ramp) + theta_extrap * ramp;
        }
    }

    const bool neox = (mode == GGML_ROPE_TYPE_NEOX);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t s = 0; s < seq_len; ++s) {
            const double pos = static_cast<double>(pos_data[static_cast<size_t>(s)]);
            for (int64_t h = 0; h < n_heads; ++h) {
                const size_t base_idx = static_cast<size_t>((((b * seq_len + s) * n_heads) + h) * head_dim);
                for (int64_t d = 0; d < head_dim; ++d) {
                    out[base_idx + static_cast<size_t>(d)] = x_data[base_idx + static_cast<size_t>(d)];
                }
                for (int j = 0; j < half; ++j) {
                    const double ang = pos * inv_freq[static_cast<size_t>(j)];
                    const double ca = std::cos(ang) * mscale;
                    const double sa = std::sin(ang) * mscale;
                    const size_t ia = base_idx + static_cast<size_t>(neox ? j : 2 * j);
                    const size_t ib = base_idx + static_cast<size_t>(neox ? (j + half) : (2 * j + 1));
                    const double xa = static_cast<double>(x_data[ia]);
                    const double xb = static_cast<double>(x_data[ib]);
                    out[ia] = static_cast<float>(xa * ca - xb * sa);
                    out[ib] = static_cast<float>(xa * sa + xb * ca);
                }
            }
        }
    }
    return out;
}

/** @brief Run a single GGML_OP_ROPE case on CPU, UNCP0, and independent FP64 reference. */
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
    const std::vector<float> * custom_ff,
    int32_t start_pos,
    float uncp_fp64_tol,
    float cpu_uncp_tol,
    bool expect_cpu_worse_than_uncp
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
        pos_data[static_cast<size_t>(i)] = static_cast<int32_t>(i * 17) + start_pos;
    }
    std::vector<float> ff_data(static_cast<size_t>(n_dims / 2), 1.0f);
    if (custom_ff != nullptr) {
        ff_data = *custom_ff;
    } else {
        for (size_t j = 0U; j < ff_data.size(); ++j) {
            ff_data[j] = 1.0f + 0.05f * static_cast<float>(j);
        }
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
    const std::vector<float> y_fp64 = eval_rope_fp64(
        x_data, pos_data, use_ff ? &ff_data : nullptr,
        head_dim, n_heads, seq_len, batch, mode, n_dims, n_ctx_orig,
        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, truncate
    );

    float uncp_vs_fp64 = 0.0f;
    float cpu_vs_fp64 = 0.0f;
    float uncp_vs_cpu = 0.0f;
    for (size_t i = 0U; i < x_elems; ++i) {
        if (!std::isfinite(y_uncp[i])) {
            std::fprintf(stderr, "C4_TEST_FAIL: %s produced non-finite value at %zu\n", label, i);
            return false;
        }
        const float du = std::fabs(y_uncp[i] - y_fp64[i]);
        const float dc = std::fabs(y_cpu[i] - y_fp64[i]);
        const float dcu = std::fabs(y_cpu[i] - y_uncp[i]);
        if (du > uncp_vs_fp64) {
            uncp_vs_fp64 = du;
        }
        if (dc > cpu_vs_fp64) {
            cpu_vs_fp64 = dc;
        }
        if (dcu > uncp_vs_cpu) {
            uncp_vs_cpu = dcu;
        }
    }
    std::printf(
        "ROPE_CASE %s pos=%d uncp_vs_fp64=%.9f cpu_vs_fp64=%.9f uncp_vs_cpu=%.9f fp64_tol=%.8f cpu_tol=%.8f\n",
        label, start_pos, uncp_vs_fp64, cpu_vs_fp64, uncp_vs_cpu, uncp_fp64_tol, cpu_uncp_tol
    );
    if (uncp_vs_fp64 > uncp_fp64_tol) {
        std::fprintf(stderr, "C4_TEST_FAIL: %s uncp_vs_fp64 exceeded tolerance\n", label);
        return false;
    }
    if (cpu_uncp_tol >= 0.0f && uncp_vs_cpu > cpu_uncp_tol) {
        std::fprintf(stderr, "C4_TEST_FAIL: %s uncp_vs_cpu exceeded tolerance\n", label);
        return false;
    }
    if (expect_cpu_worse_than_uncp && !(cpu_vs_fp64 > uncp_vs_fp64 * 100.0f)) {
        std::fprintf(stderr, "C4_TEST_FAIL: %s expected ggml-cpu drift > 100x UNCP FP64 error\n", label);
        return false;
    }
    return true;
}

/** @brief Entrypoint executing scaled RoPE parity, NTK/Llama-3, high-position FP64 checks, gating, and stats. */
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

    const float ntk_base = static_cast<float>(10000.0 * std::pow(4.0, 64.0 / 62.0));
    const std::vector<float> llama3_ff = make_llama3_freq_factors(64, 500000.0, 8.0, 1.0, 4.0, 8192);

    bool ok = true;
    ok &= run_rope_case(cpu, uncp, "unscaled_norm", GGML_ROPE_TYPE_NORMAL, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "unscaled_neox", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "attn_factor_only", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.25f, 32.0f, 1.0f, true, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "linear_pi", GGML_ROPE_TYPE_NORMAL, 64, 4096, 10000.0f, 0.25f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "yarn_truncated", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.025f, 1.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "yarn_untruncated", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.025f, 1.0f, 1.0f, 32.0f, 1.0f, false, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "freq_factors_only", GGML_ROPE_TYPE_NORMAL, 32, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, true, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "freq_factors_yarn", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.5f, 1.0f, 1.1f, 32.0f, 1.0f, true, true, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "ntk_equiv_128", GGML_ROPE_TYPE_NEOX, 64, 4096, ntk_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 128, 1e-5f, 5e-5f, false);
    ok &= run_rope_case(cpu, uncp, "llama3_ff_128", GGML_ROPE_TYPE_NORMAL, 64, 8192, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, true, &llama3_ff, 128, 1e-5f, 5e-5f, false);

    ok &= run_rope_case(cpu, uncp, "unscaled_neox_32k", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 32768, 1e-5f, -1.0f, true);
    ok &= run_rope_case(cpu, uncp, "yarn_truncated_32k", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.025f, 1.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 32768, 1e-5f, -1.0f, true);
    ok &= run_rope_case(cpu, uncp, "ntk_equiv_32k", GGML_ROPE_TYPE_NEOX, 64, 4096, ntk_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 32768, 1e-5f, -1.0f, false);
    ok &= run_rope_case(cpu, uncp, "llama3_ff_32k", GGML_ROPE_TYPE_NORMAL, 64, 8192, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, true, &llama3_ff, 32768, 1e-5f, -1.0f, false);

    ok &= run_rope_case(cpu, uncp, "unscaled_neox_131k", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 131072, 1e-5f, -1.0f, true);
    ok &= run_rope_case(cpu, uncp, "yarn_truncated_131k", GGML_ROPE_TYPE_NEOX, 64, 4096, 10000.0f, 0.025f, 1.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 131072, 1e-5f, -1.0f, true);
    ok &= run_rope_case(cpu, uncp, "ntk_equiv_131k", GGML_ROPE_TYPE_NEOX, 64, 4096, ntk_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, false, nullptr, 131072, 1e-5f, -1.0f, false);
    ok &= run_rope_case(cpu, uncp, "llama3_ff_131k", GGML_ROPE_TYPE_NORMAL, 64, 8192, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, true, true, &llama3_ff, 131072, 1e-5f, -1.0f, false);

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
    ok &= check(st.total_compute_nodes == 18U, "18 RoPE compute nodes executed");
    ok &= check(st.graph_execs == 18U, "18 UNCP graph execs recorded");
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
