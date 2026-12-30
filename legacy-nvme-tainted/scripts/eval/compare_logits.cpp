/**
 * @file compare_logits.cpp
 * @brief Deterministic logits extractor and cb_eval fallback auditor for Stage 2C C5.
 */

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

/** @brief Parsed command-line configuration for compare_logits. */
struct cli_args {
    std::string model_path;
    std::string tokens_csv;
    std::string prompt_text;
    std::string logits_bin;
    std::string meta_json;
    std::string backend_dir;
    std::string plugin_path;
    std::string kv_type = "f16";
    int32_t n_gen = 0;
    int32_t n_gpu_layers = 0;
    int32_t n_ctx = 1024;
    int32_t n_threads = 2;
    int32_t dump_prefill_pos = -1;
    float mutate_rope_scale = 0.0f;
    bool tokenize_only = false;
};

/** @brief Per-node backend execution telemetry collected via cb_eval. */
struct eval_audit {
    uint64_t uncp_compute_ops = 0U;
    uint64_t cpu_compute_fallback_ops = 0U;
    uint64_t meta_ops = 0U;
    uint64_t unselected_branch_ops = 0U;
    uint64_t host_fallback_cuts = 0U;
    int last_exec_kind = 0;
    std::map<std::string, uint64_t> uncp_op_counts;
    std::map<std::string, uint64_t> cpu_fallback_op_counts;
    std::map<std::string, uint64_t> meta_op_counts;
    std::map<std::string, uint64_t> unselected_op_counts;
    std::set<std::string> observed_backends;
};

/** @brief Escape a string for safe JSON output. */
static std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8U);
    for (char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

/** @brief Return true when op is in the strict C5 non-compute metadata allowlist. */
static bool is_allowlisted_meta_op(enum ggml_op op) {
    return op == GGML_OP_NONE
        || op == GGML_OP_VIEW
        || op == GGML_OP_RESHAPE
        || op == GGML_OP_PERMUTE
        || op == GGML_OP_TRANSPOSE
        || op == GGML_OP_CONT;
}

/** @brief Resolve backend device name for a scheduled graph node tensor. */
static std::string node_backend_name(const struct ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return "NONE";
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    if (buft != nullptr) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev != nullptr) {
            const char * name = ggml_backend_dev_name(dev);
            if (name != nullptr && name[0] != '\0') {
                return name;
            }
        }
    }
    const char * bname = ggml_backend_buffer_name(t->buffer);
    if (bname != nullptr && bname[0] != '\0') {
        return bname;
    }
    return "UNKNOWN";
}

/** @brief Scheduler eval callback counting compute and fallback ops without triggering extra copies. */
static bool audit_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask || t == nullptr || user_data == nullptr) {
        return false;
    }
    auto * audit = static_cast<eval_audit *>(user_data);
    const std::string op_name = ggml_op_name(t->op);
    if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        audit->unselected_branch_ops += 1U;
        audit->unselected_op_counts[op_name] += 1U;
        return false;
    }
    const std::string bname = node_backend_name(t);
    audit->observed_backends.insert(bname);

    if (is_allowlisted_meta_op(t->op)) {
        audit->meta_ops += 1U;
        audit->meta_op_counts[op_name] += 1U;
        return false;
    }
    const bool is_uncp = (bname.rfind("UNCP", 0U) == 0U);
    const int cur_kind = is_uncp ? 1 : 2;
    if (audit->last_exec_kind != 0 && audit->last_exec_kind != cur_kind) {
        audit->host_fallback_cuts += 1U;
    }
    audit->last_exec_kind = cur_kind;
    if (is_uncp) {
        audit->uncp_compute_ops += 1U;
        audit->uncp_op_counts[op_name] += 1U;
    } else {
        audit->cpu_compute_fallback_ops += 1U;
        audit->cpu_fallback_op_counts[op_name] += 1U;
    }
    return false;
}

/** @brief Parse comma-separated llama_token IDs into a vector. */
static bool parse_tokens_csv(const std::string & csv, std::vector<llama_token> * out) {
    out->clear();
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        char * endp = nullptr;
        const long val = std::strtol(item.c_str(), &endp, 10);
        if (endp == item.c_str() || *endp != '\0' || val < 0) {
            return false;
        }
        out->push_back(static_cast<llama_token>(val));
    }
    return !out->empty();
}

/** @brief Parse command-line arguments into cli_args. */
static bool parse_args(int argc, char ** argv, cli_args * args) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need_val = [&](std::string * dst) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "compare_logits: missing value for %s\n", k.c_str());
                return false;
            }
            *dst = argv[++i];
            return true;
        };
        std::string v;
        if (k == "--model") {
            if (!need_val(&args->model_path)) return false;
        } else if (k == "--tokens") {
            if (!need_val(&args->tokens_csv)) return false;
        } else if (k == "--prompt") {
            if (!need_val(&args->prompt_text)) return false;
        } else if (k == "--logits-bin") {
            if (!need_val(&args->logits_bin)) return false;
        } else if (k == "--meta-json") {
            if (!need_val(&args->meta_json)) return false;
        } else if (k == "--backend-dir") {
            if (!need_val(&args->backend_dir)) return false;
        } else if (k == "--plugin") {
            if (!need_val(&args->plugin_path)) return false;
        } else if (k == "--kv-type") {
            if (!need_val(&args->kv_type)) return false;
        } else if (k == "--n-gen") {
            if (!need_val(&v)) return false;
            args->n_gen = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        } else if (k == "--n-gpu-layers") {
            if (!need_val(&v)) return false;
            args->n_gpu_layers = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        } else if (k == "--n-ctx") {
            if (!need_val(&v)) return false;
            args->n_ctx = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        } else if (k == "--n-threads") {
            if (!need_val(&v)) return false;
            args->n_threads = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        } else if (k == "--dump-prefill-pos") {
            if (!need_val(&v)) return false;
            args->dump_prefill_pos = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10));
        } else if (k == "--mutate-rope-scale") {
            if (!need_val(&v)) return false;
            args->mutate_rope_scale = std::strtof(v.c_str(), nullptr);
        } else if (k == "--tokenize-only") {
            args->tokenize_only = true;
        } else {
            std::fprintf(stderr, "compare_logits: unknown arg %s\n", k.c_str());
            return false;
        }
    }
    if (args->model_path.empty() || args->meta_json.empty()) {
        std::fprintf(stderr, "compare_logits: --model and --meta-json are required\n");
        return false;
    }
    if (args->tokens_csv.empty() && args->prompt_text.empty()) {
        std::fprintf(stderr, "compare_logits: either --tokens or --prompt is required\n");
        return false;
    }
    if (!args->tokenize_only && args->logits_bin.empty()) {
        std::fprintf(stderr, "compare_logits: --logits-bin is required unless --tokenize-only\n");
        return false;
    }
    return true;
}

/** @brief Write a string->uint64 histogram map as a JSON object. */
static void write_json_map(std::FILE * f, const std::map<std::string, uint64_t> & m) {
    std::fprintf(f, "{");
    bool first = true;
    for (const auto & kv : m) {
        std::fprintf(f, "%s\"%s\": %llu", first ? "" : ", ", json_escape(kv.first).c_str(), (unsigned long long)kv.second);
        first = false;
    }
    std::fprintf(f, "}");
}

/** @brief Write an integer token vector as a JSON array. */
static void write_json_tokens(std::FILE * f, const std::vector<llama_token> & toks) {
    std::fprintf(f, "[");
    for (size_t i = 0U; i < toks.size(); ++i) {
        std::fprintf(f, "%s%d", (i == 0U) ? "" : ", ", static_cast<int>(toks[i]));
    }
    std::fprintf(f, "]");
}

/** @brief Return argmax index over a float32 logits row. */
static llama_token argmax_token(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<llama_token>(best);
}

/** @brief Decode a single token vector batch using llama_batch_ext and llama_process. */
static bool process_tokens(
    struct llama_context * ctx,
    const std::vector<llama_token> & tokens,
    int32_t pos_start,
    int32_t logit_idx_in_batch
) {
    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        return false;
    }
    for (size_t i = 0U; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            llama_batch_ext_free(batch);
            return false;
        }
        const llama_pos p = static_cast<llama_pos>(pos_start + static_cast<int32_t>(i));
        if (!llama_batch_ext_set_pos(batch, idx, &p)) {
            llama_batch_ext_free(batch);
            return false;
        }
        const bool want_logits = (static_cast<int32_t>(i) == logit_idx_in_batch);
        if (!llama_batch_ext_set_output_logits(batch, idx, want_logits)) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return rc == 0;
}

/** @brief Entrypoint executing deterministic prefill + greedy decode and writing logits/audit artifacts. */
int main(int argc, char ** argv) {
    cli_args args;
    if (!parse_args(argc, argv, &args)) {
        return 2;
    }

#ifdef GGML_BACKEND_DL
    if (!args.backend_dir.empty()) {
        ggml_backend_load_all_from_path(args.backend_dir.c_str());
    } else {
        ggml_backend_load_all();
    }
    if (!args.plugin_path.empty()) {
        if (ggml_backend_load(args.plugin_path.c_str()) == nullptr) {
            std::fprintf(stderr, "compare_logits: failed to load plugin %s\n", args.plugin_path.c_str());
            return 1;
        }
    }
#endif
    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = args.n_gpu_layers;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.vocab_only = args.tokenize_only;
    mparams.use_extra_bufts = false;

    struct llama_model * model = llama_model_load_from_file(args.model_path.c_str(), mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "compare_logits: failed to load model %s\n", args.model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens;
    if (!args.tokens_csv.empty()) {
        if (!parse_tokens_csv(args.tokens_csv, &prompt_tokens)) {
            std::fprintf(stderr, "compare_logits: invalid --tokens CSV\n");
            llama_model_free(model);
            llama_backend_free();
            return 2;
        }
    } else {
        const int32_t cap = static_cast<int32_t>(args.prompt_text.size()) + 16;
        prompt_tokens.resize(static_cast<size_t>(cap));
        const int32_t n_tok = llama_tokenize(
            vocab,
            args.prompt_text.c_str(),
            static_cast<int32_t>(args.prompt_text.size()),
            prompt_tokens.data(),
            cap,
            true,
            true
        );
        if (n_tok < 0) {
            prompt_tokens.resize(static_cast<size_t>(-n_tok));
            const int32_t n_tok2 = llama_tokenize(
                vocab,
                args.prompt_text.c_str(),
                static_cast<int32_t>(args.prompt_text.size()),
                prompt_tokens.data(),
                -n_tok,
                true,
                true
            );
            if (n_tok2 < 0) {
                std::fprintf(stderr, "compare_logits: tokenization failed\n");
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            prompt_tokens.resize(static_cast<size_t>(n_tok2));
        } else {
            prompt_tokens.resize(static_cast<size_t>(n_tok));
        }
    }

    if (args.tokenize_only) {
        std::FILE * mf = std::fopen(args.meta_json.c_str(), "w");
        if (mf == nullptr) {
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::fprintf(mf, "{\n  \"vocab_size\": %d,\n  \"prompt_tokens\": ", n_vocab);
        write_json_tokens(mf, prompt_tokens);
        std::fprintf(mf, "\n}\n");
        std::fclose(mf);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    eval_audit audit;

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(args.n_ctx);
    const int32_t needed_batch = std::max<int32_t>(static_cast<int32_t>(prompt_tokens.size()), 64);
    cparams.n_batch = static_cast<uint32_t>(std::min<int32_t>(needed_batch, args.n_ctx));
    cparams.n_ubatch = cparams.n_batch;
    cparams.n_threads = args.n_threads;
    cparams.n_threads_batch = args.n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = (args.kv_type == "f32") ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cparams.type_v = (args.kv_type == "f32") ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cparams.offload_kqv = (args.n_gpu_layers > 0);
    cparams.op_offload = (args.n_gpu_layers > 0);
    cparams.cb_eval = audit_eval_cb;
    cparams.cb_eval_user_data = &audit;
    if (args.mutate_rope_scale > 0.0f) {
        cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
        cparams.rope_freq_scale = args.mutate_rope_scale;
    }

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "compare_logits: llama_init_from_model failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const int32_t n_prompt = static_cast<int32_t>(prompt_tokens.size());
    if (n_prompt > args.n_ctx) {
        std::fprintf(stderr, "compare_logits: prompt length %d exceeds n_ctx %d\n", n_prompt, args.n_ctx);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    const int32_t target_prefill_idx = (args.dump_prefill_pos >= 0) ? args.dump_prefill_pos : (n_prompt - 1);
    if (target_prefill_idx < 0 || target_prefill_idx >= n_prompt) {
        std::fprintf(stderr, "compare_logits: dump-prefill-pos %d out of range [0, %d)\n", target_prefill_idx, n_prompt);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    std::vector<float> out_logits;
    std::vector<llama_token> generated;

    audit.last_exec_kind = 0;
    if (!process_tokens(ctx, prompt_tokens, 0, target_prefill_idx)) {
        std::fprintf(stderr, "compare_logits: prefill llama_process failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    const float * logits = llama_get_logits_ith(ctx, target_prefill_idx);
    if (logits == nullptr) {
        std::fprintf(stderr, "compare_logits: llama_get_logits_ith(%d) returned null\n", target_prefill_idx);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (args.dump_prefill_pos >= 0 || args.n_gen <= 0) {
        out_logits.insert(out_logits.end(), logits, logits + n_vocab);
    } else {
        out_logits.insert(out_logits.end(), logits, logits + n_vocab);
        llama_token next_tok = argmax_token(logits, n_vocab);
        generated.push_back(next_tok);

        int32_t cur_pos = n_prompt;
        for (int32_t step = 1; step < args.n_gen; ++step) {
            audit.last_exec_kind = 0;
            std::vector<llama_token> one_tok = { next_tok };
            if (!process_tokens(ctx, one_tok, cur_pos, 0)) {
                std::fprintf(stderr, "compare_logits: decode step %d failed\n", step);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            const float * step_logits = llama_get_logits_ith(ctx, 0);
            if (step_logits == nullptr) {
                std::fprintf(stderr, "compare_logits: decode step %d returned null logits\n", step);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return 1;
            }
            out_logits.insert(out_logits.end(), step_logits, step_logits + n_vocab);
            next_tok = argmax_token(step_logits, n_vocab);
            generated.push_back(next_tok);
            cur_pos += 1;
        }
    }

    const int32_t n_rows = static_cast<int32_t>(out_logits.size() / static_cast<size_t>(n_vocab));
    {
        std::ofstream bf(args.logits_bin, std::ios::binary | std::ios::trunc);
        if (!bf) {
            std::fprintf(stderr, "compare_logits: failed to open %s for write\n", args.logits_bin.c_str());
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        bf.write(reinterpret_cast<const char *>(out_logits.data()), static_cast<std::streamsize>(out_logits.size() * sizeof(float)));
        bf.close();
        if (!bf) {
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    const int32_t n_layers = llama_model_n_layer(model);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::FILE * mf = std::fopen(args.meta_json.c_str(), "w");
    if (mf == nullptr) {
        std::fprintf(stderr, "compare_logits: failed to open %s for write\n", args.meta_json.c_str());
        return 1;
    }
    std::fprintf(mf, "{\n");
    std::fprintf(mf, "  \"vocab_size\": %d,\n", n_vocab);
    std::fprintf(mf, "  \"n_layers\": %d,\n", n_layers);
    std::fprintf(mf, "  \"n_ctx\": %d,\n", args.n_ctx);
    std::fprintf(mf, "  \"n_gpu_layers\": %d,\n", args.n_gpu_layers);
    std::fprintf(mf, "  \"n_logits_rows\": %d,\n", n_rows);
    std::fprintf(mf, "  \"kv_type\": \"%s\",\n", json_escape(args.kv_type).c_str());
    std::fprintf(mf, "  \"dump_prefill_pos\": %d,\n", args.dump_prefill_pos);
    std::fprintf(mf, "  \"mutate_rope_scale\": %.6f,\n", args.mutate_rope_scale);
    std::fprintf(mf, "  \"elapsed_s\": %.6f,\n", elapsed_s);
    std::fprintf(mf, "  \"prompt_tokens\": ");
    write_json_tokens(mf, prompt_tokens);
    std::fprintf(mf, ",\n  \"generated_tokens\": ");
    write_json_tokens(mf, generated);
    std::fprintf(mf, ",\n  \"uncp_compute_ops\": %llu,\n", (unsigned long long)audit.uncp_compute_ops);
    std::fprintf(mf, "  \"cpu_compute_fallback_ops\": %llu,\n", (unsigned long long)audit.cpu_compute_fallback_ops);
    std::fprintf(mf, "  \"meta_ops\": %llu,\n", (unsigned long long)audit.meta_ops);
    std::fprintf(mf, "  \"unselected_branch_ops\": %llu,\n", (unsigned long long)audit.unselected_branch_ops);
    std::fprintf(mf, "  \"host_fallback_cuts\": %llu,\n", (unsigned long long)audit.host_fallback_cuts);
    std::fprintf(mf, "  \"observed_backends\": [");
    bool first = true;
    for (const auto & b : audit.observed_backends) {
        std::fprintf(mf, "%s\"%s\"", first ? "" : ", ", json_escape(b).c_str());
        first = false;
    }
    std::fprintf(mf, "],\n  \"uncp_op_counts\": ");
    write_json_map(mf, audit.uncp_op_counts);
    std::fprintf(mf, ",\n  \"cpu_fallback_op_counts\": ");
    write_json_map(mf, audit.cpu_fallback_op_counts);
    std::fprintf(mf, ",\n  \"meta_op_counts\": ");
    write_json_map(mf, audit.meta_op_counts);
    std::fprintf(mf, ",\n  \"unselected_op_counts\": ");
    write_json_map(mf, audit.unselected_op_counts);
    std::fprintf(mf, "\n}\n");
    std::fclose(mf);
    return 0;
}
