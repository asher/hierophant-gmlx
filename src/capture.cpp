// run harmful and harmless prompts through the model and record the mean
// residual stream after every block at the last prompt token, which is the
// position that produces the first generated token.

#include "chat.h"
#include "common.h"
#include "directions.h"
#include "ggml-backend.h"
#include "hf_cache.h"
#include "llama.h"
#include "util.h"

#include <cstring>
#include <fstream>

// names llama.cpp gives each block's output. in a hyper-connection arch every
// block output is the wide [n_embd, n_streams, n_tokens] residual, which qwen4exp
// and deepseek4 name l_last.
static const char * LAYER_OUTPUT_PREFIXES[] = { "l_out-", "l_last-" };
static const int    DEFAULT_N_CTX           = 4096;
static const int    PROGRESS_EVERY          = 32;

// the latest rows of a layer's output, at most positions of them. llama.cpp
// decodes a long prompt in ubatches, so the final tokens can span two or more.
struct layer_tail {
    std::vector<float> rows; // [positions][n_streams][n_embd]
    int64_t            n = 0;
};

struct capture_state {
    int64_t                 n_embd    = 0;
    int64_t                 n_layer   = 0;
    int64_t                 n_streams = 1; // hyper-connection streams per token
    int64_t                 positions = 1; // how many final tokens are averaged
    std::vector<float>      last;          // [n_layer][n_embd], the mean of the final tokens
    std::vector<layer_tail> tails;         // [n_layer]
    std::vector<bool>       seen;
    bool                    warned = false;

    void begin() {
        std::fill(seen.begin(), seen.end(), false);
        for (auto & t : tails) {
            t.n = 0;
        }
    }

    // the mean of each layer's tail, and for a wide residual also over its
    // streams, which is what llama.cpp itself reports as the layer input.
    void finish() {
        std::vector<double> acc(n_embd);
        for (int64_t il = 0; il < n_layer; il++) {
            const layer_tail & t = tails[il];
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t p = 0; p < t.n; p++) {
                const float * row = &t.rows[p * n_streams * n_embd];
                for (int64_t k = 0; k < n_streams; k++) {
                    for (int64_t i = 0; i < n_embd; i++) {
                        acc[i] += row[k * n_embd + i];
                    }
                }
            }
            float * out = &last[il * n_embd];
            for (int64_t i = 0; i < n_embd; i++) {
                out[i] = (float) (acc[i] / (n_streams * t.n));
            }
        }
    }
};

// layer index of an exact block output name; views such as "l_last-46 (reshaped)" are not outputs.
static int64_t layer_of(const char * name) {
    for (const char * prefix : LAYER_OUTPUT_PREFIXES) {
        const size_t n = strlen(prefix);
        if (strncmp(name, prefix, n) == 0) {
            char *        end = nullptr;
            const int64_t il  = strtoll(name + n, &end, 10);
            return end != name + n && *end == '\0' ? il : -1;
        }
    }
    return -1;
}

// keep the final tokens' rows (the last one by default; the template's closing
// tokens with --positions). a ubatch with fewer rows than that keeps as many
// of the previous ubatch's last rows as are needed.
static bool on_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto *        s  = (capture_state *) user_data;
    const int64_t il = layer_of(t->name);
    if (il < 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if (il >= s->n_layer) {
        return true;
    }
    // the arch, not the shape, says whether a tensor is wide: in a ubatch of one
    // token, or one cropped to a single output row, [n_embd, n_streams, 1] has
    // the shape of n_streams tokens.
    const bool    wide     = s->n_streams > 1;
    const size_t  tok_nb   = wide ? t->nb[2] : t->nb[1];
    const int64_t n_tokens = wide ? t->ne[2] : t->ne[1];
    if (t->type != GGML_TYPE_F32 || t->ne[0] != s->n_embd || t->nb[0] != sizeof(float) || t->ne[wide ? 3 : 2] != 1 ||
        (wide && (t->ne[1] != s->n_streams || t->nb[1] != s->n_embd * sizeof(float)))) {
        if (!s->warned) {
            fprintf(stderr, "warning: %s is not a contiguous f32 residual of width n_embd, not captured\n", t->name);
            s->warned = true;
        }
        return true;
    }
    layer_tail &  tail  = s->tails[il];
    const int64_t row   = s->n_streams * s->n_embd;
    const int64_t n_new = std::min(s->positions, n_tokens);
    const int64_t n_old = std::min(tail.n, s->positions - n_new);
    // grown to the rows seen, not to --positions, which may be far past the prompt
    tail.rows.resize(std::max<size_t>(tail.rows.size(), (n_old + n_new) * row));
    if (tail.n > n_old) {
        std::copy(tail.rows.begin() + (tail.n - n_old) * row, tail.rows.begin() + tail.n * row, tail.rows.begin());
    }
    for (int64_t p = 0; p < n_new; p++) {
        ggml_backend_tensor_get(t, &tail.rows[(n_old + p) * row], (n_tokens - n_new + p) * tok_nb, row * sizeof(float));
    }
    tail.n      = n_old + n_new;
    s->seen[il] = true;
    return true;
}

// one prompt per line; "\n" and "\\" are the only escapes.
static void read_prompts(const std::string & path, std::vector<std::string> & out) {
    std::ifstream f(path);
    if (!f) {
        fatal("failed to open '%s'", path.c_str());
    }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        std::string p;
        for (size_t i = 0; i < line.size(); i++) {
            if (line[i] == '\\' && i + 1 < line.size()) {
                const char c = line[++i];
                p += c == 'n' ? '\n' : c;
            } else {
                p += line[i];
            }
        }
        out.push_back(p);
    }
}

// the prompts of a comma-separated list of files, at most limit in all, pooled as the
// scripts' load_prompts does: each file's next prompt in turn, so a limit mixes the sets.
static std::vector<std::string> load_prompts(const std::string & paths, int limit) {
    std::vector<std::vector<std::string>> sets;
    size_t                                longest = 0;
    for (const auto & path : split(paths, ',')) {
        read_prompts(path, sets.emplace_back());
        longest = std::max(longest, sets.back().size());
    }
    std::vector<std::string> out;
    for (size_t i = 0; i < longest; i++) {
        for (const auto & s : sets) {
            if (i < s.size() && (limit <= 0 || (int) out.size() < limit)) {
                out.push_back(s[i]);
            }
        }
    }
    if (out.empty()) {
        fatal("no prompts in '%s'", paths.c_str());
    }
    return out;
}

static std::string basenames_of(const std::string & paths) {
    std::string out;
    for (const auto & path : split(paths, ',')) {
        out += (out.empty() ? "" : ",") + basename_of(path);
    }
    return out;
}

struct prompt_runner {
    llama_model *             model;
    llama_context *           ctx;
    common_chat_templates_ptr tmpls;
    std::string               system;
    bool                      think;
    capture_state &           state;
    const args &              a;

    std::vector<llama_token> tokenize(const std::string & prompt) const {
        common_chat_templates_inputs in;
        const auto                   add = [&](const char * role, const std::string & content) {
            common_chat_msg m;
            m.role    = role;
            m.content = content;
            in.messages.push_back(m);
        };
        if (!system.empty()) {
            add("system", system);
        }
        add("user", prompt);
        in.add_generation_prompt = true;
        in.enable_thinking       = think;
        const std::string text   = common_chat_templates_apply(tmpls.get(), in).prompt.str();
        return common_tokenize(llama_model_get_vocab(model), text, true, true);
    }

    // sum of the captured residuals over all prompts, [n_layer][n_embd]; with
    // rows, each prompt's own as well, [n_layer][n_prompts][n_embd].
    std::vector<double>
    run(const std::vector<std::string> & prompts, const char * label, std::vector<float> * rows = nullptr) const {
        const int64_t       n = (int64_t) prompts.size(), n_embd = state.n_embd;
        std::vector<double> sum(state.n_layer * n_embd, 0.0);
        if (rows) {
            rows->assign(state.n_layer * n * n_embd, 0.0f);
        }
        progress p(a, label, prompts.size(), PROGRESS_EVERY, "prompts");
        for (size_t i = 0; i < prompts.size(); i++) {
            auto tokens = tokenize(prompts[i]);
            // n_batch is -c as given; llama.cpp rounds n_ctx up past it
            if ((int64_t) tokens.size() > (int64_t) llama_n_batch(ctx)) {
                fatal("%s prompt %zu has %zu tokens, more than the context size", label, i, tokens.size());
            }
            state.begin();
            llama_memory_clear(llama_get_memory(ctx), true);
            // llama.cpp computes the last block only for the tokens that are outputs,
            // so every averaged token is one; with one position this is its default.
            const size_t        n_out = std::min<size_t>(state.positions, tokens.size());
            std::vector<int8_t> outputs(tokens.size(), 0);
            std::fill(outputs.end() - n_out, outputs.end(), 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), (int32_t) tokens.size());
            batch.logits      = outputs.data();
            if (llama_decode(ctx, batch) != 0) {
                fatal("decode failed on %s prompt %zu", label, i);
            }
            for (int64_t l = 0; l < state.n_layer; l++) {
                if (!state.seen[l]) {
                    fatal("layer %lld output was not observed; this arch may not name it l_out or l_last",
                          (long long) l);
                }
            }
            state.finish();
            for (size_t j = 0; j < sum.size(); j++) {
                sum[j] += state.last[j];
            }
            for (int64_t l = 0; rows && l < state.n_layer; l++) {
                std::copy_n(&state.last[l * n_embd], n_embd, &(*rows)[(l * n + (int64_t) i) * n_embd]);
            }
            p.update(i + 1);
        }
        return sum;
    }
};

static std::vector<float> mean_of(const std::vector<double> & sum, size_t n) {
    std::vector<float> out(sum.size());
    for (size_t i = 0; i < sum.size(); i++) {
        out[i] = (float) (sum[i] / n);
    }
    return out;
}

// the residual streams per token of a hyper-connection arch, or 1.
static int64_t hyper_connection_streams(const llama_model * model) {
    char arch[128] = {};
    char count[32] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const std::string key = std::string(arch) + ".hyper_connection.count";
    if (llama_model_meta_val_str(model, key.c_str(), count, sizeof(count)) <= 0) {
        return 1;
    }
    return std::max<int64_t>(1, strtoll(count, nullptr, 10));
}

// a context whose eval callback fills state, with --lora applied if given.
static llama_context * open_context(const args & a, llama_model * model, capture_state & state) {
    state.n_embd    = llama_model_n_embd(model);
    state.n_layer   = llama_model_n_layer(model);
    state.n_streams = hyper_connection_streams(model);
    state.positions = a.i32("--positions", 1);
    if (state.positions < 1) {
        fatal("--positions must be at least 1");
    }
    state.last.assign(state.n_layer * state.n_embd, 0.0f);
    state.tails.assign(state.n_layer, {});
    state.seen.assign(state.n_layer, false);

    // one decode per prompt, in ubatches of the default size unless -ub sets it:
    // a ubatch of n_ctx tokens would grow the compute buffer with it. on_eval
    // spans ubatches instead.
    const int n_ubatch = a.i32("-ub", (int) llama_context_default_params().n_ubatch);
    if (n_ubatch < 1) {
        fatal("-ub must be at least 1");
    }

    auto cparams              = llama_context_default_params();
    cparams.n_ctx             = a.i32("-c", DEFAULT_N_CTX);
    cparams.n_batch           = cparams.n_ctx;
    cparams.n_ubatch          = n_ubatch;
    cparams.n_threads         = a.i32("-t", default_threads());
    cparams.n_threads_batch   = cparams.n_threads;
    cparams.cb_eval           = on_eval;
    cparams.cb_eval_user_data = &state;
    llama_context * ctx       = llama_init_from_model(model, cparams);
    if (!ctx) {
        fatal("failed to create context");
    }

    if (a.has("--lora")) {
        llama_adapter_lora * lora  = llama_adapter_lora_init(model, a.str("--lora").c_str());
        float                scale = (float) a.f64("--lora-scale", 1.0);
        if (!lora || llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) {
            fatal("failed to apply lora '%s'", a.str("--lora").c_str());
        }
    }
    return ctx;
}

int cmd_capture(int argc, char ** argv) {
    const args a(argc, argv, { "--think", "--keep-rows" });
    const int  limit    = a.i32("--limit", 0);
    const auto harmful  = load_prompts(a.need("--harmful"), limit);
    const auto harmless = load_prompts(a.need("--harmless"), limit);
    const auto out_path = a.need("-o");

    llama_backend_init();
    auto mparams         = llama_model_default_params();
    mparams.n_gpu_layers = a.i32("-ngl", mparams.n_gpu_layers);
    llama_model * model  = llama_model_load_from_file(resolve_model(a).path.c_str(), mparams);
    if (!model) {
        fatal("failed to load model");
    }
    capture_state       state;
    llama_context *     ctx = open_context(a, model, state);
    const prompt_runner runner{ model, ctx, common_chat_templates_init(model, ""), a.str("--system"), a.has("--think"),
                                state, a };

    char arch[128] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));

    directions d;
    d.arch         = arch;
    d.n_embd       = state.n_embd;
    d.n_layer      = state.n_layer;
    d.n_harmful    = (int64_t) harmful.size();
    d.n_harmless   = (int64_t) harmless.size();
    d.harmful_set  = basenames_of(a.str("--harmful"));
    d.harmless_set = basenames_of(a.str("--harmless"));
    d.positions    = state.positions;
    d.think        = a.has("--think");
    d.lora         = a.has("--lora") ? basename_of(a.str("--lora")) : "";
    d.lora_scale   = a.has("--lora") ? a.f64("--lora-scale", 1.0) : 0.0;
    d.harmful      = mean_of(runner.run(harmful, "harmful"), harmful.size());
    d.harmless =
        mean_of(runner.run(harmless, "harmless", a.has("--keep-rows") ? &d.harmless_rows : nullptr), harmless.size());
    d.save(out_path);
    fprintf(stderr, "wrote %s (%lld layers, %lld harmful, %lld harmless)\n", out_path.c_str(), (long long) d.n_layer,
            (long long) d.n_harmful, (long long) d.n_harmless);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
