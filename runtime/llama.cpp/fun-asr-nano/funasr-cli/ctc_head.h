#pragma once

#include "ctc_alignment.h"

// Uses enc_model, lin and adp_layer from funasr-cli.cpp. Separate weights
// let existing encoder and decoder GGUFs keep working unchanged.
namespace nano_ctc {

struct head {
    enc_model model;
    llama_model* tokenizer = nullptr;

    head() = default;
    head(const head&) = delete;
    head& operator=(const head&) = delete;
    ~head() {
        if (tokenizer) llama_model_free(tokenizer);
        if (model.ctx_w) ggml_free(model.ctx_w);
    }

    bool valid_layer(const std::string& name, int in, int out) const {
        auto matches = [&](const char* suffix, int width, int rows, ggml_type type) {
            auto it = model.t.find(name + suffix);
            if (it == model.t.end() || !it->second) return false;
            auto* t = it->second;
            return t->type == type && t->ne[0] == width && t->ne[1] == rows &&
                   t->ne[2] == 1 && t->ne[3] == 1;
        };
        return matches(".bias", out, 1, GGML_TYPE_F32) &&
               (in ? matches(".weight", in, out, GGML_TYPE_F16)
                   : matches(".weight", out, 1, GGML_TYPE_F32));
    }

    bool load(const char* path) {
        auto* meta = gguf_init_from_file(path, {true, nullptr});
        if (!meta) return false;
        const auto key = gguf_find_key(meta, "funasr.ctc.version");
        const bool supported = key >= 0 && gguf_get_kv_type(meta, key) == GGUF_TYPE_UINT32 &&
                               gguf_get_val_u32(meta, key) == 1 && gguf_get_n_tensors(meta) == 86;
        gguf_free(meta);
        if (!supported || !load_enc(path, model)) return false;
        model.c.adp_llm = 512;
        model.c.adp_head = 8;
        if (!valid_layer("ctc_decoder.linear1", 512, 2048) ||
            !valid_layer("ctc_decoder.linear2", 2048, 512) ||
            !valid_layer("ctc.ctc_lo", 512, 60515)) return false;
        for (int i = 0; i < 5; ++i) {
            const std::string p = "ctc_decoder.blocks." + std::to_string(i) + ".";
            for (const auto* layer : {"q", "k", "v", "out"})
                if (!valid_layer(p + "self_attn.linear_" + layer, 512, 512)) return false;
            if (!valid_layer(p + "feed_forward.w_1", 512, 128) ||
                !valid_layer(p + "feed_forward.w_2", 128, 512) ||
                !valid_layer(p + "norm1", 0, 512) || !valid_layer(p + "norm2", 0, 512)) return false;
        }
        auto params = llama_model_default_params();
        params.vocab_only = true;
        tokenizer = llama_model_load_from_file(path, params);
        return tokenizer && llama_vocab_n_tokens(llama_model_get_vocab(tokenizer)) == 58836;
    }
};

struct workspace {
    ggml_context* ctx = ggml_init({8 * 1024 * 1024, nullptr, true});
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ~workspace() {
        ggml_gallocr_free(alloc);
        ggml_backend_free(cpu);
        ggml_free(ctx);
    }
};

inline std::vector<float> project(enc_model& m, const std::vector<float>& features,
                                  const std::vector<int32_t>& tokens) {
    workspace work;
    auto* c = work.ctx;
    const int frames = int(features.size() / 512);
    auto* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, frames);
    ggml_set_input(input);
    auto* x = lin(c, m.g("ctc_decoder.linear1.weight"), m.g("ctc_decoder.linear1.bias"), input);
    x = lin(c, m.g("ctc_decoder.linear2.weight"), m.g("ctc_decoder.linear2.bias"), ggml_relu(c, x));
    for (int i = 0; i < 5; ++i)
        x = adp_layer(c, m, "ctc_decoder.blocks." + std::to_string(i) + ".", x, frames);

    // Project only blank and the target labels, rather than allocating
    // 60,515 floats per frame. Repeated positions intentionally share rows.
    std::vector<int32_t> ids = {60514};
    ids.insert(ids.end(), tokens.begin(), tokens.end());
    auto* indices = ggml_new_tensor_1d(c, GGML_TYPE_I32, ids.size());
    ggml_set_input(indices);
    auto* w = ggml_get_rows(c, m.g("ctc.ctc_lo.weight"), indices);
    auto* logits = ggml_mul_mat(c, w, x);
    ggml_set_output(logits);
    auto* graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, logits);
    if (!ggml_gallocr_alloc_graph(work.alloc, graph)) return {};
    ggml_backend_tensor_set(input, features.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(indices, ids.data(), 0, ggml_nbytes(indices));
    ggml_backend_cpu_set_n_threads(work.cpu, 8);
    if (ggml_backend_graph_compute(work.cpu, graph) != GGML_STATUS_SUCCESS) return {};
    std::vector<float> values(size_t(frames) * ids.size());
    ggml_backend_tensor_get(logits, values.data(), 0, ggml_nbytes(logits));
    const float* bias = ggml_get_data_f32(m.g("ctc.ctc_lo.bias"));
    for (size_t t = 0; t < values.size(); t += ids.size())
        for (size_t i = 0; i < ids.size(); ++i) values[t + i] += bias[ids[i]];
    return values;
}

inline bool timestamp(head& h, const std::vector<float>& features, const std::string& text,
                      int64_t start_ms, int64_t end_ms, std::vector<stamp>& out) {
    if (text.empty()) return true;
    if (!valid_utf8(text)) return false;
    const int frames = int(features.size() / 512);
    const auto* vocab = llama_model_get_vocab(h.tokenizer);
    std::vector<int32_t> ids(text.size());
    const int count = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(),
                                     int(ids.size()), false, false);
    if (count < 1 || count > frames) return false;
    ids.resize(count);
    std::vector<std::string> pieces;
    size_t offset = 0;
    for (int32_t id : ids) {
        if (id < 0 || id >= 58836 || id == 48474) return false;
        char buf[128];
        const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        if (n <= 0 || text.compare(offset, n, buf, n) != 0) return false;
        pieces.emplace_back(buf, n);
        offset += n;
    }
    if (offset != text.size()) return false;
    const auto spans = align(ids, project(h.model, features, ids), frames);
    return append(out, pieces, spans, start_ms, end_ms);
}

inline void print(const std::string& text, const std::vector<stamp>& times) {
    printf("{\"text\":%s,\"timestamps\":[", quote(text).c_str());
    bool first = true;
    for (const auto& t : times) {
        printf("%s{\"token\":%s,\"start_time\":%.3f,\"end_time\":%.3f}",
               first ? "" : ",", quote(t.text).c_str(), t.start_ms / 1000., t.end_ms / 1000.);
        first = false;
    }
    puts("]}");
}
} // namespace nano_ctc
