#define DAUGHTER_EXPORTS
#include "daughter_engine.h"
#include "daughter_common.cuh"
#include "ptx_primitives.cuh"
#include "ptx_tc_megakernel.cuh"
#include "ptx_b1_megakernel.cuh"
#include "ptx_b300_megakernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Minimal Pure-C++ JSON + Safetensors Loader
// ============================================================================
static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

static std::string parse_json_string(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            char c = s[i++];
            switch (c) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 <= s.size()) {
                        uint32_t cp = std::stoul(s.substr(i, 4), nullptr, 16);
                        i += 4;
                        append_utf8(out, cp);
                    }
                    break;
                }
                default: out.push_back(c); break;
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

static int64_t parse_json_int(const std::string& s, size_t& i) {
    skip_ws(s, i);
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    return std::stoll(s.substr(start, i - start));
}

static bool load_vocab_json(const std::string& path, std::vector<std::string>& vocab) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = s.find("\"vocab\"");
    if (pos == std::string::npos) return false;
    pos = s.find('[', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    vocab.clear();
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] == ']') break;
        vocab.push_back(parse_json_string(s, pos));
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
    }
    return vocab.size() == VOCAB;
}

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t data_begin = 0;
    size_t data_end = 0;
};

static bool load_safetensors(
    const std::string& path,
    std::map<std::string, std::vector<double>>& tensors
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (64ULL << 20)) return false;

    std::string hdr(hdr_len, '\0');
    f.read(&hdr[0], hdr_len);
    if (!f) return false;

    std::streampos data_start = f.tellg();
    f.seekg(0, std::ios::end);
    size_t data_bytes = static_cast<size_t>(f.tellg() - data_start);
    f.seekg(data_start);
    std::vector<unsigned char> raw(data_bytes);
    f.read(reinterpret_cast<char*>(raw.data()), data_bytes);
    if (!f) return false;

    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] == '}') break;
        std::string name = parse_json_string(hdr, i);
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ':') ++i;
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') return false;
        ++i;

        TensorInfo info;
        int depth = 1;
        while (i < hdr.size() && depth > 0) {
            skip_ws(hdr, i);
            if (hdr[i] == '}') { ++i; --depth; break; }
            if (hdr[i] == ',') { ++i; continue; }
            std::string key = parse_json_string(hdr, i);
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ':') ++i;
            skip_ws(hdr, i);
            if (key == "dtype") {
                info.dtype = parse_json_string(hdr, i);
            } else if (key == "shape") {
                if (hdr[i] == '[') ++i;
                while (i < hdr.size() && hdr[i] != ']') {
                    skip_ws(hdr, i);
                    if (hdr[i] == ']') break;
                    info.shape.push_back(parse_json_int(hdr, i));
                    skip_ws(hdr, i);
                    if (hdr[i] == ',') ++i;
                }
                if (i < hdr.size() && hdr[i] == ']') ++i;
            } else if (key == "data_offsets") {
                if (hdr[i] == '[') ++i;
                info.data_begin = static_cast<size_t>(parse_json_int(hdr, i));
                skip_ws(hdr, i);
                if (hdr[i] == ',') ++i;
                info.data_end = static_cast<size_t>(parse_json_int(hdr, i));
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ']') ++i;
            } else {
                if (hdr[i] == '"') parse_json_string(hdr, i);
                else while (i < hdr.size() && hdr[i] != ',' && hdr[i] != '}') ++i;
            }
        }
        if (name != "__metadata__" && info.dtype == "F32") {
            size_t cnt = (info.data_end - info.data_begin) / sizeof(float);
            std::vector<double> dst(cnt);
            const float* src = reinterpret_cast<const float*>(raw.data() + info.data_begin);
            for (size_t k = 0; k < cnt; ++k) dst[k] = static_cast<double>(src[k]);
            tensors[name] = std::move(dst);
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return !tensors.empty();
}

static void matmul_dd(const double* A, const double* B, double* C, int M, int K, int N, bool transA, bool transB) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = transA ? A[k * M + m] : A[m * K + k];
                double b = transB ? B[n * K + k] : B[k * N + n];
                s += a * b;
            }
            C[m * N + n] = s;
        }
    }
}

static void rms_norm_rows(const double* X, double* Y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < cols; ++c) sq += X[r * cols + c] * X[r * cols + c];
        double inv = 1.0 / std::sqrt(sq / cols + 1e-6);
        for (int c = 0; c < cols; ++c) Y[r * cols + c] = X[r * cols + c] * inv;
    }
}

// ============================================================================
// Engine Struct & Buffer Management (Pure PTX: FP16 + MMA uint4 L2-pinned)
// ============================================================================
struct DaughterEngine {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> tok2id;

    __half* d_weights_fp16 = nullptr; // Contiguous [FP16 weights (2.06 MB) | MMA uint4 weights (0.48 MB)]
    uint4*  d_weights_mma  = nullptr; // Alias inside d_weights_fp16 allocation (L2-pinned together!)

    int*    d_prompt_ids     = nullptr; size_t cap_prompt_ids = 0;
    int*    d_prompt_offsets = nullptr; size_t cap_prompt_meta = 0;
    int*    d_prompt_lens    = nullptr;
    int*    d_out_tokens     = nullptr; size_t cap_out_tokens = 0;
    int*    h_out_pinned     = nullptr; size_t cap_out_pinned = 0;
    __half* d_tc_H1          = nullptr; size_t cap_tc_kv = 0;
    __half* d_tc_H2          = nullptr;
    float*  d_out_logprobs   = nullptr; size_t cap_out_logprobs = 0;

    // 5-kernel specialized high-occupancy Blackwell/large-smem PTX workspace (lazily allocated)
    float*    d_b5_X         = nullptr; size_t cap_b5_B = 0;
    __half*   d_b5_H0        = nullptr;
    __half*   d_b5_Q         = nullptr;
    __half*   d_b5_ctx       = nullptr;
    __half*   d_b5_pq        = nullptr;
    __half*   d_b5_log       = nullptr;
    uint16_t* d_b5_win       = nullptr;
    uint64_t* d_b5_rng       = nullptr;
    uint64_t* d_b5_seed      = nullptr;

    // Cached CUDA Graph for repeated 5-kernel generation shapes (seed- & prompt-agnostic!)
    cudaGraph_t     b5_graph      = nullptr;
    cudaGraphExec_t b5_graph_exec = nullptr;
    int             b5_g_plen     = 0;
    int             b5_g_B        = 0;
    int             b5_g_ngen     = 0;
    float           b5_g_temp     = -999.0f;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop  = nullptr;

    int l2_persist_max = 0;
    int optin_smem_max = 0;
    int smem_ptx_b1 = 0;
    int smem_ptx_tc = 0;
    bool use_b5_pipeline = false;
};

template <typename T>
static bool ensure_buf(T** ptr, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (*ptr) cudaFree(*ptr);
    if (cudaMalloc(ptr, need * sizeof(T)) != cudaSuccess) { *ptr = nullptr; cap = 0; return false; }
    cap = need;
    return true;
}

static void invalidate_b5_graph(DaughterEngine* eng) {
    if (eng->b5_graph_exec) { cudaGraphExecDestroy(eng->b5_graph_exec); eng->b5_graph_exec = nullptr; }
    if (eng->b5_graph)      { cudaGraphDestroy(eng->b5_graph);          eng->b5_graph      = nullptr; }
    eng->b5_g_B = 0;
}

static bool ensure_b5_scratch(DaughterEngine* eng, int batch_size) {
    if (static_cast<size_t>(batch_size) <= eng->cap_b5_B) return true;
    invalidate_b5_graph(eng);
    if (eng->d_b5_X)   cudaFree(eng->d_b5_X);
    if (eng->d_b5_H0)  cudaFree(eng->d_b5_H0);
    if (eng->d_b5_Q)   cudaFree(eng->d_b5_Q);
    if (eng->d_b5_ctx) cudaFree(eng->d_b5_ctx);
    if (eng->d_b5_pq)  cudaFree(eng->d_b5_pq);
    if (eng->d_b5_log) cudaFree(eng->d_b5_log);
    if (eng->d_b5_win) cudaFree(eng->d_b5_win);
    if (eng->d_b5_rng) cudaFree(eng->d_b5_rng);
    size_t B = static_cast<size_t>(batch_size);
    if (cudaMalloc(&eng->d_b5_X,   B * D      * sizeof(float))    != cudaSuccess ||
        cudaMalloc(&eng->d_b5_H0,  B * D      * sizeof(__half))   != cudaSuccess ||
        cudaMalloc(&eng->d_b5_Q,   B * 512    * sizeof(__half))   != cudaSuccess ||
        cudaMalloc(&eng->d_b5_ctx, B * 256    * sizeof(__half))   != cudaSuccess ||
        cudaMalloc(&eng->d_b5_pq,  B * 256    * sizeof(__half))   != cudaSuccess ||
        cudaMalloc(&eng->d_b5_log, B * VOCAB  * sizeof(__half))   != cudaSuccess ||
        cudaMalloc(&eng->d_b5_win, B * PERIOD * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&eng->d_b5_rng, B          * sizeof(uint64_t)) != cudaSuccess) {
        eng->d_b5_X = nullptr; eng->d_b5_H0 = eng->d_b5_Q = eng->d_b5_ctx = eng->d_b5_pq = eng->d_b5_log = nullptr;
        eng->d_b5_win = nullptr; eng->d_b5_rng = nullptr;
        eng->cap_b5_B = 0;
        return false;
    }
    if (!eng->d_b5_seed && cudaMalloc(&eng->d_b5_seed, sizeof(uint64_t)) != cudaSuccess) return false;
    eng->cap_b5_B = B;
    return true;
}

static void launch_b5_generate_steps(
    DaughterEngine* eng,
    int prompt_len,
    int batch_size,
    int n_gen,
    float temperature
) {
    ModelWeights<__half> W{eng->d_weights_fp16};
    MMAWeights WM{eng->d_weights_mma};

    int init_start = 0;
    if (prompt_len > PERIOD) {
        init_start = ((prompt_len - 1 - HALF_PERIOD) / HALF_PERIOD) * HALF_PERIOD;
    }
    int L = prompt_len - init_start;

    int g8  = (batch_size + 7) / 8;
    int g64 = (batch_size + 63) / 64;
    cudaStream_t st = eng->stream;

    b5_init_state<<<(batch_size + 255) / 256, 256, 0, st>>>(
        eng->d_prompt_ids, init_start, L, eng->d_b5_seed, eng->d_b5_win, eng->d_b5_rng, batch_size
    );

    // Prefill positions 0 .. L - 2
    for (int t = 0; t < L - 1; ++t) {
        b5_k1_l0_attn<<<g8, 256, 0, st>>>(W, eng->d_b5_win, batch_size, t, eng->d_b5_X, eng->d_b5_H0);
        b5_k2_l0_mlp_l1q<<<g64, 256, B5_K2_SMEM, st>>>(WM, eng->d_b5_H0, eng->d_b5_X, eng->d_tc_H1, eng->d_b5_Q, batch_size, t);
        b5_k3_l1_flash_tc<<<g8, 256, 0, st>>>(W, eng->d_b5_Q, eng->d_tc_H1, eng->d_b5_ctx, batch_size, t);
        b5_k4_l1_wvo_mlp_out<<<g64, 256, B5_K4_SMEM, st>>>(W, WM, eng->d_b5_ctx, eng->d_b5_X, eng->d_tc_H2, eng->d_b5_pq, eng->d_b5_log, batch_size, t, false);
    }

    // Autoregressive generation loop with exact 128 -> 64 sliding-window resets
    for (int step = 0; step < n_gen; ++step) {
        int t = L - 1;
        bool will_reset = (step + 1 < n_gen) && (L == PERIOD);
        bool write_next = (step + 1 < n_gen) && !will_reset;

        b5_k1_l0_attn<<<g8, 256, 0, st>>>(W, eng->d_b5_win, batch_size, t, eng->d_b5_X, eng->d_b5_H0);
        b5_k2_l0_mlp_l1q<<<g64, 256, B5_K2_SMEM, st>>>(WM, eng->d_b5_H0, eng->d_b5_X, eng->d_tc_H1, eng->d_b5_Q, batch_size, t);
        b5_k3_l1_flash_tc<<<g8, 256, 0, st>>>(W, eng->d_b5_Q, eng->d_tc_H1, eng->d_b5_ctx, batch_size, t);
        b5_k4_l1_wvo_mlp_out<<<g64, 256, B5_K4_SMEM, st>>>(W, WM, eng->d_b5_ctx, eng->d_b5_X, eng->d_tc_H2, eng->d_b5_pq, eng->d_b5_log, batch_size, t, true);
        if (temperature <= 0.0f) {
            b5_k5_ptr_sample_tc<1><<<g8, 256, 0, st>>>(
                W, eng->d_b5_pq, eng->d_tc_H2, eng->d_b5_log, eng->d_b5_win, eng->d_b5_rng,
                eng->d_out_tokens, nullptr, batch_size, n_gen, step, t, 0, temperature, write_next
            );
        } else {
            b5_k5_ptr_sample_tc<0><<<g8, 256, 0, st>>>(
                W, eng->d_b5_pq, eng->d_tc_H2, eng->d_b5_log, eng->d_b5_win, eng->d_b5_rng,
                eng->d_out_tokens, nullptr, batch_size, n_gen, step, t, 0, temperature, write_next
            );
        }

        if (step + 1 < n_gen) {
            if (will_reset) {
                b5_shift_and_append_64<<<g8, 256, 0, st>>>(eng->d_b5_win, eng->d_out_tokens, batch_size, n_gen, step);
                for (int rt = 0; rt < HALF_PERIOD; ++rt) {
                    b5_k1_l0_attn<<<g8, 256, 0, st>>>(W, eng->d_b5_win, batch_size, rt, eng->d_b5_X, eng->d_b5_H0);
                    b5_k2_l0_mlp_l1q<<<g64, 256, B5_K2_SMEM, st>>>(WM, eng->d_b5_H0, eng->d_b5_X, eng->d_tc_H1, eng->d_b5_Q, batch_size, rt);
                    b5_k3_l1_flash_tc<<<g8, 256, 0, st>>>(W, eng->d_b5_Q, eng->d_tc_H1, eng->d_b5_ctx, batch_size, rt);
                    b5_k4_l1_wvo_mlp_out<<<g64, 256, B5_K4_SMEM, st>>>(W, WM, eng->d_b5_ctx, eng->d_b5_X, eng->d_tc_H2, eng->d_b5_pq, eng->d_b5_log, batch_size, rt, false);
                }
                L = HALF_PERIOD + 1;
            } else {
                L += 1;
            }
        }
    }
}

static bool ensure_tc_kv(DaughterEngine* eng, int batch_size) {
    size_t need = static_cast<size_t>(batch_size) * PERIOD * D;
    if (need <= eng->cap_tc_kv) return true;
    if (eng->d_tc_H1) cudaFree(eng->d_tc_H1);
    if (eng->d_tc_H2) cudaFree(eng->d_tc_H2);
    if (cudaMalloc(&eng->d_tc_H1, need * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&eng->d_tc_H2, need * sizeof(__half)) != cudaSuccess) {
        eng->d_tc_H1 = eng->d_tc_H2 = nullptr;
        eng->cap_tc_kv = 0;
        return false;
    }
    eng->cap_tc_kv = need;
    return true;
}

static void pin_weights_l2(DaughterEngine* eng) {
    if (eng->l2_persist_max <= 0) return;
    cudaStreamAttrValue attr{};
    size_t fp16_bytes = (TOTAL_WEIGHTS * sizeof(__half) + 15) & ~size_t(15);
    size_t total_half_and_mma = fp16_bytes + TOTAL_MMA_U4 * sizeof(uint4);
    attr.accessPolicyWindow.base_ptr  = eng->d_weights_fp16;
    attr.accessPolicyWindow.num_bytes = std::min<size_t>(total_half_and_mma, eng->l2_persist_max);
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(eng->stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

// ============================================================================
// Public C API Implementation
// ============================================================================
extern "C" {

DAUGHTER_API DaughterEngine* daughter_create(const char* model_dir) {
    if (!model_dir) return nullptr;
    std::string dir(model_dir);
    auto* eng = new DaughterEngine();
    if (!load_vocab_json(dir + "/config.json", eng->vocab)) { delete eng; return nullptr; }
    for (int i = 0; i < VOCAB; ++i) eng->tok2id[eng->vocab[i]] = i;

    std::map<std::string, std::vector<double>> W;
    if (!load_safetensors(dir + "/model.safetensors", W)) { delete eng; return nullptr; }

    std::vector<double> blob_f64(TOTAL_WEIGHTS, 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));

    std::vector<double> tmp_128x384(D * VOCAB);
    matmul_dd(W["input.meaning"].data(), W["descriptors"].data(), tmp_128x384.data(), D, D, VOCAB, false, false);
    std::vector<double> embed_d(VOCAB * D);
    for (int v = 0; v < VOCAB; ++v)
        for (int d = 0; d < D; ++d)
            embed_d[v * D + d] = W["input.word"][d * VOCAB + v] + tmp_128x384[d * VOCAB + v];
    std::copy(embed_d.begin(), embed_d.end(), blob_f64.begin() + OFF_EMBED);

    matmul_dd(W["output.meaning"].data(), W["descriptors"].data(), tmp_128x384.data(), D, D, VOCAB, false, false);
    std::vector<double> unembed_d(VOCAB * D);
    for (int v = 0; v < VOCAB; ++v)
        for (int d = 0; d < D; ++d)
            unembed_d[v * D + d] = W["output.word"][d * VOCAB + v] + tmp_128x384[d * VOCAB + v];
    std::copy(unembed_d.begin(), unembed_d.end(), blob_f64.begin() + OFF_OUT_W);

    std::vector<double> emb_norm(VOCAB * D);
    rms_norm_rows(embed_d.data(), emb_norm.data(), VOCAB, D);

    for (int h = 0; h < 2; ++h) {
        std::string pfx = "layers.0.heads." + std::to_string(h);
        const auto& Wq = W[pfx + ".q"];
        const auto& Wk = W[pfx + ".k"];
        const auto& Wv = W[pfx + ".v"];
        const auto& Wo = W[pfx + ".o"];

        std::vector<double> qt(VOCAB * HALF_D), qb(VOCAB * HALF_D);
        std::vector<double> kt(VOCAB * HALF_D), kb(VOCAB * HALF_D);
        matmul_dd(emb_norm.data(), Wq.data(),              qt.data(), VOCAB, D, HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wq.data() + HALF_D * D, qb.data(), VOCAB, D, HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wk.data(),              kt.data(), VOCAB, D, HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wk.data() + HALF_D * D, kb.data(), VOCAB, D, HALF_D, false, true);

        std::vector<double> Sp(VOCAB * VOCAB), Sc(VOCAB * VOCAB);
        matmul_dd(qt.data(), kt.data(), Sp.data(), VOCAB, HALF_D, VOCAB, false, true);
        matmul_dd(qb.data(), kb.data(), Sc.data(), VOCAB, HALF_D, VOCAB, false, true);
        for (double& v : Sp) v *= inv_sqrt_d;
        for (double& v : Sc) v *= inv_sqrt_d;
        std::copy(Sc.begin(), Sc.end(), blob_f64.begin() + (h == 0 ? OFF_S0_CURR : OFF_S1_CURR));
        std::copy(Sp.begin(), Sp.end(), blob_f64.begin() + (h == 0 ? OFF_S0_PREV : OFF_S1_PREV));

        std::vector<double> Wvo(D * D), Vh(VOCAB * D);
        matmul_dd(Wo.data(), Wv.data(), Wvo.data(), D, D, D, false, false);
        matmul_dd(emb_norm.data(), Wvo.data(), Vh.data(), VOCAB, D, D, false, true);
        std::copy(Vh.begin(), Vh.end(), blob_f64.begin() + (h == 0 ? OFF_V0 : OFF_V1));
    }

    std::copy(W["layers.0.first"].begin(),  W["layers.0.first"].end(),  blob_f64.begin() + OFF_W0_MLP1);
    std::copy(W["layers.0.second"].begin(), W["layers.0.second"].end(), blob_f64.begin() + OFF_W0_MLP2);

    for (int h = 0; h < 2; ++h) {
        std::string pfx = "layers.1.heads." + std::to_string(h);
        const auto& Wq = W[pfx + ".q"];
        const auto& Wk = W[pfx + ".k"];
        const auto& Wv = W[pfx + ".v"];
        const auto& Wo = W[pfx + ".o"];

        std::vector<double> Mp(D * D), Mc(D * D), Wvo(D * D);
        matmul_dd(Wk.data(),              Wq.data(),              Mp.data(), D, HALF_D, D, true, false);
        matmul_dd(Wk.data() + HALF_D * D, Wq.data() + HALF_D * D, Mc.data(), D, HALF_D, D, true, false);
        for (double& v : Mp) v *= inv_sqrt_d;
        for (double& v : Mc) v *= inv_sqrt_d;
        matmul_dd(Wo.data(), Wv.data(), Wvo.data(), D, D, D, false, false);

        std::copy(Mp.begin(),  Mp.end(),  blob_f64.begin() + OFF_L1_M + (h * 2 + 0) * D * D);
        std::copy(Mc.begin(),  Mc.end(),  blob_f64.begin() + OFF_L1_M + (h * 2 + 1) * D * D);
        std::copy(Wvo.begin(), Wvo.end(), blob_f64.begin() + OFF_L1_WVO + h * D * D);
    }

    std::copy(W["layers.1.first"].begin(),  W["layers.1.first"].end(),  blob_f64.begin() + OFF_W1_MLP1);
    std::copy(W["layers.1.second"].begin(), W["layers.1.second"].end(), blob_f64.begin() + OFF_W1_MLP2);

    {
        const auto& Wpq = W["pointer.q"];
        const auto& Wpk = W["pointer.k"];
        std::vector<double> Mpp(D * D), Mpc(D * D);
        matmul_dd(Wpk.data(),              Wpq.data(),              Mpp.data(), D, HALF_D, D, true, false);
        matmul_dd(Wpk.data() + HALF_D * D, Wpq.data() + HALF_D * D, Mpc.data(), D, HALF_D, D, true, false);
        for (double& v : Mpp) v *= inv_sqrt_d;
        for (double& v : Mpc) v *= inv_sqrt_d;
        std::copy(Mpp.begin(), Mpp.end(), blob_f64.begin() + OFF_OUT_W + VOCAB * D);
        std::copy(Mpc.begin(), Mpc.end(), blob_f64.begin() + OFF_OUT_W + (VOCAB + D) * D);
    }

    std::copy(W["bias"].begin(), W["bias"].end(), blob_f64.begin() + OFF_BIAS);
    for (int i = 0; i < 3; ++i) {
        const auto& P = W["position." + std::to_string(i)];
        std::copy(P.begin(), P.end(), blob_f64.begin() + OFF_POS + i * PERIOD * PERIOD);
    }

    std::vector<__half> h_fp16(TOTAL_WEIGHTS);
    for (size_t k = 0; k < TOTAL_WEIGHTS; ++k) {
        double v16 = blob_f64[k];
        if (k >= OFF_L1_M && k < OFF_L1_M + 512 * D) v16 *= SCALE_M1_UP;
        else if (k >= OFF_L1_WVO && k < OFF_L1_WVO + 256 * D) v16 *= SCALE_WVO_UP;
        else if (k >= OFF_OUT_W + VOCAB * D && k < OFF_OUT_W + 640 * D) v16 *= SCALE_MP_UP;
        else if (k >= OFF_POS) {
            size_t idx = (k - OFF_POS) % (PERIOD * PERIOD);
            if (static_cast<int>(idx % PERIOD) > static_cast<int>(idx / PERIOD)) v16 = 0.0;
        }
        h_fp16[k] = __float2half(static_cast<float>(v16));
    }

    // Pre-pack 9 FP16 weight matrices into native Ampere mma.sync.m16n8k16 uint4 layout (480 KB)
    std::vector<uint4> h_mma(TOTAL_MMA_U4);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W0_MLP1,              h_mma.data() + MMA_OFF_W0_MLP1, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W0_MLP2,              h_mma.data() + MMA_OFF_W0_MLP2, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_L1_M,                 h_mma.data() + MMA_OFF_L1_M,    512,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_L1_WVO,               h_mma.data() + MMA_OFF_L1_WVO0, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_L1_WVO + 128 * D,     h_mma.data() + MMA_OFF_L1_WVO1, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W1_MLP1,              h_mma.data() + MMA_OFF_W1_MLP1, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W1_MLP2,              h_mma.data() + MMA_OFF_W1_MLP2, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_OUT_W,                h_mma.data() + MMA_OFF_UNEMBED, VOCAB, D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_OUT_W + VOCAB * D,    h_mma.data() + MMA_OFF_PTR_Q,   2 * D, D);

    if (cudaStreamCreate(&eng->stream) != cudaSuccess) { delete eng; return nullptr; }
    cudaEventCreate(&eng->ev_start);
    cudaEventCreate(&eng->ev_stop);

    size_t fp16_bytes = (TOTAL_WEIGHTS * sizeof(__half) + 15) & ~size_t(15);
    size_t mma_bytes  = TOTAL_MMA_U4 * sizeof(uint4);
    if (cudaMalloc(&eng->d_weights_fp16, fp16_bytes + mma_bytes) != cudaSuccess) {
        daughter_destroy(eng);
        return nullptr;
    }
    eng->d_weights_mma = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(eng->d_weights_fp16) + fp16_bytes);

    cudaMemcpyAsync(eng->d_weights_fp16, h_fp16.data(), TOTAL_WEIGHTS * sizeof(__half), cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_weights_mma,  h_mma.data(),  mma_bytes, cudaMemcpyHostToDevice, eng->stream);

    size_t p_off_h1 = (sizeof(PTXB1Smem) + 15) & ~size_t(15);
    size_t p_off_h2 = (p_off_h1 + PERIOD * PTX_H_STRIDE * sizeof(__half) + 15) & ~size_t(15);
    eng->smem_ptx_b1 = static_cast<int>(p_off_h2 + PERIOD * PTX_H_STRIDE * sizeof(__half));
    eng->smem_ptx_tc = static_cast<int>((sizeof(PTXTCWorkspaceCompact) + 15) & ~size_t(15));

    cudaDeviceGetAttribute(&eng->optin_smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    // Use the 5-kernel high-occupancy pure-PTX pipeline on large-smem GPUs (>= 200 KB: H100/B200/B300)
    const char* force_b5 = std::getenv("DAUGHTER_FORCE_B5");
    eng->use_b5_pipeline = (eng->optin_smem_max >= 200 * 1024) || (force_b5 && force_b5[0] == '1');

    cudaFuncSetAttribute(ptx_b1_megakernel_generate<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_b1);
    cudaFuncSetAttribute(ptx_b1_megakernel_generate<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_b1);
    cudaFuncSetAttribute(ptx_tc_megakernel_generate,        cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_tc);
    cudaFuncSetAttribute(ptx_tc_megakernel_forward,         cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_tc);
    if (eng->use_b5_pipeline) {
        cudaFuncSetAttribute(b5_k2_l0_mlp_l1q,     cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(B5_K2_SMEM));
        cudaFuncSetAttribute(b5_k4_l1_wvo_mlp_out, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(B5_K4_SMEM));
    }

    cudaDeviceGetAttribute(&eng->l2_persist_max, cudaDevAttrMaxPersistingL2CacheSize, 0);
    if (eng->l2_persist_max > 0) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, eng->l2_persist_max);
        pin_weights_l2(eng);
    }

    cudaStreamSynchronize(eng->stream);
    return eng;
}

DAUGHTER_API void daughter_destroy(DaughterEngine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    invalidate_b5_graph(eng);
    if (eng->d_weights_fp16)   cudaFree(eng->d_weights_fp16);
    if (eng->d_prompt_ids)     cudaFree(eng->d_prompt_ids);
    if (eng->d_prompt_offsets) cudaFree(eng->d_prompt_offsets);
    if (eng->d_prompt_lens)    cudaFree(eng->d_prompt_lens);
    if (eng->d_out_tokens)     cudaFree(eng->d_out_tokens);
    if (eng->h_out_pinned)     cudaFreeHost(eng->h_out_pinned);
    if (eng->d_tc_H1)          cudaFree(eng->d_tc_H1);
    if (eng->d_tc_H2)          cudaFree(eng->d_tc_H2);
    if (eng->d_out_logprobs)   cudaFree(eng->d_out_logprobs);
    if (eng->d_b5_X)           cudaFree(eng->d_b5_X);
    if (eng->d_b5_H0)          cudaFree(eng->d_b5_H0);
    if (eng->d_b5_Q)           cudaFree(eng->d_b5_Q);
    if (eng->d_b5_ctx)         cudaFree(eng->d_b5_ctx);
    if (eng->d_b5_pq)          cudaFree(eng->d_b5_pq);
    if (eng->d_b5_log)         cudaFree(eng->d_b5_log);
    if (eng->d_b5_win)         cudaFree(eng->d_b5_win);
    if (eng->d_b5_rng)         cudaFree(eng->d_b5_rng);
    if (eng->d_b5_seed)        cudaFree(eng->d_b5_seed);
    if (eng->ev_start)         cudaEventDestroy(eng->ev_start);
    if (eng->ev_stop)          cudaEventDestroy(eng->ev_stop);
    if (eng->stream)           cudaStreamDestroy(eng->stream);
    delete eng;
}

DAUGHTER_API int daughter_vocab_size(const DaughterEngine* eng) { return eng ? VOCAB : 0; }
DAUGHTER_API int daughter_period(const DaughterEngine* eng) { return eng ? PERIOD : 0; }
DAUGHTER_API const char* daughter_vocab_token(const DaughterEngine* eng, int id) {
    if (!eng || id < 0 || id >= VOCAB) return "";
    return eng->vocab[id].c_str();
}

DAUGHTER_API int daughter_encode(const DaughterEngine* eng, const char* utf8_text, int* out_ids, int max_ids) {
    if (!eng || !utf8_text || !out_ids || max_ids <= 0) return 0;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(utf8_text);
    int n = 0;
    while (*p && n < max_ids) {
        int len = 1;
        if ((*p & 0xE0) == 0xC0) len = 2;
        else if ((*p & 0xF0) == 0xE0) len = 3;
        else if ((*p & 0xF8) == 0xF0) len = 4;
        std::string ch(reinterpret_cast<const char*>(p), len);
        auto it = eng->tok2id.find(ch);
        out_ids[n++] = (it != eng->tok2id.end()) ? it->second : 1;
        p += len;
    }
    return n;
}

DAUGHTER_API int daughter_decode(const DaughterEngine* eng, const int* ids, int n_ids, char* out_utf8, int max_bytes) {
    if (!eng || !ids || !out_utf8 || max_bytes <= 0) return 0;
    int pos = 0;
    for (int i = 0; i < n_ids; ++i) {
        int id = ids[i];
        const std::string& tok = (id >= 0 && id < VOCAB) ? eng->vocab[id] : eng->vocab[1];
        if (pos + static_cast<int>(tok.size()) >= max_bytes) break;
        std::memcpy(out_utf8 + pos, tok.data(), tok.size());
        pos += static_cast<int>(tok.size());
    }
    out_utf8[pos] = '\0';
    return pos;
}

DAUGHTER_API int daughter_generate_batch(
    DaughterEngine* eng,
    const int* prompt_ids,
    int prompt_len,
    int batch_size,
    int n_gen,
    float temperature,
    uint64_t seed,
    DaughterPrecision precision,
    int* out_tokens,
    float* out_kernel_ms
) {
    if (!eng || !prompt_ids || prompt_len <= 0 || batch_size <= 0 || n_gen <= 0 || !out_tokens) return -1;
    if (!ensure_buf(&eng->d_prompt_ids, eng->cap_prompt_ids, static_cast<size_t>(prompt_len))) return -2;
    size_t total_out = static_cast<size_t>(batch_size) * static_cast<size_t>(n_gen);
    if (!ensure_buf(&eng->d_out_tokens, eng->cap_out_tokens, total_out)) return -3;

    cudaMemcpyAsync(eng->d_prompt_ids, prompt_ids, prompt_len * sizeof(int), cudaMemcpyHostToDevice, eng->stream);

    DaughterPrecision eff = precision;
    if (eff == DAUGHTER_AUTO) {
        eff = (batch_size >= 256) ? DAUGHTER_PTX_TC : DAUGHTER_PTX_B1;
    }

    ModelWeights<__half> W{eng->d_weights_fp16};
    MMAWeights WM{eng->d_weights_mma};

    if (eff == DAUGHTER_PTX_TC) {
        size_t prev_p = eng->cap_prompt_ids, prev_o = eng->cap_out_tokens, prev_kv = eng->cap_tc_kv;
        if (!ensure_tc_kv(eng, batch_size)) return -4;
        if (eng->use_b5_pipeline && batch_size >= 4096) {
            if (!ensure_b5_scratch(eng, batch_size)) return -4;
            if (prev_p != eng->cap_prompt_ids || prev_o != eng->cap_out_tokens || prev_kv != eng->cap_tc_kv) {
                invalidate_b5_graph(eng);
            }
            cudaMemcpyAsync(eng->d_b5_seed, &seed, sizeof(uint64_t), cudaMemcpyHostToDevice, eng->stream);
            bool graph_hit = (eng->b5_graph_exec != nullptr &&
                              eng->b5_g_plen == prompt_len &&
                              eng->b5_g_B == batch_size &&
                              eng->b5_g_ngen == n_gen &&
                              eng->b5_g_temp == temperature);
            if (!graph_hit) {
                invalidate_b5_graph(eng);
                cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeThreadLocal);
                launch_b5_generate_steps(eng, prompt_len, batch_size, n_gen, temperature);
                cudaError_t cerr = cudaStreamEndCapture(eng->stream, &eng->b5_graph);
                if (cerr == cudaSuccess && eng->b5_graph != nullptr) {
                    if (cudaGraphInstantiate(&eng->b5_graph_exec, eng->b5_graph, nullptr, nullptr, 0) == cudaSuccess) {
                        eng->b5_g_plen = prompt_len;
                        eng->b5_g_B    = batch_size;
                        eng->b5_g_ngen = n_gen;
                        eng->b5_g_temp = temperature;
                        graph_hit = true;
                    } else {
                        invalidate_b5_graph(eng);
                    }
                }
            }
            if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
            if (graph_hit) {
                cudaGraphLaunch(eng->b5_graph_exec, eng->stream);
            } else {
                launch_b5_generate_steps(eng, prompt_len, batch_size, n_gen, temperature);
            }
            if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
        } else {
            int grid = (batch_size + PTX_TC_M - 1) / PTX_TC_M;
            if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
            ptx_tc_megakernel_generate<<<grid, PTX_TC_THREADS, eng->smem_ptx_tc, eng->stream>>>(
                W, WM, eng->d_prompt_ids, prompt_len, batch_size, n_gen, temperature, seed,
                eng->d_tc_H1, eng->d_tc_H2, eng->d_out_tokens
            );
            if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
        }
    } else {
        bool needs_tc_reset = (prompt_len > 12) || (prompt_len + n_gen - 1 > PERIOD);
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        if (needs_tc_reset) {
            ptx_b1_megakernel_generate<true><<<batch_size, PTX_B1_THREADS, eng->smem_ptx_b1, eng->stream>>>(
                W, WM, eng->d_prompt_ids, nullptr, nullptr, prompt_len, n_gen, temperature, seed,
                eng->d_out_tokens
            );
        } else {
            ptx_b1_megakernel_generate<false><<<batch_size, PTX_B1_THREADS, eng->smem_ptx_b1, eng->stream>>>(
                W, WM, eng->d_prompt_ids, nullptr, nullptr, prompt_len, n_gen, temperature, seed,
                eng->d_out_tokens
            );
        }
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    }

    bool used_pinned = false;
    if (total_out >= 65536) {
        if (total_out > eng->cap_out_pinned) {
            if (eng->h_out_pinned) { cudaFreeHost(eng->h_out_pinned); eng->h_out_pinned = nullptr; eng->cap_out_pinned = 0; }
            if (cudaMallocHost(&eng->h_out_pinned, total_out * sizeof(int)) == cudaSuccess) {
                eng->cap_out_pinned = total_out;
            }
        }
        if (eng->h_out_pinned && total_out <= eng->cap_out_pinned) {
            cudaMemcpyAsync(eng->h_out_pinned, eng->d_out_tokens, total_out * sizeof(int), cudaMemcpyDeviceToHost, eng->stream);
            used_pinned = true;
        }
    }
    if (!used_pinned) {
        cudaMemcpyAsync(out_tokens, eng->d_out_tokens, total_out * sizeof(int), cudaMemcpyDeviceToHost, eng->stream);
    }
    cudaError_t err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[daughter_ptx] CUDA error: %s\n", cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    if (used_pinned) {
        std::memcpy(out_tokens, eng->h_out_pinned, total_out * sizeof(int));
    }
    if (out_kernel_ms) cudaEventElapsedTime(out_kernel_ms, eng->ev_start, eng->ev_stop);
    return 0;
}

DAUGHTER_API int daughter_generate_varprompts(
    DaughterEngine* eng,
    const int* prompt_ids,
    const int* prompt_offsets,
    const int* prompt_lens,
    int batch_size,
    int n_gen,
    float temperature,
    uint64_t seed,
    DaughterPrecision precision,
    int* out_tokens,
    float* out_kernel_ms
) {
    (void)precision;
    if (!eng || !prompt_ids || !prompt_offsets || !prompt_lens || batch_size <= 0 || n_gen <= 0 || !out_tokens) return -1;
    size_t total_p = 0;
    for (int b = 0; b < batch_size; ++b) {
        size_t end = static_cast<size_t>(prompt_offsets[b] + prompt_lens[b]);
        if (end > total_p) total_p = end;
    }
    if (!ensure_buf(&eng->d_prompt_ids, eng->cap_prompt_ids, total_p)) return -2;
    if (static_cast<size_t>(batch_size) > eng->cap_prompt_meta) {
        if (eng->d_prompt_offsets) cudaFree(eng->d_prompt_offsets);
        if (eng->d_prompt_lens) cudaFree(eng->d_prompt_lens);
        if (cudaMalloc(&eng->d_prompt_offsets, batch_size * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&eng->d_prompt_lens, batch_size * sizeof(int)) != cudaSuccess) return -2;
        eng->cap_prompt_meta = batch_size;
    }
    size_t total_out = static_cast<size_t>(batch_size) * static_cast<size_t>(n_gen);
    if (!ensure_buf(&eng->d_out_tokens, eng->cap_out_tokens, total_out)) return -3;

    cudaMemcpyAsync(eng->d_prompt_ids,     prompt_ids,     total_p * sizeof(int),    cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_prompt_offsets, prompt_offsets, batch_size * sizeof(int), cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_prompt_lens,    prompt_lens,    batch_size * sizeof(int), cudaMemcpyHostToDevice, eng->stream);

    ModelWeights<__half> W{eng->d_weights_fp16};
    MMAWeights WM{eng->d_weights_mma};
    if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
    ptx_b1_megakernel_generate<true><<<batch_size, PTX_B1_THREADS, eng->smem_ptx_b1, eng->stream>>>(
        W, WM, eng->d_prompt_ids, eng->d_prompt_offsets, eng->d_prompt_lens, 0, n_gen, temperature, seed,
        eng->d_out_tokens
    );
    if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);

    cudaMemcpyAsync(out_tokens, eng->d_out_tokens, total_out * sizeof(int), cudaMemcpyDeviceToHost, eng->stream);
    cudaError_t err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_kernel_ms) cudaEventElapsedTime(out_kernel_ms, eng->ev_start, eng->ev_stop);
    return 0;
}

DAUGHTER_API int daughter_forward(
    DaughterEngine* eng,
    const int* ids,
    int batch_size,
    int seq_len,
    DaughterPrecision precision,
    float* out_logprobs,
    float* out_kernel_ms
) {
    (void)precision;
    if (!eng || !ids || batch_size <= 0 || seq_len <= 0 || seq_len > PERIOD || !out_logprobs) return -1;
    size_t n_in  = static_cast<size_t>(batch_size) * seq_len;
    size_t n_out = n_in * VOCAB;
    if (!ensure_buf(&eng->d_prompt_ids, eng->cap_prompt_ids, n_in)) return -2;
    if (!ensure_buf(&eng->d_out_logprobs, eng->cap_out_logprobs, n_out)) return -3;
    if (!ensure_tc_kv(eng, batch_size)) return -4;

    cudaMemcpyAsync(eng->d_prompt_ids, ids, n_in * sizeof(int), cudaMemcpyHostToDevice, eng->stream);

    ModelWeights<__half> W{eng->d_weights_fp16};
    MMAWeights WM{eng->d_weights_mma};
    if (eng->use_b5_pipeline && batch_size >= 1024) {
        if (!ensure_b5_scratch(eng, batch_size)) return -4;
        int g8  = (batch_size + 7) / 8;
        int g64 = (batch_size + 63) / 64;
        cudaStream_t st = eng->stream;
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, st);
        b5_init_forward_window<<<(static_cast<int>(n_in) + 255) / 256, 256, 0, st>>>(
            eng->d_prompt_ids, eng->d_b5_win, batch_size, seq_len
        );
        for (int t = 0; t < seq_len; ++t) {
            b5_k1_l0_attn<<<g8, 256, 0, st>>>(W, eng->d_b5_win, batch_size, t, eng->d_b5_X, eng->d_b5_H0);
            b5_k2_l0_mlp_l1q<<<g64, 256, B5_K2_SMEM, st>>>(WM, eng->d_b5_H0, eng->d_b5_X, eng->d_tc_H1, eng->d_b5_Q, batch_size, t);
            b5_k3_l1_flash_tc<<<g8, 256, 0, st>>>(W, eng->d_b5_Q, eng->d_tc_H1, eng->d_b5_ctx, batch_size, t);
            b5_k4_l1_wvo_mlp_out<<<g64, 256, B5_K4_SMEM, st>>>(W, WM, eng->d_b5_ctx, eng->d_b5_X, eng->d_tc_H2, eng->d_b5_pq, eng->d_b5_log, batch_size, t, true);
            b5_k5_ptr_sample_tc<2><<<g8, 256, 0, st>>>(
                W, eng->d_b5_pq, eng->d_tc_H2, eng->d_b5_log, eng->d_b5_win, eng->d_b5_rng,
                nullptr, eng->d_out_logprobs, batch_size, 0, 0, t, seq_len, 1.0f, false
            );
        }
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, st);
    } else {
        int grid = (batch_size + PTX_TC_M - 1) / PTX_TC_M;
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        ptx_tc_megakernel_forward<<<grid, PTX_TC_THREADS, eng->smem_ptx_tc, eng->stream>>>(
            W, WM, eng->d_prompt_ids, batch_size, seq_len, eng->d_tc_H1, eng->d_tc_H2, eng->d_out_logprobs
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    }

    cudaMemcpyAsync(out_logprobs, eng->d_out_logprobs, n_out * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    cudaError_t err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[daughter_ptx] CUDA error: %s\n", cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    if (out_kernel_ms) cudaEventElapsedTime(out_kernel_ms, eng->ev_start, eng->ev_stop);
    return 0;
}

DAUGHTER_API void daughter_sync(DaughterEngine* eng) {
    if (eng && eng->stream) cudaStreamSynchronize(eng->stream);
}

} // extern "C"
