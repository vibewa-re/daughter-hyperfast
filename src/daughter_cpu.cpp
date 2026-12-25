#define DAUGHTER_CPU_EXPORTS
#include "daughter_cpu.h"
#include "avx2_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static constexpr int LOCKSTEP_M = 12; // 2 x 6-row zero-spill ASM tiles per lockstep chunk

// ============================================================================
// Minimal Pure-C++ JSON + Safetensors Loader (zero external dependencies)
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
    return vocab.size() == CPU_VOCAB;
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
// 64-Byte Aligned Weight Slabs (480 KB active FP16 fits inside 512 KB L2!)
// ============================================================================
struct SharedFloatTables {
    float* slab    = nullptr;
    float* S0_curr = nullptr; // [384, 384]
    float* S0_prev = nullptr; // [384, 384]
    float* S1_curr = nullptr; // [384, 384]
    float* S1_prev = nullptr; // [384, 384]
    float* bias    = nullptr; // [128, 384]
    float* pos0    = nullptr; // [128, 128]
    float* pos1    = nullptr; // [128, 128]
    float* pos2    = nullptr; // [128, 128]

    void alloc() {
        constexpr size_t N_S = static_cast<size_t>(CPU_VOCAB) * CPU_VOCAB;
        constexpr size_t N_B = static_cast<size_t>(CPU_PERIOD) * CPU_VOCAB;
        constexpr size_t N_P = static_cast<size_t>(CPU_PERIOD) * CPU_PERIOD;
        size_t total = 4 * N_S + N_B + 3 * N_P;
        slab = static_cast<float*>(aligned_alloc_64(total * sizeof(float)));
        size_t off = 0;
        S0_curr = slab + off; off += N_S;
        S0_prev = slab + off; off += N_S;
        S1_curr = slab + off; off += N_S;
        S1_prev = slab + off; off += N_S;
        bias    = slab + off; off += N_B;
        pos0    = slab + off; off += N_P;
        pos1    = slab + off; off += N_P;
        pos2    = slab + off; off += N_P;
    }
    void release() { aligned_free_64(slab); slab = nullptr; }
};

template <typename T>
struct TypedWeights {
    // 3 contiguous 64-byte-aligned slabs:
    //  1) embed_v_slab: embed[384,128], V0[384,128], V1[384,128]
    //  2) row_slab:     9 row-major matmul matrices (480 KB FP16 / 960 KB FP32) -> M=1 GEMV
    //  3) pack_slab:    9 N16-packed matmul matrices (480 KB FP16 / 960 KB FP32) -> 6x16 GEMM
    T* embed_v_slab = nullptr;
    T* row_slab     = nullptr;
    T* pack_slab    = nullptr;

    T* embed = nullptr;
    T* V0    = nullptr;
    T* V1    = nullptr;

    // Row-major (for M=1 GEMV)
    T* W0_mlp1 = nullptr; // [128, 128]
    T* W0_mlp2 = nullptr; // [128, 128]
    T* L1_M    = nullptr; // [512, 128]
    T* L1_Wvo0 = nullptr; // [128, 128]
    T* L1_Wvo1 = nullptr; // [128, 128]
    T* W1_mlp1 = nullptr; // [128, 128]
    T* W1_mlp2 = nullptr; // [128, 128]
    T* UNEMBED = nullptr; // [384, 128]
    T* PTR_M   = nullptr; // [256, 128]

    // N16-packed (for 6x16 GEMM)
    T* W0_mlp1_p = nullptr;
    T* W0_mlp2_p = nullptr;
    T* L1_M_p    = nullptr;
    T* L1_Wvo0_p = nullptr;
    T* L1_Wvo1_p = nullptr;
    T* W1_mlp1_p = nullptr;
    T* W1_mlp2_p = nullptr;
    T* UNEMBED_p = nullptr;
    T* PTR_M_p   = nullptr;

    void alloc() {
        constexpr size_t N_EV = static_cast<size_t>(CPU_VOCAB) * CPU_D;
        embed_v_slab = static_cast<T*>(aligned_alloc_64(3 * N_EV * sizeof(T)));
        embed = embed_v_slab + 0 * N_EV;
        V0    = embed_v_slab + 1 * N_EV;
        V1    = embed_v_slab + 2 * N_EV;

        constexpr size_t N_M = (128 + 128 + 512 + 128 + 128 + 128 + 128 + 384 + 256) * static_cast<size_t>(CPU_D);
        row_slab  = static_cast<T*>(aligned_alloc_64(N_M * sizeof(T)));
        pack_slab = static_cast<T*>(aligned_alloc_64(N_M * sizeof(T)));

        auto bind_ptrs = [](T* base,
                            T*& w01, T*& w02, T*& l1m, T*& wvo0, T*& wvo1,
                            T*& w11, T*& w12, T*& unemb, T*& ptrm) {
            size_t o = 0;
            w01   = base + o; o += 128 * CPU_D;
            w02   = base + o; o += 128 * CPU_D;
            l1m   = base + o; o += 512 * CPU_D;
            wvo0  = base + o; o += 128 * CPU_D;
            wvo1  = base + o; o += 128 * CPU_D;
            w11   = base + o; o += 128 * CPU_D;
            w12   = base + o; o += 128 * CPU_D;
            unemb = base + o; o += 384 * CPU_D;
            ptrm  = base + o; o += 256 * CPU_D;
        };
        bind_ptrs(row_slab,  W0_mlp1,   W0_mlp2,   L1_M,   L1_Wvo0,   L1_Wvo1,   W1_mlp1,   W1_mlp2,   UNEMBED,   PTR_M);
        bind_ptrs(pack_slab, W0_mlp1_p, W0_mlp2_p, L1_M_p, L1_Wvo0_p, L1_Wvo1_p, W1_mlp1_p, W1_mlp2_p, UNEMBED_p, PTR_M_p);
    }

    void pack_all() {
        pack_weight_n16(W0_mlp1, W0_mlp1_p, 128, CPU_D);
        pack_weight_n16(W0_mlp2, W0_mlp2_p, 128, CPU_D);
        pack_weight_n16(L1_M,    L1_M_p,    512, CPU_D);
        pack_weight_n16(L1_Wvo0, L1_Wvo0_p, 128, CPU_D);
        pack_weight_n16(L1_Wvo1, L1_Wvo1_p, 128, CPU_D);
        pack_weight_n16(W1_mlp1, W1_mlp1_p, 128, CPU_D);
        pack_weight_n16(W1_mlp2, W1_mlp2_p, 128, CPU_D);
        pack_weight_n16(UNEMBED, UNEMBED_p, 384, CPU_D);
        pack_weight_n16(PTR_M,   PTR_M_p,   256, CPU_D);
    }

    void release() {
        aligned_free_64(embed_v_slab); embed_v_slab = nullptr;
        aligned_free_64(row_slab);     row_slab     = nullptr;
        aligned_free_64(pack_slab);    pack_slab    = nullptr;
    }
};

// ============================================================================
// Per-Thread 64-Byte Aligned Scratchpad (zero heap allocations at runtime)
// ============================================================================
struct ThreadScratch {
    float* slab = nullptr;

    // KV caches for up to LOCKSTEP_M sequences (aliases uint16_t* in FP16 mode)
    float* H1_kv = nullptr; // [LOCKSTEP_M, 128, 128]
    float* H2_kv = nullptr; // [LOCKSTEP_M, 128, 128]

    // Batched / prefill / forward activations (T <= 128, also used for LOCKSTEP_M <= 18)
    float* X_buf      = nullptr; // [128, 128]
    float* H_buf      = nullptr; // [128, 128]
    float* act_buf    = nullptr; // [128, 128]
    float* Q_buf      = nullptr; // [128, 512]
    float* ctx0_buf   = nullptr; // [128, 128]
    float* ctx1_buf   = nullptr; // [128, 128]
    float* logits_buf = nullptr; // [128, 384]
    float* ptrq_buf   = nullptr; // [128, 256]

    // Small per-step scratch (all 64-byte aligned)
    float* sc0      = nullptr; // [128]
    float* sc1      = nullptr; // [128]
    float* ptr_s    = nullptr; // [128]
    float* prob     = nullptr; // [384]
    float* copy_buf = nullptr; // [384] (zeroed on init, kept all-zero!)

    void alloc() {
        constexpr size_t KV_SZ = static_cast<size_t>(LOCKSTEP_M) * CPU_PERIOD * CPU_D;
        constexpr size_t T_D   = static_cast<size_t>(CPU_PERIOD) * CPU_D;
        size_t total = 2 * KV_SZ
                     + 5 * T_D          // X, H, act, ctx0, ctx1
                     + 4 * T_D          // Q_buf [128, 512]
                     + 3 * T_D          // logits_buf [128, 384]
                     + 2 * T_D          // ptrq_buf [128, 256]
                     + 128 + 128 + 128 + 384 + 384;
        slab = static_cast<float*>(aligned_alloc_64(total * sizeof(float)));
        size_t o = 0;
        H1_kv      = slab + o; o += KV_SZ;
        H2_kv      = slab + o; o += KV_SZ;
        X_buf      = slab + o; o += T_D;
        H_buf      = slab + o; o += T_D;
        act_buf    = slab + o; o += T_D;
        ctx0_buf   = slab + o; o += T_D;
        ctx1_buf   = slab + o; o += T_D;
        Q_buf      = slab + o; o += 4 * T_D;
        logits_buf = slab + o; o += 3 * T_D;
        ptrq_buf   = slab + o; o += 2 * T_D;
        sc0        = slab + o; o += 128;
        sc1        = slab + o; o += 128;
        ptr_s      = slab + o; o += 128;
        prob       = slab + o; o += 384;
        copy_buf   = slab + o; o += 384;
        std::memset(copy_buf, 0, 384 * sizeof(float));
    }

    void release() { aligned_free_64(slab); slab = nullptr; }

    template <typename KV_T>
    KV_T* h1_seq(int m) const {
        return reinterpret_cast<KV_T*>(H1_kv) + static_cast<size_t>(m) * CPU_PERIOD * CPU_D;
    }
    template <typename KV_T>
    KV_T* h2_seq(int m) const {
        return reinterpret_cast<KV_T*>(H2_kv) + static_cast<size_t>(m) * CPU_PERIOD * CPU_D;
    }
};

// ============================================================================
// Persistent Low-Latency Thread Pool (main thread participates as worker 0)
// ============================================================================
class CpuThreadPool {
public:
    explicit CpuThreadPool(int n_threads) : max_threads_(std::max(1, n_threads)) {
        scratches_.resize(max_threads_);
        for (int i = 0; i < max_threads_; ++i) scratches_[i].alloc();
        for (int tid = 1; tid < max_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~CpuThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        for (auto& sc : scratches_) sc.release();
    }

    int max_threads() const { return max_threads_; }
    ThreadScratch& scratch(int tid) { return scratches_[tid]; }

    void run(int req_threads, const std::function<void(int, ThreadScratch&)>& fn) {
        int active = (req_threads <= 0) ? max_threads_ : std::min(req_threads, max_threads_);
        if (active <= 1) {
            fn(0, scratches_[0]);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &fn;
            active_workers_ = active;
            done_workers_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();

        // Main thread runs as worker 0
        fn(0, scratches_[0]);

        // Wait for worker threads 1..active-1
        int target = active - 1;
        while (done_workers_.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(int, ThreadScratch&)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                if (tid >= active_workers_) continue;
                fn = cur_fn_;
            }
            (*fn)(tid, scratches_[tid]);
            done_workers_.fetch_add(1, std::memory_order_release);
        }
    }

    int max_threads_ = 1;
    std::vector<ThreadScratch> scratches_;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    int active_workers_ = 1;
    const std::function<void(int, ThreadScratch&)>* cur_fn_ = nullptr;
    std::atomic<int> done_workers_{0};
};

// ============================================================================
// Core Layer-0 Attention Helper
// ============================================================================
template <typename W_T>
static FORCE_INLINE void compute_l0_attn(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    const int* RESTRICT window,
    int t,
    float* RESTRICT sc0,
    float* RESTRICT sc1,
    float* RESTRICT x_out
) {
    const int tok_t = window[t];
    const float* s0c  = S.S0_curr + tok_t * CPU_VOCAB;
    const float* s0p  = S.S0_prev + tok_t * CPU_VOCAB;
    const float* s1c  = S.S1_curr + tok_t * CPU_VOCAB;
    const float* s1p  = S.S1_prev + tok_t * CPU_VOCAB;
    const float* pos0 = S.pos0 + t * CPU_PERIOD;
    const float* pos1 = S.pos1 + t * CPU_PERIOD;

    int prev = window[0];
    sc0[0] = s0c[prev] + pos0[0];
    sc1[0] = s1c[prev] + pos1[0];
    for (int j = 1; j <= t; ++j) {
        int cur = window[j];
        sc0[j] = s0c[cur] + s0p[prev] + pos0[j];
        sc1[j] = s1c[cur] + s1p[prev] + pos1[j];
        prev = cur;
    }
    avx2_softmax_inplace(sc0, t + 1);
    avx2_softmax_inplace(sc1, t + 1);
    avx2_l0_vsum<W_T>(W.embed + tok_t * CPU_D, W.V0, W.V1, window, sc0, sc1, t, x_out);
}

// Dispatch helper for M=1 GEMV (FP32 vs FP16)
template <typename W_T, bool ADD_TO_Y, bool DO_RELU, bool HAS_BIAS>
static FORCE_INLINE void gemv_k128(
    const W_T* RESTRICT W,
    const float* RESTRICT x,
    float* RESTRICT y,
    int N,
    float scale,
    const float* RESTRICT bias
) {
    if constexpr (sizeof(W_T) == 4) {
        gemv_f32_k128<ADD_TO_Y, DO_RELU, HAS_BIAS>(W, x, y, N, scale, bias);
    } else {
        gemv_f16_k128<ADD_TO_Y, DO_RELU, HAS_BIAS>(W, x, y, N, scale, bias);
    }
}

// ============================================================================
// PATH A: Batched 6x16 GEMM Prefill (T_pre in [1..128])
//   Populates H1[0..T_pre-1], H2[0..T_pre-1], and sc.H_buf[0..T_pre-1] (FP32 H2)!
//   Used for forward(), 128->64 window resets (T=64), and prompt prefills!
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16>
static void prefill_batched_cpu(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    ThreadScratch& sc,
    const int* RESTRICT window,
    int T_pre,
    KV_T* RESTRICT H1,
    KV_T* RESTRICT H2
) {
    constexpr float m1_scale  = IS_FP16 ? CPU_SCALE_M1_DN  : 1.0f;
    constexpr float wvo_scale = IS_FP16 ? CPU_SCALE_WVO_DN : 1.0f;

    // 1. Pre-gather V0[window[j]] & V1[window[j]] into contiguous FP32 ctx0_buf/ctx1_buf
    for (int j = 0; j < T_pre; ++j) {
        int tj = window[j];
        const W_T* v0s = W.V0 + tj * CPU_D;
        const W_T* v1s = W.V1 + tj * CPU_D;
        float* v0d = sc.ctx0_buf + j * CPU_D;
        float* v1d = sc.ctx1_buf + j * CPU_D;
        for (int k = 0; k < CPU_D; k += 8) {
            if constexpr (sizeof(W_T) == 4) {
                _mm256_store_ps(v0d + k, _mm256_load_ps(v0s + k));
                _mm256_store_ps(v1d + k, _mm256_load_ps(v1s + k));
            } else {
                _mm256_store_ps(v0d + k, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(v0s + k))));
                _mm256_store_ps(v1d + k, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(v1s + k))));
            }
        }
    }

    // 2. Layer 0 attention (sequential pre-gathered V) + pre-MLP RMSNorm for all t = 0..T_pre-1
    for (int t = 0; t < T_pre; ++t) {
        const int tok_t = window[t];
        const float* s0c  = S.S0_curr + tok_t * CPU_VOCAB;
        const float* s0p  = S.S0_prev + tok_t * CPU_VOCAB;
        const float* s1c  = S.S1_curr + tok_t * CPU_VOCAB;
        const float* s1p  = S.S1_prev + tok_t * CPU_VOCAB;
        const float* pos0 = S.pos0 + t * CPU_PERIOD;
        const float* pos1 = S.pos1 + t * CPU_PERIOD;
        int prev = window[0];
        sc.sc0[0] = s0c[prev] + pos0[0];
        sc.sc1[0] = s1c[prev] + pos1[0];
        for (int j = 1; j <= t; ++j) {
            int cur = window[j];
            sc.sc0[j] = s0c[cur] + s0p[prev] + pos0[j];
            sc.sc1[j] = s1c[cur] + s1p[prev] + pos1[j];
            prev = cur;
        }
        avx2_softmax_inplace(sc.sc0, t + 1);
        avx2_softmax_inplace(sc.sc1, t + 1);
        float* xt = sc.X_buf + t * CPU_D;
        avx2_l0_vsum_pregathered<W_T>(W.embed + tok_t * CPU_D, sc.ctx0_buf, sc.ctx1_buf, sc.sc0, sc.sc1, t, xt);
        avx2_rms_norm_128(xt, sc.H_buf + t * CPU_D, nullptr, nullptr);
    }

    // 2. Layer 0 MLP1 (ReLU) + MLP2 (+ residual) via 6x16 packed GEMM
    gemm_mxn_k128<W_T, false, true,  false>(sc.H_buf,   CPU_D, W.W0_mlp1_p, sc.act_buf, CPU_D, T_pre, CPU_D, 1.0f, nullptr);
    gemm_mxn_k128<W_T, true,  false, false>(sc.act_buf, CPU_D, W.W0_mlp2_p, sc.X_buf,   CPU_D, T_pre, CPU_D, 1.0f, nullptr);

    // 3. Layer 1 input RMSNorm -> H_buf (FP32) + H1 (KV_T)
    for (int t = 0; t < T_pre; ++t) {
        if constexpr (sizeof(KV_T) == 4) {
            avx2_rms_norm_128(sc.X_buf + t * CPU_D, sc.H_buf + t * CPU_D, H1 + t * CPU_D, nullptr);
        } else {
            avx2_rms_norm_128(sc.X_buf + t * CPU_D, sc.H_buf + t * CPU_D, nullptr, H1 + t * CPU_D);
        }
    }

    // 4. Layer 1 fused 4-query projection L1_M [512, 128] via 6x16 GEMM
    gemm_mxn_k128<W_T, false, false, false>(sc.H_buf, CPU_D, W.L1_M_p, sc.Q_buf, 512, T_pre, 512, m1_scale, nullptr);

    // 5. Layer 1 attention (causal over H1[0..t]) -> ctx0, ctx1
    for (int t = 0; t < T_pre; ++t) {
        const float* qt = sc.Q_buf + t * 512;
        avx2_l1_4query_dots<KV_T>(
            H1, qt + 0, qt + 128, qt + 256, qt + 384,
            S.pos0 + t * CPU_PERIOD, S.pos1 + t * CPU_PERIOD,
            t, sc.sc0, sc.sc1
        );
        avx2_softmax_inplace(sc.sc0, t + 1);
        avx2_softmax_inplace(sc.sc1, t + 1);
        avx2_l1_ctx_dual<KV_T>(H1, sc.sc0, sc.sc1, t, sc.ctx0_buf + t * CPU_D, sc.ctx1_buf + t * CPU_D);
    }

    // 6. Layer 1 Wvo0 + Wvo1 residual add via 6x16 GEMM
    gemm_mxn_k128<W_T, true, false, false>(sc.ctx0_buf, CPU_D, W.L1_Wvo0_p, sc.X_buf, CPU_D, T_pre, CPU_D, wvo_scale, nullptr);
    gemm_mxn_k128<W_T, true, false, false>(sc.ctx1_buf, CPU_D, W.L1_Wvo1_p, sc.X_buf, CPU_D, T_pre, CPU_D, wvo_scale, nullptr);

    // 7. Layer 1 pre-MLP RMSNorm + MLP1 + MLP2
    for (int t = 0; t < T_pre; ++t) {
        avx2_rms_norm_128(sc.X_buf + t * CPU_D, sc.H_buf + t * CPU_D, nullptr, nullptr);
    }
    gemm_mxn_k128<W_T, false, true,  false>(sc.H_buf,   CPU_D, W.W1_mlp1_p, sc.act_buf, CPU_D, T_pre, CPU_D, 1.0f, nullptr);
    gemm_mxn_k128<W_T, true,  false, false>(sc.act_buf, CPU_D, W.W1_mlp2_p, sc.X_buf,   CPU_D, T_pre, CPU_D, 1.0f, nullptr);

    // 8. Final RMSNorm -> H_buf (FP32) + H2 (KV_T)
    for (int t = 0; t < T_pre; ++t) {
        if constexpr (sizeof(KV_T) == 4) {
            avx2_rms_norm_128(sc.X_buf + t * CPU_D, sc.H_buf + t * CPU_D, H2 + t * CPU_D, nullptr);
        } else {
            avx2_rms_norm_128(sc.X_buf + t * CPU_D, sc.H_buf + t * CPU_D, nullptr, H2 + t * CPU_D);
        }
    }
}

// ============================================================================
// PATH B: Ultra-Low-Latency Single-Token Decode Step (M = 1, L2-Hot GEMV!)
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16>
static FORCE_INLINE int run_single_token_step(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    ThreadScratch& sc,
    const int* RESTRICT window,
    KV_T* RESTRICT H1,
    KV_T* RESTRICT H2,
    int t,
    bool do_output,
    float temperature,
    uint64_t& rng_state,
    float* RESTRICT out_logits_opt, // if non-NULL, skips sampling & outputs logits+ptr_s
    float* RESTRICT out_ptrs_opt
) {
    constexpr float m1_scale  = IS_FP16 ? CPU_SCALE_M1_DN  : 1.0f;
    constexpr float wvo_scale = IS_FP16 ? CPU_SCALE_WVO_DN : 1.0f;
    constexpr float mp_scale  = IS_FP16 ? CPU_SCALE_MP_DN  : 1.0f;

    float* x    = sc.X_buf;
    float* h    = sc.H_buf;
    float* act  = sc.act_buf;
    float* Q    = sc.Q_buf;
    float* ctx0 = sc.ctx0_buf;
    float* ctx1 = sc.ctx1_buf;

    // Layer 0 attention + MLP
    compute_l0_attn<W_T>(S, W, window, t, sc.sc0, sc.sc1, x);
    avx2_rms_norm_128(x, h, nullptr, nullptr);
    gemv_k128<W_T, false, true,  false>(W.W0_mlp1, h,   act, CPU_D, 1.0f, nullptr);
    gemv_k128<W_T, true,  false, false>(W.W0_mlp2, act, x,   CPU_D, 1.0f, nullptr);

    // Layer 1 RMSNorm -> H1[t]
    if constexpr (sizeof(KV_T) == 4) {
        avx2_rms_norm_128(x, h, H1 + t * CPU_D, nullptr);
    } else {
        avx2_rms_norm_128(x, h, nullptr, H1 + t * CPU_D);
    }

    // Layer 1 attention + Wvo residual
    gemv_k128<W_T, false, false, false>(W.L1_M, h, Q, 512, m1_scale, nullptr);
    avx2_l1_4query_dots<KV_T>(
        H1, Q + 0, Q + 128, Q + 256, Q + 384,
        S.pos0 + t * CPU_PERIOD, S.pos1 + t * CPU_PERIOD,
        t, sc.sc0, sc.sc1
    );
    avx2_softmax_inplace(sc.sc0, t + 1);
    avx2_softmax_inplace(sc.sc1, t + 1);
    avx2_l1_ctx_dual<KV_T>(H1, sc.sc0, sc.sc1, t, ctx0, ctx1);
    gemv_wvo_add_k128<W_T>(W.L1_Wvo0, W.L1_Wvo1, ctx0, ctx1, x, wvo_scale);

    // Layer 1 MLP + Final RMSNorm -> H2[t]
    avx2_rms_norm_128(x, h, nullptr, nullptr);
    gemv_k128<W_T, false, true,  false>(W.W1_mlp1, h,   act, CPU_D, 1.0f, nullptr);
    gemv_k128<W_T, true,  false, false>(W.W1_mlp2, act, x,   CPU_D, 1.0f, nullptr);
    if constexpr (sizeof(KV_T) == 4) {
        avx2_rms_norm_128(x, h, H2 + t * CPU_D, nullptr);
    } else {
        avx2_rms_norm_128(x, h, nullptr, H2 + t * CPU_D);
    }

    if (!do_output) return 0;

    float* logits = out_logits_opt ? out_logits_opt : sc.logits_buf;
    float* ptr_s  = out_ptrs_opt   ? out_ptrs_opt   : sc.ptr_s;

    gemv_k128<W_T, false, false, true >(W.UNEMBED, h, logits,      CPU_VOCAB, 1.0f,     S.bias + t * CPU_VOCAB);
    gemv_k128<W_T, false, false, false>(W.PTR_M,   h, sc.ptrq_buf, 2 * CPU_D, mp_scale, nullptr);
    avx2_ptr_dots<KV_T>(H2, sc.ptrq_buf + 0, sc.ptrq_buf + 128, S.pos2 + t * CPU_PERIOD, t, ptr_s);

    if (out_logits_opt) return 0;

    return avx2_output_softmax_sample(logits, ptr_s, window, t, true, temperature, rng_state, sc.prob, sc.copy_buf, nullptr);
}

// ============================================================================
// Multi-Core Sense-Reversing Spin-Barrier Parallel B = 1 Path!
//   Splits all 7 GEMVs on cache-line boundaries (16-float slices -> 0 false sharing),
//   runs L0 & L1 Head 0/1 in parallel, and parallelizes 128->64 window resets!
// ============================================================================
struct SpinBarrier {
    int n_threads = 1;
    alignas(64) std::atomic<int> count{0};
    alignas(64) std::atomic<int> sense{0};

    void init(int n) {
        n_threads = n;
        count.store(0, std::memory_order_relaxed);
        sense.store(0, std::memory_order_relaxed);
    }

    FORCE_INLINE void wait(int& local_sense) {
        local_sense ^= 1;
        if (count.fetch_add(1, std::memory_order_acq_rel) == n_threads - 1) {
            count.store(0, std::memory_order_relaxed);
            sense.store(local_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != local_sense) {
                _mm_pause();
            }
        }
    }
};

static FORCE_INLINE void split_rows_cl(int N, int tid, int T, int& r0, int& r1) {
    int cl = N / 16; // number of 64-byte cache lines (16 floats each)
    r0 = ((cl * tid) / T) * 16;
    r1 = ((cl * (tid + 1)) / T) * 16;
}

template <typename W_T, typename KV_T, bool IS_FP16>
static void prefill_mt_cpu(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    ThreadScratch& shared_buf,
    ThreadScratch& local_sc,
    SpinBarrier& bar,
    int& lsense,
    int tid,
    int T,
    const int* RESTRICT window,
    int T_pre,
    KV_T* RESTRICT H1,
    KV_T* RESTRICT H2
) {
    constexpr float m1_scale  = IS_FP16 ? CPU_SCALE_M1_DN  : 1.0f;
    constexpr float wvo_scale = IS_FP16 ? CPU_SCALE_WVO_DN : 1.0f;

    // 1. Gather V0/V1 rows into contiguous shared_buf.ctx0_buf / ctx1_buf
    for (int j = tid; j < T_pre; j += T) {
        int tj = window[j];
        const W_T* v0s = W.V0 + tj * CPU_D;
        const W_T* v1s = W.V1 + tj * CPU_D;
        float* v0d = shared_buf.ctx0_buf + j * CPU_D;
        float* v1d = shared_buf.ctx1_buf + j * CPU_D;
        for (int k = 0; k < CPU_D; k += 8) {
            if constexpr (sizeof(W_T) == 4) {
                _mm256_store_ps(v0d + k, _mm256_load_ps(v0s + k));
                _mm256_store_ps(v1d + k, _mm256_load_ps(v1s + k));
            } else {
                _mm256_store_ps(v0d + k, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(v0s + k))));
                _mm256_store_ps(v1d + k, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(v1s + k))));
            }
        }
    }
    bar.wait(lsense);

    // 2. Strided L0 attention + RMSNorm (balances triangular work across cores)
    for (int t = tid; t < T_pre; t += T) {
        const int tok_t = window[t];
        const float* s0c  = S.S0_curr + tok_t * CPU_VOCAB;
        const float* s0p  = S.S0_prev + tok_t * CPU_VOCAB;
        const float* s1c  = S.S1_curr + tok_t * CPU_VOCAB;
        const float* s1p  = S.S1_prev + tok_t * CPU_VOCAB;
        const float* pos0 = S.pos0 + t * CPU_PERIOD;
        const float* pos1 = S.pos1 + t * CPU_PERIOD;
        int prev = window[0];
        local_sc.sc0[0] = s0c[prev] + pos0[0];
        local_sc.sc1[0] = s1c[prev] + pos1[0];
        for (int j = 1; j <= t; ++j) {
            int cur = window[j];
            local_sc.sc0[j] = s0c[cur] + s0p[prev] + pos0[j];
            local_sc.sc1[j] = s1c[cur] + s1p[prev] + pos1[j];
            prev = cur;
        }
        avx2_softmax_inplace(local_sc.sc0, t + 1);
        avx2_softmax_inplace(local_sc.sc1, t + 1);
        float* xt = shared_buf.X_buf + t * CPU_D;
        avx2_l0_vsum_pregathered<W_T>(W.embed + tok_t * CPU_D, shared_buf.ctx0_buf, shared_buf.ctx1_buf, local_sc.sc0, local_sc.sc1, t, xt);
        avx2_rms_norm_128(xt, shared_buf.H_buf + t * CPU_D, nullptr, nullptr);
    }
    bar.wait(lsense);

    // 3. Per-row independent chunk: L0 MLP1 + MLP2 + L1 RMSNorm (H1) + L1_M (Q) -> 1 barrier!
    int m0 = (T_pre * tid) / T;
    int m1 = (T_pre * (tid + 1)) / T;
    int mc = m1 - m0;
    if (mc > 0) {
        gemm_mxn_k128<W_T, false, true,  false>(shared_buf.H_buf   + m0 * CPU_D, CPU_D, W.W0_mlp1_p, shared_buf.act_buf + m0 * CPU_D, CPU_D, mc, CPU_D, 1.0f, nullptr);
        gemm_mxn_k128<W_T, true,  false, false>(shared_buf.act_buf + m0 * CPU_D, CPU_D, W.W0_mlp2_p, shared_buf.X_buf   + m0 * CPU_D, CPU_D, mc, CPU_D, 1.0f, nullptr);
        for (int t = m0; t < m1; ++t) {
            if constexpr (sizeof(KV_T) == 4) {
                avx2_rms_norm_128(shared_buf.X_buf + t * CPU_D, shared_buf.H_buf + t * CPU_D, H1 + t * CPU_D, nullptr);
            } else {
                avx2_rms_norm_128(shared_buf.X_buf + t * CPU_D, shared_buf.H_buf + t * CPU_D, nullptr, H1 + t * CPU_D);
            }
        }
        gemm_mxn_k128<W_T, false, false, false>(shared_buf.H_buf + m0 * CPU_D, CPU_D, W.L1_M_p, shared_buf.Q_buf + m0 * 512, 512, mc, 512, m1_scale, nullptr);
    }
    bar.wait(lsense);

    // 4. Strided Layer 1 causal attention over H1[0..t]
    for (int t = tid; t < T_pre; t += T) {
        const float* qt = shared_buf.Q_buf + t * 512;
        avx2_l1_4query_dots<KV_T>(
            H1, qt + 0, qt + 128, qt + 256, qt + 384,
            S.pos0 + t * CPU_PERIOD, S.pos1 + t * CPU_PERIOD,
            t, local_sc.sc0, local_sc.sc1
        );
        avx2_softmax_inplace(local_sc.sc0, t + 1);
        avx2_softmax_inplace(local_sc.sc1, t + 1);
        avx2_l1_ctx_dual<KV_T>(H1, local_sc.sc0, local_sc.sc1, t, shared_buf.ctx0_buf + t * CPU_D, shared_buf.ctx1_buf + t * CPU_D);
    }
    bar.wait(lsense);

    // 5. Per-row independent chunk: L1 Wvo0 + Wvo1 + MLP RMSNorm + MLP1 + MLP2 + Final RMSNorm (H2)
    if (mc > 0) {
        gemm_mxn_k128<W_T, true,  false, false>(shared_buf.ctx0_buf + m0 * CPU_D, CPU_D, W.L1_Wvo0_p, shared_buf.X_buf   + m0 * CPU_D, CPU_D, mc, CPU_D, wvo_scale, nullptr);
        gemm_mxn_k128<W_T, true,  false, false>(shared_buf.ctx1_buf + m0 * CPU_D, CPU_D, W.L1_Wvo1_p, shared_buf.X_buf   + m0 * CPU_D, CPU_D, mc, CPU_D, wvo_scale, nullptr);
        for (int t = m0; t < m1; ++t) {
            avx2_rms_norm_128(shared_buf.X_buf + t * CPU_D, shared_buf.H_buf + t * CPU_D, nullptr, nullptr);
        }
        gemm_mxn_k128<W_T, false, true,  false>(shared_buf.H_buf   + m0 * CPU_D, CPU_D, W.W1_mlp1_p, shared_buf.act_buf + m0 * CPU_D, CPU_D, mc, CPU_D, 1.0f, nullptr);
        gemm_mxn_k128<W_T, true,  false, false>(shared_buf.act_buf + m0 * CPU_D, CPU_D, W.W1_mlp2_p, shared_buf.X_buf   + m0 * CPU_D, CPU_D, mc, CPU_D, 1.0f, nullptr);
        for (int t = m0; t < m1; ++t) {
            if constexpr (sizeof(KV_T) == 4) {
                avx2_rms_norm_128(shared_buf.X_buf + t * CPU_D, shared_buf.H_buf + t * CPU_D, H2 + t * CPU_D, nullptr);
            } else {
                avx2_rms_norm_128(shared_buf.X_buf + t * CPU_D, shared_buf.H_buf + t * CPU_D, nullptr, H2 + t * CPU_D);
            }
        }
    }
    bar.wait(lsense);
}

template <typename W_T, typename KV_T, bool IS_FP16>
static void generate_single_seq_mt(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    CpuThreadPool& pool,
    int T,
    const int* init_window,
    int init_L,
    int n_gen,
    float temperature,
    uint64_t seed,
    int* out_tokens
) {
    constexpr float m1_scale  = IS_FP16 ? CPU_SCALE_M1_DN  : 1.0f;
    constexpr float wvo_scale = IS_FP16 ? CPU_SCALE_WVO_DN : 1.0f;
    constexpr float mp_scale  = IS_FP16 ? CPU_SCALE_MP_DN  : 1.0f;

    alignas(64) int   window[CPU_PERIOD];
    alignas(64) float v0_tmp[CPU_D];
    alignas(64) float v1_tmp[CPU_D];
    std::memcpy(window, init_window, init_L * sizeof(int));

    ThreadScratch& sb = pool.scratch(0); // shared vectors & KV for B=1
    KV_T* H1 = sb.template h1_seq<KV_T>(0);
    KV_T* H2 = sb.template h2_seq<KV_T>(0);

    SpinBarrier bar;
    bar.init(T);

    uint64_t rng = seed;
    cpu_splitmix64(rng);

    auto run_mt_step = [&](int tid, int& lsense, ThreadScratch& lsc, int t, bool do_output, int step_idx, int& L_cur, bool& did_reset) {
        int r0, r1;
        alignas(64) float h_local[CPU_D];

        // Stage 1: L0 Attention (Head 0 on tid 0, Head 1 on tid 1 in parallel!)
        if (tid == 0) {
            const int tok_t = window[t];
            const float* s0c  = S.S0_curr + tok_t * CPU_VOCAB;
            const float* s0p  = S.S0_prev + tok_t * CPU_VOCAB;
            const float* pos0 = S.pos0 + t * CPU_PERIOD;
            int prev = window[0];
            lsc.sc0[0] = s0c[prev] + pos0[0];
            for (int j = 1; j <= t; ++j) {
                int cur = window[j];
                lsc.sc0[j] = s0c[cur] + s0p[prev] + pos0[j];
                prev = cur;
            }
            avx2_softmax_inplace(lsc.sc0, t + 1);
            avx2_l0_vsum_1head<W_T, true>(W.embed + tok_t * CPU_D, W.V0, window, lsc.sc0, t, v0_tmp);
        } else if (tid == 1) {
            const int tok_t = window[t];
            const float* s1c  = S.S1_curr + tok_t * CPU_VOCAB;
            const float* s1p  = S.S1_prev + tok_t * CPU_VOCAB;
            const float* pos1 = S.pos1 + t * CPU_PERIOD;
            int prev = window[0];
            lsc.sc1[0] = s1c[prev] + pos1[0];
            for (int j = 1; j <= t; ++j) {
                int cur = window[j];
                lsc.sc1[j] = s1c[cur] + s1p[prev] + pos1[j];
                prev = cur;
            }
            avx2_softmax_inplace(lsc.sc1, t + 1);
            avx2_l0_vsum_1head<W_T, false>(nullptr, W.V1, window, lsc.sc1, t, v1_tmp);
        }
        bar.wait(lsense);

        // Stage 2: Local x = v0 + v1 + RMSNorm -> h_local, immediately split W0_mlp1 (128 rows)!
        {
            alignas(64) float x_loc[CPU_D];
            for (int k = 0; k < CPU_D; k += 8) {
                __m256 xv = _mm256_add_ps(_mm256_load_ps(v0_tmp + k), _mm256_load_ps(v1_tmp + k));
                _mm256_store_ps(x_loc + k, xv);
                if (tid == 0) _mm256_store_ps(sb.X_buf + k, xv);
            }
            avx2_rms_norm_128(x_loc, h_local, nullptr, nullptr);
            split_rows_cl(CPU_D, tid, T, r0, r1);
            if (r1 > r0) gemv_k128<W_T, false, true, false>(W.W0_mlp1 + r0 * CPU_D, h_local, sb.act_buf + r0, r1 - r0, 1.0f, nullptr);
        }
        bar.wait(lsense);

        // Stage 3: Split W0_mlp2 (128 rows -> sb.X_buf += ...)
        split_rows_cl(CPU_D, tid, T, r0, r1);
        if (r1 > r0) gemv_k128<W_T, true, false, false>(W.W0_mlp2 + r0 * CPU_D, sb.act_buf, sb.X_buf + r0, r1 - r0, 1.0f, nullptr);
        bar.wait(lsense);

        // Stage 4: Local RMSNorm -> h_local (+ H1[t] on tid 0), immediately split L1_M (512 rows)!
        if (tid == 0) {
            if constexpr (sizeof(KV_T) == 4) avx2_rms_norm_128(sb.X_buf, h_local, H1 + t * CPU_D, nullptr);
            else                             avx2_rms_norm_128(sb.X_buf, h_local, nullptr, H1 + t * CPU_D);
        } else {
            avx2_rms_norm_128(sb.X_buf, h_local, nullptr, nullptr);
        }
        split_rows_cl(512, tid, T, r0, r1);
        if (r1 > r0) gemv_k128<W_T, false, false, false>(W.L1_M + r0 * CPU_D, h_local, sb.Q_buf + r0, r1 - r0, m1_scale, nullptr);
        bar.wait(lsense);

        // Stage 5: L1 Attention (Head 0 on tid 0, Head 1 on tid 1 in parallel!)
        if (tid == 0) {
            avx2_ptr_dots<KV_T>(H1, sb.Q_buf + 0, sb.Q_buf + 128, S.pos0 + t * CPU_PERIOD, t, lsc.sc0);
            avx2_softmax_inplace(lsc.sc0, t + 1);
            avx2_l1_ctx_1head<KV_T>(H1, lsc.sc0, t, sb.ctx0_buf);
        } else if (tid == 1) {
            avx2_ptr_dots<KV_T>(H1, sb.Q_buf + 256, sb.Q_buf + 384, S.pos1 + t * CPU_PERIOD, t, lsc.sc1);
            avx2_softmax_inplace(lsc.sc1, t + 1);
            avx2_l1_ctx_1head<KV_T>(H1, lsc.sc1, t, sb.ctx1_buf);
        }
        bar.wait(lsense);

        // Stage 6: Split L1_Wvo (128 rows -> sb.X_buf += ...)
        split_rows_cl(CPU_D, tid, T, r0, r1);
        if (r1 > r0) gemv_wvo_add_k128<W_T>(W.L1_Wvo0 + r0 * CPU_D, W.L1_Wvo1 + r0 * CPU_D, sb.ctx0_buf, sb.ctx1_buf, sb.X_buf + r0, wvo_scale, r1 - r0);
        bar.wait(lsense);

        // Stage 7: Local RMSNorm -> h_local, immediately split W1_mlp1 (128 rows)!
        avx2_rms_norm_128(sb.X_buf, h_local, nullptr, nullptr);
        split_rows_cl(CPU_D, tid, T, r0, r1);
        if (r1 > r0) gemv_k128<W_T, false, true, false>(W.W1_mlp1 + r0 * CPU_D, h_local, sb.act_buf + r0, r1 - r0, 1.0f, nullptr);
        bar.wait(lsense);

        // Stage 8: Split W1_mlp2 (128 rows -> sb.X_buf += ...)
        split_rows_cl(CPU_D, tid, T, r0, r1);
        if (r1 > r0) gemv_k128<W_T, true, false, false>(W.W1_mlp2 + r0 * CPU_D, sb.act_buf, sb.X_buf + r0, r1 - r0, 1.0f, nullptr);
        bar.wait(lsense);

        // Stage 9: Final RMSNorm -> h_local (+ H2[t] on tid 0) + Split UNEMBED (384) & PTR_M (256)!
        if (tid == 0) {
            if constexpr (sizeof(KV_T) == 4) avx2_rms_norm_128(sb.X_buf, h_local, H2 + t * CPU_D, nullptr);
            else                             avx2_rms_norm_128(sb.X_buf, h_local, nullptr, H2 + t * CPU_D);
        } else if (do_output) {
            avx2_rms_norm_128(sb.X_buf, h_local, nullptr, nullptr);
        }
        if (!do_output) {
            bar.wait(lsense);
            return;
        }

        split_rows_cl(CPU_VOCAB, tid, T, r0, r1);
        if (r1 > r0) gemv_k128<W_T, false, false, true>(W.UNEMBED + r0 * CPU_D, h_local, sb.logits_buf + r0, r1 - r0, 1.0f, S.bias + t * CPU_VOCAB + r0);
        split_rows_cl(2 * CPU_D, tid, T, r0, r1);
        if (r1 > r0) gemv_k128<W_T, false, false, false>(W.PTR_M + r0 * CPU_D, h_local, sb.ptrq_buf + r0, r1 - r0, mp_scale, nullptr);
        bar.wait(lsense);

        // Stage 10: Pointer dots + Log-merged Softmax + Sample + Window push on tid 0 (saves 1 barrier/tok!)
        if (tid == 0) {
            avx2_ptr_dots<KV_T>(H2, sb.ptrq_buf + 0, sb.ptrq_buf + 128, S.pos2 + t * CPU_PERIOD, t, sb.ptr_s);
            int nxt = avx2_output_softmax_sample(sb.logits_buf, sb.ptr_s, window, t, true, temperature, rng, sb.prob, sb.copy_buf, nullptr);
            out_tokens[step_idx] = nxt;
            if (step_idx + 1 < n_gen) {
                if (L_cur == CPU_PERIOD) {
                    std::memmove(window, window + CPU_HALF_PERIOD, CPU_HALF_PERIOD * sizeof(int));
                    window[CPU_HALF_PERIOD] = nxt;
                } else {
                    window[L_cur] = nxt;
                }
            }
        }
        if (step_idx + 1 < n_gen) {
            if (L_cur == CPU_PERIOD) {
                L_cur = CPU_HALF_PERIOD + 1;
                did_reset = true;
            } else {
                ++L_cur;
                did_reset = false;
            }
        } else {
            did_reset = false;
        }
        bar.wait(lsense);
    };

    pool.run(T, [&](int tid, ThreadScratch& lsc) {
        int lsense = 0;
        int L = init_L;
        bool did_reset = false;

        // Prefill 0 .. L-2
        if (L - 1 >= 4) {
            prefill_mt_cpu<W_T, KV_T, IS_FP16>(S, W, sb, lsc, bar, lsense, tid, T, window, L - 1, H1, H2);
        } else {
            for (int t = 0; t < L - 1; ++t) {
                run_mt_step(tid, lsense, lsc, t, false, 0, L, did_reset);
            }
        }

        // Autoregressive generation loop
        for (int step = 0; step < n_gen; ++step) {
            run_mt_step(tid, lsense, lsc, L - 1, true, step, L, did_reset);
            if (did_reset) {
                prefill_mt_cpu<W_T, KV_T, IS_FP16>(S, W, sb, lsc, bar, lsense, tid, T, window, CPU_HALF_PERIOD, H1, H2);
            }
        }
    });
}

// ============================================================================
// Simulate _push() over arbitrary-length prompt to produce initial window[0..L-1]
// ============================================================================
static int build_initial_window(const int* prompt_ids, int prompt_len, int* window_out) {
    int L = 0;
    for (int i = 0; i < prompt_len; ++i) {
        if (L == CPU_PERIOD) {
            std::memmove(window_out, window_out + CPU_HALF_PERIOD, CPU_HALF_PERIOD * sizeof(int));
            L = CPU_HALF_PERIOD;
        }
        window_out[L++] = prompt_ids[i];
    }
    return L;
}

// ============================================================================
// Single-Stream Autoregressive Generation (B = 1)
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16>
static void generate_single_seq(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    ThreadScratch& sc,
    const int* init_window,
    int init_L,
    int n_gen,
    float temperature,
    uint64_t seed,
    int* out_tokens
) {
    int window[CPU_PERIOD];
    std::memcpy(window, init_window, init_L * sizeof(int));
    int L = init_L;

    KV_T* H1 = sc.template h1_seq<KV_T>(0);
    KV_T* H2 = sc.template h2_seq<KV_T>(0);

    uint64_t rng = seed;
    cpu_splitmix64(rng);

    // Prefill 0 .. L-2
    if (L - 1 >= 4) {
        prefill_batched_cpu<W_T, KV_T, IS_FP16>(S, W, sc, window, L - 1, H1, H2);
    } else {
        for (int t = 0; t < L - 1; ++t) {
            run_single_token_step<W_T, KV_T, IS_FP16>(S, W, sc, window, H1, H2, t, false, 0.0f, rng, nullptr, nullptr);
        }
    }

    // Generate token 0 from position t = L - 1
    int nxt = run_single_token_step<W_T, KV_T, IS_FP16>(S, W, sc, window, H1, H2, L - 1, true, temperature, rng, nullptr, nullptr);
    out_tokens[0] = nxt;

    for (int step = 1; step < n_gen; ++step) {
        if (L == CPU_PERIOD) {
            std::memmove(window, window + CPU_HALF_PERIOD, CPU_HALF_PERIOD * sizeof(int));
            window[CPU_HALF_PERIOD] = nxt;
            L = CPU_HALF_PERIOD + 1;
            prefill_batched_cpu<W_T, KV_T, IS_FP16>(S, W, sc, window, CPU_HALF_PERIOD, H1, H2);
        } else {
            window[L++] = nxt;
        }
        nxt = run_single_token_step<W_T, KV_T, IS_FP16>(S, W, sc, window, H1, H2, L - 1, true, temperature, rng, nullptr, nullptr);
        out_tokens[step] = nxt;
    }
}

// ============================================================================
// PATH C: Lockstep M-Sequence Batched Generation (6x16 GEMM across M <= 18!)
//   Reuses every weight panel up to 18x in L1D + 6x in YMM registers!
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16>
static void generate_lockstep_chunk(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    ThreadScratch& sc,
    const int* init_window,
    int init_L,
    const KV_T* init_H1,
    const KV_T* init_H2,
    const float* init_logits,
    const float* init_ptrs,
    int b0,
    int M,
    int n_gen,
    float temperature,
    uint64_t seed,
    int* out_tokens
) {
    constexpr float m1_scale  = IS_FP16 ? CPU_SCALE_M1_DN  : 1.0f;
    constexpr float wvo_scale = IS_FP16 ? CPU_SCALE_WVO_DN : 1.0f;
    constexpr float mp_scale  = IS_FP16 ? CPU_SCALE_MP_DN  : 1.0f;

    int windows[LOCKSTEP_M][CPU_PERIOD];
    uint64_t rngs[LOCKSTEP_M];
    int cur_tok[LOCKSTEP_M];

    const size_t kv_init_bytes = static_cast<size_t>(init_L) * CPU_D * sizeof(KV_T);

    // Step 0: initialize KV + sample token 0 from shared precomputed prompt output!
    for (int m = 0; m < M; ++m) {
        std::memcpy(windows[m], init_window, init_L * sizeof(int));
        std::memcpy(sc.template h1_seq<KV_T>(m), init_H1, kv_init_bytes);
        std::memcpy(sc.template h2_seq<KV_T>(m), init_H2, kv_init_bytes);
        rngs[m] = seed ^ (static_cast<uint64_t>(b0 + m) * 0x9e3779b97f4a7c15ULL);
        cpu_splitmix64(rngs[m]);
        int nxt = avx2_output_softmax_sample(
            init_logits, init_ptrs, windows[m], init_L - 1, true, temperature, rngs[m], sc.prob, sc.copy_buf, nullptr
        );
        cur_tok[m] = nxt;
        out_tokens[static_cast<size_t>(b0 + m) * n_gen + 0] = nxt;
    }

    int L = init_L;
    for (int step = 1; step < n_gen; ++step) {
        if (L == CPU_PERIOD) {
            for (int m = 0; m < M; ++m) {
                std::memmove(windows[m], windows[m] + CPU_HALF_PERIOD, CPU_HALF_PERIOD * sizeof(int));
                windows[m][CPU_HALF_PERIOD] = cur_tok[m];
                prefill_batched_cpu<W_T, KV_T, IS_FP16>(
                    S, W, sc, windows[m], CPU_HALF_PERIOD,
                    sc.template h1_seq<KV_T>(m), sc.template h2_seq<KV_T>(m)
                );
            }
            L = CPU_HALF_PERIOD + 1;
        } else {
            for (int m = 0; m < M; ++m) windows[m][L] = cur_tok[m];
            ++L;
        }

        const int t = L - 1;

        // 1. Layer 0 attention + pre-MLP RMSNorm (per sequence)
        for (int m = 0; m < M; ++m) {
            float* xm = sc.X_buf + m * CPU_D;
            compute_l0_attn<W_T>(S, W, windows[m], t, sc.sc0, sc.sc1, xm);
            avx2_rms_norm_128(xm, sc.H_buf + m * CPU_D, nullptr, nullptr);
        }

        // 2. Layer 0 MLP1 + MLP2 (lockstep 6x16 GEMM across all M sequences!)
        gemm_mxn_k128<W_T, false, true,  false>(sc.H_buf,   CPU_D, W.W0_mlp1_p, sc.act_buf, CPU_D, M, CPU_D, 1.0f, nullptr);
        gemm_mxn_k128<W_T, true,  false, false>(sc.act_buf, CPU_D, W.W0_mlp2_p, sc.X_buf,   CPU_D, M, CPU_D, 1.0f, nullptr);

        // 3. Layer 1 input RMSNorm -> H_buf[m] + H1[m][t]
        for (int m = 0; m < M; ++m) {
            KV_T* h1_row = sc.template h1_seq<KV_T>(m) + t * CPU_D;
            if constexpr (sizeof(KV_T) == 4) {
                avx2_rms_norm_128(sc.X_buf + m * CPU_D, sc.H_buf + m * CPU_D, h1_row, nullptr);
            } else {
                avx2_rms_norm_128(sc.X_buf + m * CPU_D, sc.H_buf + m * CPU_D, nullptr, h1_row);
            }
        }

        // 4. Layer 1 L1_M projection (lockstep 6x16 GEMM across all M!)
        gemm_mxn_k128<W_T, false, false, false>(sc.H_buf, CPU_D, W.L1_M_p, sc.Q_buf, 512, M, 512, m1_scale, nullptr);

        // 5. Layer 1 attention (per sequence over its own H1[m][0..t])
        const float* pos0_t = S.pos0 + t * CPU_PERIOD;
        const float* pos1_t = S.pos1 + t * CPU_PERIOD;
        for (int m = 0; m < M; ++m) {
            const float* qm = sc.Q_buf + m * 512;
            const KV_T* h1m = sc.template h1_seq<KV_T>(m);
            avx2_l1_4query_dots<KV_T>(h1m, qm + 0, qm + 128, qm + 256, qm + 384, pos0_t, pos1_t, t, sc.sc0, sc.sc1);
            avx2_softmax_inplace(sc.sc0, t + 1);
            avx2_softmax_inplace(sc.sc1, t + 1);
            avx2_l1_ctx_dual<KV_T>(h1m, sc.sc0, sc.sc1, t, sc.ctx0_buf + m * CPU_D, sc.ctx1_buf + m * CPU_D);
        }

        // 6. Layer 1 Wvo0 + Wvo1 residual add (lockstep 6x16 GEMM!)
        gemm_mxn_k128<W_T, true, false, false>(sc.ctx0_buf, CPU_D, W.L1_Wvo0_p, sc.X_buf, CPU_D, M, CPU_D, wvo_scale, nullptr);
        gemm_mxn_k128<W_T, true, false, false>(sc.ctx1_buf, CPU_D, W.L1_Wvo1_p, sc.X_buf, CPU_D, M, CPU_D, wvo_scale, nullptr);

        // 7. Layer 1 MLP RMSNorm + MLP1 + MLP2 (lockstep 6x16 GEMM!)
        for (int m = 0; m < M; ++m) {
            avx2_rms_norm_128(sc.X_buf + m * CPU_D, sc.H_buf + m * CPU_D, nullptr, nullptr);
        }
        gemm_mxn_k128<W_T, false, true,  false>(sc.H_buf,   CPU_D, W.W1_mlp1_p, sc.act_buf, CPU_D, M, CPU_D, 1.0f, nullptr);
        gemm_mxn_k128<W_T, true,  false, false>(sc.act_buf, CPU_D, W.W1_mlp2_p, sc.X_buf,   CPU_D, M, CPU_D, 1.0f, nullptr);

        // 8. Final RMSNorm -> H_buf[m] + H2[m][t]
        for (int m = 0; m < M; ++m) {
            KV_T* h2_row = sc.template h2_seq<KV_T>(m) + t * CPU_D;
            if constexpr (sizeof(KV_T) == 4) {
                avx2_rms_norm_128(sc.X_buf + m * CPU_D, sc.H_buf + m * CPU_D, h2_row, nullptr);
            } else {
                avx2_rms_norm_128(sc.X_buf + m * CPU_D, sc.H_buf + m * CPU_D, nullptr, h2_row);
            }
        }

        // 9. Output Unembed (+ shared bias[t]) & Pointer Q (lockstep 6x16 GEMM!)
        gemm_mxn_k128<W_T, false, false, true >(sc.H_buf, CPU_D, W.UNEMBED_p, sc.logits_buf, CPU_VOCAB, M, CPU_VOCAB, 1.0f,     S.bias + t * CPU_VOCAB);
        gemm_mxn_k128<W_T, false, false, false>(sc.H_buf, CPU_D, W.PTR_M_p,   sc.ptrq_buf,   2 * CPU_D, M, 2 * CPU_D, mp_scale, nullptr);

        // 10. Pointer dots + Softmax + Sample (per sequence)
        const float* pos2_t = S.pos2 + t * CPU_PERIOD;
        for (int m = 0; m < M; ++m) {
            const float* pq = sc.ptrq_buf + m * 256;
            avx2_ptr_dots<KV_T>(sc.template h2_seq<KV_T>(m), pq + 0, pq + 128, pos2_t, t, sc.ptr_s);
            int nxt = avx2_output_softmax_sample(
                sc.logits_buf + m * CPU_VOCAB, sc.ptr_s, windows[m], t, true, temperature, rngs[m], sc.prob, sc.copy_buf, nullptr
            );
            cur_tok[m] = nxt;
            out_tokens[static_cast<size_t>(b0 + m) * n_gen + step] = nxt;
        }
    }
}

// ============================================================================
// Batched forward() for a single sequence [seq_len] -> [seq_len, 384] logprobs
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16>
static void run_forward_seq(
    const SharedFloatTables& S,
    const TypedWeights<W_T>& W,
    ThreadScratch& sc,
    const int* RESTRICT seq_ids,
    int seq_len,
    float* RESTRICT out_lp
) {
    constexpr float mp_scale = IS_FP16 ? CPU_SCALE_MP_DN : 1.0f;

    KV_T* H1 = sc.template h1_seq<KV_T>(0);
    KV_T* H2 = sc.template h2_seq<KV_T>(0);

    // 1. Layers 0 & 1 for all t = 0..seq_len-1 via 6x16 GEMM (leaves FP32 H2 in sc.H_buf!)
    prefill_batched_cpu<W_T, KV_T, IS_FP16>(S, W, sc, seq_ids, seq_len, H1, H2);

    // 2. Output projections across all seq_len positions via 6x16 GEMM
    gemm_mxn_k128<W_T, false, false, false>(sc.H_buf, CPU_D, W.UNEMBED_p, sc.logits_buf, CPU_VOCAB, seq_len, CPU_VOCAB, 1.0f,     nullptr);
    gemm_mxn_k128<W_T, false, false, false>(sc.H_buf, CPU_D, W.PTR_M_p,   sc.ptrq_buf,   2 * CPU_D, seq_len, 2 * CPU_D, mp_scale, nullptr);

    // 3. Per-position bias add + pointer dots + combined softmax -> log-probs
    uint64_t dummy_rng = 0;
    for (int t = 0; t < seq_len; ++t) {
        float* lt = sc.logits_buf + t * CPU_VOCAB;
        const float* bt = S.bias + t * CPU_VOCAB;
        for (int k = 0; k < CPU_VOCAB; k += 16) {
            _mm256_store_ps(lt + k + 0, _mm256_add_ps(_mm256_load_ps(lt + k + 0), _mm256_load_ps(bt + k + 0)));
            _mm256_store_ps(lt + k + 8, _mm256_add_ps(_mm256_load_ps(lt + k + 8), _mm256_load_ps(bt + k + 8)));
        }
        const float* pq = sc.ptrq_buf + t * 256;
        avx2_ptr_dots<KV_T>(H2, pq + 0, pq + 128, S.pos2 + t * CPU_PERIOD, t, sc.ptr_s);
        avx2_output_softmax_sample(lt, sc.ptr_s, seq_ids, t, false, 0.0f, dummy_rng, sc.prob, sc.copy_buf, out_lp + t * CPU_VOCAB);
    }
}

} // anonymous namespace

// ============================================================================
// Engine Struct
// ============================================================================
struct DaughterCpuEngine {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> tok2id;

    SharedFloatTables   shared;
    TypedWeights<float>    w_f32;
    TypedWeights<uint16_t> w_f16;

    CpuThreadPool* pool = nullptr;
    int default_threads = 1;
};

// ============================================================================
// Dispatch Templates
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16>
static int dispatch_generate_batch(
    DaughterCpuEngine* eng,
    const TypedWeights<W_T>& W,
    const int* prompt_ids,
    int prompt_len,
    int batch_size,
    int n_gen,
    float temperature,
    uint64_t seed,
    int req_threads,
    int* out_tokens
) {
    int init_window[CPU_PERIOD];
    int init_L = build_initial_window(prompt_ids, prompt_len, init_window);

    if (batch_size == 1) {
        // Cap spin-barrier B=1 threads at physical cores (<= 6) to avoid SMT spin starvation
        int max_b1 = std::min(6, std::max(1, eng->pool->max_threads() / 2));
        int b1_t = (req_threads > 0) ? std::min(req_threads, max_b1) : max_b1;
        if (b1_t <= 1) {
            generate_single_seq<W_T, KV_T, IS_FP16>(
                eng->shared, W, eng->pool->scratch(0), init_window, init_L, n_gen, temperature, seed, out_tokens
            );
        } else {
            generate_single_seq_mt<W_T, KV_T, IS_FP16>(
                eng->shared, W, *eng->pool, b1_t, init_window, init_L, n_gen, temperature, seed, out_tokens
            );
        }
        return 0;
    }

    // Shared prompt prefill ONCE for all B sequences!
    alignas(64) KV_T  init_H1[CPU_PERIOD * CPU_D];
    alignas(64) KV_T  init_H2[CPU_PERIOD * CPU_D];
    alignas(64) float init_logits[CPU_VOCAB];
    alignas(64) float init_ptrs[CPU_PERIOD];
    {
        ThreadScratch& sc0 = eng->pool->scratch(0);
        uint64_t dummy_rng = 0;
        if (init_L - 1 >= 4) {
            prefill_batched_cpu<W_T, KV_T, IS_FP16>(eng->shared, W, sc0, init_window, init_L - 1, init_H1, init_H2);
        } else {
            for (int t = 0; t < init_L - 1; ++t) {
                run_single_token_step<W_T, KV_T, IS_FP16>(
                    eng->shared, W, sc0, init_window, init_H1, init_H2, t, false, 0.0f, dummy_rng, nullptr, nullptr
                );
            }
        }
        run_single_token_step<W_T, KV_T, IS_FP16>(
            eng->shared, W, sc0, init_window, init_H1, init_H2, init_L - 1, true,
            0.0f, dummy_rng, init_logits, init_ptrs
        );
    }

    int eff_threads = (req_threads <= 0) ? eng->default_threads : std::min(req_threads, eng->pool->max_threads());
    // Choose chunk size so work spreads cleanly across all active threads (prefer multiples of 6, up to LOCKSTEP_M)
    int chunk = LOCKSTEP_M;
    if (eff_threads > 1 && batch_size < eff_threads * LOCKSTEP_M) {
        int ideal = (batch_size + eff_threads - 1) / eff_threads;
        if (ideal <= 6)       chunk = ideal;
        else if (ideal <= 12) chunk = 12;
        else                  chunk = LOCKSTEP_M;
    }
    int active_threads = std::min(eff_threads, (batch_size + chunk - 1) / chunk);

    std::atomic<int> next_b{0};
    eng->pool->run(active_threads, [&](int /*tid*/, ThreadScratch& sc) {
        for (;;) {
            int b0 = next_b.fetch_add(chunk, std::memory_order_relaxed);
            if (b0 >= batch_size) break;
            int M = std::min(chunk, batch_size - b0);
            generate_lockstep_chunk<W_T, KV_T, IS_FP16>(
                eng->shared, W, sc, init_window, init_L, init_H1, init_H2, init_logits, init_ptrs,
                b0, M, n_gen, temperature, seed, out_tokens
            );
        }
    });
    return 0;
}

template <typename W_T, typename KV_T, bool IS_FP16>
static int dispatch_forward(
    DaughterCpuEngine* eng,
    const TypedWeights<W_T>& W,
    const int* ids,
    int batch_size,
    int seq_len,
    int req_threads,
    float* out_logprobs
) {
    int eff_threads = (req_threads <= 0) ? eng->default_threads : std::min(req_threads, eng->pool->max_threads());
    int active_threads = std::min(eff_threads, batch_size);

    std::atomic<int> next_b{0};
    eng->pool->run(active_threads, [&](int /*tid*/, ThreadScratch& sc) {
        for (;;) {
            int b = next_b.fetch_add(1, std::memory_order_relaxed);
            if (b >= batch_size) break;
            run_forward_seq<W_T, KV_T, IS_FP16>(
                eng->shared, W, sc,
                ids + static_cast<size_t>(b) * seq_len,
                seq_len,
                out_logprobs + static_cast<size_t>(b) * seq_len * CPU_VOCAB
            );
        }
    });
    return 0;
}

// ============================================================================
// Public C API Implementation
// ============================================================================
extern "C" {

DAUGHTER_CPU_API DaughterCpuEngine* daughter_cpu_create(const char* model_dir, int num_threads) {
    if (!model_dir) return nullptr;
    std::string dir(model_dir);
    auto* eng = new DaughterCpuEngine();

    if (!load_vocab_json(dir + "/config.json", eng->vocab)) { delete eng; return nullptr; }
    for (int i = 0; i < CPU_VOCAB; ++i) eng->tok2id[eng->vocab[i]] = i;

    std::map<std::string, std::vector<double>> W;
    if (!load_safetensors(dir + "/model.safetensors", W)) { delete eng; return nullptr; }

    eng->shared.alloc();
    eng->w_f32.alloc();
    eng->w_f16.alloc();

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(CPU_D));

    auto store_pair = [](const double* src, float* dst32, uint16_t* dst16, size_t n, double scale16 = 1.0) {
        for (size_t k = 0; k < n; ++k) {
            dst32[k] = static_cast<float>(src[k]);
            dst16[k] = float_to_f16(static_cast<float>(src[k] * scale16));
        }
    };

    // Embed & Unembed
    std::vector<double> tmp_128x384(CPU_D * CPU_VOCAB);
    matmul_dd(W["input.meaning"].data(), W["descriptors"].data(), tmp_128x384.data(), CPU_D, CPU_D, CPU_VOCAB, false, false);
    std::vector<double> embed_d(CPU_VOCAB * CPU_D);
    for (int v = 0; v < CPU_VOCAB; ++v)
        for (int d = 0; d < CPU_D; ++d)
            embed_d[v * CPU_D + d] = W["input.word"][d * CPU_VOCAB + v] + tmp_128x384[d * CPU_VOCAB + v];
    store_pair(embed_d.data(), eng->w_f32.embed, eng->w_f16.embed, embed_d.size());

    matmul_dd(W["output.meaning"].data(), W["descriptors"].data(), tmp_128x384.data(), CPU_D, CPU_D, CPU_VOCAB, false, false);
    std::vector<double> unembed_d(CPU_VOCAB * CPU_D);
    for (int v = 0; v < CPU_VOCAB; ++v)
        for (int d = 0; d < CPU_D; ++d)
            unembed_d[v * CPU_D + d] = W["output.word"][d * CPU_VOCAB + v] + tmp_128x384[d * CPU_VOCAB + v];
    store_pair(unembed_d.data(), eng->w_f32.UNEMBED, eng->w_f16.UNEMBED, unembed_d.size());

    // Layer 0 exact algebraic absorption (S0/S1 lookup tables + V0/V1 value tables)
    std::vector<double> emb_norm(CPU_VOCAB * CPU_D);
    rms_norm_rows(embed_d.data(), emb_norm.data(), CPU_VOCAB, CPU_D);

    for (int h = 0; h < 2; ++h) {
        std::string pfx = "layers.0.heads." + std::to_string(h);
        const auto& Wq = W[pfx + ".q"];
        const auto& Wk = W[pfx + ".k"];
        const auto& Wv = W[pfx + ".v"];
        const auto& Wo = W[pfx + ".o"];

        std::vector<double> qt(CPU_VOCAB * CPU_HALF_D), qb(CPU_VOCAB * CPU_HALF_D);
        std::vector<double> kt(CPU_VOCAB * CPU_HALF_D), kb(CPU_VOCAB * CPU_HALF_D);
        matmul_dd(emb_norm.data(), Wq.data(),                    qt.data(), CPU_VOCAB, CPU_D, CPU_HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wq.data() + CPU_HALF_D * CPU_D, qb.data(), CPU_VOCAB, CPU_D, CPU_HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wk.data(),                    kt.data(), CPU_VOCAB, CPU_D, CPU_HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wk.data() + CPU_HALF_D * CPU_D, kb.data(), CPU_VOCAB, CPU_D, CPU_HALF_D, false, true);

        std::vector<double> Sp(CPU_VOCAB * CPU_VOCAB), Sc(CPU_VOCAB * CPU_VOCAB);
        matmul_dd(qt.data(), kt.data(), Sp.data(), CPU_VOCAB, CPU_HALF_D, CPU_VOCAB, false, true);
        matmul_dd(qb.data(), kb.data(), Sc.data(), CPU_VOCAB, CPU_HALF_D, CPU_VOCAB, false, true);
        float* dst_sc = (h == 0) ? eng->shared.S0_curr : eng->shared.S1_curr;
        float* dst_sp = (h == 0) ? eng->shared.S0_prev : eng->shared.S1_prev;
        for (size_t k = 0; k < Sc.size(); ++k) {
            dst_sc[k] = static_cast<float>(Sc[k] * inv_sqrt_d);
            dst_sp[k] = static_cast<float>(Sp[k] * inv_sqrt_d);
        }

        std::vector<double> Wvo(CPU_D * CPU_D), Vh(CPU_VOCAB * CPU_D);
        matmul_dd(Wo.data(), Wv.data(), Wvo.data(), CPU_D, CPU_D, CPU_D, false, false);
        matmul_dd(emb_norm.data(), Wvo.data(), Vh.data(), CPU_VOCAB, CPU_D, CPU_D, false, true);
        store_pair(Vh.data(),
                   (h == 0) ? eng->w_f32.V0 : eng->w_f32.V1,
                   (h == 0) ? eng->w_f16.V0 : eng->w_f16.V1,
                   Vh.size());
    }

    // Layer 0 MLP
    store_pair(W["layers.0.first"].data(),  eng->w_f32.W0_mlp1, eng->w_f16.W0_mlp1, CPU_D * CPU_D);
    store_pair(W["layers.0.second"].data(), eng->w_f32.W0_mlp2, eng->w_f16.W0_mlp2, CPU_D * CPU_D);

    // Layer 1 exact algebraic absorption (M0p, M0c, M1p, M1c + Wvo0, Wvo1)
    for (int h = 0; h < 2; ++h) {
        std::string pfx = "layers.1.heads." + std::to_string(h);
        const auto& Wq = W[pfx + ".q"];
        const auto& Wk = W[pfx + ".k"];
        const auto& Wv = W[pfx + ".v"];
        const auto& Wo = W[pfx + ".o"];

        std::vector<double> Mp(CPU_D * CPU_D), Mc(CPU_D * CPU_D), Wvo(CPU_D * CPU_D);
        matmul_dd(Wk.data(),                    Wq.data(),                    Mp.data(), CPU_D, CPU_HALF_D, CPU_D, true, false);
        matmul_dd(Wk.data() + CPU_HALF_D * CPU_D, Wq.data() + CPU_HALF_D * CPU_D, Mc.data(), CPU_D, CPU_HALF_D, CPU_D, true, false);
        for (double& v : Mp) v *= inv_sqrt_d;
        for (double& v : Mc) v *= inv_sqrt_d;
        matmul_dd(Wo.data(), Wv.data(), Wvo.data(), CPU_D, CPU_D, CPU_D, false, false);

        size_t off_p = static_cast<size_t>(h * 2 + 0) * CPU_D * CPU_D;
        size_t off_c = static_cast<size_t>(h * 2 + 1) * CPU_D * CPU_D;
        store_pair(Mp.data(),  eng->w_f32.L1_M + off_p, eng->w_f16.L1_M + off_p, CPU_D * CPU_D, CPU_SCALE_M1_UP);
        store_pair(Mc.data(),  eng->w_f32.L1_M + off_c, eng->w_f16.L1_M + off_c, CPU_D * CPU_D, CPU_SCALE_M1_UP);
        store_pair(Wvo.data(),
                   (h == 0) ? eng->w_f32.L1_Wvo0 : eng->w_f32.L1_Wvo1,
                   (h == 0) ? eng->w_f16.L1_Wvo0 : eng->w_f16.L1_Wvo1,
                   CPU_D * CPU_D, CPU_SCALE_WVO_UP);
    }

    // Layer 1 MLP
    store_pair(W["layers.1.first"].data(),  eng->w_f32.W1_mlp1, eng->w_f16.W1_mlp1, CPU_D * CPU_D);
    store_pair(W["layers.1.second"].data(), eng->w_f32.W1_mlp2, eng->w_f16.W1_mlp2, CPU_D * CPU_D);

    // Pointer head absorbed matrices Mpp, Mpc
    {
        const auto& Wpq = W["pointer.q"];
        const auto& Wpk = W["pointer.k"];
        std::vector<double> Mpp(CPU_D * CPU_D), Mpc(CPU_D * CPU_D);
        matmul_dd(Wpk.data(),                    Wpq.data(),                    Mpp.data(), CPU_D, CPU_HALF_D, CPU_D, true, false);
        matmul_dd(Wpk.data() + CPU_HALF_D * CPU_D, Wpq.data() + CPU_HALF_D * CPU_D, Mpc.data(), CPU_D, CPU_HALF_D, CPU_D, true, false);
        for (double& v : Mpp) v *= inv_sqrt_d;
        for (double& v : Mpc) v *= inv_sqrt_d;
        store_pair(Mpp.data(), eng->w_f32.PTR_M,               eng->w_f16.PTR_M,               CPU_D * CPU_D, CPU_SCALE_MP_UP);
        store_pair(Mpc.data(), eng->w_f32.PTR_M + CPU_D*CPU_D, eng->w_f16.PTR_M + CPU_D*CPU_D, CPU_D * CPU_D, CPU_SCALE_MP_UP);
    }

    // Bias & Positional Biases (exact FP32)
    {
        const auto& B = W["bias"];
        for (size_t k = 0; k < B.size(); ++k) eng->shared.bias[k] = static_cast<float>(B[k]);
        float* pos_ptrs[3] = {eng->shared.pos0, eng->shared.pos1, eng->shared.pos2};
        for (int i = 0; i < 3; ++i) {
            const auto& P = W["position." + std::to_string(i)];
            for (size_t k = 0; k < P.size(); ++k) pos_ptrs[i][k] = static_cast<float>(P[k]);
        }
    }

    // Panel-pack all 9 matmul matrices into [N/16][128][16] for 6x16 AVX2 GEMM
    eng->w_f32.pack_all();
    eng->w_f16.pack_all();

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 1;
    int pool_n = (num_threads > 0) ? std::max(num_threads, hw) : hw;
    eng->default_threads = (num_threads > 0) ? num_threads : hw;
    eng->pool = new CpuThreadPool(pool_n);

    return eng;
}

DAUGHTER_CPU_API void daughter_cpu_destroy(DaughterCpuEngine* eng) {
    if (!eng) return;
    delete eng->pool;
    eng->w_f32.release();
    eng->w_f16.release();
    eng->shared.release();
    delete eng;
}

DAUGHTER_CPU_API int daughter_cpu_num_threads(const DaughterCpuEngine* eng) {
    return eng ? eng->default_threads : 0;
}

DAUGHTER_CPU_API int daughter_cpu_vocab_size(const DaughterCpuEngine* eng) {
    return eng ? CPU_VOCAB : 0;
}

DAUGHTER_CPU_API int daughter_cpu_period(const DaughterCpuEngine* eng) {
    return eng ? CPU_PERIOD : 0;
}

DAUGHTER_CPU_API const char* daughter_cpu_vocab_token(const DaughterCpuEngine* eng, int id) {
    if (!eng || id < 0 || id >= CPU_VOCAB) return "";
    return eng->vocab[id].c_str();
}

DAUGHTER_CPU_API int daughter_cpu_encode(const DaughterCpuEngine* eng, const char* utf8_text, int* out_ids, int max_ids) {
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

DAUGHTER_CPU_API int daughter_cpu_decode(const DaughterCpuEngine* eng, const int* ids, int n_ids, char* out_utf8, int max_bytes) {
    if (!eng || !ids || !out_utf8 || max_bytes <= 0) return 0;
    int pos = 0;
    for (int i = 0; i < n_ids; ++i) {
        int id = ids[i];
        const std::string& tok = (id >= 0 && id < CPU_VOCAB) ? eng->vocab[id] : eng->vocab[1];
        if (pos + static_cast<int>(tok.size()) >= max_bytes) break;
        std::memcpy(out_utf8 + pos, tok.data(), tok.size());
        pos += static_cast<int>(tok.size());
    }
    out_utf8[pos] = '\0';
    return pos;
}

DAUGHTER_CPU_API int daughter_cpu_generate_batch(
    DaughterCpuEngine* eng,
    const int* prompt_ids,
    int prompt_len,
    int batch_size,
    int n_gen,
    float temperature,
    uint64_t seed,
    DaughterCpuPrecision precision,
    int num_threads,
    int* out_tokens,
    double* out_ms
) {
    if (!eng || !prompt_ids || prompt_len <= 0 || batch_size <= 0 || n_gen <= 0 || !out_tokens) return -1;

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    int rc = 0;
    if (precision == DAUGHTER_CPU_FP32) {
        rc = dispatch_generate_batch<float, float, false>(
            eng, eng->w_f32, prompt_ids, prompt_len, batch_size, n_gen, temperature, seed, num_threads, out_tokens
        );
    } else {
        rc = dispatch_generate_batch<uint16_t, uint16_t, true>(
            eng, eng->w_f16, prompt_ids, prompt_len, batch_size, n_gen, temperature, seed, num_threads, out_tokens
        );
    }

    auto t1 = clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rc;
}

DAUGHTER_CPU_API int daughter_cpu_forward(
    DaughterCpuEngine* eng,
    const int* ids,
    int batch_size,
    int seq_len,
    DaughterCpuPrecision precision,
    int num_threads,
    float* out_logprobs,
    double* out_ms
) {
    if (!eng || !ids || batch_size <= 0 || seq_len <= 0 || seq_len > CPU_PERIOD || !out_logprobs) return -1;

    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    int rc = 0;
    if (precision == DAUGHTER_CPU_FP32) {
        rc = dispatch_forward<float, float, false>(
            eng, eng->w_f32, ids, batch_size, seq_len, num_threads, out_logprobs
        );
    } else {
        rc = dispatch_forward<uint16_t, uint16_t, true>(
            eng, eng->w_f16, ids, batch_size, seq_len, num_threads, out_logprobs
        );
    }

    auto t1 = clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rc;
}

} // extern "C"
