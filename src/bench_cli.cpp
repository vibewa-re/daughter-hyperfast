#include "daughter_engine.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void bench_gen(
    DaughterEngine* eng,
    const std::vector<int>& prompt,
    int B,
    int n_gen,
    DaughterPrecision prec,
    const char* prec_name,
    int warmup,
    int runs
) {
    std::vector<int> out(static_cast<size_t>(B) * n_gen);
    float kms = 0.0f;
    for (int i = 0; i < warmup; ++i) {
        daughter_generate_batch(eng, prompt.data(), (int)prompt.size(), B, n_gen, 0.85f, 100 + i, prec, out.data(), &kms);
    }
    std::vector<double> wall_ms, kern_ms;
    for (int i = 0; i < runs; ++i) {
        double t0 = now_ms();
        int rc = daughter_generate_batch(eng, prompt.data(), (int)prompt.size(), B, n_gen, 0.85f, i, prec, out.data(), &kms);
        double t1 = now_ms();
        if (rc != 0) {
            printf("ERROR rc=%d\n", rc);
            return;
        }
        wall_ms.push_back(t1 - t0);
        kern_ms.push_back(kms);
    }
    std::sort(wall_ms.begin(), wall_ms.end());
    std::sort(kern_ms.begin(), kern_ms.end());
    double med_wall = wall_ms[runs / 2];
    double med_kern = kern_ms[runs / 2];
    double total_toks = static_cast<double>(B) * n_gen;
    double wall_tps = total_toks / (med_wall / 1000.0);
    double kern_tps = total_toks / (med_kern / 1000.0);
    printf("  [%4s] B=%4d, n=%4d | kernel: %8.3f ms (%11.0f tok/s, %6.2f us/tok/seq) | wall: %8.3f ms (%11.0f tok/s)\n",
           prec_name, B, n_gen, med_kern, kern_tps, (med_kern * 1000.0) / n_gen, med_wall, wall_tps);
    fflush(stdout);
}

static void bench_fwd(
    DaughterEngine* eng,
    int B,
    int T,
    DaughterPrecision prec,
    const char* prec_name,
    int warmup,
    int runs
) {
    std::vector<int> ids(static_cast<size_t>(B) * T);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>((i * 73 + 11) % 384);
    std::vector<float> lp(static_cast<size_t>(B) * T * 384);
    float kms = 0.0f;
    for (int i = 0; i < warmup; ++i) daughter_forward(eng, ids.data(), B, T, prec, lp.data(), &kms);
    std::vector<double> kern_ms;
    for (int i = 0; i < runs; ++i) {
        daughter_forward(eng, ids.data(), B, T, prec, lp.data(), &kms);
        kern_ms.push_back(kms);
    }
    std::sort(kern_ms.begin(), kern_ms.end());
    double med = kern_ms[runs / 2];
    double seq_s = B / (med / 1000.0);
    double pos_s = (static_cast<double>(B) * T) / (med / 1000.0);
    printf("  [%4s] forward(B=%4d, T=%3d) | kernel: %8.3f ms | %10.0f seq/s | %12.0f pos/s\n",
           prec_name, B, T, med, seq_s, pos_s);
    fflush(stdout);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    const char* model_dir = (argc > 1) ? argv[1] : "daughter-eim1";
    double t0 = now_ms();
    DaughterEngine* eng = daughter_create(model_dir);
    double load_ms = now_ms() - t0;
    if (!eng) {
        fprintf(stderr, "Failed to create engine from %s\n", model_dir);
        return 1;
    }
    printf("Loaded Daughter CUDA Engine in %.2f ms\n\n", load_ms);

    const char* prompt_utf8 = "~\xE4\xBB\x8A\xE5\xA4\x9C\xE7\x9A\x84\xE6\x9C\x88"; // ~今夜的月
    std::vector<int> prompt(64);
    int plen = daughter_encode(eng, prompt_utf8, prompt.data(), (int)prompt.size());
    prompt.resize(plen);

    // Sample poem output
    {
        std::vector<int> gen(80);
        float kms = 0.0f;
        daughter_generate_batch(eng, prompt.data(), plen, 1, 80, 0.85f, 42, DAUGHTER_FP16, gen.data(), &kms);
        std::vector<int> full = prompt;
        full.insert(full.end(), gen.begin(), gen.end());
        char buf[1024];
        daughter_decode(eng, full.data(), (int)full.size(), buf, sizeof(buf));
        printf("Sample poem (FP16, seed=42, kernel=%.3f ms):\n%s\n\n", kms, buf);
    }

    // Warm up GPU P0 boost clocks before timing B=1 latency!
    {
        std::vector<int> warm(256 * 80);
        for (int i = 0; i < 10; ++i) {
            daughter_generate_batch(eng, prompt.data(), plen, 256, 80, 0.85f, i, DAUGHTER_FP16_TC, warm.data(), nullptr);
        }
    }

    printf("=== Single-Stream Autoregressive Generation (B=1) ===\n");
    for (int n : {80, 124, 500, 2000}) {
        bench_gen(eng, prompt, 1, n, DAUGHTER_FP16,      "FP16", 5, 25);
        bench_gen(eng, prompt, 1, n, DAUGHTER_FP32,      "FP32", 3, 15);
        bench_gen(eng, prompt, 1, n, DAUGHTER_FP16_COOP, "COOP", 5, 15);
    }

    printf("\n=== Batched Autoregressive Generation (n=80) ===\n");
    for (int B : {1, 8, 64, 80, 160, 320, 1024}) {
        bench_gen(eng, prompt, B, 80, DAUGHTER_FP16, "FP16", 2, 7);
    }
    printf("\n=== Batched Autoregressive Generation — Tensor Core + FlashAttn (n=80) ===\n");
    for (int B : {16, 64, 256, 640, 1280, 2560, 5120, 10240}) {
        bench_gen(eng, prompt, B, 80, DAUGHTER_FP16_TC, "TC16", 2, 7);
    }
    printf("\n=== Batched Autoregressive Generation (n=500, steady-state with window resets) ===\n");
    for (int B : {1, 8, 80, 320}) {
        bench_gen(eng, prompt, B, 500, DAUGHTER_FP16, "FP16", 2, 5);
    }
    printf("\n=== Batched Autoregressive Generation — Tensor Core + FlashAttn (n=500) ===\n");
    for (int B : {256, 1280, 2560, 5120}) {
        bench_gen(eng, prompt, B, 500, DAUGHTER_FP16_TC, "TC16", 2, 5);
    }

    printf("\n=== Batched forward() [T=128] ===\n");
    for (int B : {1, 8, 64, 256, 1024}) {
        bench_fwd(eng, B, 128, DAUGHTER_FP32,    "FP32", 2, 7);
        bench_fwd(eng, B, 128, DAUGHTER_FP16,    "FP16", 2, 7);
        if (B >= 64) bench_fwd(eng, B, 128, DAUGHTER_FP16_TC, "TC16", 2, 7);
    }

    daughter_destroy(eng);
    return 0;
}
