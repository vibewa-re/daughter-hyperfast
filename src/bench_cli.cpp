#include "daughter_engine.h"
#include "openai_api_server.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#endif

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void print_help(const char* prog) {
    printf(
        "Daughter CUDA Engine CLI\n"
        "\n"
        "Usage:\n"
        "  %s [options]\n"
        "\n"
        "Generation options:\n"
        "  -m, --model <dir>       Model directory with config.json & model.safetensors (default: daughter-eim1)\n"
        "  -p, --prompt <text>     UTF-8 prompt text (default: \"~\")\n"
        "      --prompt-file <f>   Read UTF-8 prompt text from file\n"
        "  -n, --tokens <int>      Number of characters to generate per sequence (default: 80)\n"
        "  -t, --temp <float>      Sampling temperature; 0 = greedy argmax (default: 0.85)\n"
        "  -s, --seed <uint64>     RNG seed (default: 0)\n"
        "  -b, --batch <int>       Number of independent sequences to generate (default: 1)\n"
        "      --precision <mode>  auto (default), ptx_b1, ptx_tc, fp16, fp16_tc, fp32, coop\n"
        "      --no-prompt         Print only newly generated characters (omit prompt prefix)\n"
        "      --stats             Print timing and throughput stats to stderr\n"
        "\n"
        "API server mode (OpenAI v1 /v1/chat/completions):\n"
        "      --api               Start OpenAI-compatible HTTP API server\n"
        "      --host <addr>       Bind address for --api (default: 127.0.0.1)\n"
        "      --port <int>        TCP port for --api (default: 8000)\n"
        "\n"
        "Benchmark mode:\n"
        "      --bench             Run full single-stream, batched, and forward() benchmarks\n"
        "  -h, --help              Show this help message\n"
        "\n"
        "Examples:\n"
        "  %s -m ./daughter-eim1 -p \"~今夜的月\" -n 80 -t 0.85 -s 42 --stats\n"
        "  %s -m ./daughter-eim1 -p \"~\" -b 10 -n 80 -t 0.85 -s 0\n"
        "  %s -m ./daughter-eim1 -p \"~今夜的月\" -n 120 -t 0 --precision fp32\n"
        "  %s -m ./daughter-eim1 --api --port 8000\n"
        "  %s -m ./daughter-eim1 --bench\n",
        prog, prog, prog, prog, prog, prog
    );
}

static bool parse_precision(const std::string& s, DaughterPrecision& out) {
    if (s == "auto") { out = DAUGHTER_AUTO; return true; }
    if (s == "ptx" || s == "ptx_b1") { out = DAUGHTER_PTX_B1; return true; }
    if (s == "ptx_tc") { out = DAUGHTER_PTX_TC; return true; }
    if (s == "fp16") { out = DAUGHTER_FP16; return true; }
    if (s == "fp16_tc" || s == "tc") { out = DAUGHTER_FP16_TC; return true; }
    if (s == "fp32") { out = DAUGHTER_FP32; return true; }
    if (s == "coop" || s == "fp16_coop") { out = DAUGHTER_FP16_COOP; return true; }
    return false;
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
    printf("  [%4s] B=%5d, n=%4d | kernel: %8.3f ms (%11.0f tok/s, %6.2f us/tok/seq) | wall: %8.3f ms (%11.0f tok/s)\n",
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

static int run_benchmarks(DaughterEngine* eng, double load_ms) {
    printf("Loaded Daughter CUDA Engine in %.2f ms\n\n", load_ms);

    const char* prompt_utf8 = "~\xE4\xBB\x8A\xE5\xA4\x9C\xE7\x9A\x84\xE6\x9C\x88"; // ~今夜的月
    std::vector<int> prompt(64);
    int plen = daughter_encode(eng, prompt_utf8, prompt.data(), (int)prompt.size());
    prompt.resize(plen);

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

    // Warm up GPU P0 boost clocks thoroughly before timing B=1 latency
    {
        std::vector<int> warm(2560 * 80);
        for (int i = 0; i < 15; ++i) {
            daughter_generate_batch(eng, prompt.data(), plen, 2560, 80, 0.85f, i, DAUGHTER_PTX_TC, warm.data(), nullptr);
        }
    }

    printf("=== Single-Stream Autoregressive Generation (B=1): PTX vs CUDA C++ ===\n");
    for (int n : {80, 124, 500, 2000}) {
        bench_gen(eng, prompt, 1, n, DAUGHTER_PTX_B1, "PTX1", 5, 25);
        bench_gen(eng, prompt, 1, n, DAUGHTER_FP16,   "FP16", 5, 25);
        bench_gen(eng, prompt, 1, n, DAUGHTER_FP32,   "FP32", 3, 15);
    }

    printf("\n=== Batched Autoregressive Generation (n=80): PTX1 vs FP16 ===\n");
    for (int B : {1, 8, 64, 80, 160, 320}) {
        bench_gen(eng, prompt, B, 80, DAUGHTER_PTX_B1, "PTX1", 2, 7);
        bench_gen(eng, prompt, B, 80, DAUGHTER_FP16,   "FP16", 2, 7);
    }
    printf("\n=== Batched Autoregressive Generation — Tensor Core + FlashAttn (n=80): PTX vs WMMA ===\n");
    for (int B : {64, 256, 640, 1280, 2560, 3840, 5120, 7680, 10240}) {
        bench_gen(eng, prompt, B, 80, DAUGHTER_PTX_TC,  "PTXT", 2, 7);
        bench_gen(eng, prompt, B, 80, DAUGHTER_FP16_TC, "TC16", 2, 7);
    }
    printf("\n=== Batched Autoregressive Generation (n=500, with 6x 128->64 window resets): PTX1 vs FP16 ===\n");
    for (int B : {1, 8, 80, 320}) {
        bench_gen(eng, prompt, B, 500, DAUGHTER_PTX_B1, "PTX1", 2, 5);
        bench_gen(eng, prompt, B, 500, DAUGHTER_FP16,   "FP16", 2, 5);
    }
    printf("\n=== Batched Autoregressive Generation — Tensor Core + FlashAttn (n=500): PTX vs WMMA ===\n");
    for (int B : {256, 1280, 2560, 3840, 5120, 7680}) {
        bench_gen(eng, prompt, B, 500, DAUGHTER_PTX_TC,  "PTXT", 2, 5);
        bench_gen(eng, prompt, B, 500, DAUGHTER_FP16_TC, "TC16", 2, 5);
    }

    printf("\n=== Batched forward() [T=128]: PTX vs WMMA ===\n");
    for (int B : {1, 8, 64, 256, 1024}) {
        bench_fwd(eng, B, 128, DAUGHTER_FP32, "FP32", 2, 7);
        bench_fwd(eng, B, 128, DAUGHTER_FP16, "FP16", 2, 7);
        if (B >= 64) {
            bench_fwd(eng, B, 128, DAUGHTER_PTX_TC,  "PTXT", 2, 7);
            bench_fwd(eng, B, 128, DAUGHTER_FP16_TC, "TC16", 2, 7);
        }
    }
    return 0;
}

static std::vector<std::string> get_utf8_args(int argc, char** argv) {
    std::vector<std::string> args;
#ifdef _WIN32
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv) {
        args.reserve(wargc);
        for (int i = 0; i < wargc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 0 ? n - 1 : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, nullptr, nullptr);
            args.push_back(std::move(s));
        }
        LocalFree(wargv);
        return args;
    }
#endif
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return args;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::vector<std::string> args = get_utf8_args(argc, argv);
    const char* prog = args.empty() ? "daughter" : args[0].c_str();

    std::string model_dir = "daughter-eim1";
    std::string prompt_utf8 = "~";
    std::string prompt_file;
    int n_gen = 80;
    float temperature = 0.85f;
    uint64_t seed = 0;
    int batch_size = 1;
    DaughterPrecision precision = DAUGHTER_AUTO;
    bool no_prompt = false;
    bool show_stats = false;
    bool bench_mode = false;
    bool api_mode = false;
    std::string api_host = "127.0.0.1";
    int api_port = 8000;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need_val = [&](const char* flag) -> const std::string& {
            if (i + 1 >= args.size()) {
                fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return args[++i];
        };
        if (a == "-h" || a == "--help") {
            print_help(prog);
            return 0;
        } else if (a == "-m" || a == "--model") {
            model_dir = need_val(a.c_str());
        } else if (a == "-p" || a == "--prompt") {
            prompt_utf8 = need_val(a.c_str());
        } else if (a == "--prompt-file") {
            prompt_file = need_val(a.c_str());
        } else if (a == "-n" || a == "--tokens") {
            n_gen = std::atoi(need_val(a.c_str()).c_str());
        } else if (a == "-t" || a == "--temp" || a == "--temperature") {
            temperature = std::strtof(need_val(a.c_str()).c_str(), nullptr);
        } else if (a == "-s" || a == "--seed") {
            seed = std::strtoull(need_val(a.c_str()).c_str(), nullptr, 10);
        } else if (a == "-b" || a == "--batch") {
            batch_size = std::atoi(need_val(a.c_str()).c_str());
        } else if (a == "--precision") {
            std::string ps = need_val(a.c_str());
            if (!parse_precision(ps, precision)) {
                fprintf(stderr, "Unknown precision '%s' (expected: auto, ptx_b1, ptx_tc, fp16, fp16_tc, fp32, coop)\n", ps.c_str());
                return 2;
            }
        } else if (a == "--no-prompt") {
            no_prompt = true;
        } else if (a == "--stats") {
            show_stats = true;
        } else if (a == "--bench") {
            bench_mode = true;
        } else if (a == "--api") {
            api_mode = true;
        } else if (a == "--host") {
            api_host = need_val(a.c_str());
        } else if (a == "--port") {
            api_port = std::atoi(need_val(a.c_str()).c_str());
        } else if (!a.empty() && a[0] != '-') {
            // Positional model_dir shorthand (backwards compatible)
            model_dir = a;
        } else {
            fprintf(stderr, "Unknown option: %s (try --help)\n", a.c_str());
            return 2;
        }
    }

    if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        if (!pf) {
            fprintf(stderr, "Failed to open prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << pf.rdbuf();
        prompt_utf8 = ss.str();
        // Strip UTF-8 BOM if present
        if (prompt_utf8.size() >= 3 &&
            static_cast<unsigned char>(prompt_utf8[0]) == 0xEF &&
            static_cast<unsigned char>(prompt_utf8[1]) == 0xBB &&
            static_cast<unsigned char>(prompt_utf8[2]) == 0xBF) {
            prompt_utf8.erase(0, 3);
        }
    }

    if (n_gen <= 0 || batch_size <= 0) {
        fprintf(stderr, "--tokens and --batch must be positive integers.\n");
        return 2;
    }

    double t_load0 = now_ms();
    DaughterEngine* eng = daughter_create(model_dir.c_str());
    double load_ms = now_ms() - t_load0;
    if (!eng) {
        fprintf(stderr, "Failed to load Daughter model from '%s' (expected config.json and model.safetensors)\n",
                model_dir.c_str());
        return 1;
    }

    if (bench_mode) {
        int rc = run_benchmarks(eng, load_ms);
        daughter_destroy(eng);
        return rc;
    }

    if (api_mode) {
        daughter_api::ServerConfig cfg;
        cfg.host = api_host;
        cfg.port = api_port;
        cfg.model_id = "daughter-eim1";
        cfg.engine_name = "ptx-cuda";
        cfg.default_max_tokens = n_gen;
        cfg.default_temperature = temperature;
        cfg.base_seed = seed;

        auto gen_fn = [&](const std::string& p_utf8, int bsz, int max_tok, float temp, uint64_t req_seed) {
            daughter_api::GenResult out;
            std::vector<int> pids(p_utf8.size() + 4);
            int pl = daughter_encode(eng, p_utf8.c_str(), pids.data(), static_cast<int>(pids.size()));
            if (pl <= 0) {
                pids.resize(1);
                pids[0] = 0; // '~'
                pl = 1;
            } else {
                pids.resize(pl);
            }
            out.prompt_tokens = pl;
            out.completion_tokens_per_choice = max_tok;

            std::vector<int> toks(static_cast<size_t>(bsz) * static_cast<size_t>(max_tok));
            float kms = 0.0f;
            int rc = daughter_generate_batch(
                eng, pids.data(), pl, bsz, max_tok, temp, req_seed, precision, toks.data(), &kms
            );
            out.rc = rc;
            out.elapsed_ms = static_cast<double>(kms);
            if (rc != 0) {
                out.error_msg = "daughter_generate_batch failed with code " + std::to_string(rc);
                return out;
            }
            std::vector<char> dbuf(static_cast<size_t>(max_tok) * 4 + 16);
            out.choices.reserve(bsz);
            for (int b = 0; b < bsz; ++b) {
                int nb = daughter_decode(
                    eng, toks.data() + static_cast<size_t>(b) * max_tok, max_tok,
                    dbuf.data(), static_cast<int>(dbuf.size())
                );
                out.choices.emplace_back(dbuf.data(), static_cast<size_t>(nb));
            }
            return out;
        };

        int rc = daughter_api::run_openai_server(cfg, gen_fn);
        daughter_destroy(eng);
        return rc;
    }

    if (prompt_utf8.empty()) prompt_utf8 = "~";
    std::vector<int> prompt_ids(prompt_utf8.size() + 4);
    int plen = daughter_encode(eng, prompt_utf8.c_str(), prompt_ids.data(), static_cast<int>(prompt_ids.size()));
    prompt_ids.resize(plen);
    if (plen == 0) {
        fprintf(stderr, "Prompt encoded to 0 tokens.\n");
        daughter_destroy(eng);
        return 1;
    }

    std::vector<int> out_tokens(static_cast<size_t>(batch_size) * static_cast<size_t>(n_gen));
    float kernel_ms = 0.0f;
    double t0 = now_ms();
    int rc = daughter_generate_batch(
        eng,
        prompt_ids.data(),
        plen,
        batch_size,
        n_gen,
        temperature,
        seed,
        precision,
        out_tokens.data(),
        &kernel_ms
    );
    double wall_ms = now_ms() - t0;
    if (rc != 0) {
        fprintf(stderr, "Generation failed with error code %d\n", rc);
        daughter_destroy(eng);
        return 1;
    }

    // Decode and print outputs
    std::vector<char> decode_buf(static_cast<size_t>(n_gen) * 4 + 16);
    for (int b = 0; b < batch_size; ++b) {
        if (batch_size > 1) printf("--- [%d] ---\n", b);
        if (!no_prompt) fwrite(prompt_utf8.data(), 1, prompt_utf8.size(), stdout);
        int bytes = daughter_decode(
            eng,
            out_tokens.data() + static_cast<size_t>(b) * n_gen,
            n_gen,
            decode_buf.data(),
            static_cast<int>(decode_buf.size())
        );
        fwrite(decode_buf.data(), 1, bytes, stdout);
        fputc('\n', stdout);
    }
    fflush(stdout);

    if (show_stats) {
        double total_toks = static_cast<double>(batch_size) * n_gen;
        double kern_tps = (kernel_ms > 0.0f) ? (total_toks / (kernel_ms / 1000.0)) : 0.0;
        double wall_tps = (wall_ms > 0.0) ? (total_toks / (wall_ms / 1000.0)) : 0.0;
        fprintf(stderr,
                "[stats] load=%.2f ms | B=%d n=%d | kernel=%.3f ms (%.0f tok/s, %.2f us/tok/seq) | wall=%.3f ms (%.0f tok/s)\n",
                load_ms, batch_size, n_gen, kernel_ms, kern_tps, (kernel_ms * 1000.0) / n_gen, wall_ms, wall_tps);
    }

    daughter_destroy(eng);
    return 0;
}
