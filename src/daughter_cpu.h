#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef DAUGHTER_CPU_EXPORTS
    #define DAUGHTER_CPU_API __declspec(dllexport)
  #else
    #define DAUGHTER_CPU_API __declspec(dllimport)
  #endif
#else
  #define DAUGHTER_CPU_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DaughterCpuEngine DaughterCpuEngine;

typedef enum DaughterCpuPrecision {
    DAUGHTER_CPU_FP32 = 0, // Exact FP32 weights + AVX2/FMA3 (~3.5e-6 vs fp64)
    DAUGHTER_CPU_FP16 = 1, // Prescaled F16C FP16 weights (480 KB active -> fits in 512 KB L2!) + FP32 FMA3
    DAUGHTER_CPU_AUTO = 2  // Auto-selects fastest CPU mode (FP16 F16C)
} DaughterCpuPrecision;

// Create & load model from folder containing config.json and model.safetensors.
// num_threads <= 0 auto-detects available CPU threads.
DAUGHTER_CPU_API DaughterCpuEngine* daughter_cpu_create(const char* model_dir, int num_threads);
DAUGHTER_CPU_API void daughter_cpu_destroy(DaughterCpuEngine* eng);

DAUGHTER_CPU_API int daughter_cpu_num_threads(const DaughterCpuEngine* eng);
DAUGHTER_CPU_API int daughter_cpu_vocab_size(const DaughterCpuEngine* eng);
DAUGHTER_CPU_API int daughter_cpu_period(const DaughterCpuEngine* eng);
DAUGHTER_CPU_API const char* daughter_cpu_vocab_token(const DaughterCpuEngine* eng, int id);

DAUGHTER_CPU_API int daughter_cpu_encode(const DaughterCpuEngine* eng, const char* utf8_text, int* out_ids, int max_ids);
DAUGHTER_CPU_API int daughter_cpu_decode(const DaughterCpuEngine* eng, const int* ids, int n_ids, char* out_utf8, int max_bytes);

// Autoregressive generation (single-stream or multi-threaded batched).
// num_threads <= 0 uses engine default; num_threads == 1 forces single-threaded execution.
// Writes elapsed wall time in ms to out_ms if non-NULL.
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
);

// Exact batched forward(): computes log-probabilities [batch_size, seq_len, 384].
DAUGHTER_CPU_API int daughter_cpu_forward(
    DaughterCpuEngine* eng,
    const int* ids,
    int batch_size,
    int seq_len,
    DaughterCpuPrecision precision,
    int num_threads,
    float* out_logprobs,
    double* out_ms
);

#ifdef __cplusplus
}
#endif
