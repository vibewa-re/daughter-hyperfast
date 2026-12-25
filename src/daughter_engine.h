#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef DAUGHTER_EXPORTS
    #define DAUGHTER_API __declspec(dllexport)
  #else
    #define DAUGHTER_API __declspec(dllimport)
  #endif
#else
  #define DAUGHTER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DaughterEngine DaughterEngine;

typedef enum DaughterPrecision {
    DAUGHTER_FP32 = 0,          // Exact FP32 weights + FP32 KV + FP32 math (~3e-6 vs fp64)
    DAUGHTER_FP16 = 1,          // 1024-thread __hfma2 smem-KV persistent megakernel (CUDA C++)
    DAUGHTER_FP16_TC = 2,       // Batched Ampere Tensor Core + Online Flash-Attention (CUDA C++ WMMA)
    DAUGHTER_FP16_COOP = 3,     // 8-SM Cooperative B=1 megakernel (experimental)
    DAUGHTER_AUTO = 4,          // Auto-selects fastest kernel for the given batch_size
    DAUGHTER_PTX_B1 = 5,        // Raw PTX 1024-thread bank-free megakernel + PTX MMA 64-tok reset
    DAUGHTER_PTX_TC = 6         // Raw PTX mma.sync.m16n8k16 + ldmatrix.x4 + 3-block/SM FlashAttn
} DaughterPrecision;

// Create & load model from folder containing model.safetensors and config.json.
// Returns NULL on failure.
DAUGHTER_API DaughterEngine* daughter_create(const char* model_dir);
DAUGHTER_API void daughter_destroy(DaughterEngine* eng);

// Query model constants & vocabulary (UTF-8 strings).
DAUGHTER_API int daughter_vocab_size(const DaughterEngine* eng);
DAUGHTER_API int daughter_period(const DaughterEngine* eng);
DAUGHTER_API const char* daughter_vocab_token(const DaughterEngine* eng, int id);

// Encode UTF-8 text into token IDs (unknown codepoint -> 1). Returns number of tokens written.
DAUGHTER_API int daughter_encode(const DaughterEngine* eng, const char* utf8_text, int* out_ids, int max_ids);

// Decode token IDs into UTF-8 text (null-terminated). Returns byte length written (excluding NUL).
DAUGHTER_API int daughter_decode(const DaughterEngine* eng, const int* ids, int n_ids, char* out_utf8, int max_bytes);

// Single-launch batched autoregressive generation.
// All batch_size sequences start from the same prompt_ids[0..prompt_len-1]
// (or distinct prompts via daughter_generate_batch_prompts).
// Generates n_gen tokens per sequence into out_tokens[batch_size * n_gen] (generated tokens only, row-major).
// Uses seed + seq_idx per sequence for independent deterministic streams.
// temperature <= 0.0f selects greedy argmax.
// If out_kernel_ms != NULL, writes exact GPU event elapsed time (ms) of the kernel launch.
// Returns 0 on success, non-zero on error.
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
);

// Variant where each sequence b in [0..batch_size-1] has its own prompt
// of length prompt_lens[b] located at prompt_ids + prompt_offsets[b].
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
);

// Exact batched forward(): computes log-probabilities [batch_size, seq_len, 384]
// for ids[batch_size, seq_len] (1 <= seq_len <= 128), matching daughter.py's forward().
// out_logprobs must hold batch_size * seq_len * 384 floats.
// If out_kernel_ms != NULL, writes GPU event elapsed time (ms).
DAUGHTER_API int daughter_forward(
    DaughterEngine* eng,
    const int* ids,
    int batch_size,
    int seq_len,
    DaughterPrecision precision,
    float* out_logprobs,
    float* out_kernel_ms
);

// Optional helper to synchronize engine stream.
DAUGHTER_API void daughter_sync(DaughterEngine* eng);

#ifdef __cplusplus
}
#endif
