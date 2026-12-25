#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>

// ============================================================================
// Model architecture constants (Daughter EIM1)
// ============================================================================
static constexpr int VOCAB       = 384;
static constexpr int D           = 128;
static constexpr int HALF_D      = 64;
static constexpr int PERIOD      = 128;
static constexpr int HALF_PERIOD = 64;

// Power-of-2 prescaling for tiny FP16 matrices (zero rounding loss, zero subnormals)
static constexpr float SCALE_M1_UP  = 256.0f;
static constexpr float SCALE_M1_DN  = 1.0f / 256.0f;
static constexpr float SCALE_WVO_UP = 64.0f;
static constexpr float SCALE_WVO_DN = 1.0f / 64.0f;
static constexpr float SCALE_MP_UP  = 64.0f;
static constexpr float SCALE_MP_DN  = 1.0f / 64.0f;

// ============================================================================
// Contiguous Weight Layout (exact total = 1,081,344 elements)
//   FP32: 4,325,376 bytes = 4.125 MB (exact RTX 3080 Ti persistL2!)
//   FP16: 2,162,688 bytes = 2.0625 MB
// ============================================================================
static constexpr size_t OFF_EMBED     = 0;                           // [384, 128]
static constexpr size_t OFF_S0_CURR   = OFF_EMBED   + 384 * 128;     // [384, 384]
static constexpr size_t OFF_S0_PREV   = OFF_S0_CURR + 384 * 384;     // [384, 384]
static constexpr size_t OFF_S1_CURR   = OFF_S0_PREV + 384 * 384;     // [384, 384]
static constexpr size_t OFF_S1_PREV   = OFF_S1_CURR + 384 * 384;     // [384, 384]
static constexpr size_t OFF_V0        = OFF_S1_PREV + 384 * 384;     // [384, 128]
static constexpr size_t OFF_V1        = OFF_V0      + 384 * 128;     // [384, 128]
static constexpr size_t OFF_W0_MLP1   = OFF_V1      + 384 * 128;     // [128, 128]
static constexpr size_t OFF_W0_MLP2   = OFF_W0_MLP1 + 128 * 128;     // [128, 128]
static constexpr size_t OFF_L1_M      = OFF_W0_MLP2 + 128 * 128;     // [512, 128]
static constexpr size_t OFF_L1_WVO    = OFF_L1_M    + 512 * 128;     // [256, 128]
static constexpr size_t OFF_W1_MLP1   = OFF_L1_WVO  + 256 * 128;     // [128, 128]
static constexpr size_t OFF_W1_MLP2   = OFF_W1_MLP1 + 128 * 128;     // [128, 128]
static constexpr size_t OFF_OUT_W     = OFF_W1_MLP2 + 128 * 128;     // [640, 128]
static constexpr size_t OFF_BIAS      = OFF_OUT_W   + 640 * 128;     // [128, 384]
static constexpr size_t OFF_POS       = OFF_BIAS    + 128 * 384;     // [3, 128, 128]
static constexpr size_t TOTAL_WEIGHTS = OFF_POS     + 3 * 128 * 128; // 1,081,344

template <typename T>
struct ModelWeights {
    const T* base;
    __device__ __forceinline__ const T* embed()       const { return base + OFF_EMBED; }
    __device__ __forceinline__ const T* S_curr(int h) const { return base + (h == 0 ? OFF_S0_CURR : OFF_S1_CURR); }
    __device__ __forceinline__ const T* S_prev(int h) const { return base + (h == 0 ? OFF_S0_PREV : OFF_S1_PREV); }
    __device__ __forceinline__ const T* V(int h)      const { return base + (h == 0 ? OFF_V0 : OFF_V1); }
    __device__ __forceinline__ const T* W0_mlp1()     const { return base + OFF_W0_MLP1; }
    __device__ __forceinline__ const T* W0_mlp2()     const { return base + OFF_W0_MLP2; }
    __device__ __forceinline__ const T* L1_M()        const { return base + OFF_L1_M; }
    __device__ __forceinline__ const T* L1_Wvo()      const { return base + OFF_L1_WVO; }
    __device__ __forceinline__ const T* W1_mlp1()     const { return base + OFF_W1_MLP1; }
    __device__ __forceinline__ const T* W1_mlp2()     const { return base + OFF_W1_MLP2; }
    __device__ __forceinline__ const T* OUT_W()       const { return base + OFF_OUT_W; }
    __device__ __forceinline__ const T* bias()        const { return base + OFF_BIAS; }
    __device__ __forceinline__ const T* pos(int i)    const { return base + OFF_POS + i * (128 * 128); }
};

// ============================================================================
// Device vector load / store & warp reduction primitives
// ============================================================================
struct alignas(16) Half8 {
    __half2 h2[4];
};

__device__ __forceinline__ Half8 load8_h2_global(const __half* ptr) {
    Half8 v;
    *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(ptr));
    return v;
}

__device__ __forceinline__ Half8 load8_h2_raw(const __half* ptr) {
    Half8 v;
    *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(ptr);
    return v;
}

__device__ __forceinline__ float dot8_h2(const Half8& a, const Half8& b) {
    __half2 p0 = __hmul2(a.h2[0], b.h2[0]);
    __half2 p1 = __hmul2(a.h2[1], b.h2[1]);
    p0 = __hfma2(a.h2[2], b.h2[2], p0);
    p1 = __hfma2(a.h2[3], b.h2[3], p1);
    float2 f0 = __half22float2(p0);
    float2 f1 = __half22float2(p1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ void half8_to_float8(const Half8& v, float out[8]) {
    float2 f0 = __half22float2(v.h2[0]);
    float2 f1 = __half22float2(v.h2[1]);
    float2 f2 = __half22float2(v.h2[2]);
    float2 f3 = __half22float2(v.h2[3]);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void load8_global(const __half* ptr, float out[8]) {
    Half8 v = load8_h2_global(ptr);
    half8_to_float8(v, out);
}

__device__ __forceinline__ void load8_global(const float* ptr, float out[8]) {
    float4 a = __ldg(reinterpret_cast<const float4*>(ptr));
    float4 b = __ldg(reinterpret_cast<const float4*>(ptr + 4));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__device__ __forceinline__ void load8_raw(const __half* ptr, float out[8]) {
    Half8 v = load8_h2_raw(ptr);
    half8_to_float8(v, out);
}

__device__ __forceinline__ void load8_raw(const float* ptr, float out[8]) {
    float4 a = *reinterpret_cast<const float4*>(ptr);
    float4 b = *reinterpret_cast<const float4*>(ptr + 4);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__device__ __forceinline__ void store8_half(__half* ptr, const float in[8]) {
    Half8 v;
    v.h2[0] = __float22half2_rn(make_float2(in[0], in[1]));
    v.h2[1] = __float22half2_rn(make_float2(in[2], in[3]));
    v.h2[2] = __float22half2_rn(make_float2(in[4], in[5]));
    v.h2[3] = __float22half2_rn(make_float2(in[6], in[7]));
    *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(&v);
}

__device__ __forceinline__ float load1_global(const __half* ptr) {
    return __half2float(__ldg(ptr));
}

__device__ __forceinline__ float load1_global(const float* ptr) {
    return __ldg(ptr);
}

__device__ __forceinline__ unsigned hw_mask() {
    return (threadIdx.x & 16) ? 0xffff0000U : 0x0000ffffU;
}

__device__ __forceinline__ float hw_reduce_sum(float v) {
    unsigned mask = hw_mask();
    v += __shfl_xor_sync(mask, v, 8, 16);
    v += __shfl_xor_sync(mask, v, 4, 16);
    v += __shfl_xor_sync(mask, v, 2, 16);
    v += __shfl_xor_sync(mask, v, 1, 16);
    return v;
}

__device__ __forceinline__ float hw_reduce_max(float v) {
    unsigned mask = hw_mask();
    v = fmaxf(v, __shfl_xor_sync(mask, v, 8, 16));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 4, 16));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2, 16));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1, 16));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ float dot8(const float a[8], const float b[8]) {
    float s = a[0] * b[0];
    s = fmaf(a[1], b[1], s);
    s = fmaf(a[2], b[2], s);
    s = fmaf(a[3], b[3], s);
    s = fmaf(a[4], b[4], s);
    s = fmaf(a[5], b[5], s);
    s = fmaf(a[6], b[6], s);
    s = fmaf(a[7], b[7], s);
    return s;
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float rng_uniform01(uint64_t& state) {
    uint64_t r = splitmix64(state);
    return static_cast<float>(r >> 40) * (1.0f / 16777216.0f);
}
