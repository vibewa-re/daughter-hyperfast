#pragma once

#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#ifdef _MSC_VER
  #include <malloc.h>
  #define FORCE_INLINE __forceinline
  #define RESTRICT __restrict
#else
  #define FORCE_INLINE __attribute__((always_inline)) inline
  #define RESTRICT __restrict__
#endif

// ============================================================================
// Model constants (Daughter EIM1)
// ============================================================================
static constexpr int CPU_VOCAB       = 384;
static constexpr int CPU_D           = 128;
static constexpr int CPU_HALF_D      = 64;
static constexpr int CPU_PERIOD      = 128;
static constexpr int CPU_HALF_PERIOD = 64;

// Power-of-2 prescaling for tiny FP16 matrices (zero rounding loss, zero subnormals)
static constexpr float CPU_SCALE_M1_UP  = 256.0f;
static constexpr float CPU_SCALE_M1_DN  = 1.0f / 256.0f;
static constexpr float CPU_SCALE_WVO_UP = 64.0f;
static constexpr float CPU_SCALE_WVO_DN = 1.0f / 64.0f;
static constexpr float CPU_SCALE_MP_UP  = 64.0f;
static constexpr float CPU_SCALE_MP_DN  = 1.0f / 64.0f;

// 64-byte cache-line aligned allocation
inline void* aligned_alloc_64(size_t bytes) {
    size_t sz = (bytes + 63) & ~size_t(63);
#ifdef _MSC_VER
    return _aligned_malloc(sz, 64);
#else
    return std::aligned_alloc(64, sz);
#endif
}

inline void aligned_free_64(void* ptr) {
    if (!ptr) return;
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Scalar F16C conversions for host packing
static FORCE_INLINE uint16_t float_to_f16(float x) {
    __m128 v = _mm_set_ss(x);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
}

static FORCE_INLINE float f16_to_float(uint16_t h) {
    __m128i hv = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(hv));
}

// ============================================================================
// SplitMix64 RNG (matches GPU engine)
// ============================================================================
static FORCE_INLINE uint64_t cpu_splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static FORCE_INLINE float cpu_rng_uniform01(uint64_t& state) {
    uint64_t r = cpu_splitmix64(state);
    return static_cast<float>(r >> 40) * (1.0f / 16777216.0f);
}

// ============================================================================
// Fast Full-Precision AVX2 + FMA3 Vector Math (~2e-7 relative error)
// ============================================================================
static FORCE_INLINE float avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

static FORCE_INLINE float avx2_hmax_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(m);
    m = _mm_max_ps(m, sh);
    sh = _mm_movehl_ps(sh, m);
    m = _mm_max_ss(m, sh);
    return _mm_cvtss_f32(m);
}

// 4-way simultaneous horizontal sum: returns [hsum(v0), hsum(v1), hsum(v2), hsum(v3)]
static FORCE_INLINE __m128 avx2_hsum4_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 t0 = _mm256_hadd_ps(v0, v1); // [0+1, 2+3, 0+1, 2+3 | 4+5, 6+7, 4+5, 6+7]
    __m256 t1 = _mm256_hadd_ps(v2, v3);
    __m256 t2 = _mm256_hadd_ps(t0, t1); // [v0_lo, v1_lo, v2_lo, v3_lo | v0_hi, v1_hi, v2_hi, v3_hi]
    return _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
}

// Vectorized exp(x): Cody-Waite range reduction + degree-6 polynomial (< 2e-7 rel error!)
static FORCE_INLINE __m256 avx2_exp_ps(__m256 x) {
    const __m256 max_x   = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x   = _mm256_set1_ps(-87.3365447505531f);
    const __m256 log2e   = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo  = _mm256_set1_ps(1.428606765330187045e-6f);

    x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r         = _mm256_fnmadd_ps(fx, ln2_lo, r);

    // Horner degree-6 polynomial for exp(r) on [-ln2/2, ln2/2]
    __m256 p = _mm256_set1_ps(1.388888888888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333333333333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166666666666666e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666666666666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i n  = _mm256_cvtps_epi32(fx);
    __m256i e  = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// Vectorized log(x) for x > 0: IEEE exponent/mantissa split + Cephes minimax (< 3e-7 abs error!)
static FORCE_INLINE __m256 avx2_log_ps(__m256 x) {
    const __m256 min_norm = _mm256_set1_ps(1.17549435e-38f);
    x = _mm256_max_ps(x, min_norm);

    __m256i xi  = _mm256_castps_si256(x);
    __m256i emm = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127));
    __m256  e   = _mm256_cvtepi32_ps(emm);
    __m256  m   = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007FFFFF)),
                                                      _mm256_set1_epi32(0x3F800000)));
    // Keep m in [sqrt(0.5), sqrt(2)]
    const __m256 sq2  = _mm256_set1_ps(1.4142135623730951f);
    __m256 gt   = _mm256_cmp_ps(m, sq2, _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), gt);
    e = _mm256_add_ps(e, _mm256_and_ps(gt, _mm256_set1_ps(1.0f)));

    // log(m) = 2 * (y + y^3/3 + y^5/5 + y^7/7 + y^9/9), y = (m - 1) / (m + 1)
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 y   = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    __m256 y2  = _mm256_mul_ps(y, y);
    __m256 p   = _mm256_set1_ps(2.0f / 9.0f);
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 7.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 5.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f / 3.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(2.0f));
    __m256 ln_m = _mm256_mul_ps(p, y);

    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    return _mm256_fmadd_ps(e, ln2_hi, _mm256_fmadd_ps(e, ln2_lo, ln_m));
}

// ============================================================================
// AVX2 RMSNorm: x[128] -> h[128] (+ optional FP32 or FP16 KV row store)
// ============================================================================
static FORCE_INLINE void avx2_rms_norm_128(
    const float* RESTRICT x,
    float* RESTRICT h,
    float* RESTRICT kv_f32,
    uint16_t* RESTRICT kv_f16
) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int k = 0; k < 128; k += 32) {
        __m256 v0 = _mm256_load_ps(x + k +  0);
        __m256 v1 = _mm256_load_ps(x + k +  8);
        __m256 v2 = _mm256_load_ps(x + k + 16);
        __m256 v3 = _mm256_load_ps(x + k + 24);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    float sq = avx2_hsum_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    __m256 inv = _mm256_set1_ps(1.0f / std::sqrt(sq * (1.0f / 128.0f) + 1e-6f));

    for (int k = 0; k < 128; k += 16) {
        __m256 o0 = _mm256_mul_ps(_mm256_load_ps(x + k + 0), inv);
        __m256 o1 = _mm256_mul_ps(_mm256_load_ps(x + k + 8), inv);
        _mm256_store_ps(h + k + 0, o0);
        _mm256_store_ps(h + k + 8, o1);
        if (kv_f32) {
            _mm256_store_ps(kv_f32 + k + 0, o0);
            _mm256_store_ps(kv_f32 + k + 8, o1);
        }
        if (kv_f16) {
            _mm_store_si128(reinterpret_cast<__m128i*>(kv_f16 + k + 0), _mm256_cvtps_ph(o0, _MM_FROUND_TO_NEAREST_INT));
            _mm_store_si128(reinterpret_cast<__m128i*>(kv_f16 + k + 8), _mm256_cvtps_ph(o1, _MM_FROUND_TO_NEAREST_INT));
        }
    }
}

// ============================================================================
// AVX2 Softmax over a[0..n-1] in-place (1 <= n <= 128)
// ============================================================================
static FORCE_INLINE void avx2_softmax_inplace(float* RESTRICT a, int n) {
    float mx = -1e30f;
    int i = 0;
    if (n >= 8) {
        __m256 vm = _mm256_set1_ps(-1e30f);
        for (; i + 8 <= n; i += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(a + i));
        mx = avx2_hmax_ps(vm);
    }
    for (; i < n; ++i) if (a[i] > mx) mx = a[i];

    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = avx2_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(a + i), vmx));
        _mm256_storeu_ps(a + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sum = avx2_hsum_ps(vsum);
    for (; i < n; ++i) {
        float e = std::exp(a[i] - mx);
        a[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vinv));
    }
    for (; i < n; ++i) a[i] *= inv;
}

// ============================================================================
// 4-Row Unrolled, 8-FMA-Chain GEMV (K = 128, N % 4 == 0)
//   Saturates Zen 3's 2x256-bit FMA + 2x256-bit Load pipelines (14/16 YMM regs)
// ============================================================================
template <bool ADD_TO_Y, bool DO_RELU, bool HAS_BIAS>
static FORCE_INLINE void gemv_f32_k128(
    const float* RESTRICT W,
    const float* RESTRICT x,
    float* RESTRICT y,
    int N,
    float scale,
    const float* RESTRICT bias
) {
    const __m128 vscale = _mm_set1_ps(scale);
    const __m128 vzero  = _mm_setzero_ps();
    for (int r = 0; r < N; r += 4) {
        const float* w0 = W + (r + 0) * 128;
        const float* w1 = W + (r + 1) * 128;
        const float* w2 = W + (r + 2) * 128;
        const float* w3 = W + (r + 3) * 128;

        __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

        for (int k = 0; k < 128; k += 16) {
            __m256 x0 = _mm256_load_ps(x + k + 0);
            __m256 x1 = _mm256_load_ps(x + k + 8);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k + 0), x0, a0);
            b0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k + 8), x1, b0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k + 0), x0, a1);
            b1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k + 8), x1, b1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(w2 + k + 0), x0, a2);
            b2 = _mm256_fmadd_ps(_mm256_load_ps(w2 + k + 8), x1, b2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(w3 + k + 0), x0, a3);
            b3 = _mm256_fmadd_ps(_mm256_load_ps(w3 + k + 8), x1, b3);
        }
        __m128 res = avx2_hsum4_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
                                   _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3));
        if (scale != 1.0f) res = _mm_mul_ps(res, vscale);
        if constexpr (HAS_BIAS) res = _mm_add_ps(res, _mm_loadu_ps(bias + r));
        if constexpr (DO_RELU)  res = _mm_max_ps(res, vzero);
        if constexpr (ADD_TO_Y) res = _mm_add_ps(res, _mm_loadu_ps(y + r));
        _mm_storeu_ps(y + r, res);
    }
}

template <bool ADD_TO_Y, bool DO_RELU, bool HAS_BIAS>
static FORCE_INLINE void gemv_f16_k128(
    const uint16_t* RESTRICT W,
    const float* RESTRICT x,
    float* RESTRICT y,
    int N,
    float scale,
    const float* RESTRICT bias
) {
    const __m128 vscale = _mm_set1_ps(scale);
    const __m128 vzero  = _mm_setzero_ps();
    for (int r = 0; r < N; r += 4) {
        const uint16_t* w0 = W + (r + 0) * 128;
        const uint16_t* w1 = W + (r + 1) * 128;
        const uint16_t* w2 = W + (r + 2) * 128;
        const uint16_t* w3 = W + (r + 3) * 128;

        __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

        for (int k = 0; k < 128; k += 16) {
            __m256 x0 = _mm256_load_ps(x + k + 0);
            __m256 x1 = _mm256_load_ps(x + k + 8);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w0 + k + 0))), x0, a0);
            b0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w0 + k + 8))), x1, b0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w1 + k + 0))), x0, a1);
            b1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w1 + k + 8))), x1, b1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w2 + k + 0))), x0, a2);
            b2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w2 + k + 8))), x1, b2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w3 + k + 0))), x0, a3);
            b3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(w3 + k + 8))), x1, b3);
        }
        __m128 res = avx2_hsum4_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
                                   _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3));
        if (scale != 1.0f) res = _mm_mul_ps(res, vscale);
        if constexpr (HAS_BIAS) res = _mm_add_ps(res, _mm_loadu_ps(bias + r));
        if constexpr (DO_RELU)  res = _mm_max_ps(res, vzero);
        if constexpr (ADD_TO_Y) res = _mm_add_ps(res, _mm_loadu_ps(y + r));
        _mm_storeu_ps(y + r, res);
    }
}

// Fused Wvo residual add: x[0..N-1] += scale * (Wvo0 @ ctx0 + Wvo1 @ ctx1)
template <typename W_T>
static FORCE_INLINE void gemv_wvo_add_k128(
    const W_T* RESTRICT Wvo0,
    const W_T* RESTRICT Wvo1,
    const float* RESTRICT ctx0,
    const float* RESTRICT ctx1,
    float* RESTRICT x,
    float scale,
    int N = 128
) {
    const __m128 vscale = _mm_set1_ps(scale);
    for (int r = 0; r < N; r += 4) {
        const W_T* a0p = Wvo0 + (r + 0) * 128, *a1p = Wvo0 + (r + 1) * 128;
        const W_T* a2p = Wvo0 + (r + 2) * 128, *a3p = Wvo0 + (r + 3) * 128;
        const W_T* b0p = Wvo1 + (r + 0) * 128, *b1p = Wvo1 + (r + 1) * 128;
        const W_T* b2p = Wvo1 + (r + 2) * 128, *b3p = Wvo1 + (r + 3) * 128;

        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
        __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();

        for (int k = 0; k < 128; k += 8) {
            __m256 c0 = _mm256_load_ps(ctx0 + k);
            __m256 c1 = _mm256_load_ps(ctx1 + k);
            if constexpr (sizeof(W_T) == 4) {
                s0 = _mm256_fmadd_ps(_mm256_load_ps(a0p + k), c0, s0);
                t0 = _mm256_fmadd_ps(_mm256_load_ps(b0p + k), c1, t0);
                s1 = _mm256_fmadd_ps(_mm256_load_ps(a1p + k), c0, s1);
                t1 = _mm256_fmadd_ps(_mm256_load_ps(b1p + k), c1, t1);
                s2 = _mm256_fmadd_ps(_mm256_load_ps(a2p + k), c0, s2);
                t2 = _mm256_fmadd_ps(_mm256_load_ps(b2p + k), c1, t2);
                s3 = _mm256_fmadd_ps(_mm256_load_ps(a3p + k), c0, s3);
                t3 = _mm256_fmadd_ps(_mm256_load_ps(b3p + k), c1, t3);
            } else {
                s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(a0p + k))), c0, s0);
                t0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(b0p + k))), c1, t0);
                s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(a1p + k))), c0, s1);
                t1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(b1p + k))), c1, t1);
                s2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(a2p + k))), c0, s2);
                t2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(b2p + k))), c1, t2);
                s3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(a3p + k))), c0, s3);
                t3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(b3p + k))), c1, t3);
            }
        }
        __m128 res = avx2_hsum4_ps(_mm256_add_ps(s0, t0), _mm256_add_ps(s1, t1),
                                   _mm256_add_ps(s2, t2), _mm256_add_ps(s3, t3));
        if (scale != 1.0f) res = _mm_mul_ps(res, vscale);
        _mm_storeu_ps(x + r, _mm_add_ps(res, _mm_loadu_ps(x + r)));
    }
}

// ============================================================================
// Panel-Packed 6x16 Register-Blocked AVX2+FMA3 GEMM Micro-Kernel!
//   W_pack layout: [N / 16][K = 128][16] (16 output cols contiguous per k!)
//   12 YMM accumulators + 2 W + 2 A broadcasts = 16/16 YMM registers -> 0 spills!
//   192 FLOPs per k-step -> hits Zen 3 FMA3 compute roof!
// ============================================================================
template <typename T>
inline void pack_weight_n16(const T* src_NxK, T* dst_pack, int N, int K) {
    for (int np = 0; np < N / 16; ++np) {
        int n0 = np * 16;
        T* panel = dst_pack + static_cast<size_t>(np) * K * 16;
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < 16; ++j) {
                panel[k * 16 + j] = src_NxK[static_cast<size_t>(n0 + j) * K + k];
            }
        }
    }
}

template <typename W_T, int M_BLK, bool ADD_TO_C, bool DO_RELU, bool HAS_BIAS>
static FORCE_INLINE void gemm_mblk_x16_k128(
    const float* RESTRICT A, int ldA,
    const W_T* RESTRICT W_panel,
    float* RESTRICT C, int ldC,
    float scale,
    const float* RESTRICT bias16
) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    const float* a0 = A + 0 * ldA;
    const float* a1 = (M_BLK > 1) ? (A + 1 * ldA) : a0;
    const float* a2 = (M_BLK > 2) ? (A + 2 * ldA) : a0;
    const float* a3 = (M_BLK > 3) ? (A + 3 * ldA) : a0;
    const float* a4 = (M_BLK > 4) ? (A + 4 * ldA) : a0;
    const float* a5 = (M_BLK > 5) ? (A + 5 * ldA) : a0;

    for (int k = 0; k < 128; ++k) {
        __m256 w0, w1;
        if constexpr (sizeof(W_T) == 4) {
            w0 = _mm256_load_ps(W_panel + k * 16 + 0);
            w1 = _mm256_load_ps(W_panel + k * 16 + 8);
        } else {
            w0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(W_panel + k * 16 + 0)));
            w1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(W_panel + k * 16 + 8)));
        }
        __m256 av = _mm256_broadcast_ss(a0 + k);
        c00 = _mm256_fmadd_ps(av, w0, c00); c01 = _mm256_fmadd_ps(av, w1, c01);
        if constexpr (M_BLK > 1) { av = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(av, w0, c10); c11 = _mm256_fmadd_ps(av, w1, c11); }
        if constexpr (M_BLK > 2) { av = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(av, w0, c20); c21 = _mm256_fmadd_ps(av, w1, c21); }
        if constexpr (M_BLK > 3) { av = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(av, w0, c30); c31 = _mm256_fmadd_ps(av, w1, c31); }
        if constexpr (M_BLK > 4) { av = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(av, w0, c40); c41 = _mm256_fmadd_ps(av, w1, c41); }
        if constexpr (M_BLK > 5) { av = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(av, w0, c50); c51 = _mm256_fmadd_ps(av, w1, c51); }
    }

    const __m256 vsc = _mm256_set1_ps(scale);
    const __m256 vz  = _mm256_setzero_ps();
    __m256 b0 = vz, b1 = vz;
    if constexpr (HAS_BIAS) {
        b0 = _mm256_loadu_ps(bias16 + 0);
        b1 = _mm256_loadu_ps(bias16 + 8);
    }
    auto epilogue = [&](int row, __m256 v0, __m256 v1) {
        if (scale != 1.0f) { v0 = _mm256_mul_ps(v0, vsc); v1 = _mm256_mul_ps(v1, vsc); }
        if constexpr (HAS_BIAS) { v0 = _mm256_add_ps(v0, b0); v1 = _mm256_add_ps(v1, b1); }
        if constexpr (DO_RELU)  { v0 = _mm256_max_ps(v0, vz); v1 = _mm256_max_ps(v1, vz); }
        float* dst = C + row * ldC;
        if constexpr (ADD_TO_C) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(dst + 0));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(dst + 8));
        }
        _mm256_storeu_ps(dst + 0, v0);
        _mm256_storeu_ps(dst + 8, v1);
    };
    epilogue(0, c00, c01);
    if constexpr (M_BLK > 1) epilogue(1, c10, c11);
    if constexpr (M_BLK > 2) epilogue(2, c20, c21);
    if constexpr (M_BLK > 3) epilogue(3, c30, c31);
    if constexpr (M_BLK > 4) epilogue(4, c40, c41);
    if constexpr (M_BLK > 5) epilogue(5, c50, c51);
}

// Hand-written zero-spill x86-64 AVX2+FMA3+F16C 6x16 K=128 GEMM assembly kernels
// (src/avx2_gemm_win64.asm on Windows MSVC ml64, src/avx2_gemm_sysv.S on Linux GAS)
struct DaughterGemmParams {
    const float* A;          // +0
    int64_t      ldA_bytes;  // +8
    const void*  W_pack;     // +16
    float*       C;          // +24
    int64_t      ldC_bytes;  // +32
    int64_t      m6_blocks;  // +40 (M / 6, >= 1)
    int64_t      n_panels;   // +48 (N / 16, >= 1)
    const float* bias;       // +56
    float        scale;      // +64
    int32_t      flags;      // +68 (1=ADD_TO_C, 2=RELU, 4=BIAS, 8=SCALE)
};
static_assert(offsetof(DaughterGemmParams, flags) == 68, "DaughterGemmParams ABI layout mismatch!");

#ifdef DAUGHTER_HAS_ASM_GEMM
extern "C" {
void daughter_gemm_m6_k128_f32_asm(const DaughterGemmParams* p);
void daughter_gemm_m6_k128_f16_asm(const DaughterGemmParams* p);
}
#endif

// General batched GEMM: C[M, N] = scale * A[M, 128] @ W[N, 128]^T (+ bias / ReLU / add)
// Uses zero-spill raw x86-64 ASM for all full 6-row blocks (M / 6), and C++ AVX2 for tail (M % 6).
template <typename W_T, bool ADD_TO_C, bool DO_RELU, bool HAS_BIAS>
static FORCE_INLINE void gemm_mxn_k128(
    const float* RESTRICT A, int ldA,
    const W_T* RESTRICT W_pack,
    float* RESTRICT C, int ldC,
    int M, int N,
    float scale,
    const float* RESTRICT bias_row
) {
    const int n_panels = N / 16;
    const int m6 = M / 6;
    int m_done = 0;

#ifdef DAUGHTER_HAS_ASM_GEMM
    if (m6 > 0) {
        int32_t flags = (ADD_TO_C ? 1 : 0) | (DO_RELU ? 2 : 0) | (HAS_BIAS ? 4 : 0) | ((scale != 1.0f) ? 8 : 0);
        DaughterGemmParams p;
        p.A         = A;
        p.ldA_bytes = static_cast<int64_t>(ldA) * sizeof(float);
        p.W_pack    = W_pack;
        p.C         = C;
        p.ldC_bytes = static_cast<int64_t>(ldC) * sizeof(float);
        p.m6_blocks = m6;
        p.n_panels  = n_panels;
        p.bias      = HAS_BIAS ? bias_row : nullptr;
        p.scale     = scale;
        p.flags     = flags;
        if constexpr (sizeof(W_T) == 4) daughter_gemm_m6_k128_f32_asm(&p);
        else                            daughter_gemm_m6_k128_f16_asm(&p);
        m_done = m6 * 6;
    }
#endif

    const int rem = M - m_done;
    if (rem > 0) {
        for (int np = 0; np < n_panels; ++np) {
            const W_T* wp = W_pack + static_cast<size_t>(np) * (128 * 16);
            const float* b = HAS_BIAS ? (bias_row + np * 16) : nullptr;
            int m = m_done;
#ifndef DAUGHTER_HAS_ASM_GEMM
            for (; m + 6 <= M; m += 6) {
                gemm_mblk_x16_k128<W_T, 6, ADD_TO_C, DO_RELU, HAS_BIAS>(
                    A + m * ldA, ldA, wp, C + m * ldC + np * 16, ldC, scale, b);
            }
#endif
            int r = M - m;
            if (r > 0) {
                const float* am = A + m * ldA;
                float* cd = C + m * ldC + np * 16;
                if      (r == 5) gemm_mblk_x16_k128<W_T, 5, ADD_TO_C, DO_RELU, HAS_BIAS>(am, ldA, wp, cd, ldC, scale, b);
                else if (r == 4) gemm_mblk_x16_k128<W_T, 4, ADD_TO_C, DO_RELU, HAS_BIAS>(am, ldA, wp, cd, ldC, scale, b);
                else if (r == 3) gemm_mblk_x16_k128<W_T, 3, ADD_TO_C, DO_RELU, HAS_BIAS>(am, ldA, wp, cd, ldC, scale, b);
                else if (r == 2) gemm_mblk_x16_k128<W_T, 2, ADD_TO_C, DO_RELU, HAS_BIAS>(am, ldA, wp, cd, ldC, scale, b);
                else             gemm_mblk_x16_k128<W_T, 1, ADD_TO_C, DO_RELU, HAS_BIAS>(am, ldA, wp, cd, ldC, scale, b);
            }
        }
    }
}

// ============================================================================
// Register-Resident AVX2 Attention Helpers
// ============================================================================
// L0 V-sum: x[128] = embed[tok_t] + sum_{j=0..t} (a0[j]*V0[tok_j] + a1[j]*V1[tok_j])
// Keeps 8 YMM accumulators in registers (2 passes of 64 dims -> 0 L1 write traffic inside loop!)
template <typename W_T>
static FORCE_INLINE void avx2_l0_vsum(
    const W_T* RESTRICT embed_row,
    const W_T* RESTRICT V0,
    const W_T* RESTRICT V1,
    const int* RESTRICT window,
    const float* RESTRICT a0,
    const float* RESTRICT a1,
    int t,
    float* RESTRICT x
) {
    for (int d0 = 0; d0 < 128; d0 += 64) {
        __m256 acc[8];
        for (int i = 0; i < 8; ++i) {
            if constexpr (sizeof(W_T) == 4) acc[i] = _mm256_load_ps(embed_row + d0 + i * 8);
            else acc[i] = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(embed_row + d0 + i * 8)));
        }
        for (int j = 0; j <= t; ++j) {
            int tj = window[j];
            __m256 w0 = _mm256_set1_ps(a0[j]);
            __m256 w1 = _mm256_set1_ps(a1[j]);
            const W_T* v0p = V0 + tj * 128 + d0;
            const W_T* v1p = V1 + tj * 128 + d0;
            for (int i = 0; i < 8; ++i) {
                if constexpr (sizeof(W_T) == 4) {
                    acc[i] = _mm256_fmadd_ps(w0, _mm256_load_ps(v0p + i * 8), acc[i]);
                    acc[i] = _mm256_fmadd_ps(w1, _mm256_load_ps(v1p + i * 8), acc[i]);
                } else {
                    acc[i] = _mm256_fmadd_ps(w0, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(v0p + i * 8))), acc[i]);
                    acc[i] = _mm256_fmadd_ps(w1, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(v1p + i * 8))), acc[i]);
                }
            }
        }
        for (int i = 0; i < 8; ++i) _mm256_store_ps(x + d0 + i * 8, acc[i]);
    }
}

// L0 V-sum from pre-gathered contiguous FP32 V0_seq[0..t], V1_seq[0..t] (for prefill & forward!)
template <typename W_T>
static FORCE_INLINE void avx2_l0_vsum_pregathered(
    const W_T* RESTRICT embed_row,
    const float* RESTRICT V0_seq,
    const float* RESTRICT V1_seq,
    const float* RESTRICT a0,
    const float* RESTRICT a1,
    int t,
    float* RESTRICT x
) {
    for (int d0 = 0; d0 < 128; d0 += 64) {
        __m256 acc[8];
        for (int i = 0; i < 8; ++i) {
            if constexpr (sizeof(W_T) == 4) acc[i] = _mm256_load_ps(embed_row + d0 + i * 8);
            else acc[i] = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(embed_row + d0 + i * 8)));
        }
        for (int j = 0; j <= t; ++j) {
            __m256 w0 = _mm256_set1_ps(a0[j]);
            __m256 w1 = _mm256_set1_ps(a1[j]);
            const float* v0p = V0_seq + j * 128 + d0;
            const float* v1p = V1_seq + j * 128 + d0;
            for (int i = 0; i < 8; ++i) {
                acc[i] = _mm256_fmadd_ps(w0, _mm256_load_ps(v0p + i * 8), acc[i]);
                acc[i] = _mm256_fmadd_ps(w1, _mm256_load_ps(v1p + i * 8), acc[i]);
            }
        }
        for (int i = 0; i < 8; ++i) _mm256_store_ps(x + d0 + i * 8, acc[i]);
    }
}

// Single-head L0 V-sum (for parallel 2-head B=1): out[128] = (add_embed ? embed : 0) + sum a[j]*V[window[j]]
template <typename W_T, bool ADD_EMBED>
static FORCE_INLINE void avx2_l0_vsum_1head(
    const W_T* RESTRICT embed_row,
    const W_T* RESTRICT V,
    const int* RESTRICT window,
    const float* RESTRICT a,
    int t,
    float* RESTRICT out
) {
    for (int d0 = 0; d0 < 128; d0 += 64) {
        __m256 acc[8];
        for (int i = 0; i < 8; ++i) {
            if constexpr (ADD_EMBED) {
                if constexpr (sizeof(W_T) == 4) acc[i] = _mm256_load_ps(embed_row + d0 + i * 8);
                else acc[i] = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(embed_row + d0 + i * 8)));
            } else {
                acc[i] = _mm256_setzero_ps();
            }
        }
        for (int j = 0; j <= t; ++j) {
            __m256 w = _mm256_set1_ps(a[j]);
            const W_T* vp = V + window[j] * 128 + d0;
            for (int i = 0; i < 8; ++i) {
                if constexpr (sizeof(W_T) == 4) {
                    acc[i] = _mm256_fmadd_ps(w, _mm256_load_ps(vp + i * 8), acc[i]);
                } else {
                    acc[i] = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(vp + i * 8))), acc[i]);
                }
            }
        }
        for (int i = 0; i < 8; ++i) _mm256_store_ps(out + d0 + i * 8, acc[i]);
    }
}

// Single-head L1 ctx sum (for parallel 2-head B=1): ctx[128] = sum_{j=0..t} a[j] * H1[j]
template <typename KV_T>
static FORCE_INLINE void avx2_l1_ctx_1head(
    const KV_T* RESTRICT H1,
    const float* RESTRICT a,
    int t,
    float* RESTRICT ctx
) {
    for (int d0 = 0; d0 < 128; d0 += 64) {
        __m256 acc[8];
        for (int i = 0; i < 8; ++i) acc[i] = _mm256_setzero_ps();
        for (int j = 0; j <= t; ++j) {
            __m256 w = _mm256_set1_ps(a[j]);
            const KV_T* hj = H1 + j * 128 + d0;
            for (int i = 0; i < 8; ++i) {
                if constexpr (sizeof(KV_T) == 4) {
                    acc[i] = _mm256_fmadd_ps(w, _mm256_load_ps(hj + i * 8), acc[i]);
                } else {
                    acc[i] = _mm256_fmadd_ps(w, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + i * 8))), acc[i]);
                }
            }
        }
        for (int i = 0; i < 8; ++i) _mm256_store_ps(ctx + d0 + i * 8, acc[i]);
    }
}

// L1 4-Query Fused Dots over H1[0..t]: reads each H1[j] ONCE for ALL 4 queries (q0p, q0c, q1p, q1c)!
// Produces scores sc0[0..t], sc1[0..t] directly (including shifted prev_p + pos0/pos1)!
template <typename KV_T>
static FORCE_INLINE void avx2_l1_4query_dots(
    const KV_T* RESTRICT H1,
    const float* RESTRICT q0p,
    const float* RESTRICT q0c,
    const float* RESTRICT q1p,
    const float* RESTRICT q1c,
    const float* RESTRICT pos0_row,
    const float* RESTRICT pos1_row,
    int t,
    float* RESTRICT sc0,
    float* RESTRICT sc1
) {
    float prev_p0 = 0.0f, prev_p1 = 0.0f;
    for (int j = 0; j <= t; ++j) {
        const KV_T* hj = H1 + j * 128;
        __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

        for (int k = 0; k < 128; k += 16) {
            __m256 h0, h1;
            if constexpr (sizeof(KV_T) == 4) {
                h0 = _mm256_load_ps(hj + k + 0);
                h1 = _mm256_load_ps(hj + k + 8);
            } else {
                h0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + k + 0)));
                h1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + k + 8)));
            }
            a0 = _mm256_fmadd_ps(_mm256_load_ps(q0p + k + 0), h0, a0);
            b0 = _mm256_fmadd_ps(_mm256_load_ps(q0p + k + 8), h1, b0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(q0c + k + 0), h0, a1);
            b1 = _mm256_fmadd_ps(_mm256_load_ps(q0c + k + 8), h1, b1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(q1p + k + 0), h0, a2);
            b2 = _mm256_fmadd_ps(_mm256_load_ps(q1p + k + 8), h1, b2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(q1c + k + 0), h0, a3);
            b3 = _mm256_fmadd_ps(_mm256_load_ps(q1c + k + 8), h1, b3);
        }
        alignas(16) float d[4];
        _mm_store_ps(d, avx2_hsum4_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
                                      _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3)));
        sc0[j] = d[1] + prev_p0 + pos0_row[j];
        sc1[j] = d[3] + prev_p1 + pos1_row[j];
        prev_p0 = d[0];
        prev_p1 = d[2];
    }
}

// Fused L1 ctx0 + ctx1 weighted sum: reads H1[j] ONCE for BOTH heads!
template <typename KV_T>
static FORCE_INLINE void avx2_l1_ctx_dual(
    const KV_T* RESTRICT H1,
    const float* RESTRICT a0,
    const float* RESTRICT a1,
    int t,
    float* RESTRICT ctx0,
    float* RESTRICT ctx1
) {
    // 4 passes of 32 dims -> 4 YMM acc for ctx0 + 4 YMM acc for ctx1 = 8 YMM accumulators in regs!
    for (int d0 = 0; d0 < 128; d0 += 32) {
        __m256 c0_0 = _mm256_setzero_ps(), c0_1 = _mm256_setzero_ps(), c0_2 = _mm256_setzero_ps(), c0_3 = _mm256_setzero_ps();
        __m256 c1_0 = _mm256_setzero_ps(), c1_1 = _mm256_setzero_ps(), c1_2 = _mm256_setzero_ps(), c1_3 = _mm256_setzero_ps();
        for (int j = 0; j <= t; ++j) {
            __m256 w0 = _mm256_set1_ps(a0[j]);
            __m256 w1 = _mm256_set1_ps(a1[j]);
            const KV_T* hj = H1 + j * 128 + d0;
            __m256 h0, h1, h2, h3;
            if constexpr (sizeof(KV_T) == 4) {
                h0 = _mm256_load_ps(hj +  0); h1 = _mm256_load_ps(hj +  8);
                h2 = _mm256_load_ps(hj + 16); h3 = _mm256_load_ps(hj + 24);
            } else {
                h0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj +  0)));
                h1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj +  8)));
                h2 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + 16)));
                h3 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + 24)));
            }
            c0_0 = _mm256_fmadd_ps(w0, h0, c0_0); c1_0 = _mm256_fmadd_ps(w1, h0, c1_0);
            c0_1 = _mm256_fmadd_ps(w0, h1, c0_1); c1_1 = _mm256_fmadd_ps(w1, h1, c1_1);
            c0_2 = _mm256_fmadd_ps(w0, h2, c0_2); c1_2 = _mm256_fmadd_ps(w1, h2, c1_2);
            c0_3 = _mm256_fmadd_ps(w0, h3, c0_3); c1_3 = _mm256_fmadd_ps(w1, h3, c1_3);
        }
        _mm256_store_ps(ctx0 + d0 +  0, c0_0); _mm256_store_ps(ctx0 + d0 +  8, c0_1);
        _mm256_store_ps(ctx0 + d0 + 16, c0_2); _mm256_store_ps(ctx0 + d0 + 24, c0_3);
        _mm256_store_ps(ctx1 + d0 +  0, c1_0); _mm256_store_ps(ctx1 + d0 +  8, c1_1);
        _mm256_store_ps(ctx1 + d0 + 16, c1_2); _mm256_store_ps(ctx1 + d0 + 24, c1_3);
    }
}

// Pointer 2-token x 2-query fused dots over H2[0..t]: 8 FMA chains!
template <typename KV_T>
static FORCE_INLINE void avx2_ptr_dots(
    const KV_T* RESTRICT H2,
    const float* RESTRICT qp,
    const float* RESTRICT qc,
    const float* RESTRICT pos2_row,
    int t,
    float* RESTRICT ptr_s
) {
    float prev_p = 0.0f;
    int j = 0;
    for (; j + 1 <= t; j += 2) {
        const KV_T* ha = H2 + (j + 0) * 128;
        const KV_T* hb = H2 + (j + 1) * 128;
        __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

        for (int k = 0; k < 128; k += 16) {
            __m256 qp0 = _mm256_load_ps(qp + k + 0), qp1 = _mm256_load_ps(qp + k + 8);
            __m256 qc0 = _mm256_load_ps(qc + k + 0), qc1 = _mm256_load_ps(qc + k + 8);
            __m256 ha0, ha1, hb0, hb1;
            if constexpr (sizeof(KV_T) == 4) {
                ha0 = _mm256_load_ps(ha + k + 0); ha1 = _mm256_load_ps(ha + k + 8);
                hb0 = _mm256_load_ps(hb + k + 0); hb1 = _mm256_load_ps(hb + k + 8);
            } else {
                ha0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(ha + k + 0)));
                ha1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(ha + k + 8)));
                hb0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hb + k + 0)));
                hb1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hb + k + 8)));
            }
            a0 = _mm256_fmadd_ps(qp0, ha0, a0); b0 = _mm256_fmadd_ps(qp1, ha1, b0);
            a1 = _mm256_fmadd_ps(qc0, ha0, a1); b1 = _mm256_fmadd_ps(qc1, ha1, b1);
            a2 = _mm256_fmadd_ps(qp0, hb0, a2); b2 = _mm256_fmadd_ps(qp1, hb1, b2);
            a3 = _mm256_fmadd_ps(qc0, hb0, a3); b3 = _mm256_fmadd_ps(qc1, hb1, b3);
        }
        alignas(16) float d[4];
        _mm_store_ps(d, avx2_hsum4_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
                                      _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3)));
        ptr_s[j + 0] = d[1] + prev_p + pos2_row[j + 0];
        ptr_s[j + 1] = d[3] + d[0]   + pos2_row[j + 1];
        prev_p = d[2];
    }
    if (j <= t) {
        const KV_T* hj = H2 + j * 128;
        __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 16) {
            __m256 h0, h1;
            if constexpr (sizeof(KV_T) == 4) {
                h0 = _mm256_load_ps(hj + k + 0); h1 = _mm256_load_ps(hj + k + 8);
            } else {
                h0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + k + 0)));
                h1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(hj + k + 8)));
            }
            a0 = _mm256_fmadd_ps(_mm256_load_ps(qp + k + 0), h0, a0);
            b0 = _mm256_fmadd_ps(_mm256_load_ps(qp + k + 8), h1, b0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(qc + k + 0), h0, a1);
            b1 = _mm256_fmadd_ps(_mm256_load_ps(qc + k + 8), h1, b1);
        }
        float dc = avx2_hsum_ps(_mm256_add_ps(a1, b1));
        ptr_s[j] = dc + prev_p + pos2_row[j];
    }
}

// ============================================================================
// Combined [384 logits + (t+1) ptr] Softmax + Scatter-Add + Sampling / LogProbs
// Log-merged pointer copy:
//   - Generation (temp != 1): eliminates 48 avx2_exp_ps + 48 avx2_log_ps!
//   - Generation (greedy):    eliminates ALL 48 avx2_exp_ps on logits!
//   - forward():              eliminates ALL 48 avx2_log_ps!
// copy_buf[384] must be pre-zeroed on entry and is left all-zero on return.
// ============================================================================
static FORCE_INLINE int avx2_output_softmax_sample(
    const float* RESTRICT logits, // [384] aligned, read-only
    const float* RESTRICT ptr_s,  // [t+1]
    const int* RESTRICT window,
    int t,
    bool mask_unk,
    float temperature,
    uint64_t& rng_state,
    float* RESTRICT prob_buf,     // [384] aligned scratch
    float* RESTRICT copy_buf,     // [384] aligned scratch (zeroed on entry & exit)
    float* RESTRICT out_lp_row    // non-NULL -> write logprobs [384] & return 0
) {
    // 1. Global max across logits[0..383] and ptr_s[0..t]
    //    For generation, copy logits -> prob_buf in the same pass (zero extra read!)
    __m256 vm0 = _mm256_set1_ps(-1e30f), vm1 = _mm256_set1_ps(-1e30f);
    if (out_lp_row == nullptr) {
        for (int k = 0; k < 384; k += 16) {
            __m256 l0 = _mm256_load_ps(logits + k + 0);
            __m256 l1 = _mm256_load_ps(logits + k + 8);
            _mm256_store_ps(prob_buf + k + 0, l0);
            _mm256_store_ps(prob_buf + k + 8, l1);
            vm0 = _mm256_max_ps(vm0, l0);
            vm1 = _mm256_max_ps(vm1, l1);
        }
    } else {
        for (int k = 0; k < 384; k += 16) {
            vm0 = _mm256_max_ps(vm0, _mm256_load_ps(logits + k + 0));
            vm1 = _mm256_max_ps(vm1, _mm256_load_ps(logits + k + 8));
        }
    }
    int j = 0;
    for (; j + 8 <= t + 1; j += 8) vm0 = _mm256_max_ps(vm0, _mm256_loadu_ps(ptr_s + j));
    float gmax = avx2_hmax_ps(_mm256_max_ps(vm0, vm1));
    for (; j <= t; ++j) if (ptr_s[j] > gmax) gmax = ptr_s[j];

    // 2. Vectorized exp(ptr_s - gmax) + scatter-add into copy_buf[window[j]]
    __m256 vgmax = _mm256_set1_ps(gmax);
    alignas(32) float ptr_e[128];
    float ptr_z = 0.0f;
    j = 0;
    for (; j + 8 <= t + 1; j += 8) {
        __m256 e = avx2_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr_s + j), vgmax));
        _mm256_store_ps(ptr_e + j, e);
        if (out_lp_row) ptr_z += avx2_hsum_ps(e);
    }
    for (; j <= t; ++j) {
        float e = std::exp(ptr_s[j] - gmax);
        ptr_e[j] = e;
        if (out_lp_row) ptr_z += e;
    }
    for (int jj = 0; jj <= t; ++jj) {
        copy_buf[window[jj]] += ptr_e[jj];
    }

    // 3a. forward() path: exact log-probabilities with ZERO avx2_log_ps!
    if (out_lp_row != nullptr) {
        __m256 vsum0 = _mm256_setzero_ps(), vsum1 = _mm256_setzero_ps();
        for (int k = 0; k < 384; k += 16) {
            vsum0 = _mm256_add_ps(vsum0, avx2_exp_ps(_mm256_sub_ps(_mm256_load_ps(logits + k + 0), vgmax)));
            vsum1 = _mm256_add_ps(vsum1, avx2_exp_ps(_mm256_sub_ps(_mm256_load_ps(logits + k + 8), vgmax)));
        }
        float total_z = ptr_z + avx2_hsum_ps(_mm256_add_ps(vsum0, vsum1));
        float log_z = std::log(total_z);
        __m256 vshift = _mm256_set1_ps(gmax + log_z);
        for (int k = 0; k < 384; k += 16) {
            _mm256_storeu_ps(out_lp_row + k + 0, _mm256_sub_ps(_mm256_load_ps(logits + k + 0), vshift));
            _mm256_storeu_ps(out_lp_row + k + 8, _mm256_sub_ps(_mm256_load_ps(logits + k + 8), vshift));
        }
        for (int jj = 0; jj <= t; ++jj) {
            int tok = window[jj];
            float c = copy_buf[tok];
            if (c > 0.0f) {
                copy_buf[tok] = 0.0f;
                out_lp_row[tok] = std::log(std::exp(logits[tok] - gmax) + c) - log_z;
            }
        }
        return 0;
    }

    // 3b. Generation path: fold pointer copy mass into log-space prob_buf ONLY for copied tokens!
    float eff_max = gmax;
    for (int jj = 0; jj <= t; ++jj) {
        int tok = window[jj];
        float c = copy_buf[tok];
        if (c > 0.0f) {
            copy_buf[tok] = 0.0f;
            float merged = gmax + std::log(std::exp(prob_buf[tok] - gmax) + c);
            prob_buf[tok] = merged;
            if (merged > eff_max) eff_max = merged;
        }
    }

    if (mask_unk) {
        bool remax = (prob_buf[1] >= eff_max - 1e-6f);
        prob_buf[1] = -1e30f;
        if (remax) {
            __m256 r0 = _mm256_set1_ps(-1e30f), r1 = _mm256_set1_ps(-1e30f);
            for (int k = 0; k < 384; k += 16) {
                r0 = _mm256_max_ps(r0, _mm256_load_ps(prob_buf + k + 0));
                r1 = _mm256_max_ps(r1, _mm256_load_ps(prob_buf + k + 8));
            }
            eff_max = avx2_hmax_ps(_mm256_max_ps(r0, r1));
        }
    }

    if (temperature <= 0.0f) {
        // Greedy argmax directly in log-space (ZERO exp on logits!)
        __m256 vbv = _mm256_set1_ps(eff_max);
        for (int k = 0; k < 384; k += 8) {
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(prob_buf + k), vbv, _CMP_EQ_OQ));
            if (mask) {
                for (int b = 0; b < 8; ++b) if (mask & (1 << b)) return k + b;
            }
        }
        return 0;
    }

    // Single vectorized exp((log_p - eff_max) / temperature) pass!
    __m256 veff  = _mm256_set1_ps(eff_max);
    __m256 vinvt = _mm256_set1_ps(1.0f / temperature);
    __m256 vs0   = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
    for (int k = 0; k < 384; k += 16) {
        __m256 e0 = avx2_exp_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(prob_buf + k + 0), veff), vinvt));
        __m256 e1 = avx2_exp_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(prob_buf + k + 8), veff), vinvt));
        _mm256_store_ps(prob_buf + k + 0, e0);
        _mm256_store_ps(prob_buf + k + 8, e1);
        vs0 = _mm256_add_ps(vs0, e0);
        vs1 = _mm256_add_ps(vs1, e1);
    }
    float psum = avx2_hsum_ps(_mm256_add_ps(vs0, vs1));
    if (mask_unk) {
        psum -= prob_buf[1];
        prob_buf[1] = 0.0f;
    }

    float thresh = cpu_rng_uniform01(rng_state) * psum;
    float acc = 0.0f;
    for (int k = 0; k < 384; k += 8) {
        float blk = avx2_hsum_ps(_mm256_load_ps(prob_buf + k));
        if (acc + blk > thresh) {
            for (int b = 0; b < 8; ++b) {
                acc += prob_buf[k + b];
                if (acc > thresh) return k + b;
            }
        }
        acc += blk;
    }
    return 383;
}
