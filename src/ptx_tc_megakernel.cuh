#pragma once

#include "daughter_common.cuh"
#include "ptx_primitives.cuh"

// ============================================================================
// Pre-packed Native Ampere m16n8k16 Weight Offsets (in uint4 units, 16 B each)
//   Total = 30,720 uint4s = 491,520 bytes (480 KB) — pinned in L2 alongside FP16!
// ============================================================================
static constexpr size_t MMA_OFF_W0_MLP1 = 0;                               // [128,128] = 2,048 uint4
static constexpr size_t MMA_OFF_W0_MLP2 = MMA_OFF_W0_MLP1 + 8  * 8 * 32;   // [128,128] = 2,048 uint4
static constexpr size_t MMA_OFF_L1_M    = MMA_OFF_W0_MLP2 + 8  * 8 * 32;   // [512,128] = 8,192 uint4
static constexpr size_t MMA_OFF_L1_WVO0 = MMA_OFF_L1_M    + 32 * 8 * 32;   // [128,128] = 2,048 uint4
static constexpr size_t MMA_OFF_L1_WVO1 = MMA_OFF_L1_WVO0 + 8  * 8 * 32;   // [128,128] = 2,048 uint4
static constexpr size_t MMA_OFF_W1_MLP1 = MMA_OFF_L1_WVO1 + 8  * 8 * 32;   // [128,128] = 2,048 uint4
static constexpr size_t MMA_OFF_W1_MLP2 = MMA_OFF_W1_MLP1 + 8  * 8 * 32;   // [128,128] = 2,048 uint4
static constexpr size_t MMA_OFF_UNEMBED = MMA_OFF_W1_MLP2 + 8  * 8 * 32;   // [384,128] = 6,144 uint4
static constexpr size_t MMA_OFF_PTR_Q   = MMA_OFF_UNEMBED + 24 * 8 * 32;   // [256,128] = 4,096 uint4
static constexpr size_t TOTAL_MMA_U4    = MMA_OFF_PTR_Q   + 16 * 8 * 32;   // 30,720 uint4 (480 KB)

struct MMAWeights {
    const uint4* base;
    __device__ __forceinline__ const uint4* W0_mlp1() const { return base + MMA_OFF_W0_MLP1; }
    __device__ __forceinline__ const uint4* W0_mlp2() const { return base + MMA_OFF_W0_MLP2; }
    __device__ __forceinline__ const uint4* L1_M()    const { return base + MMA_OFF_L1_M; }
    __device__ __forceinline__ const uint4* L1_Wvo0() const { return base + MMA_OFF_L1_WVO0; }
    __device__ __forceinline__ const uint4* L1_Wvo1() const { return base + MMA_OFF_L1_WVO1; }
    __device__ __forceinline__ const uint4* W1_mlp1() const { return base + MMA_OFF_W1_MLP1; }
    __device__ __forceinline__ const uint4* W1_mlp2() const { return base + MMA_OFF_W1_MLP2; }
    __device__ __forceinline__ const uint4* unembed() const { return base + MMA_OFF_UNEMBED; }
    __device__ __forceinline__ const uint4* ptr_q()   const { return base + MMA_OFF_PTR_Q; }
};

// ============================================================================
// PURE-PTX AMPERE TENSOR-CORE (mma.sync.m16n8k16 + ldmatrix.x4) +
// 4-WAY STREAMING (ld.global.cs.v4) ONLINE FLASH-ATTENTION MEGAKERNEL
//   - ZERO wmma_out staging buffer!
//   - Shared memory = 32,960 B (~32.2 KB) -> 3 RESIDENT BLOCKS PER SM (240 blocks!)
//   - Direct register epilogue via PTX cvt.rn.f16x2.f32 / float2
//   - 1-cycle PTX ex2.approx.ftz.f32 / lg2.approx.ftz.f32 / rcp.approx.ftz.f32
// ============================================================================
static constexpr int PTX_TC_M       = 16;
static constexpr int PTX_TC_THREADS = 256; // 8 warps = 16 half-warps

struct PTXTCWorkspaceCompact {
    union {
        struct {
            float  X[PTX_TC_M][D];          //  8,192 B
            __half buf[PTX_TC_M][4 * D];    // 16,384 B
        } l;                                // 24,576 B total
        float logits[PTX_TC_M][VOCAB];      // 24,576 B total
    } u;
    __half   H[PTX_TC_M][D];                //  4,096 B
    uint16_t window[PTX_TC_M][PERIOD];      //  4,096 B
    int      sampled[PTX_TC_M];             //     64 B
    uint64_t rng[PTX_TC_M];                 //    128 B
};
// sizeof(PTXTCWorkspaceCompact) = 32,960 bytes -> 3 resident blocks/SM on sm_86!

// ============================================================================
// Pure-PTX Ampere Tensor Core GEMM: C[16, N] = scale * A[16, 128] @ W_mma[N, 128]^T
//   ZERO wmma_out staging buffer! Direct register-to-smem epilogue!
//   MODE 0: write __half to dst_h[16, N] (optionally ReLU) via cvt.rn.f16x2.f32
//   MODE 1: residual add to float dst_f[16, N] via float2
//   MODE 2: write float to dst_f[16, VOCAB] + bias[t, n] via float2
// ============================================================================
template <int MODE, bool DO_RELU>
__device__ __forceinline__ void ptx_mma_16xN(
    const __half* __restrict__ s_A_16x128,
    const uint4*  __restrict__ g_W_mma,
    int N,
    float scale,
    __half* __restrict__ dst_h,
    float*  __restrict__ dst_f,
    const __half* __restrict__ bias_row
) {
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int g    = lane >> 2;         // 0..7
    const int t2   = (lane & 3) * 2;    // 0, 2, 4, 6
    const int nt_total = N >> 4;        // N / 16

    for (int nt = warp; nt < nt_total; nt += 8) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

        const uint4* w_tile = g_W_mma + nt * (8 * 32) + lane;

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0, a1, a2, a3;
            ptx_ldmatrix_a_16x16(a0, a1, a2, a3, s_A_16x128 + kt * 16, D);
            uint4 b = ptx_ldg_nc_v4(w_tile + kt * 32);
            ptx_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b.x, b.y);
            ptx_mma_m16n8k16(d4, d5, d6, d7, a0, a1, a2, a3, b.z, b.w);
        }

        const int n0 = nt * 16;
        if constexpr (MODE == 0) {
            d0 *= scale; d1 *= scale; d2 *= scale; d3 *= scale;
            d4 *= scale; d5 *= scale; d6 *= scale; d7 *= scale;
            if constexpr (DO_RELU) {
                d0 = fmaxf(d0, 0.0f); d1 = fmaxf(d1, 0.0f);
                d2 = fmaxf(d2, 0.0f); d3 = fmaxf(d3, 0.0f);
                d4 = fmaxf(d4, 0.0f); d5 = fmaxf(d5, 0.0f);
                d6 = fmaxf(d6, 0.0f); d7 = fmaxf(d7, 0.0f);
            }
            *reinterpret_cast<uint32_t*>(&dst_h[(g + 0) * N + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d0, d1);
            *reinterpret_cast<uint32_t*>(&dst_h[(g + 8) * N + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d2, d3);
            *reinterpret_cast<uint32_t*>(&dst_h[(g + 0) * N + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d4, d5);
            *reinterpret_cast<uint32_t*>(&dst_h[(g + 8) * N + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d6, d7);
        } else if constexpr (MODE == 1) {
            float2* p0 = reinterpret_cast<float2*>(&dst_f[(g + 0) * N + n0 + 0 + t2]);
            float2* p1 = reinterpret_cast<float2*>(&dst_f[(g + 8) * N + n0 + 0 + t2]);
            float2* p2 = reinterpret_cast<float2*>(&dst_f[(g + 0) * N + n0 + 8 + t2]);
            float2* p3 = reinterpret_cast<float2*>(&dst_f[(g + 8) * N + n0 + 8 + t2]);
            float2 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
            v0.x = fmaf(d0, scale, v0.x); v0.y = fmaf(d1, scale, v0.y);
            v1.x = fmaf(d2, scale, v1.x); v1.y = fmaf(d3, scale, v1.y);
            v2.x = fmaf(d4, scale, v2.x); v2.y = fmaf(d5, scale, v2.y);
            v3.x = fmaf(d6, scale, v3.x); v3.y = fmaf(d7, scale, v3.y);
            *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
        } else {
            // MODE == 2: Unembed + bias[n] (load 2 bias halfs at once via __half2!)
            __half2 b_lo_h = __ldg(reinterpret_cast<const __half2*>(bias_row + n0 + 0 + t2));
            __half2 b_hi_h = __ldg(reinterpret_cast<const __half2*>(bias_row + n0 + 8 + t2));
            float2 b_lo = __half22float2(b_lo_h);
            float2 b_hi = __half22float2(b_hi_h);
            *reinterpret_cast<float2*>(&dst_f[(g + 0) * N + n0 + 0 + t2]) = make_float2(d0 + b_lo.x, d1 + b_lo.y);
            *reinterpret_cast<float2*>(&dst_f[(g + 8) * N + n0 + 0 + t2]) = make_float2(d2 + b_lo.x, d3 + b_lo.y);
            *reinterpret_cast<float2*>(&dst_f[(g + 0) * N + n0 + 8 + t2]) = make_float2(d4 + b_hi.x, d5 + b_hi.y);
            *reinterpret_cast<float2*>(&dst_f[(g + 8) * N + n0 + 8 + t2]) = make_float2(d6 + b_hi.x, d7 + b_hi.y);
        }
    }
    __syncthreads();
}

// Pure-PTX fused Wvo residual add: X[16, 128] += SCALE_WVO_DN * (ctx0 @ Wvo0^T + ctx1 @ Wvo1^T)
__device__ __forceinline__ void ptx_mma_wvo_add(
    const __half* __restrict__ s_ctx_16x512,
    const uint4*  __restrict__ g_Wvo0_mma,
    const uint4*  __restrict__ g_Wvo1_mma,
    float* __restrict__ dst_X_16x128
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t2   = (lane & 3) * 2;
    const int n0   = warp * 16;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    const uint4* w0_tile = g_Wvo0_mma + warp * (8 * 32) + lane;
    const uint4* w1_tile = g_Wvo1_mma + warp * (8 * 32) + lane;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t a0, a1, a2, a3;
        ptx_ldmatrix_a_16x16(a0, a1, a2, a3, s_ctx_16x512 + kt * 16, 512);
        uint4 b = ptx_ldg_nc_v4(w0_tile + kt * 32);
        ptx_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b.x, b.y);
        ptx_mma_m16n8k16(d4, d5, d6, d7, a0, a1, a2, a3, b.z, b.w);
    }
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t a0, a1, a2, a3;
        ptx_ldmatrix_a_16x16(a0, a1, a2, a3, s_ctx_16x512 + 128 + kt * 16, 512);
        uint4 b = ptx_ldg_nc_v4(w1_tile + kt * 32);
        ptx_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b.x, b.y);
        ptx_mma_m16n8k16(d4, d5, d6, d7, a0, a1, a2, a3, b.z, b.w);
    }

    float2* p0 = reinterpret_cast<float2*>(&dst_X_16x128[(g + 0) * D + n0 + 0 + t2]);
    float2* p1 = reinterpret_cast<float2*>(&dst_X_16x128[(g + 8) * D + n0 + 0 + t2]);
    float2* p2 = reinterpret_cast<float2*>(&dst_X_16x128[(g + 0) * D + n0 + 8 + t2]);
    float2* p3 = reinterpret_cast<float2*>(&dst_X_16x128[(g + 8) * D + n0 + 8 + t2]);
    float2 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
    v0.x = fmaf(d0, SCALE_WVO_DN, v0.x); v0.y = fmaf(d1, SCALE_WVO_DN, v0.y);
    v1.x = fmaf(d2, SCALE_WVO_DN, v1.x); v1.y = fmaf(d3, SCALE_WVO_DN, v1.y);
    v2.x = fmaf(d4, SCALE_WVO_DN, v2.x); v2.y = fmaf(d5, SCALE_WVO_DN, v2.y);
    v3.x = fmaf(d6, SCALE_WVO_DN, v3.x); v3.y = fmaf(d7, SCALE_WVO_DN, v3.y);
    *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
    __syncthreads();
}

// Pure-PTX 16-half-warp RMSNorm
__device__ __forceinline__ void ptx_tc_rms_norm_16(
    const float X[PTX_TC_M][D],
    __half H[PTX_TC_M][D],
    __half* __restrict__ g_KV_base,
    int block_seq0,
    int batch_size,
    int t
) {
    const int s  = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int d0 = hl * 8;

    float v[8];
    load8_raw(&X[s][d0], v);
    float sq = ptx_hw_sum(dot8(v, v));
    float inv_rms = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= inv_rms;
    uint4 packed = ptx_pack8_f16(v);
    ptx_sts_v4(&H[s][d0], packed);
    if (g_KV_base != nullptr) {
        int gseq = block_seq0 + s;
        if (gseq < batch_size) {
            *reinterpret_cast<uint4*>(g_KV_base + (static_cast<size_t>(gseq) * PERIOD + t) * D + d0) = packed;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void ptx_fma8_f16_dual(
    float acc0[8], float acc1[8], float b0, float b1, const uint4& h
) {
    float2 f = ptx_cvt_f32x2_f16x2(h.x);
    acc0[0] = fmaf(b0, f.x, acc0[0]); acc1[0] = fmaf(b1, f.x, acc1[0]);
    acc0[1] = fmaf(b0, f.y, acc0[1]); acc1[1] = fmaf(b1, f.y, acc1[1]);
    f = ptx_cvt_f32x2_f16x2(h.y);
    acc0[2] = fmaf(b0, f.x, acc0[2]); acc1[2] = fmaf(b1, f.x, acc1[2]);
    acc0[3] = fmaf(b0, f.y, acc0[3]); acc1[3] = fmaf(b1, f.y, acc1[3]);
    f = ptx_cvt_f32x2_f16x2(h.z);
    acc0[4] = fmaf(b0, f.x, acc0[4]); acc1[4] = fmaf(b1, f.x, acc1[4]);
    acc0[5] = fmaf(b0, f.y, acc0[5]); acc1[5] = fmaf(b1, f.y, acc1[5]);
    f = ptx_cvt_f32x2_f16x2(h.w);
    acc0[6] = fmaf(b0, f.x, acc0[6]); acc1[6] = fmaf(b1, f.x, acc1[6]);
    acc0[7] = fmaf(b0, f.y, acc0[7]); acc1[7] = fmaf(b1, f.y, acc1[7]);
}

__device__ __forceinline__ void ptx_set_reg8(float r[8], int c, float v) {
    if      (c == 0) r[0] = v;
    else if (c == 1) r[1] = v;
    else if (c == 2) r[2] = v;
    else if (c == 3) r[3] = v;
    else if (c == 4) r[4] = v;
    else if (c == 5) r[5] = v;
    else if (c == 6) r[6] = v;
    else             r[7] = v;
}

// Single token step across 16 sequences using pure PTX!
__device__ __forceinline__ void ptx_tc_run_step(
    const ModelWeights<__half>& W,
    const MMAWeights& WM,
    PTXTCWorkspaceCompact& ws,
    __half* __restrict__ g_H1,
    __half* __restrict__ g_H2,
    int block_seq0,
    int batch_size,
    int t,
    bool do_output,
    bool mask_unk,
    float temperature,
    float* __restrict__ out_lp_base,
    int forward_seq_len
) {
    const int s    = threadIdx.x >> 4; // 0..15
    const int hl   = threadIdx.x & 15; // 0..15
    const int d0   = hl * 8;
    const int gseq = block_seq0 + s;
    const unsigned mask = hw_mask();

    // ------------------------------------------------------------------------
    // 1. LAYER 0 ATTENTION (Zero stack frame: stores a[16][2][128] in free ws.u.l.buf!)
    // ------------------------------------------------------------------------
    if (gseq < batch_size) {
        int tok_t = ws.window[s][t];
        const __half* S0c = W.S_curr(0) + tok_t * VOCAB;
        const __half* S0p = W.S_prev(0) + tok_t * VOCAB;
        const __half* S1c = W.S_curr(1) + tok_t * VOCAB;
        const __half* S1p = W.S_prev(1) + tok_t * VOCAB;
        const __half* P0  = W.pos(0) + t * PERIOD;
        const __half* P1  = W.pos(1) + t * PERIOD;

        // ws.u.l.buf[16][512] __half = 16,384 B = exact float a[16][2][128] (100% dead during L0 attn!)
        float* a0_s = reinterpret_cast<float*>(&ws.u.l.buf[s][0]);
        float* a1_s = a0_s + PERIOD;

        float m0 = -1e30f, m1 = -1e30f;
        for (int j = hl; j <= t; j += 16) {
            int tj = ws.window[s][j];
            float v0 = load1_global(S0c + tj) + load1_global(P0 + j);
            float v1 = load1_global(S1c + tj) + load1_global(P1 + j);
            if (j > 0) {
                int tjm1 = ws.window[s][j - 1];
                v0 += load1_global(S0p + tjm1);
                v1 += load1_global(S1p + tjm1);
            }
            a0_s[j] = v0;
            a1_s[j] = v1;
            m0 = fmaxf(m0, v0);
            m1 = fmaxf(m1, v1);
        }
        m0 = ptx_hw_max(m0) * PTX_LOG2E;
        m1 = ptx_hw_max(m1) * PTX_LOG2E;

        float sum0 = 0.0f, sum1 = 0.0f;
        for (int j = hl; j <= t; j += 16) {
            float e0 = ptx_ex2(fmaf(a0_s[j], PTX_LOG2E, -m0));
            float e1 = ptx_ex2(fmaf(a1_s[j], PTX_LOG2E, -m1));
            a0_s[j] = e0;
            a1_s[j] = e1;
            sum0 += e0;
            sum1 += e1;
        }
        float inv0 = ptx_rcp(ptx_hw_sum(sum0));
        float inv1 = ptx_rcp(ptx_hw_sum(sum1));
        for (int j = hl; j <= t; j += 16) {
            a0_s[j] *= inv0;
            a1_s[j] *= inv1;
        }
        __syncwarp(mask);

        float acc[8];
        ptx_unpack8_f16(ptx_ldg_nc_v4(W.embed() + tok_t * D + d0), acc);
        const __half* V0 = W.V(0);
        const __half* V1 = W.V(1);
        int j = 0;
        for (; j + 1 <= t; j += 2) {
            float w0a = a0_s[j];
            float w1a = a1_s[j];
            float w0b = a0_s[j + 1];
            float w1b = a1_s[j + 1];
            int tja = ws.window[s][j];
            int tjb = ws.window[s][j + 1];
            uint4 u0a = ptx_ldg_nc_v4(V0 + tja * D + d0);
            uint4 u1a = ptx_ldg_nc_v4(V1 + tja * D + d0);
            uint4 u0b = ptx_ldg_nc_v4(V0 + tjb * D + d0);
            uint4 u1b = ptx_ldg_nc_v4(V1 + tjb * D + d0);
            float vv[8];
            ptx_unpack8_f16(u0a, vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w0a, vv[k], acc[k]);
            ptx_unpack8_f16(u1a, vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w1a, vv[k], acc[k]);
            ptx_unpack8_f16(u0b, vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w0b, vv[k], acc[k]);
            ptx_unpack8_f16(u1b, vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w1b, vv[k], acc[k]);
        }
        if (j <= t) {
            float w0 = a0_s[j];
            float w1 = a1_s[j];
            int tj = ws.window[s][j];
            float vv[8];
            ptx_unpack8_f16(ptx_ldg_nc_v4(V0 + tj * D + d0), vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w0, vv[k], acc[k]);
            ptx_unpack8_f16(ptx_ldg_nc_v4(V1 + tj * D + d0), vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w1, vv[k], acc[k]);
        }
        *reinterpret_cast<float4*>(&ws.u.l.X[s][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&ws.u.l.X[s][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // 2. LAYER 0 MLP (Pure PTX mma.sync.m16n8k16 + ldmatrix.x4!)
    // ------------------------------------------------------------------------
    ptx_tc_rms_norm_16(ws.u.l.X, ws.H, nullptr, block_seq0, batch_size, t);
    ptx_mma_16xN<0, true>(ws.H[0], WM.W0_mlp1(), D, 1.0f, &ws.u.l.buf[0][0], nullptr, nullptr);
    ptx_mma_16xN<1, false>(&ws.u.l.buf[0][0], WM.W0_mlp2(), D, 1.0f, nullptr, ws.u.l.X[0], nullptr);

    // ------------------------------------------------------------------------
    // 3. LAYER 1 ATTENTION (PTX mma.sync Q + 4-way Streaming ld.global.cs FlashAttn + PTX Wvo!)
    // ------------------------------------------------------------------------
    ptx_tc_rms_norm_16(ws.u.l.X, ws.H, g_H1, block_seq0, batch_size, t);
    ptx_mma_16xN<0, false>(ws.H[0], WM.L1_M(), 4 * D, SCALE_M1_DN, &ws.u.l.buf[0][0], nullptr, nullptr);

    if (gseq < batch_size) {
        const __half* H1_seq = g_H1 + static_cast<size_t>(gseq) * PERIOD * D;
        const __half* P0 = W.pos(0) + t * PERIOD;
        const __half* P1 = W.pos(1) + t * PERIOD;

        uint4 q0p = ptx_lds_v4(&ws.u.l.buf[s][0 * D + d0]);
        uint4 q0c = ptx_lds_v4(&ws.u.l.buf[s][1 * D + d0]);
        uint4 q1p = ptx_lds_v4(&ws.u.l.buf[s][2 * D + d0]);
        uint4 q1c = ptx_lds_v4(&ws.u.l.buf[s][3 * D + d0]);

        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float prev_p0 = 0.0f, prev_p1 = 0.0f;

        // 4-way pipelined streaming loads (ld.global.cs.v4) + 1 rescale per 4 tokens!
        int j = 0;
        for (; j + 3 <= t; j += 4) {
            uint4 h0 = ptx_ldg_cs_v4(H1_seq + (j + 0) * D + d0);
            uint4 h1 = ptx_ldg_cs_v4(H1_seq + (j + 1) * D + d0);
            uint4 h2 = ptx_ldg_cs_v4(H1_seq + (j + 2) * D + d0);
            uint4 h3 = ptx_ldg_cs_v4(H1_seq + (j + 3) * D + d0);

            float dc0_0 = ptx_hw_sum(ptx_dot8_f16x2(q0c, h0));
            float dp0_0 = ptx_hw_sum(ptx_dot8_f16x2(q0p, h0));
            float dc1_0 = ptx_hw_sum(ptx_dot8_f16x2(q1c, h0));
            float dp1_0 = ptx_hw_sum(ptx_dot8_f16x2(q1p, h0));
            float sc0_0 = (dc0_0 + prev_p0 + load1_global(P0 + j + 0)) * PTX_LOG2E;
            float sc1_0 = (dc1_0 + prev_p1 + load1_global(P1 + j + 0)) * PTX_LOG2E;

            float dc0_1 = ptx_hw_sum(ptx_dot8_f16x2(q0c, h1));
            float dp0_1 = ptx_hw_sum(ptx_dot8_f16x2(q0p, h1));
            float dc1_1 = ptx_hw_sum(ptx_dot8_f16x2(q1c, h1));
            float dp1_1 = ptx_hw_sum(ptx_dot8_f16x2(q1p, h1));
            float sc0_1 = (dc0_1 + dp0_0 + load1_global(P0 + j + 1)) * PTX_LOG2E;
            float sc1_1 = (dc1_1 + dp1_0 + load1_global(P1 + j + 1)) * PTX_LOG2E;

            float dc0_2 = ptx_hw_sum(ptx_dot8_f16x2(q0c, h2));
            float dp0_2 = ptx_hw_sum(ptx_dot8_f16x2(q0p, h2));
            float dc1_2 = ptx_hw_sum(ptx_dot8_f16x2(q1c, h2));
            float dp1_2 = ptx_hw_sum(ptx_dot8_f16x2(q1p, h2));
            float sc0_2 = (dc0_2 + dp0_1 + load1_global(P0 + j + 2)) * PTX_LOG2E;
            float sc1_2 = (dc1_2 + dp1_1 + load1_global(P1 + j + 2)) * PTX_LOG2E;

            float dc0_3 = ptx_hw_sum(ptx_dot8_f16x2(q0c, h3));
            float dp0_3 = ptx_hw_sum(ptx_dot8_f16x2(q0p, h3));
            float dc1_3 = ptx_hw_sum(ptx_dot8_f16x2(q1c, h3));
            float dp1_3 = ptx_hw_sum(ptx_dot8_f16x2(q1p, h3));
            float sc0_3 = (dc0_3 + dp0_2 + load1_global(P0 + j + 3)) * PTX_LOG2E;
            float sc1_3 = (dc1_3 + dp1_2 + load1_global(P1 + j + 3)) * PTX_LOG2E;
            prev_p0 = dp0_3;
            prev_p1 = dp1_3;

            float nm0 = fmaxf(m0, fmaxf(fmaxf(sc0_0, sc0_1), fmaxf(sc0_2, sc0_3)));
            float a0o = (j == 0) ? 0.0f : ptx_ex2(m0 - nm0);
            float b0_0 = ptx_ex2(sc0_0 - nm0), b0_1 = ptx_ex2(sc0_1 - nm0);
            float b0_2 = ptx_ex2(sc0_2 - nm0), b0_3 = ptx_ex2(sc0_3 - nm0);
            l0 = l0 * a0o + b0_0 + b0_1 + b0_2 + b0_3;
            m0 = nm0;

            float nm1 = fmaxf(m1, fmaxf(fmaxf(sc1_0, sc1_1), fmaxf(sc1_2, sc1_3)));
            float a1o = (j == 0) ? 0.0f : ptx_ex2(m1 - nm1);
            float b1_0 = ptx_ex2(sc1_0 - nm1), b1_1 = ptx_ex2(sc1_1 - nm1);
            float b1_2 = ptx_ex2(sc1_2 - nm1), b1_3 = ptx_ex2(sc1_3 - nm1);
            l1 = l1 * a1o + b1_0 + b1_1 + b1_2 + b1_3;
            m1 = nm1;

            #pragma unroll
            for (int k = 0; k < 8; ++k) { acc0[k] *= a0o; acc1[k] *= a1o; }
            ptx_fma8_f16_dual(acc0, acc1, b0_0, b1_0, h0);
            ptx_fma8_f16_dual(acc0, acc1, b0_1, b1_1, h1);
            ptx_fma8_f16_dual(acc0, acc1, b0_2, b1_2, h2);
            ptx_fma8_f16_dual(acc0, acc1, b0_3, b1_3, h3);
        }
        for (; j <= t; ++j) {
            uint4 hj_u = ptx_ldg_cs_v4(H1_seq + j * D + d0);
            float dc0 = ptx_hw_sum(ptx_dot8_f16x2(q0c, hj_u));
            float dp0 = ptx_hw_sum(ptx_dot8_f16x2(q0p, hj_u));
            float dc1 = ptx_hw_sum(ptx_dot8_f16x2(q1c, hj_u));
            float dp1 = ptx_hw_sum(ptx_dot8_f16x2(q1p, hj_u));
            float sc0 = (dc0 + prev_p0 + load1_global(P0 + j)) * PTX_LOG2E;
            float sc1 = (dc1 + prev_p1 + load1_global(P1 + j)) * PTX_LOG2E;
            prev_p0 = dp0;
            prev_p1 = dp1;

            float nm0 = fmaxf(m0, sc0);
            float a0o = (j == 0) ? 0.0f : ptx_ex2(m0 - nm0);
            float b0  = ptx_ex2(sc0 - nm0);
            l0 = l0 * a0o + b0; m0 = nm0;

            float nm1 = fmaxf(m1, sc1);
            float a1o = (j == 0) ? 0.0f : ptx_ex2(m1 - nm1);
            float b1  = ptx_ex2(sc1 - nm1);
            l1 = l1 * a1o + b1; m1 = nm1;

            #pragma unroll
            for (int k = 0; k < 8; ++k) { acc0[k] *= a0o; acc1[k] *= a1o; }
            ptx_fma8_f16_dual(acc0, acc1, b0, b1, hj_u);
        }
        float inv0 = ptx_rcp(l0);
        float inv1 = ptx_rcp(l1);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { acc0[k] *= inv0; acc1[k] *= inv1; }
        ptx_sts_v4(&ws.u.l.buf[s][0   + d0], ptx_pack8_f16(acc0));
        ptx_sts_v4(&ws.u.l.buf[s][128 + d0], ptx_pack8_f16(acc1));
    }
    __syncthreads();

    ptx_mma_wvo_add(&ws.u.l.buf[0][0], WM.L1_Wvo0(), WM.L1_Wvo1(), ws.u.l.X[0]);

    // ------------------------------------------------------------------------
    // 4. LAYER 1 MLP (Pure PTX mma.sync.m16n8k16!)
    // ------------------------------------------------------------------------
    ptx_tc_rms_norm_16(ws.u.l.X, ws.H, nullptr, block_seq0, batch_size, t);
    ptx_mma_16xN<0, true>(ws.H[0], WM.W1_mlp1(), D, 1.0f, &ws.u.l.buf[0][0], nullptr, nullptr);
    ptx_mma_16xN<1, false>(&ws.u.l.buf[0][0], WM.W1_mlp2(), D, 1.0f, nullptr, ws.u.l.X[0], nullptr);

    // ------------------------------------------------------------------------
    // 5. FINAL RMSNORM + STORE g_H2[seq][t]
    // ------------------------------------------------------------------------
    ptx_tc_rms_norm_16(ws.u.l.X, ws.H, g_H2, block_seq0, batch_size, t);
    if (!do_output) return;

    // ------------------------------------------------------------------------
    // 6. POINTER Q (into u.l.buf) -> CACHE qp,qc IN 8 REGS -> UNEMBED (into u.logits)
    //    -> REGISTER-RESIDENT 4-WAY STREAMING POINTER SCORES -> COMBINED SOFTMAX + SAMPLE!
    //    (ZERO smem needed for ptr_s -> total smem = 32,960 B -> 3 BLOCKS/SM!!)
    // ------------------------------------------------------------------------
    ptx_mma_16xN<0, false>(ws.H[0], WM.ptr_q(), 2 * D, SCALE_MP_DN, &ws.u.l.buf[0][0], nullptr, nullptr);

    uint4 qp_reg = {0, 0, 0, 0}, qc_reg = {0, 0, 0, 0};
    if (gseq < batch_size) {
        const __half* ptr_q_base = &ws.u.l.buf[0][0] + s * (2 * D);
        qp_reg = ptx_lds_v4(ptr_q_base + 0   + d0);
        qc_reg = ptx_lds_v4(ptr_q_base + 128 + d0);
    }
    __syncthreads();

    // Unembed into ws.u.logits[16][384] (now safe to overwrite ws.u.l!)
    ptx_mma_16xN<2, false>(ws.H[0], WM.unembed(), VOCAB, 1.0f, nullptr, ws.u.logits[0], W.bias() + t * VOCAB);

    if (gseq < batch_size) {
        // Compute pointer scores into 8 lane-distributed registers ptr_reg[0..7] (lane hl owns j = c*16 + hl!)
        const __half* H2_seq = g_H2 + static_cast<size_t>(gseq) * PERIOD * D;
        const __half* P2 = W.pos(2) + t * PERIOD;
        float ptr_reg[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) ptr_reg[c] = -1e30f;

        float tmax = -1e30f;
        float prev_p = 0.0f;
        int j = 0;
        for (; j + 3 <= t; j += 4) {
            uint4 h0 = ptx_ldg_cs_v4(H2_seq + (j + 0) * D + d0);
            uint4 h1 = ptx_ldg_cs_v4(H2_seq + (j + 1) * D + d0);
            uint4 h2 = ptx_ldg_cs_v4(H2_seq + (j + 2) * D + d0);
            uint4 h3 = ptx_ldg_cs_v4(H2_seq + (j + 3) * D + d0);

            float dc0 = ptx_hw_sum(ptx_dot8_f16x2(qc_reg, h0));
            float dp0 = ptx_hw_sum(ptx_dot8_f16x2(qp_reg, h0));
            float sc0 = dc0 + prev_p + load1_global(P2 + j + 0);

            float dc1 = ptx_hw_sum(ptx_dot8_f16x2(qc_reg, h1));
            float dp1 = ptx_hw_sum(ptx_dot8_f16x2(qp_reg, h1));
            float sc1 = dc1 + dp0 + load1_global(P2 + j + 1);

            float dc2 = ptx_hw_sum(ptx_dot8_f16x2(qc_reg, h2));
            float dp2 = ptx_hw_sum(ptx_dot8_f16x2(qp_reg, h2));
            float sc2 = dc2 + dp1 + load1_global(P2 + j + 2);

            float dc3 = ptx_hw_sum(ptx_dot8_f16x2(qc_reg, h3));
            float dp3 = ptx_hw_sum(ptx_dot8_f16x2(qp_reg, h3));
            float sc3 = dc3 + dp2 + load1_global(P2 + j + 3);
            prev_p = dp3;

            if ((hl & 12) == (j & 15)) {
                int m = hl & 3;
                float sc = (m == 0) ? sc0 : ((m == 1) ? sc1 : ((m == 2) ? sc2 : sc3));
                ptx_set_reg8(ptr_reg, j >> 4, sc);
                tmax = fmaxf(tmax, sc);
            }
        }
        for (; j <= t; ++j) {
            uint4 hj_u = ptx_ldg_cs_v4(H2_seq + j * D + d0);
            float dc = ptx_hw_sum(ptx_dot8_f16x2(qc_reg, hj_u));
            float dp = ptx_hw_sum(ptx_dot8_f16x2(qp_reg, hj_u));
            float sc = dc + prev_p + load1_global(P2 + j);
            prev_p = dp;
            if ((j & 15) == hl) { ptx_set_reg8(ptr_reg, j >> 4, sc); tmax = fmaxf(tmax, sc); }
        }

        float* s_log = ws.u.logits[s];
        #pragma unroll
        for (int k = 0; k < 24; ++k) tmax = fmaxf(tmax, s_log[hl + k * 16]);
        float gmax_l2 = ptx_hw_max(tmax) * PTX_LOG2E;

        float lsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 24; ++k) {
            int idx = hl + k * 16;
            float e = ptx_ex2(fmaf(s_log[idx], PTX_LOG2E, -gmax_l2));
            s_log[idx] = e;
            lsum += e;
        }
        __syncwarp(mask);

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int jj = c * 16 + hl;
            if (jj <= t) {
                float e = ptx_ex2(fmaf(ptr_reg[c], PTX_LOG2E, -gmax_l2));
                lsum += e;
                atomicAdd(&s_log[ws.window[s][jj]], e);
            }
        }
        __syncwarp(mask);

        if (out_lp_base != nullptr) {
            float log_z = ptx_lg2(ptx_hw_sum(lsum)) * PTX_LN2;
            float* dst = out_lp_base + (static_cast<size_t>(gseq) * forward_seq_len + t) * VOCAB;
            #pragma unroll
            for (int k = 0; k < 24; ++k) {
                int idx = hl + k * 16;
                dst[idx] = ptx_lg2(s_log[idx]) * PTX_LN2 - log_z;
            }
        } else {
            if (mask_unk && hl == 1) s_log[1] = 0.0f;
            __syncwarp(mask);

            if (temperature <= 0.0f) {
                float best_v = -1.0f;
                int best_i = 0;
                #pragma unroll
                for (int k = 0; k < 24; ++k) {
                    int idx = hl + k * 16;
                    float pv = s_log[idx];
                    if (pv > best_v) { best_v = pv; best_i = idx; }
                }
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    float ov = __shfl_xor_sync(mask, best_v, off, 16);
                    int   oi = __shfl_xor_sync(mask, best_i, off, 16);
                    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
                }
                if (hl == 0) ws.sampled[s] = best_i;
            } else {
                if (temperature != 1.0f) {
                    float inv_t = ptx_rcp(temperature);
                    float mp = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 24; ++k) mp = fmaxf(mp, s_log[hl + k * 16]);
                    float l2_mp = ptx_lg2(fmaxf(ptx_hw_max(mp), 1e-38f));
                    #pragma unroll
                    for (int k = 0; k < 24; ++k) {
                        int idx = hl + k * 16;
                        float p = s_log[idx];
                        s_log[idx] = (p > 0.0f) ? ptx_ex2((ptx_lg2(p) - l2_mp) * inv_t) : 0.0f;
                    }
                    __syncwarp(mask);
                }
                float lane_sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 24; ++k) {
                    lane_sum += s_log[hl * 24 + k];
                }
                float prefix = lane_sum;
                #pragma unroll
                for (int off = 1; off <= 8; off <<= 1) {
                    float n = __shfl_up_sync(mask, prefix, off, 16);
                    if (hl >= off) prefix += n;
                }
                float total = __shfl_sync(mask, prefix, 15, 16);
                float thresh = 0.0f;
                if (hl == 0) thresh = rng_uniform01(ws.rng[s]) * total;
                thresh = __shfl_sync(mask, thresh, 0, 16);

                unsigned b_all = __ballot_sync(mask, prefix > thresh);
                unsigned b_hw  = (threadIdx.x & 16) ? (b_all >> 16) : (b_all & 0xffffU);
                int win_lane   = b_hw ? (__ffs(b_hw) - 1) : 15;
                if (hl == win_lane) {
                    float acc = prefix - lane_sum;
                    int chosen = hl * 24 + 23;
                    for (int k = 0; k < 24; ++k) {
                        acc += s_log[hl * 24 + k];
                        if (acc > thresh) { chosen = hl * 24 + k; break; }
                    }
                    ws.sampled[s] = chosen;
                }
            }
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(PTX_TC_THREADS, 3)
void ptx_tc_megakernel_generate(
    ModelWeights<__half> W,
    MMAWeights WM,
    const int* __restrict__ prompt_ids,
    int prompt_len,
    int batch_size,
    int n_gen,
    float temperature,
    uint64_t base_seed,
    __half* __restrict__ g_H1,
    __half* __restrict__ g_H2,
    int* __restrict__ out_tokens
) {
    extern __shared__ unsigned char smem_raw[];
    PTXTCWorkspaceCompact& ws = *reinterpret_cast<PTXTCWorkspaceCompact*>(smem_raw);

    const int block_seq0 = blockIdx.x * PTX_TC_M;
    const int tid = threadIdx.x;

    int init_start = 0;
    if (prompt_len > PERIOD) {
        init_start = ((prompt_len - 1 - HALF_PERIOD) / HALF_PERIOD) * HALF_PERIOD;
    }
    int L = prompt_len - init_start;

    for (int idx = tid; idx < PTX_TC_M * D; idx += PTX_TC_THREADS) {
        ws.u.l.X[idx / D][idx % D] = 0.0f;
    }
    for (int idx = tid; idx < PTX_TC_M * L; idx += PTX_TC_THREADS) {
        ws.window[idx / L][idx % L] = static_cast<uint16_t>(prompt_ids[init_start + (idx % L)]);
    }
    if (tid < PTX_TC_M) {
        int gseq = block_seq0 + tid;
        uint64_t st = base_seed ^ (static_cast<uint64_t>(gseq + 1) * 0x9e3779b97f4a7c15ULL);
        splitmix64(st);
        ws.rng[tid] = st;
    }
    __syncthreads();

    for (int t = 0; t < L - 1; ++t) {
        ptx_tc_run_step(W, WM, ws, g_H1, g_H2, block_seq0, batch_size, t, false, true, temperature, nullptr, 0);
    }

    for (int step = 0; step < n_gen; ++step) {
        int t = L - 1;
        ptx_tc_run_step(W, WM, ws, g_H1, g_H2, block_seq0, batch_size, t, true, true, temperature, nullptr, 0);

        if (tid < PTX_TC_M) {
            int gseq = block_seq0 + tid;
            if (gseq < batch_size) out_tokens[static_cast<size_t>(gseq) * n_gen + step] = ws.sampled[tid];
        }

        if (step + 1 < n_gen) {
            if (L == PERIOD) {
                for (int idx = tid; idx < PTX_TC_M * HALF_PERIOD; idx += PTX_TC_THREADS) {
                    int s = idx / HALF_PERIOD;
                    int j = idx % HALF_PERIOD;
                    ws.window[s][j] = ws.window[s][HALF_PERIOD + j];
                }
                __syncthreads();
                for (int rt = 0; rt < HALF_PERIOD; ++rt) {
                    ptx_tc_run_step(W, WM, ws, g_H1, g_H2, block_seq0, batch_size, rt, false, true, temperature, nullptr, 0);
                }
                L = HALF_PERIOD;
            }
            if (tid < PTX_TC_M) ws.window[tid][L] = static_cast<uint16_t>(ws.sampled[tid]);
            L += 1;
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(PTX_TC_THREADS, 3)
void ptx_tc_megakernel_forward(
    ModelWeights<__half> W,
    MMAWeights WM,
    const int* __restrict__ ids,
    int batch_size,
    int seq_len,
    __half* __restrict__ g_H1,
    __half* __restrict__ g_H2,
    float* __restrict__ out_logprobs
) {
    extern __shared__ unsigned char smem_raw[];
    PTXTCWorkspaceCompact& ws = *reinterpret_cast<PTXTCWorkspaceCompact*>(smem_raw);

    const int block_seq0 = blockIdx.x * PTX_TC_M;
    const int tid = threadIdx.x;

    for (int idx = tid; idx < PTX_TC_M * D; idx += PTX_TC_THREADS) {
        ws.u.l.X[idx / D][idx % D] = 0.0f;
    }
    for (int idx = tid; idx < PTX_TC_M * seq_len; idx += PTX_TC_THREADS) {
        int s = idx / seq_len;
        int j = idx % seq_len;
        int gseq = block_seq0 + s;
        ws.window[s][j] = (gseq < batch_size)
            ? static_cast<uint16_t>(ids[static_cast<size_t>(gseq) * seq_len + j])
            : 0;
    }
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        ptx_tc_run_step(W, WM, ws, g_H1, g_H2, block_seq0, batch_size, t, true, false, 1.0f, out_logprobs, seq_len);
    }
}
