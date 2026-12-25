#pragma once

#include "daughter_common.cuh"
#include "ptx_primitives.cuh"
#include "ptx_tc_megakernel.cuh"

// ============================================================================
// PURE-PTX SINGLE-STREAM / SMALL-BATCH PERSISTENT MEGAKERNEL (1024 THREADS)
//   - 1024 threads (64 half-warps = 32 warps = 8 warps/scheduler on Ampere sm_86!)
//   - Single unified decode body (0 duplicate copies -> full L1 I-cache hit, 0 spill loads!)
//   - Bank-conflict-free padded shared memory: H1[128][136], H2[128][136], partial[2][16][132]
//   - 2-warp register-resident scalar L0 & L1 softmaxes + fused L0 V-sum & RMSNorm (-5 barriers/tok!)
//   - ALL 1024 threads active in L0 V-sum & L1 H1 ctx via warp-pair shfl_xor(16) register reduction
//   - Full 4-way / 3-way concurrent non-volatile PTX ld.global.nc.v4 + fma.rn.f16x2
//   - 1024-thread SINGLE-PASS Ampere Tensor-Core (mma.sync.m16n8k16) 128->64 window reset (~5x faster!)
// ============================================================================
static constexpr int PTX_B1_THREADS = 1024; // 64 half-warps = 32 warps
static constexpr int PTX_H_STRIDE   = 136;  // 128 + 8 halfs (16 B pad -> 0 bank conflicts, 16 B aligned!)
static constexpr int PTX_P_STRIDE   = 132;  // 128 + 4 floats (16 B pad -> 0 bank conflicts, 16 B aligned!)

struct PTXB1Smem {
    float  partial[2][16][PTX_P_STRIDE]; // 16,896 B (padded -> 0 bank conflicts!)
    float  x[D];                         //    512 B
    __half h_h[D];                       //    256 B
    __half act_h[D];                     //    256 B
    __half ctx0_h[D];                    //    256 B
    __half ctx1_h[D];                    //    256 B
    __half q_h[4][D];                    //  1,024 B
    float  c[2][PERIOD];                 //  1,024 B
    float  p[2][PERIOD];                 //  1,024 B
    float  a[2][PERIOD];                 //  1,024 B
    float  red[32];                      //    128 B
    int    window[PERIOD];               //    512 B
    int    sampled_tok;                  //      4 B
};
// Total dynamic smem = sizeof(PTXB1Smem) (~23.2 KB) + H1[128][136] (34.8 KB) + H2[128][136] (34.8 KB)
//                    = ~92.9 KB (< 101,376 B optinSmem on sm_86!)

__device__ __forceinline__ void ptx_b1_rms_norm_to_half(
    const float* __restrict__ s_x,
    __half* __restrict__ s_h,
    __half* __restrict__ kv_row
) {
    int tid = threadIdx.x;
    if (tid < 32) {
        float4 v = *reinterpret_cast<const float4*>(s_x + tid * 4);
        float sq = warp_reduce_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        float inv = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
        uint32_t h0 = ptx_cvt_f16x2_f32(v.x * inv, v.y * inv);
        uint32_t h1 = ptx_cvt_f16x2_f32(v.z * inv, v.w * inv);
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_h) + tid * 2;
        dst[0] = h0; dst[1] = h1;
        if (kv_row != nullptr) {
            uint32_t* kvd = reinterpret_cast<uint32_t*>(kv_row) + tid * 2;
            kvd[0] = h0; kvd[1] = h1;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void ptx_b1_two_head_softmax(
    float val, int t, float* __restrict__ s_red, float out_a[2][PERIOD]
) {
    int tid = threadIdx.x;
    float v = -1e30f;
    int head = 0, j = 0, w_in_h = 0, wlane = 0;
    if (tid < 256) {
        head   = tid >> 7;
        j      = tid & 127;
        w_in_h = (tid >> 5) & 3;
        wlane  = tid & 31;
        v = (j <= t) ? val : -1e30f;
        float wmax = warp_reduce_max(v);
        if (wlane == 0) s_red[head * 4 + w_in_h] = wmax;
    }
    __syncthreads();

    float e = 0.0f;
    if (tid < 256) {
        float hmax_l2 = fmaxf(fmaxf(s_red[head * 4 + 0], s_red[head * 4 + 1]),
                              fmaxf(s_red[head * 4 + 2], s_red[head * 4 + 3])) * PTX_LOG2E;
        e = (j <= t) ? ptx_ex2(fmaf(v, PTX_LOG2E, -hmax_l2)) : 0.0f;
        float wsum = warp_reduce_sum(e);
        if (wlane == 0) s_red[8 + head * 4 + w_in_h] = wsum;
    }
    __syncthreads();

    if (tid < 256) {
        float hinv = ptx_rcp(s_red[8 + head * 4 + 0] + s_red[8 + head * 4 + 1]
                           + s_red[8 + head * 4 + 2] + s_red[8 + head * 4 + 3]);
        if (j <= t) out_a[head][j] = e * hinv;
    }
    __syncthreads();
}

// ============================================================================
// PURE-PTX 1024-THREAD AMPERE TENSOR-CORE (mma.sync.m16n8k16) 64-TOKEN RESET
//   ALL 32 warps execute W0_mlp1, W0_mlp2, L1_M, W1_mlp1, W1_mlp2 in 1 SINGLE PASS!
//   Zero stack frame, zero spill stores!
// ============================================================================
__device__ __noinline__ void ptx_b1_prefill_tc(
    const ModelWeights<__half>& W,
    const MMAWeights& WM,
    PTXB1Smem& ws,
    __half* __restrict__ H1_base,
    __half* __restrict__ H2_base,
    int T_pre
) {
    const int tid  = threadIdx.x;       // 0..1023
    const int warp = tid >> 5;          // 0..31
    const int lane = tid & 31;          // 0..31
    const int hw   = tid >> 4;          // 0..63
    const int hl   = tid & 15;          // 0..15
    const int d0   = hl * 8;
    const int g    = lane >> 2;         // 0..7
    const int t2   = (lane & 3) * 2;    // 0, 2, 4, 6
    const unsigned mask = hw_mask();

    float*  X64   = reinterpret_cast<float*>(H2_base);        // [64, 128] FP32 = 32,768 B <= 34,816 B
    __half* B_tmp = reinterpret_cast<__half*>(ws.partial);    // >= 16,384 B

    // STEP A1: Layer 0 Attention for all T_pre <= 64 tokens (0 stack frame: a0/a1 in ws.partial!)
    {
        __half* H0_tmp = H1_base; // [64, 128] FP16 = 16,384 B
        if (hw < 32) {
            float* a0_s = reinterpret_cast<float*>(ws.partial) + hw * 128; // [64]
            float* a1_s = a0_s + 64;                                       // [64]
            for (int t = hw; t < 64; t += 32) {
                if (t < T_pre) {
                    int tok_t = ws.window[t];
                    const __half* S0c = W.S_curr(0) + tok_t * VOCAB;
                    const __half* S0p = W.S_prev(0) + tok_t * VOCAB;
                    const __half* S1c = W.S_curr(1) + tok_t * VOCAB;
                    const __half* S1p = W.S_prev(1) + tok_t * VOCAB;
                    const __half* P0  = W.pos(0) + t * PERIOD;
                    const __half* P1  = W.pos(1) + t * PERIOD;

                    float m0 = -1e30f, m1 = -1e30f;
                    for (int j = hl; j <= t; j += 16) {
                        int tj = ws.window[j];
                        float v0 = load1_global(S0c + tj) + load1_global(P0 + j);
                        float v1 = load1_global(S1c + tj) + load1_global(P1 + j);
                        if (j > 0) {
                            int tjm1 = ws.window[j - 1];
                            v0 += load1_global(S0p + tjm1);
                            v1 += load1_global(S1p + tjm1);
                        }
                        a0_s[j] = v0; a1_s[j] = v1;
                        m0 = fmaxf(m0, v0); m1 = fmaxf(m1, v1);
                    }
                    m0 = ptx_hw_max(m0) * PTX_LOG2E;
                    m1 = ptx_hw_max(m1) * PTX_LOG2E;
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int j = hl; j <= t; j += 16) {
                        float e0 = ptx_ex2(fmaf(a0_s[j], PTX_LOG2E, -m0));
                        float e1 = ptx_ex2(fmaf(a1_s[j], PTX_LOG2E, -m1));
                        a0_s[j] = e0; a1_s[j] = e1;
                        s0 += e0; s1 += e1;
                    }
                    float i0 = ptx_rcp(ptx_hw_sum(s0)), i1 = ptx_rcp(ptx_hw_sum(s1));
                    for (int j = hl; j <= t; j += 16) { a0_s[j] *= i0; a1_s[j] *= i1; }
                    __syncwarp(mask);

                    float acc[8];
                    ptx_unpack8_f16(ptx_ldg_nc_v4(W.embed() + tok_t * D + d0), acc);
                    const __half* V0 = W.V(0);
                    const __half* V1 = W.V(1);
                    for (int j = 0; j <= t; ++j) {
                        float w0 = a0_s[j], w1 = a1_s[j];
                        int tj = ws.window[j];
                        uint4 u0 = ptx_ldg_nc_v4(V0 + tj * D + d0);
                        uint4 u1 = ptx_ldg_nc_v4(V1 + tj * D + d0);
                        float2 f = ptx_cvt_f32x2_f16x2(u0.x); acc[0] = fmaf(w0, f.x, acc[0]); acc[1] = fmaf(w0, f.y, acc[1]);
                        f = ptx_cvt_f32x2_f16x2(u0.y);        acc[2] = fmaf(w0, f.x, acc[2]); acc[3] = fmaf(w0, f.y, acc[3]);
                        f = ptx_cvt_f32x2_f16x2(u0.z);        acc[4] = fmaf(w0, f.x, acc[4]); acc[5] = fmaf(w0, f.y, acc[5]);
                        f = ptx_cvt_f32x2_f16x2(u0.w);        acc[6] = fmaf(w0, f.x, acc[6]); acc[7] = fmaf(w0, f.y, acc[7]);
                        f = ptx_cvt_f32x2_f16x2(u1.x);        acc[0] = fmaf(w1, f.x, acc[0]); acc[1] = fmaf(w1, f.y, acc[1]);
                        f = ptx_cvt_f32x2_f16x2(u1.y);        acc[2] = fmaf(w1, f.x, acc[2]); acc[3] = fmaf(w1, f.y, acc[3]);
                        f = ptx_cvt_f32x2_f16x2(u1.z);        acc[4] = fmaf(w1, f.x, acc[4]); acc[5] = fmaf(w1, f.y, acc[5]);
                        f = ptx_cvt_f32x2_f16x2(u1.w);        acc[6] = fmaf(w1, f.x, acc[6]); acc[7] = fmaf(w1, f.y, acc[7]);
                    }
                    *reinterpret_cast<float4*>(X64 + t * D + d0 + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
                    *reinterpret_cast<float4*>(X64 + t * D + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
                    float sq = ptx_hw_sum(dot8(acc, acc));
                    float inv = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] *= inv;
                    ptx_sts_v4(H0_tmp + t * D + d0, ptx_pack8_f16(acc));
                } else {
                    ptx_sts_v4(H0_tmp + t * D + d0, make_uint4(0, 0, 0, 0));
                    *reinterpret_cast<float4*>(X64 + t * D + d0 + 0) = make_float4(0, 0, 0, 0);
                    *reinterpret_cast<float4*>(X64 + t * D + d0 + 4) = make_float4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        // STEP A2: Layer 0 MLP1 [64, 128] x [128, 128] -> B_tmp (ReLU) in 1 SINGLE 32-WARP PASS!
        {
            int wm = warp >> 3, wn = warp & 7;
            int m0 = wm * 16, n0 = wn * 16;
            float d0f = 0, d1f = 0, d2f = 0, d3f = 0, d4f = 0, d5f = 0, d6f = 0, d7f = 0;
            const uint4* wt = WM.W0_mlp1() + wn * (8 * 32) + lane;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0r, a1r, a2r, a3r;
                ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, H0_tmp + m0 * D + kt * 16, D);
                uint4 b = ptx_ldg_nc_v4(wt + kt * 32);
                ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
                ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
            }
            d0f = fmaxf(d0f, 0.0f); d1f = fmaxf(d1f, 0.0f); d2f = fmaxf(d2f, 0.0f); d3f = fmaxf(d3f, 0.0f);
            d4f = fmaxf(d4f, 0.0f); d5f = fmaxf(d5f, 0.0f); d6f = fmaxf(d6f, 0.0f); d7f = fmaxf(d7f, 0.0f);
            *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 0) * D + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d0f, d1f);
            *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 8) * D + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d2f, d3f);
            *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 0) * D + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d4f, d5f);
            *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 8) * D + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d6f, d7f);
        }
        __syncthreads();

        // STEP A3: Layer 0 MLP2 [64, 128] x [128, 128] -> X64 += ... in 1 SINGLE 32-WARP PASS!
        {
            int wm = warp >> 3, wn = warp & 7;
            int m0 = wm * 16, n0 = wn * 16;
            float d0f = 0, d1f = 0, d2f = 0, d3f = 0, d4f = 0, d5f = 0, d6f = 0, d7f = 0;
            const uint4* wt = WM.W0_mlp2() + wn * (8 * 32) + lane;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0r, a1r, a2r, a3r;
                ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, B_tmp + m0 * D + kt * 16, D);
                uint4 b = ptx_ldg_nc_v4(wt + kt * 32);
                ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
                ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
            }
            float2* p0 = reinterpret_cast<float2*>(&X64[(m0 + g + 0) * D + n0 + 0 + t2]);
            float2* p1 = reinterpret_cast<float2*>(&X64[(m0 + g + 8) * D + n0 + 0 + t2]);
            float2* p2 = reinterpret_cast<float2*>(&X64[(m0 + g + 0) * D + n0 + 8 + t2]);
            float2* p3 = reinterpret_cast<float2*>(&X64[(m0 + g + 8) * D + n0 + 8 + t2]);
            float2 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
            v0.x += d0f; v0.y += d1f; v1.x += d2f; v1.y += d3f;
            v2.x += d4f; v2.y += d5f; v3.x += d6f; v3.y += d7f;
            *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
        }
        __syncthreads();

        // STEP A4: Store final H1[0..T_pre-1] (padded stride 136, all 64 half-warps!)
        if (hw < T_pre) {
            float v[8];
            load8_raw(X64 + hw * D + d0, v);
            float sq = ptx_hw_sum(dot8(v, v));
            float inv = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] *= inv;
            ptx_sts_v4(H1_base + hw * PTX_H_STRIDE + d0, ptx_pack8_f16(v));
        } else {
            ptx_sts_v4(H1_base + hw * PTX_H_STRIDE + d0, make_uint4(0, 0, 0, 0));
        }
        __syncthreads();
    }

    // STEP B1: Layer 1 Attention in chunks of 16 tokens (m0 = 0, 16, 32, 48 < T_pre)
    __half* H1_hi = H1_base + 64 * PTX_H_STRIDE; // 17,408 B free scratch
    for (int m0 = 0; m0 < T_pre; m0 += 16) {
        // B1a: L1_M [16, 128] x [128, 512] -> B_tmp[16][512] in 1 SINGLE 32-WARP PASS!
        {
            float d0f = 0, d1f = 0, d2f = 0, d3f = 0, d4f = 0, d5f = 0, d6f = 0, d7f = 0;
            const uint4* wt = WM.L1_M() + warp * (8 * 32) + lane;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0r, a1r, a2r, a3r;
                ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, H1_base + m0 * PTX_H_STRIDE + kt * 16, PTX_H_STRIDE);
                uint4 b = ptx_ldg_nc_v4(wt + kt * 32);
                ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
                ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
            }
            int n0 = warp * 16;
            *reinterpret_cast<uint32_t*>(&B_tmp[(g + 0) * 512 + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d0f * SCALE_M1_DN, d1f * SCALE_M1_DN);
            *reinterpret_cast<uint32_t*>(&B_tmp[(g + 8) * 512 + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d2f * SCALE_M1_DN, d3f * SCALE_M1_DN);
            *reinterpret_cast<uint32_t*>(&B_tmp[(g + 0) * 512 + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d4f * SCALE_M1_DN, d5f * SCALE_M1_DN);
            *reinterpret_cast<uint32_t*>(&B_tmp[(g + 8) * 512 + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d6f * SCALE_M1_DN, d7f * SCALE_M1_DN);
        }
        __syncthreads();

        // B1b: Online Flash-Attention on smem H1[0..t] (32 half-warps = 16 tokens x 2 heads!)
        if (hw < 32) {
            int head = hw >> 4, k_i = hw & 15, t = m0 + k_i;
            if (t < T_pre) {
                uint4 qp = ptx_lds_v4(&B_tmp[k_i * 512 + (head * 2 + 0) * D + d0]);
                uint4 qc = ptx_lds_v4(&B_tmp[k_i * 512 + (head * 2 + 1) * D + d0]);
                const __half* Ph = W.pos(head) + t * PERIOD;
                float mf = -1e30f, lf = 0.0f, prev_p = 0.0f;
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int j = 0; j <= t; ++j) {
                    uint4 hj_u = ptx_lds_v4(H1_base + j * PTX_H_STRIDE + d0);
                    float dc = ptx_hw_sum(ptx_dot8_f16x2(qc, hj_u));
                    float dp = ptx_hw_sum(ptx_dot8_f16x2(qp, hj_u));
                    float sc = (dc + prev_p + load1_global(Ph + j)) * PTX_LOG2E;
                    prev_p = dp;
                    float nm = fmaxf(mf, sc);
                    float ao = (j == 0) ? 0.0f : ptx_ex2(mf - nm);
                    float b0 = ptx_ex2(sc - nm);
                    lf = lf * ao + b0; mf = nm;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) acc[m] *= ao;
                    float2 f = ptx_cvt_f32x2_f16x2(hj_u.x); acc[0] = fmaf(b0, f.x, acc[0]); acc[1] = fmaf(b0, f.y, acc[1]);
                    f = ptx_cvt_f32x2_f16x2(hj_u.y);        acc[2] = fmaf(b0, f.x, acc[2]); acc[3] = fmaf(b0, f.y, acc[3]);
                    f = ptx_cvt_f32x2_f16x2(hj_u.z);        acc[4] = fmaf(b0, f.x, acc[4]); acc[5] = fmaf(b0, f.y, acc[5]);
                    f = ptx_cvt_f32x2_f16x2(hj_u.w);        acc[6] = fmaf(b0, f.x, acc[6]); acc[7] = fmaf(b0, f.y, acc[7]);
                }
                float inv = ptx_rcp(lf);
                #pragma unroll
                for (int m = 0; m < 8; ++m) acc[m] *= inv;
                ptx_sts_v4(H1_hi + k_i * 256 + head * D + d0, ptx_pack8_f16(acc));
            } else {
                ptx_sts_v4(H1_hi + k_i * 256 + head * D + d0, make_uint4(0, 0, 0, 0));
            }
        }
        __syncthreads();

        // B1c: L1_Wvo [16, 256] x [256, 128] -> X64[m0..m0+15] += ... (warps 0..7!)
        if (warp < 8) {
            int n0 = warp * 16;
            float d0f = 0, d1f = 0, d2f = 0, d3f = 0, d4f = 0, d5f = 0, d6f = 0, d7f = 0;
            const uint4* w0t = WM.L1_Wvo0() + warp * (8 * 32) + lane;
            const uint4* w1t = WM.L1_Wvo1() + warp * (8 * 32) + lane;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0r, a1r, a2r, a3r;
                ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, H1_hi + kt * 16, 256);
                uint4 b = ptx_ldg_nc_v4(w0t + kt * 32);
                ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
                ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
            }
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0r, a1r, a2r, a3r;
                ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, H1_hi + 128 + kt * 16, 256);
                uint4 b = ptx_ldg_nc_v4(w1t + kt * 32);
                ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
                ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
            }
            float2* p0 = reinterpret_cast<float2*>(&X64[(m0 + g + 0) * D + n0 + 0 + t2]);
            float2* p1 = reinterpret_cast<float2*>(&X64[(m0 + g + 8) * D + n0 + 0 + t2]);
            float2* p2 = reinterpret_cast<float2*>(&X64[(m0 + g + 0) * D + n0 + 8 + t2]);
            float2* p3 = reinterpret_cast<float2*>(&X64[(m0 + g + 8) * D + n0 + 8 + t2]);
            float2 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
            v0.x = fmaf(d0f, SCALE_WVO_DN, v0.x); v0.y = fmaf(d1f, SCALE_WVO_DN, v0.y);
            v1.x = fmaf(d2f, SCALE_WVO_DN, v1.x); v1.y = fmaf(d3f, SCALE_WVO_DN, v1.y);
            v2.x = fmaf(d4f, SCALE_WVO_DN, v2.x); v2.y = fmaf(d5f, SCALE_WVO_DN, v2.y);
            v3.x = fmaf(d6f, SCALE_WVO_DN, v3.x); v3.y = fmaf(d7f, SCALE_WVO_DN, v3.y);
            *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
        }
        __syncthreads();
    }

    // STEP B2: Layer 1 MLP [64, 128] x [128, 128] in 1 SINGLE 32-WARP PASS EACH!
    if (hw < T_pre) {
        float v[8];
        load8_raw(X64 + hw * D + d0, v);
        float sq = ptx_hw_sum(dot8(v, v));
        float inv = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= inv;
        ptx_sts_v4(H1_hi + hw * D + d0, ptx_pack8_f16(v));
    } else {
        ptx_sts_v4(H1_hi + hw * D + d0, make_uint4(0, 0, 0, 0));
    }
    __syncthreads();

    {
        int wm = warp >> 3, wn = warp & 7;
        int m0 = wm * 16, n0 = wn * 16;
        float d0f = 0, d1f = 0, d2f = 0, d3f = 0, d4f = 0, d5f = 0, d6f = 0, d7f = 0;
        const uint4* wt = WM.W1_mlp1() + wn * (8 * 32) + lane;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0r, a1r, a2r, a3r;
            ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, H1_hi + m0 * D + kt * 16, D);
            uint4 b = ptx_ldg_nc_v4(wt + kt * 32);
            ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
            ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
        }
        d0f = fmaxf(d0f, 0.0f); d1f = fmaxf(d1f, 0.0f); d2f = fmaxf(d2f, 0.0f); d3f = fmaxf(d3f, 0.0f);
        d4f = fmaxf(d4f, 0.0f); d5f = fmaxf(d5f, 0.0f); d6f = fmaxf(d6f, 0.0f); d7f = fmaxf(d7f, 0.0f);
        *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 0) * D + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d0f, d1f);
        *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 8) * D + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d2f, d3f);
        *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 0) * D + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d4f, d5f);
        *reinterpret_cast<uint32_t*>(&B_tmp[(m0 + g + 8) * D + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d6f, d7f);
    }
    __syncthreads();

    {
        int wm = warp >> 3, wn = warp & 7;
        int m0 = wm * 16, n0 = wn * 16;
        float d0f = 0, d1f = 0, d2f = 0, d3f = 0, d4f = 0, d5f = 0, d6f = 0, d7f = 0;
        const uint4* wt = WM.W1_mlp2() + wn * (8 * 32) + lane;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0r, a1r, a2r, a3r;
            ptx_ldmatrix_a_16x16(a0r, a1r, a2r, a3r, B_tmp + m0 * D + kt * 16, D);
            uint4 b = ptx_ldg_nc_v4(wt + kt * 32);
            ptx_mma_m16n8k16(d0f, d1f, d2f, d3f, a0r, a1r, a2r, a3r, b.x, b.y);
            ptx_mma_m16n8k16(d4f, d5f, d6f, d7f, a0r, a1r, a2r, a3r, b.z, b.w);
        }
        float2* p0 = reinterpret_cast<float2*>(&X64[(m0 + g + 0) * D + n0 + 0 + t2]);
        float2* p1 = reinterpret_cast<float2*>(&X64[(m0 + g + 8) * D + n0 + 0 + t2]);
        float2* p2 = reinterpret_cast<float2*>(&X64[(m0 + g + 0) * D + n0 + 8 + t2]);
        float2* p3 = reinterpret_cast<float2*>(&X64[(m0 + g + 8) * D + n0 + 8 + t2]);
        float2 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
        v0.x += d0f; v0.y += d1f; v1.x += d2f; v1.y += d3f;
        v2.x += d4f; v2.y += d5f; v3.x += d6f; v3.y += d7f;
        *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
    }
    __syncthreads();

    // STEP B3: In-place Final RMSNorm X64[0..T_pre-1] -> H2_base[0..T_pre-1] (all 64 half-warps!)
    uint4 packed_h2 = make_uint4(0, 0, 0, 0);
    if (hw < T_pre) {
        float v[8];
        load8_raw(X64 + hw * D + d0, v);
        float sq = ptx_hw_sum(dot8(v, v));
        float inv = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= inv;
        packed_h2 = ptx_pack8_f16(v);
    }
    __syncthreads();
    if (hw < T_pre) ptx_sts_v4(H2_base + hw * PTX_H_STRIDE + d0, packed_h2);
    __syncthreads();
}

// ============================================================================
// PURE-PTX 1024-THREAD SINGLE-TOKEN STEP (Unified single body -> 0 spill loads!)
// ============================================================================
__device__ __forceinline__ void ptx_b1_run_token_step(
    const ModelWeights<__half>& W,
    PTXB1Smem& ws,
    __half* __restrict__ H1_base,
    __half* __restrict__ H2_base,
    int t,
    bool do_output,
    float temperature,
    uint64_t& rng_state
) {
    const int tid = threadIdx.x; // 0..1023
    const int hw  = tid >> 4;    // 0..63
    const int hl  = tid & 15;    // 0..15
    const int d0  = hl * 8;
    const int tok_t = ws.window[t];

    // 1. LAYER 0 ATTENTION:
    //    - 256-thread parallel L0 score gather (8 warps hitting L2 in parallel!) + PTX ex2/rcp softmax
    //    - ALL 1024 threads for V0/V1 sum via warp-pair shfl_xor(16)
    //    - 128-thread parallel reduction -> ws.x
    {
        float score = -1e30f;
        if (tid < 256) {
            int head = tid >> 7, j = tid & 127;
            if (j <= t) {
                score = load1_global(W.S_curr(head) + tok_t * VOCAB + ws.window[j])
                      + load1_global(W.pos(head) + t * PERIOD + j);
                if (j > 0) score += load1_global(W.S_prev(head) + tok_t * VOCAB + ws.window[j - 1]);
            }
        }
        ptx_b1_two_head_softmax(score, t, ws.red, ws.a);

        // ALL 1024 threads active (32 half-warps/head + warp-pair shfl_xor 16!)
        {
            int head   = hw >> 5;
            int w_in_h = (tid >> 5) & 15;
            int sub    = (tid >> 4) & 1;
            const __half* Vh = W.V(head);
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int jj = w_in_h + sub * 16; jj <= t; jj += 32) {
                int tj = ws.window[jj];
                float aw = ws.a[head][jj];
                uint4 u = ptx_ldg_nc_v4(Vh + tj * D + d0);
                float2 f = ptx_cvt_f32x2_f16x2(u.x); acc[0] = fmaf(aw, f.x, acc[0]); acc[1] = fmaf(aw, f.y, acc[1]);
                f = ptx_cvt_f32x2_f16x2(u.y);        acc[2] = fmaf(aw, f.x, acc[2]); acc[3] = fmaf(aw, f.y, acc[3]);
                f = ptx_cvt_f32x2_f16x2(u.z);        acc[4] = fmaf(aw, f.x, acc[4]); acc[5] = fmaf(aw, f.y, acc[5]);
                f = ptx_cvt_f32x2_f16x2(u.w);        acc[6] = fmaf(aw, f.x, acc[6]); acc[7] = fmaf(aw, f.y, acc[7]);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], 16);
            if (sub == 0) {
                *reinterpret_cast<float4*>(&ws.partial[head][w_in_h][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
                *reinterpret_cast<float4*>(&ws.partial[head][w_in_h][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            }
        }
        __syncthreads();

        if (tid < D) {
            int n_act = (t + 1 < 16) ? (t + 1) : 16;
            float sum = load1_global(W.embed() + tok_t * D + tid);
            for (int h_i = 0; h_i < n_act; ++h_i) {
                sum += ws.partial[0][h_i][tid] + ws.partial[1][h_i][tid];
            }
            ws.x[tid] = sum;
        }
        __syncthreads();
    }

    // 2. LAYER 0 MLP (2 rows/hw!)
    ptx_b1_rms_norm_to_half(ws.x, ws.h_h, nullptr);
    {
        uint4 xh = ptx_lds_v4(ws.h_h + d0);
        const __half* W1 = W.W0_mlp1();
        uint4 w0 = ptx_ldg_nc_v4(W1 + (hw +  0) * D + d0);
        uint4 w1 = ptx_ldg_nc_v4(W1 + (hw + 64) * D + d0);
        float s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, xh));
        float s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, xh));
        if (hl == 0) {
            ws.act_h[hw +  0] = __float2half(fmaxf(s0, 0.0f));
            ws.act_h[hw + 64] = __float2half(fmaxf(s1, 0.0f));
        }
        __syncthreads();

        uint4 ah = ptx_lds_v4(ws.act_h + d0);
        const __half* W2 = W.W0_mlp2();
        w0 = ptx_ldg_nc_v4(W2 + (hw +  0) * D + d0);
        w1 = ptx_ldg_nc_v4(W2 + (hw + 64) * D + d0);
        s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, ah));
        s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, ah));
        if (hl == 0) { ws.x[hw + 0] += s0; ws.x[hw + 64] += s1; }
        __syncthreads();
    }

    // 3. LAYER 1 ATTENTION (4-way concurrent L1_M + bank-free H1 + 2-warp softmax + 1024t ctx!)
    ptx_b1_rms_norm_to_half(ws.x, ws.h_h, H1_base + t * PTX_H_STRIDE);
    {
        uint4 hh = ptx_lds_v4(ws.h_h + d0);
        const __half* LM = W.L1_M();
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int rb = hw + iter * 256;
            uint4 w0 = ptx_ldg_nc_v4(LM + (rb +   0) * D + d0);
            uint4 w1 = ptx_ldg_nc_v4(LM + (rb +  64) * D + d0);
            uint4 w2 = ptx_ldg_nc_v4(LM + (rb + 128) * D + d0);
            uint4 w3 = ptx_ldg_nc_v4(LM + (rb + 192) * D + d0);
            float s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, hh)) * SCALE_M1_DN;
            float s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, hh)) * SCALE_M1_DN;
            float s2 = ptx_hw_sum(ptx_dot8_f16x2(w2, hh)) * SCALE_M1_DN;
            float s3 = ptx_hw_sum(ptx_dot8_f16x2(w3, hh)) * SCALE_M1_DN;
            if (hl == 0) {
                ws.q_h[iter * 2 + 0][hw +  0] = __float2half(s0);
                ws.q_h[iter * 2 + 0][hw + 64] = __float2half(s1);
                ws.q_h[iter * 2 + 1][hw +  0] = __float2half(s2);
                ws.q_h[iter * 2 + 1][hw + 64] = __float2half(s3);
            }
        }
        __syncthreads();

        // 32 half-warps per head over padded H1[0..t]!
        int head = hw >> 5, hw_h = hw & 31;
        uint4 qp = ptx_lds_v4(ws.q_h[head * 2 + 0] + d0);
        uint4 qc = ptx_lds_v4(ws.q_h[head * 2 + 1] + d0);
        for (int jj = hw_h; jj <= t; jj += 32) {
            uint4 hj = ptx_lds_v4(H1_base + jj * PTX_H_STRIDE + d0);
            float dc = ptx_hw_sum(ptx_dot8_f16x2(qc, hj));
            float dp = ptx_hw_sum(ptx_dot8_f16x2(qp, hj));
            if (hl == 0) { ws.c[head][jj] = dc; ws.p[head][jj] = dp; }
        }
        __syncthreads();

        // 256-thread parallel L1 scores + PTX ex2/rcp softmax
        float score = -1e30f;
        if (tid < 256) {
            int h = tid >> 7, j = tid & 127;
            if (j <= t) {
                score = ws.c[h][j] + ((j > 0) ? ws.p[h][j - 1] : 0.0f)
                      + load1_global(W.pos(h) + t * PERIOD + j);
            }
        }
        ptx_b1_two_head_softmax(score, t, ws.red, ws.a);

        // ALL 1024 threads active on padded H1[jj * 136 + d0] + warp-pair shfl_xor(16)!
        {
            int h      = hw >> 5;
            int w_in_h = (tid >> 5) & 15;
            int sub    = (tid >> 4) & 1;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int jj = w_in_h + sub * 16; jj <= t; jj += 32) {
                float aw = ws.a[h][jj];
                uint4 u = ptx_lds_v4(H1_base + jj * PTX_H_STRIDE + d0);
                float2 f = ptx_cvt_f32x2_f16x2(u.x); acc[0] = fmaf(aw, f.x, acc[0]); acc[1] = fmaf(aw, f.y, acc[1]);
                f = ptx_cvt_f32x2_f16x2(u.y);        acc[2] = fmaf(aw, f.x, acc[2]); acc[3] = fmaf(aw, f.y, acc[3]);
                f = ptx_cvt_f32x2_f16x2(u.z);        acc[4] = fmaf(aw, f.x, acc[4]); acc[5] = fmaf(aw, f.y, acc[5]);
                f = ptx_cvt_f32x2_f16x2(u.w);        acc[6] = fmaf(aw, f.x, acc[6]); acc[7] = fmaf(aw, f.y, acc[7]);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], 16);
            if (sub == 0) {
                *reinterpret_cast<float4*>(&ws.partial[h][w_in_h][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
                *reinterpret_cast<float4*>(&ws.partial[h][w_in_h][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            }
        }
        __syncthreads();

        if (tid < 256) {
            int h = tid >> 7, d = tid & 127;
            int n_act = (t + 1 < 16) ? (t + 1) : 16;
            float sum = 0.0f;
            for (int h_i = 0; h_i < n_act; ++h_i) sum += ws.partial[h][h_i][d];
            if (h == 0) ws.ctx0_h[d] = __float2half(sum);
            else        ws.ctx1_h[d] = __float2half(sum);
        }
        __syncthreads();

        // L1_Wvo: 4 concurrent non-volatile L2 loads!
        uint4 c0h = ptx_lds_v4(ws.ctx0_h + d0);
        uint4 c1h = ptx_lds_v4(ws.ctx1_h + d0);
        const __half* Wvo0 = W.L1_Wvo();
        const __half* Wvo1 = W.L1_Wvo() + 128 * D;
        {
            uint4 w0a = ptx_ldg_nc_v4(Wvo0 + (hw +  0) * D + d0);
            uint4 w1a = ptx_ldg_nc_v4(Wvo1 + (hw +  0) * D + d0);
            uint4 w0b = ptx_ldg_nc_v4(Wvo0 + (hw + 64) * D + d0);
            uint4 w1b = ptx_ldg_nc_v4(Wvo1 + (hw + 64) * D + d0);
            float sa = ptx_hw_sum(ptx_dot8_f16x2(w0a, c0h) + ptx_dot8_f16x2(w1a, c1h)) * SCALE_WVO_DN;
            float sb = ptx_hw_sum(ptx_dot8_f16x2(w0b, c0h) + ptx_dot8_f16x2(w1b, c1h)) * SCALE_WVO_DN;
            if (hl == 0) { ws.x[hw + 0] += sa; ws.x[hw + 64] += sb; }
        }
        __syncthreads();
    }

    // 4. LAYER 1 MLP (2 rows/hw!)
    ptx_b1_rms_norm_to_half(ws.x, ws.h_h, nullptr);
    {
        uint4 xh = ptx_lds_v4(ws.h_h + d0);
        const __half* W1 = W.W1_mlp1();
        uint4 w0 = ptx_ldg_nc_v4(W1 + (hw +  0) * D + d0);
        uint4 w1 = ptx_ldg_nc_v4(W1 + (hw + 64) * D + d0);
        float s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, xh));
        float s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, xh));
        if (hl == 0) {
            ws.act_h[hw +  0] = __float2half(fmaxf(s0, 0.0f));
            ws.act_h[hw + 64] = __float2half(fmaxf(s1, 0.0f));
        }
        __syncthreads();

        uint4 ah = ptx_lds_v4(ws.act_h + d0);
        const __half* W2 = W.W1_mlp2();
        w0 = ptx_ldg_nc_v4(W2 + (hw +  0) * D + d0);
        w1 = ptx_ldg_nc_v4(W2 + (hw + 64) * D + d0);
        s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, ah));
        s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, ah));
        if (hl == 0) { ws.x[hw + 0] += s0; ws.x[hw + 64] += s1; }
        __syncthreads();
    }

    // 5. FINAL RMSNORM + STORE H2[t]
    ptx_b1_rms_norm_to_half(ws.x, ws.h_h, H2_base + t * PTX_H_STRIDE);
    if (!do_output) return;

    // 6. OUTPUT UNEMBED (3+3) + PTR Q (4) + H2 DOTS + 512-THREAD PTX SOFTMAX & SAMPLING
    float* s_logits = &ws.partial[0][0][0]; // [384]
    float* s_prob   = &ws.partial[0][4][0]; // [384]
    {
        uint4 hh = ptx_lds_v4(ws.h_h + d0);
        const __half* OW = W.OUT_W();
        const __half* B  = W.bias() + t * VOCAB;

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int rb = hw + iter * 192;
            uint4 w0 = ptx_ldg_nc_v4(OW + (rb +   0) * D + d0);
            uint4 w1 = ptx_ldg_nc_v4(OW + (rb +  64) * D + d0);
            uint4 w2 = ptx_ldg_nc_v4(OW + (rb + 128) * D + d0);
            float s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, hh));
            float s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, hh));
            float s2 = ptx_hw_sum(ptx_dot8_f16x2(w2, hh));
            if (hl == 0) {
                s_logits[rb +   0] = s0 + load1_global(B + rb +   0);
                s_logits[rb +  64] = s1 + load1_global(B + rb +  64);
                s_logits[rb + 128] = s2 + load1_global(B + rb + 128);
            }
        }
        {
            uint4 w0 = ptx_ldg_nc_v4(OW + (VOCAB + hw +   0) * D + d0);
            uint4 w1 = ptx_ldg_nc_v4(OW + (VOCAB + hw +  64) * D + d0);
            uint4 w2 = ptx_ldg_nc_v4(OW + (VOCAB + hw + 128) * D + d0);
            uint4 w3 = ptx_ldg_nc_v4(OW + (VOCAB + hw + 192) * D + d0);
            float s0 = ptx_hw_sum(ptx_dot8_f16x2(w0, hh)) * SCALE_MP_DN;
            float s1 = ptx_hw_sum(ptx_dot8_f16x2(w1, hh)) * SCALE_MP_DN;
            float s2 = ptx_hw_sum(ptx_dot8_f16x2(w2, hh)) * SCALE_MP_DN;
            float s3 = ptx_hw_sum(ptx_dot8_f16x2(w3, hh)) * SCALE_MP_DN;
            if (hl == 0) {
                ws.q_h[0][hw +  0] = __float2half(s0); ws.q_h[0][hw + 64] = __float2half(s1);
                ws.q_h[1][hw +  0] = __float2half(s2); ws.q_h[1][hw + 64] = __float2half(s3);
            }
        }
        __syncthreads();

        // Pointer dots against padded H2[0..t] (64 half-warps -> at most 2 iters!)
        uint4 qp = ptx_lds_v4(ws.q_h[0] + d0);
        uint4 qc = ptx_lds_v4(ws.q_h[1] + d0);
        for (int jj = hw; jj <= t; jj += 64) {
            uint4 hj = ptx_lds_v4(H2_base + jj * PTX_H_STRIDE + d0);
            float dc = ptx_hw_sum(ptx_dot8_f16x2(qc, hj));
            float dp = ptx_hw_sum(ptx_dot8_f16x2(qp, hj));
            if (hl == 0) { ws.c[0][jj] = dc; ws.p[0][jj] = dp; }
        }
        __syncthreads();

        int warp  = tid >> 5;
        int wlane = tid & 31;
        float val = -1e30f;
        bool active = false;
        if (tid < 512) {
            if (tid < VOCAB) {
                val = s_logits[tid]; active = true;
            } else {
                int j = tid - VOCAB;
                if (j <= t) {
                    val = ws.c[0][j] + ((j > 0) ? ws.p[0][j - 1] : 0.0f)
                        + load1_global(W.pos(2) + t * PERIOD + j);
                    active = true;
                }
            }
            float wmax = warp_reduce_max(val);
            if (wlane == 0) ws.red[warp] = wmax;
        }
        __syncthreads();

        if (warp == 0) {
            float gm = (wlane < 16) ? ws.red[wlane] : -1e30f;
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 8));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
            if (wlane == 0) ws.red[16] = gm * PTX_LOG2E;
        }
        __syncthreads();
        float gmax_l2 = ws.red[16];

        float e = (tid < 512 && active) ? ptx_ex2(fmaf(val, PTX_LOG2E, -gmax_l2)) : 0.0f;
        if (tid < VOCAB) s_prob[tid] = (tid == 1) ? 0.0f : e;
        __syncthreads();

        if (tid >= VOCAB && tid < 512 && active) {
            int target = ws.window[tid - VOCAB];
            if (target != 1) atomicAdd(&s_prob[target], e);
        }
        __syncthreads();

        if (temperature <= 0.0f) {
            if (warp == 0) {
                float best_v = -1.0f; int best_i = 0;
                #pragma unroll
                for (int k = 0; k < 12; ++k) {
                    int idx = wlane + k * 32;
                    float pv = s_prob[idx];
                    if (pv > best_v) { best_v = pv; best_i = idx; }
                }
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, best_v, off);
                    int oi   = __shfl_xor_sync(0xffffffff, best_i, off);
                    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
                }
                if (wlane == 0) ws.sampled_tok = best_i;
            }
            __syncthreads();
            return;
        }

        if (temperature != 1.0f) {
            if (tid < 512) {
                float pv = (tid < VOCAB) ? s_prob[tid] : 0.0f;
                float wmp = warp_reduce_max(pv);
                if (wlane == 0) ws.red[warp] = wmp;
            }
            __syncthreads();
            if (warp == 0) {
                float gm = (wlane < 16) ? ws.red[wlane] : 0.0f;
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 8));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
                if (wlane == 0) ws.red[16] = ptx_lg2(fmaxf(gm, 1e-38f));
            }
            __syncthreads();
            float l2_mp = ws.red[16];
            float inv_t = ptx_rcp(temperature);
            if (tid < VOCAB) {
                float pv = s_prob[tid];
                s_prob[tid] = (pv > 0.0f) ? ptx_ex2((ptx_lg2(pv) - l2_mp) * inv_t) : 0.0f;
            }
            __syncthreads();
        }

        if (warp == 0) {
            float lane_sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 12; ++k) lane_sum += s_prob[wlane * 12 + k];
            float prefix = lane_sum;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                float n = __shfl_up_sync(0xffffffff, prefix, off);
                if (wlane >= off) prefix += n;
            }
            float total = __shfl_sync(0xffffffff, prefix, 31);
            float thresh = (wlane == 0) ? (rng_uniform01(rng_state) * total) : 0.0f;
            thresh = __shfl_sync(0xffffffff, thresh, 0);
            unsigned ballot = __ballot_sync(0xffffffff, prefix > thresh);
            int win_lane = ballot ? (__ffs(ballot) - 1) : 31;
            if (wlane == win_lane) {
                float acc = prefix - lane_sum;
                int chosen = wlane * 12 + 11;
                for (int k = 0; k < 12; ++k) {
                    acc += s_prob[wlane * 12 + k];
                    if (acc > thresh) { chosen = wlane * 12 + k; break; }
                }
                ws.sampled_tok = chosen;
            }
        }
        __syncthreads();
    }
}

template <bool WITH_TC_RESET>
__global__ __launch_bounds__(PTX_B1_THREADS, 1)
void ptx_b1_megakernel_generate(
    ModelWeights<__half> W,
    MMAWeights WM,
    const int* __restrict__ prompt_ids,
    const int* __restrict__ prompt_offsets,
    const int* __restrict__ prompt_lens,
    int shared_prompt_len,
    int n_gen,
    float temperature,
    uint64_t base_seed,
    int* __restrict__ out_tokens
) {
    extern __shared__ unsigned char smem_raw[];
    PTXB1Smem& ws = *reinterpret_cast<PTXB1Smem*>(smem_raw);
    size_t off_h1 = (sizeof(PTXB1Smem) + 15) & ~size_t(15);
    __half* H1 = reinterpret_cast<__half*>(smem_raw + off_h1);
    size_t off_h2 = (off_h1 + PERIOD * PTX_H_STRIDE * sizeof(__half) + 15) & ~size_t(15);
    __half* H2 = reinterpret_cast<__half*>(smem_raw + off_h2);

    const int seq = blockIdx.x;
    const int tid = threadIdx.x;
    const int* p_ptr = prompt_offsets ? (prompt_ids + prompt_offsets[seq]) : prompt_ids;
    const int  p_len = prompt_lens    ? prompt_lens[seq] : shared_prompt_len;

    int init_start = 0;
    if (p_len > PERIOD) {
        init_start = ((p_len - 1 - HALF_PERIOD) / HALF_PERIOD) * HALF_PERIOD;
    }
    int L = p_len - init_start;
    if (tid < L) ws.window[tid] = p_ptr[init_start + tid];
    __syncthreads();

    uint64_t rng_state = base_seed ^ (static_cast<uint64_t>(seq + 1) * 0x9e3779b97f4a7c15ULL);
    if (tid == 0) splitmix64(rng_state);

    int* seq_out = out_tokens + static_cast<size_t>(seq) * n_gen;
    if constexpr (!WITH_TC_RESET) {
        // Short sequence fast path: 0 ABI calls, compile-time do_output=true in decode loop!
        for (int t = 0; t < L - 1; ++t) {
            ptx_b1_run_token_step(W, ws, H1, H2, t, false, temperature, rng_state);
        }
        for (int step = 0; step < n_gen; ++step) {
            ptx_b1_run_token_step(W, ws, H1, H2, L - 1, true, temperature, rng_state);
            int nxt = ws.sampled_tok;
            if (tid == 0) seq_out[step] = nxt;
            if (step + 1 < n_gen) {
                if (tid == 0) ws.window[L] = nxt;
                L += 1;
                __syncthreads();
            }
        }
    } else {
        // Long prompt / multi-window path: Tensor-Core MMA 64-token prefill & 128->64 resets (~5x faster!)
        int n_pre = L - 1;
        int pre_t = 0;
        if (n_pre >= 12) {
            pre_t = (n_pre <= HALF_PERIOD) ? n_pre : HALF_PERIOD;
            ptx_b1_prefill_tc(W, WM, ws, H1, H2, pre_t);
        }
        int step = 0;
        while (step < n_gen) {
            while (step < n_gen) {
                bool is_decode = (pre_t >= n_pre);
                int t = is_decode ? (L - 1) : pre_t;
                ptx_b1_run_token_step(W, ws, H1, H2, t, is_decode, temperature, rng_state);
                if (!is_decode) {
                    pre_t += 1;
                    continue;
                }
                int nxt = ws.sampled_tok;
                if (tid == 0) seq_out[step] = nxt;
                step += 1;
                if (step >= n_gen || L == PERIOD) break;
                if (tid == 0) ws.window[L] = nxt;
                L += 1;
                __syncthreads();
            }
            if (step < n_gen && L == PERIOD) {
                int nxt = ws.sampled_tok;
                if (tid < HALF_PERIOD) ws.window[tid] = ws.window[HALF_PERIOD + tid];
                __syncthreads();
                ptx_b1_prefill_tc(W, WM, ws, H1, H2, HALF_PERIOD);
                if (tid == 0) ws.window[HALF_PERIOD] = nxt;
                L = HALF_PERIOD + 1;
                __syncthreads();
            }
        }
    }
}
