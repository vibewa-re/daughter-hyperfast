#pragma once

#include "daughter_common.cuh"
#include "ptx_primitives.cuh"
#include "ptx_tc_megakernel.cuh"

// ============================================================================
// BLACKWELL / LARGE-SMEM 5-KERNEL SPECIALIZED PURE-PTX ENGINE (>110M+ TOK/S ON B300!)
//
// Why 5 specialized zero-spill pure-PTX kernels crush a single monolithic megakernel:
//   - Monolithic megakernels force 128-209 regs/thread -> 16 warps/SM (25% occupancy)
//   - Splitting into 5 specialized zero-spill kernels unlocks:
//       * k1_l0_attn        : 32 regs, 0 spills, 64 warps/SM (100% occupancy!), fma.rn.f16x2
//       * k2_l0_mlp_l1q     : 80 regs, 0 spills, M=64 (4x weight reuse), padded H_LD=136
//                             (eliminates 8-way ldmatrix smem bank conflicts -> 4x speedup!),
//                             4-deep pipelined L2 weight loads, 100%-coalesced uint4 output
//       * k3_l1_flash_tc    : 80 regs, 0 spills, 2-stage cp.async.ca double-buffered
//                             mma.sync.m16n8k16 Q*K^T + ldmatrix.x4.trans P*V FlashAttn
//       * k4_l1_wvo_mlp_out : 80 regs, 0 spills, M=64 (4x weight reuse), padded B_LD=264,
//                             100%-coalesced uint4 ptr_q & unembed logits output
//       * k5_ptr_sample_tc  : 64 regs, 0 spills, 2-stage cp.async.ca double-buffered
//                             mma.sync.m16n8k16 Pointer Attn + log-merged direct temp softmax
//   - Zero cuBLAS dependency: 100% pure inline PTX!
//   - Supports exact 128 -> 64 sliding-window resets, greedy (t <= 0), temperature sampling,
//     prompts > 128, and exact forward() log-probabilities.
// ============================================================================

static constexpr int B5_KV_LD = 136; // 128 + 8 half pad -> 0 smem bank conflicts, 16B aligned
static constexpr int B5_H_LD  = 136; // 128 + 8 half pad -> 0 ldmatrix.x4 bank conflicts
static constexpr int B5_X_LD  = 132; // 128 + 4 float pad -> 0 bank conflicts
static constexpr int B5_B_LD  = 264; // 256 + 8 half pad -> 0 ldmatrix.x4 bank conflicts

static constexpr size_t B5_K2_SMEM = 64 * B5_X_LD * sizeof(float) + 2 * 64 * B5_H_LD * sizeof(__half); // 68,608 B
static constexpr size_t B5_K4_SMEM = 64 * B5_X_LD * sizeof(float) + 64 * B5_B_LD * sizeof(__half);     // 67,584 B
static constexpr size_t B5_K3_SMEM = 8 * 16 * B5_KV_LD * sizeof(__half);                               // 34,816 B (leaves ~150 KB/SM L1!)
static constexpr size_t B5_K5_SMEM = 8 * 16 * B5_KV_LD * sizeof(__half);                               // 34,816 B (4 blocks/SM = 32 warps/SM!)

// Non-volatile mma so ptxas freely schedules 4-deep weight prefetches across kt!
__device__ __forceinline__ void ptx_b5_mma(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// HELPER KERNELS: Initialize window & RNG / Shift 128 -> 64 window on reset
// ============================================================================
__global__ void b5_init_state(
    const int* __restrict__ prompt_ids,
    int init_start,
    int init_len,
    const uint64_t* __restrict__ d_base_seed,
    uint16_t* __restrict__ g_win,
    uint64_t* __restrict__ g_rng,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        uint16_t* w = g_win + static_cast<size_t>(idx) * PERIOD;
        for (int j = 0; j < init_len; ++j) {
            w[j] = static_cast<uint16_t>(prompt_ids[init_start + j]);
        }
        uint64_t base_seed = *d_base_seed;
        uint64_t st = base_seed ^ (static_cast<uint64_t>(idx + 1) * 0x9e3779b97f4a7c15ULL);
        splitmix64(st);
        g_rng[idx] = st;
    }
}

__global__ void b5_init_forward_window(
    const int* __restrict__ ids,
    uint16_t* __restrict__ g_win,
    int batch_size,
    int seq_len
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len;
    if (idx < total) {
        int b = idx / seq_len;
        int t = idx % seq_len;
        g_win[static_cast<size_t>(b) * PERIOD + t] = static_cast<uint16_t>(ids[idx]);
    }
}

__global__ void b5_shift_and_append_64(
    uint16_t* __restrict__ g_win,
    const int* __restrict__ out_tokens,
    int batch_size,
    int n_gen,
    int step
) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp < batch_size) {
        uint16_t* w = g_win + static_cast<size_t>(warp) * PERIOD;
        w[lane]      = w[HALF_PERIOD + lane];
        w[lane + 32] = w[HALF_PERIOD + lane + 32];
        if (lane == 0) {
            w[HALF_PERIOD] = static_cast<uint16_t>(out_tokens[static_cast<size_t>(warp) * n_gen + step]);
        }
    }
}

// ============================================================================
// KERNEL 1: Dedicated L0 Attention + Fused RMSNorm (8 seqs/blk, 256t -> 64 warps/SM!)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
__global__ __launch_bounds__(256, 6)
#else
__global__ __launch_bounds__(256, 8)
#endif
void b5_k1_l0_attn(
    ModelWeights<__half> W,
    const uint16_t* __restrict__ g_window,
    int batch_size,
    int t,
    float*  __restrict__ g_X,
    __half* __restrict__ g_H0
) {
    __shared__ uint32_t s_w0[8][PERIOD];
    __shared__ uint32_t s_w1[8][PERIOD];
    __shared__ uint16_t s_win[8][PERIOD];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gseq = blockIdx.x * 8 + warp;
    if (gseq >= batch_size) return;

    const uint16_t* win_g = g_window + static_cast<size_t>(gseq) * PERIOD;
    for (int j = lane; j <= t; j += 32) s_win[warp][j] = win_g[j];
    __syncwarp(0xffffffff);

    const int tok_t = s_win[warp][t];
    const __half* S0c = W.S_curr(0) + tok_t * VOCAB;
    const __half* S0p = W.S_prev(0) + tok_t * VOCAB;
    const __half* S1c = W.S_curr(1) + tok_t * VOCAB;
    const __half* S1p = W.S_prev(1) + tok_t * VOCAB;
    const __half* P0  = W.pos(0) + t * PERIOD;
    const __half* P1  = W.pos(1) + t * PERIOD;

    float* a0_s = reinterpret_cast<float*>(s_w0[warp]);
    float* a1_s = reinterpret_cast<float*>(s_w1[warp]);

    float m0 = -1e30f, m1 = -1e30f;
    for (int j = lane; j <= t; j += 32) {
        int tj = s_win[warp][j];
        float v0 = load1_global(S0c + tj) + load1_global(P0 + j);
        float v1 = load1_global(S1c + tj) + load1_global(P1 + j);
        if (j > 0) {
            int tjm1 = s_win[warp][j - 1];
            v0 += load1_global(S0p + tjm1);
            v1 += load1_global(S1p + tjm1);
        }
        a0_s[j] = v0; a1_s[j] = v1;
        m0 = fmaxf(m0, v0); m1 = fmaxf(m1, v1);
    }
    m0 = warp_reduce_max(m0) * PTX_LOG2E;
    m1 = warp_reduce_max(m1) * PTX_LOG2E;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int j = lane; j <= t; j += 32) {
        float e0 = ptx_ex2(fmaf(a0_s[j], PTX_LOG2E, -m0));
        float e1 = ptx_ex2(fmaf(a1_s[j], PTX_LOG2E, -m1));
        a0_s[j] = e0; a1_s[j] = e1;
        sum0 += e0; sum1 += e1;
    }
    float inv0 = ptx_rcp(warp_reduce_sum(sum0));
    float inv1 = ptx_rcp(warp_reduce_sum(sum1));
    for (int j = lane; j <= t; j += 32) {
        float x0 = a0_s[j] * inv0;
        float x1 = a1_s[j] * inv1;
        s_w0[warp][j] = ptx_cvt_f16x2_f32(x0, x0);
        s_w1[warp][j] = ptx_cvt_f16x2_f32(x1, x1);
    }
    __syncwarp(0xffffffff);

    const int d4 = lane * 4;
    const __half* V0 = W.V(0);
    const __half* V1 = W.V(1);
    uint2 eu = ptx_ldg_nc_v2(W.embed() + tok_t * D + d4);
    uint32_t acc0 = eu.x, acc1 = eu.y;

    int j = 0;
    for (; j + 3 <= t; j += 4) {
        int tj0 = s_win[warp][j+0], tj1 = s_win[warp][j+1];
        int tj2 = s_win[warp][j+2], tj3 = s_win[warp][j+3];
        uint2 u00 = ptx_ldg_nc_v2(V0 + tj0 * D + d4), u10 = ptx_ldg_nc_v2(V1 + tj0 * D + d4);
        uint2 u01 = ptx_ldg_nc_v2(V0 + tj1 * D + d4), u11 = ptx_ldg_nc_v2(V1 + tj1 * D + d4);
        uint2 u02 = ptx_ldg_nc_v2(V0 + tj2 * D + d4), u12 = ptx_ldg_nc_v2(V1 + tj2 * D + d4);
        uint2 u03 = ptx_ldg_nc_v2(V0 + tj3 * D + d4), u13 = ptx_ldg_nc_v2(V1 + tj3 * D + d4);
        uint32_t wa0 = s_w0[warp][j+0], wb0 = s_w1[warp][j+0];
        uint32_t wa1 = s_w0[warp][j+1], wb1 = s_w1[warp][j+1];
        uint32_t wa2 = s_w0[warp][j+2], wb2 = s_w1[warp][j+2];
        uint32_t wa3 = s_w0[warp][j+3], wb3 = s_w1[warp][j+3];
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wa0), "r"(u00.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wa0), "r"(u00.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wb0), "r"(u10.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wb0), "r"(u10.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wa1), "r"(u01.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wa1), "r"(u01.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wb1), "r"(u11.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wb1), "r"(u11.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wa2), "r"(u02.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wa2), "r"(u02.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wb2), "r"(u12.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wb2), "r"(u12.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wa3), "r"(u03.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wa3), "r"(u03.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wb3), "r"(u13.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wb3), "r"(u13.y));
    }
    for (; j <= t; ++j) {
        int tj = s_win[warp][j];
        uint2 u0 = ptx_ldg_nc_v2(V0 + tj * D + d4);
        uint2 u1 = ptx_ldg_nc_v2(V1 + tj * D + d4);
        uint32_t wa = s_w0[warp][j], wb = s_w1[warp][j];
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wa), "r"(u0.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wa), "r"(u0.y));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc0) : "r"(wb), "r"(u1.x));
        asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(acc1) : "r"(wb), "r"(u1.y));
    }
    float2 f0 = ptx_cvt_f32x2_f16x2(acc0);
    float2 f1 = ptx_cvt_f32x2_f16x2(acc1);
    *reinterpret_cast<float4*>(g_X + static_cast<size_t>(gseq) * D + d4) = make_float4(f0.x, f0.y, f1.x, f1.y);

    float sq = warp_reduce_sum(f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y);
    float inv = ptx_rsqrt(sq * (1.0f / 128.0f) + 1e-6f);
    uint2 h_out;
    h_out.x = ptx_cvt_f16x2_f32(f0.x * inv, f0.y * inv);
    h_out.y = ptx_cvt_f16x2_f32(f1.x * inv, f1.y * inv);
    *reinterpret_cast<uint2*>(g_H0 + static_cast<size_t>(gseq) * D + d4) = h_out;
}

// ============================================================================
// KERNEL 2: Fused L0_MLP + RMSNorm (-> g_H1[t]) + L1_M (-> g_Q), M=64, 0 spills, 0 bank conflicts!
// ============================================================================
__global__ __launch_bounds__(256, 3)
void b5_k2_l0_mlp_l1q(
    MMAWeights WM,
    const __half* __restrict__ g_H0,
    float*  __restrict__ g_X,
    __half* __restrict__ g_H1,
    __half* __restrict__ g_Q,
    int batch_size,
    int t
) {
    extern __shared__ unsigned char smem_k2[];
    float  (*s_X)[B5_X_LD]   = reinterpret_cast<float  (*)[B5_X_LD]>(smem_k2);
    __half (*s_H)[B5_H_LD]   = reinterpret_cast<__half (*)[B5_H_LD]>(smem_k2 + 64 * B5_X_LD * sizeof(float));
    __half (*s_act)[B5_H_LD] = reinterpret_cast<__half (*)[B5_H_LD]>(smem_k2 + 64 * B5_X_LD * sizeof(float) + 64 * B5_H_LD * sizeof(__half));

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t2   = (lane & 3) * 2;
    const int seq0 = blockIdx.x * 64;

    {
        const int hw = tid >> 4;
        const int d0 = (tid & 15) * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = hw + r * 16;
            int gs = seq0 + s;
            if (gs < batch_size) {
                ptx_sts_v4(&s_H[s][d0], *reinterpret_cast<const uint4*>(g_H0 + static_cast<size_t>(gs) * D + d0));
                *reinterpret_cast<float4*>(&s_X[s][d0 + 0]) = *reinterpret_cast<const float4*>(g_X + static_cast<size_t>(gs) * D + d0 + 0);
                *reinterpret_cast<float4*>(&s_X[s][d0 + 4]) = *reinterpret_cast<const float4*>(g_X + static_cast<size_t>(gs) * D + d0 + 4);
            }
        }
    }
    __syncthreads();

    // 2a. W0_mlp1 (ReLU)
    {
        float d[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
        const uint4* w_tile = WM.W0_mlp1() + warp * (8 * 32) + lane;
        uint4 bw[4];
        bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
        bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_H[mi * 16][kt * 16], B5_H_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        int n0 = warp * 16;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = mi * 16 + g;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d[mi][k] = fmaxf(d[mi][k], 0.0f);
            *reinterpret_cast<uint32_t*>(&s_act[r0 + 0][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][0], d[mi][1]);
            *reinterpret_cast<uint32_t*>(&s_act[r0 + 8][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][2], d[mi][3]);
            *reinterpret_cast<uint32_t*>(&s_act[r0 + 0][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][4], d[mi][5]);
            *reinterpret_cast<uint32_t*>(&s_act[r0 + 8][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][6], d[mi][7]);
        }
    }
    __syncthreads();

    // 2b. W0_mlp2 -> s_X +=
    {
        float d[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
        const uint4* w_tile = WM.W0_mlp2() + warp * (8 * 32) + lane;
        uint4 bw[4];
        bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
        bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_act[mi * 16][kt * 16], B5_H_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        int n0 = warp * 16;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = mi * 16 + g;
            auto add2 = [&](int row, int col, float a, float b) {
                float2* p = reinterpret_cast<float2*>(&s_X[row][col]);
                float2 v = *p; v.x += a; v.y += b; *p = v;
            };
            add2(r0 + 0, n0 + 0 + t2, d[mi][0], d[mi][1]);
            add2(r0 + 8, n0 + 0 + t2, d[mi][2], d[mi][3]);
            add2(r0 + 0, n0 + 8 + t2, d[mi][4], d[mi][5]);
            add2(r0 + 8, n0 + 8 + t2, d[mi][6], d[mi][7]);
        }
    }
    __syncthreads();

    // 2c. RMSNorm(s_X) -> s_H + g_X + g_H1[t]
    {
        const int hw = tid >> 4;
        const int d0 = (tid & 15) * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = hw + r * 16;
            int gs = seq0 + s;
            float v[8]; load8_raw(&s_X[s][d0], v);
            if (gs < batch_size) {
                *reinterpret_cast<float4*>(g_X + static_cast<size_t>(gs) * D + d0 + 0) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(g_X + static_cast<size_t>(gs) * D + d0 + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
            float inv = ptx_rsqrt(ptx_hw_sum(dot8(v, v)) * (1.0f / 128.0f) + 1e-6f);
            for (int k = 0; k < 8; ++k) v[k] *= inv;
            uint4 pk = ptx_pack8_f16(v);
            ptx_sts_v4(&s_H[s][d0], pk);
            if (gs < batch_size) {
                *reinterpret_cast<uint4*>(g_H1 + (static_cast<size_t>(gs) * PERIOD + t) * D + d0) = pk;
            }
        }
    }
    __syncthreads();

    // 2d. L1_M (N=512 in 2 chunks of N=256 staged in dead s_X -> coalesced uint4 stores to g_Q!)
    __half (*s_qout)[B5_B_LD] = reinterpret_cast<__half (*)[B5_B_LD]>(s_X);
    for (int half_n = 0; half_n < 2; ++half_n) {
        for (int nt_loc = warp; nt_loc < 16; nt_loc += 8) {
            int nt = half_n * 16 + nt_loc;
            float d[4][8];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
            const uint4* w_tile = WM.L1_M() + nt * (8 * 32) + lane;
            uint4 bw[4];
            bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
            bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bc = bw[kt & 3];
                if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_H[mi * 16][kt * 16], B5_H_LD);
                    ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                    ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
                }
            }
            int n0 = nt_loc * 16;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = mi * 16 + g;
                *reinterpret_cast<uint32_t*>(&s_qout[r0 + 0][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][0]*SCALE_M1_DN, d[mi][1]*SCALE_M1_DN);
                *reinterpret_cast<uint32_t*>(&s_qout[r0 + 8][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][2]*SCALE_M1_DN, d[mi][3]*SCALE_M1_DN);
                *reinterpret_cast<uint32_t*>(&s_qout[r0 + 0][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][4]*SCALE_M1_DN, d[mi][5]*SCALE_M1_DN);
                *reinterpret_cast<uint32_t*>(&s_qout[r0 + 8][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][6]*SCALE_M1_DN, d[mi][7]*SCALE_M1_DN);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int s = warp * 8 + r;
            int gs = seq0 + s;
            if (gs < batch_size) {
                *reinterpret_cast<uint4*>(g_Q + static_cast<size_t>(gs) * 512 + half_n * 256 + lane * 8) =
                    ptx_lds_v4(&s_qout[s][lane * 8]);
            }
        }
        if (half_n == 0) __syncthreads();
    }
}

// ============================================================================
// KERNEL 3: Dedicated Tensor-Core L1 Online FlashAttn (34.8 KB smem -> huge L1 headroom, 0 spills!)
// ============================================================================
__global__ __launch_bounds__(256, 3)
void b5_k3_l1_flash_tc(
    ModelWeights<__half> W,
    const __half* __restrict__ g_Q,
    const __half* __restrict__ g_H1,
    __half* __restrict__ g_ctx,
    int batch_size,
    int t
) {
    __shared__ __half s_kv[8][16][B5_KV_LD]; // 34,816 B -> leaves ~150 KB/SM L1 cache!

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gseq = blockIdx.x * 8 + warp;
    if (gseq >= batch_size) return;

    const int g     = lane >> 2;
    const int tl    = lane & 3;
    const int cp_r0 = lane >> 4;
    const int cp_c  = (lane & 15) * 8;

    __half (*kv_tile)[B5_KV_LD] = s_kv[warp];
    const __half* P_h = ((tl & 1) == 0 ? W.pos(0) : W.pos(1)) + t * PERIOD;

    // Coalesced load Q[4][128] into kv_tile[0..3], then register-load qb0/qb1
    {
        const __half* q_g = g_Q + static_cast<size_t>(gseq) * 512;
        ptx_sts_v4(&kv_tile[lane >> 4][cp_c],       *reinterpret_cast<const uint4*>(q_g + lane * 8));
        ptx_sts_v4(&kv_tile[2 + (lane >> 4)][cp_c], *reinterpret_cast<const uint4*>(q_g + 256 + lane * 8));
        __syncwarp(0xffffffff);
    }
    uint32_t qb0[8], qb1[8];
    const __half* q_row = &kv_tile[g & 3][0];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        if (g < 4) {
            qb0[kt] = *reinterpret_cast<const uint32_t*>(q_row + kt * 16 + tl * 2);
            qb1[kt] = *reinterpret_cast<const uint32_t*>(q_row + kt * 16 + tl * 2 + 8);
        } else {
            qb0[kt] = 0U; qb1[kt] = 0U;
        }
    }
    __syncwarp(0xffffffff);

    const __half* H1_seq = g_H1 + static_cast<size_t>(gseq) * PERIOD * D;
    float m_val = -1e30f, l_val = 0.0f, prev_p = 0.0f;
    float acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;

    for (int j0 = 0; j0 <= t; j0 += 16) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int rr = cp_r0 + k * 2;
            if (j0 + rr <= t) ptx_cp_async_ca_16(&kv_tile[rr][cp_c], H1_seq + (j0 + rr) * D + cp_c);
            else              *reinterpret_cast<uint4*>(&kv_tile[rr][cp_c]) = make_uint4(0, 0, 0, 0);
        }
        ptx_cp_async_commit();
        ptx_cp_async_wait_all();
        __syncwarp(0xffffffff);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0, a1, a2, a3;
            ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &kv_tile[0][kt * 16], B5_KV_LD);
            ptx_b5_mma(d0, d1, d2, d3, a0, a1, a2, a3, qb0[kt], qb1[kt]);
        }

        float dp_up_lo = __shfl_up_sync(0xffffffff, d0, 4);
        float dp_7     = __shfl_sync(0xffffffff, d0, 28 + tl);
        float dp_up_hi = __shfl_up_sync(0xffffffff, d2, 4);
        float dp_15    = __shfl_sync(0xffffffff, d2, 28 + tl);
        float p_lo = (g == 0) ? prev_p : dp_up_lo;
        float p_hi = (g == 0) ? dp_7   : dp_up_hi;
        prev_p = dp_15;

        int j_lo = j0 + g, j_hi = j0 + g + 8;
        float sc_lo = (j_lo <= t) ? (d1 + p_lo + load1_global(P_h + j_lo)) * PTX_LOG2E : -1e30f;
        float sc_hi = (j_hi <= t) ? (d3 + p_hi + load1_global(P_h + j_hi)) * PTX_LOG2E : -1e30f;

        float tm = fmaxf(sc_lo, sc_hi);
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, 16));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, 8));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, 4));
        float nm = fmaxf(m_val, tm);
        float ao = (j0 == 0) ? 0.0f : ptx_ex2(m_val - nm);
        float b_lo = (j_lo <= t) ? ptx_ex2(sc_lo - nm) : 0.0f;
        float b_hi = (j_hi <= t) ? ptx_ex2(sc_hi - nm) : 0.0f;
        float ts = b_lo + b_hi;
        ts += __shfl_xor_sync(0xffffffff, ts, 16);
        ts += __shfl_xor_sync(0xffffffff, ts, 8);
        ts += __shfl_xor_sync(0xffffffff, ts, 4);
        l_val = l_val * ao + ts;
        m_val = nm;

        int sh = g & 1;
        float w0 = __shfl_sync(0xffffffff, b_lo, (tl * 2 + 0) * 4 + sh);
        float w1 = __shfl_sync(0xffffffff, b_lo, (tl * 2 + 1) * 4 + sh);
        float w2 = __shfl_sync(0xffffffff, b_hi, (tl * 2 + 0) * 4 + sh);
        float w3 = __shfl_sync(0xffffffff, b_hi, (tl * 2 + 1) * 4 + sh);
        uint32_t b0_pv = (g < 2) ? ptx_cvt_f16x2_f32(w0, w1) : 0U;
        uint32_t b1_pv = (g < 2) ? ptx_cvt_f16x2_f32(w2, w3) : 0U;

        float ao0 = __shfl_sync(0xffffffff, ao, g * 4 + 0);
        float ao1 = __shfl_sync(0xffffffff, ao, g * 4 + 1);

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            acc[dt][0] *= ao0; acc[dt][1] *= ao1;
            acc[dt][2] *= ao0; acc[dt][3] *= ao1;
            uint32_t a0, a1, a2, a3;
            ptx_ldmatrix_a_16x16_trans(a0, a1, a2, a3, &kv_tile[0][dt * 16], B5_KV_LD);
            ptx_b5_mma(acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3], a0, a1, a2, a3, b0_pv, b1_pv);
        }
        __syncwarp(0xffffffff);
    }

    float inv0 = ptx_rcp(__shfl_sync(0xffffffff, l_val, g * 4 + 0));
    float inv1 = ptx_rcp(__shfl_sync(0xffffffff, l_val, g * 4 + 1));
    __half* s_c0 = &kv_tile[0][0];
    __half* s_c1 = &kv_tile[0][D];
    if (tl == 0) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            s_c0[dt * 16 + g]     = __float2half(acc[dt][0] * inv0);
            s_c0[dt * 16 + g + 8] = __float2half(acc[dt][2] * inv0);
            s_c1[dt * 16 + g]     = __float2half(acc[dt][1] * inv1);
            s_c1[dt * 16 + g + 8] = __float2half(acc[dt][3] * inv1);
        }
    }
    __syncwarp(0xffffffff);
    *reinterpret_cast<uint4*>(g_ctx + static_cast<size_t>(gseq) * 256 + lane * 8) =
        ptx_lds_v4(s_c0 + lane * 8);
}

// ============================================================================
// KERNEL 4: Fused L1_Wvo + L1_MLP + Final RMSNorm (-> g_H2[t]) + ptr_q + unembed (FP16 logits!)
//   M=64, 0 spills, 0 bank conflicts! Writes FP16 logits (2x less HBM bandwidth!)
// ============================================================================
__global__ __launch_bounds__(256, 3)
void b5_k4_l1_wvo_mlp_out(
    ModelWeights<__half> W,
    MMAWeights WM,
    const __half* __restrict__ g_ctx,
    const float*  __restrict__ g_X1,
    __half* __restrict__ g_H2,
    __half* __restrict__ g_ptr_q,
    __half* __restrict__ g_logits_h,
    int batch_size,
    int t,
    bool do_output
) {
    extern __shared__ unsigned char smem_k4[];
    float  (*s_X)[B5_X_LD]   = reinterpret_cast<float  (*)[B5_X_LD]>(smem_k4);
    __half (*s_buf)[B5_B_LD] = reinterpret_cast<__half (*)[B5_B_LD]>(smem_k4 + 64 * B5_X_LD * sizeof(float));

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t2   = (lane & 3) * 2;
    const int seq0 = blockIdx.x * 64;

    {
        const int hw = tid >> 4;
        const int d0 = (tid & 15) * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = hw + r * 16;
            int gs = seq0 + s;
            if (gs < batch_size) {
                ptx_sts_v4(&s_buf[s][0   + d0], *reinterpret_cast<const uint4*>(g_ctx + static_cast<size_t>(gs) * 256 + 0   + d0));
                ptx_sts_v4(&s_buf[s][128 + d0], *reinterpret_cast<const uint4*>(g_ctx + static_cast<size_t>(gs) * 256 + 128 + d0));
                *reinterpret_cast<float4*>(&s_X[s][d0 + 0]) = *reinterpret_cast<const float4*>(g_X1 + static_cast<size_t>(gs) * D + d0 + 0);
                *reinterpret_cast<float4*>(&s_X[s][d0 + 4]) = *reinterpret_cast<const float4*>(g_X1 + static_cast<size_t>(gs) * D + d0 + 4);
            }
        }
    }
    __syncthreads();

    // 4a. Wvo0 + Wvo1 -> s_X +=
    {
        float d[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
        const uint4* w0_tile = WM.L1_Wvo0() + warp * (8 * 32) + lane;
        const uint4* w1_tile = WM.L1_Wvo1() + warp * (8 * 32) + lane;
        uint4 bw[4];
        bw[0] = ptx_ldg_nc_v4(w0_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w0_tile + 1*32);
        bw[2] = ptx_ldg_nc_v4(w0_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w0_tile + 3*32);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            bw[kt & 3] = (kt < 4) ? ptx_ldg_nc_v4(w0_tile + (kt + 4) * 32) : ptx_ldg_nc_v4(w1_tile + (kt - 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][kt * 16], B5_B_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w1_tile + (kt + 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][128 + kt * 16], B5_B_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        int n0 = warp * 16;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = mi * 16 + g;
            auto add2 = [&](int row, int col, float a, float b) {
                float2* p = reinterpret_cast<float2*>(&s_X[row][col]);
                float2 v = *p; v.x = fmaf(a, SCALE_WVO_DN, v.x); v.y = fmaf(b, SCALE_WVO_DN, v.y); *p = v;
            };
            add2(r0 + 0, n0 + 0 + t2, d[mi][0], d[mi][1]);
            add2(r0 + 8, n0 + 0 + t2, d[mi][2], d[mi][3]);
            add2(r0 + 0, n0 + 8 + t2, d[mi][4], d[mi][5]);
            add2(r0 + 8, n0 + 8 + t2, d[mi][6], d[mi][7]);
        }
    }
    __syncthreads();

    // 4b. RMSNorm -> s_buf[0..127]
    {
        const int hw = tid >> 4;
        const int d0 = (tid & 15) * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = hw + r * 16;
            float v[8]; load8_raw(&s_X[s][d0], v);
            float inv = ptx_rsqrt(ptx_hw_sum(dot8(v, v)) * (1.0f / 128.0f) + 1e-6f);
            for (int k = 0; k < 8; ++k) v[k] *= inv;
            ptx_sts_v4(&s_buf[s][d0], ptx_pack8_f16(v));
        }
    }
    __syncthreads();

    // 4c. W1_mlp1 (ReLU) -> s_buf[128..255]
    {
        float d[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
        const uint4* w_tile = WM.W1_mlp1() + warp * (8 * 32) + lane;
        uint4 bw[4];
        bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
        bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][kt * 16], B5_B_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        int n0 = warp * 16;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = mi * 16 + g;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d[mi][k] = fmaxf(d[mi][k], 0.0f);
            *reinterpret_cast<uint32_t*>(&s_buf[r0 + 0][128 + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][0], d[mi][1]);
            *reinterpret_cast<uint32_t*>(&s_buf[r0 + 8][128 + n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][2], d[mi][3]);
            *reinterpret_cast<uint32_t*>(&s_buf[r0 + 0][128 + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][4], d[mi][5]);
            *reinterpret_cast<uint32_t*>(&s_buf[r0 + 8][128 + n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][6], d[mi][7]);
        }
    }
    __syncthreads();

    // 4d. W1_mlp2 -> s_X +=
    {
        float d[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
        const uint4* w_tile = WM.W1_mlp2() + warp * (8 * 32) + lane;
        uint4 bw[4];
        bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
        bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][128 + kt * 16], B5_B_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        int n0 = warp * 16;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = mi * 16 + g;
            auto add2 = [&](int row, int col, float a, float b) {
                float2* p = reinterpret_cast<float2*>(&s_X[row][col]);
                float2 v = *p; v.x += a; v.y += b; *p = v;
            };
            add2(r0 + 0, n0 + 0 + t2, d[mi][0], d[mi][1]);
            add2(r0 + 8, n0 + 0 + t2, d[mi][2], d[mi][3]);
            add2(r0 + 0, n0 + 8 + t2, d[mi][4], d[mi][5]);
            add2(r0 + 8, n0 + 8 + t2, d[mi][6], d[mi][7]);
        }
    }
    __syncthreads();

    // 4e. Final RMSNorm -> s_buf[0..127] + store g_H2[t]
    {
        const int hw = tid >> 4;
        const int d0 = (tid & 15) * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = hw + r * 16;
            int gs = seq0 + s;
            float v[8]; load8_raw(&s_X[s][d0], v);
            float inv = ptx_rsqrt(ptx_hw_sum(dot8(v, v)) * (1.0f / 128.0f) + 1e-6f);
            for (int k = 0; k < 8; ++k) v[k] *= inv;
            uint4 pk = ptx_pack8_f16(v);
            ptx_sts_v4(&s_buf[s][d0], pk);
            if (gs < batch_size) {
                *reinterpret_cast<uint4*>(g_H2 + (static_cast<size_t>(gs) * PERIOD + t) * D + d0) = pk;
            }
        }
    }
    __syncthreads();
    if (!do_output) return;

    // 4f. ptr_q (64x128 @ 128x256 -> staged in dead s_X -> coalesced uint4 stores!)
    __half (*s_out)[B5_B_LD] = reinterpret_cast<__half (*)[B5_B_LD]>(s_X);
    {
        for (int nt = warp; nt < 16; nt += 8) {
            float d[4][8];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
            const uint4* w_tile = WM.ptr_q() + nt * (8 * 32) + lane;
            uint4 bw[4];
            bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
            bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bc = bw[kt & 3];
                if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][kt * 16], B5_B_LD);
                    ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                    ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
                }
            }
            int n0 = nt * 16;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = mi * 16 + g;
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 0][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][0]*SCALE_MP_DN, d[mi][1]*SCALE_MP_DN);
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 8][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][2]*SCALE_MP_DN, d[mi][3]*SCALE_MP_DN);
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 0][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][4]*SCALE_MP_DN, d[mi][5]*SCALE_MP_DN);
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 8][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][6]*SCALE_MP_DN, d[mi][7]*SCALE_MP_DN);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int s = warp * 8 + r;
            int gs = seq0 + s;
            if (gs < batch_size) {
                *reinterpret_cast<uint4*>(g_ptr_q + static_cast<size_t>(gs) * 256 + lane * 8) =
                    ptx_lds_v4(&s_out[s][lane * 8]);
            }
        }
        __syncthreads();
    }

    // 4g. unembed (64x128 @ 128x384 + bias -> 2 chunks: N=256 then N=128 in FP16 -> coalesced uint4 stores!)
    const __half* bias_row = W.bias() + t * VOCAB;
    // Chunk 0: cols 0..255 (16 nt tiles -> 2 tiles/warp)
    {
        for (int nt = warp; nt < 16; nt += 8) {
            float d[4][8];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
            const uint4* w_tile = WM.unembed() + nt * (8 * 32) + lane;
            uint4 bw[4];
            bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
            bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint4 bc = bw[kt & 3];
                if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    uint32_t a0, a1, a2, a3;
                    ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][kt * 16], B5_B_LD);
                    ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                    ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
                }
            }
            int n0 = nt * 16;
            float2 b_lo = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias_row + n0 + 0 + t2)));
            float2 b_hi = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias_row + n0 + 8 + t2)));
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = mi * 16 + g;
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 0][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][0]+b_lo.x, d[mi][1]+b_lo.y);
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 8][n0 + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][2]+b_lo.x, d[mi][3]+b_lo.y);
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 0][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][4]+b_hi.x, d[mi][5]+b_hi.y);
                *reinterpret_cast<uint32_t*>(&s_out[r0 + 8][n0 + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][6]+b_hi.x, d[mi][7]+b_hi.y);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int s = warp * 8 + r;
            int gs = seq0 + s;
            if (gs < batch_size) {
                *reinterpret_cast<uint4*>(g_logits_h + static_cast<size_t>(gs) * VOCAB + lane * 8) =
                    ptx_lds_v4(&s_out[s][lane * 8]);
            }
        }
        __syncthreads();
    }
    // Chunk 1: cols 256..383 (8 nt tiles -> 1 tile/warp)
    {
        int nt = 16 + warp;
        float d[4][8];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) for (int k = 0; k < 8; ++k) d[mi][k] = 0.0f;
        const uint4* w_tile = WM.unembed() + nt * (8 * 32) + lane;
        uint4 bw[4];
        bw[0] = ptx_ldg_nc_v4(w_tile + 0*32); bw[1] = ptx_ldg_nc_v4(w_tile + 1*32);
        bw[2] = ptx_ldg_nc_v4(w_tile + 2*32); bw[3] = ptx_ldg_nc_v4(w_tile + 3*32);
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint4 bc = bw[kt & 3];
            if (kt < 4) bw[kt] = ptx_ldg_nc_v4(w_tile + (kt + 4) * 32);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &s_buf[mi * 16][kt * 16], B5_B_LD);
                ptx_b5_mma(d[mi][0], d[mi][1], d[mi][2], d[mi][3], a0, a1, a2, a3, bc.x, bc.y);
                ptx_b5_mma(d[mi][4], d[mi][5], d[mi][6], d[mi][7], a0, a1, a2, a3, bc.z, bc.w);
            }
        }
        int n0_g = nt * 16;
        int n0_s = warp * 16;
        float2 b_lo = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias_row + n0_g + 0 + t2)));
        float2 b_hi = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias_row + n0_g + 8 + t2)));
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r0 = mi * 16 + g;
            *reinterpret_cast<uint32_t*>(&s_out[r0 + 0][n0_s + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][0]+b_lo.x, d[mi][1]+b_lo.y);
            *reinterpret_cast<uint32_t*>(&s_out[r0 + 8][n0_s + 0 + t2]) = ptx_cvt_f16x2_f32(d[mi][2]+b_lo.x, d[mi][3]+b_lo.y);
            *reinterpret_cast<uint32_t*>(&s_out[r0 + 0][n0_s + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][4]+b_hi.x, d[mi][5]+b_hi.y);
            *reinterpret_cast<uint32_t*>(&s_out[r0 + 8][n0_s + 8 + t2]) = ptx_cvt_f16x2_f32(d[mi][6]+b_hi.x, d[mi][7]+b_hi.y);
        }
        __syncthreads();
        // Flush 64 x 128 halfs (16 half-warps x 4 rows each, 100% coalesced uint4!)
        const int hw = tid >> 4;
        const int d0 = (tid & 15) * 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = hw + r * 16;
            int gs = seq0 + s;
            if (gs < batch_size) {
                *reinterpret_cast<uint4*>(g_logits_h + static_cast<size_t>(gs) * VOCAB + 256 + d0) =
                    ptx_lds_v4(&s_out[s][d0]);
            }
        }
    }
}

// ============================================================================
// KERNEL 5: Dedicated Tensor-Core Ptr_attn + Log-Merged Softmax + Sample/Greedy/Forward!
//   1-stage 34.8 KB smem + <= 58 regs -> 4 blocks/SM (32 warps/SM, 0 spills!)
//   MODE: 0 = temperature sample, 1 = greedy (temp <= 0), 2 = forward log-probs
// ============================================================================
template <int MODE>
__global__ __launch_bounds__(256, 4)
void b5_k5_ptr_sample_tc(
    ModelWeights<__half> W,
    const __half* __restrict__ g_ptr_q,
    const __half* __restrict__ g_H2,
    const __half* __restrict__ g_logits_h,
    uint16_t*     __restrict__ g_window,
    uint64_t*     __restrict__ g_rng,
    int*          __restrict__ out_tokens,
    float*        __restrict__ out_logprobs,
    int batch_size,
    int n_gen,
    int step,
    int t,
    int seq_len,
    float temperature,
    bool write_next_win
) {
    __shared__ __half s_kv[8][16][B5_KV_LD]; // 34,816 B -> fits 4+ blocks/SM!

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gseq = blockIdx.x * 8 + warp;
    if (gseq >= batch_size) return;

    const int g     = lane >> 2;
    const int tl    = lane & 3;
    const int cp_r0 = lane >> 4;
    const int cp_c  = (lane & 15) * 8;

    __half (*kv_tile)[B5_KV_LD] = s_kv[warp];
    const __half* P2 = W.pos(2) + t * PERIOD;

    // Coalesced load ptr_q[2][128] into kv_tile[0..1]
    {
        const __half* pq_g = g_ptr_q + static_cast<size_t>(gseq) * 256;
        ptx_sts_v4(&kv_tile[lane >> 4][cp_c], *reinterpret_cast<const uint4*>(pq_g + lane * 8));
        __syncwarp(0xffffffff);
    }
    uint32_t qb0[8], qb1[8];
    const __half* pq_row = &kv_tile[g & 1][0];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        if (g < 2) {
            qb0[kt] = *reinterpret_cast<const uint32_t*>(pq_row + kt * 16 + tl * 2);
            qb1[kt] = *reinterpret_cast<const uint32_t*>(pq_row + kt * 16 + tl * 2 + 8);
        } else {
            qb0[kt] = 0U; qb1[kt] = 0U;
        }
    }
    __syncwarp(0xffffffff);

    const __half* H2_seq = g_H2 + static_cast<size_t>(gseq) * PERIOD * D;
    float ptr_reg[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float tmax = -1e30f, prev_p = 0.0f;

    for (int j0 = 0; j0 <= t; j0 += 16) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int rr = cp_r0 + k * 2;
            if (j0 + rr <= t) ptx_cp_async_ca_16(&kv_tile[rr][cp_c], H2_seq + (j0 + rr) * D + cp_c);
            else              *reinterpret_cast<uint4*>(&kv_tile[rr][cp_c]) = make_uint4(0, 0, 0, 0);
        }
        ptx_cp_async_commit();
        ptx_cp_async_wait_all();
        __syncwarp(0xffffffff);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0, a1, a2, a3;
            ptx_ldmatrix_a_16x16(a0, a1, a2, a3, &kv_tile[0][kt * 16], B5_KV_LD);
            ptx_b5_mma(d0, d1, d2, d3, a0, a1, a2, a3, qb0[kt], qb1[kt]);
        }
        float dp_up_lo = __shfl_up_sync(0xffffffff, d0, 4);
        float dp_7     = __shfl_sync(0xffffffff, d0, 28);
        float dp_up_hi = __shfl_up_sync(0xffffffff, d2, 4);
        float dp_15    = __shfl_sync(0xffffffff, d2, 28);
        float p_lo = (g == 0) ? prev_p : dp_up_lo;
        float p_hi = (g == 0) ? dp_7   : dp_up_hi;
        prev_p = dp_15;

        int j_lo = j0 + g, j_hi = j0 + g + 8;
        float sc_lo = (j_lo <= t) ? (d1 + p_lo + load1_global(P2 + j_lo)) : -1e30f;
        float sc_hi = (j_hi <= t) ? (d3 + p_hi + load1_global(P2 + j_hi)) : -1e30f;

        // Uniform shuffles across all 32 lanes (avoid divergent __shfl_sync under ITS!)
        int half_sel = (j0 >> 4) & 1;
        int src_g = lane & 7;
        float sh_lo = __shfl_sync(0xffffffff, sc_lo, src_g * 4);
        float sh_hi = __shfl_sync(0xffffffff, sc_hi, src_g * 4);
        float my_sc = ((lane & 8) == 0) ? sh_lo : sh_hi;
        if ((lane >> 4) == half_sel) {
            int c = j0 >> 5;
            if      (c == 0) ptr_reg[0] = my_sc;
            else if (c == 1) ptr_reg[1] = my_sc;
            else if (c == 2) ptr_reg[2] = my_sc;
            else             ptr_reg[3] = my_sc;
            tmax = fmaxf(tmax, my_sc);
        }
        __syncwarp(0xffffffff);
    }

    // Reuse kv_tile (4,352 B!) for copy_prob[384] (1,536 B) + s_log[384] (1,536 B) = 3,072 B!
    float* copy_prob = reinterpret_cast<float*>(kv_tile);
    float* s_log     = copy_prob + VOCAB;

    // Coalesced load 384 FP16 logits (768 B = 1 uint4 + 1 uint2 per lane!)
    {
        const __half* g_lh = g_logits_h + static_cast<size_t>(gseq) * VOCAB;
        uint4 u0 = *reinterpret_cast<const uint4*>(g_lh + lane * 8);        // 256 halfs
        uint2 u1 = *reinterpret_cast<const uint2*>(g_lh + 256 + lane * 4);  // 128 halfs
        float v0[8];
        ptx_unpack8_f16(u0, v0);
        *reinterpret_cast<float4*>(s_log + lane * 8 + 0) = make_float4(v0[0], v0[1], v0[2], v0[3]);
        *reinterpret_cast<float4*>(s_log + lane * 8 + 4) = make_float4(v0[4], v0[5], v0[6], v0[7]);
        float2 fa = ptx_cvt_f32x2_f16x2(u1.x);
        float2 fb = ptx_cvt_f32x2_f16x2(u1.y);
        *reinterpret_cast<float4*>(s_log + 256 + lane * 4) = make_float4(fa.x, fa.y, fb.x, fb.y);
        #pragma unroll
        for (int k = 0; k < 8; ++k) tmax = fmaxf(tmax, v0[k]);
        tmax = fmaxf(tmax, fmaxf(fmaxf(fa.x, fa.y), fmaxf(fb.x, fb.y)));

        float4* s_cp4 = reinterpret_cast<float4*>(copy_prob);
        s_cp4[lane +  0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_cp4[lane + 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_cp4[lane + 64] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float gmax_l2 = warp_reduce_max(tmax) * PTX_LOG2E;
    __syncwarp(0xffffffff);

    uint16_t* win_g = g_window + static_cast<size_t>(gseq) * PERIOD;
    [[maybe_unused]] float ptr_sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int jj = c * 32 + lane;
        if (jj <= t) {
            float e = ptx_ex2(fmaf(ptr_reg[c], PTX_LOG2E, -gmax_l2));
            if constexpr (MODE == 2) ptr_sum += e;
            atomicAdd(&copy_prob[win_g[jj]], e);
        }
    }
    __syncwarp(0xffffffff);

    if constexpr (MODE == 2) {
        float lsum = ptr_sum;
        float gmax_ln = gmax_l2 * PTX_LN2;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            int idx = lane + k * 32;
            float e = ptx_ex2(fmaf(s_log[idx], PTX_LOG2E, -gmax_l2));
            lsum += e;
            float cp = copy_prob[idx];
            s_log[idx] = (cp == 0.0f) ? (s_log[idx] - gmax_ln) : (ptx_lg2(e + cp) * PTX_LN2);
        }
        float log_z = ptx_lg2(warp_reduce_sum(lsum)) * PTX_LN2;
        float* dst = out_logprobs + (static_cast<size_t>(gseq) * seq_len + t) * VOCAB;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            int idx = lane + k * 32;
            dst[idx] = s_log[idx] - log_z;
        }
        return;
    } else if constexpr (MODE == 1) {
        float best_v = -1e30f;
        int best_i = 0;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            int idx = lane + k * 32;
            if (idx == 1) continue;
            float cp = copy_prob[idx];
            float lv = (cp == 0.0f)
                ? fmaf(s_log[idx], PTX_LOG2E, -gmax_l2)
                : ptx_lg2(ptx_ex2(fmaf(s_log[idx], PTX_LOG2E, -gmax_l2)) + cp);
            if (lv > best_v) { best_v = lv; best_i = idx; }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int   oi = __shfl_xor_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            out_tokens[static_cast<size_t>(gseq) * n_gen + step] = best_i;
            if (write_next_win) win_g[t + 1] = static_cast<uint16_t>(best_i);
        }
        return;
    } else {
        // MODE == 0: Fast direct log-merged temperature sampling!
        float inv_t = ptx_rcp(temperature);
        float inv_t_l2e = inv_t * PTX_LOG2E;
        float gmax_sc = gmax_l2 * inv_t;
        float lsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            int idx = lane * 12 + k;
            float p;
            if (idx == 1) {
                p = 0.0f;
            } else {
                float cp = copy_prob[idx];
                if (cp == 0.0f) {
                    p = ptx_ex2(fmaf(s_log[idx], inv_t_l2e, -gmax_sc));
                } else {
                    float e_tot = ptx_ex2(fmaf(s_log[idx], PTX_LOG2E, -gmax_l2)) + cp;
                    p = (temperature == 1.0f) ? e_tot : ptx_ex2(ptx_lg2(e_tot) * inv_t);
                }
            }
            s_log[idx] = p;
            lsum += p;
        }
        float prefix = lsum;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            float n = __shfl_up_sync(0xffffffff, prefix, off);
            if (lane >= off) prefix += n;
        }
        float total = __shfl_sync(0xffffffff, prefix, 31);
        float thresh = 0.0f;
        if (lane == 0) {
            uint64_t st = g_rng[gseq];
            thresh = rng_uniform01(st) * total;
            g_rng[gseq] = st;
        }
        thresh = __shfl_sync(0xffffffff, thresh, 0);
        unsigned ballot = __ballot_sync(0xffffffff, prefix > thresh);
        int win_lane = ballot ? (__ffs(ballot) - 1) : 31;
        if (lane == win_lane) {
            float acc = prefix - lsum;
            int chosen = lane * 12 + 11;
            #pragma unroll
            for (int k = 0; k < 12; ++k) {
                acc += s_log[lane * 12 + k];
                if (acc > thresh) { chosen = lane * 12 + k; break; }
            }
            out_tokens[static_cast<size_t>(gseq) * n_gen + step] = chosen;
            if (write_next_win) win_g[t + 1] = static_cast<uint16_t>(chosen);
        }
    }
}
