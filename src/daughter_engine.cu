#define DAUGHTER_EXPORTS
#include "daughter_engine.h"
#include "daughter_common.cuh"
#include "tc_megakernel.cuh"
#include "coop_b1_kernel.cuh"
#include "fp16_1024_kernel.cuh"
#include "ptx_primitives.cuh"
#include "ptx_tc_megakernel.cuh"
#include "ptx_b1_megakernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Upgraded 512-Thread (32 half-warps = 16 warps) 1-Block-Per-Sequence Megakernel
//   - 4 warps per SM warp scheduler -> saturates L2 memory-level parallelism
//   - 4-way unrolled 128-bit weight loads (LDG.128)
//   - Parallel Head 0 + Head 1 execution in L0 V-sum, L1 H1-dots, and L1 ctx-sum
//   - Batched K=8 window-reset & prompt prefill (8x less weight traffic on 128->64 reset!)
// ============================================================================
static constexpr int BLOCK_THREADS = 512; // 32 half-warps = 16 warps

struct BlockWorkspace {
    float partial[2][16][D];  // 16 KB (reused for L0 V-sum, L1 ctx, K=8 prefill, and logits/prob)
    float x[D];               // 512 B
    float h[D];               // 512 B
    float act[D];             // 512 B
    float ctx0[D];            // 512 B
    float ctx1[D];            // 512 B
    float q[4][D];            // 2048 B
    float c[2][PERIOD];       // 1024 B
    float p[2][PERIOD];       // 1024 B
    float a[2][PERIOD];       // 1024 B
    float red[32];            // 128 B (16 warps max + 16 scratch)
    int   window[PERIOD];     // 512 B
    int   sampled_tok;        // 4 B
};

// ============================================================================
// Device helper: RMSNorm x[128] -> h[128] (and optionally store into cache row)
// ============================================================================
template <typename KV_T>
__device__ __forceinline__ void rms_norm_and_store(
    const float* __restrict__ s_x,
    float* __restrict__ s_h,
    KV_T* __restrict__ kv_row
) {
    int tid = threadIdx.x;
    if (tid < 32) {
        float4 v = *reinterpret_cast<const float4*>(s_x + tid * 4);
        float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        sq = warp_reduce_sum(sq);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
        float4 o = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        *reinterpret_cast<float4*>(s_h + tid * 4) = o;
        if (kv_row != nullptr) {
            if constexpr (sizeof(KV_T) == 2) {
                __half2* dst = reinterpret_cast<__half2*>(kv_row) + tid * 2;
                dst[0] = __float22half2_rn(make_float2(o.x, o.y));
                dst[1] = __float22half2_rn(make_float2(o.z, o.w));
            } else {
                *reinterpret_cast<float4*>(kv_row + tid * 4) = o;
            }
        }
    }
    __syncthreads();
}

// ============================================================================
// Device helper: 2-head softmax over 0..t (threads 0..255 active, all 512 sync!)
//   Uses separate s_red[0..7] (max) and s_red[8..15] (sum) -> zero WAR race!
// ============================================================================
__device__ __forceinline__ void two_head_softmax_512(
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
        float hmax = fmaxf(fmaxf(s_red[head * 4 + 0], s_red[head * 4 + 1]),
                           fmaxf(s_red[head * 4 + 2], s_red[head * 4 + 3]));
        e = (j <= t) ? expf(v - hmax) : 0.0f;
        float wsum = warp_reduce_sum(e);
        if (wlane == 0) s_red[8 + head * 4 + w_in_h] = wsum;
    }
    __syncthreads();

    if (tid < 256) {
        float hsum = s_red[8 + head * 4 + 0] + s_red[8 + head * 4 + 1]
                   + s_red[8 + head * 4 + 2] + s_red[8 + head * 4 + 3];
        if (j <= t) out_a[head][j] = e / hsum;
    }
    __syncthreads();
}

// ============================================================================
// Device helper: Batched multi-token KV prefill for t = 0 .. T_pre - 1
//   Reuses every weight matrix across K = 8 tokens (Layer 0) and K = 4 tokens (Layer 1)!
//   Cuts 128->64 window-reset weight traffic by ~6x with ZERO extra shared memory!
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16_W>
__device__ __forceinline__ void prefill_batched(
    const ModelWeights<W_T>& W,
    BlockWorkspace& ws,
    KV_T* __restrict__ H1_base,
    KV_T* __restrict__ H2_base,
    int T_pre
) {
    const int tid = threadIdx.x;
    const int hw  = tid >> 4;   // 0..31
    const int hl  = tid & 15;   // 0..15
    const int d0  = hl * 8;

    // ------------------------------------------------------------------------
    // PHASE A: Layer 0 for all t = 0 .. T_pre-1 in chunks of K = 8
    //   Stores H1[t] = rms_norm(X1[t]), and temporarily stores X1[t] in H2[t]
    //   (H2 is completely unused until Layer 1 finishes!)
    // ------------------------------------------------------------------------
    for (int t0 = 0; t0 < T_pre; t0 += 8) {
        int k_cnt = (T_pre - t0 < 8) ? (T_pre - t0) : 8;

        // A1: Layer 0 Attention for each k = 0..k_cnt-1
        //   Store X0[k] in ws.partial[0][k], H0_norm[k] in ws.partial[1][k]
        //   Use ws.partial[0][8..15] (Head 0) and ws.partial[1][8..15] (Head 1) for 8-hw V-sum!
        for (int k = 0; k < k_cnt; ++k) {
            int t = t0 + k;
            int tok_t = ws.window[t];
            float score = -1e30f;
            if (tid < 256) {
                int head = tid >> 7;
                int j = tid & 127;
                if (j <= t) {
                    int tok_j = ws.window[j];
                    score = load1_global(W.S_curr(head) + tok_t * VOCAB + tok_j)
                          + load1_global(W.pos(head) + t * PERIOD + j);
                    if (j > 0) score += load1_global(W.S_prev(head) + tok_t * VOCAB + ws.window[j - 1]);
                }
            }
            two_head_softmax_512(score, t, ws.red, ws.a);

            // 16 half-warps (0..7 = head 0, 8..15 = head 1) compute V-sum into partial[head][8 + hw_h]
            if (hw < 16) {
                int head = hw >> 3;      // 0 or 1
                int hw_h = hw & 7;       // 0..7
                const W_T* Vh = W.V(head);
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int jj = hw_h; jj <= t; jj += 8) {
                    int tj = ws.window[jj];
                    float aw = ws.a[head][jj];
                    float vv[8];
                    load8_global(Vh + tj * D + d0, vv);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) acc[m] = fmaf(aw, vv[m], acc[m]);
                }
                *reinterpret_cast<float4*>(&ws.partial[head][8 + hw_h][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
                *reinterpret_cast<float4*>(&ws.partial[head][8 + hw_h][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            }
            __syncthreads();

            if (tid < D) {
                int n_act = (t + 1 < 8) ? (t + 1) : 8;
                float sum = load1_global(W.embed() + tok_t * D + tid);
                for (int h_i = 0; h_i < n_act; ++h_i) {
                    sum += ws.partial[0][8 + h_i][tid] + ws.partial[1][8 + h_i][tid];
                }
                ws.partial[0][k][tid] = sum;
            }
            __syncthreads();
            rms_norm_and_store<KV_T>(ws.partial[0][k], ws.partial[1][k], nullptr);
        }

        // A2: Batched Layer 0 MLP1 (reads W0_mlp1 ONCE for all k_cnt tokens!)
        //   Input: ws.partial[1][0..k_cnt-1], Output (ReLU): ws.partial[0][8..8+k_cnt-1]
        {
            const W_T* W1 = W.W0_mlp1();
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int r = hw + iter * 32;
                float w[8];
                load8_global(W1 + r * D + d0, w);
                for (int k = 0; k < k_cnt; ++k) {
                    float xr[8];
                    load8_raw(ws.partial[1][k] + d0, xr);
                    float s = hw_reduce_sum(dot8(w, xr));
                    if (hl == 0) ws.partial[0][8 + k][r] = fmaxf(s, 0.0f);
                }
            }
            __syncthreads();

            // A3: Batched Layer 0 MLP2 (reads W0_mlp2 ONCE for all k_cnt tokens!)
            //   Adds into ws.partial[0][0..k_cnt-1]
            const W_T* W2 = W.W0_mlp2();
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int r = hw + iter * 32;
                float w[8];
                load8_global(W2 + r * D + d0, w);
                for (int k = 0; k < k_cnt; ++k) {
                    float ar[8];
                    load8_raw(ws.partial[0][8 + k] + d0, ar);
                    float s = hw_reduce_sum(dot8(w, ar));
                    if (hl == 0) ws.partial[0][k][r] += s;
                }
            }
            __syncthreads();
        }

        // A4: Store H1[t0+k] = rms_norm(X1[k]) AND save X1[k] temporarily in H2[t0+k]
        //   (8 half-warps normalize & store all k_cnt tokens in parallel!)
        if (hw < k_cnt) {
            int k = hw;
            int t = t0 + k;
            float v[8];
            load8_raw(ws.partial[0][k] + d0, v);
            // Save X1[k] temporarily into H2_base[t]
            if constexpr (sizeof(KV_T) == 2) {
                store8_half(H2_base + t * D + d0, v);
            } else {
                *reinterpret_cast<float4*>(H2_base + t * D + d0 + 0) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(H2_base + t * D + d0 + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
            float sq = hw_reduce_sum(dot8(v, v));
            float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < 8; ++m) v[m] *= inv_rms;
            if constexpr (sizeof(KV_T) == 2) {
                store8_half(H1_base + t * D + d0, v);
            } else {
                *reinterpret_cast<float4*>(H1_base + t * D + d0 + 0) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(H1_base + t * D + d0 + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // PHASE B: Layer 1 for all t = 0 .. T_pre-1 in chunks of K = 4
    //   Now H1[0..T_pre-1] is 100% populated!
    //   Layout in ws.partial[2][16][D] during each K=4 chunk:
    //     partial[0][0..15]  : Q[0..3][0..3]  (4 tokens × 4 Q-vecs)
    //     partial[1][0..3]   : ctx0[0..3]
    //     partial[1][4..7]   : ctx1[0..3]
    //     partial[1][8..11]  : X1[0..3] (loaded from temporary H2[t0..t0+3])
    //     partial[1][12..15] : Act[0..3] (or H1_norm[0..3])
    // ------------------------------------------------------------------------
    for (int t0 = 0; t0 < T_pre; t0 += 4) {
        int k_cnt = (T_pre - t0 < 4) ? (T_pre - t0) : 4;

        // Load X1[0..k_cnt-1] from temporary H2[t0..t0+k_cnt-1] into partial[1][8..11]
        if (hw < k_cnt) {
            int k = hw;
            float xv[8];
            load8_raw(H2_base + (t0 + k) * D + d0, xv);
            *reinterpret_cast<float4*>(&ws.partial[1][8 + k][d0 + 0]) = make_float4(xv[0], xv[1], xv[2], xv[3]);
            *reinterpret_cast<float4*>(&ws.partial[1][8 + k][d0 + 4]) = make_float4(xv[4], xv[5], xv[6], xv[7]);
        }
        __syncthreads();

        // B1: Batched L1_M (512 rows, reads L1_M ONCE for all k_cnt tokens!)
        {
            const W_T* LM = W.L1_M();
            constexpr float m1_scale = IS_FP16_W ? SCALE_M1_DN : 1.0f;
            #pragma unroll
            for (int iter = 0; iter < 16; ++iter) {
                int r = hw + iter * 32; // 0..511
                int q_idx = r >> 7;     // 0..3
                int col   = r & 127;
                float w[8];
                load8_global(LM + r * D + d0, w);
                for (int k = 0; k < k_cnt; ++k) {
                    float hr[8];
                    load8_raw(H1_base + (t0 + k) * D + d0, hr);
                    float s = hw_reduce_sum(dot8(w, hr)) * m1_scale;
                    if (hl == 0) ws.partial[0][k * 4 + q_idx][col] = s;
                }
            }
            __syncthreads();
        }

        // B2: Layer 1 Attention for each k = 0..k_cnt-1 (parallel Head 0 + Head 1 across 32 half-warps!)
        for (int k = 0; k < k_cnt; ++k) {
            int t = t0 + k;
            // Half-warps 0..15 -> head 0, half-warps 16..31 -> head 1
            int head = hw >> 4;
            int hw_h = hw & 15;
            float qp[8], qc[8];
            load8_raw(ws.partial[0][k * 4 + head * 2 + 0] + d0, qp);
            load8_raw(ws.partial[0][k * 4 + head * 2 + 1] + d0, qc);

            for (int jj = hw_h; jj <= t; jj += 16) {
                float hj[8];
                load8_raw(H1_base + jj * D + d0, hj);
                float dc = hw_reduce_sum(dot8(qc, hj));
                float dp = hw_reduce_sum(dot8(qp, hj));
                if (hl == 0) {
                    ws.c[head][jj] = dc;
                    ws.p[head][jj] = dp;
                }
            }
            __syncthreads();

            float score = -1e30f;
            if (tid < 256) {
                int h = tid >> 7;
                int j = tid & 127;
                if (j <= t) {
                    score = ws.c[h][j] + ((j > 0) ? ws.p[h][j - 1] : 0.0f)
                          + load1_global(W.pos(h) + t * PERIOD + j);
                }
            }
            two_head_softmax_512(score, t, ws.red, ws.a);

            // Compute ctx0[k] (threads 0..127) and ctx1[k] (threads 128..255) directly in registers!
            // (t <= 63 during 128->64 reset, zero partial buffer needed!)
            if (tid < 256) {
                int h = tid >> 7;
                int d = tid & 127;
                float acc = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    float hj_d;
                    if constexpr (sizeof(KV_T) == 2) hj_d = __half2float(H1_base[j * D + d]);
                    else                             hj_d = H1_base[j * D + d];
                    acc = fmaf(ws.a[h][j], hj_d, acc);
                }
                ws.partial[1][h * 4 + k][d] = acc;
            }
            __syncthreads();
        }

        // B3: Batched L1_Wvo (reads W1_vo0 and W1_vo1 ONCE for all k_cnt tokens!)
        {
            const W_T* Wvo0 = W.L1_Wvo();
            const W_T* Wvo1 = W.L1_Wvo() + 128 * D;
            constexpr float wvo_scale = IS_FP16_W ? SCALE_WVO_DN : 1.0f;
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int r = hw + iter * 32;
                float w0[8], w1[8];
                load8_global(Wvo0 + r * D + d0, w0);
                load8_global(Wvo1 + r * D + d0, w1);
                for (int k = 0; k < k_cnt; ++k) {
                    float c0r[8], c1r[8];
                    load8_raw(ws.partial[1][0 + k] + d0, c0r);
                    load8_raw(ws.partial[1][4 + k] + d0, c1r);
                    float s = hw_reduce_sum(dot8(w0, c0r) + dot8(w1, c1r)) * wvo_scale;
                    if (hl == 0) ws.partial[1][8 + k][r] += s;
                }
            }
            __syncthreads();
        }

        // B4: RMSNorm X1[0..k_cnt-1] -> partial[1][0..k_cnt-1] (4 half-warps in parallel!)
        if (hw < k_cnt) {
            int k = hw;
            float v[8];
            load8_raw(ws.partial[1][8 + k] + d0, v);
            float sq = hw_reduce_sum(dot8(v, v));
            float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < 8; ++m) v[m] *= inv_rms;
            *reinterpret_cast<float4*>(&ws.partial[1][k][d0 + 0]) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(&ws.partial[1][k][d0 + 4]) = make_float4(v[4], v[5], v[6], v[7]);
        }
        __syncthreads();

        // B5: Batched Layer 1 MLP1 + MLP2 (reads W1_mlp1 & W1_mlp2 ONCE for all k_cnt tokens!)
        {
            const W_T* W1 = W.W1_mlp1();
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int r = hw + iter * 32;
                float w[8];
                load8_global(W1 + r * D + d0, w);
                for (int k = 0; k < k_cnt; ++k) {
                    float hr[8];
                    load8_raw(ws.partial[1][k] + d0, hr);
                    float s = hw_reduce_sum(dot8(w, hr));
                    if (hl == 0) ws.partial[1][12 + k][r] = fmaxf(s, 0.0f);
                }
            }
            __syncthreads();

            const W_T* W2 = W.W1_mlp2();
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                int r = hw + iter * 32;
                float w[8];
                load8_global(W2 + r * D + d0, w);
                for (int k = 0; k < k_cnt; ++k) {
                    float ar[8];
                    load8_raw(ws.partial[1][12 + k] + d0, ar);
                    float s = hw_reduce_sum(dot8(w, ar));
                    if (hl == 0) ws.partial[1][8 + k][r] += s;
                }
            }
            __syncthreads();
        }

        // B6: Final RMSNorm -> store H2[t0+k]!
        if (hw < k_cnt) {
            int k = hw;
            int t = t0 + k;
            float v[8];
            load8_raw(ws.partial[1][8 + k] + d0, v);
            float sq = hw_reduce_sum(dot8(v, v));
            float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < 8; ++m) v[m] *= inv_rms;
            if constexpr (sizeof(KV_T) == 2) {
                store8_half(H2_base + t * D + d0, v);
            } else {
                *reinterpret_cast<float4*>(H2_base + t * D + d0 + 0) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(H2_base + t * D + d0 + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Device helper: 512-Thread Single-Token Step (4-way unrolled LDG.128!)
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16_W>
__device__ __forceinline__ void run_token_step_512(
    const ModelWeights<W_T>& W,
    BlockWorkspace& ws,
    KV_T* __restrict__ H1_base,
    KV_T* __restrict__ H2_base,
    int t,
    bool do_output,
    bool mask_unk,
    float temperature,
    uint64_t& rng_state,
    float* __restrict__ out_lp_row
) {
    const int tid = threadIdx.x;
    const int hw  = tid >> 4;   // 0..31
    const int hl  = tid & 15;   // 0..15
    const int d0  = hl * 8;
    const int tok_t = ws.window[t];

    // ------------------------------------------------------------------------
    // 1. LAYER 0 ATTENTION (ZERO MATMULS! Parallel Head 0 + Head 1 across 32 half-warps!)
    // ------------------------------------------------------------------------
    {
        float score = -1e30f;
        if (tid < 256) {
            int head = tid >> 7;
            int j = tid & 127;
            if (j <= t) {
                int tok_j = ws.window[j];
                score = load1_global(W.S_curr(head) + tok_t * VOCAB + tok_j)
                      + load1_global(W.pos(head) + t * PERIOD + j);
                if (j > 0) score += load1_global(W.S_prev(head) + tok_t * VOCAB + ws.window[j - 1]);
            }
        }
        two_head_softmax_512(score, t, ws.red, ws.a);

        // Half-warps 0..15 -> Head 0 V0, Half-warps 16..31 -> Head 1 V1!
        int head = hw >> 4;
        int hw_h = hw & 15;
        const W_T* Vh = W.V(head);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int jj = hw_h; jj <= t; jj += 16) {
            int tj = ws.window[jj];
            float aw = ws.a[head][jj];
            float vv[8];
            load8_global(Vh + tj * D + d0, vv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(aw, vv[k], acc[k]);
        }
        *reinterpret_cast<float4*>(&ws.partial[head][hw_h][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&ws.partial[head][hw_h][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        __syncthreads();

        if (tid < D) {
            int n_active = (t + 1 < 16) ? (t + 1) : 16;
            float sum = load1_global(W.embed() + tok_t * D + tid);
            for (int h_i = 0; h_i < n_active; ++h_i) {
                sum += ws.partial[0][h_i][tid] + ws.partial[1][h_i][tid];
            }
            ws.x[tid] = sum;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // 2. LAYER 0 MLP (4 rows/hw, fully 4-way unrolled -> 4 back-to-back LDG.128!)
    // ------------------------------------------------------------------------
    rms_norm_and_store<KV_T>(ws.x, ws.h, nullptr);
    {
        float xreg[8];
        load8_raw(ws.h + d0, xreg);
        const W_T* W1 = W.W0_mlp1();
        float w0[8], w1[8], w2[8], w3[8];
        load8_global(W1 + (hw +  0) * D + d0, w0);
        load8_global(W1 + (hw + 32) * D + d0, w1);
        load8_global(W1 + (hw + 64) * D + d0, w2);
        load8_global(W1 + (hw + 96) * D + d0, w3);
        float s0 = hw_reduce_sum(dot8(w0, xreg));
        float s1 = hw_reduce_sum(dot8(w1, xreg));
        float s2 = hw_reduce_sum(dot8(w2, xreg));
        float s3 = hw_reduce_sum(dot8(w3, xreg));
        if (hl == 0) {
            ws.act[hw +  0] = fmaxf(s0, 0.0f);
            ws.act[hw + 32] = fmaxf(s1, 0.0f);
            ws.act[hw + 64] = fmaxf(s2, 0.0f);
            ws.act[hw + 96] = fmaxf(s3, 0.0f);
        }
        __syncthreads();

        load8_raw(ws.act + d0, xreg);
        const W_T* W2 = W.W0_mlp2();
        load8_global(W2 + (hw +  0) * D + d0, w0);
        load8_global(W2 + (hw + 32) * D + d0, w1);
        load8_global(W2 + (hw + 64) * D + d0, w2);
        load8_global(W2 + (hw + 96) * D + d0, w3);
        s0 = hw_reduce_sum(dot8(w0, xreg));
        s1 = hw_reduce_sum(dot8(w1, xreg));
        s2 = hw_reduce_sum(dot8(w2, xreg));
        s3 = hw_reduce_sum(dot8(w3, xreg));
        if (hl == 0) {
            ws.x[hw +  0] += s0;
            ws.x[hw + 32] += s1;
            ws.x[hw + 64] += s2;
            ws.x[hw + 96] += s3;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // 3. LAYER 1 ATTENTION (4-way unrolled L1_M, parallel Head 0+1 over H1!)
    // ------------------------------------------------------------------------
    rms_norm_and_store<KV_T>(ws.x, ws.h, H1_base + t * D);
    {
        float hreg[8];
        load8_raw(ws.h + d0, hreg);
        const W_T* LM = W.L1_M();
        constexpr float m1_scale = IS_FP16_W ? SCALE_M1_DN : 1.0f;
        // 512 rows / 32 hw = 16 rows/hw -> 4 iterations of 4-way unrolled!
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int base_r = hw + iter * 128;
            float w0[8], w1[8], w2[8], w3[8];
            load8_global(LM + (base_r +  0) * D + d0, w0);
            load8_global(LM + (base_r + 32) * D + d0, w1);
            load8_global(LM + (base_r + 64) * D + d0, w2);
            load8_global(LM + (base_r + 96) * D + d0, w3);
            float s0 = hw_reduce_sum(dot8(w0, hreg)) * m1_scale;
            float s1 = hw_reduce_sum(dot8(w1, hreg)) * m1_scale;
            float s2 = hw_reduce_sum(dot8(w2, hreg)) * m1_scale;
            float s3 = hw_reduce_sum(dot8(w3, hreg)) * m1_scale;
            if (hl == 0) {
                ws.q[iter][hw +  0] = s0;
                ws.q[iter][hw + 32] = s1;
                ws.q[iter][hw + 64] = s2;
                ws.q[iter][hw + 96] = s3;
            }
        }
        __syncthreads();

        // Parallel Head 0 (hw 0..15) + Head 1 (hw 16..31) over H1[0..t]!
        int head = hw >> 4;
        int hw_h = hw & 15;
        float qp[8], qc[8];
        load8_raw(ws.q[head * 2 + 0] + d0, qp);
        load8_raw(ws.q[head * 2 + 1] + d0, qc);
        for (int jj = hw_h; jj <= t; jj += 16) {
            float hj[8];
            load8_raw(H1_base + jj * D + d0, hj);
            float dc = hw_reduce_sum(dot8(qc, hj));
            float dp = hw_reduce_sum(dot8(qp, hj));
            if (hl == 0) {
                ws.c[head][jj] = dc;
                ws.p[head][jj] = dp;
            }
        }
        __syncthreads();

        float score = -1e30f;
        if (tid < 256) {
            int h = tid >> 7;
            int j = tid & 127;
            if (j <= t) {
                score = ws.c[h][j] + ((j > 0) ? ws.p[h][j - 1] : 0.0f)
                      + load1_global(W.pos(h) + t * PERIOD + j);
            }
        }
        two_head_softmax_512(score, t, ws.red, ws.a);

        // Parallel Head 0 (hw 0..15) -> partial[0] AND Head 1 (hw 16..31) -> partial[1]!
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int jj = hw_h; jj <= t; jj += 16) {
            float aw = ws.a[head][jj];
            float hj[8];
            load8_raw(H1_base + jj * D + d0, hj);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(aw, hj[k], acc[k]);
        }
        *reinterpret_cast<float4*>(&ws.partial[head][hw_h][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&ws.partial[head][hw_h][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        __syncthreads();

        if (tid < 256) {
            int h = tid >> 7;
            int d = tid & 127;
            int n_active = (t + 1 < 16) ? (t + 1) : 16;
            float sum = 0.0f;
            for (int h_i = 0; h_i < n_active; ++h_i) sum += ws.partial[h][h_i][d];
            if (h == 0) ws.ctx0[d] = sum;
            else        ws.ctx1[d] = sum;
        }
        __syncthreads();

        // Fused x += SCALE_WVO * (W1_vo0 @ ctx0 + W1_vo1 @ ctx1) (4 rows/hw, unrolled!)
        float c0r[8], c1r[8];
        load8_raw(ws.ctx0 + d0, c0r);
        load8_raw(ws.ctx1 + d0, c1r);
        const W_T* Wvo0 = W.L1_Wvo();
        const W_T* Wvo1 = W.L1_Wvo() + 128 * D;
        constexpr float wvo_scale = IS_FP16_W ? SCALE_WVO_DN : 1.0f;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int r = hw + iter * 32;
            float w0[8], w1[8];
            load8_global(Wvo0 + r * D + d0, w0);
            load8_global(Wvo1 + r * D + d0, w1);
            float sum = hw_reduce_sum(dot8(w0, c0r) + dot8(w1, c1r)) * wvo_scale;
            if (hl == 0) ws.x[r] += sum;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // 4. LAYER 1 MLP (4 rows/hw, fully 4-way unrolled!)
    // ------------------------------------------------------------------------
    rms_norm_and_store<KV_T>(ws.x, ws.h, nullptr);
    {
        float xreg[8];
        load8_raw(ws.h + d0, xreg);
        const W_T* W1 = W.W1_mlp1();
        float w0[8], w1[8], w2[8], w3[8];
        load8_global(W1 + (hw +  0) * D + d0, w0);
        load8_global(W1 + (hw + 32) * D + d0, w1);
        load8_global(W1 + (hw + 64) * D + d0, w2);
        load8_global(W1 + (hw + 96) * D + d0, w3);
        float s0 = hw_reduce_sum(dot8(w0, xreg));
        float s1 = hw_reduce_sum(dot8(w1, xreg));
        float s2 = hw_reduce_sum(dot8(w2, xreg));
        float s3 = hw_reduce_sum(dot8(w3, xreg));
        if (hl == 0) {
            ws.act[hw +  0] = fmaxf(s0, 0.0f);
            ws.act[hw + 32] = fmaxf(s1, 0.0f);
            ws.act[hw + 64] = fmaxf(s2, 0.0f);
            ws.act[hw + 96] = fmaxf(s3, 0.0f);
        }
        __syncthreads();

        load8_raw(ws.act + d0, xreg);
        const W_T* W2 = W.W1_mlp2();
        load8_global(W2 + (hw +  0) * D + d0, w0);
        load8_global(W2 + (hw + 32) * D + d0, w1);
        load8_global(W2 + (hw + 64) * D + d0, w2);
        load8_global(W2 + (hw + 96) * D + d0, w3);
        s0 = hw_reduce_sum(dot8(w0, xreg));
        s1 = hw_reduce_sum(dot8(w1, xreg));
        s2 = hw_reduce_sum(dot8(w2, xreg));
        s3 = hw_reduce_sum(dot8(w3, xreg));
        if (hl == 0) {
            ws.x[hw +  0] += s0;
            ws.x[hw + 32] += s1;
            ws.x[hw + 64] += s2;
            ws.x[hw + 96] += s3;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // 5. FINAL RMSNORM + STORE H2[t]
    // ------------------------------------------------------------------------
    rms_norm_and_store<KV_T>(ws.x, ws.h, H2_base + t * D);
    if (!do_output) return;

    // ------------------------------------------------------------------------
    // 6. OUTPUT UNEMBED (384) + POINTER Q (256) + POINTER ATTN + 512-THREAD SOFTMAX + SAMPLE
    // ------------------------------------------------------------------------
    float* s_logits = &ws.partial[0][0][0]; // [384]
    float* s_prob   = &ws.partial[0][3][0]; // [384]
    {
        float hreg[8];
        load8_raw(ws.h + d0, hreg);
        const W_T* OW = W.OUT_W();
        const W_T* B  = W.bias() + t * VOCAB;
        constexpr float mp_scale = IS_FP16_W ? SCALE_MP_DN : 1.0f;

        // 384 unembed rows = 12 rows/hw -> 3 iterations of 4-way unrolled!
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            int base_r = hw + iter * 128;
            float w0[8], w1[8], w2[8], w3[8];
            load8_global(OW + (base_r +  0) * D + d0, w0);
            load8_global(OW + (base_r + 32) * D + d0, w1);
            load8_global(OW + (base_r + 64) * D + d0, w2);
            load8_global(OW + (base_r + 96) * D + d0, w3);
            float s0 = hw_reduce_sum(dot8(w0, hreg));
            float s1 = hw_reduce_sum(dot8(w1, hreg));
            float s2 = hw_reduce_sum(dot8(w2, hreg));
            float s3 = hw_reduce_sum(dot8(w3, hreg));
            if (hl == 0) {
                s_logits[base_r +  0] = s0 + load1_global(B + base_r +  0);
                s_logits[base_r + 32] = s1 + load1_global(B + base_r + 32);
                s_logits[base_r + 64] = s2 + load1_global(B + base_r + 64);
                s_logits[base_r + 96] = s3 + load1_global(B + base_r + 96);
            }
        }
        // 256 pointer Q rows = 8 rows/hw -> 2 iterations of 4-way unrolled!
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int base_r = hw + iter * 128;
            float w0[8], w1[8], w2[8], w3[8];
            load8_global(OW + (VOCAB + base_r +  0) * D + d0, w0);
            load8_global(OW + (VOCAB + base_r + 32) * D + d0, w1);
            load8_global(OW + (VOCAB + base_r + 64) * D + d0, w2);
            load8_global(OW + (VOCAB + base_r + 96) * D + d0, w3);
            float s0 = hw_reduce_sum(dot8(w0, hreg)) * mp_scale;
            float s1 = hw_reduce_sum(dot8(w1, hreg)) * mp_scale;
            float s2 = hw_reduce_sum(dot8(w2, hreg)) * mp_scale;
            float s3 = hw_reduce_sum(dot8(w3, hreg)) * mp_scale;
            if (hl == 0) {
                ws.q[iter][hw +  0] = s0;
                ws.q[iter][hw + 32] = s1;
                ws.q[iter][hw + 64] = s2;
                ws.q[iter][hw + 96] = s3;
            }
        }
        __syncthreads();

        // Pointer dot products against H2[0..t] (32 half-warps -> at most 4 iters!)
        float qp[8], qc[8];
        load8_raw(ws.q[0] + d0, qp);
        load8_raw(ws.q[1] + d0, qc);
        for (int jj = hw; jj <= t; jj += 32) {
            float hj[8];
            load8_raw(H2_base + jj * D + d0, hj);
            float dc = hw_reduce_sum(dot8(qc, hj));
            float dp = hw_reduce_sum(dot8(qp, hj));
            if (hl == 0) {
                ws.c[0][jj] = dc;
                ws.p[0][jj] = dp;
            }
        }
        __syncthreads();

        // 512 threads = exact 1 element per thread for combined [384 logits, 128 ptr]!
        int warp  = tid >> 5;   // 0..15
        int wlane = tid & 31;
        float val = -1e30f;
        bool active = false;
        if (tid < VOCAB) {
            val = s_logits[tid];
            active = true;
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
        __syncthreads();

        if (warp == 0) {
            float gm = (wlane < 16) ? ws.red[wlane] : -1e30f;
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 8));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
            if (wlane == 0) ws.red[16] = gm;
        }
        __syncthreads();
        float gmax = ws.red[16];

        float e = active ? expf(val - gmax) : 0.0f;
        if (tid < VOCAB) s_prob[tid] = e;
        if (out_lp_row != nullptr) {
            float wsum = warp_reduce_sum(e);
            if (wlane == 0) ws.red[warp] = wsum;
        }
        __syncthreads();

        // Scatter-add pointer probabilities into s_prob[ws.window[j]]
        if (tid >= VOCAB && active) {
            atomicAdd(&s_prob[ws.window[tid - VOCAB]], e);
        }
        if (out_lp_row != nullptr && warp == 0) {
            float s = (wlane < 16) ? ws.red[wlane] : 0.0f;
            s += __shfl_xor_sync(0xffffffff, s, 8);
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            if (wlane == 0) ws.red[17] = logf(s);
        }
        __syncthreads();

        if (out_lp_row != nullptr) {
            float log_z = ws.red[17];
            if (tid < VOCAB) out_lp_row[tid] = logf(s_prob[tid]) - log_z;
            __syncthreads();
            return;
        }

        // Sampling
        if (mask_unk && tid == 1) s_prob[1] = 0.0f;
        __syncthreads();

        if (temperature <= 0.0f) {
            if (warp == 0) {
                float best_v = -1.0f;
                int best_i = 0;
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
            float pv = (tid < VOCAB) ? s_prob[tid] : 0.0f;
            float wmp = warp_reduce_max(pv);
            if (wlane == 0) ws.red[warp] = wmp;
            __syncthreads();
            if (warp == 0) {
                float gm = (wlane < 16) ? ws.red[wlane] : 0.0f;
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 8));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
                if (wlane == 0) ws.red[16] = logf(fmaxf(gm, 1e-38f));
            }
            __syncthreads();
            float log_mp = ws.red[16];
            float inv_t = 1.0f / temperature;
            if (tid < VOCAB) {
                s_prob[tid] = (pv > 0.0f) ? expf((logf(pv) - log_mp) * inv_t) : 0.0f;
            }
            __syncthreads();
        }

        if (warp == 0) {
            float lane_sum = 0.0f;
            float vals[12];
            #pragma unroll
            for (int k = 0; k < 12; ++k) {
                vals[k] = s_prob[wlane * 12 + k];
                lane_sum += vals[k];
            }
            float prefix = lane_sum;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                float n = __shfl_up_sync(0xffffffff, prefix, off);
                if (wlane >= off) prefix += n;
            }
            float total = __shfl_sync(0xffffffff, prefix, 31);
            float thresh = 0.0f;
            if (wlane == 0) thresh = rng_uniform01(rng_state) * total;
            thresh = __shfl_sync(0xffffffff, thresh, 0);

            unsigned ballot = __ballot_sync(0xffffffff, prefix > thresh);
            int win_lane = ballot ? (__ffs(ballot) - 1) : 31;
            if (wlane == win_lane) {
                float acc = prefix - lane_sum;
                int chosen = wlane * 12 + 11;
                #pragma unroll
                for (int k = 0; k < 12; ++k) {
                    acc += vals[k];
                    if (acc > thresh) { chosen = wlane * 12 + k; break; }
                }
                ws.sampled_tok = chosen;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 1 & 2: 512-Thread Single-Launch Persistent Megakernel (1 Block = 1 Seq)
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16_W>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void megakernel_generate(
    ModelWeights<W_T> W,
    const int* __restrict__ prompt_ids,
    const int* __restrict__ prompt_offsets,
    const int* __restrict__ prompt_lens,
    int shared_prompt_len,
    int n_gen,
    float temperature,
    uint64_t base_seed,
    KV_T* __restrict__ global_H2_scratch,
    int* __restrict__ out_tokens
) {
    extern __shared__ unsigned char smem_raw[];
    BlockWorkspace& ws = *reinterpret_cast<BlockWorkspace*>(smem_raw);
    size_t off_h1 = (sizeof(BlockWorkspace) + 15) & ~size_t(15);
    KV_T* H1 = reinterpret_cast<KV_T*>(smem_raw + off_h1);
    KV_T* H2 = nullptr;
    if constexpr (sizeof(KV_T) == 2) {
        size_t off_h2 = (off_h1 + PERIOD * D * sizeof(KV_T) + 15) & ~size_t(15);
        H2 = reinterpret_cast<KV_T*>(smem_raw + off_h2);
    } else {
        H2 = global_H2_scratch + static_cast<size_t>(blockIdx.x) * (PERIOD * D);
    }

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

    // Prefill positions 0 .. L-2 (use batched prefill when L - 1 >= 4!)
    if (L - 1 >= 4) {
        prefill_batched<W_T, KV_T, IS_FP16_W>(W, ws, H1, H2, L - 1);
    } else {
        for (int t = 0; t < L - 1; ++t) {
            run_token_step_512<W_T, KV_T, IS_FP16_W>(W, ws, H1, H2, t, false, true, temperature, rng_state, nullptr);
        }
    }

    int* seq_out = out_tokens + static_cast<size_t>(seq) * n_gen;
    for (int step = 0; step < n_gen; ++step) {
        int t = L - 1;
        run_token_step_512<W_T, KV_T, IS_FP16_W>(W, ws, H1, H2, t, true, true, temperature, rng_state, nullptr);
        int nxt = ws.sampled_tok;
        if (tid == 0) seq_out[step] = nxt;

        if (step + 1 < n_gen) {
            if (L == PERIOD) {
                if (tid < HALF_PERIOD) ws.window[tid] = ws.window[HALF_PERIOD + tid];
                __syncthreads();
                // Batched 64-token window reset (~6x less weight traffic!)
                prefill_batched<W_T, KV_T, IS_FP16_W>(W, ws, H1, H2, HALF_PERIOD);
                L = HALF_PERIOD;
            }
            if (tid == 0) ws.window[L] = nxt;
            L += 1;
            __syncthreads();
        }
    }
}

// ============================================================================
// KERNEL 3: Exact Batched forward() (uses batched L0+L1 prefill + batched output!)
// ============================================================================
template <typename W_T, typename KV_T, bool IS_FP16_W>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void megakernel_forward(
    ModelWeights<W_T> W,
    const int* __restrict__ ids,
    int seq_len,
    KV_T* __restrict__ global_H2_scratch,
    float* __restrict__ out_logprobs
) {
    extern __shared__ unsigned char smem_raw[];
    BlockWorkspace& ws = *reinterpret_cast<BlockWorkspace*>(smem_raw);
    size_t off_h1 = (sizeof(BlockWorkspace) + 15) & ~size_t(15);
    KV_T* H1 = reinterpret_cast<KV_T*>(smem_raw + off_h1);
    KV_T* H2 = nullptr;
    if constexpr (sizeof(KV_T) == 2) {
        size_t off_h2 = (off_h1 + PERIOD * D * sizeof(KV_T) + 15) & ~size_t(15);
        H2 = reinterpret_cast<KV_T*>(smem_raw + off_h2);
    } else {
        H2 = global_H2_scratch + static_cast<size_t>(blockIdx.x) * (PERIOD * D);
    }

    const int seq = blockIdx.x;
    const int tid = threadIdx.x;
    const int hw  = tid >> 4;
    const int hl  = tid & 15;
    const int d0  = hl * 8;
    const int* seq_ids = ids + static_cast<size_t>(seq) * seq_len;
    if (tid < seq_len) ws.window[tid] = seq_ids[tid];
    __syncthreads();

    // Run batched Layer 0 + Layer 1 to populate H2[0..seq_len-1]!
    prefill_batched<W_T, KV_T, IS_FP16_W>(W, ws, H1, H2, seq_len);

    // Output stage in chunks of K = 4 tokens (reads OUT_W only ceil(seq_len/4) times!)
    float* seq_lp = out_logprobs + static_cast<size_t>(seq) * seq_len * VOCAB;
    const W_T* OW = W.OUT_W();
    constexpr float mp_scale = IS_FP16_W ? SCALE_MP_DN : 1.0f;

    for (int t0 = 0; t0 < seq_len; t0 += 4) {
        int k_cnt = (seq_len - t0 < 4) ? (seq_len - t0) : 4;

        // Compute logits[0..k_cnt-1][384] -> partial[0][0..11] (12 × 128 = 4 × 384 floats!)
        //   Wait: partial[0] has 16 × 128 = 2048 floats >= 4 × 384 = 1536 floats!
        // Compute ptr Q[0..k_cnt-1][2][128] -> partial[1][0..7] (8 × 128 floats)!
        #pragma unroll
        for (int iter = 0; iter < 12; ++iter) {
            int r = hw + iter * 32; // 0..383
            float w[8];
            load8_global(OW + r * D + d0, w);
            for (int k = 0; k < k_cnt; ++k) {
                float hr[8];
                load8_raw(H2 + (t0 + k) * D + d0, hr);
                float s = hw_reduce_sum(dot8(w, hr));
                if (hl == 0) {
                    float* log_k = &ws.partial[0][0][0] + k * VOCAB;
                    log_k[r] = s + load1_global(W.bias() + (t0 + k) * VOCAB + r);
                }
            }
        }
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int r = hw + iter * 32; // 0..255
            int q_i = r >> 7;       // 0 or 1
            int col = r & 127;
            float w[8];
            load8_global(OW + (VOCAB + r) * D + d0, w);
            for (int k = 0; k < k_cnt; ++k) {
                float hr[8];
                load8_raw(H2 + (t0 + k) * D + d0, hr);
                float s = hw_reduce_sum(dot8(w, hr)) * mp_scale;
                if (hl == 0) ws.partial[1][k * 2 + q_i][col] = s;
            }
        }
        __syncthreads();

        // Pointer attention + combined softmax + scatter-add for each k = 0..k_cnt-1
        for (int k = 0; k < k_cnt; ++k) {
            int t = t0 + k;
            float* s_logits = &ws.partial[0][0][0] + k * VOCAB;
            float* s_prob   = &ws.partial[1][8][0]; // [384] (partial[1][8..10])
            float qp[8], qc[8];
            load8_raw(ws.partial[1][k * 2 + 0] + d0, qp);
            load8_raw(ws.partial[1][k * 2 + 1] + d0, qc);
            for (int jj = hw; jj <= t; jj += 32) {
                float hj[8];
                load8_raw(H2 + jj * D + d0, hj);
                float dc = hw_reduce_sum(dot8(qc, hj));
                float dp = hw_reduce_sum(dot8(qp, hj));
                if (hl == 0) { ws.c[0][jj] = dc; ws.p[0][jj] = dp; }
            }
            __syncthreads();

            int warp = tid >> 5, wlane = tid & 31;
            float val = -1e30f;
            bool active = false;
            if (tid < VOCAB) {
                val = s_logits[tid];
                active = true;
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
            __syncthreads();
            if (warp == 0) {
                float gm = (wlane < 16) ? ws.red[wlane] : -1e30f;
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 8));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
                if (wlane == 0) ws.red[16] = gm;
            }
            __syncthreads();
            float gmax = ws.red[16];
            float e = active ? expf(val - gmax) : 0.0f;
            if (tid < VOCAB) s_prob[tid] = e;
            float wsum = warp_reduce_sum(e);
            if (wlane == 0) ws.red[warp] = wsum;
            __syncthreads();

            if (tid >= VOCAB && active) atomicAdd(&s_prob[ws.window[tid - VOCAB]], e);
            if (warp == 0) {
                float s = (wlane < 16) ? ws.red[wlane] : 0.0f;
                s += __shfl_xor_sync(0xffffffff, s, 8);
                s += __shfl_xor_sync(0xffffffff, s, 4);
                s += __shfl_xor_sync(0xffffffff, s, 2);
                s += __shfl_xor_sync(0xffffffff, s, 1);
                if (wlane == 0) ws.red[17] = logf(s);
            }
            __syncthreads();

            float log_z = ws.red[17];
            if (tid < VOCAB) seq_lp[t * VOCAB + tid] = logf(s_prob[tid]) - log_z;
            __syncthreads();
        }
    }
}

// ============================================================================
// Minimal Pure-C++ JSON + Safetensors Loader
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
    return vocab.size() == VOCAB;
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
// Engine Struct & Buffer Management
// ============================================================================
struct DaughterEngine {
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> tok2id;

    float*  d_weights_fp32 = nullptr;
    __half* d_weights_fp16 = nullptr; // Contiguous [FP16 weights | MMA uint4 weights]
    uint4*  d_weights_mma  = nullptr; // Alias inside d_weights_fp16 allocation (L2-pinned together!)

    int*    d_prompt_ids     = nullptr; size_t cap_prompt_ids = 0;
    int*    d_prompt_offsets = nullptr; size_t cap_prompt_meta = 0;
    int*    d_prompt_lens    = nullptr;
    int*    d_out_tokens     = nullptr; size_t cap_out_tokens = 0;
    float*  d_H2_scratch     = nullptr; size_t cap_H2_blocks = 0;
    __half*    d_tc_H1          = nullptr; size_t cap_tc_kv = 0;
    __half*    d_tc_H2          = nullptr;
    CoopState* d_coop_state     = nullptr;
    float*     d_out_logprobs   = nullptr; size_t cap_out_logprobs = 0;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop  = nullptr;

    int l2_persist_max = 0;
    int smem_fp16 = 0;
    int smem_fp16_fast = 0;
    int smem_fp32 = 0;
    int smem_tc   = 0;
    int smem_ptx_b1 = 0;
    int smem_ptx_tc = 0;
    int active_l2_mode = -1;
};

template <typename T>
static bool ensure_buf(T** ptr, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (*ptr) cudaFree(*ptr);
    if (cudaMalloc(ptr, need * sizeof(T)) != cudaSuccess) { *ptr = nullptr; cap = 0; return false; }
    cap = need;
    return true;
}

static bool ensure_tc_kv(DaughterEngine* eng, int batch_size) {
    size_t need = static_cast<size_t>(batch_size) * PERIOD * D;
    if (need <= eng->cap_tc_kv) return true;
    if (eng->d_tc_H1) cudaFree(eng->d_tc_H1);
    if (eng->d_tc_H2) cudaFree(eng->d_tc_H2);
    if (cudaMalloc(&eng->d_tc_H1, need * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&eng->d_tc_H2, need * sizeof(__half)) != cudaSuccess) {
        eng->d_tc_H1 = eng->d_tc_H2 = nullptr;
        eng->cap_tc_kv = 0;
        return false;
    }
    eng->cap_tc_kv = need;
    return true;
}

static void pin_weights_l2(DaughterEngine* eng, int mode) {
    if (eng->l2_persist_max <= 0 || eng->active_l2_mode == mode) return;
    cudaStreamAttrValue attr{};
    if (mode == 1) {
        size_t fp16_bytes = (TOTAL_WEIGHTS * sizeof(__half) + 15) & ~size_t(15);
        size_t total_half_and_mma = fp16_bytes + TOTAL_MMA_U4 * sizeof(uint4);
        attr.accessPolicyWindow.base_ptr  = eng->d_weights_fp16;
        attr.accessPolicyWindow.num_bytes = std::min<size_t>(total_half_and_mma, eng->l2_persist_max);
    } else {
        attr.accessPolicyWindow.base_ptr  = eng->d_weights_fp32;
        attr.accessPolicyWindow.num_bytes = std::min<size_t>(TOTAL_WEIGHTS * sizeof(float), eng->l2_persist_max);
    }
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp  = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(eng->stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    eng->active_l2_mode = mode;
}

// ============================================================================
// Public C API Implementation
// ============================================================================
extern "C" {

DAUGHTER_API DaughterEngine* daughter_create(const char* model_dir) {
    if (!model_dir) return nullptr;
    std::string dir(model_dir);
    auto* eng = new DaughterEngine();
    if (!load_vocab_json(dir + "/config.json", eng->vocab)) { delete eng; return nullptr; }
    for (int i = 0; i < VOCAB; ++i) eng->tok2id[eng->vocab[i]] = i;

    std::map<std::string, std::vector<double>> W;
    if (!load_safetensors(dir + "/model.safetensors", W)) { delete eng; return nullptr; }

    std::vector<double> blob_f64(TOTAL_WEIGHTS, 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));

    std::vector<double> tmp_128x384(D * VOCAB);
    matmul_dd(W["input.meaning"].data(), W["descriptors"].data(), tmp_128x384.data(), D, D, VOCAB, false, false);
    std::vector<double> embed_d(VOCAB * D);
    for (int v = 0; v < VOCAB; ++v)
        for (int d = 0; d < D; ++d)
            embed_d[v * D + d] = W["input.word"][d * VOCAB + v] + tmp_128x384[d * VOCAB + v];
    std::copy(embed_d.begin(), embed_d.end(), blob_f64.begin() + OFF_EMBED);

    matmul_dd(W["output.meaning"].data(), W["descriptors"].data(), tmp_128x384.data(), D, D, VOCAB, false, false);
    std::vector<double> unembed_d(VOCAB * D);
    for (int v = 0; v < VOCAB; ++v)
        for (int d = 0; d < D; ++d)
            unembed_d[v * D + d] = W["output.word"][d * VOCAB + v] + tmp_128x384[d * VOCAB + v];
    std::copy(unembed_d.begin(), unembed_d.end(), blob_f64.begin() + OFF_OUT_W);

    std::vector<double> emb_norm(VOCAB * D);
    rms_norm_rows(embed_d.data(), emb_norm.data(), VOCAB, D);

    for (int h = 0; h < 2; ++h) {
        std::string pfx = "layers.0.heads." + std::to_string(h);
        const auto& Wq = W[pfx + ".q"];
        const auto& Wk = W[pfx + ".k"];
        const auto& Wv = W[pfx + ".v"];
        const auto& Wo = W[pfx + ".o"];

        std::vector<double> qt(VOCAB * HALF_D), qb(VOCAB * HALF_D);
        std::vector<double> kt(VOCAB * HALF_D), kb(VOCAB * HALF_D);
        matmul_dd(emb_norm.data(), Wq.data(),              qt.data(), VOCAB, D, HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wq.data() + HALF_D * D, qb.data(), VOCAB, D, HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wk.data(),              kt.data(), VOCAB, D, HALF_D, false, true);
        matmul_dd(emb_norm.data(), Wk.data() + HALF_D * D, kb.data(), VOCAB, D, HALF_D, false, true);

        std::vector<double> Sp(VOCAB * VOCAB), Sc(VOCAB * VOCAB);
        matmul_dd(qt.data(), kt.data(), Sp.data(), VOCAB, HALF_D, VOCAB, false, true);
        matmul_dd(qb.data(), kb.data(), Sc.data(), VOCAB, HALF_D, VOCAB, false, true);
        for (double& v : Sp) v *= inv_sqrt_d;
        for (double& v : Sc) v *= inv_sqrt_d;
        std::copy(Sc.begin(), Sc.end(), blob_f64.begin() + (h == 0 ? OFF_S0_CURR : OFF_S1_CURR));
        std::copy(Sp.begin(), Sp.end(), blob_f64.begin() + (h == 0 ? OFF_S0_PREV : OFF_S1_PREV));

        std::vector<double> Wvo(D * D), Vh(VOCAB * D);
        matmul_dd(Wo.data(), Wv.data(), Wvo.data(), D, D, D, false, false);
        matmul_dd(emb_norm.data(), Wvo.data(), Vh.data(), VOCAB, D, D, false, true);
        std::copy(Vh.begin(), Vh.end(), blob_f64.begin() + (h == 0 ? OFF_V0 : OFF_V1));
    }

    std::copy(W["layers.0.first"].begin(),  W["layers.0.first"].end(),  blob_f64.begin() + OFF_W0_MLP1);
    std::copy(W["layers.0.second"].begin(), W["layers.0.second"].end(), blob_f64.begin() + OFF_W0_MLP2);

    for (int h = 0; h < 2; ++h) {
        std::string pfx = "layers.1.heads." + std::to_string(h);
        const auto& Wq = W[pfx + ".q"];
        const auto& Wk = W[pfx + ".k"];
        const auto& Wv = W[pfx + ".v"];
        const auto& Wo = W[pfx + ".o"];

        std::vector<double> Mp(D * D), Mc(D * D), Wvo(D * D);
        matmul_dd(Wk.data(),              Wq.data(),              Mp.data(), D, HALF_D, D, true, false);
        matmul_dd(Wk.data() + HALF_D * D, Wq.data() + HALF_D * D, Mc.data(), D, HALF_D, D, true, false);
        for (double& v : Mp) v *= inv_sqrt_d;
        for (double& v : Mc) v *= inv_sqrt_d;
        matmul_dd(Wo.data(), Wv.data(), Wvo.data(), D, D, D, false, false);

        std::copy(Mp.begin(),  Mp.end(),  blob_f64.begin() + OFF_L1_M + (h * 2 + 0) * D * D);
        std::copy(Mc.begin(),  Mc.end(),  blob_f64.begin() + OFF_L1_M + (h * 2 + 1) * D * D);
        std::copy(Wvo.begin(), Wvo.end(), blob_f64.begin() + OFF_L1_WVO + h * D * D);
    }

    std::copy(W["layers.1.first"].begin(),  W["layers.1.first"].end(),  blob_f64.begin() + OFF_W1_MLP1);
    std::copy(W["layers.1.second"].begin(), W["layers.1.second"].end(), blob_f64.begin() + OFF_W1_MLP2);

    {
        const auto& Wpq = W["pointer.q"];
        const auto& Wpk = W["pointer.k"];
        std::vector<double> Mpp(D * D), Mpc(D * D);
        matmul_dd(Wpk.data(),              Wpq.data(),              Mpp.data(), D, HALF_D, D, true, false);
        matmul_dd(Wpk.data() + HALF_D * D, Wpq.data() + HALF_D * D, Mpc.data(), D, HALF_D, D, true, false);
        for (double& v : Mpp) v *= inv_sqrt_d;
        for (double& v : Mpc) v *= inv_sqrt_d;
        std::copy(Mpp.begin(), Mpp.end(), blob_f64.begin() + OFF_OUT_W + VOCAB * D);
        std::copy(Mpc.begin(), Mpc.end(), blob_f64.begin() + OFF_OUT_W + (VOCAB + D) * D);
    }

    std::copy(W["bias"].begin(), W["bias"].end(), blob_f64.begin() + OFF_BIAS);
    for (int i = 0; i < 3; ++i) {
        const auto& P = W["position." + std::to_string(i)];
        std::copy(P.begin(), P.end(), blob_f64.begin() + OFF_POS + i * PERIOD * PERIOD);
    }

    std::vector<float>  h_fp32(TOTAL_WEIGHTS);
    std::vector<__half> h_fp16(TOTAL_WEIGHTS);
    for (size_t k = 0; k < TOTAL_WEIGHTS; ++k) {
        double v = blob_f64[k];
        h_fp32[k] = static_cast<float>(v);
        double v16 = v;
        if (k >= OFF_L1_M && k < OFF_L1_M + 512 * D) v16 *= SCALE_M1_UP;
        else if (k >= OFF_L1_WVO && k < OFF_L1_WVO + 256 * D) v16 *= SCALE_WVO_UP;
        else if (k >= OFF_OUT_W + VOCAB * D && k < OFF_OUT_W + 640 * D) v16 *= SCALE_MP_UP;
        else if (k >= OFF_POS) {
            size_t idx = (k - OFF_POS) % (PERIOD * PERIOD);
            if (static_cast<int>(idx % PERIOD) > static_cast<int>(idx / PERIOD)) v16 = 0.0;
        }
        h_fp16[k] = __float2half(static_cast<float>(v16));
    }

    // Pre-pack 9 FP16 weight matrices into native Ampere mma.sync.m16n8k16 uint4 layout (480 KB)
    std::vector<uint4> h_mma(TOTAL_MMA_U4);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W0_MLP1,              h_mma.data() + MMA_OFF_W0_MLP1, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W0_MLP2,              h_mma.data() + MMA_OFF_W0_MLP2, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_L1_M,                 h_mma.data() + MMA_OFF_L1_M,    512,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_L1_WVO,               h_mma.data() + MMA_OFF_L1_WVO0, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_L1_WVO + 128 * D,     h_mma.data() + MMA_OFF_L1_WVO1, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W1_MLP1,              h_mma.data() + MMA_OFF_W1_MLP1, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_W1_MLP2,              h_mma.data() + MMA_OFF_W1_MLP2, 128,   D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_OUT_W,                h_mma.data() + MMA_OFF_UNEMBED, VOCAB, D);
    pack_weight_mma_16x16(h_fp16.data() + OFF_OUT_W + VOCAB * D,    h_mma.data() + MMA_OFF_PTR_Q,   2 * D, D);

    if (cudaStreamCreate(&eng->stream) != cudaSuccess) { delete eng; return nullptr; }
    cudaEventCreate(&eng->ev_start);
    cudaEventCreate(&eng->ev_stop);

    size_t fp16_bytes = (TOTAL_WEIGHTS * sizeof(__half) + 15) & ~size_t(15);
    size_t mma_bytes  = TOTAL_MMA_U4 * sizeof(uint4);
    if (cudaMalloc(&eng->d_weights_fp32, TOTAL_WEIGHTS * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&eng->d_weights_fp16, fp16_bytes + mma_bytes) != cudaSuccess ||
        cudaMalloc(&eng->d_coop_state,   sizeof(CoopState)) != cudaSuccess) {
        daughter_destroy(eng);
        return nullptr;
    }
    eng->d_weights_mma = reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(eng->d_weights_fp16) + fp16_bytes);

    cudaMemsetAsync(eng->d_coop_state, 0, sizeof(CoopState), eng->stream);
    cudaMemcpyAsync(eng->d_weights_fp32, h_fp32.data(), TOTAL_WEIGHTS * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_weights_fp16, h_fp16.data(), TOTAL_WEIGHTS * sizeof(__half), cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_weights_mma,  h_mma.data(),  mma_bytes, cudaMemcpyHostToDevice, eng->stream);

    size_t off_h1 = (sizeof(BlockWorkspace) + 15) & ~size_t(15);
    size_t off_h2 = (off_h1 + PERIOD * D * sizeof(__half) + 15) & ~size_t(15);
    eng->smem_fp16 = static_cast<int>(off_h2 + PERIOD * D * sizeof(__half));
    eng->smem_fp32 = static_cast<int>(off_h1 + PERIOD * D * sizeof(float));

    size_t f_off_h1 = (sizeof(FastSmem) + 15) & ~size_t(15);
    size_t f_off_h2 = (f_off_h1 + PERIOD * D * sizeof(__half) + 15) & ~size_t(15);
    eng->smem_fp16_fast = static_cast<int>(f_off_h2 + PERIOD * D * sizeof(__half));
    eng->smem_tc   = static_cast<int>((sizeof(TCWorkspace) + 15) & ~size_t(15));

    size_t p_off_h1 = (sizeof(PTXB1Smem) + 15) & ~size_t(15);
    size_t p_off_h2 = (p_off_h1 + PERIOD * PTX_H_STRIDE * sizeof(__half) + 15) & ~size_t(15);
    eng->smem_ptx_b1 = static_cast<int>(p_off_h2 + PERIOD * PTX_H_STRIDE * sizeof(__half));
    eng->smem_ptx_tc = static_cast<int>((sizeof(PTXTCWorkspaceCompact) + 15) & ~size_t(15));

    cudaFuncSetAttribute(megakernel_generate<__half, __half, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_fp16);
    cudaFuncSetAttribute(megakernel_generate<float,  float,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_fp32);
    cudaFuncSetAttribute(megakernel_generate_fp16_1024,              cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_fp16_fast);
    cudaFuncSetAttribute(megakernel_forward<__half,  __half, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_fp16);
    cudaFuncSetAttribute(megakernel_forward<float,   float,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_fp32);
    cudaFuncSetAttribute(tc_megakernel_generate,                     cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_tc);
    cudaFuncSetAttribute(tc_megakernel_forward,                      cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_tc);
    cudaFuncSetAttribute(ptx_b1_megakernel_generate<false>,          cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_b1);
    cudaFuncSetAttribute(ptx_b1_megakernel_generate<true>,           cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_b1);
    cudaFuncSetAttribute(ptx_tc_megakernel_generate,                 cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_tc);
    cudaFuncSetAttribute(ptx_tc_megakernel_forward,                  cudaFuncAttributeMaxDynamicSharedMemorySize, eng->smem_ptx_tc);

    cudaDeviceGetAttribute(&eng->l2_persist_max, cudaDevAttrMaxPersistingL2CacheSize, 0);
    if (eng->l2_persist_max > 0) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, eng->l2_persist_max);
    }

    cudaStreamSynchronize(eng->stream);
    return eng;
}

DAUGHTER_API void daughter_destroy(DaughterEngine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    if (eng->d_weights_fp32)   cudaFree(eng->d_weights_fp32);
    if (eng->d_weights_fp16)   cudaFree(eng->d_weights_fp16);
    if (eng->d_prompt_ids)     cudaFree(eng->d_prompt_ids);
    if (eng->d_prompt_offsets) cudaFree(eng->d_prompt_offsets);
    if (eng->d_prompt_lens)    cudaFree(eng->d_prompt_lens);
    if (eng->d_out_tokens)     cudaFree(eng->d_out_tokens);
    if (eng->d_H2_scratch)     cudaFree(eng->d_H2_scratch);
    if (eng->d_tc_H1)          cudaFree(eng->d_tc_H1);
    if (eng->d_tc_H2)          cudaFree(eng->d_tc_H2);
    if (eng->d_coop_state)     cudaFree(eng->d_coop_state);
    if (eng->d_out_logprobs)   cudaFree(eng->d_out_logprobs);
    if (eng->ev_start)         cudaEventDestroy(eng->ev_start);
    if (eng->ev_stop)          cudaEventDestroy(eng->ev_stop);
    if (eng->stream)           cudaStreamDestroy(eng->stream);
    delete eng;
}

DAUGHTER_API int daughter_vocab_size(const DaughterEngine* eng) { return eng ? VOCAB : 0; }
DAUGHTER_API int daughter_period(const DaughterEngine* eng) { return eng ? PERIOD : 0; }
DAUGHTER_API const char* daughter_vocab_token(const DaughterEngine* eng, int id) {
    if (!eng || id < 0 || id >= VOCAB) return "";
    return eng->vocab[id].c_str();
}

DAUGHTER_API int daughter_encode(const DaughterEngine* eng, const char* utf8_text, int* out_ids, int max_ids) {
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

DAUGHTER_API int daughter_decode(const DaughterEngine* eng, const int* ids, int n_ids, char* out_utf8, int max_bytes) {
    if (!eng || !ids || !out_utf8 || max_bytes <= 0) return 0;
    int pos = 0;
    for (int i = 0; i < n_ids; ++i) {
        int id = ids[i];
        const std::string& tok = (id >= 0 && id < VOCAB) ? eng->vocab[id] : eng->vocab[1];
        if (pos + static_cast<int>(tok.size()) >= max_bytes) break;
        std::memcpy(out_utf8 + pos, tok.data(), tok.size());
        pos += static_cast<int>(tok.size());
    }
    out_utf8[pos] = '\0';
    return pos;
}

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
) {
    if (!eng || !prompt_ids || prompt_len <= 0 || batch_size <= 0 || n_gen <= 0 || !out_tokens) return -1;
    if (!ensure_buf(&eng->d_prompt_ids, eng->cap_prompt_ids, static_cast<size_t>(prompt_len))) return -2;
    size_t total_out = static_cast<size_t>(batch_size) * static_cast<size_t>(n_gen);
    if (!ensure_buf(&eng->d_out_tokens, eng->cap_out_tokens, total_out)) return -3;

    cudaMemcpyAsync(eng->d_prompt_ids, prompt_ids, prompt_len * sizeof(int), cudaMemcpyHostToDevice, eng->stream);

    DaughterPrecision eff = precision;
    if (eff == DAUGHTER_AUTO) {
        eff = (batch_size >= 256) ? DAUGHTER_PTX_TC : DAUGHTER_PTX_B1;
    }

    if (eff == DAUGHTER_FP32) {
        size_t need_h2 = static_cast<size_t>(batch_size) * PERIOD * D;
        if (!ensure_buf(&eng->d_H2_scratch, eng->cap_H2_blocks, need_h2)) return -4;
        pin_weights_l2(eng, 0);
        ModelWeights<float> W{eng->d_weights_fp32};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        megakernel_generate<float, float, false><<<batch_size, BLOCK_THREADS, eng->smem_fp32, eng->stream>>>(
            W, eng->d_prompt_ids, nullptr, nullptr, prompt_len, n_gen, temperature, seed,
            eng->d_H2_scratch, eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (eff == DAUGHTER_FP16_COOP && batch_size == 1) {
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        void* args[] = {
            &W, &eng->d_coop_state, &eng->d_prompt_ids, &prompt_len,
            &n_gen, &temperature, &seed, &eng->d_out_tokens
        };
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        cudaError_t lerr = cudaLaunchCooperativeKernel(
            (void*)coop_b1_generate_kernel<__half, true>,
            dim3(COOP_G), dim3(COOP_THREADS), args, 0, eng->stream
        );
        if (lerr != cudaSuccess) {
            fprintf(stderr, "[daughter_cuda] Coop launch error: %s\n", cudaGetErrorString(lerr));
            return static_cast<int>(lerr);
        }
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (eff == DAUGHTER_FP16_TC) {
        if (!ensure_tc_kv(eng, batch_size)) return -4;
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        int grid = (batch_size + TC_M - 1) / TC_M;
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        tc_megakernel_generate<<<grid, TC_THREADS, eng->smem_tc, eng->stream>>>(
            W, eng->d_prompt_ids, prompt_len, batch_size, n_gen, temperature, seed,
            eng->d_tc_H1, eng->d_tc_H2, eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (eff == DAUGHTER_PTX_TC) {
        if (!ensure_tc_kv(eng, batch_size)) return -4;
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        MMAWeights WM{eng->d_weights_mma};
        int grid = (batch_size + PTX_TC_M - 1) / PTX_TC_M;
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        ptx_tc_megakernel_generate<<<grid, PTX_TC_THREADS, eng->smem_ptx_tc, eng->stream>>>(
            W, WM, eng->d_prompt_ids, prompt_len, batch_size, n_gen, temperature, seed,
            eng->d_tc_H1, eng->d_tc_H2, eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (eff == DAUGHTER_PTX_B1) {
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        MMAWeights WM{eng->d_weights_mma};
        bool needs_tc_reset = (prompt_len > 12) || (prompt_len + n_gen - 1 > PERIOD);
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        if (needs_tc_reset) {
            ptx_b1_megakernel_generate<true><<<batch_size, PTX_B1_THREADS, eng->smem_ptx_b1, eng->stream>>>(
                W, WM, eng->d_prompt_ids, nullptr, nullptr, prompt_len, n_gen, temperature, seed,
                eng->d_out_tokens
            );
        } else {
            ptx_b1_megakernel_generate<false><<<batch_size, PTX_B1_THREADS, eng->smem_ptx_b1, eng->stream>>>(
                W, WM, eng->d_prompt_ids, nullptr, nullptr, prompt_len, n_gen, temperature, seed,
                eng->d_out_tokens
            );
        }
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else {
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        megakernel_generate_fp16_1024<<<batch_size, FAST_THREADS, eng->smem_fp16_fast, eng->stream>>>(
            W, eng->d_prompt_ids, nullptr, nullptr, prompt_len, n_gen, temperature, seed,
            eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    }

    cudaMemcpyAsync(out_tokens, eng->d_out_tokens, total_out * sizeof(int), cudaMemcpyDeviceToHost, eng->stream);
    cudaError_t err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[daughter_cuda] CUDA error: %s\n", cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    if (out_kernel_ms) cudaEventElapsedTime(out_kernel_ms, eng->ev_start, eng->ev_stop);
    return 0;
}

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
) {
    if (!eng || !prompt_ids || !prompt_offsets || !prompt_lens || batch_size <= 0 || n_gen <= 0 || !out_tokens) return -1;
    size_t total_p = 0;
    for (int b = 0; b < batch_size; ++b) {
        size_t end = static_cast<size_t>(prompt_offsets[b] + prompt_lens[b]);
        if (end > total_p) total_p = end;
    }
    if (!ensure_buf(&eng->d_prompt_ids, eng->cap_prompt_ids, total_p)) return -2;
    if (static_cast<size_t>(batch_size) > eng->cap_prompt_meta) {
        if (eng->d_prompt_offsets) cudaFree(eng->d_prompt_offsets);
        if (eng->d_prompt_lens) cudaFree(eng->d_prompt_lens);
        if (cudaMalloc(&eng->d_prompt_offsets, batch_size * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&eng->d_prompt_lens, batch_size * sizeof(int)) != cudaSuccess) return -2;
        eng->cap_prompt_meta = batch_size;
    }
    size_t total_out = static_cast<size_t>(batch_size) * static_cast<size_t>(n_gen);
    if (!ensure_buf(&eng->d_out_tokens, eng->cap_out_tokens, total_out)) return -3;

    cudaMemcpyAsync(eng->d_prompt_ids,     prompt_ids,     total_p * sizeof(int),    cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_prompt_offsets, prompt_offsets, batch_size * sizeof(int), cudaMemcpyHostToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_prompt_lens,    prompt_lens,    batch_size * sizeof(int), cudaMemcpyHostToDevice, eng->stream);

    if (precision == DAUGHTER_FP32) {
        size_t need_h2 = static_cast<size_t>(batch_size) * PERIOD * D;
        if (!ensure_buf(&eng->d_H2_scratch, eng->cap_H2_blocks, need_h2)) return -4;
        pin_weights_l2(eng, 0);
        ModelWeights<float> W{eng->d_weights_fp32};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        megakernel_generate<float, float, false><<<batch_size, BLOCK_THREADS, eng->smem_fp32, eng->stream>>>(
            W, eng->d_prompt_ids, eng->d_prompt_offsets, eng->d_prompt_lens, 0, n_gen, temperature, seed,
            eng->d_H2_scratch, eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (precision == DAUGHTER_PTX_B1 || precision == DAUGHTER_AUTO) {
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        MMAWeights WM{eng->d_weights_mma};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        ptx_b1_megakernel_generate<true><<<batch_size, PTX_B1_THREADS, eng->smem_ptx_b1, eng->stream>>>(
            W, WM, eng->d_prompt_ids, eng->d_prompt_offsets, eng->d_prompt_lens, 0, n_gen, temperature, seed,
            eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else {
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        megakernel_generate_fp16_1024<<<batch_size, FAST_THREADS, eng->smem_fp16_fast, eng->stream>>>(
            W, eng->d_prompt_ids, eng->d_prompt_offsets, eng->d_prompt_lens, 0, n_gen, temperature, seed,
            eng->d_out_tokens
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    }

    cudaMemcpyAsync(out_tokens, eng->d_out_tokens, total_out * sizeof(int), cudaMemcpyDeviceToHost, eng->stream);
    cudaError_t err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (out_kernel_ms) cudaEventElapsedTime(out_kernel_ms, eng->ev_start, eng->ev_stop);
    return 0;
}

DAUGHTER_API int daughter_forward(
    DaughterEngine* eng,
    const int* ids,
    int batch_size,
    int seq_len,
    DaughterPrecision precision,
    float* out_logprobs,
    float* out_kernel_ms
) {
    if (!eng || !ids || batch_size <= 0 || seq_len <= 0 || seq_len > PERIOD || !out_logprobs) return -1;
    size_t n_in  = static_cast<size_t>(batch_size) * seq_len;
    size_t n_out = n_in * VOCAB;
    if (!ensure_buf(&eng->d_prompt_ids, eng->cap_prompt_ids, n_in)) return -2;
    if (!ensure_buf(&eng->d_out_logprobs, eng->cap_out_logprobs, n_out)) return -3;

    cudaMemcpyAsync(eng->d_prompt_ids, ids, n_in * sizeof(int), cudaMemcpyHostToDevice, eng->stream);

    if (precision == DAUGHTER_FP32) {
        size_t need_h2 = static_cast<size_t>(batch_size) * PERIOD * D;
        if (!ensure_buf(&eng->d_H2_scratch, eng->cap_H2_blocks, need_h2)) return -4;
        pin_weights_l2(eng, 0);
        ModelWeights<float> W{eng->d_weights_fp32};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        megakernel_forward<float, float, false><<<batch_size, BLOCK_THREADS, eng->smem_fp32, eng->stream>>>(
            W, eng->d_prompt_ids, seq_len, eng->d_H2_scratch, eng->d_out_logprobs
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (precision == DAUGHTER_FP16_TC) {
        if (!ensure_tc_kv(eng, batch_size)) return -4;
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        int grid = (batch_size + TC_M - 1) / TC_M;
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        tc_megakernel_forward<<<grid, TC_THREADS, eng->smem_tc, eng->stream>>>(
            W, eng->d_prompt_ids, batch_size, seq_len, eng->d_tc_H1, eng->d_tc_H2, eng->d_out_logprobs
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else if (precision == DAUGHTER_PTX_TC || (precision == DAUGHTER_AUTO && batch_size >= 64)) {
        if (!ensure_tc_kv(eng, batch_size)) return -4;
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        MMAWeights WM{eng->d_weights_mma};
        int grid = (batch_size + PTX_TC_M - 1) / PTX_TC_M;
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        ptx_tc_megakernel_forward<<<grid, PTX_TC_THREADS, eng->smem_ptx_tc, eng->stream>>>(
            W, WM, eng->d_prompt_ids, batch_size, seq_len, eng->d_tc_H1, eng->d_tc_H2, eng->d_out_logprobs
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    } else {
        pin_weights_l2(eng, 1);
        ModelWeights<__half> W{eng->d_weights_fp16};
        if (out_kernel_ms) cudaEventRecord(eng->ev_start, eng->stream);
        megakernel_forward<__half, __half, true><<<batch_size, BLOCK_THREADS, eng->smem_fp16, eng->stream>>>(
            W, eng->d_prompt_ids, seq_len, nullptr, eng->d_out_logprobs
        );
        if (out_kernel_ms) cudaEventRecord(eng->ev_stop, eng->stream);
    }

    cudaMemcpyAsync(out_logprobs, eng->d_out_logprobs, n_out * sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
    cudaError_t err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[daughter_cuda] CUDA error: %s\n", cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    if (out_kernel_ms) cudaEventElapsedTime(out_kernel_ms, eng->ev_start, eng->ev_stop);
    return 0;
}

DAUGHTER_API void daughter_sync(DaughterEngine* eng) {
    if (eng && eng->stream) cudaStreamSynchronize(eng->stream);
}

} // extern "C"
