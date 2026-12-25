#pragma once

#include "daughter_common.cuh"

// ============================================================================
// 1024-THREAD (64 HALF-WARPS = 32 WARPS = FULL SM CAPACITY) + __hfma2 MEGAKERNEL
//   - 100% SM warp occupancy (8 warps/scheduler on Ampere sm_86) for peak B=1 latency!
//   - All H1 (32 KB) + H2 (32 KB) KV caches stay 100% inside shared memory (0 DRAM KV!)
//   - Native half2 (__hfma2) matvecs cut register pressure in half & triple ALU throughput!
//   - Batched K=8/K=4 window-reset prefill inside the same single kernel launch!
// ============================================================================
static constexpr int FAST_THREADS = 1024; // 64 half-warps = 32 warps

struct FastSmem {
    float  partial[2][16][D]; // 16,384 B
    float  x[D];              //    512 B
    __half h_h[D];            //    256 B
    __half act_h[D];          //    256 B
    __half ctx0_h[D];         //    256 B
    __half ctx1_h[D];         //    256 B
    __half q_h[4][D];         //  1,024 B
    float  c[2][PERIOD];      //  1,024 B
    float  p[2][PERIOD];      //  1,024 B
    float  a[2][PERIOD];      //  1,024 B
    float  red[32];           //    128 B
    int    window[PERIOD];    //    512 B
    int    sampled_tok;       //      4 B
};
// Total smem with H1 (32 KB) + H2 (32 KB): ~87.6 KB (< 101,376 B optinSmem!)

__device__ __forceinline__ void fast_rms_norm_to_half(
    const float* __restrict__ s_x,
    __half* __restrict__ s_h,
    __half* __restrict__ kv_row // nullable
) {
    int tid = threadIdx.x;
    if (tid < 32) {
        float4 v = *reinterpret_cast<const float4*>(s_x + tid * 4);
        float sq = warp_reduce_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
        __half2 h0 = __float22half2_rn(make_float2(v.x * inv_rms, v.y * inv_rms));
        __half2 h1 = __float22half2_rn(make_float2(v.z * inv_rms, v.w * inv_rms));
        __half2* dst = reinterpret_cast<__half2*>(s_h) + tid * 2;
        dst[0] = h0; dst[1] = h1;
        if (kv_row != nullptr) {
            __half2* kvd = reinterpret_cast<__half2*>(kv_row) + tid * 2;
            kvd[0] = h0; kvd[1] = h1;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void fast_two_head_softmax(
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

// Batched multi-token prefill for 1024-thread kernel (K=8 in L0, K=4 in L1, __hfma2!)
__device__ __forceinline__ void fast_prefill_batched(
    const ModelWeights<__half>& W,
    FastSmem& ws,
    __half* __restrict__ H1_base,
    __half* __restrict__ H2_base,
    int T_pre
) {
    const int tid = threadIdx.x;
    const int hw  = tid >> 4;   // 0..63
    const int hl  = tid & 15;   // 0..15
    const int d0  = hl * 8;

    // PHASE A: Layer 0 in chunks of K = 8
    for (int t0 = 0; t0 < T_pre; t0 += 8) {
        int k_cnt = (T_pre - t0 < 8) ? (T_pre - t0) : 8;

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
            fast_two_head_softmax(score, t, ws.red, ws.a);

            if (hw < 16) {
                int head = hw >> 3;
                int hw_h = hw & 7;
                const __half* Vh = W.V(head);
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
            // RMSNorm partial[0][k] -> half stored in partial[1][k] (first 64 floats = 128 halfs)
            if (tid < 32) {
                float4 v = *reinterpret_cast<const float4*>(ws.partial[0][k] + tid * 4);
                float sq = warp_reduce_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
                float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
                __half2* dst = reinterpret_cast<__half2*>(ws.partial[1][k]) + tid * 2;
                dst[0] = __float22half2_rn(make_float2(v.x * inv, v.y * inv));
                dst[1] = __float22half2_rn(make_float2(v.z * inv, v.w * inv));
            }
            __syncthreads();
        }

        // Batched Layer 0 MLP1 (64 half-warps -> ONLY 2 rows/hw!)
        {
            const __half* W1 = W.W0_mlp1();
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int r = hw + iter * 64;
                Half8 w = load8_h2_global(W1 + r * D + d0);
                for (int k = 0; k < k_cnt; ++k) {
                    Half8 xr = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[1][k]) + d0);
                    float s = hw_reduce_sum(dot8_h2(w, xr));
                    if (hl == 0) reinterpret_cast<__half*>(ws.partial[0][8 + k])[r] = __float2half(fmaxf(s, 0.0f));
                }
            }
            __syncthreads();

            const __half* W2 = W.W0_mlp2();
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int r = hw + iter * 64;
                Half8 w = load8_h2_global(W2 + r * D + d0);
                for (int k = 0; k < k_cnt; ++k) {
                    Half8 ar = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[0][8 + k]) + d0);
                    float s = hw_reduce_sum(dot8_h2(w, ar));
                    if (hl == 0) ws.partial[0][k][r] += s;
                }
            }
            __syncthreads();
        }

        if (hw < k_cnt) {
            int k = hw;
            int t = t0 + k;
            float v[8];
            load8_raw(ws.partial[0][k] + d0, v);
            store8_half(H2_base + t * D + d0, v);
            float sq = hw_reduce_sum(dot8(v, v));
            float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < 8; ++m) v[m] *= inv;
            store8_half(H1_base + t * D + d0, v);
        }
        __syncthreads();
    }

    // PHASE B: Layer 1 in chunks of K = 4
    for (int t0 = 0; t0 < T_pre; t0 += 4) {
        int k_cnt = (T_pre - t0 < 4) ? (T_pre - t0) : 4;

        if (hw < k_cnt) {
            int k = hw;
            float xv[8];
            load8_raw(H2_base + (t0 + k) * D + d0, xv);
            *reinterpret_cast<float4*>(&ws.partial[1][8 + k][d0 + 0]) = make_float4(xv[0], xv[1], xv[2], xv[3]);
            *reinterpret_cast<float4*>(&ws.partial[1][8 + k][d0 + 4]) = make_float4(xv[4], xv[5], xv[6], xv[7]);
        }
        __syncthreads();

        // Batched L1_M (512 rows / 64 hw = 8 rows/hw, __hfma2!)
        {
            const __half* LM = W.L1_M();
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                int r = hw + iter * 64;
                int q_idx = r >> 7;
                int col   = r & 127;
                Half8 w = load8_h2_global(LM + r * D + d0);
                for (int k = 0; k < k_cnt; ++k) {
                    Half8 hr = load8_h2_raw(H1_base + (t0 + k) * D + d0);
                    float s = hw_reduce_sum(dot8_h2(w, hr)) * SCALE_M1_DN;
                    if (hl == 0) reinterpret_cast<__half*>(ws.partial[0][k * 4 + q_idx])[col] = __float2half(s);
                }
            }
            __syncthreads();
        }

        // Layer 1 Attention for each k = 0..k_cnt-1 (64 half-warps = 32/head!)
        for (int k = 0; k < k_cnt; ++k) {
            int t = t0 + k;
            int head = hw >> 5;   // 0 or 1
            int hw_h = hw & 31;   // 0..31
            Half8 qp = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[0][k * 4 + head * 2 + 0]) + d0);
            Half8 qc = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[0][k * 4 + head * 2 + 1]) + d0);
            for (int jj = hw_h; jj <= t; jj += 32) {
                Half8 hj = load8_h2_raw(H1_base + jj * D + d0);
                float dc = hw_reduce_sum(dot8_h2(qc, hj));
                float dp = hw_reduce_sum(dot8_h2(qp, hj));
                if (hl == 0) { ws.c[head][jj] = dc; ws.p[head][jj] = dp; }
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
            fast_two_head_softmax(score, t, ws.red, ws.a);

            if (tid < 256) {
                int h = tid >> 7;
                int d = tid & 127;
                float acc = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    acc = fmaf(ws.a[h][j], __half2float(H1_base[j * D + d]), acc);
                }
                reinterpret_cast<__half*>(ws.partial[1][h * 4 + k])[d] = __float2half(acc);
            }
            __syncthreads();
        }

        // Batched L1_Wvo (2 rows/hw!)
        {
            const __half* Wvo0 = W.L1_Wvo();
            const __half* Wvo1 = W.L1_Wvo() + 128 * D;
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int r = hw + iter * 64;
                Half8 w0 = load8_h2_global(Wvo0 + r * D + d0);
                Half8 w1 = load8_h2_global(Wvo1 + r * D + d0);
                for (int k = 0; k < k_cnt; ++k) {
                    Half8 c0r = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[1][0 + k]) + d0);
                    Half8 c1r = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[1][4 + k]) + d0);
                    float s = hw_reduce_sum(dot8_h2(w0, c0r) + dot8_h2(w1, c1r)) * SCALE_WVO_DN;
                    if (hl == 0) ws.partial[1][8 + k][r] += s;
                }
            }
            __syncthreads();
        }

        // RMSNorm X1 -> half in partial[1][0..k_cnt-1]
        if (hw < k_cnt) {
            int k = hw;
            float v[8];
            load8_raw(ws.partial[1][8 + k] + d0, v);
            float sq = hw_reduce_sum(dot8(v, v));
            float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < 8; ++m) v[m] *= inv;
            store8_half(reinterpret_cast<__half*>(ws.partial[1][k]) + d0, v);
        }
        __syncthreads();

        // Batched Layer 1 MLP1 & MLP2 (2 rows/hw each!)
        {
            const __half* W1 = W.W1_mlp1();
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int r = hw + iter * 64;
                Half8 w = load8_h2_global(W1 + r * D + d0);
                for (int k = 0; k < k_cnt; ++k) {
                    Half8 hr = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[1][k]) + d0);
                    float s = hw_reduce_sum(dot8_h2(w, hr));
                    if (hl == 0) reinterpret_cast<__half*>(ws.partial[1][12 + k])[r] = __float2half(fmaxf(s, 0.0f));
                }
            }
            __syncthreads();

            const __half* W2 = W.W1_mlp2();
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int r = hw + iter * 64;
                Half8 w = load8_h2_global(W2 + r * D + d0);
                for (int k = 0; k < k_cnt; ++k) {
                    Half8 ar = load8_h2_raw(reinterpret_cast<const __half*>(ws.partial[1][12 + k]) + d0);
                    float s = hw_reduce_sum(dot8_h2(w, ar));
                    if (hl == 0) ws.partial[1][8 + k][r] += s;
                }
            }
            __syncthreads();
        }

        // Final RMSNorm -> store H2[t0+k]!
        if (hw < k_cnt) {
            int k = hw;
            int t = t0 + k;
            float v[8];
            load8_raw(ws.partial[1][8 + k] + d0, v);
            float sq = hw_reduce_sum(dot8(v, v));
            float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < 8; ++m) v[m] *= inv;
            store8_half(H2_base + t * D + d0, v);
        }
        __syncthreads();
    }
}

// Single token step with 1024 threads (64 half-warps) + __hfma2!
__device__ __forceinline__ void fast_run_token_step(
    const ModelWeights<__half>& W,
    FastSmem& ws,
    __half* __restrict__ H1_base,
    __half* __restrict__ H2_base,
    int t,
    bool do_output,
    float temperature,
    uint64_t& rng_state
) {
    const int tid = threadIdx.x;
    const int hw  = tid >> 4;   // 0..63
    const int hl  = tid & 15;   // 0..15
    const int d0  = hl * 8;
    const int tok_t = ws.window[t];

    // 1. LAYER 0 ATTENTION (0 matmuls!)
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
        fast_two_head_softmax(score, t, ws.red, ws.a);

        if (hw < 32) {
            int head = hw >> 4;
            int hw_h = hw & 15;
            const __half* Vh = W.V(head);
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
        }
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

    // 2. LAYER 0 MLP (ONLY 2 rows/hw + __hfma2!)
    fast_rms_norm_to_half(ws.x, ws.h_h, nullptr);
    {
        Half8 xh = load8_h2_raw(ws.h_h + d0);
        const __half* W1 = W.W0_mlp1();
        Half8 w0 = load8_h2_global(W1 + (hw +  0) * D + d0);
        Half8 w1 = load8_h2_global(W1 + (hw + 64) * D + d0);
        float s0 = hw_reduce_sum(dot8_h2(w0, xh));
        float s1 = hw_reduce_sum(dot8_h2(w1, xh));
        if (hl == 0) {
            ws.act_h[hw +  0] = __float2half(fmaxf(s0, 0.0f));
            ws.act_h[hw + 64] = __float2half(fmaxf(s1, 0.0f));
        }
        __syncthreads();

        Half8 ah = load8_h2_raw(ws.act_h + d0);
        const __half* W2 = W.W0_mlp2();
        w0 = load8_h2_global(W2 + (hw +  0) * D + d0);
        w1 = load8_h2_global(W2 + (hw + 64) * D + d0);
        s0 = hw_reduce_sum(dot8_h2(w0, ah));
        s1 = hw_reduce_sum(dot8_h2(w1, ah));
        if (hl == 0) {
            ws.x[hw +  0] += s0;
            ws.x[hw + 64] += s1;
        }
        __syncthreads();
    }

    // 3. LAYER 1 ATTENTION (L1_M = 8 rows/hw, H1 dots = 32 hw/head, L1_Wvo = 2 rows/hw!)
    fast_rms_norm_to_half(ws.x, ws.h_h, H1_base + t * D);
    {
        Half8 hh = load8_h2_raw(ws.h_h + d0);
        const __half* LM = W.L1_M();
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int rbase = hw + iter * 256;
            Half8 w0 = load8_h2_global(LM + (rbase +   0) * D + d0);
            Half8 w1 = load8_h2_global(LM + (rbase +  64) * D + d0);
            Half8 w2 = load8_h2_global(LM + (rbase + 128) * D + d0);
            Half8 w3 = load8_h2_global(LM + (rbase + 192) * D + d0);
            float s0 = hw_reduce_sum(dot8_h2(w0, hh)) * SCALE_M1_DN;
            float s1 = hw_reduce_sum(dot8_h2(w1, hh)) * SCALE_M1_DN;
            float s2 = hw_reduce_sum(dot8_h2(w2, hh)) * SCALE_M1_DN;
            float s3 = hw_reduce_sum(dot8_h2(w3, hh)) * SCALE_M1_DN;
            if (hl == 0) {
                ws.q_h[iter * 2 + 0][hw +  0] = __float2half(s0);
                ws.q_h[iter * 2 + 0][hw + 64] = __float2half(s1);
                ws.q_h[iter * 2 + 1][hw +  0] = __float2half(s2);
                ws.q_h[iter * 2 + 1][hw + 64] = __float2half(s3);
            }
        }
        __syncthreads();

        // 32 half-warps per head over H1[0..t]!
        int head = hw >> 5; // 0 or 1
        int hw_h = hw & 31; // 0..31
        Half8 qp = load8_h2_raw(ws.q_h[head * 2 + 0] + d0);
        Half8 qc = load8_h2_raw(ws.q_h[head * 2 + 1] + d0);
        for (int jj = hw_h; jj <= t; jj += 32) {
            Half8 hj = load8_h2_raw(H1_base + jj * D + d0);
            float dc = hw_reduce_sum(dot8_h2(qc, hj));
            float dp = hw_reduce_sum(dot8_h2(qp, hj));
            if (hl == 0) { ws.c[head][jj] = dc; ws.p[head][jj] = dp; }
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
        fast_two_head_softmax(score, t, ws.red, ws.a);

        // Weighted sum H1 -> ctx0_h, ctx1_h (32 half-warps = 16/head)
        if (hw < 32) {
            int h = hw >> 4;
            int hh_i = hw & 15;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int jj = hh_i; jj <= t; jj += 16) {
                float aw = ws.a[h][jj];
                float hj[8];
                load8_raw(H1_base + jj * D + d0, hj);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = fmaf(aw, hj[k], acc[k]);
            }
            *reinterpret_cast<float4*>(&ws.partial[h][hh_i][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *reinterpret_cast<float4*>(&ws.partial[h][hh_i][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
        __syncthreads();

        if (tid < 256) {
            int h = tid >> 7;
            int d = tid & 127;
            int n_active = (t + 1 < 16) ? (t + 1) : 16;
            float sum = 0.0f;
            for (int h_i = 0; h_i < n_active; ++h_i) sum += ws.partial[h][h_i][d];
            if (h == 0) ws.ctx0_h[d] = __float2half(sum);
            else        ws.ctx1_h[d] = __float2half(sum);
        }
        __syncthreads();

        // L1_Wvo: ONLY 2 rows/hw (4 LDG.128)!
        Half8 c0h = load8_h2_raw(ws.ctx0_h + d0);
        Half8 c1h = load8_h2_raw(ws.ctx1_h + d0);
        const __half* Wvo0 = W.L1_Wvo();
        const __half* Wvo1 = W.L1_Wvo() + 128 * D;
        Half8 w0a = load8_h2_global(Wvo0 + (hw +  0) * D + d0);
        Half8 w1a = load8_h2_global(Wvo1 + (hw +  0) * D + d0);
        Half8 w0b = load8_h2_global(Wvo0 + (hw + 64) * D + d0);
        Half8 w1b = load8_h2_global(Wvo1 + (hw + 64) * D + d0);
        float sa = hw_reduce_sum(dot8_h2(w0a, c0h) + dot8_h2(w1a, c1h)) * SCALE_WVO_DN;
        float sb = hw_reduce_sum(dot8_h2(w0b, c0h) + dot8_h2(w1b, c1h)) * SCALE_WVO_DN;
        if (hl == 0) {
            ws.x[hw +  0] += sa;
            ws.x[hw + 64] += sb;
        }
        __syncthreads();
    }

    // 4. LAYER 1 MLP (ONLY 2 rows/hw!)
    fast_rms_norm_to_half(ws.x, ws.h_h, nullptr);
    {
        Half8 xh = load8_h2_raw(ws.h_h + d0);
        const __half* W1 = W.W1_mlp1();
        Half8 w0 = load8_h2_global(W1 + (hw +  0) * D + d0);
        Half8 w1 = load8_h2_global(W1 + (hw + 64) * D + d0);
        float s0 = hw_reduce_sum(dot8_h2(w0, xh));
        float s1 = hw_reduce_sum(dot8_h2(w1, xh));
        if (hl == 0) {
            ws.act_h[hw +  0] = __float2half(fmaxf(s0, 0.0f));
            ws.act_h[hw + 64] = __float2half(fmaxf(s1, 0.0f));
        }
        __syncthreads();

        Half8 ah = load8_h2_raw(ws.act_h + d0);
        const __half* W2 = W.W1_mlp2();
        w0 = load8_h2_global(W2 + (hw +  0) * D + d0);
        w1 = load8_h2_global(W2 + (hw + 64) * D + d0);
        s0 = hw_reduce_sum(dot8_h2(w0, ah));
        s1 = hw_reduce_sum(dot8_h2(w1, ah));
        if (hl == 0) {
            ws.x[hw +  0] += s0;
            ws.x[hw + 64] += s1;
        }
        __syncthreads();
    }

    // 5. FINAL RMSNORM + STORE H2[t]
    fast_rms_norm_to_half(ws.x, ws.h_h, H2_base + t * D);
    if (!do_output) return;

    // 6. OUTPUT UNEMBED (6 rows/hw!) + PTR Q (4 rows/hw!) + H2 DOTS (at most 2 iters!) + SAMPLE
    float* s_logits = &ws.partial[0][0][0]; // [384]
    float* s_prob   = &ws.partial[0][3][0]; // [384]
    {
        Half8 hh = load8_h2_raw(ws.h_h + d0);
        const __half* OW = W.OUT_W();
        const __half* B  = W.bias() + t * VOCAB;

        // 384 unembed rows = 6 rows/hw (3 + 3 unrolled!)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int rb = hw + iter * 192;
            Half8 w0 = load8_h2_global(OW + (rb +   0) * D + d0);
            Half8 w1 = load8_h2_global(OW + (rb +  64) * D + d0);
            Half8 w2 = load8_h2_global(OW + (rb + 128) * D + d0);
            float s0 = hw_reduce_sum(dot8_h2(w0, hh));
            float s1 = hw_reduce_sum(dot8_h2(w1, hh));
            float s2 = hw_reduce_sum(dot8_h2(w2, hh));
            if (hl == 0) {
                s_logits[rb +   0] = s0 + load1_global(B + rb +   0);
                s_logits[rb +  64] = s1 + load1_global(B + rb +  64);
                s_logits[rb + 128] = s2 + load1_global(B + rb + 128);
            }
        }
        // 256 ptr Q rows = 4 rows/hw!
        {
            Half8 w0 = load8_h2_global(OW + (VOCAB + hw +   0) * D + d0);
            Half8 w1 = load8_h2_global(OW + (VOCAB + hw +  64) * D + d0);
            Half8 w2 = load8_h2_global(OW + (VOCAB + hw + 128) * D + d0);
            Half8 w3 = load8_h2_global(OW + (VOCAB + hw + 192) * D + d0);
            float s0 = hw_reduce_sum(dot8_h2(w0, hh)) * SCALE_MP_DN;
            float s1 = hw_reduce_sum(dot8_h2(w1, hh)) * SCALE_MP_DN;
            float s2 = hw_reduce_sum(dot8_h2(w2, hh)) * SCALE_MP_DN;
            float s3 = hw_reduce_sum(dot8_h2(w3, hh)) * SCALE_MP_DN;
            if (hl == 0) {
                ws.q_h[0][hw +  0] = __float2half(s0);
                ws.q_h[0][hw + 64] = __float2half(s1);
                ws.q_h[1][hw +  0] = __float2half(s2);
                ws.q_h[1][hw + 64] = __float2half(s3);
            }
        }
        __syncthreads();

        // Pointer dots against H2[0..t]: 64 half-warps -> at most 2 iterations!
        Half8 qp = load8_h2_raw(ws.q_h[0] + d0);
        Half8 qc = load8_h2_raw(ws.q_h[1] + d0);
        for (int jj = hw; jj <= t; jj += 64) {
            Half8 hj = load8_h2_raw(H2_base + jj * D + d0);
            float dc = hw_reduce_sum(dot8_h2(qc, hj));
            float dp = hw_reduce_sum(dot8_h2(qp, hj));
            if (hl == 0) { ws.c[0][jj] = dc; ws.p[0][jj] = dp; }
        }
        __syncthreads();

        // Combined 512-way max/exp/scatter on threads 0..511 (all 1024 sync!)
        int warp  = tid >> 5;
        int wlane = tid & 31;
        float val = -1e30f;
        bool active = false;
        if (tid < 512) {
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
        }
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

        float e = (tid < 512 && active) ? expf(val - gmax) : 0.0f;
        if (tid < VOCAB) s_prob[tid] = e;
        __syncthreads();

        if (tid >= VOCAB && tid < 512 && active) {
            atomicAdd(&s_prob[ws.window[tid - VOCAB]], e);
        }
        __syncthreads();

        if (tid == 1) s_prob[1] = 0.0f;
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
                if (wlane == 0) ws.red[16] = logf(fmaxf(gm, 1e-38f));
            }
            __syncthreads();
            float log_mp = ws.red[16];
            float inv_t = 1.0f / temperature;
            if (tid < VOCAB) {
                float pv = s_prob[tid];
                s_prob[tid] = (pv > 0.0f) ? expf((logf(pv) - log_mp) * inv_t) : 0.0f;
            }
            __syncthreads();
        }

        if (warp == 0) {
            float lane_sum = 0.0f; float vals[12];
            #pragma unroll
            for (int k = 0; k < 12; ++k) { vals[k] = s_prob[wlane * 12 + k]; lane_sum += vals[k]; }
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

__global__ __launch_bounds__(FAST_THREADS, 1)
void megakernel_generate_fp16_1024(
    ModelWeights<__half> W,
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
    FastSmem& ws = *reinterpret_cast<FastSmem*>(smem_raw);
    size_t off_h1 = (sizeof(FastSmem) + 15) & ~size_t(15);
    __half* H1 = reinterpret_cast<__half*>(smem_raw + off_h1);
    size_t off_h2 = (off_h1 + PERIOD * D * sizeof(__half) + 15) & ~size_t(15);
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

    if (L - 1 >= 4) {
        fast_prefill_batched(W, ws, H1, H2, L - 1);
    } else {
        for (int t = 0; t < L - 1; ++t) {
            fast_run_token_step(W, ws, H1, H2, t, false, temperature, rng_state);
        }
    }

    int* seq_out = out_tokens + static_cast<size_t>(seq) * n_gen;
    for (int step = 0; step < n_gen; ++step) {
        int t = L - 1;
        fast_run_token_step(W, ws, H1, H2, t, true, temperature, rng_state);
        int nxt = ws.sampled_tok;
        if (tid == 0) seq_out[step] = nxt;

        if (step + 1 < n_gen) {
            if (L == PERIOD) {
                if (tid < HALF_PERIOD) ws.window[tid] = ws.window[HALF_PERIOD + tid];
                __syncthreads();
                fast_prefill_batched(W, ws, H1, H2, HALF_PERIOD);
                L = HALF_PERIOD;
            }
            if (tid == 0) ws.window[L] = nxt;
            L += 1;
            __syncthreads();
        }
    }
}
