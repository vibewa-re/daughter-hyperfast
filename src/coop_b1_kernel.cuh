#pragma once

#include "daughter_common.cuh"

// ============================================================================
// COOPERATIVE MULTI-SM B=1 ULTRA-LOW-LATENCY PERSISTENT MEGAKERNEL
//   G = 8 SMs × 256 threads = 2,048 threads = 128 half-warps collaborate on
//   ONE single sequence (B = 1) using lock-free L2 acquire/release barriers!
//   - Each SM reads only 1/8th of the model weights (~62 KB/tok from L2!)
//   - Every 128-row MLP & Wvo matvec is ONLY 1 LDG.128 per thread!
//   - Every H1[0..t] and H2[0..t] attention dot-product runs across all 128
//     half-warps in ONE parallel step (ZERO loop over j)!
//   - RMSNorm is fused into the consumer stage via 8-float partial sum_sq!
//   - All ~72 KB of inter-SM state stays 100% resident in the 6 MB L2 cache!
// ============================================================================
static constexpr int COOP_G       = 8;   // 8 collaborating SMs
static constexpr int COOP_THREADS = 256; // 16 half-warps per SM -> 128 half-warps total!

struct CoopState {
    __half H1[PERIOD][D];   // 32 KB (in L2)
    __half H2[PERIOD][D];   // 32 KB (in L2)
    float  x[D];            // 512 B
    float  act[D];          // 512 B
    float  q[4][D];         // 2048 B
    float  ctx[2][D];       // 1024 B
    float  logits[VOCAB];   // 1536 B
    float  c[2][PERIOD];    // 1024 B
    float  p[2][PERIOD];    // 1024 B
    float  sq_part[COOP_G]; // 32 B
    float  partial_v[COOP_G][D];    // 4 KB (L0 V-sum cross-SM reduction)
    float  partial_c0[COOP_G][D];   // 4 KB (L1 ctx0 cross-SM reduction)
    float  partial_c1[COOP_G][D];   // 4 KB (L1 ctx1 cross-SM reduction)
    int    sampled_tok;
    int    barrier_cnt;
    int    barrier_sense;
};

struct CoopSmem {
    float a[2][PERIOD];      // 1024 B
    float prob[VOCAB];       // 1536 B
    float partial[16][D];    // 8192 B (intra-SM reduction for V-sum & ctx)
    float red[16];           // 64 B
    int   window[PERIOD];    // 512 B
};

__device__ __forceinline__ int ld_acquire_gpu(const int* ptr) {
    int v;
    asm volatile("ld.global.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu(int* ptr, int v) {
    asm volatile("st.global.release.gpu.s32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void fast_grid_sync(CoopState* g, int& local_sense) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        int my_sense = local_sense ^ 1;
        int arrived = atomicAdd(&g->barrier_cnt, 1);
        if (arrived == COOP_G - 1) {
            g->barrier_cnt = 0;
            __threadfence();
            st_release_gpu(&g->barrier_sense, my_sense);
        } else {
            while (ld_acquire_gpu(&g->barrier_sense) != my_sense) {}
        }
        local_sense = my_sense;
    }
    __syncthreads();
}

__device__ __forceinline__ void coop_two_head_softmax(
    float val, int t, float* __restrict__ s_red, float out_a[2][PERIOD]
) {
    int tid = threadIdx.x;
    int head = tid >> 7;
    int j    = tid & 127;
    int w_in_h = (tid >> 5) & 3;
    int wlane  = tid & 31;

    float v = (j <= t) ? val : -1e30f;
    float wmax = warp_reduce_max(v);
    if (wlane == 0) s_red[head * 4 + w_in_h] = wmax;
    __syncthreads();

    float hmax = fmaxf(fmaxf(s_red[head * 4 + 0], s_red[head * 4 + 1]),
                       fmaxf(s_red[head * 4 + 2], s_red[head * 4 + 3]));
    float e = (j <= t) ? expf(v - hmax) : 0.0f;
    float wsum = warp_reduce_sum(e);
    if (wlane == 0) s_red[8 + head * 4 + w_in_h] = wsum;
    __syncthreads();

    float hsum = s_red[8 + head * 4 + 0] + s_red[8 + head * 4 + 1]
               + s_red[8 + head * 4 + 2] + s_red[8 + head * 4 + 3];
    if (j <= t) out_a[head][j] = e / hsum;
    __syncthreads();
}

// Compute inv_rms from g->sq_part[0..7] and load normalized g->x[d0..d0+7] into hreg[8]
__device__ __forceinline__ void coop_load_norm_x(const CoopState* g, int d0, float hreg[8]) {
    float sq = g->sq_part[0] + g->sq_part[1] + g->sq_part[2] + g->sq_part[3]
             + g->sq_part[4] + g->sq_part[5] + g->sq_part[6] + g->sq_part[7];
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
    load8_raw(g->x + d0, hreg);
    #pragma unroll
    for (int k = 0; k < 8; ++k) hreg[k] *= inv_rms;
}

template <typename W_T, bool IS_FP16_W>
__device__ __forceinline__ void coop_run_token_step(
    const ModelWeights<W_T>& W,
    CoopState* g,
    CoopSmem& sm,
    int t,
    bool do_output,
    float temperature,
    uint64_t& rng_state,
    int& sense
) {
    const int b    = blockIdx.x;        // 0..7
    const int tid  = threadIdx.x;       // 0..255
    const int hw   = tid >> 4;          // 0..15
    const int hl   = tid & 15;          // 0..15
    const int d0   = hl * 8;
    const int g_hw = b * 16 + hw;       // 0..127 (unique across grid!)
    const int tok_t = sm.window[t];

    // ------------------------------------------------------------------------
    // 1. LAYER 0 ATTENTION (0 matmuls! Each SM computes 1/8th of j, reduces into g->partial_v[b])
    // ------------------------------------------------------------------------
    {
        int head = tid >> 7;
        int j    = tid & 127;
        float score = -1e30f;
        if (j <= t) {
            int tok_j = sm.window[j];
            score = load1_global(W.S_curr(head) + tok_t * VOCAB + tok_j)
                  + load1_global(W.pos(head) + t * PERIOD + j);
            if (j > 0) score += load1_global(W.S_prev(head) + tok_t * VOCAB + sm.window[j - 1]);
        }
        coop_two_head_softmax(score, t, sm.red, sm.a);

        // Each half-warp g_hw (0..127) processes AT MOST ONE position j = g_hw!
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (g_hw <= t) {
            int tj = sm.window[g_hw];
            float a0 = sm.a[0][g_hw];
            float a1 = sm.a[1][g_hw];
            float v0[8], v1[8];
            load8_global(W.V(0) + tj * D + d0, v0);
            load8_global(W.V(1) + tj * D + d0, v1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(a1, v1[k], a0 * v0[k]);
            }
        }
        *reinterpret_cast<float4*>(&sm.partial[hw][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&sm.partial[hw][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        __syncthreads();

        if (tid < D) {
            float sum = 0.0f;
            #pragma unroll
            for (int h_i = 0; h_i < 16; ++h_i) sum += sm.partial[h_i][tid];
            g->partial_v[b][tid] = sum;
        }
        fast_grid_sync(g, sense);

        // Each SM sums its 16 dims (b*16 .. b*16+15) + embed, stores g->x & g->sq_part[b]!
        if (tid < 16) {
            int d = b * 16 + tid;
            float xv = load1_global(W.embed() + tok_t * D + d)
                     + g->partial_v[0][d] + g->partial_v[1][d] + g->partial_v[2][d] + g->partial_v[3][d]
                     + g->partial_v[4][d] + g->partial_v[5][d] + g->partial_v[6][d] + g->partial_v[7][d];
            g->x[d] = xv;
            float sq = xv * xv;
            sq += __shfl_xor_sync(0x0000ffffU, sq, 8, 16);
            sq += __shfl_xor_sync(0x0000ffffU, sq, 4, 16);
            sq += __shfl_xor_sync(0x0000ffffU, sq, 2, 16);
            sq += __shfl_xor_sync(0x0000ffffU, sq, 1, 16);
            if (tid == 0) g->sq_part[b] = sq;
        }
        fast_grid_sync(g, sense);
    }

    // ------------------------------------------------------------------------
    // 2. LAYER 0 MLP1 (1 LDG.128 per thread!) + MLP2 (1 LDG.128 per thread!)
    // ------------------------------------------------------------------------
    {
        float hreg[8];
        coop_load_norm_x(g, d0, hreg);
        float w[8];
        load8_global(W.W0_mlp1() + g_hw * D + d0, w);
        float s = hw_reduce_sum(dot8(w, hreg));
        if (hl == 0) g->act[g_hw] = fmaxf(s, 0.0f);
        fast_grid_sync(g, sense);

        float areg[8];
        load8_raw(g->act + d0, areg);
        load8_global(W.W0_mlp2() + g_hw * D + d0, w);
        s = hw_reduce_sum(dot8(w, areg));
        if (hl == 0) {
            float xv = g->x[g_hw] + s;
            g->x[g_hw] = xv;
            sm.red[hw] = xv * xv;
        }
        __syncthreads();
        if (tid == 0) {
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq += sm.red[i];
            g->sq_part[b] = sq;
        }
        fast_grid_sync(g, sense);
    }

    // ------------------------------------------------------------------------
    // 3. LAYER 1: Store H1[t] + L1_M (4 LDG.128/thread!) + 1-Step H1 Dots + Ctx + L1_Wvo!
    // ------------------------------------------------------------------------
    {
        float hreg[8];
        coop_load_norm_x(g, d0, hreg);
        if (b == 0 && hw == 0) {
            store8_half(g->H1[t] + d0, hreg);
        }
        // 512 rows / 128 half-warps = EXACTLY 4 ROWS PER HALF-WARP!
        const W_T* LM = W.L1_M();
        constexpr float m1_scale = IS_FP16_W ? SCALE_M1_DN : 1.0f;
        float w0[8], w1[8], w2[8], w3[8];
        load8_global(LM + (0 * 128 + g_hw) * D + d0, w0);
        load8_global(LM + (1 * 128 + g_hw) * D + d0, w1);
        load8_global(LM + (2 * 128 + g_hw) * D + d0, w2);
        load8_global(LM + (3 * 128 + g_hw) * D + d0, w3);
        float s0 = hw_reduce_sum(dot8(w0, hreg)) * m1_scale;
        float s1 = hw_reduce_sum(dot8(w1, hreg)) * m1_scale;
        float s2 = hw_reduce_sum(dot8(w2, hreg)) * m1_scale;
        float s3 = hw_reduce_sum(dot8(w3, hreg)) * m1_scale;
        if (hl == 0) {
            g->q[0][g_hw] = s0;
            g->q[1][g_hw] = s1;
            g->q[2][g_hw] = s2;
            g->q[3][g_hw] = s3;
        }
        fast_grid_sync(g, sense);

        // 1-STEP H1 DOT PRODUCTS: 128 half-warps -> half-warp g_hw handles j = g_hw (ZERO LOOP!)
        if (g_hw <= t) {
            float q0p[8], q0c[8], q1p[8], q1c[8], hj[8];
            load8_raw(g->q[0] + d0, q0p);
            load8_raw(g->q[1] + d0, q0c);
            load8_raw(g->q[2] + d0, q1p);
            load8_raw(g->q[3] + d0, q1c);
            load8_raw(g->H1[g_hw] + d0, hj);
            float dc0 = hw_reduce_sum(dot8(q0c, hj));
            float dp0 = hw_reduce_sum(dot8(q0p, hj));
            float dc1 = hw_reduce_sum(dot8(q1c, hj));
            float dp1 = hw_reduce_sum(dot8(q1p, hj));
            if (hl == 0) {
                g->c[0][g_hw] = dc0;
                g->p[0][g_hw] = dp0;
                g->c[1][g_hw] = dc1;
                g->p[1][g_hw] = dp1;
            }
        }
        fast_grid_sync(g, sense);

        // Softmax on every SM + 1-STEP ctx0 & ctx1 accumulation (ZERO LOOP over j!)
        {
            int head = tid >> 7;
            int j    = tid & 127;
            float score = -1e30f;
            if (j <= t) {
                score = g->c[head][j] + ((j > 0) ? g->p[head][j - 1] : 0.0f)
                      + load1_global(W.pos(head) + t * PERIOD + j);
            }
            coop_two_head_softmax(score, t, sm.red, sm.a);
        }

        // Accumulate ctx0 and ctx1 in parallel (g_hw = j)
        float hj[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float a0 = 0.0f, a1 = 0.0f;
        if (g_hw <= t) {
            load8_raw(g->H1[g_hw] + d0, hj);
            a0 = sm.a[0][g_hw];
            a1 = sm.a[1][g_hw];
        }
        // Reduce ctx0 inside block -> g->partial_c0[b]
        *reinterpret_cast<float4*>(&sm.partial[hw][d0 + 0]) = make_float4(a0*hj[0], a0*hj[1], a0*hj[2], a0*hj[3]);
        *reinterpret_cast<float4*>(&sm.partial[hw][d0 + 4]) = make_float4(a0*hj[4], a0*hj[5], a0*hj[6], a0*hj[7]);
        __syncthreads();
        if (tid < D) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) sum += sm.partial[i][tid];
            g->partial_c0[b][tid] = sum;
        }
        __syncthreads();
        // Reduce ctx1 inside block -> g->partial_c1[b]
        *reinterpret_cast<float4*>(&sm.partial[hw][d0 + 0]) = make_float4(a1*hj[0], a1*hj[1], a1*hj[2], a1*hj[3]);
        *reinterpret_cast<float4*>(&sm.partial[hw][d0 + 4]) = make_float4(a1*hj[4], a1*hj[5], a1*hj[6], a1*hj[7]);
        __syncthreads();
        if (tid < D) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) sum += sm.partial[i][tid];
            g->partial_c1[b][tid] = sum;
        }
        fast_grid_sync(g, sense);

        // Sum 8 partial_c0/c1 directly into registers AND run L1_Wvo (2 LDG.128/thread — SAVES 1 FULL GRID SYNC!!)
        float c0r[8], c1r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int dd = d0 + k;
            c0r[k] = g->partial_c0[0][dd] + g->partial_c0[1][dd] + g->partial_c0[2][dd] + g->partial_c0[3][dd]
                   + g->partial_c0[4][dd] + g->partial_c0[5][dd] + g->partial_c0[6][dd] + g->partial_c0[7][dd];
            c1r[k] = g->partial_c1[0][dd] + g->partial_c1[1][dd] + g->partial_c1[2][dd] + g->partial_c1[3][dd]
                   + g->partial_c1[4][dd] + g->partial_c1[5][dd] + g->partial_c1[6][dd] + g->partial_c1[7][dd];
        }
        float wv0[8], wv1[8];
        load8_global(W.L1_Wvo() + g_hw * D + d0, wv0);
        load8_global(W.L1_Wvo() + (128 + g_hw) * D + d0, wv1);
        constexpr float wvo_scale = IS_FP16_W ? SCALE_WVO_DN : 1.0f;
        float s = hw_reduce_sum(dot8(wv0, c0r) + dot8(wv1, c1r)) * wvo_scale;
        if (hl == 0) {
            float xv = g->x[g_hw] + s;
            g->x[g_hw] = xv;
            sm.red[hw] = xv * xv;
        }
        __syncthreads();
        if (tid == 0) {
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq += sm.red[i];
            g->sq_part[b] = sq;
        }
        fast_grid_sync(g, sense);
    }

    // ------------------------------------------------------------------------
    // 4. LAYER 1 MLP1 (1 LDG.128/thread!) + MLP2 (1 LDG.128/thread!)
    // ------------------------------------------------------------------------
    {
        float hreg[8];
        coop_load_norm_x(g, d0, hreg);
        float w[8];
        load8_global(W.W1_mlp1() + g_hw * D + d0, w);
        float s = hw_reduce_sum(dot8(w, hreg));
        if (hl == 0) g->act[g_hw] = fmaxf(s, 0.0f);
        fast_grid_sync(g, sense);

        float areg[8];
        load8_raw(g->act + d0, areg);
        load8_global(W.W1_mlp2() + g_hw * D + d0, w);
        s = hw_reduce_sum(dot8(w, areg));
        if (hl == 0) {
            float xv = g->x[g_hw] + s;
            g->x[g_hw] = xv;
            sm.red[hw] = xv * xv;
        }
        __syncthreads();
        if (tid == 0) {
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq += sm.red[i];
            g->sq_part[b] = sq;
        }
        fast_grid_sync(g, sense);
    }

    // ------------------------------------------------------------------------
    // 5. FINAL RMSNORM + STORE H2[t] + OUT_W (5 LDG.128/thread!) + 1-STEP PTR + SAMPLE
    // ------------------------------------------------------------------------
    {
        float hreg[8];
        coop_load_norm_x(g, d0, hreg);
        if (b == 0 && hw == 0) {
            store8_half(g->H2[t] + d0, hreg);
        }
        if (!do_output) {
            fast_grid_sync(g, sense);
            return;
        }

        // 640 rows / 128 half-warps = EXACTLY 5 ROWS PER HALF-WARP (3 unembed + 2 pointer Q)!
        const W_T* OW = W.OUT_W();
        const W_T* B  = W.bias() + t * VOCAB;
        constexpr float mp_scale = IS_FP16_W ? SCALE_MP_DN : 1.0f;
        float w0[8], w1[8], w2[8], w3[8], w4[8];
        load8_global(OW + (0 * 128 + g_hw) * D + d0, w0);
        load8_global(OW + (1 * 128 + g_hw) * D + d0, w1);
        load8_global(OW + (2 * 128 + g_hw) * D + d0, w2);
        load8_global(OW + (3 * 128 + g_hw) * D + d0, w3);
        load8_global(OW + (4 * 128 + g_hw) * D + d0, w4);
        float s0 = hw_reduce_sum(dot8(w0, hreg));
        float s1 = hw_reduce_sum(dot8(w1, hreg));
        float s2 = hw_reduce_sum(dot8(w2, hreg));
        float s3 = hw_reduce_sum(dot8(w3, hreg)) * mp_scale;
        float s4 = hw_reduce_sum(dot8(w4, hreg)) * mp_scale;
        if (hl == 0) {
            g->logits[0 * 128 + g_hw] = s0 + load1_global(B + 0 * 128 + g_hw);
            g->logits[1 * 128 + g_hw] = s1 + load1_global(B + 1 * 128 + g_hw);
            g->logits[2 * 128 + g_hw] = s2 + load1_global(B + 2 * 128 + g_hw);
            g->q[0][g_hw] = s3;
            g->q[1][g_hw] = s4;
        }
        fast_grid_sync(g, sense);

        // 1-STEP POINTER DOTS across 128 half-warps!
        if (g_hw <= t) {
            float qp[8], qc[8], hj[8];
            load8_raw(g->q[0] + d0, qp);
            load8_raw(g->q[1] + d0, qc);
            load8_raw(g->H2[g_hw] + d0, hj);
            float dc = hw_reduce_sum(dot8(qc, hj));
            float dp = hw_reduce_sum(dot8(qp, hj));
            if (hl == 0) {
                g->c[0][g_hw] = dc;
                g->p[0][g_hw] = dp;
            }
        }
        fast_grid_sync(g, sense);

        // Block 0 does combined softmax + scatter + sampling (takes ~250 ns!)
        if (b == 0) {
            int warp = tid >> 5, wlane = tid & 31;
            float v0 = g->logits[tid];
            float v1 = -1e30f;
            if (tid < 128) {
                v1 = g->logits[256 + tid];
            } else {
                int j = tid - 128;
                if (j <= t) {
                    v1 = g->c[0][j] + ((j > 0) ? g->p[0][j - 1] : 0.0f)
                       + load1_global(W.pos(2) + t * PERIOD + j);
                }
            }
            float wmax = warp_reduce_max(fmaxf(v0, v1));
            if (wlane == 0) sm.red[warp] = wmax;
            __syncthreads();
            if (warp == 0) {
                float gm = (wlane < 8) ? sm.red[wlane] : -1e30f;
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
                if (wlane == 0) sm.red[8] = gm;
            }
            __syncthreads();
            float gmax = sm.red[8];

            sm.prob[tid] = expf(v0 - gmax);
            float e1 = 0.0f;
            if (tid < 128) {
                sm.prob[256 + tid] = expf(v1 - gmax);
            } else if ((tid - 128) <= t) {
                e1 = expf(v1 - gmax);
            }
            __syncthreads();
            if (tid >= 128 && (tid - 128) <= t) {
                atomicAdd(&sm.prob[sm.window[tid - 128]], e1);
            }
            __syncthreads();
            if (tid == 1) sm.prob[1] = 0.0f;
            __syncthreads();

            if (temperature <= 0.0f) {
                if (warp == 0) {
                    float best_v = -1.0f; int best_i = 0;
                    #pragma unroll
                    for (int k = 0; k < 12; ++k) {
                        int idx = wlane + k * 32;
                        float pv = sm.prob[idx];
                        if (pv > best_v) { best_v = pv; best_i = idx; }
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
                        int oi   = __shfl_xor_sync(0xffffffff, best_i, off);
                        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
                    }
                    if (wlane == 0) g->sampled_tok = best_i;
                }
            } else {
                if (temperature != 1.0f) {
                    float p0 = sm.prob[tid];
                    float p1 = (tid < 128) ? sm.prob[256 + tid] : 0.0f;
                    float wmp = warp_reduce_max(fmaxf(p0, p1));
                    if (wlane == 0) sm.red[warp] = wmp;
                    __syncthreads();
                    if (warp == 0) {
                        float gm = (wlane < 8) ? sm.red[wlane] : 0.0f;
                        gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 4));
                        gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 2));
                        gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, 1));
                        if (wlane == 0) sm.red[8] = logf(fmaxf(gm, 1e-38f));
                    }
                    __syncthreads();
                    float log_mp = sm.red[8];
                    float inv_t = 1.0f / temperature;
                    sm.prob[tid] = (p0 > 0.0f) ? expf((logf(p0) - log_mp) * inv_t) : 0.0f;
                    if (tid < 128) sm.prob[256 + tid] = (p1 > 0.0f) ? expf((logf(p1) - log_mp) * inv_t) : 0.0f;
                    __syncthreads();
                }
                if (warp == 0) {
                    float lane_sum = 0.0f; float vals[12];
                    #pragma unroll
                    for (int k = 0; k < 12; ++k) { vals[k] = sm.prob[wlane * 12 + k]; lane_sum += vals[k]; }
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
                        g->sampled_tok = chosen;
                    }
                }
            }
        }
        fast_grid_sync(g, sense);
    }
}

template <typename W_T, bool IS_FP16_W>
__global__ __launch_bounds__(COOP_THREADS, 1)
void coop_b1_generate_kernel(
    ModelWeights<W_T> W,
    CoopState* g,
    const int* __restrict__ prompt_ids,
    int prompt_len,
    int n_gen,
    float temperature,
    uint64_t seed,
    int* __restrict__ out_tokens
) {
    __shared__ CoopSmem sm;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    int sense = ld_acquire_gpu(&g->barrier_sense);
    int init_start = 0;
    if (prompt_len > PERIOD) {
        init_start = ((prompt_len - 1 - HALF_PERIOD) / HALF_PERIOD) * HALF_PERIOD;
    }
    int L = prompt_len - init_start;
    if (tid < L) sm.window[tid] = prompt_ids[init_start + tid];
    __syncthreads();

    // Ensure barrier_cnt/barrier_sense reset is visible before first sync?
    // Actually host memsets barrier_cnt=0, barrier_sense=0 before launch (safe & zero overhead)!
    uint64_t rng_state = seed ^ 0x9e3779b97f4a7c15ULL;
    if (b == 0 && tid == 0) splitmix64(rng_state);

    for (int t = 0; t < L - 1; ++t) {
        coop_run_token_step<W_T, IS_FP16_W>(W, g, sm, t, false, temperature, rng_state, sense);
    }

    for (int step = 0; step < n_gen; ++step) {
        int t = L - 1;
        coop_run_token_step<W_T, IS_FP16_W>(W, g, sm, t, true, temperature, rng_state, sense);
        int nxt = g->sampled_tok;
        if (b == 0 && tid == 0) out_tokens[step] = nxt;

        if (step + 1 < n_gen) {
            if (L == PERIOD) {
                if (tid < HALF_PERIOD) sm.window[tid] = sm.window[HALF_PERIOD + tid];
                __syncthreads();
                for (int rt = 0; rt < HALF_PERIOD; ++rt) {
                    coop_run_token_step<W_T, IS_FP16_W>(W, g, sm, rt, false, temperature, rng_state, sense);
                }
                L = HALF_PERIOD;
            }
            if (tid == 0) sm.window[L] = nxt;
            L += 1;
            __syncthreads();
        }
    }
}
