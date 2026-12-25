#pragma once

#include "daughter_common.cuh"
#include <mma.h>

using namespace nvcuda;

// ============================================================================
// AMPERE TENSOR-CORE (WMMA 16x16x16 FP16->FP32) + ONLINE FLASH-ATTENTION — v4
//   - TC_M = 16 sequences/block, TC_THREADS = 256 (8 warps = 16 half-warps)
//   - Exact 41,152 B shared memory -> 2 RESIDENT BLOCKS PER SM (160 blocks across 80 SMs!)
//   - Single-pass Online Flash-Attention over g_H1 (50% LESS KV GDDR6X TRAFFIC!)
//   - Native half2 (__hfma2) dot products in Layer 1 & Pointer attention!
//   - Direct WMMA store into FP32 logits (zero intermediate copy)!
// ============================================================================
static constexpr int TC_M       = 16;
static constexpr int TC_THREADS = 256; // 8 warps = 16 half-warps = 1 hw/seq!

struct TCWorkspace {
    union {
        float X[TC_M][D];          //  8,192 B: FP32 residual stream during L0 & L1
        float ptr_s[TC_M][PERIOD]; //  8,192 B: FP32 pointer scores during Output
    } u1;
    __half H[TC_M][D];             //  4,096 B: FP16 normalized activations (WMMA input A)
    union {
        struct {
            __half buf[TC_M][4 * D]; // 16,384 B: act [16,128], Q [16,512], or ptr_Q [16,256]
            float  wmma_out[8][256]; //  8,192 B: per-warp 16x16 FP32 WMMA staging
        } s;                         // Total: 24,576 B
        float logits[TC_M][VOCAB];   // 24,576 B: Output FP32 logits / probabilities (direct store!)
    } u2;
    uint16_t window[TC_M][PERIOD]; //  4,096 B: sliding window token IDs (0..383)
    int      sampled[TC_M];        //     64 B
    uint64_t rng[TC_M];            //    128 B
};
// Total TCWorkspace size = 41,152 bytes (~40.2 KB) -> 2 resident blocks/SM on sm_86!

// 8-warp WMMA GEMM: C[16, N] = scale * A[16, 128] @ W[N, 128]^T
//   Each warp handles n0 = warp*16, warp*16+128, ...
//   MODE 0: write __half to dst_h[16, N] (optionally ReLU)
//   MODE 1: add to float dst_f[16, N]   (residual add)
//   MODE 2: direct store float to dst_f[16, VOCAB] + bias[t, n] (no wmma_out needed!)
template <int MODE, bool DO_RELU>
__device__ __forceinline__ void tc_wmma_16xN(
    const __half* __restrict__ A_16x128,
    const __half* __restrict__ W_Nx128,
    int N,
    float scale,
    __half* __restrict__ dst_h,
    float*  __restrict__ dst_f,
    const __half* __restrict__ bias_row,
    float wmma_stage[8][256]
) {
    const int warp  = threadIdx.x >> 5;  // 0..7
    const int wlane = threadIdx.x & 31;  // 0..31

    for (int n0 = warp * 16; n0 < N; n0 += 128) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);

        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, A_16x128 + k, D);
            wmma::load_matrix_sync(b_frag, W_Nx128 + n0 * D + k, D);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }

        if constexpr (MODE == 2) {
            wmma::store_matrix_sync(dst_f + n0, acc, N, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int idx = wlane + c * 32;
                int mm  = idx >> 4;
                int nn  = n0 + (idx & 15);
                dst_f[mm * N + nn] += load1_global(bias_row + nn);
            }
            __syncwarp();
        } else {
            float* stage = wmma_stage[warp];
            wmma::store_matrix_sync(stage, acc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int idx = wlane + c * 32;
                int mm  = idx >> 4;
                int nn  = n0 + (idx & 15);
                float v = stage[idx] * scale;
                if constexpr (DO_RELU) v = fmaxf(v, 0.0f);
                if constexpr (MODE == 0) {
                    dst_h[mm * N + nn] = __float2half(v);
                } else {
                    dst_f[mm * N + nn] += v;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();
}

// 16-half-warp RMSNorm: 1 half-warp per sequence!
__device__ __forceinline__ void tc_rms_norm_16(
    const float X[TC_M][D],
    __half H[TC_M][D],
    __half* __restrict__ g_KV_base,
    int block_seq0,
    int batch_size,
    int t
) {
    const int s  = threadIdx.x >> 4; // 0..15
    const int hl = threadIdx.x & 15; // 0..15
    const int d0 = hl * 8;

    float v[8];
    load8_raw(&X[s][d0], v);
    float sq = hw_reduce_sum(dot8(v, v));
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= inv_rms;
    store8_half(&H[s][d0], v);
    if (g_KV_base != nullptr) {
        int gseq = block_seq0 + s;
        if (gseq < batch_size) {
            store8_half(g_KV_base + (static_cast<size_t>(gseq) * PERIOD + t) * D + d0, v);
        }
    }
    __syncthreads();
}

// Single token step across ALL 16 sequences simultaneously!
__device__ __forceinline__ void tc_run_step(
    const ModelWeights<__half>& W,
    TCWorkspace& ws,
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
    const int s    = threadIdx.x >> 4; // 0..15 (1 half-warp = 1 sequence!)
    const int hl   = threadIdx.x & 15; // 0..15
    const int d0   = hl * 8;
    const int gseq = block_seq0 + s;
    const unsigned mask = hw_mask();

    // ------------------------------------------------------------------------
    // 1. LAYER 0 ATTENTION (ZERO MATMULS! 16 seqs in parallel, 2-way unrolled V!)
    // ------------------------------------------------------------------------
    if (gseq < batch_size) {
        int tok_t = ws.window[s][t];
        const __half* S0c = W.S_curr(0) + tok_t * VOCAB;
        const __half* S0p = W.S_prev(0) + tok_t * VOCAB;
        const __half* S1c = W.S_curr(1) + tok_t * VOCAB;
        const __half* S1p = W.S_prev(1) + tok_t * VOCAB;
        const __half* P0  = W.pos(0) + t * PERIOD;
        const __half* P1  = W.pos(1) + t * PERIOD;

        float a0_reg[8], a1_reg[8];
        float m0 = -1e30f, m1 = -1e30f;
        int n_chunks = (t >> 4) + 1;
        for (int c = 0; c < n_chunks; ++c) {
            int j = c * 16 + hl;
            if (j <= t) {
                int tj = ws.window[s][j];
                float v0 = load1_global(S0c + tj) + load1_global(P0 + j);
                float v1 = load1_global(S1c + tj) + load1_global(P1 + j);
                if (j > 0) {
                    int tjm1 = ws.window[s][j - 1];
                    v0 += load1_global(S0p + tjm1);
                    v1 += load1_global(S1p + tjm1);
                }
                a0_reg[c] = v0;
                a1_reg[c] = v1;
                m0 = fmaxf(m0, v0);
                m1 = fmaxf(m1, v1);
            } else {
                a0_reg[c] = -1e30f;
                a1_reg[c] = -1e30f;
            }
        }
        m0 = hw_reduce_max(m0);
        m1 = hw_reduce_max(m1);
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            int j = c * 16 + hl;
            if (j <= t) {
                a0_reg[c] = expf(a0_reg[c] - m0);
                a1_reg[c] = expf(a1_reg[c] - m1);
                sum0 += a0_reg[c];
                sum1 += a1_reg[c];
            } else {
                a0_reg[c] = 0.0f;
                a1_reg[c] = 0.0f;
            }
        }
        float inv0 = 1.0f / hw_reduce_sum(sum0);
        float inv1 = 1.0f / hw_reduce_sum(sum1);
        for (int c = 0; c < n_chunks; ++c) {
            a0_reg[c] *= inv0;
            a1_reg[c] *= inv1;
        }

        float acc[8];
        load8_global(W.embed() + tok_t * D + d0, acc);
        const __half* V0 = W.V(0);
        const __half* V1 = W.V(1);
        int j = 0;
        for (; j + 1 <= t; j += 2) {
            float w0a = __shfl_sync(mask, a0_reg[j >> 4], j & 15, 16);
            float w1a = __shfl_sync(mask, a1_reg[j >> 4], j & 15, 16);
            float w0b = __shfl_sync(mask, a0_reg[(j + 1) >> 4], (j + 1) & 15, 16);
            float w1b = __shfl_sync(mask, a1_reg[(j + 1) >> 4], (j + 1) & 15, 16);
            int tja = ws.window[s][j];
            int tjb = ws.window[s][j + 1];
            float v0a[8], v1a[8], v0b[8], v1b[8];
            load8_global(V0 + tja * D + d0, v0a);
            load8_global(V1 + tja * D + d0, v1a);
            load8_global(V0 + tjb * D + d0, v0b);
            load8_global(V1 + tjb * D + d0, v1b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(w0a, v0a[k], acc[k]);
                acc[k] = fmaf(w1a, v1a[k], acc[k]);
                acc[k] = fmaf(w0b, v0b[k], acc[k]);
                acc[k] = fmaf(w1b, v1b[k], acc[k]);
            }
        }
        if (j <= t) {
            float w0 = __shfl_sync(mask, a0_reg[j >> 4], j & 15, 16);
            float w1 = __shfl_sync(mask, a1_reg[j >> 4], j & 15, 16);
            int tj = ws.window[s][j];
            float v0[8], v1[8];
            load8_global(V0 + tj * D + d0, v0);
            load8_global(V1 + tj * D + d0, v1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = fmaf(w0, v0[k], acc[k]);
                acc[k] = fmaf(w1, v1[k], acc[k]);
            }
        }
        *reinterpret_cast<float4*>(&ws.u1.X[s][d0 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(&ws.u1.X[s][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // 2. LAYER 0 MLP (8-warp Tensor Core WMMA — 1 tile/warp!)
    // ------------------------------------------------------------------------
    tc_rms_norm_16(ws.u1.X, ws.H, nullptr, block_seq0, batch_size, t);
    tc_wmma_16xN<0, true>(ws.H[0], W.W0_mlp1(), D, 1.0f, &ws.u2.s.buf[0][0], nullptr, nullptr, ws.u2.s.wmma_out);
    tc_wmma_16xN<1, false>(&ws.u2.s.buf[0][0], W.W0_mlp2(), D, 1.0f, nullptr, ws.u1.X[0], nullptr, ws.u2.s.wmma_out);

    // ------------------------------------------------------------------------
    // 3. LAYER 1 ATTENTION (WMMA Q + SINGLE-PASS ONLINE FLASH-ATTENTION + WMMA Wvo!)
    // ------------------------------------------------------------------------
    tc_rms_norm_16(ws.u1.X, ws.H, g_H1, block_seq0, batch_size, t);
    tc_wmma_16xN<0, false>(ws.H[0], W.L1_M(), 4 * D, SCALE_M1_DN, &ws.u2.s.buf[0][0], nullptr, nullptr, ws.u2.s.wmma_out);

    if (gseq < batch_size) {
        const __half* H1_seq = g_H1 + static_cast<size_t>(gseq) * PERIOD * D;
        const __half* P0 = W.pos(0) + t * PERIOD;
        const __half* P1 = W.pos(1) + t * PERIOD;

        // Native Half8 Q vectors (16 regs total instead of 32!)
        Half8 q0p = load8_h2_raw(&ws.u2.s.buf[s][0 * D + d0]);
        Half8 q0c = load8_h2_raw(&ws.u2.s.buf[s][1 * D + d0]);
        Half8 q1p = load8_h2_raw(&ws.u2.s.buf[s][2 * D + d0]);
        Half8 q1c = load8_h2_raw(&ws.u2.s.buf[s][3 * D + d0]);

        // SINGLE-PASS ONLINE FLASH-ATTENTION (reads g_H1[0..t] ONLY ONCE — 2x LESS BANDWIDTH!)
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float prev_p0 = 0.0f, prev_p1 = 0.0f;

        int j = 0;
        for (; j + 1 <= t; j += 2) {
            Half8 hja_h = load8_h2_raw(H1_seq + (j + 0) * D + d0);
            Half8 hjb_h = load8_h2_raw(H1_seq + (j + 1) * D + d0);

            // Step j
            float dc0a = hw_reduce_sum(dot8_h2(q0c, hja_h));
            float dp0a = hw_reduce_sum(dot8_h2(q0p, hja_h));
            float dc1a = hw_reduce_sum(dot8_h2(q1c, hja_h));
            float dp1a = hw_reduce_sum(dot8_h2(q1p, hja_h));
            float sc0a = dc0a + prev_p0 + load1_global(P0 + j);
            float sc1a = dc1a + prev_p1 + load1_global(P1 + j);

            // Step j + 1
            float dc0b = hw_reduce_sum(dot8_h2(q0c, hjb_h));
            float dp0b = hw_reduce_sum(dot8_h2(q0p, hjb_h));
            float dc1b = hw_reduce_sum(dot8_h2(q1c, hjb_h));
            float dp1b = hw_reduce_sum(dot8_h2(q1p, hjb_h));
            float sc0b = dc0b + dp0a + load1_global(P0 + j + 1);
            float sc1b = dc1b + dp1a + load1_global(P1 + j + 1);
            prev_p0 = dp0b;
            prev_p1 = dp1b;

            // Combined 2-step online softmax update! (only 1 rescale of acc0/acc1 per 2 tokens!)
            float nm0 = fmaxf(m0, fmaxf(sc0a, sc0b));
            float a0_old = (j == 0) ? 0.0f : expf(m0 - nm0);
            float b0a = expf(sc0a - nm0);
            float b0b = expf(sc0b - nm0);
            l0 = l0 * a0_old + b0a + b0b;
            m0 = nm0;

            float nm1 = fmaxf(m1, fmaxf(sc1a, sc1b));
            float a1_old = (j == 0) ? 0.0f : expf(m1 - nm1);
            float b1a = expf(sc1a - nm1);
            float b1b = expf(sc1b - nm1);
            l1 = l1 * a1_old + b1a + b1b;
            m1 = nm1;

            float hja[8], hjb[8];
            half8_to_float8(hja_h, hja);
            half8_to_float8(hjb_h, hjb);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc0[k] = fmaf(b0b, hjb[k], fmaf(b0a, hja[k], acc0[k] * a0_old));
                acc1[k] = fmaf(b1b, hjb[k], fmaf(b1a, hja[k], acc1[k] * a1_old));
            }
        }
        if (j <= t) {
            Half8 hj_h = load8_h2_raw(H1_seq + j * D + d0);
            float dc0 = hw_reduce_sum(dot8_h2(q0c, hj_h));
            float dc1 = hw_reduce_sum(dot8_h2(q1c, hj_h));
            float sc0 = dc0 + prev_p0 + load1_global(P0 + j);
            float sc1 = dc1 + prev_p1 + load1_global(P1 + j);

            float nm0 = fmaxf(m0, sc0);
            float a0_old = (j == 0) ? 0.0f : expf(m0 - nm0);
            float b0 = expf(sc0 - nm0);
            l0 = l0 * a0_old + b0;
            m0 = nm0;

            float nm1 = fmaxf(m1, sc1);
            float a1_old = (j == 0) ? 0.0f : expf(m1 - nm1);
            float b1 = expf(sc1 - nm1);
            l1 = l1 * a1_old + b1;
            m1 = nm1;

            float hj[8];
            half8_to_float8(hj_h, hj);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc0[k] = fmaf(b0, hj[k], acc0[k] * a0_old);
                acc1[k] = fmaf(b1, hj[k], acc1[k] * a1_old);
            }
        }
        float inv0 = 1.0f / l0;
        float inv1 = 1.0f / l1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { acc0[k] *= inv0; acc1[k] *= inv1; }
        store8_half(&ws.u2.s.buf[s][0   + d0], acc0);
        store8_half(&ws.u2.s.buf[s][128 + d0], acc1);
    }
    __syncthreads();

    // 8-warp Fused WMMA for X += SCALE_WVO_DN * (ctx0 @ Wvo0^T + ctx1 @ Wvo1^T)
    {
        const int warp  = threadIdx.x >> 5;
        const int wlane = threadIdx.x & 31;
        const int n0    = warp * 16;
        float* stage = ws.u2.s.wmma_out[warp];

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        const __half* Wvo0 = W.L1_Wvo();
        const __half* Wvo1 = W.L1_Wvo() + 128 * D;
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &ws.u2.s.buf[0][k], 512);
            wmma::load_matrix_sync(b_frag, Wvo0 + n0 * D + k, D);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &ws.u2.s.buf[0][128 + k], 512);
            wmma::load_matrix_sync(b_frag, Wvo1 + n0 * D + k, D);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(stage, acc, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int idx = wlane + c * 32;
            ws.u1.X[idx >> 4][n0 + (idx & 15)] += stage[idx] * SCALE_WVO_DN;
        }
        __syncwarp();
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // 4. LAYER 1 MLP (8-warp Tensor Core WMMA!)
    // ------------------------------------------------------------------------
    tc_rms_norm_16(ws.u1.X, ws.H, nullptr, block_seq0, batch_size, t);
    tc_wmma_16xN<0, true>(ws.H[0], W.W1_mlp1(), D, 1.0f, &ws.u2.s.buf[0][0], nullptr, nullptr, ws.u2.s.wmma_out);
    tc_wmma_16xN<1, false>(&ws.u2.s.buf[0][0], W.W1_mlp2(), D, 1.0f, nullptr, ws.u1.X[0], nullptr, ws.u2.s.wmma_out);

    // ------------------------------------------------------------------------
    // 5. FINAL RMSNORM + STORE g_H2[seq][t]
    // ------------------------------------------------------------------------
    tc_rms_norm_16(ws.u1.X, ws.H, g_H2, block_seq0, batch_size, t);
    if (!do_output) return;

    // ------------------------------------------------------------------------
    // 6. POINTER Q -> 2-WAY UNROLLED __hfma2 POINTER SCORES -> DIRECT-STORE LOGITS
    // ------------------------------------------------------------------------
    tc_wmma_16xN<0, false>(ws.H[0], W.OUT_W() + VOCAB * D, 2 * D, SCALE_MP_DN, &ws.u2.s.buf[0][0], nullptr, nullptr, ws.u2.s.wmma_out);

    if (gseq < batch_size) {
        const __half* H2_seq = g_H2 + static_cast<size_t>(gseq) * PERIOD * D;
        const __half* P2 = W.pos(2) + t * PERIOD;
        // Note: buf written with stride 2*D = 256!
        const __half* ptr_q_base = &ws.u2.s.buf[0][0] + s * (2 * D);
        Half8 qp = load8_h2_raw(ptr_q_base + 0   + d0);
        Half8 qc = load8_h2_raw(ptr_q_base + 128 + d0);

        float prev_p = 0.0f;
        int j = 0;
        for (; j + 1 <= t; j += 2) {
            Half8 hja = load8_h2_raw(H2_seq + (j + 0) * D + d0);
            Half8 hjb = load8_h2_raw(H2_seq + (j + 1) * D + d0);
            float dca = hw_reduce_sum(dot8_h2(qc, hja));
            float dpa = hw_reduce_sum(dot8_h2(qp, hja));
            float dcb = hw_reduce_sum(dot8_h2(qc, hjb));
            float dpb = hw_reduce_sum(dot8_h2(qp, hjb));
            if (hl == 0) {
                ws.u1.ptr_s[s][j + 0] = dca + prev_p + load1_global(P2 + j + 0);
                ws.u1.ptr_s[s][j + 1] = dcb + dpa    + load1_global(P2 + j + 1);
            }
            prev_p = dpb;
        }
        if (j <= t) {
            Half8 hj = load8_h2_raw(H2_seq + j * D + d0);
            float dc = hw_reduce_sum(dot8_h2(qc, hj));
            if (hl == 0) ws.u1.ptr_s[s][j] = dc + prev_p + load1_global(P2 + j);
        }
    }
    __syncthreads();

    tc_wmma_16xN<2, false>(ws.H[0], W.OUT_W(), VOCAB, 1.0f, nullptr, ws.u2.logits[0], W.bias() + t * VOCAB, ws.u2.s.wmma_out);

    // ------------------------------------------------------------------------
    // 7. COMBINED SOFTMAX + POINTER SCATTER-ADD + SAMPLING
    // ------------------------------------------------------------------------
    if (gseq < batch_size) {
        float* s_log = ws.u2.logits[s];
        float* s_ptr = ws.u1.ptr_s[s];

        float tmax = -1e30f;
        #pragma unroll
        for (int k = 0; k < 24; ++k) tmax = fmaxf(tmax, s_log[hl + k * 16]);
        for (int j = hl; j <= t; j += 16) tmax = fmaxf(tmax, s_ptr[j]);
        float gmax = hw_reduce_max(tmax);

        float lsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 24; ++k) {
            int idx = hl + k * 16;
            float e = expf(s_log[idx] - gmax);
            s_log[idx] = e;
            lsum += e;
        }
        __syncwarp(mask);
        for (int j = hl; j <= t; j += 16) {
            float e = expf(s_ptr[j] - gmax);
            lsum += e;
            atomicAdd(&s_log[ws.window[s][j]], e);
        }
        __syncwarp(mask);

        if (out_lp_base != nullptr) {
            float log_z = logf(hw_reduce_sum(lsum));
            float* dst = out_lp_base + (static_cast<size_t>(gseq) * forward_seq_len + t) * VOCAB;
            #pragma unroll
            for (int k = 0; k < 24; ++k) {
                int idx = hl + k * 16;
                dst[idx] = logf(s_log[idx]) - log_z;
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
                float inv_temp = 1.0f / temperature;
                if (temperature != 1.0f) {
                    float mp = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 24; ++k) mp = fmaxf(mp, s_log[hl + k * 16]);
                    float log_mp = logf(fmaxf(hw_reduce_max(mp), 1e-38f));
                    #pragma unroll
                    for (int k = 0; k < 24; ++k) {
                        int idx = hl + k * 16;
                        float p = s_log[idx];
                        s_log[idx] = (p > 0.0f) ? expf((logf(p) - log_mp) * inv_temp) : 0.0f;
                    }
                    __syncwarp(mask);
                }
                float lane_sum = 0.0f;
                float vals[24];
                #pragma unroll
                for (int k = 0; k < 24; ++k) {
                    vals[k] = s_log[hl * 24 + k];
                    lane_sum += vals[k];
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
                    #pragma unroll
                    for (int k = 0; k < 24; ++k) {
                        acc += vals[k];
                        if (acc > thresh) { chosen = hl * 24 + k; break; }
                    }
                    ws.sampled[s] = chosen;
                }
            }
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(TC_THREADS, 2)
void tc_megakernel_generate(
    ModelWeights<__half> W,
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
    TCWorkspace& ws = *reinterpret_cast<TCWorkspace*>(smem_raw);

    const int block_seq0 = blockIdx.x * TC_M;
    const int tid = threadIdx.x;

    int init_start = 0;
    if (prompt_len > PERIOD) {
        init_start = ((prompt_len - 1 - HALF_PERIOD) / HALF_PERIOD) * HALF_PERIOD;
    }
    int L = prompt_len - init_start;

    for (int idx = tid; idx < TC_M * D; idx += TC_THREADS) {
        ws.u1.X[idx / D][idx % D] = 0.0f;
    }
    for (int idx = tid; idx < TC_M * L; idx += TC_THREADS) {
        int s = idx / L;
        int j = idx % L;
        ws.window[s][j] = static_cast<uint16_t>(prompt_ids[init_start + j]);
    }
    if (tid < TC_M) {
        int gseq = block_seq0 + tid;
        uint64_t st = base_seed ^ (static_cast<uint64_t>(gseq + 1) * 0x9e3779b97f4a7c15ULL);
        splitmix64(st);
        ws.rng[tid] = st;
    }
    __syncthreads();

    for (int t = 0; t < L - 1; ++t) {
        tc_run_step(W, ws, g_H1, g_H2, block_seq0, batch_size, t, false, true, temperature, nullptr, 0);
    }

    for (int step = 0; step < n_gen; ++step) {
        int t = L - 1;
        tc_run_step(W, ws, g_H1, g_H2, block_seq0, batch_size, t, true, true, temperature, nullptr, 0);

        if (tid < TC_M) {
            int gseq = block_seq0 + tid;
            if (gseq < batch_size) {
                out_tokens[static_cast<size_t>(gseq) * n_gen + step] = ws.sampled[tid];
            }
        }

        if (step + 1 < n_gen) {
            if (L == PERIOD) {
                for (int idx = tid; idx < TC_M * HALF_PERIOD; idx += TC_THREADS) {
                    int s = idx / HALF_PERIOD;
                    int j = idx % HALF_PERIOD;
                    ws.window[s][j] = ws.window[s][HALF_PERIOD + j];
                }
                __syncthreads();
                for (int rt = 0; rt < HALF_PERIOD; ++rt) {
                    tc_run_step(W, ws, g_H1, g_H2, block_seq0, batch_size, rt, false, true, temperature, nullptr, 0);
                }
                L = HALF_PERIOD;
            }
            if (tid < TC_M) ws.window[tid][L] = static_cast<uint16_t>(ws.sampled[tid]);
            L += 1;
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(TC_THREADS, 2)
void tc_megakernel_forward(
    ModelWeights<__half> W,
    const int* __restrict__ ids,
    int batch_size,
    int seq_len,
    __half* __restrict__ g_H1,
    __half* __restrict__ g_H2,
    float* __restrict__ out_logprobs
) {
    extern __shared__ unsigned char smem_raw[];
    TCWorkspace& ws = *reinterpret_cast<TCWorkspace*>(smem_raw);

    const int block_seq0 = blockIdx.x * TC_M;
    const int tid = threadIdx.x;

    for (int idx = tid; idx < TC_M * D; idx += TC_THREADS) {
        ws.u1.X[idx / D][idx % D] = 0.0f;
    }
    for (int idx = tid; idx < TC_M * seq_len; idx += TC_THREADS) {
        int s = idx / seq_len;
        int j = idx % seq_len;
        int gseq = block_seq0 + s;
        ws.window[s][j] = (gseq < batch_size)
            ? static_cast<uint16_t>(ids[static_cast<size_t>(gseq) * seq_len + j])
            : 0;
    }
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        tc_run_step(W, ws, g_H1, g_H2, block_seq0, batch_size, t, true, false, 1.0f, out_logprobs, seq_len);
    }
}
