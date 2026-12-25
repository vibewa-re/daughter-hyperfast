#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// ============================================================================
// Raw Ampere (sm_80 / sm_86+) Inline PTX Primitives
//   - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//   - ldmatrix.sync.aligned.m8n8.x4.shared.b16
//   - cp.async.cg.shared.global (bypass L1 & registers)
//   - ld.global.nc.v4.u32 (L2-persisting read-only weights)
//   - ld.global.cs.v4.u32 (streaming evict-first KV cache reads)
//   - mul.rn.f16x2 / fma.rn.f16x2 / cvt.rn.f16x2.f32
//   - ex2.approx.ftz.f32 / lg2.approx.ftz.f32 / rcp.approx.ftz.f32 / rsqrt.approx.ftz.f32
//   - shfl.sync.bfly.b32
// ============================================================================

static constexpr float PTX_LOG2E = 1.4426950408889634074f;
static constexpr float PTX_LN2   = 0.6931471805599453094f;

// Convert generic shared memory pointer to 32-bit shared address for PTX instructions
__device__ __forceinline__ uint32_t ptx_smem_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// 128-bit read-only cached global load (immutable L2-persisting weights; non-volatile so ptxas pipelines!)
__device__ __forceinline__ uint4 ptx_ldg_nc_v4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

// 128-bit streaming global load (evict-first: avoids polluting L2 weight cache; barrier-safe!)
__device__ __forceinline__ uint4 ptx_ldg_cs_v4(const void* ptr) {
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

// 128-bit shared memory load & store (C++ typed load emits LDS.128, respects __syncthreads(), & pipelines!)
__device__ __forceinline__ uint4 ptx_lds_v4(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ void ptx_sts_v4(void* ptr, const uint4& v) {
    uint32_t addr = ptx_smem_addr(ptr);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Ampere+ hardware async global -> shared 16-byte copy
__device__ __forceinline__ void ptx_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = ptx_smem_addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gmem_ptr));
}

// L1+L2 cached async copy (ideal on B300 with 126.5 MB L2!)
__device__ __forceinline__ void ptx_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = ptx_smem_addr(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gmem_ptr));
}

// 64-bit read-only cached global load (4 halfs)
__device__ __forceinline__ uint2 ptx_ldg_nc_v2(const void* ptr) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ptx_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::);
}

template <int N>
__device__ __forceinline__ void ptx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

__device__ __forceinline__ void ptx_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::);
}

// 1-cycle SFU fast math primitives
__device__ __forceinline__ float ptx_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_lg2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Pack two floats (lo, hi) -> __half2 packed into uint32_t (lo in bits [15:0], hi in bits [31:16])
__device__ __forceinline__ uint32_t ptx_cvt_f16x2_f32(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// Unpack uint32_t (__half2) -> (lo, hi) float2
__device__ __forceinline__ float2 ptx_cvt_f32x2_f16x2(uint32_t h2) {
    __half2 v;
    *reinterpret_cast<uint32_t*>(&v) = h2;
    return __half22float2(v);
}

// Store 8 floats as 8 __half (uint4) via PTX cvt.rn.f16x2.f32
__device__ __forceinline__ uint4 ptx_pack8_f16(const float in[8]) {
    uint4 out;
    out.x = ptx_cvt_f16x2_f32(in[0], in[1]);
    out.y = ptx_cvt_f16x2_f32(in[2], in[3]);
    out.z = ptx_cvt_f16x2_f32(in[4], in[5]);
    out.w = ptx_cvt_f16x2_f32(in[6], in[7]);
    return out;
}

__device__ __forceinline__ void ptx_unpack8_f16(const uint4& v, float out[8]) {
    float2 f0 = ptx_cvt_f32x2_f16x2(v.x);
    float2 f1 = ptx_cvt_f32x2_f16x2(v.y);
    float2 f2 = ptx_cvt_f32x2_f16x2(v.z);
    float2 f3 = ptx_cvt_f32x2_f16x2(v.w);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

// 8-element FP16x2 dot product using PTX mul.rn.f16x2 + fma.rn.f16x2, promoted to FP32
__device__ __forceinline__ float ptx_dot8_f16x2(const uint4& a, const uint4& b) {
    uint32_t p0, p1;
    asm("mul.rn.f16x2 %0, %1, %2;"     : "=r"(p0) : "r"(a.x), "r"(b.x));
    asm("mul.rn.f16x2 %0, %1, %2;"     : "=r"(p1) : "r"(a.y), "r"(b.y));
    asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(p0) : "r"(a.z), "r"(b.z));
    asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(p1) : "r"(a.w), "r"(b.w));
    float2 f0 = ptx_cvt_f32x2_f16x2(p0);
    float2 f1 = ptx_cvt_f32x2_f16x2(p1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// 16-lane half-warp butterfly reductions using explicit PTX shfl.sync.bfly.b32
__device__ __forceinline__ float ptx_hw_sum(float v) {
    unsigned mask = (threadIdx.x & 16) ? 0xffff0000U : 0x0000ffffU;
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, 8, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v += r;
    asm("shfl.sync.bfly.b32 %0, %1, 4, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v += r;
    asm("shfl.sync.bfly.b32 %0, %1, 2, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v += r;
    asm("shfl.sync.bfly.b32 %0, %1, 1, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v += r;
    return v;
}

__device__ __forceinline__ float ptx_hw_max(float v) {
    unsigned mask = (threadIdx.x & 16) ? 0xffff0000U : 0x0000ffffU;
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, 8, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v = fmaxf(v, r);
    asm("shfl.sync.bfly.b32 %0, %1, 4, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v = fmaxf(v, r);
    asm("shfl.sync.bfly.b32 %0, %1, 2, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v = fmaxf(v, r);
    asm("shfl.sync.bfly.b32 %0, %1, 1, 0x101f, %2;" : "=f"(r) : "f"(v), "r"(mask)); v = fmaxf(v, r);
    return v;
}

// ============================================================================
// Ampere Hardware Tensor Core PTX: ldmatrix.x4 + mma.sync.aligned.m16n8k16
// ============================================================================
// Load a 16x16 FP16 row-major A tile from shared memory into {a0, a1, a2, a3}
// matching mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 operand A layout.
__device__ __forceinline__ void ptx_ldmatrix_a_16x16(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __half* smem_a_base, int ldA
) {
    int lane = threadIdx.x & 31;
    int row  = lane & 15;         // 0..15
    int col  = (lane >> 4) * 8;   // 0 or 8
    uint32_t addr = ptx_smem_addr(smem_a_base + row * ldA + col);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// Load a TRANSPOSED 16x16 FP16 tile A^T (from row-major smem[16, 16]) into {a0, a1, a2, a3}
// matching mma.sync.aligned.m16n8k16 operand A layout for P*V = H^T @ attn_weights.
__device__ __forceinline__ void ptx_ldmatrix_a_16x16_trans(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __half* smem_base, int ld
) {
    int lane = threadIdx.x & 31;
    int row  = (lane & 7) + ((lane >> 4) * 8); // 0..7 for M0,M1; 8..15 for M2,M3
    int col  = ((lane >> 3) & 1) * 8;          // 0 for M0,M2; 8 for M1,M3
    uint32_t addr = ptx_smem_addr(smem_base + row * ld + col);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// Ampere MMA: D[16x8] (f32) = A[16x16] (f16, row) * B[16x8] (f16, col) + C[16x8] (f32)
//   Per-lane output mapping (lane = tid & 31, g = lane >> 2, t = lane & 3):
//     d0 = C[g,     t*2 + 0],  d1 = C[g,     t*2 + 1]
//     d2 = C[g + 8, t*2 + 0],  d3 = C[g + 8, t*2 + 1]
__device__ __forceinline__ void ptx_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// Host-side weight packer for pre-packed native m16n8k16 B layout!
// Converts row-major W[N, K] (__half, N % 16 == 0, K % 16 == 0) into packed uint4 tiles:
//   For each n_tile in [0 .. N/16 - 1] and k_tile in [0 .. K/16 - 1]:
//     32 uint4 entries (one 16-byte LDG.128 per warp lane!) holding:
//       .x = b0_lo = pack(W[n0 + g,     k0 + t*2 + 0], W[n0 + g,     k0 + t*2 + 1])
//       .y = b1_lo = pack(W[n0 + g,     k0 + t*2 + 8], W[n0 + g,     k0 + t*2 + 9])
//       .z = b0_hi = pack(W[n0 + g + 8, k0 + t*2 + 0], W[n0 + g + 8, k0 + t*2 + 1])
//       .w = b1_hi = pack(W[n0 + g + 8, k0 + t*2 + 8], W[n0 + g + 8, k0 + t*2 + 9])
//   Total size = (N/16)*(K/16)*32*16 bytes = N * K * 2 bytes (EXACT SAME SIZE AS FP16 W!)
inline void pack_weight_mma_16x16(const __half* src_NxK, uint4* dst_packed, int N, int K) {
    auto pack2 = [](__half lo, __half hi) -> uint32_t {
        uint16_t a, b;
        memcpy(&a, &lo, 2);
        memcpy(&b, &hi, 2);
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };
    int nt_cnt = N / 16;
    int kt_cnt = K / 16;
    for (int nt = 0; nt < nt_cnt; ++nt) {
        int n0 = nt * 16;
        for (int kt = 0; kt < kt_cnt; ++kt) {
            int k0 = kt * 16;
            uint4* tile = dst_packed + (nt * kt_cnt + kt) * 32;
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2; // 0..7
                int t = lane & 3;  // 0..3
                uint4 v;
                v.x = pack2(src_NxK[(n0 + g)     * K + (k0 + t * 2 + 0)],
                            src_NxK[(n0 + g)     * K + (k0 + t * 2 + 1)]);
                v.y = pack2(src_NxK[(n0 + g)     * K + (k0 + t * 2 + 8)],
                            src_NxK[(n0 + g)     * K + (k0 + t * 2 + 9)]);
                v.z = pack2(src_NxK[(n0 + g + 8) * K + (k0 + t * 2 + 0)],
                            src_NxK[(n0 + g + 8) * K + (k0 + t * 2 + 1)]);
                v.w = pack2(src_NxK[(n0 + g + 8) * K + (k0 + t * 2 + 8)],
                            src_NxK[(n0 + g + 8) * K + (k0 + t * 2 + 9)]);
                tile[lane] = v;
            }
        }
    }
}
