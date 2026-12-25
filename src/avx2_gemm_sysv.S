// ============================================================================
// Daughter AVX2 + FMA3 + F16C Zero-Spill 6x16 K=128 GEMM Micro-Kernels (SysV x86-64)
//   Register layout (16/16 YMM registers, ZERO stack spills inside k-loop):
//     ymm4..ymm15 : 12 accumulators (6 rows x 16 cols)
//     ymm0..ymm1  : W_panel[k, 0..15] (vmovaps for FP32, vcvtph2ps for FP16)
//     ymm2..ymm3  : ping-pong A[row, k] broadcasts
//
//   struct DaughterGemmParams (rdi):
//     +0  : const float* A
//     +8  : int64_t      ldA_bytes
//     +16 : const void*  W_pack   ([n_panels][128][16])
//     +24 : float*       C
//     +32 : int64_t      ldC_bytes
//     +40 : int64_t      m6_blocks  (M / 6, >= 1)
//     +48 : int64_t      n_panels   (N / 16, >= 1)
//     +56 : const float* bias       (or nullptr)
//     +64 : float        scale
//     +68 : int32_t      flags      (1=ADD_TO_C, 2=RELU, 4=BIAS, 8=SCALE)
// ============================================================================

.intel_syntax noprefix
.text

.macro KSTEP_F32 off_a, off_w
    vmovaps ymm0, YMMWORD PTR [r8 + \off_w]
    vmovaps ymm1, YMMWORD PTR [r8 + \off_w + 32]

    vbroadcastss ymm2, DWORD PTR [rax + \off_a]
    vbroadcastss ymm3, DWORD PTR [r10 + \off_a]
    vfmadd231ps ymm4,  ymm2, ymm0
    vfmadd231ps ymm5,  ymm2, ymm1
    vfmadd231ps ymm6,  ymm3, ymm0
    vfmadd231ps ymm7,  ymm3, ymm1

    vbroadcastss ymm2, DWORD PTR [r11 + \off_a]
    vbroadcastss ymm3, DWORD PTR [rcx + \off_a]
    vfmadd231ps ymm8,  ymm2, ymm0
    vfmadd231ps ymm9,  ymm2, ymm1
    vfmadd231ps ymm10, ymm3, ymm0
    vfmadd231ps ymm11, ymm3, ymm1

    vbroadcastss ymm2, DWORD PTR [rbx + \off_a]
    vbroadcastss ymm3, DWORD PTR [rsi + \off_a]
    vfmadd231ps ymm12, ymm2, ymm0
    vfmadd231ps ymm13, ymm2, ymm1
    vfmadd231ps ymm14, ymm3, ymm0
    vfmadd231ps ymm15, ymm3, ymm1
.endm

.macro KSTEP_F16 off_a, off_w
    vcvtph2ps ymm0, XMMWORD PTR [r8 + \off_w]
    vcvtph2ps ymm1, XMMWORD PTR [r8 + \off_w + 16]

    vbroadcastss ymm2, DWORD PTR [rax + \off_a]
    vbroadcastss ymm3, DWORD PTR [r10 + \off_a]
    vfmadd231ps ymm4,  ymm2, ymm0
    vfmadd231ps ymm5,  ymm2, ymm1
    vfmadd231ps ymm6,  ymm3, ymm0
    vfmadd231ps ymm7,  ymm3, ymm1

    vbroadcastss ymm2, DWORD PTR [r11 + \off_a]
    vbroadcastss ymm3, DWORD PTR [rcx + \off_a]
    vfmadd231ps ymm8,  ymm2, ymm0
    vfmadd231ps ymm9,  ymm2, ymm1
    vfmadd231ps ymm10, ymm3, ymm0
    vfmadd231ps ymm11, ymm3, ymm1

    vbroadcastss ymm2, DWORD PTR [rbx + \off_a]
    vbroadcastss ymm3, DWORD PTR [rsi + \off_a]
    vfmadd231ps ymm12, ymm2, ymm0
    vfmadd231ps ymm13, ymm2, ymm1
    vfmadd231ps ymm14, ymm3, ymm0
    vfmadd231ps ymm15, ymm3, ymm1
.endm

.macro DEFINE_GEMM_SYSV fname, step_macro, k_w_stride, panel_bytes
.globl \fname
.type \fname, @function
.p2align 4
\fname:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8

    mov rbp, rdi                        // rbp = DaughterGemmParams*
    mov r15, QWORD PTR [rbp + 16]       // W_panel
    mov r12, QWORD PTR [rbp + 24]       // C_col_base
    mov r13, QWORD PTR [rbp + 48]       // n_panels
    mov r14, QWORD PTR [rbp + 56]       // bias_col

.p2align 4
.L_\fname\()_panel_loop:
    mov rdi, QWORD PTR [rbp + 0]        // A_cur = p->A
    mov r9,  r12                        // C_cur = C_col_base
    mov rax, QWORD PTR [rbp + 40]       // m6_blocks
    mov QWORD PTR [rsp], rax

.p2align 4
.L_\fname\()_m6_loop:
    mov r8,  r15                        // W_panel cursor
    mov rdx, QWORD PTR [rbp + 8]        // ldA_bytes
    mov rax, rdi                        // a0
    lea r10, [rax + rdx]                // a1
    lea r11, [r10 + rdx]                // a2
    lea rcx, [r11 + rdx]                // a3
    lea rbx, [rcx + rdx]                // a4
    lea rsi, [rbx + rdx]                // a5
    lea rdi, [rsi + rdx]                // A_cur next = a0 + 6 * ldA_bytes

    vxorps ymm4,  ymm4,  ymm4
    vxorps ymm5,  ymm5,  ymm5
    vxorps ymm6,  ymm6,  ymm6
    vxorps ymm7,  ymm7,  ymm7
    vxorps ymm8,  ymm8,  ymm8
    vxorps ymm9,  ymm9,  ymm9
    vxorps ymm10, ymm10, ymm10
    vxorps ymm11, ymm11, ymm11
    vxorps ymm12, ymm12, ymm12
    vxorps ymm13, ymm13, ymm13
    vxorps ymm14, ymm14, ymm14
    vxorps ymm15, ymm15, ymm15

    mov edx, 32
.p2align 4
.L_\fname\()_k_loop:
    \step_macro  0, 0 * \k_w_stride
    \step_macro  4, 1 * \k_w_stride
    \step_macro  8, 2 * \k_w_stride
    \step_macro 12, 3 * \k_w_stride
    add r8,  4 * \k_w_stride
    add rax, 16
    add r10, 16
    add r11, 16
    add rcx, 16
    add rbx, 16
    add rsi, 16
    dec edx
    jnz .L_\fname\()_k_loop

    mov edx, DWORD PTR [rbp + 68]
    test edx, 8
    jz .L_\fname\()_no_scale
    vbroadcastss ymm0, DWORD PTR [rbp + 64]
    vmulps ymm4,  ymm4,  ymm0
    vmulps ymm5,  ymm5,  ymm0
    vmulps ymm6,  ymm6,  ymm0
    vmulps ymm7,  ymm7,  ymm0
    vmulps ymm8,  ymm8,  ymm0
    vmulps ymm9,  ymm9,  ymm0
    vmulps ymm10, ymm10, ymm0
    vmulps ymm11, ymm11, ymm0
    vmulps ymm12, ymm12, ymm0
    vmulps ymm13, ymm13, ymm0
    vmulps ymm14, ymm14, ymm0
    vmulps ymm15, ymm15, ymm0
.L_\fname\()_no_scale:

    test edx, 4
    jz .L_\fname\()_no_bias
    vmovups ymm0, YMMWORD PTR [r14]
    vmovups ymm1, YMMWORD PTR [r14 + 32]
    vaddps ymm4,  ymm4,  ymm0
    vaddps ymm5,  ymm5,  ymm1
    vaddps ymm6,  ymm6,  ymm0
    vaddps ymm7,  ymm7,  ymm1
    vaddps ymm8,  ymm8,  ymm0
    vaddps ymm9,  ymm9,  ymm1
    vaddps ymm10, ymm10, ymm0
    vaddps ymm11, ymm11, ymm1
    vaddps ymm12, ymm12, ymm0
    vaddps ymm13, ymm13, ymm1
    vaddps ymm14, ymm14, ymm0
    vaddps ymm15, ymm15, ymm1
.L_\fname\()_no_bias:

    test edx, 2
    jz .L_\fname\()_no_relu
    vxorps ymm0, ymm0, ymm0
    vmaxps ymm4,  ymm4,  ymm0
    vmaxps ymm5,  ymm5,  ymm0
    vmaxps ymm6,  ymm6,  ymm0
    vmaxps ymm7,  ymm7,  ymm0
    vmaxps ymm8,  ymm8,  ymm0
    vmaxps ymm9,  ymm9,  ymm0
    vmaxps ymm10, ymm10, ymm0
    vmaxps ymm11, ymm11, ymm0
    vmaxps ymm12, ymm12, ymm0
    vmaxps ymm13, ymm13, ymm0
    vmaxps ymm14, ymm14, ymm0
    vmaxps ymm15, ymm15, ymm0
.L_\fname\()_no_relu:

    mov rax, r9
    mov r10, QWORD PTR [rbp + 32]
    test edx, 1
    jz .L_\fname\()_store_only

    vaddps ymm4,  ymm4,  YMMWORD PTR [rax]
    vaddps ymm5,  ymm5,  YMMWORD PTR [rax + 32]
    vmovups YMMWORD PTR [rax],      ymm4
    vmovups YMMWORD PTR [rax + 32], ymm5
    add rax, r10
    vaddps ymm6,  ymm6,  YMMWORD PTR [rax]
    vaddps ymm7,  ymm7,  YMMWORD PTR [rax + 32]
    vmovups YMMWORD PTR [rax],      ymm6
    vmovups YMMWORD PTR [rax + 32], ymm7
    add rax, r10
    vaddps ymm8,  ymm8,  YMMWORD PTR [rax]
    vaddps ymm9,  ymm9,  YMMWORD PTR [rax + 32]
    vmovups YMMWORD PTR [rax],      ymm8
    vmovups YMMWORD PTR [rax + 32], ymm9
    add rax, r10
    vaddps ymm10, ymm10, YMMWORD PTR [rax]
    vaddps ymm11, ymm11, YMMWORD PTR [rax + 32]
    vmovups YMMWORD PTR [rax],      ymm10
    vmovups YMMWORD PTR [rax + 32], ymm11
    add rax, r10
    vaddps ymm12, ymm12, YMMWORD PTR [rax]
    vaddps ymm13, ymm13, YMMWORD PTR [rax + 32]
    vmovups YMMWORD PTR [rax],      ymm12
    vmovups YMMWORD PTR [rax + 32], ymm13
    add rax, r10
    vaddps ymm14, ymm14, YMMWORD PTR [rax]
    vaddps ymm15, ymm15, YMMWORD PTR [rax + 32]
    vmovups YMMWORD PTR [rax],      ymm14
    vmovups YMMWORD PTR [rax + 32], ymm15
    jmp .L_\fname\()_store_done

.L_\fname\()_store_only:
    vmovups YMMWORD PTR [rax],      ymm4
    vmovups YMMWORD PTR [rax + 32], ymm5
    add rax, r10
    vmovups YMMWORD PTR [rax],      ymm6
    vmovups YMMWORD PTR [rax + 32], ymm7
    add rax, r10
    vmovups YMMWORD PTR [rax],      ymm8
    vmovups YMMWORD PTR [rax + 32], ymm9
    add rax, r10
    vmovups YMMWORD PTR [rax],      ymm10
    vmovups YMMWORD PTR [rax + 32], ymm11
    add rax, r10
    vmovups YMMWORD PTR [rax],      ymm12
    vmovups YMMWORD PTR [rax + 32], ymm13
    add rax, r10
    vmovups YMMWORD PTR [rax],      ymm14
    vmovups YMMWORD PTR [rax + 32], ymm15

.L_\fname\()_store_done:
    add rax, r10
    mov r9, rax

    dec QWORD PTR [rsp]
    jnz .L_\fname\()_m6_loop

    add r15, \panel_bytes
    add r12, 64
    add r14, 64
    dec r13
    jnz .L_\fname\()_panel_loop

    vzeroupper
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.size \fname, . - \fname
.endm

DEFINE_GEMM_SYSV daughter_gemm_m6_k128_f32_asm, KSTEP_F32, 64, 8192
DEFINE_GEMM_SYSV daughter_gemm_m6_k128_f16_asm, KSTEP_F16, 32, 4096

.section .note.GNU-stack,"",@progbits
