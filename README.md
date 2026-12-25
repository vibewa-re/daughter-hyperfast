# Daughter CUDA Engine

Hyperfast fused CUDA megakernel inference engine for the **Daughter (EIM1)** character-level Chinese poetry LLM (`Sauers/daughter-eim1`).

## Highlights (NVIDIA RTX 3080 Ti, `sm_86`)

- **Single-stream (`B=1`, `n=80`):** `~63.8k tok/s` (`15.7 µs/tok`) — **~153×** faster than shipped `daughter.py` CPU `float64` (`416 tok/s`) and **~269×** faster than naive PyTorch GPU (`237 tok/s`).
- **Single-stream steady-state (`B=1`, `n=500`, across `128→64` window resets):** `~44.0k tok/s` (`22.7 µs/tok`) — **~149×** faster than shipped `daughter.py`.
- **Batched Tensor Core + Online Flash-Attention (`B=10240`, `n=80`):** **`18.49M tok/s`** (`44.3 ms` total, `18.30M tok/s` wall-clock).
- **Batched steady-state (`B=5120`, `n=500`, 30,720 window resets):** **`9.67M tok/s`** (`9.63M tok/s` wall-clock).
- **Zero runtime dependencies:** Pure C++17 + CUDA DLL (`daughter_engine.dll`) with zero-PyTorch Python bindings (`daughter_cuda.py`).
- **Numerically verified:** `fp32` matches `daughter.py` (`float64`) to `3.46e-6`; `fp16` / `fp16_tc` have max KL divergence `≤ 4.9e-7` and 100% exact greedy character parity across multiple `128→64` window resets.

## Architecture

- **Exact algebraic absorption:** Precomputes Layer 0's `384×384` shifted/unshifted score tables and `384×128` fused $W_o W_v$ value tables in `float64` (eliminating 100% of Layer 0 attention matmuls), and absorbs Layer 1 & pointer $W_k^T W_q/\sqrt{128}$ and $W_o W_v$ so only the 128-dim pre-attention latents $H_1, H_2$ are cached (**9.2× smaller KV cache**).
- **Hardware L2 cache pinning:** Contiguous weight blob (`4.125 MB` FP32 / `2.06 MB` prescaled FP16) pinned via `cudaStreamAttributeAccessPolicyWindow`.
- **Kernels:**
  - `src/fp16_1024_kernel.cuh` (`DAUGHTER_FP16`): 1024-thread (32-warp) `__hfma2` persistent megakernel with all KV caches in shared memory (0 DRAM KV traffic) and batched `128→64` resets. Best for `B = 1..319`.
  - `src/tc_megakernel.cuh` (`DAUGHTER_FP16_TC`): `M=16` Ampere WMMA (`16×16×16` FP16→FP32) persistent megakernel (2 blocks/SM) with single-pass Online Flash-Attention over $H_1$. Best for `B ≥ 320`.
  - `src/daughter_engine.cu` (`DAUGHTER_FP32`): Exact FP32 persistent megakernel & batched `forward()`, pure-C++ `safetensors`/`config.json` loader, and C API (`src/daughter_engine.h`).
  - `src/coop_b1_kernel.cuh` (`DAUGHTER_FP16_COOP`): Experimental 8-SM cooperative `B=1` kernel.

## Build & Run

Requires `daughter-eim1/` weights (`config.json` + `model.safetensors`), MSVC Build Tools, and CUDA (`nvcc` in `.venv` via `nvidia-cuda-nvcc`).

```powershell
# Build build\daughter_engine.dll and build\daughter_bench.exe
.\build.ps1

# Run native C++ benchmark
.\build\daughter_bench.exe .\daughter-eim1

# Verify numerical accuracy against daughter.py (float64)
.\.venv\Scripts\python.exe .\verify_and_bench.py
```

### Python Usage (No PyTorch Required)

```python
from daughter_cuda import DaughterCUDA

eng = DaughterCUDA("daughter-eim1")
print(eng.generate("~今夜的月", n=80, temperature=0.85, seed=0, precision="auto"))
poems = eng.generate_batch("~今夜的月", batch_size=2560, n=80, precision="auto")
```
