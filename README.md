# Daughter Raw PTX Engine (`ptx-engine` branch)

A raw Ampere inline-PTX megakernel inference engine for **Daughter (EIM1)**—the small Chinese character-level poetry transformer (`Sauers/daughter-eim1`).

The entire autoregressive decode loop (embedding lookup, both transformer layers, KV cache updates, exact `128 → 64` sliding-window resets, pointer/copy scatter-add, and temperature sampling) executes inside **a single GPU kernel launch** using hand-written Ampere inline PTX (`mma.sync.aligned.m16n8k16`, `ldmatrix.x4`, `ld.global.nc.v4`, `ld.global.cs.v4`, `fma.rn.f16x2`, SFU `ex2`/`lg2`/`rcp`/`rsqrt`), with zero per-token host↔GPU synchronization and zero Python or PyTorch runtime dependencies.

*(For the CUDA C++ runtime engine, see the `cuda` branch; for the pure-CPU AVX2+ASM engine, see the `avx2-engine` branch.)*

## Benchmarks

### NVIDIA B300 SXM6 AC (`sm_103`, 148 SMs, 227 KB smem/SM — 5-Kernel Pure-PTX CUDA-Graph Pipeline)

| Workload | Shipped `daughter.py` (CPU `fp64`) | **Raw PTX (`ptx_tc` on B300)** | Speedup vs Shipped |
|---|---:|---:|---:|
| Massive batch `B=65,536, n=80` *(5.24M tok)* | `416 tok/s` | **`107.55M tok/s`** (`48.75 ms` kernel; `100.05M` wall) | **~258,000×** |
| Massive batch `B=131,072, n=80` *(10.49M tok)* | `416 tok/s` | **`110.91M tok/s`** (`94.54 ms` kernel) | **~266,000×** |
| Massive batch `B=196,608, n=80` *(15.73M tok)* | `416 tok/s` | **`113.02M tok/s`** (`139.17 ms` kernel; `101.42M` wall) | **~271,000×** |
| **Peak batch `B=262,144, n=80`** *(20.97M tok)* | `416 tok/s` | **`114.16M tok/s`** (`183.70 ms` kernel; **`101.53M` wall**) | **~274,000×** |
| Steady-state `B=65,536, n=500` *(6 resets)* | `296 tok/s` | **`57.46M tok/s`** (`570.27 ms` kernel; `53.62M` wall) | **~194,000×** |
| **Steady-state `B=131,072, n=500`** *(65.5M tok)* | `296 tok/s` | **`59.10M tok/s`** (`1,108.9 ms` kernel; `55.66M` wall) | **~200,000×** |
| **`forward(B=16,384, T=128)`** | `~336 seq/s` (`B=64`) | **`594,330 seq/s`** (`27.57 ms`, **`76.07M pos/s`**) | **~1,769×** |

### NVIDIA GeForce RTX 3080 Ti (`sm_86`, 80 SMs)

| Workload | Shipped `daughter.py` (CPU `fp64`) | **Raw PTX (`PTX1`/`PTXT`)** | Speedup vs Shipped |
|---|---:|---:|---:|
| Single-stream `B=1, n=80` | `416 tok/s` | **`60,892 tok/s`** (`16.4 µs/tok`) | **146×** |
| Single-stream `B=1, n=500` *(6 resets)* | `296 tok/s` | **`49,699–51,857 tok/s`** (`19.3–20.1 µs/tok`) | **175×** |
| Single-stream `B=1, n=2000` *(31 resets)* | ~`295 tok/s` | **`49,146–50,419 tok/s`** (`19.8–20.3 µs/tok`) | **171×** |
| Small batch `B=80, n=500` *(6 resets)* | — | **`3.20M–3.44M tok/s`** | **~11,600×** |
| Batched TC `B=256, n=80` | — | **`4.24M–4.55M tok/s`** | **~10,900×** |
| Batched TC `B=1280, n=80` | — | **`19.46M–20.48M tok/s`** | **~49,200×** |
| Batched TC `B=3840, n=80` *(3 blk/SM wave)* | — | **`24.34M–24.80M tok/s`** (`12.4 ms`) | **~59,600×** |
| Batched TC `B=7680, n=80` *(2× 3 blk/SM)* | — | **`24.51M–24.77M tok/s`** (`24.8 ms`) | **~59,500×** |
| Steady-state TC `B=3840, n=500` | — | **`12.05M–12.33M tok/s`** (`155.7 ms`) | **~41,600×** |
| Steady-state TC `B=7680, n=500` | — | **`12.04M–12.29M tok/s`** (`312.5 ms`) | **~41,500×** |
| `forward(B=1024, T=128)` | `~336 seq/s` (`B=64`) | **`103,645–107,841 seq/s`** (`13.80M pos/s`) | **~321×** |

---

## Hardware & Software Requirements

- **GPU:** NVIDIA **Ampere (`sm_80` / `sm_86`) or newer** GPU (`mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + ≥ 96 KB opt-in shared memory):
  - **Fully supported:** Ampere (**RTX 30-series**, A100, A10/A40, Orin), Ada Lovelace (**RTX 40-series**, L4/L40), Hopper (**H100/H200**), Blackwell (**RTX 50-series**, B100/B200/B300). On large-shared-memory datacenter GPUs (≥ 200 KB opt-in smem: H100/H200/B200/B300), `ptx_tc` automatically dispatches batches `B ≥ 4096` (and `forward()` `B ≥ 1024`) to the 5-kernel zero-spill pure-PTX CUDA-Graph pipeline (`src/ptx_b300_megakernel.cuh`).
  - **Not supported:** Turing (`sm_75`), Volta (`sm_70`), Pascal (`sm_61`), and non-NVIDIA GPUs (use the `cuda` branch for WMMA / CUDA C++ or `avx2-engine` for CPU).
- **VRAM:** `2.53 MB` for weights (`2.06 MB` FP16 + `0.48 MB` pre-packed MMA weights L2-pinned together in one contiguous window); `0 B` KV VRAM in `ptx_b1` mode (shared memory); `64 KB × batch_size` in `ptx_tc` mode (~240 MB at `B=3840`).
- **Driver:** An NVIDIA GPU driver supporting the CUDA toolkit version used to build the binary (e.g., CUDA 13.x driver for CUDA 13 builds, CUDA 12.x driver for CUDA 12 builds). No PyTorch or Python runtime is needed to run the compiled binary.

---

## 1. Download the Model Weights

The engine loads `config.json` and `model.safetensors` directly from the `Sauers/daughter-eim1` folder (no conversion step needed):

```bash
git lfs install
git clone https://huggingface.co/Sauers/daughter-eim1
```

Or with Python:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Sauers/daughter-eim1', local_dir='daughter-eim1')"
```

---

## 2. Generating Outputs with the Compiled Binary

Prebuilt releases include two files that should stay in the same directory:

- **Linux:** `daughter` and `libdaughter_engine.so` *(the executable embeds `$ORIGIN` rpath, so it finds `libdaughter_engine.so` automatically in the same folder)*
- **Windows:** `daughter.exe`, `daughter_engine.dll`, and `cudart64_*.dll`

### Basic Generation

**Linux:**
```bash
./daughter -m ./daughter-eim1 -p "~今夜的月" -n 80 -t 0.85 -s 42 --stats
```

**Windows (PowerShell):**
```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
.\daughter.exe -m .\daughter-eim1 -p "~今夜的月" -n 80 -t 0.85 -s 42 --stats
```

> **Note:** In Daughter's training format, `~` marks the start of a poem. Setting `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8` in Windows PowerShell ensures Chinese characters render cleanly in the terminal.

### Common Usage Examples

**Generate 10 poems in parallel (different deterministic seeds `seed + i`):**
```bash
./daughter -m ./daughter-eim1 -p "~今夜的月" -b 10 -n 80 -t 0.85 -s 0 --stats
```

**Greedy (deterministic) decoding:**
```bash
./daughter -m ./daughter-eim1 -p "~今夜的月" -n 200 -t 0
```

**Read a UTF-8 prompt from a file (helpful if your terminal has input encoding quirks):**
```bash
./daughter -m ./daughter-eim1 --prompt-file prompt.txt -n 120 --no-prompt
```

**Massive batch generation on raw PTX Tensor Cores (e.g., 3,840 poems at once — exact 3 blocks/SM wave on RTX 3080 Ti):**
```bash
./daughter -m ./daughter-eim1 -p "~" -b 3840 -n 80 -t 0.85 -s 1 --precision ptx_tc --stats > poems.txt
```

**Run the full benchmark suite:**
```bash
./daughter -m ./daughter-eim1 --bench
```

### CLI Options Reference

| Flag | Default | Description |
|---|---|---|
| `-m, --model <dir>` | `daughter-eim1` | Folder containing `config.json` and `model.safetensors` |
| `-p, --prompt <text>` | `~` | UTF-8 prompt string (`~` starts a poem) |
| `--prompt-file <file>` | — | Read UTF-8 prompt from a file (overrides `-p`) |
| `-n, --tokens <int>` | `80` | Number of characters to generate per sequence |
| `-t, --temp <float>` | `0.85` | Sampling temperature (`0` = greedy argmax) |
| `-s, --seed <uint64>` | `0` | Base RNG seed (sequence `i` uses `seed` mixed with `i + 1`) |
| `-b, --batch <int>` | `1` | Number of independent sequences to generate in parallel |
| `--precision <mode>` | `auto` | Kernel selection: `auto` (`ptx_b1` for `B < 256`, `ptx_tc` for `B ≥ 256`), `ptx_b1` (`ptx`), or `ptx_tc` |
| `--no-prompt` | off | Print only generated characters (omit prompt prefix) |
| `--stats` | off | Print model load time, kernel time, wall time, and `tok/s` to `stderr` |
| `--api` | off | Start zero-dependency OpenAI v1 HTTP API server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) |
| `--host <addr>` | `127.0.0.1` | Bind address for `--api` (use `0.0.0.0` to accept external connections) |
| `--port <int>` | `8000` | TCP port for `--api` |
| `--bench` | off | Run single-stream, batched, and `forward()` benchmarks |
| `-h, --help` | — | Print help and exit |

### OpenAI v1 Chat Completions API Server (`--api`)

```bash
./daughter -m ./daughter-eim1 --api --port 8000
```

Supports `POST /v1/chat/completions` (non-streaming JSON and `stream: true` SSE with `stream_options.include_usage`), `POST /v1/completions`, `GET /v1/models`, `GET /health`, CORS `OPTIONS`, `n` batched choices (mapped directly to GPU batch size), `max_tokens`/`max_completion_tokens`, `temperature` (`0` = greedy), `seed`, and `stop` sequences.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"daughter-eim1","messages":[{"role":"user","content":"~今夜的月"}],"max_tokens":80,"temperature":0.85}'
```

---

## 3. Building from Source

### Linux

**Prerequisites:**
- NVIDIA CUDA Toolkit (`nvcc`, `libcudart` — CUDA 12.x or 13.x)
- `g++` with C++17 support

**Build with `build.sh`:**
```bash
chmod +x build.sh

# Fast build for the GPU installed on this machine (-arch=native)
./build.sh

# Build for a specific GPU architecture (e.g. sm_86 = RTX 30xx, sm_89 = RTX 40xx, sm_90 = H100)
CUDA_ARCH=sm_89 ./build.sh

# Build a portable multi-arch release fatbin (Ampere / Ada / Hopper / Blackwell + PTX JIT)
MULTI_ARCH=1 ./build.sh
```

Outputs are written to `build/libdaughter_engine.so` and `build/daughter`.

**Manual `nvcc` + `g++` commands (if not using `build.sh`):**
```bash
mkdir -p build
nvcc -O3 -arch=native -std=c++17 --use_fast_math -Xcompiler -fPIC \
  -Isrc --shared src/daughter_engine.cu -o build/libdaughter_engine.so -lcudart
g++ -O3 -std=c++17 -Isrc src/bench_cli.cpp \
  -Lbuild -ldaughter_engine -Wl,-rpath,'$ORIGIN' -o build/daughter
```

> **Linux distribution tip:** If shipping prebuilt Linux binaries to machines without the matching CUDA Toolkit installed, bundle `libcudart.so.<major>` alongside `daughter` and `libdaughter_engine.so` (the `$ORIGIN` rpath will pick it up automatically).

---

### Windows

**Prerequisites:**
- **Visual Studio 2022/2026 Build Tools** (Desktop development with C++ / MSVC `cl.exe`)
- **CUDA Toolkit** (`nvcc.exe`) — either installed system-wide (`CUDA_PATH`) or installed locally into `.venv` via `uv` / `pip`:
  ```powershell
  uv venv .venv
  uv pip install --python .venv\Scripts\python.exe nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-cccl nvidia-cuda-crt nvidia-nvvm
  ```

**Build with `build.ps1`:**
```powershell
# Fast build for RTX 30-series (default -Arch sm_86; change to sm_89 for RTX 40xx, sm_120 for RTX 50xx)
powershell -ExecutionPolicy Bypass -File .\build.ps1

# Build for a specific GPU architecture
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Arch sm_89

# Build a portable multi-arch release fatbin (Ampere / Ada / Hopper / Blackwell + PTX JIT)
powershell -ExecutionPolicy Bypass -File .\build.ps1 -MultiArch
```

If `nvcc` or `vcvars64.bat` lives in a custom location, pass `-CudaPath` and/or `-VcvarsPath` explicitly. Outputs are written to `build\daughter_engine.dll`, `build\daughter.exe`, and the matching `build\cudart64_*.dll`.

---

## 4. Python & C/C++ Library Usage

### Python (Zero PyTorch Dependency)

[daughter_cuda.py](daughter_cuda.py) wraps the shared library via `ctypes` and automatically loads `daughter_engine.dll` (Windows) or `libdaughter_engine.so` (Linux) from `build/`, the repo root, or `DAUGHTER_LIB_PATH`:

```python
from daughter_cuda import DaughterCUDA

eng = DaughterCUDA("daughter-eim1")

# Single sequence (~61k tok/s wall-clock directly from Python)
print(eng.generate("~今夜的月", n=80, temperature=0.85, seed=0, precision="auto"))

# Batched generation (auto-switches to raw PTX Tensor Core megakernel for B >= 256)
poems = eng.generate_batch("~今夜的月", batch_size=3840, n=80, temperature=0.85, seed=0, precision="auto")

# Next-character log-probabilities [B, T, 384] matching daughter.py
ids = eng.encode("~今夜的月")
logprobs, kernel_ms = eng.forward_ids([ids], precision="ptx_tc")
```

### C / C++ API

Include [src/daughter_engine.h](src/daughter_engine.h) and link against `daughter_engine.lib` (Windows) or `-ldaughter_engine` (Linux):

```c
DaughterEngine* eng = daughter_create("daughter-eim1");
int prompt[64], out[80];
int plen = daughter_encode(eng, "~今夜的月", prompt, 64);
float kernel_ms = 0.0f;
daughter_generate_batch(eng, prompt, plen, /*batch=*/1, /*n_gen=*/80,
                        /*temp=*/0.85f, /*seed=*/42, DAUGHTER_AUTO, out, &kernel_ms);
char text[512];
daughter_decode(eng, out, 80, text, sizeof(text));
puts(text);
daughter_destroy(eng);
```

---

## 5. Verification Against `daughter.py`

To verify numerical accuracy and exact `128 → 64` sliding-window greedy parity against the reference `float64` implementation in `daughter-eim1/daughter.py` (requires `torch` + `safetensors` in `.venv`):

```bash
python verify_and_bench.py
```

Expected results:
- `ptx_tc` `forward()` max KL divergence vs `float64`: `≤ 5e-7`
- Greedy generation: **100% character-for-character exact** across `n=80`, `n=260` (3 sliding-window resets), and prompts `> 128` characters for both `ptx_b1` and `ptx_tc`.

---

## Architecture Summary

- **Exact algebraic absorption:** Precomputes Layer 0's `384×384` shifted/unshifted score tables and `384×128` fused $W_o W_v$ value tables in `float64` (eliminating 100% of Layer 0 attention matmuls and Layer 0 KV storage), and absorbs Layer 1 & pointer $W_k^T W_q/\sqrt{128}$ and $W_o W_v$ so only the 128-dim pre-attention latents $H_1, H_2$ are cached (**9.2× KV cache reduction**: `589 KB → 64 KB/seq`).
- **Contiguous L2 persisting cache:** Packs FP16 weights (`2.06 MB`) + native `mma.sync.m16n8k16` pre-packed `uint4` weight tiles (`0.48 MB`) into one contiguous `2.53 MB` buffer pinned via `cudaStreamAttributeAccessPolicyWindow` on Ampere+.
- **Raw Ampere Inline-PTX Kernels:**
  - `src/ptx_primitives.cuh`: Raw PTX wrappers for `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, non-volatile `ld.global.nc.v4.u32`, `__ldcs` streaming loads (`ld.global.cs.v4.u32`), `mul.rn.f16x2` / `fma.rn.f16x2`, `cvt.rn.f16x2.f32`, 1-cycle SFU `ex2.approx.ftz.f32` / `lg2.approx.ftz.f32` / `rcp.approx.ftz.f32` / `rsqrt.approx.ftz.f32`, `shfl.sync.bfly.b32`, and host-side `pack_weight_mma_16x16`.
  - `src/ptx_tc_megakernel.cuh` (`ptx_tc`): Direct `mma.sync.m16n8k16` + `ldmatrix.x4` GEMMs with zero `wmma_out` staging buffer, compact `32,960 B` shared memory enabling **3 resident blocks/SM** (240 concurrent blocks across 80 SMs), register-cached pointer queries/scores (zero stack frame in `forward()`), and 4-way pipelined streaming-load Online Flash-Attention.
  - `src/ptx_b1_megakernel.cuh` (`ptx_b1`): 1024-thread bank-conflict-free padded smem (`H1[128][136]`, `H2[128][136]`, `partial[2][16][132]`), all-1024-thread warp-pair `shfl_xor(16)` reductions, compile-time `WITH_TC_RESET` specialization (`0 B` stack/spills on short sequences), and a single-pass 32-warp Tensor-Core `mma.sync.m16n8k16` `128 → 64` window reset (~5× faster reset: `230k` vs `1.12M` cycles).
  - `src/ptx_b300_megakernel.cuh` (`ptx_tc` on ≥ 200 KB smem GPUs such as H100/B200/B300, `B ≥ 4096`): 5-kernel zero-spill pure-PTX CUDA-Graph pipeline (seed- & prompt-agnostic cached `cudaGraphExec_t`, zero `cuBLAS` dependency):
    1. `b5_k1_l0_attn`: 32 regs, 0 barriers, `10 KB` smem (64 warps/SM = 100% occupancy), `fma.rn.f16x2` L0 attention + fused RMSNorm.
    2. `b5_k2_l0_mlp_l1q`: 80 regs, `M=64` (4× weight reuse), padded smem (`H_LD=136`, `X_LD=132`) eliminating 8-way `ldmatrix.x4` bank conflicts, 4-deep L2 weight prefetch, coalesced `uint4` query output.
    3. `b5_k3_l1_flash_tc`: 80 regs, 0 barriers, `34.8 KB` smem (~150 KB/SM L1 headroom), `cp.async.ca` + Tensor-Core `mma.sync.m16n8k16` $Q K^T$ and `ldmatrix.x4.trans` + `mma.sync.m16n8k16` $P V$ online Flash-Attention.
    4. `b5_k4_l1_wvo_mlp_out`: 80 regs, `M=64`, padded `B_LD=264`, fused `L1_Wvo` + `L1_MLP` + final RMSNorm + `ptr_q` + FP16 unembed logits (halving logits HBM bandwidth).
    5. `b5_k5_ptr_sample_tc<MODE>`: 58 regs, 0 barriers, `34.8 KB` smem (4 blocks/SM = 32 warps/SM), templated sampling / greedy / `forward()` modes with Tensor-Core pointer attention and direct log-merged softmax.
