# Daughter CUDA Engine

A fused CUDA megakernel inference engine for **Daughter (EIM1)**—the small Chinese character-level poetry transformer (`Sauers/daughter-eim1`).

The entire autoregressive decode loop (embedding lookup, both transformer layers, KV cache updates, exact `128 → 64` sliding-window resets, pointer/copy scatter-add, and temperature sampling) executes inside **a single GPU kernel launch** with zero per-token host↔GPU synchronization and zero Python or PyTorch runtime dependencies.

## Benchmarks (NVIDIA GeForce RTX 3080 Ti)

| Workload | Shipped `daughter.py` (CPU `fp64`) | Naive PyTorch GPU (`fp32`) | **Daughter CUDA Engine** | Speedup vs Shipped |
|---|---:|---:|---:|---:|
| Single-stream `B=1, n=80` | `416 tok/s` | `237 tok/s` | **`63,776 tok/s`** (`15.7 µs/tok`) | **153×** |
| Single-stream `B=1, n=124` | `336 tok/s` | ~`240 tok/s` | **`61,535 tok/s`** (`16.3 µs/tok`) | **183×** |
| Single-stream `B=1, n=500` *(6 window resets)* | `296 tok/s` | `247 tok/s` | **`43,981 tok/s`** (`22.7 µs/tok`) | **149×** |
| Exact `fp32` `B=1, n=124` | `336 tok/s` | ~`240 tok/s` | **`37,902 tok/s`** (`26.4 µs/tok`) | **113×** |
| Small batch `B=80, n=80` *(0 DRAM KV)* | — | — | **`4.14M tok/s`** (`1.55 ms`) | **~9,900×** |
| Tensor Core batch `B=10240, n=80` | — | — | **`18.49M tok/s`** (`44.3 ms`) | **~44,400×** |
| Tensor Core steady-state `B=5120, n=500` | — | — | **`9.67M tok/s`** (`264.9 ms`) | **~32,700×** |
| `forward(B=1024, T=128)` | `~336 seq/s` (`B=64`) | `42,410 seq/s` | **`80,458 seq/s`** (`10.30M pos/s`) | **~240×** |

---

## Hardware & Software Requirements

- **GPU:** NVIDIA CUDA GPU with **≥ 96 KB** opt-in shared memory per block and Tensor Cores:
  - **Fully supported:** Ampere (**RTX 30-series**, A100, A10/A40, Orin), Ada Lovelace (**RTX 40-series**, L4/L40), Hopper (**H100/H200**), Blackwell (**RTX 50-series**, B100/B200), and Volta (V100, when built with CUDA 12.x).
  - **Partial support:** Turing (**RTX 20-series**, T4 — `sm_75`) has a 64 KB shared-memory ceiling per block, so `--precision fp16_tc` (`41 KB` smem) and `--precision coop` (`11 KB` smem) fit while `fp16` (`88 KB`) and `fp32` (`90 KB`) do not. Pascal (`GTX 10xx`) and non-NVIDIA GPUs are not supported.
- **VRAM:** ~6.2 MB for weights; `0 B` KV VRAM in `fp16` mode (shared memory); `64 KB × batch_size` in `fp16_tc` mode (~160 MB at `B=2560`).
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

**Greedy (deterministic) decoding with exact FP32 weights (`~3.5e-6` vs `float64`):**
```bash
./daughter -m ./daughter-eim1 -p "~今夜的月" -n 200 -t 0 --precision fp32
```

**Read a UTF-8 prompt from a file (helpful if your terminal has input encoding quirks):**
```bash
./daughter -m ./daughter-eim1 --prompt-file prompt.txt -n 120 --no-prompt
```

**Massive batch generation on Tensor Cores (e.g., 2,560 poems at once, redirected to a file):**
```bash
./daughter -m ./daughter-eim1 -p "~" -b 2560 -n 80 -t 0.85 -s 1 --precision fp16_tc --stats > poems.txt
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
| `--precision <mode>` | `auto` | Kernel selection: `auto` (`fp16` for `B < 320`, `fp16_tc` for `B ≥ 320`), `fp16`, `fp16_tc`, `fp32`, or `coop` |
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

# Batched generation (auto-switches to Tensor Core megakernel for B >= 320)
poems = eng.generate_batch("~今夜的月", batch_size=2560, n=80, temperature=0.85, seed=0, precision="auto")

# Exact next-character log-probabilities [B, T, 384] matching daughter.py
ids = eng.encode("~今夜的月")
logprobs, kernel_ms = eng.forward_ids([ids], precision="fp32")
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
- `fp32` `forward()` max abs log-prob error vs `float64`: `≤ 3.5e-6`
- `fp16` / `fp16_tc` `forward()` max KL divergence vs `float64`: `≤ 5e-7`
- Greedy generation: **100% character-for-character exact** across `n=80`, `n=260` (3 sliding-window resets), and prompts `> 128` characters across all kernels.

---

## Architecture Summary

- **Exact algebraic absorption:** Precomputes Layer 0's `384×384` shifted/unshifted score tables and `384×128` fused $W_o W_v$ value tables in `float64` (eliminating 100% of Layer 0 attention matmuls and Layer 0 KV storage), and absorbs Layer 1 & pointer $W_k^T W_q/\sqrt{128}$ and $W_o W_v$ so only the 128-dim pre-attention latents $H_1, H_2$ are cached (**9.2× KV cache reduction**: `589 KB → 64 KB/seq`).
- **L2 persisting cache:** Packs all runtime weights into a contiguous blob (`4.125 MB` FP32 / `2.06 MB` prescaled FP16) pinned via `cudaStreamAttributeAccessPolicyWindow` on Ampere+.
- **Specialized megakernels:**
  - `src/fp16_1024_kernel.cuh` (`fp16`): 1024-thread (32-warp) `__hfma2` single-SM persistent megakernel with all KV caches inside shared memory (0 DRAM KV traffic) and batched `128 → 64` resets.
  - `src/tc_megakernel.cuh` (`fp16_tc`): `M=16` Ampere WMMA (`16×16×16` FP16→FP32) batched megakernel (2 resident blocks/SM) with single-pass Online Flash-Attention over $H_1$.
  - `src/daughter_engine.cu` (`fp32`): Exact FP32 persistent megakernel, batched `forward()`, pure-C++ `safetensors`/`config.json` loader, and C API.
  - `src/coop_b1_kernel.cuh` (`coop`): Experimental 8-SM cooperative `B=1` kernel.
