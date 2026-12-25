# Daughter Engine — AVX2+FMA3+F16C CPU & CUDA/PTX GPU (`avx2-engine` branch)

Hyperfast, zero-Python / zero-PyTorch native inference engines for **Daughter (EIM1)**—the Chinese character-level poetry transformer (`Sauers/daughter-eim1`):

- **Pure-CPU AVX2 + FMA3 + F16C + Raw x86-64 ASM Engine (`daughter_cpu`):** Zero GPU / zero CUDA toolkit required. Runs on any x86-64 CPU with AVX2 + FMA3 + F16C (AMD Zen/Zen 2/Zen 3/Zen 4/Zen 5, Intel Haswell/Skylake/Alder Lake/Raptor Lake+). Features **hand-written zero-spill x86-64 6×16 GEMM assembly** (`ml64` on Windows, GAS on Linux), L2-resident prescaled FP16 weights (`480 KB` active matmul weights fit inside a single Zen 3 core's `512 KB` L2 cache), log-merged pointer-copy softmax, and a lock-free sense-reversing spin-barrier for multi-core single-stream (`B=1`) decoding.
- **Fused CUDA & Raw Ampere Inline-PTX Megakernel Engine (`daughter`):** Retains the full `ptx-engine` GPU backend (NVIDIA Ampere `sm_80`/`sm_86`+) for massive GPU batching (`24.8M tok/s` on RTX 3080 Ti).

---

## Benchmarks (AMD Ryzen 5 5600X CPU + NVIDIA RTX 3080 Ti GPU)

### 1. Pure-CPU AVX2+FMA3+F16C Engine (`Ryzen 5 5600X`, 6 cores / 12 threads, ZERO GPU)

| Workload | Shipped `daughter.py` (CPU `fp64`) | **AVX2+F16C + ASM (`FP16`)** | **AVX2+ASM (`FP32`)** | Speedup vs Shipped CPU |
|---|---:|---:|---:|---:|
| Single-stream `B=1, n=80` *(6T spin-barrier)* | `416 tok/s` (`192.1 ms`) | **`129,702 tok/s`** (`0.617 ms`, `7.71 µs/tok`) | `113,475 tok/s` (`0.705 ms`) | **312×** *(2× faster than 3080 Ti `B=1`!)* |
| Single-stream `B=1, n=80` *(1T single-core)* | `416 tok/s` (`192.1 ms`) | **`71,910–83,516 tok/s`** (`0.96–1.11 ms`) | `61,190 tok/s` (`1.307 ms`) | **173×–201×** |
| Single-stream `B=1, n=124` *(6T)* | `336 tok/s` (`369.2 ms`) | **`109,145 tok/s`** (`1.136 ms`, `9.16 µs/tok`) | `110,704 tok/s` (`1.120 ms`) | **325×** |
| Single-stream `B=1, n=500` *(6T, 6 resets)* | `296 tok/s` (`1,691 ms`) | **`91,984 tok/s`** (`5.436 ms`, `10.87 µs/tok`) | `85,009 tok/s` (`5.882 ms`) | **311×** *(1.8× faster than 3080 Ti `B=1`!)* |
| Single-stream `B=1, n=2000` *(6T, 30 resets)* | ~`295 tok/s` (`~6,780 ms`) | **`89,313 tok/s`** (`22.39 ms`, `11.20 µs/tok`) | `82,009 tok/s` (`24.39 ms`) | **303×** *(1.77× faster than 3080 Ti `B=1`!)* |
| Batched `B=72, n=80` *(12T lockstep ASM)* | — | **`671,250 tok/s`** (`8.58 ms`) | `648,495 tok/s` (`8.88 ms`) | **1,612×** |
| Batched `B=432, n=80` *(12T lockstep ASM)* | — | **`759,864 tok/s`** (`45.48 ms`) | `730,377 tok/s` (`47.32 ms`) | **1,825×** |
| Steady-state `B=72, n=500` *(12T, 6 resets)* | — | **`426,338 tok/s`** (`84.44 ms`) | `395,758 tok/s` (`90.97 ms`) | **1,442×** |
| `forward(B=64, T=128)` *(12T)* | `336 seq/s` (`190.5 ms`) | **`5,076 seq/s`** (`12.61 ms`, `649.7k pos/s`) | `4,940 seq/s` (`12.96 ms`) | **15.1×** |

> **Why is `B=1` faster on a Ryzen 5 5600X CPU (`129.7k tok/s` / `92.0k tok/s` sustained) than on an RTX 3080 Ti (`60.9k–63.8k tok/s` / `50.4k tok/s` sustained)?**
> At `B=1`, Daughter has only `480 KB` of active FP16 matmul weights (`1920 × 128 × 2 B`). On Zen 3 at 4.65 GHz, splitting rows across 6 physical cores puts only **`80 KB/core`** inside each core's private 12-cycle `512 KB` L2 cache with zero PCIe/WDDM launch overhead and ~200 ns single-CCX spin-barriers—outpacing single-block GPU execution. Once batched (`B ≥ 64`), the GPU's 80 SMs and Tensor Cores pull far ahead (`24.8M tok/s` vs `760k tok/s`).

### 2. Full Comparison: Shipped CPU vs AVX2+ASM CPU vs CUDA C++ vs Raw PTX GPU

| Workload | Shipped `daughter.py` (CPU `fp64`) | **AVX2+ASM CPU (`5600X`)** | CUDA C++ GPU (`3080 Ti`) | Raw PTX GPU (`3080 Ti`) |
|---|---:|---:|---:|---:|
| Single-stream `B=1, n=80` | `416 tok/s` | **`129,702 tok/s`** | `63,776 tok/s` | `60,892 tok/s` |
| Single-stream `B=1, n=500` *(6 resets)* | `296 tok/s` | **`91,984 tok/s`** | `42.1k–44.0k tok/s` | `49.7k–51.9k tok/s` |
| Single-stream `B=1, n=2000` *(30+ resets)* | ~`295 tok/s` | **`89,313 tok/s`** | `38.8k–40.3k tok/s` | `49.1k–50.4k tok/s` |
| Peak Batched `n=80` | — | `759,864 tok/s` (`B=432`) | `18.34M tok/s` (`B=7680`) | **`24.80M tok/s`** (`B=3840`) |
| Steady-state Batched `n=500` | — | `426,338 tok/s` (`B=72`) | `9.77M tok/s` (`B=7680`) | **`12.33M tok/s`** (`B=3840`) |
| `forward(T=128)` | `336 seq/s` (`B=64`) | `5,076 seq/s` (`B=64`) | `85,078 seq/s` (`B=1024`) | **`107,841 seq/s`** (`B=1024`) |

---

## Hardware & Software Requirements

### Pure-CPU AVX2 Engine (`daughter_cpu`)
- **CPU:** Any x86-64 CPU with **AVX2 + FMA3 + F16C** (2013+ Intel Haswell and newer; all AMD Zen / Ryzen / EPYC CPUs including Ryzen 5 5600X). No AVX-512 required.
- **GPU / CUDA:** **None required.** Zero GPU driver, zero CUDA toolkit, zero Python/PyTorch runtime dependencies.
- **RAM:** ~15 MB for weights + thread scratchpads (~6 MB weights total across shared FP32 lookup tables + FP32/FP16 row-major & N16-packed slabs).

### CUDA / PTX GPU Engine (`daughter`, optional)
- **GPU:** NVIDIA **Ampere (`sm_80` / `sm_86`) or newer** (RTX 30/40/50-series, A100/H100/B200) for raw PTX kernels (`mma.sync.aligned.m16n8k16` + `ldmatrix.x4`).

---

## 1. Download the Model Weights

Both engines load `config.json` and `model.safetensors` directly from the `Sauers/daughter-eim1` folder (no conversion step needed):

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

## 2. Building the Pure-CPU AVX2 Engine from Source (No CUDA Needed)

### Windows (`build_cpu.ps1`)

**Prerequisites:** Visual Studio 2022/2026 C++ Build Tools (`cl.exe` + `ml64.exe`, both included in Desktop development with C++).

```powershell
powershell -ExecutionPolicy Bypass -File .\build_cpu.ps1
```

If `vcvars64.bat` lives in a custom path, pass `-VcvarsPath "C:\...\vcvars64.bat"`.
Outputs: `build\daughter_cpu.dll`, `build\daughter_cpu.lib`, and `build\daughter_cpu.exe`.

### Linux (`build_cpu.sh`)

**Prerequisites:** `g++` or `clang++` with C++17 and GNU assembler support (standard on every Linux distro).

```bash
chmod +x build_cpu.sh

# Portable AVX2 + FMA3 + F16C + BMI2 binary (runs on Haswell+ / Zen+)
./build_cpu.sh

# Or tune for the exact local CPU microarchitecture (-march=native)
NATIVE=1 ./build_cpu.sh
```

Outputs: `build/libdaughter_cpu.so` and `build/daughter_cpu` (embeds `$ORIGIN` rpath so both files work from any directory).

**Manual Linux build commands:**
```bash
mkdir -p build
g++ -O3 -mavx2 -mfma -mf16c -mbmi2 -funroll-loops -std=c++17 -fPIC -shared -pthread \
  -DDAUGHTER_HAS_ASM_GEMM=1 -Isrc src/daughter_cpu.cpp src/avx2_gemm_sysv.S \
  -o build/libdaughter_cpu.so
g++ -O3 -mavx2 -mfma -mf16c -mbmi2 -std=c++17 -pthread \
  -Isrc src/cpu_cli.cpp -Lbuild -ldaughter_cpu -Wl,-rpath,'$ORIGIN' \
  -o build/daughter_cpu
```

---

## 3. Generating Outputs with `daughter_cpu`

### Basic Generation

**Windows (PowerShell):**
```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
.\build\daughter_cpu.exe -m .\daughter-eim1 -p "~今夜的月" -n 80 -t 0.85 -s 42 --stats
```

**Linux:**
```bash
./build/daughter_cpu -m ./daughter-eim1 -p "~今夜的月" -n 80 -t 0.85 -s 42 --stats
```

### Common Usage Examples

**Generate 72 poems in parallel across all CPU threads (~670k–760k tok/s on 5600X):**
```bash
./build/daughter_cpu -m ./daughter-eim1 -p "~今夜的月" -b 72 -n 80 -t 0.85 -s 0 --stats > poems.txt
```

**Single-core low-power mode (`--threads 1`, still ~75k–83k tok/s on 1 Zen 3 core):**
```bash
./build/daughter_cpu -m ./daughter-eim1 -p "~今夜的月" -n 80 -t 0.85 -s 42 --threads 1 --stats
```

**Exact FP32 greedy decoding (`max_abs = 3.56e-6` vs `float64`):**
```bash
./build/daughter_cpu -m ./daughter-eim1 -p "~今夜的月" -n 200 -t 0 --precision fp32
```

**Run the full CPU benchmark suite:**
```bash
./build/daughter_cpu -m ./daughter-eim1 --bench
```

### `daughter_cpu` CLI Options Reference

| Flag | Default | Description |
|---|---|---|
| `-m, --model <dir>` | `daughter-eim1` | Folder containing `config.json` and `model.safetensors` |
| `-p, --prompt <text>` | `~` | UTF-8 prompt string (`~` starts a poem) |
| `--prompt-file <file>` | — | Read UTF-8 prompt from a file (overrides `-p`) |
| `-n, --tokens <int>` | `80` | Number of characters to generate per sequence |
| `-t, --temp <float>` | `0.85` | Sampling temperature (`0` = greedy argmax) |
| `-s, --seed <uint64>` | `0` | Base RNG seed |
| `-b, --batch <int>` | `1` | Number of independent sequences to generate |
| `--precision <mode>` | `auto` | `auto` (FP16 F16C), `fp16` (480 KB L2-fit), or `fp32` |
| `--threads <int>` | `0` (auto) | Worker threads (`0` = auto; `B=1` caps spin-barrier to physical cores ≤ 6; `1` = single-core) |
| `--no-prompt` | off | Print only generated characters |
| `--stats` | off | Print load time, run time, and `tok/s` to `stderr` |
| `--api` | off | Start zero-dependency OpenAI v1 HTTP API server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) |
| `--host <addr>` | `127.0.0.1` | Bind address for `--api` (use `0.0.0.0` to accept external connections) |
| `--port <int>` | `8000` | TCP port for `--api` |
| `--bench` | off | Run `B=1` thread-scaling, batched `n=80`/`n=500`, and `forward()` benchmarks |
| `-h, --help` | — | Print help and exit |

### OpenAI v1 Chat Completions API Server (`--api`)

Start the server on either the AVX2 CPU engine (`daughter_cpu`) or the CUDA/PTX GPU engine (`daughter`):

```bash
# Pure-CPU AVX2+ASM server (default http://127.0.0.1:8000)
./build/daughter_cpu -m ./daughter-eim1 --api --port 8000

# Or CUDA/PTX GPU server
./build/daughter -m ./daughter-eim1 --api --port 8000
```

Supports `POST /v1/chat/completions` (non-streaming JSON and `stream: true` SSE with `stream_options.include_usage`), `POST /v1/completions`, `GET /v1/models`, `GET /health`, CORS `OPTIONS`, `n` batched choices, `max_tokens`/`max_completion_tokens`, `temperature` (`0` = greedy), `seed`, and `stop` sequences.

**Example with `curl`:**
```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"daughter-eim1","messages":[{"role":"user","content":"~今夜的月"}],"max_tokens":80,"temperature":0.85,"stream":false}'
```

**Example with the official `openai` Python SDK:**
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="daughter-eim1",
    messages=[{"role": "user", "content": "~今夜的月"}],
    max_tokens=80,
    temperature=0.85,
)
print(resp.choices[0].message.content)
```

---

## 4. Python & C/C++ CPU Library Usage

### Python (Zero PyTorch / Zero NumPy / Zero CUDA Dependency)

[daughter_cpu.py](daughter_cpu.py) wraps `daughter_cpu.dll` / `libdaughter_cpu.so` via `ctypes`:

```python
from daughter_cpu import DaughterCPU

cpu = DaughterCPU("daughter-eim1")

# Single-stream (~130k tok/s across 6 cores on 5600X; pass num_threads=1 for 1 core)
print(cpu.generate("~今夜的月", n=80, temperature=0.85, seed=42))

# Batched lockstep 6x16 AVX2 ASM (~760k tok/s on 5600X)
poems = cpu.generate_batch("~今夜的月", batch_size=432, n=80, temperature=0.85, seed=0)

# Exact next-character log-probabilities [B, T, 384] matching daughter.py
ids = cpu.encode("~今夜的月")
logprobs, ms = cpu.forward_ids([ids], precision="fp32")
```

### C / C++ API

Include [src/daughter_cpu.h](src/daughter_cpu.h) and link against `daughter_cpu.lib` (Windows) or `-ldaughter_cpu` (Linux):

```c
DaughterCpuEngine* eng = daughter_cpu_create("daughter-eim1", /*num_threads=*/0);
int prompt[64], out[80];
int plen = daughter_cpu_encode(eng, "~今夜的月", prompt, 64);
double ms = 0.0;
daughter_cpu_generate_batch(eng, prompt, plen, /*batch=*/1, /*n_gen=*/80,
                            /*temp=*/0.85f, /*seed=*/42, DAUGHTER_CPU_AUTO, 0, out, &ms);
char text[512];
daughter_cpu_decode(eng, out, 80, text, sizeof(text));
puts(text);
daughter_cpu_destroy(eng);
```

---

## 5. Verification Against `daughter.py`

Verify numerical accuracy and exact `128 → 64` sliding-window greedy parity against the shipped `float64` reference (`daughter-eim1/daughter.py`):

```bash
python verify_avx2.py
```

Verified results on Ryzen 5 5600X:
- `forward(fp32, B=8, T=128)`: `max_abs = 3.56e-6`, `mean_abs = 3.95e-7`, `max_KL = 4.16e-7`, `top1 = 100.00%`
- `forward(fp16, B=8, T=128)`: `max_abs = 1.44e-3`, `mean_abs = 2.03e-4`, `max_KL = 4.74e-7`, `top1 = 100.00%`
- Greedy generation: **100% character-for-character exact** across `n=80`, `n=260` (3 resets), and `P=141 > 128` across single-core `1T`, multi-core spin-barrier `4T`/`6T`, and lockstep batched `B=20` in both `fp32` and `fp16`.
- Batched sampling (`B=96, n=200`): `0` unknown tokens, `96/96` unique sequences.

---

## 6. Optional: Building & Using the CUDA / PTX GPU Engine

The full `ptx-engine` CUDA/PTX backend remains available alongside the CPU engine:

- **Windows:** `powershell -ExecutionPolicy Bypass -File .\build.ps1` (or `-MultiArch`) → `build\daughter.exe`
- **Linux:** `./build.sh` (or `MULTI_ARCH=1 ./build.sh`) → `build/daughter`
- **Python wrapper:** [daughter_cuda.py](daughter_cuda.py) (`DaughterCUDA`)
- **GPU verification:** `python verify_and_bench.py`

---

## Architecture Summary (CPU AVX2 + Raw x86-64 ASM)

- **Exact algebraic absorption (in `float64` at load time):** Precomputes Layer 0's `384×384` shifted/unshifted score tables and `384×128` fused $W_o W_v$ value tables (eliminating 100% of Layer 0 attention matmuls & KV cache), and absorbs Layer 1 & pointer $W_k^T W_q/\sqrt{128}$ and $W_o W_v$ so only the 128-dim pre-attention latents $H_1, H_2$ are cached (`64 KB/seq` in FP16).
- **L2-fit prescaled FP16 weights + exact FP32 lookup tables:** Power-of-2 prescaling (`×256` for `L1_M`, `×64` for `L1_Wvo` & `PTR_M`) eliminates FP16 subnormals with zero rounding loss and packs all 9 active matmul matrices into **480 KB** (fitting 100% inside a single Zen 3 core's `512 KB` L2 cache), while keeping `S0/S1`, `bias`, and `pos` in exact FP32 for zero scalar F16C overhead.
- **Zero-spill hand-written x86-64 AVX2+FMA3+F16C assembly (`src/avx2_gemm_win64.asm` / `src/avx2_gemm_sysv.S`):** Eliminates compiler YMM register spills in the `6×16` (`K=128`) GEMM micro-kernel by statically pinning `ymm4..ymm15` (12 accumulators), `ymm0..ymm1` (W panel loads / `vcvtph2ps`), and `ymm2..ymm3` (ping-pong `vbroadcastss` A broadcasts) — hitting **116 GF/s per core** (+50–65% over compiler-generated intrinsics) with outer N-panel L1D blocking (`4 KB` FP16 / `8 KB` FP32 per panel) and fused scale/bias/ReLU/residual epilogues.
- **Three specialized execution paths (`src/daughter_cpu.cpp` & `src/avx2_kernels.hpp`):**
  1. **Single-stream `B=1` multi-core spin-barrier (`generate_single_seq_mt`):** Persistent pool workers synchronize via a cache-line-padded sense-reversing atomic spin-barrier, splitting all 7 GEMVs on 64-byte cache-line boundaries (0 false sharing), running Layer 0 & Layer 1 heads 0/1 in parallel, and parallelizing `128 → 64` window resets across all physical cores (`129.7k tok/s` for `n=80`, `92.0k tok/s` sustained for `n=500`). Passing `--threads 1` uses the zero-spin 1-core path (`72k–83k tok/s`).
  2. **Lockstep `M=12` batched generation (`generate_lockstep_chunk`):** Precomputes the shared prompt once, then advances chunks of `M=12` sequences in lockstep per worker thread through the zero-spill `6×16` ASM GEMM (`760k tok/s` across 12 threads on Ryzen 5 5600X).
  3. **Batched `forward()` & prefill (`prefill_batched_cpu`):** Pre-gathers contiguous `V0`/`V1` sequences, executes all matmuls through the zero-spill `6×16` ASM GEMM, and computes exact log-probabilities with zero `avx2_log_ps` calls via log-merged pointer copy (`5,076 seq/s` = `649.7k pos/s`).
- **Log-merged pointer-copy softmax (`avx2_output_softmax_sample`):** Folds sparse pointer copy probabilities into log-space only for the `≤ t+1` copied context tokens, eliminating `48 × avx2_exp_ps + 48 × avx2_log_ps` per generated token (and all `48 × avx2_log_ps` per `forward()` position) while improving `fp32` `forward()` accuracy (`3.56e-6`).
