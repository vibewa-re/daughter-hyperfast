#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ROOT/build"
mkdir -p "$BUILD_DIR"

# Usage:
#   ./build_cpu.sh              # Portable AVX2 + FMA3 + F16C + BMI2 (Haswell+/Zen+)
#   NATIVE=1 ./build_cpu.sh     # Tune for local CPU microarchitecture (-march=native)

CXX="${CXX:-g++}"
NATIVE="${NATIVE:-0}"

if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "Error: C++ compiler '$CXX' not found. Install g++ or clang++, or set CXX=..." >&2
    exit 1
fi

if [[ "$NATIVE" == "1" ]]; then
    SIMD_FLAGS=(-march=native)
else
    SIMD_FLAGS=(-mavx2 -mfma -mf16c -mbmi2)
fi

echo "Building libdaughter_cpu.so (${SIMD_FLAGS[*]} + hand-written x86-64 AVX2 ASM)..."
"$CXX" -O3 "${SIMD_FLAGS[@]}" -funroll-loops -std=c++17 -fPIC -shared -pthread \
    -DDAUGHTER_HAS_ASM_GEMM=1 \
    -Wall -Wextra -Wno-unused-function \
    -I"$ROOT/src" \
    "$ROOT/src/daughter_cpu.cpp" \
    "$ROOT/src/avx2_gemm_sysv.S" \
    -o "$BUILD_DIR/libdaughter_cpu.so"

echo "Building daughter_cpu CLI..."
"$CXX" -O3 "${SIMD_FLAGS[@]}" -std=c++17 -pthread \
    -Wall -Wextra \
    -I"$ROOT/src" \
    "$ROOT/src/cpu_cli.cpp" \
    -L"$BUILD_DIR" -ldaughter_cpu \
    -Wl,-rpath,'$ORIGIN' \
    -o "$BUILD_DIR/daughter_cpu"

echo "Build succeeded:"
echo "  $BUILD_DIR/libdaughter_cpu.so"
echo "  $BUILD_DIR/daughter_cpu"
