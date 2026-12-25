#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ROOT/build"
mkdir -p "$BUILD_DIR"

# Usage:
#   ./build.sh                     # Build for native/default GPU (CUDA_ARCH=native, or set e.g. CUDA_ARCH=sm_86)
#   CUDA_ARCH=sm_89 ./build.sh     # Build for a specific GPU architecture
#   MULTI_ARCH=1 ./build.sh        # Build portable multi-arch release fatbin (Ampere/Ada/Hopper/Blackwell + PTX)

NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
CUDA_ARCH="${CUDA_ARCH:-native}"
MULTI_ARCH="${MULTI_ARCH:-0}"

if ! command -v "$NVCC" >/dev/null 2>&1; then
    echo "Error: nvcc not found. Install CUDA Toolkit or set NVCC=/path/to/nvcc." >&2
    exit 1
fi

if [[ "$MULTI_ARCH" == "1" ]]; then
    ARCH_FLAGS=(
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90
        -gencode arch=compute_100,code=sm_100
        -gencode arch=compute_120,code=sm_120
        -gencode arch=compute_86,code=compute_86
    )
else
    ARCH_FLAGS=(-arch="$CUDA_ARCH")
fi

echo "Building libdaughter_engine.so (${ARCH_FLAGS[*]})..."
"$NVCC" -O3 "${ARCH_FLAGS[@]}" -std=c++17 --use_fast_math --ptxas-options=-v \
    -Xcompiler -fPIC \
    -I"$ROOT/src" \
    --shared "$ROOT/src/daughter_engine.cu" \
    -o "$BUILD_DIR/libdaughter_engine.so" -lcudart

echo "Building daughter CLI..."
"$CXX" -O3 -std=c++17 -pthread \
    -I"$ROOT/src" \
    "$ROOT/src/bench_cli.cpp" \
    -L"$BUILD_DIR" -ldaughter_engine \
    -Wl,-rpath,'$ORIGIN' \
    -o "$BUILD_DIR/daughter"

echo "Build succeeded:"
echo "  $BUILD_DIR/libdaughter_engine.so"
echo "  $BUILD_DIR/daughter"
