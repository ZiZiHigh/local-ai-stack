#!/usr/bin/env bash
# Překompiluje llama.cpp s flagy pro AMD FX-6350 (Piledriver, bez AVX2/FMA3)
# a Vulkan backendem pro GTX 1060. Spusť po `git pull` v ~/ai/llama.cpp.
# Pozn.: FX-6350 (bdver2) FMA3 umí (lscpu: fma), takže GGML_FMA=ON je bezpečné.
set -euo pipefail

SRC="$HOME/ai/llama.cpp"
DEPS="$HOME/ai/deps"

cd "$SRC"
git pull --ff-only

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$DEPS" \
  -DGGML_NATIVE=OFF \
  -DGGML_SSE42=ON \
  -DGGML_AVX=ON \
  -DGGML_AVX2=OFF \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_BMI2=OFF \
  -DGGML_AVX512=OFF \
  -DGGML_VULKAN=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_C_FLAGS="-march=bdver2" \
  -DCMAKE_CXX_FLAGS="-march=bdver2"

cmake --build build -j"$(nproc)"
echo
echo "Hotovo. Spusť: ~/ai/start-llama.sh"
