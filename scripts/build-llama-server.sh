#!/usr/bin/env bash
set -euo pipefail

repo="${LLAMA_CPP_REPO:-https://github.com/TheTom/llama-cpp-turboquant.git}"
ref="${LLAMA_CPP_REF:-feature/turboquant-kv-cache}"
source_dir="${LLAMA_CPP_SOURCE_DIR:-$(mktemp -d)}"
output="${LLAMA_SERVER_OUTPUT:-$PWD/.local/bin/llama-server}"
jobs="${BUILD_JOBS:-$(getconf _NPROCESSORS_ONLN)}"

cmake_args=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON)
if [[ "$(uname -s)" == "Darwin" ]]; then
  cmake_args+=(-DGGML_METAL=ON)
elif command -v nvcc >/dev/null 2>&1; then
  cmake_args+=(-DGGML_CUDA=ON)
fi

git clone --depth 1 --branch "$ref" "$repo" "$source_dir"
cmake -S "$source_dir" -B "$source_dir/build" \
  "${cmake_args[@]}"
cmake --build "$source_dir/build" --config Release --target llama-server -j "$jobs"
mkdir -p "$(dirname "$output")"
install -m755 "$source_dir/build/bin/llama-server" "$output"
