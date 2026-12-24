#!/usr/bin/env bash
set -euo pipefail

build_from_local=false

for arg in "$@"; do
  case "$arg" in
    --build-from-local) build_from_local=true ;;
    -h|--help)
      echo "Usage: ./install.sh [--build-from-local]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

python_bin="${PYTHON:-python3}"
if [[ -x .venv/bin/python ]]; then
  python_bin=.venv/bin/python
fi

"$python_bin" -m pip install -e .

if "$build_from_local"; then
  LLAMA_SERVER_OUTPUT="${LLAMA_SERVER_OUTPUT:-$PWD/.local/bin/llama-server}" \
    ./scripts/build-llama-server.sh
fi
