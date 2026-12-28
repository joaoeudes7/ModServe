#!/usr/bin/env bash
# Turn the llama-server build cache (published by the Colab bootstrap to a Hugging Face repo)
# into a ready Docker image.
#
#   export HF_TOKEN=hf_...
#   scripts/make-image.sh --repo <hf-user>/modserve-bin --tag ghcr.io/<user>/modserve-llama:upstream-sm75 [--push]
#
# Optional: --file <tarball name> (default: newest *.tar.gz in the repo), --base <docker base image>.
# The Colab side fills the repo when MODSERVE_BIN_REPO=<hf-user>/modserve-bin is set before `modserve run`.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-$here/../.venv/bin/python3}"
[[ -x "$py" ]] || py="python3"

repo="${MODSERVE_BIN_REPO:-}"; file=""; tag=""; base=""; push=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) repo="$2"; shift 2;;
    --file) file="$2"; shift 2;;
    --tag)  tag="$2"; shift 2;;
    --base) base="$2"; shift 2;;
    --push) push=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
[[ -n "$repo" && -n "$tag" ]] || { sed -n '2,9p' "$0"; exit 2; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# 1. fetch the cached tarball (private repo ok: uses HF_TOKEN)
tarball="$("$py" -I - "$repo" "$file" "$work" <<'PY'
import sys
from huggingface_hub import HfApi, hf_hub_download
repo, name, out = sys.argv[1:4]
if not name:
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".tar.gz")]
    if not files:
        sys.exit("no *.tar.gz in " + repo + " (run a Colab session with MODSERVE_BIN_REPO set first)")
    name = sorted(files)[-1]
print(hf_hub_download(repo, name, local_dir=out))
PY
)"
fname="$(basename "$tarball")"
echo "cache: $fname"

# 2. parse and validate labels from the cache name (llama-server-<fork>[-<10-hex>]-sm<cap>-cuda<ver>.tar.gz)
re='^llama-server-([a-z]+)(-[0-9a-f]{10})?-sm([0-9a-z]+)-cuda([0-9]+(\.[0-9]+)?|none)\.tar\.gz$'
if [[ ! "$fname" =~ $re ]]; then
  echo "error: unrecognized cache tarball name: $fname" >&2
  exit 1
fi
fork="${BASH_REMATCH[1]}"
sm="${BASH_REMATCH[3]}"
cuda_v="${BASH_REMATCH[4]}"

# 3. extract only the single expected regular file
"$py" -I - "$tarball" "$work" <<'PY'
import os, sys, tarfile
tarball, dest_dir = sys.argv[1:3]
with tarfile.open(tarball, "r:gz") as tar:
    members = tar.getmembers()
    if [m.name for m in members] != ["llama-server"] or not members[0].isfile():
        sys.exit(f"error: unexpected cache contents: {[m.name for m in members]}")
    try:
        tar.extractall(dest_dir, members=members, filter="data")
    except TypeError:
        tar.extractall(dest_dir, members=members)
os.chmod(os.path.join(dest_dir, "llama-server"), 0o755)
PY

# 4. pick the CUDA base from the cache name (…-cuda12.4.tar.gz -> nvidia/cuda:12.4.1-runtime-ubuntu22.04)
if [[ -z "$base" ]]; then
  if [[ ! "$cuda_v" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "error: cannot derive CUDA base image from cuda=$cuda_v; pass --base" >&2
    exit 1
  fi
  base="nvidia/cuda:${cuda_v}.1-runtime-ubuntu22.04"
fi
echo "base: $base"
echo "contents: llama-server ($fork, sm$sm) + CUDA $cuda_v runtime. No model, no keys. Runs only on GPUs of architecture sm$sm."

# 5. build (and optionally push)
docker build --platform linux/amd64 --build-arg BASE="$base" \
  --build-arg LLAMA_FORK="$fork" --build-arg LLAMA_SM="$sm" --build-arg LLAMA_CUDA="$cuda_v" \
  -f "$here/Dockerfile.runtime" -t "$tag" "$work"
(( push )) && docker push "$tag"
echo "image ready: $tag"
