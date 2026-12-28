#!/usr/bin/env bash
# Build (and optionally push) the Dory 2.0 llama-server image.  Usage: scripts/make-dory2-image.sh <registry/name:tag> [--push]
# Needs Docker with a linux/amd64 builder; the compile takes 20-40 min (several GPU architectures).
set -euo pipefail
IMAGE="${1:?usage: $0 <registry/name:tag> [--push]}"
PUSH="${2:-}"
cd "$(dirname "$0")"
docker build --platform linux/amd64 -f Dockerfile.dory2 -t "$IMAGE" .
if [ "$PUSH" = "--push" ]; then
  docker push "$IMAGE"
  echo "Pushed. Use it with:  export MODSERVE_DORY2_IMAGE=$IMAGE"
else
  echo "Built $IMAGE (not pushed). Add --push, then:  export MODSERVE_DORY2_IMAGE=$IMAGE"
fi
