#!/usr/bin/env python3
"""Measure real GPU memory of llama-server on Modal and compare it with ModServe's estimate.

    python scripts/measure_vram.py --model unsloth/Qwen3-4B-GGUF:Qwen3-4B-Q4_K_M.gguf --gpu T4         # free: plan + estimates
    python scripts/measure_vram.py --model unsloth/Qwen3-4B-GGUF:Qwen3-4B-Q4_K_M.gguf --gpu T4 --run   # BILLABLE

The billable run (only with --run) starts one Modal container (default T4, ~$0.59/h; a 4B model takes ~5 minutes for the default
grid), loads the model once per (context, cache type), reads `nvidia-smi` after a short generation and stops.
It prints measured vs estimated MiB so the flat 2 GB overhead and the KV factors (turbo4 4.5 bpv, q8_0 8.5 bpv...)
can be checked against reality instead of assumed. Only f16/q8_0/q4_0 are measured on the upstream image; use
`--image vito974/llama-cpp-turboquant:server-cuda12 --caches turbo4,turbo3` to measure TurboQuant types.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gguf_meta import fetch_gguf_dims  # noqa: E402
from src.providers import UPSTREAM_CUDA_IMAGE  # noqa: E402
from src.sizing import estimate_vram_from_file_size  # noqa: E402


def _plan(args: argparse.Namespace) -> tuple[str, str, float, object]:
    repo, _, filename = args.model.partition(":")
    from huggingface_hub import HfApi

    info = HfApi(token=os.environ.get("HF_TOKEN") or None).model_info(repo, files_metadata=True)
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings or []}
    if filename not in sizes:
        sys.exit(f"{filename!r} not found in {repo}; files: {[n for n in sizes if n.endswith('.gguf')][:8]}")
    return repo, filename, sizes[filename] / 1e9, fetch_gguf_dims(repo, filename, os.environ.get("HF_TOKEN") or None)


def _measure_remote(repo: str, filename: str, ctxs: list[int], caches: list[str], image: str, gpu: str) -> list[dict]:
    import modal

    app = modal.App("modserve-vram-probe")
    img = modal.Image.from_registry(image, add_python="3.12").entrypoint([]).pip_install("huggingface-hub", "httpx")

    @app.function(image=img, gpu=gpu, timeout=1500, secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
    def probe(repo: str, filename: str, ctxs: list[int], caches: list[str], binary: str) -> list[dict]:
        import subprocess
        import time

        import httpx
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, filename=filename, token=os.environ.get("HF_TOKEN") or None)

        def used_mib() -> int:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            return int(out.stdout.strip().splitlines()[0])

        rows = []
        idle = used_mib()
        for cache in caches:
            for ctx in ctxs:
                cmd = [binary, "-m", path, "--host", "127.0.0.1", "--port", "9099", "-ngl", "999", "-c", str(ctx),
                       "-b", "8192", "-ub", "2048", "--cache-type-k", cache, "--cache-type-v", cache, "--flash-attn", "on",
                       "--no-mmap", "-np", "1"]
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                row = {"ctx": ctx, "cache": cache, "used_mib": None, "ok": False}
                try:
                    deadline = time.time() + 240
                    while time.time() < deadline and proc.poll() is None:
                        try:
                            if httpx.get("http://127.0.0.1:9099/health", timeout=3).status_code == 200:
                                break
                        except Exception:
                            time.sleep(2)
                    else:
                        raise RuntimeError("server did not become ready")
                    httpx.post("http://127.0.0.1:9099/v1/chat/completions", timeout=120,
                               json={"messages": [{"role": "user", "content": "Say hi. " * 200}], "max_tokens": 16})
                    row.update(used_mib=used_mib() - idle, ok=True)  # after a prompt: compute buffers are allocated
                except Exception as exc:  # out of memory or a refused flag: record it, keep going
                    row["error"] = str(exc)[:120]
                finally:
                    proc.kill()
                    proc.wait()
                    time.sleep(3)
                rows.append(row)
        return rows

    with app.run():
        return probe.remote(repo, filename, ctxs, caches, "/app/llama-server")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="repo:file.gguf (a small model keeps the bill tiny)")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--image", default=UPSTREAM_CUDA_IMAGE)
    ap.add_argument("--ctxs", default="4096,16384,32768")
    ap.add_argument("--caches", default="f16,q8_0")
    ap.add_argument("--run", action="store_true", help="actually start the Modal container (BILLABLE); without it only the plan is shown")
    ap.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)  # kept for old command lines: now the default
    args = ap.parse_args()

    ctxs = [int(c) for c in args.ctxs.split(",")]
    caches = [c for c in args.caches.split(",") if c]
    repo, filename, size_gb, dims = _plan(args)
    est = {(ctx, c): estimate_vram_from_file_size(size_gb, ctx, c, dims) * 1024 for c in caches for ctx in ctxs}  # GB -> ~MiB
    print(f"model {repo}:{filename}  file {size_gb:.2f} GB  dims {dims}")
    print(f"plan: {len(ctxs) * len(caches)} server starts on {args.gpu} with image {args.image}")
    if args.dry_run or not args.run:
        for (ctx, cache), mib in est.items():
            print(f"  ctx {ctx:>6} {cache:<7} estimate {mib:8.0f} MiB")
        print("plan only: nothing was started and nothing was billed (add --run to measure on a real GPU; it is billed)")
        return
    rows = _measure_remote(repo, filename, ctxs, caches, args.image, args.gpu)
    print(f"\n{'ctx':>7} {'cache':<7} {'measured MiB':>13} {'estimate MiB':>13} {'error':>8}")
    for r in rows:
        e = est.get((r["ctx"], r["cache"]), 0)
        if r["ok"]:
            err = f"{(e - r['used_mib']) / r['used_mib'] * 100:>+7.1f}%" if r["used_mib"] else f"{'n/a':>8}"
            print(f"{r['ctx']:>7} {r['cache']:<7} {r['used_mib']:>13} {e:>13.0f} {err}")
        else:
            print(f"{r['ctx']:>7} {r['cache']:<7} {'failed':>13} {e:>13.0f}   {r.get('error', '')}")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
