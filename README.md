# modserve

Deploy any Hugging Face GGUF model as a private OpenAI-compatible API on [Modal](https://modal.com/).

Uses **llama.cpp** with **TurboQuant** KV cache quantization (`vito974/llama-cpp-turboquant:server-cuda12`), **ContextSift** prompt compression, speculative decoding, and persistent KV slot caching on Modal Volumes.

## Install

```bash
source .venv/bin/activate
pip install -e .
```

Or use `install.sh` (prefers `.venv/bin/python` when present):

```bash
./install.sh
```

Pass `--build-from-local` to also build `llama-server` locally from `TheTom/llama-cpp-turboquant` (`feature/turboquant-kv-cache`) via `scripts/build-llama-server.sh` into `.local/bin/llama-server`:

```bash
./install.sh --build-from-local
```

The build script enables Metal on macOS and CUDA when `nvcc` is available, and accepts `LLAMA_CPP_REPO`, `LLAMA_CPP_REF`, `LLAMA_CPP_SOURCE_DIR`, `LLAMA_SERVER_OUTPUT`, and `BUILD_JOBS`.

After installing, `modserve` is available inside the venv (`source .venv/bin/activate` first) or via `.venv/bin/modserve`.

## Quick start

```bash
source .venv/bin/activate
modserve auth
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF
```

Or without activating the venv:

```bash
.venv/bin/modserve auth
.venv/bin/modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF
```

Default timeout is `4h`. The dashboard prints the live OpenAI-compatible endpoint and an example `curl` request once ready.

## Authentication

Run `modserve auth` once, or export Modal credentials:

```bash
export MODAL_TOKEN_ID=...
export MODAL_TOKEN_SECRET=...
```

## Usage

### Model selection

```bash
# Repo only
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF

# Specific GGUF file (colon syntax)
modserve run --gguf-model w-ahmad/Qwopus3.5-9B-Coder-MTP-GGUF-MoQ:MoQ-Quants/MoQ-4.4.gguf

# Specific GGUF file (slash syntax)
modserve run --gguf-model unsloth/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q2_K_XL.gguf
```

### CPU mode

GPU tier is auto-selected by default (excluding CPU). Opt in to CPU-only execution:

```bash
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF --cpu
```

### TurboQuant KV cache

```bash
modserve run --gguf-model unsloth/Qwen3.5-4B-GGUF \
  --cache-type-k turbo4 --cache-type-v turbo4
```

`turbo4` (4.5 bpv, 3.6× compression) is recommended for near-lossless quality. `turbo3` (3.5 bpv, 4.6× compression) trades quality for lower VRAM; `turbo2`, `q8_0`, and `f16` are also supported.

### Speculative decoding (DFlash)

`--spec-type` defaults to `ngram-mod`. To use a Hugging Face DFlash draft model:

```bash
modserve run --gguf-model unsloth/Qwen3.5-4B-GGUF \
  --dflash-model owner/draft-model:quant \
  --spec-type draft-dflash \
  --spec-draft-n-max 7
```

### Batch sizes

Tune prompt processing and time-to-first-token (TTFT) with `--batch-size` (default `8192`) and `--ubatch-size` (default `2048`). Supports `K` suffix (e.g. `4k`).

### ContextSift prompt compression

ContextSift (`context-sift`) is enabled by default to compress prompts before inference. Disable it with `--no-sift`:

```bash
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF --no-sift
```

### KV slot persistence

KV cache slots are automatically persisted on the `kv-cache` Modal Volume (mounted at `/kv-cache`), namespaced per model and session. Stale slots are pruned on container startup using `MODSERVE_SLOT_TTL` (default `14400`s / 4h).

## CLI options (`run` / `deploy`)

| Flag | Short | Default | Description |
|---|---|---|---|
| `--gguf-model` | | required | GGUF repo (`repo`, `repo:file.gguf`, or `owner/repo/file.gguf`) |
| `--timeout` | | `4h` | Session duration (`30m`, `1h`, `4h`, `1d`) |
| `--gpu` | | auto | GPU tier: `T4`, `L4`, `A10G`, `A100`, `A100-80GB`, `H100` |
| `--cpu` | | `false` | Run on CPU only (`n-gpu-layers=0`) |
| `--hf-token` | | env | Hugging Face token for gated models |
| `--api-key` | | `""` | Protect endpoint with Bearer auth |
| `--session` | | `current` | Session name for concurrent models |
| `--suffix` | | `""` | Deployment suffix (changes base URL) |
| `--port` | | `8080` | Container port (`1–65535`) |
| `--ctx-size` | | `220000` | Context window in tokens (supports `K` suffix) |
| `--cache-type-k` | `--ctk` | `turbo4` | KV cache type for K (`turbo4`, `turbo3`, `turbo2`, `q8_0`, `f16`) |
| `--cache-type-v` | `--ctv` | `turbo4` | KV cache type for V (`turbo4`, `turbo3`, `turbo2`, `q8_0`, `f16`) |
| `--batch-size` | | `8192` | Prompt processing batch size (higher = faster prefill, more VRAM) |
| `--ubatch-size` | | `2048` | Physical dispatch batch size (primary TTFT knob) |
| `--dflash-model` | `--hfd` | `""` | Hugging Face DFlash draft model (`repo` or `repo:quant`) |
| `--spec-type` | | `ngram-mod` | Speculative decoding type (use `draft-dflash` with `--dflash-model`) |
| `--spec-draft-n-max` | | `7` | Maximum DFlash draft tokens |
| `--no-sift` | | enabled | Disable ContextSift prompt compression |
| `--yes` | `-y` | `false` | Skip confirmation prompt |
| `--force` | | `false` | Skip GPU fit check |
| `--keep-alive` | | `false` | (`run` only) Keep server running after CLI exits |
| `--ignore-sleep` | | `false` | (`run` only) Ignore system sleep/idle |

## Commands

| Command | Description |
|---|---|
| `auth` | Authenticate with Modal |
| `run` | Start an inference session |
| `deploy` | Deploy as persistent web endpoint |
| `ps` | List active sessions |
| `cancel` | Cancel a session |
| `open` | Open session URL in browser |
| `extend` | Extend a running session (`--time` / `-t`, default `30m`) |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```
