# modserve

Deploy any Hugging Face GGUF model as a private OpenAI-compatible API on [Modal](https://modal.com/).

Uses **llama.cpp** with **TurboQuant** KV cache quantization compiled with CUDA support. Pre-built image from `vito974/llama-cpp-turboquant:server-cuda12`.

## Install

```bash
pip install modal rich huggingface-hub
```

Or install from source (inside the project venv):

```bash
source .venv/bin/activate
pip install -e .
```

After installing, the `modserve` command is available inside the venv (`source .venv/bin/activate` first) or via `.venv/bin/modserve`.

## Quick start

From the project root, activate the virtual environment, authenticate with Modal, and start a model:

```bash
source .venv/bin/activate
modserve auth
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF --timeout 2h
```

You can also run without activating the virtual environment:

```bash
.venv/bin/modserve auth
.venv/bin/modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF --timeout 2h
```

The command prints the OpenAI-compatible endpoint and an example `curl` request when the server is ready.

## Authentication

Run `modserve auth` once, or provide Modal credentials through environment variables:

```bash
export MODAL_TOKEN_ID=...
export MODAL_TOKEN_SECRET=...
```

## Usage

### Basic — without specific GGUF file

```bash
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF --timeout 2h
```

### With specific GGUF file

```bash
modserve run --gguf-model w-ahmad/Qwopus3.5-9B-Coder-MTP-GGUF-MoQ:MoQ-Quants/MoQ-4.4.gguf --timeout 2h
```

Use `repo_id:path/to/file.gguf` syntax to select a specific file when the repo contains multiple GGUF variants.

You can also use the slash path format directly from the HuggingFace download URL:

```bash
modserve run --gguf-model unsloth/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q2_K_XL.gguf --timeout 2h
```

This is equivalent to `repo_id:filename.gguf` — just split on the last `/` instead of `:`.

### TurboQuant KV cache options

```bash
modserve run --gguf-model unsloth/Qwen3.5-4B-GGUF \
  --cache-type-k turbo4 --cache-type-v turbo4 \
  --timeout 2h
```

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--cache-type-k` | `--ctk` | `turbo4` | KV cache type for K (turbo4, turbo3, turbo2, q8_0, f16) |
| `--cache-type-v` | `--ctv` | `turbo4` | KV cache type for V (turbo4, turbo3, turbo2, q8_0, f16) |

`turbo4` (4.5 bpv, 3.6× compression) is recommended for near-lossless quality. `turbo3` (3.5 bpv, 4.6× compression) for more aggressive compression.

## Commands

| Command | Description |
|---|---|
| `auth` | Authenticate with Modal |
| `run` | Start an inference session |
| `deploy` | Deploy as persistent web endpoint |
| `ps` | List active sessions |
| `cancel` | Cancel a session |
| `open` | Open session URL in browser |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```
