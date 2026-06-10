# modserve

Deploy any Hugging Face model as a private OpenAI-compatible API on [Modal](https://modal.com/).

Supports two engines:
- **vLLM** — for standard HF transformer models
- **llama.cpp** — for GGUF-quantized models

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

## Setup

```bash
# Authenticate with Modal
modserve auth

# Or set env vars (see .env.example)
export MODAL_TOKEN_ID=...
export MODAL_TOKEN_SECRET=...
```

## Usage

### vLLM (standard models)

```bash
modserve run --model mistralai/Mistral-7B-Instruct-v0.3 --timeout 2h
```

### llama.cpp (GGUF models) — without specific file

```bash
modserve run --engine llamacpp \
  --gguf-model Qwen/Qwen2.5-7B-Instruct-GGUF \
  --timeout 2h
```

### llama.cpp — with specific GGUF file

```bash
modserve run --engine llamacpp \
  --gguf-model w-ahmad/Qwopus3.5-9B-Coder-MTP-GGUF-MoQ:MoQ-Quants/MoQ-4.4.gguf \
  --timeout 2h
```

Use `repo_id:path/to/file.gguf` syntax to select a specific file when the repo contains multiple GGUF variants.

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
