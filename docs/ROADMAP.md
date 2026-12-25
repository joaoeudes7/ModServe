# Roadmap

## Alternative inference engines (beyond llama.cpp)

Goal: let a session run on engines other than llama.cpp (first candidate:
[PolyStrata](https://github.com/simplexai-labs/PolyStrata), a separate MoE-focused
engine that offloads across VRAM/RAM/SSD and serves an OpenAI/Anthropic API on
`localhost:8080`). Today the engine is hard-wired: `engine = ENGINES["llamacpp"]`
in `src/app.py`.

### Analysis: how much is llama.cpp-specific?

It is **more than the binary**, but much less than a rewrite. The coupling falls in
three layers:

**1. Command and image — small (already half-abstracted).**
`src/engines.py` has an `ENGINES` registry with `image()` and `serve_cmd()`, and the
image is now configurable (`--image`, Settings, `docker_image`). Still llama-specific:
the `serve_cmd` signature (`ctk`, `ctv`, `ubatch_size`, `ngl`, `spec_type`,
`dflash_model`), the `/app/llama-server` path, and model loading (`-hf repo:file` or a
path to a single `.gguf`). PolyStrata instead takes a `MODEL_PATH` folder containing
only `.gguf` files and its own CLI.

**2. Runtime behaviour in `src/app.py` — medium.**
- Readiness uses `GET /health` on the internal port (`app.py:371`, `:407`); another engine may use a different path.
- The proxy to the internal port is engine-agnostic **only if** the engine speaks the
  OpenAI `/v1/*` API (PolyStrata does).
- KV slot persistence (`KVSlotStore`, `/slots/0?action=save|restore`, `--slot-save-path`)
  is a llama-server feature. It must become an optional capability.
- Speculative decoding / DFlash draft models and `--cache-type-*` are llama-server flags.

**3. Sizing, models and metrics in `src/cli.py` and the TUI — the largest part.**
- GPU choice and fit checks (`estimate_vram_from_file_size`, `KV_CACHE_FACTOR`,
  `recommend_gpu`, `resolve_gpu_tier`) assume "whole GGUF in VRAM + KV cache". An engine
  that offloads experts to RAM/SSD needs a different formula and also RAM/disk sizing on
  the Modal function (memory, ephemeral disk), not just a GPU tier.
- KV cache types (`turbo4/3/2`, `q8_0`, `f16`) are llama.cpp-fork options; the picker's
  "KV cache" field and `--cache-type-k/-v` flags must become engine-specific or hidden.
- Model discovery is GGUF-only (Hugging Face `filter=gguf`); engines with their own
  model catalog (PolyStrata ships a fixed list of ~12 MoE models) need a different source.
- Dashboard metrics parse log lines with regexes (`GPU KV cache usage`, throughput);
  other engines log differently, so parsing must live in the engine class.

### Proposed design

1. **Engine protocol** in `src/engines.py` with capabilities, instead of one concrete class:
   `name`, `default_image`, `image_presets`, `serve_cmd(session)`, `health_path`,
   `supports_kv_slots`, `supports_speculative`, `kv_cache_types` (empty = hide the field),
   `resolve_model(...)`, `parse_metrics(line)`, `estimate_resources(model, gpu)`.
   Pass a single session config object rather than a growing kwarg list.
2. **Selection:** `--engine` on `run`/`deploy`, `engine` key in the config, an Engine
   dropdown in Settings (like the Docker image one). `app.py` reads it through an
   env var like `MODSERVE_IMAGE`.
3. **Per-engine image presets and defaults** (the current `DOCKER_IMAGE_PRESETS`
   becomes a property of the engine).
4. **Capability-gated UI:** hide KV cache / speculative options when the engine does
   not support them; warn on incompatible combinations (e.g. a turbo KV type with a
   non-turbo image).

### Phases

| Phase | Scope | Risk |
|-------|-------|------|
| 1 | Introduce the engine protocol; port llama.cpp to it with no behaviour change; `--engine` + Settings dropdown (only `llamacpp` listed) | low |
| 2 | Move health path, KV slots, metrics parsing and cache-type options behind capabilities | medium |
| 3 | PolyStrata engine: image (build or community image), `serve_cmd`, `MODEL_PATH` handling, model catalog, RAM/disk sizing | high |
| 4 | Further engines (e.g. vLLM-style servers) using the same protocol | depends |

### Open questions

- PolyStrata publishes no official image; options are building one in CI or depending
  on a community build (`yakuza8702/polystrata-docker`, `icedream/docker-polystrata`).
  Needs a decision, and a check that it runs on Modal GPUs (CUDA 13, driver version).
- PolyStrata's speed-up figures come from the project's own benchmarks; verify them on
  the target Modal GPUs before recommending it as a default.
- Whether to keep GGUF-only discovery for llama.cpp while adding per-engine catalogs.
