# Adding an inference engine

modserve is engine-agnostic: an *engine* is any inference server that exposes an
OpenAI-compatible HTTP API inside a container image. Engines live in
`src/engines.py`; the CLI, the Modal app (`src/app.py`) and the TUI only use what an
engine declares.

## Quick start without code: the `custom` engine

```bash
modserve run --engine custom \
  --image vllm/vllm-openai:latest \
  --engine-cmd 'vllm serve {model} --port {port} --max-model-len {ctx_size}' \
  --gguf-model org/model
```

- Placeholders in `--engine-cmd`: `{model}`, `{port}`, `{ctx_size}`, `{api_key}`.
- The server must listen on `{port}` and answer `GET /health` (override with the
  `engine_health` config key / `MODSERVE_ENGINE_HEALTH`).
- KV cache options, KV slot persistence and speculative decoding are **off** for it.
- Settings (`s` in the TUI) has no engine dropdown: **the engine follows the Docker image**. Each
  row of `IMAGE_PRESETS` (`src/providers/__init__.py`) names its engine; a custom image runs as
  `llamacpp` unless you give it a start command (then it runs as `custom`).

## Image ↔ engine ↔ model map (auto-select)

`IMAGE_PRESETS` is the single source of truth. Each preset has `engine`, `match` (substrings of the
model name / GGUF filename such as `bonsai` or `iq2_kt`), `kv_cache_types`, `binary` and
`drop_flags`. With `docker_image: auto` the first matching preset for the engine wins, else the
engine's fallback preset. The TUI shows the picked image in an IMAGE column.

Config keys (global config file): `engine`, `engine_cmd`, `engine_health`,
`docker_image`. Precedence: CLI flag > environment (`MODSERVE_ENGINE`,
`MODSERVE_ENGINE_CMD`, `MODSERVE_ENGINE_HEALTH`, `MODSERVE_IMAGE`) > config > default.

## Writing a first-class engine

Subclass `Engine` and register it in `ENGINES`:

```python
class MyEngine(Engine):
    name = "myengine"                      # id used by --engine / config
    label = "My Engine"                    # shown in Settings
    health_path = "/health"                # readiness probe (GET, 2xx = ready)
    supports_kv_slots = False              # llama-server /slots save/restore
    supports_speculative = False
    kv_cache_types = ()                    # non-empty => KV cache options are shown
    image_presets = (("My image (default)", "org/img:tag"),)   # first = default

    def serve_cmd(self, model, api_key="", port=8080, ctx_size=65536, **options):
        return ["my-server", "--model", model, "--port", str(port)]

    def parse_metrics(self, line):         # optional, feeds the dashboard
        return {}                          # keys: "gpu_cache", "throughput"
```

### What each capability controls

| Attribute | Effect when set |
|-----------|-----------------|
| `kv_cache_types` | non-empty: TUI shows the KV cache field/column and passes `--cache-type-k/-v`; empty: all of that is hidden |
| `supports_kv_slots` | the Modal app creates a `KVSlotStore` and restores/saves slots through the engine's `/slots` API |
| `health_path` | used for readiness and the recovery watcher |
| `image_presets` | options of the Docker image dropdown; first entry is the default |
| `parse_metrics(line)` | returns `{"gpu_cache": "12.5", "throughput": "33.1"}` for the dashboard |

`serve_cmd` receives the options modserve knows about (`ctk`, `ctv`, `batch_size`,
`ubatch_size`, `ngl`, `slot_save_path`, `dflash_model`, `spec_type`,
`spec_draft_n_max`) as keyword arguments. Accept `**options` and ignore what you do not
support.

### Requirements for the image

- Python 3.12 is added on top of your image, with `huggingface-hub`, `httpx`,
  `starlette` and the modserve sources (see `_runtime_image`). The image entrypoint is
  cleared, so `serve_cmd` must give the full command.
- The server must bind `0.0.0.0` on the given `port` and be OpenAI-compatible
  (`/v1/chat/completions`, ...). modserve proxies to it and adds auth and routing.
- Model download is done by modserve for GGUF files (`hf_hub_download`); engines that
  take a Hugging Face repo id directly receive it as `model`.

### How the engine reaches the container

The CLI resolves the engine and exports `MODSERVE_ENGINE*` for the Modal build, and
records `engine`, `engine_cmd`, `engine_health` in the session record (only when set).
Inside the container `src/app.py::_runtime_engine()` reads the environment first and
the session record second, so deployed apps keep working without environment variables.

## Known gaps (not engine-agnostic yet)

- GPU choice and VRAM fit (`estimate_vram_from_file_size`, `recommend_gpu`) assume the
  whole GGUF plus KV cache fits in VRAM. Engines that offload to RAM/SSD need their own
  estimator and RAM/disk sizing.
- Model discovery in the TUI lists only Hugging Face GGUF repositories.
- `--cache-type-k/-v` flags still exist on the CLI; engines without KV cache types
  ignore them.

## Testing a new engine

Add cases to `tests/test_engines.py`: `serve_cmd` output, `health_path`, capability
flags, `parse_metrics`, and `get_engine("myengine")`. `image()` can be tested by
monkeypatching `src.engines.modal.Image.from_registry` as the existing tests do.

## Commands per image and per provider

Per image, in `config.json` under `images`, keyed by the exact image reference:

```json
{"images": {"ghcr.io/ggml-org/llama.cpp:server-cuda": {
  "pre_start": ["nvidia-smi"],
  "extra_args": "--parallel 2",
  "drop_flags": ["--kv-unified"],
  "binary": "/app/llama-server"
}}}
```

For a server other than llama.cpp, give the image its whole command; it then runs as the `custom` engine
(`--engine`/`--engine-cmd` still win). Remote providers require `{api_key}` in it:

```json
{"images": {"vllm/vllm-openai:latest": {
  "cmd": "vllm serve {model} --port {port} --max-model-len {ctx_size} --api-key {api_key}",
  "health_path": "/health"
}}}
```

Per provider, in `providers/<name>.json` (next to `config.json`), on the remote machine:

```json
{"pre_start": ["nvidia-smi"],
 "post_start": ["curl -s http://127.0.0.1:$MODSERVE_PORT/v1/models"]}
```

The flow is the same on Modal, Colab, Kaggle, RunPod and Vast.ai:

1. `pre_start` (provider, then image) runs before the server; a failure aborts the start.
2. The server starts and becomes healthy.
3. `post_start` runs in the background; a failure only warns.

Both get `MODSERVE_PROVIDER`, `MODSERVE_MODEL`, `MODSERVE_PORT` and `MODSERVE_API_KEY`, and run with `sh -e`.
Colab and Kaggle use no Docker image, so image settings do not apply there. On RunPod and Vast.ai `post_start`
needs `curl` in the image.
