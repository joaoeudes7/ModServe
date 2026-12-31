# MAP

Where things live. Keep it short: paths and responsibilities, no line numbers or counts.
Update it when a module is added, removed or changes role.

## Layers

```text
CLI (src/cli.py) ─┐
                  ├─► core (providers/, engines, sizing, gguf_*, compat, preflight, agents)
TUI (src/tui/) ───┘
Runtime: Modal = src/app.py (entrypoint app.py) · Colab/Kaggle = providers/{colab,kaggle}.py · RunPod = providers/runpod.py (Pods API, proxy, watchdog) · Vast.ai = providers/vast.py (offers API, cloudflared tunnel, watchdog)
```

Shared rules belong in the core; the TUI reuses them (see AGENTS.md).

## Where to look

| Looking for | File (main names) |
|---|---|
| Commands, argument parsing, GPU choice, dashboard | `src/cli.py` (`SessionConfig`, `resolve_model_selection`, `recommend_gpu`, `session_deadline`) |
| Docker image presets, auto-select, KV types | `src/providers/__init__.py` (`IMAGE_PRESETS`, `resolve_docker_image`) |
| Machines, provider registry, config files | `src/providers/__init__.py` (`MachineSpec`, `Provider`, `load_config`) |
| "A newer CLI exists" check | `src/providers/updates.py` (`check_cli_updates`) |
| Modal / Colab / Kaggle / RunPod / Vast.ai | `src/providers/modal.py`, `colab.py`, `kaggle.py`, `runpod.py`, `vast.py` |
| RunPod Pods (API v2, catalog/prices, health wait, proxy URL, cleanup) | `src/providers/runpod.py` (`RunPodProvider`, `build_pod_request`, `proxy_url`, `_wait_for_health`) |
| Vast.ai instances (offers search/selection, cost estimate, cloudflared tunnel, cleanup) | `src/providers/vast.py` (`VastProvider`, `select_offers`, `estimate_offer_cost`, `build_onstart`) |
| Code injected into Colab/Kaggle VMs | `src/providers/remote_common.py` (tunnel, server), `binary_cache.py` (llama-server build/reuse) |
| Modal container, proxy, KV slot persistence | `src/app.py` (`KVSlotStore`) |
| Engine command lines (llama.cpp, custom) | `src/engines.py` |
| User commands per image and per provider (`pre_start`, `cmd`, `post_start`) | `src/providers/hooks.py` |
| VRAM and KV cache estimates | `src/sizing.py` |
| GGUF repo files, shards, DFlash drafters | `src/gguf_files.py` |
| GGUF header (model dimensions) | `src/gguf_meta.py` |
| Model architecture ↔ image compatibility | `src/compat.py` |
| Checks before anything is allocated, Colab balance | `src/preflight.py` |
| Colab/Kaggle/RunPod/Vast.ai session records (0600, holds endpoint keys) | `src/local_sessions.py` |
| Coding agent launch, tmux status line | `src/agents.py` |
| TUI screens and key bindings | `src/tui/app.py` (`ModserveApp`, `*Screen`) |
| TUI settings, presets, fit and value | `src/tui/state.py` |

## Flows

- **run/deploy:** `cli.py` resolves model, GPU, image and KV type → `preflight` → provider → Modal (`app.py`), notebook script, RunPod Pod (`runpod.py`) or Vast.ai instance (`vast.py`).
- **TUI launch:** `tui/app.py` → `tui/state.py` builds argv → runs the CLI as a subprocess.
- **llama-server on Colab/Kaggle:** installed binary → official release (upstream fork) → own cache → compile (`binary_cache.py`).

## Other

- `tests/`: one `test_<module>.py` per area; `test_end_to_end.py` is billable and excluded by default (`-m 'not e2e'`).
- `src/tui/splash.py`: opening animation (braille physics), shown by `modserve ui`.
- `scripts/`: local llama-server build, runtime/Dory images, `measure_vram.py` (billed only with `--run`), `build-logo.py` (writes `assets/`).
- `assets/`: logo (`logo.svg`, 512 px PNG) and the small-size `favicon.svg`.
- `docs/ENGINES.md` (engines and images), `docs/MACHINES.md` (machines, fit, value).
