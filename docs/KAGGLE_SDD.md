# Software Design Document — Kaggle Provider (`kaggle`)

Status: Draft
Scope: Add **Google Kaggle** (`kaggle`) as a third compute provider in `modserve` using the official `kaggle` CLI (`kaggle kernels push`).
References: [MAP.md](../MAP.md), [src/providers/\_\_init\_\_.py](../src/providers/__init__.py), [src/providers/colab.py](../src/providers/colab.py), [docs/TUI_SDD.md](TUI_SDD.md).

---

## 1. Goals & Non-Goals

### Goals
- **Predictable free GPU quota**: offer Kaggle's ~30 GPU hours/week (`T4 x2` — 16 GB × 2) with clear weekly limits alongside Colab and Modal.
- **Zero-lock-in integration**: plug into the existing `PROVIDERS` registry (`src/providers/__init__.py`) so CLI flags, `modserve providers`, `modserve use kaggle`, and the TUI (`Shift+Tab`, `SettingsScreen`) pick it up automatically.
- **Explicit hardware targeting**: always set `"machine_shape": "NvidiaTeslaT4"` (and pass `--accelerator NvidiaTeslaT4`) so Kaggle does not fall back to legacy P100 GPUs.
- **Isolated per-provider config**: store Kaggle defaults in `~/.config/modserve/providers/kaggle.json`.

### Non-Goals
- No `deploy` (no serverless scale-to-zero endpoints) or `extend` (sessions are capped at 12h max by Kaggle).
- No persistent Volumes (`supports_persistent_volumes = False`).
- No interactive TTY/SSH shell inside Kaggle kernels (Kaggle runs pushed kernels asynchronously).
- No blind precompiled binary downloads (aligns with the project's system-binary preference).

---

## 2. Provider Metadata (`KAGGLE_INFO`)

```python
KAGGLE_GPU_TIERS = {
    "CPU": {"vram": 30, "cu_per_hour": 0.0, "rank": 0},
    "T4":  {"vram": 16, "cu_per_hour": 0.0, "rank": 1},  # NvidiaTeslaT4 (T4 x2)
}
```

| Field | Value |
|---|---|
| `name` | `"kaggle"` |
| `display_name` | `"Kaggle"` |
| `focus` | Async GPU notebooks/scripts via `kaggle kernels push` (up to 12h) |
| `free_tier` | Free (~30 GPU h/week, phone verification required) |
| `paid_plans` | Free-quota only (no PAYG GPU billing) |
| `idle_behavior` | Max 12h runtime per kernel push; ends when script exits |
| `gpus` | `T4 x2` (16 GB × 2, `NvidiaTeslaT4`), TPU v5e-8 |
| `credit_expiry` | Weekly quota resets every 7 days |
| `supports_deploy` | `False` |
| `supports_extend` | `False` |
| `supports_persistent_volumes` | `False` |
| `cost_unit` | `"free"` (or `"cu"` with rate `0.0`) |

---

## 3. Architecture & Execution Flow

```mermaid
flowchart LR
    User["modserve run --provider kaggle<br/>(or TUI Enter)"] --> Provider["src/providers/kaggle.py<br/>KaggleProvider"]
    Provider --> TempDir["Temp staging dir<br/>kernel-metadata.json + server.py"]
    TempDir --> Push["kaggle kernels push -p <dir><br/>--accelerator NvidiaTeslaT4"]
    Push --> Poll["kaggle kernels status <id><br/>& kaggle kernels output <id>"]
    Poll --> User
```

### 3.0 Execution Model: Python Script vs Custom Docker
Kaggle **does not** support arbitrary custom Docker images on hosted GPUs (unlike Modal or RunPod). All kernels execute inside Kaggle's managed container (`gcr.io/kaggle-gpu-images/python`). Kaggle's open-source `Kaggle/docker-python` images are for local debugging only.

Therefore, `modserve` pushes a **Python script** (`"kernel_type": "script"`, `server.py`) instead of an `.ipynb` notebook — simpler to template, lint, and unit-test, with identical GPU runtime behavior. For custom Docker images (`vito974/llama-cpp-turboquant:server-cuda12`), use **Modal**, **RunPod**, or **Vast.ai**.

### 3.1 `kernel-metadata.json` Generation
```json
{
  "id": "<username>/modserve-<session>",
  "title": "modserve-<session>",
  "code_file": "server.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```
- `is_private: true` prevents exposing kernel code/logs publicly.
- `enable_internet: true` is required to download GGUF models from Hugging Face and start the tunnel.
- `machine_shape: "NvidiaTeslaT4"` avoids the P100 fallback trap.

### 3.2 Generated `server.py` Runtime
Reuses the same hardened pattern as `src/providers/colab.py`:
1. Installs `huggingface-hub` and `hf-xet` with `HF_XET_*` acceleration flags.
2. Locates `llama-server` on the VM (`PATH` or `/usr/local/bin/llama-server`); fails clearly if absent.
3. Downloads the GGUF model (or passes `-hf <repo>`).
4. Starts `llama-server` bound to **`127.0.0.1`** with `--ctx-size`, `--cache-type-k`, `--cache-type-v`, `--batch-size`, `--ubatch-size`, and optional `--api-key`.
5. Polls `/health` while checking `server.poll()` so early crashes abort immediately.
6. Starts `cloudflared` quick tunnel with a daemon stdout drain thread (prevents 64 KB pipe deadlock) and prints:
   - `[kaggle] Public URL: https://<id>.trycloudflare.com`
   - `[kaggle] OpenAI API: https://<id>.trycloudflare.com/v1/chat/completions`
7. Keeps running until `timeout_secs` expires or `server.poll() is not None`, then cleanly terminates both processes.

### 3.3 Authentication & Config
- **Kaggle CLI credentials**: `~/.kaggle/kaggle.json` (`username` + `key`) or env vars `KAGGLE_USERNAME` / `KAGGLE_KEY`.
- **Per-provider config**: `~/.config/modserve/providers/kaggle.json`:
  ```json
  {
    "username": "",
    "api_key": "",
    "default_gpu": "T4",
    "default_timeout": "4h"
  }
  ```
- **Phone verification note**: `ensure_auth()` / `auth()` reminds the user that Kaggle requires a verified phone number for GPU + Internet kernels.

---

## 4. CLI & TUI Integration

| Surface | Change |
|---|---|
| `src/providers/__init__.py` | Register `"kaggle": KaggleProvider()` in `PROVIDERS` |
| `src/cli.py` | Automatically gains `--provider kaggle`, `modserve use kaggle`, `modserve providers` column; add `kaggle` branch in `cmd_run` (or delegate to `provider.run`) |
| `src/tui/state.py` | Extend `_install_hint("kaggle")` -> `"pip install kaggle"` and `get_provider_status("kaggle")` checking `shutil.which("kaggle")` + `~/.kaggle/kaggle.json` / `KAGGLE_USERNAME` |
| `src/tui/app.py` | Add `KAGGLE` section in `SettingsScreen` (`username`, `api_key`, `default_gpu`, `default_timeout`); `Shift+Tab` and `#providers` strip pick it up automatically |

### Subcommand Mapping

| CLI Command | Kaggle CLI Equivalent |
|---|---|
| `auth` | Checks `kaggle config view` + guides `~/.kaggle/kaggle.json` setup |
| `run` | Stages `kernel-metadata.json` + `server.py`, runs `kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4`, polls `kaggle kernels status` |
| `ps` | `kaggle kernels list --mine` |
| `open` | Opens `https://www.kaggle.com/code/<username>/modserve-<sid>` in browser |
| `usage` | Prints link to `https://www.kaggle.com/settings` (30h/week GPU quota meter) |
| `cancel` / `deploy` / `extend` | Prints clear unsupported message (Kaggle CLI has no remote stop/deploy/extend API) |

---

## 5. Error Handling & Edge Cases

- **Missing `kaggle` CLI**: prints `pip install kaggle` (and TUI shows `○ kaggle  install: pip install kaggle`).
- **Missing username**: required for `kernel-metadata.json["id"]`; read from `providers/kaggle.json`, `KAGGLE_USERNAME`, or `~/.kaggle/kaggle.json`.
- **Stuck in `Queued` / instant failure**: surface hint to verify phone number in Kaggle account settings and confirm weekly GPU quota isn't exhausted.
- **Secret safety**: never write `hf_token` or `api_key` into a public kernel; always enforce `"is_private": true` and redact secrets in logs.

---

## 6. Tightened Implementation Details

- **Secrets injection**: `kaggle kernels push` has no `--env` flag. Because `is_private: true` is always enforced, `server.py` prefers `kaggle_secrets.UserSecretsClient` when available (reading `HF_TOKEN` / `MODSERVE_API_KEY`) and falls back to env vars. Never log secrets in plaintext; redact `--api-key`.
- **Async URL retrieval**: `kaggle kernels push` returns immediately. `run()` polls `kaggle kernels status <id>` until `running`/`complete`/`error` and prints the Kaggle kernel URL (`https://www.kaggle.com/code/<username>/modserve-<sid>`) where logs and the `trycloudflare.com` URL appear (or fetches via `kaggle kernels output <id>` once complete).
- **`llama-server` on Kaggle VMs**: fresh Kaggle containers lack `llama-server`. Align with the system-binary rule: locate `llama-server` in `PATH` or `/usr/local/bin/llama-server` and fail clearly with instructions to attach a Kaggle Dataset containing `llama-server` or build it inside the VM.
- **Per-provider CLI lookup in TUI**: replace the binary `if/else` (`"modal" if ... else "colab"`) in `src/tui/state.py` with a dict lookup so adding future providers is trivial.

---

## 7. Parallel Implementation Plan (2 Agents)

| Agent | Scope (Non-overlapping files) | Deliverables |
|---|---|---|
| **Agent A — Kaggle Provider & CLI** | `src/providers/kaggle.py` (new), `src/providers/__init__.py`, `src/cli.py`, `tests/test_kaggle.py` (new) | `KAGGLE_GPU_TIERS`, `KAGGLE_INFO`, `KaggleProvider`, registry entry, CLI dispatch & epilog, unit tests |
| **Agent B — TUI Integration** | `src/tui/state.py`, `src/tui/app.py` | `_install_hint`, `get_provider_status` dict lookup + `~/.kaggle/kaggle.json`/`KAGGLE_USERNAME` check, `fetch_provider_balance`, `SettingsScreen` `KAGGLE` section & save, auth command map, `/provider kaggle` autocomplete |

Coordinator merges/verifies with `.venv/bin/pytest tests/ -q`.

---

## 8. Test Plan & Acceptance Criteria

### Unit Tests (`tests/test_providers.py` / `tests/test_kaggle.py`)
- `build_metadata()` emits `is_private: true`, `enable_gpu: true`, `enable_internet: true`, `machine_shape: "NvidiaTeslaT4"` for GPU (and `enable_gpu: false` for CPU).
- `build_push_cmd()` includes `--accelerator NvidiaTeslaT4` when GPU is requested.
- `generate_server_script()` compiles cleanly via `compile(...)`, binds `127.0.0.1`, includes `hf-xet`, and drains `cloudflared` stdout.
- `normalize_gpu()` accepts `""`, `"CPU"`, `"T4"` and rejects unsupported GPUs (`"H100"`).
- `deploy()`, `extend()`, `cancel()` print clear unsupported messages.
- `get_provider_status("kaggle")` reports `SETUP` when CLI or `~/.kaggle/kaggle.json` is missing and `OK` when both exist.

### Acceptance Criteria
- `modserve providers` renders a 3-column table (`Modal`, `Google Colab`, `Kaggle`).
- `modserve use kaggle` persists `"provider": "kaggle"` in `~/.config/modserve/config.json`.
- TUI `Shift+Tab` cycles `modal` → `colab` → `kaggle` → `modal`, and `SettingsScreen` saves `~/.config/modserve/providers/kaggle.json`.
- Full test suite passes with zero live Kaggle network calls.
