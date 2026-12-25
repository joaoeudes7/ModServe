# Project Map — `modserve`

Provider-agnostic CLI and OpenCode-inspired TUI for running and deploying Hugging Face GGUF models with **llama.cpp (TurboQuant)** across **Modal** and **Google Colab**.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    User["User (Terminal)"] --> CLI["src/cli.py<br/>modserve"]
    User --> TUI["src/tui/app.py<br/>modserve ui (Textual)"]
    TUI --> State["src/tui/state.py<br/>presets, HF trending, config"]
    TUI -->|"subprocess per tab"| CLI

    CLI --> Registry["src/providers/__init__.py<br/>Provider Protocol & Config"]
    State --> Registry
    State --> HF["Hugging Face Hub API<br/>(GGUF trending <= max_params_b, 60d)"]

    Registry --> Modal["src/providers/modal.py<br/>ModalProvider"]
    Registry --> Colab["src/providers/colab.py<br/>ColabProvider"]

    Modal --> ModalApp["src/app.py + src/engines.py<br/>llama-server + TurboQuant + ContextSift"]
    Colab --> ColabCLI["google-colab-cli (colab)<br/>new / exec --env / stop / url / usage"]
```

### Multi-Tab TUI Session Flow

```mermaid
flowchart TD
    Launch["ModserveApp Launcher<br/>(#topbar · #model-list · #providers · #cmd-input)"]
    Launch -->|"Enter"| Tab["SessionsScreen (TabbedContent)"]
    Launch -->|"s"| Settings["SettingsScreen<br/>(global + modal + colab configs)"]
    Launch -->|"m"| Picker["PickerScreen<br/>(repo, gguf, gpu, timeout, kv cache)"]
    Launch -->|"/ps, /usage"| CmdOut["CommandOutputScreen"]
    Tab -->|"Tab 1"| Pane1["SessionPane (modal:model)"]
    Tab -->|"Tab 2"| Pane2["SessionPane (colab:model)"]
    Tab -->|"Esc"| Launch
    Tab -->|"x"| StopOne["Stop active tab"]
    Launch -->|"Ctrl+Q"| StopAll["Stop all tabs & exit"]
```

---

## 2. Repository Structure

| Path | Role |
|---|---|
| [pyproject.toml](pyproject.toml) | Package metadata, `modserve` script, optional `[dev]` (`pytest`) and `[tui]` (`textual>=0.70`) extras |
| [install.sh](install.sh) | Installs editable package into `.venv`; `--build-from-local` builds `llama-server` via `scripts/build-llama-server.sh` |
| [app.py](app.py) | Backward-compatible entrypoint re-exporting `src.app` |
| [src/cli.py](src/cli.py) | CLI parser, model/VRAM estimation, Modal live dashboard, provider dispatch (`run`, `deploy`, `ps`, `cancel`, `open`, `extend`, `usage`, `auth`, `providers`, `use`, `ui`) |
| [src/app.py](src/app.py) | Modal container app (`llama-server` subprocess, `KVSlotStore` on `kv-cache` Volume, `ContextSift` proxy, expiry heartbeat) |
| [src/engines.py](src/engines.py) | `LlamaCppEngine` image (`vito974/llama-cpp-turboquant:server-cuda12`) and `serve_cmd()` builder |
| [src/providers/\_\_init\_\_.py](src/providers/__init__.py) | `Provider` Protocol, `ProviderInfo`, `PROVIDERS` registry, global & per-provider JSON config helpers |
| [src/providers/modal.py](src/providers/modal.py) | `ModalProvider` metadata, `MODAL_GPU_TIERS`, auth check, usage dashboard link |
| [src/providers/colab.py](src/providers/colab.py) | `ColabProvider` backed by `google-colab-cli`, script generator (`hf-xet`, `127.0.0.1` bind, `cloudflared` drain, `--env` secrets, `SIGTERM`/`SIGHUP` cleanup) |
| [src/tui/\_\_init\_\_.py](src/tui/__init__.py) | Lazy `textual` import and `launch_tui()` |
| [src/tui/state.py](src/tui/state.py) | Pure TUI state (zero `textual` dep): provider status, favorites CRUD, HF trending (`<= max_params_b`, 60d), `build_run_argv`, `redact_argv`, `parse_slash_command` |
| [src/tui/app.py](src/tui/app.py) | Textual TUI (`ModserveApp`, `SettingsScreen`, `PickerScreen`, `SessionsScreen`, `SessionPane`, `CommandOutputScreen`) |
| [docs/TUI_SDD.md](docs/TUI_SDD.md) | Software Design Document & ASCII wireframes (OpenCode CLI reference) |
| [tests/](tests/) | Unit tests (`test_cli_parsing.py`, `test_cli_auth_estimate.py`, `test_engines.py`, `test_kv_slots.py`, `test_sift.py`, `test_providers.py`, `test_tui_state.py`) + skipped `@pytest.mark.e2e` |

---

## 3. Providers Comparison

| Aspect | Modal (`modal`) | Google Colab (`colab`) |
|---|---|---|
| Focus | Serverless APIs, jobs & deploy (scale-to-zero, Volumes) | Interactive notebooks & rapid experimentation (`google-colab-cli`) |
| Free tier / credits | Starter ($0/mo) with $30/mo free credits | Free ($0/mo), dynamic quota (usually T4) |
| Paid plans | Pay-per-second (GPU + CPU + RAM only while running) | PAYG ($9.99/100 CUs, $49.99/500 CUs); Pro ($9.99/mo, 100 CUs); Pro+ ($49.99/mo, 600 CUs) |
| Idle behavior | Auto scale-to-zero (no charge when idle) | Disconnects on inactivity (up to 12h Free; background up to 24h Pro+) |
| GPUs | `T4` ($0.59/h), `L4` ($0.80/h), `A10G` ($0.99/h), `A100` ($2.19/h), `A100-80GB` ($2.69/h), `H100` ($3.95/h) | `T4` (~1.6 CU/h), `L4` (~4.0 CU/h), `G4` (~4.0 CU/h), `A100` (~10.0 CU/h), `H100` (~13.0 CU/h) |
| Credit expiry | Free credits renew monthly | Purchased/monthly CUs expire in 90 days |
| `deploy` / `extend` / Volumes | Yes | No |
| Config file | `~/.config/modserve/providers/modal.json` | `~/.config/modserve/providers/colab.json` |

---

## 4. Configuration & Environment Variables

| Item | Location / Name | Purpose |
|---|---|---|
| Global config | `~/.config/modserve/config.json` | `provider`, `hf_token`, `max_params_b` (default `60`), `presets[]` (favorites) |
| Per-provider config | `~/.config/modserve/providers/<name>.json` | `api_key`, `default_gpu`, `default_timeout` |
| Config overrides | `MODSERVE_CONFIG_PATH`, `MODSERVE_CONFIG_DIR` | Redirect config file or directory (used heavily in tests) |
| Provider selection | `--provider` → `MODSERVE_PROVIDER` → `config.json` | Strict resolution order; errors if unset |
| HF auth | `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `config.json` | Gated model downloads & HF API |
| Modal runtime env | `MODSERVE_*` (legacy typo `MODERVE_SUFFIX` still read by `src/app.py`) | Passed from `src/cli.py` to `src/app.py` |
| Persisted Modal state | `llm`, `llm-sessions`, `hf-cache`, `kv-cache` | **Do not rename** — tied to URLs, active sessions, and cached Volumes |

---

## 5. CLI Commands & TUI Shortcuts

### CLI Subcommands

| Command | Providers | Description |
|---|---|---|
| `modserve providers` | all | Compare providers & show config paths |
| `modserve use <provider>` | all | Persist default provider |
| `modserve usage` | all | Show quota / compute-unit usage |
| `modserve ui` | all | Launch Textual TUI (requires `[tui]`) |
| `modserve auth` | all | Authenticate selected provider |
| `modserve run` | all | Start inference session (live dashboard on Modal, `colab exec` on Colab) |
| `modserve deploy` | `modal` | Deploy persistent web endpoint |
| `modserve ps` | all | List active sessions |
| `modserve cancel` | all | Cancel/stop a session |
| `modserve open` | all | Open session URL in browser |
| `modserve extend` | `modal` | Extend running session (`-t`, default `30m`) |

### TUI Keybindings & Slash Commands

| Key / Command | Scope | Action |
|---|---|---|
| `j` / `k` or `↑` / `↓` | Launcher | Move between favorites, trending models, and `Load more...` |
| `Enter` | Launcher / Picker | Launch model in a new tab (or load more rows) |
| `f` | Launcher | Toggle favorite (`★`) |
| `Shift+Tab` / `p` | Launcher | Switch active provider (`Shift+Tab` navigates fields inside sub-screens) |
| `a` | Launcher | Jump to active run tabs (`SessionsScreen`) |
| `m` | Launcher | Open `PickerScreen` |
| `s` | Launcher | Open `SettingsScreen` (tokens, API keys, `max_params_b`) |
| `t` | Launcher | Refresh trending HF GGUF models |
| `c` / `r` | Launcher | Connect missing provider / re-check status |
| `/` | Launcher | Focus command bar (with `SuggestFromList` autocomplete) |
| `Esc` | Command bar / Sub-screen | Return to model list / Launcher (keeps run tabs alive) |
| `x` | `SessionsScreen` | Stop and close active run tab |
| `Ctrl+S` / `Ctrl+P` | Settings / Picker | Save settings / Save as favorite |
| `Ctrl+Q` | Global | Stop all active runs and quit |
| `/search <q>` | Command bar | Search HF GGUF models (within saved `max_params_b` and 60d) |
| `/ps`, `/usage`, `/settings`, `/trending`, `/run`, `/provider <name>`, `/connect`, `/quit` | Command bar | Direct command dispatch |

---

## 6. Verification & Known Gaps

- **Tests**: `.venv/bin/pytest tests/ -q` → `171 passed, 4 deselected` (includes headless Textual mount & `Shift+Tab` navigation test).
- **Known gaps for future work**:
  - Rename migration (`modserve` → `llmsrv` or `ggctl`) with dual CLI shim and `MODERVE_SUFFIX` typo fallback.
  - Colab `llama-server` provisioning (prefers system binary per project decision; currently raises if missing on fresh VM).
  - Full decoupling of remaining Modal helpers (`GPU_TIERS`, `build_modal_*`, `ps`/`cancel`/`open`) from `src/cli.py` into `src/providers/modal.py`.
