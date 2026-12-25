# `modserve` TUI

Status: implemented (`modserve ui`). Library: **Textual** (full-screen app, `Screen` stack, workers) on
Rich. Code: `src/tui/app.py` (screens, bindings, effects), `src/tui/state.py` (config + calculations).

Rule (see [AGENTS.md](../AGENTS.md)): shared logic lives in the core (`src/providers/`, `src/sizing.py`,
`src/cli.py`, `src/engines.py`); the TUI only renders it. Machines, fit and value: [MACHINES.md](MACHINES.md).
Images and engines: [ENGINES.md](ENGINES.md).

## 1. Screens

```text
ModserveApp (main list)
 ├─ ConnectScreen  ─ provider rows ─► LoginScreen (i install · l login · o open link · k server key)
 │                 └ Hugging Face row ─► HfTokenScreen
 ├─ SettingsScreen        global + per-provider defaults
 ├─ PickerScreen          model / GPU / timeout editor (Ctrl+P saves a preset)
 ├─ ConfirmScreen         launch confirmation (cost, cache warning)
 ├─ SessionsScreen        live runs, one tab per session (SessionPane)
 └─ HelpScreen
```

### Main list

```text
◆ modserve │ ● modal │ llamacpp │ machine ★ auto ◀ ▶ │ ↗ spent $4.20 this month │ runs: 0 │ ? help
FAVORITES & TRENDING (<=60B · 60d)
MODEL                    GPU            FIT (GB)       VALUE         TTL   CACHE   IMAGE   EST.
★ org/Model-9B-GGUF      < A100 40G ★ > ███░░ 21/34G   ★ best        4h    turbo4  …       $2.19/h ($8.76 max)
  org/Model-4B-GGUF      < T4 16G ★ >   ████░ 11/14G   ★ best        4h    turbo4  …       $0.59/h ($2.36 max)
```

- Favorites (`★` rows) are shown only when the search box is empty; a search shows `SEARCH RESULTS`.
- Every fetch and every "Load more…" asks for at least `MIN_RESULTS` = 30 models.
- `IMAGE` appears only when `docker_image` is `auto`.
- `< … >`: ◀ ▶ walk the provider's machines (first stop = automatic, marked ★).

### Settings (`s`)

| Field | Config key | Note |
|---|---|---|
| Default provider | `provider` | |
| Max model size / models per fetch / max age | `max_params_b`, `trending_page_size`, `trending_max_age_days` | fetch size never below 30 |
| Context size, extra server args | `ctx_size`, `extra_args` | appended to the engine command |
| Docker image (incl. `auto`, custom) | `docker_image` | **engine follows the image**; start command only for custom images |
| Per provider: default GPU / timeout | `providers/<name>.json` | |

Credentials are not in Settings: Hugging Face token and provider logins live in Connect (`c`).

## 2. Configuration resolution

Highest first: Picker edit → preset in `config.json` → `providers/<name>.json` → `src/cli.py` defaults.
Files: `~/.config/modserve/config.json`, `~/.config/modserve/providers/<name>.json`.

## 3. Provider status (`get_provider_status`)

| Provider | CLI found | Authenticated |
|---|---|---|
| Modal | `ProviderInfo.find_cli()` | `~/.modal/token.json`, `~/.modal.toml`, `MODAL_TOKEN_ID` |
| Colab | same | assumed (OAuth on first call) |
| Kaggle | same | `KaggleProvider._has_credentials()` (token / legacy / `kaggle config view`) |

`find_cli()` checks `PATH`, then the running interpreter's bin dir (reuses what is installed);
Connect → `i` installs `ProviderInfo.install_cmd` (`uv pip install --python <this python> <pkg>`).
Login = `ProviderInfo.login_cmd`. A new provider needs no TUI code beyond its `ProviderInfo`.

## 4. Keys

| Key | Action |
|---|---|
| `↑ ↓` / `j k` | move |
| `◀ ▶` | change machine for the whole list (provider's machines) |
| `Enter` | launch the highlighted model (confirm screen) |
| `f` | toggle favorite |
| `m` | picker · `a` runs · `s` settings · `c` connect · `r` re-check · `t` trending |
| `p` / `Shift+Tab` | next provider (resets the machine to automatic) |
| `/` | command bar (`/search`, `/run`, `/provider <name>`, `/connect`, `/size`, `/limit` …) |
| `Ctrl+F` | search box · `Ctrl+Q` quit · `?` help |
| `Ctrl+S` | save (Settings) · `Ctrl+P` save preset (Picker) · `Esc` back |

## 5. Effects (kept minimal)

| Effect | Where | Implementation |
|---|---|---|
| Brand shimmer | top bar, only while fetching or a run is active | `_shimmer` markup, 0.12 s timer |
| Breathing status dot | top bar, ready provider | `_fx` frame counter |
| Spinner | list header while fetching | Rich-style braille frames |
| Fade-in | list after fresh results | `styles.animate("opacity", …)` |
| Star fade | `★` of the automatic machine | `_fade_star` (Rich `blend_rgb`), only the star |

The timer repaints only the top bar, header and (auto mode) the rows; the list is never rebuilt
for animation. The focused row has no animation by design.

## 6. Principles

Keyboard-first, instant start into the list, slash-command palette, one-line header/footer,
actionable inline prompts (missing binary → exact command + `i`), never leave orphan sessions
(`x` stops, quit asks), prefer binaries and SDKs already on the system.
