# Software Design Document — `modserve ui` (TUI)

Status: Draft
Scope: Separate, fast, keyboard-first terminal UI for `modserve` (Modal & Google Colab).
References: [PRODUCT.md](../PRODUCT.md), [src/providers/__init__.py](../src/providers/__init__.py), [src/providers/modal.py](../src/providers/modal.py), [src/providers/colab.py](../src/providers/colab.py), [src/cli.py](../src/cli.py).

---

## 1. Goals & Non-Goals

### Goals
- **One-keystroke launch**: Open `modserve ui`, press `Enter`, and run the pre-selected preset with zero prompts.
- **Provider-agnostic control**: Switch between `modal` and `colab` and see live auth status, GPU tiers, and cost/CU estimates before launching.
- **Unified config management**: Edit HF token, per-provider API keys/auth, default provider, and saved presets directly in `~/.config/modserve/`.
- **Tool disappears**: Dense, plain, high-contrast terminal UI that works on light and dark backgrounds. Every character serves a purpose.

### Non-Goals
- No spinners, gradients, animations, or decorative ASCII banners outside the existing CLI auth flow.
- No replacement of `modserve run` / `deploy` / `ps` / `cancel` — the TUI is a separate entrypoint that reuses `src/providers/` and `src/cli.py`.
- No embedded chat client or prompt playground (users get a URL and `curl` snippet).
- No background daemon; closing the TUI leaves the user in full control of whether to stop or detach the session.

---

## 2. Architecture & Library Choice

### Library Choice: `textual` over `rich`
| Criterion | `rich` | `textual` |
|---|---|---|
| Rendering | Good for static tables & live dashboards | Full-screen reactive app loop built on `rich` |
| Input handling | Manual (`termios` / `readchar`) | First-class keybindings, focus, modals, inputs |
| Screen navigation | DIY state machine | Native `Screen` stack (`push_screen` / `pop_screen`) |
| Maintainability | Grows fragile with forms/pickers | Clean widgets, CSS layout, async workers |

**Decision:** Use **`textual`** (optional dependency group `tui`, e.g. `pip install "modserve[tui]"` so the core CLI stays lightweight). Use plain, border-light Textual styles (no gradients, no flashy colors) to stay aligned with `PRODUCT.md`.

### Module Layout & Reuse
```text
src/
  tui/
    __init__.py          # Entrypoint: launch_tui()
    app.py               # ModserveApp (Screen stack, global bindings)
    state.py             # Config & preset loader/saver (wraps src/providers/)
    screens/
      launcher.py        # Main Launcher
      settings.py        # Settings / Providers Config
      picker.py          # Run / Model Picker
      session.py         # Live Session View
    widgets/
      status_bar.py      # Provider badge + auth + keybind footer
```
- CLI hook: `modserve ui` (lazy-imports `src.tui.launch_tui()` and prints install hint if `textual` is missing).
- Config files (reusing `src/providers/__init__.py` helpers):
  - Global: `~/.config/modserve/config.json` (`provider`, `hf_token`, `default_preset`, `presets[]`)
  - Per-provider: `~/.config/modserve/providers/<provider>.json` (`api_key`, `default_gpu`, `default_timeout`, `notes`/auth hints)
- Execution: Run/deploy/stop calls run inside Textual `@work(thread=True)` workers so the UI never freezes.

---

## 3. Configuration Flow & Pre-selected Defaults

Resolution order (highest priority first):
1. Explicit edit inside the Run / Model Picker (ephemeral or saved as preset).
2. Active preset in `~/.config/modserve/config.json`.
3. Per-provider defaults in `~/.config/modserve/providers/<provider>.json`.
4. Built-in CLI defaults from `src/cli.py`:
   - `provider`: `resolve_provider_name()` fallback (or first authenticated provider)
   - `model_id`: `Qwen/Qwen2.5-1.5B-Instruct`
   - `gpu_tier`: `T4` (16 GB VRAM — `$0.59/h` Modal, `1.6 CU/h` Colab)
   - `timeout`: `4h` (`14400s`)
   - `ctx_size`: `220000`
   - `ctk` / `ctv`: `turbo4` / `turbo4`
   - `batch_size` / `ubatch_size`: `8192` / `2048`
   - `hf_token`: `HF_TOKEN` env var or `config.json`

**Fast path:** If the user already has a default provider and valid auth, the Main Launcher opens with the last/default preset focused. Pressing `Enter` launches immediately with no intermediate modal.

**Auth status badges:**
- Modal: checks `modal` CLI in `PATH` and `~/.modal/token.json`, `~/.modal.toml`, or `MODAL_TOKEN_ID`.
- Colab: checks `colab` CLI in `PATH` (OAuth2 / ADC managed by `google-colab-cli`).

---

## 4. ASCII Wireframes

### 4.1 Main Launcher
```text
+------------------------------------------------------------------------------+
| modserve ui                        [modal: OK] [colab: OK]    active: modal  |
+------------------------------------------------------------------------------+
| PRESET (Enter to launch)                                                     |
| > Qwen/Qwen2.5-1.5B-Instruct  | T4 (16G) | 4h | turbo4 | $0.59/h ($2.36 max) |
|   meta-llama/Llama-3.1-8B     | L4 (24G) | 4h | turbo4 | $0.80/h ($3.20 max) |
|                                                                              |
| QUICK ACTIONS                                                                |
|   [Enter] Launch selected preset     [m] Pick / edit model & GPU             |
|   [p]     Switch provider (m/c)      [s] Settings & API keys                 |
|   [a]     Active sessions (ps)       [u] Usage / billing link                |
|                                                                              |
| Config: ~/.config/modserve/config.json                                       |
+------------------------------------------------------------------------------+
| j/k Move  Enter Launch  p Provider  m Model  s Settings  q Quit              |
+------------------------------------------------------------------------------+
```

### 4.2 Settings / Providers Config
```text
+------------------------------------------------------------------------------+
| SETTINGS & PROVIDERS                                           [Esc] Back    |
+------------------------------------------------------------------------------+
| GLOBAL (~/.config/modserve/config.json)                                      |
|   Default provider : [modal v]   (modal | colab)                             |
|   HF token         : [hf_************************]  (env: unset)             |
|                                                                              |
| MODAL (~/.config/modserve/providers/modal.json)       auth: OK (~/.modal)    |
|   API key (server) : [************************]                              |
|   Default GPU      : [T4 v]      Default timeout : [4h    ]                  |
|                                                                              |
| COLAB (~/.config/modserve/providers/colab.json)       auth: OK (colab cli)   |
|   API key (server) : [************************]                              |
|   Default GPU      : [T4 v]      Default timeout : [4h    ]                  |
|                                                                              |
| [Ctrl+S] Save   [a] Run provider auth   [Tab] Next field                     |
+------------------------------------------------------------------------------+
| Tab Next  Space/Enter Edit  Ctrl+S Save  Esc Back  q Quit                    |
+------------------------------------------------------------------------------+
```

### 4.3 Run / Model Picker
```text
+------------------------------------------------------------------------------+
| RUN / MODEL PICKER                                 provider: modal  [Esc]    |
+------------------------------------------------------------------------------+
| Model repo    : [Qwen/Qwen2.5-1.5B-Instruct               ]                  |
| GGUF filename : [(auto / optional)                        ]                  |
| GPU tier      : [T4 v]   (CPU | T4 | L4 | A10G | A100 | A100-80GB | H100)    |
| Timeout       : [4h    ] (e.g. 30m, 2h, 4h, 1d)                              |
| Context size  : [220k  ]                                                     |
| KV cache K/V  : [turbo4 v] / [turbo4 v]  (f16 | q8_0 | turbo4 | turbo3 | t2) |
| Speculative   : [ngram-mod v]  draft_n_max: [7]                              |
|                                                                              |
| ESTIMATE                                                                     |
|   Rate: $0.59/h (USD)   Max (4h): $2.36   Deploy: yes   Extend: yes          |
|   (On colab: "Rate: 1.6 CU/h   Max (4h): 6.4 CU   Deploy: no   Extend: no")  |
|                                                                              |
| [Enter] Launch   [Ctrl+P] Save as preset   [p] Switch provider               |
+------------------------------------------------------------------------------+
| Tab Next  p Provider  Ctrl+P Save preset  Enter Launch  Esc Back             |
+------------------------------------------------------------------------------+
```

### 4.4 Live Session View
```text
+------------------------------------------------------------------------------+
| SESSION: current          provider: modal   gpu: T4   status: READY          |
+------------------------------------------------------------------------------+
| Model   : Qwen/Qwen2.5-1.5B-Instruct (turbo4, ctx 220k)                      |
| Elapsed : 00:14:22 / 04:00:00   Remaining: 03:45:38   Cost so far: $0.14     |
| URL     : https://example--modserve.modal.run                                |
|                                                                              |
| CURL SNIPPET ([c] copy)                                                      |
|   curl https://example--modserve.modal.run/v1/chat/completions \             |
|     -H "Content-Type: application/json" \                                    |
|     -d '{"model":"current","messages":[{"role":"user","content":"hi"}]}'     |
|                                                                              |
| LOGS (tail)                                                                  |
|   [00:13:58] llama-server ready on port 8080                                 |
|   [00:14:02] GET /health -> 200 OK                                           |
+------------------------------------------------------------------------------+
| c Copy curl  e +30m Extend  o Open UI  x Stop  d Detach  q Quit              |
+------------------------------------------------------------------------------+
```
*Note:* When `provider == colab`, `e Extend` is disabled/hidden because `COLAB_INFO.supports_extend` is `False`.

### 4.5 Unconfigured Provider Entry Points (e.g. only `modal` connected)
When a user has only `modal` authenticated and `colab` is missing CLI/credentials (or vice versa), the TUI must keep the fast path unobstructed while surfacing one-keystroke entry points to connect the missing provider:

1. **Main Launcher status badge & inline action**: `[colab: SETUP]` badge is clickable/focusable and paired with a compact row `[c] Connect colab` (only shown when at least one provider is not ready).
2. **Provider Switcher (`p`)**: switching to an unconfigured provider does not fail silently or crash — it opens the **Provider Setup** drawer/screen directly for that provider.
3. **Settings (`s`)**: each provider block has a dedicated `[a] Connect / Auth` action showing the exact status (`CLI missing`, `Auth missing`, or `OK`) and install/login command.

```text
+------------------------------------------------------------------------------+
| modserve ui                      [modal: OK] [colab: SETUP]   active: modal  |
+------------------------------------------------------------------------------+
| PRESET (Enter to launch on modal)                                            |
| > Qwen/Qwen2.5-1.5B-Instruct  | T4 (16G) | 4h | turbo4 | $0.59/h ($2.36 max) |
|                                                                              |
| PROVIDERS                                                                    |
|   [OK]    modal  — authenticated (~/.modal)                 [Enter] Use      |
|   [SETUP] colab  — google-colab-cli / auth needed           [c] Connect      |
|                                                                              |
| QUICK ACTIONS                                                                |
|   [Enter] Launch selected preset     [m] Pick / edit model & GPU             |
|   [p]     Switch provider            [s] Settings & API keys                 |
+------------------------------------------------------------------------------+
| Enter Launch  c Connect colab  p Provider  s Settings  q Quit                |
+------------------------------------------------------------------------------+
```

**Behavior on `[c] Connect colab` (or switching to an unconfigured provider via `p`):**
- **System binary preference (no blind precompiled downloads):** The TUI always prefers binaries already installed on the system (`llama-server`, `modal`, `colab`, `cloudflared`). Precompiled binaries can break across OS/CPU/CUDA versions.
- If a required binary is missing (`shutil.which(...) is None`): the TUI prompts the user to install it, showing the platform-appropriate install command (e.g. `uv tool install google-colab-cli`, `pip install modal`, or building `llama-server` via `./install.sh --build-from-local`) and offering `[r] Re-check`.
- If the CLI is installed but unauthenticated: runs `provider.auth()` inside a suspended terminal or guided modal, then updates the badge to `[colab: OK]` and writes defaults to `~/.config/modserve/providers/colab.json`.
- If zero providers are configured on first run: opens **Settings & Providers** directly instead of the Launcher.

---

## 5. Keybindings & Fast-Path UX

| Key | Scope | Action |
|---|---|---|
| `j` / `k` or `↑` / `↓` | Global / Lists | Move selection |
| `Tab` / `Shift+Tab` | Forms | Next / previous input |
| `Enter` | Launcher / Picker | Launch immediately with current config |
| `p` | Launcher / Picker | Toggle default provider (`modal` ↔ `colab`) |
| `m` | Launcher | Open Run / Model Picker |
| `s` | Launcher | Open Settings / Providers Config |
| `c` | Session | Copy `curl` snippet to clipboard |
| `e` | Session (Modal) | Extend timeout by `+30m` (`EXTEND_SHORTCUT_SECONDS`) |
| `o` | Session | Open provider UI (`provider.open(sid)`) |
| `x` | Session | Stop / cancel active session (with single confirm) |
| `Ctrl+S` | Settings | Save global + per-provider JSON configs |
| `Ctrl+P` | Picker | Save current form as a preset in `config.json` |
| `Esc` | Sub-screens | Return to Main Launcher |
| `q` | Global | Quit TUI (prompts stop/detach if session is active) |

---

## 6. AI-Agent CLI UX Principles

Reference: **OpenCode CLI** (`opencode`) — clean, fast, keyboard-first, minimal chrome, muted borders with subtle accent focus, full-height workspace, and docked bottom command bar:

- **Instant startup & zero wizard friction**: opens straight into the Launcher with the last/default preset ready — no mandatory onboarding screens unless zero providers are configured.
- **Persistent compact header + footer**: one-line status bar (active provider, auth badges, GPU/cost estimate) and one-line keybinding hints; no heavy nested borders.
- **Slash commands & command palette (`/` or `:`)**: power users can jump directly via `/run`, `/provider colab`, `/settings`, `/ps`, `/usage`, `/connect colab`, `/stop`, `/quit` without navigating forms.
- **Graceful interrupt (`Ctrl+C`)**: first `Ctrl+C` cancels/stops the running action or sub-screen; only exits the app when idle at Launcher (never leaves orphan Colab VMs running).
- **Non-blocking streaming output**: remote `modal`/`colab` logs stream live into the Session View inside worker threads with clear state transitions (`starting` -> `downloading` -> `ready` -> `stopped`).
- **Actionable inline prompts**: when a binary or auth token is missing, the TUI asks once inline with the exact command and `[r] Re-check`, then resumes seamlessly.
- **Plain, readable theme**: respects light and dark terminal backgrounds with high-contrast text and restrained accent colors.

---

## 7. Phased Implementation Plan & Acceptance Criteria

### Phase 1 — Skeleton & Launcher (`src/tui/`)
- Add optional `[tui]` dependency (`textual>=0.70`) and `modserve ui` CLI subcommand.
- Implement `state.py` reusing `load_config`, `save_config`, `load_provider_config`, `save_provider_config`, `PROVIDERS`.
- Implement **Main Launcher** with preset list, provider badge, auth status, and `p` / `q` / `Enter` bindings.
- **Accept:** `modserve ui` opens in <300ms, reads existing `~/.config/modserve/` files, shows accurate auth status, and exits cleanly with `q`.

### Phase 2 — Settings & Model Picker
- Implement **Settings / Providers Config** with masked token/key fields, `Ctrl+S` persistence, and `a` auth trigger.
- Implement **Run / Model Picker** with live USD (Modal) vs CU (Colab) cost estimate and `Ctrl+P` preset saving.
- **Accept:** Saving settings writes valid JSON to `config.json` and `providers/<name>.json`; changing provider updates GPU options and cost unit (`usd` vs `cu`).

### Phase 3 — Live Session View & Integration
- Implement **Live Session View** running `SessionConfig` via worker thread (Modal & Colab).
- Wire log tailing, URL capture, `c` copy curl, `e` extend (Modal only), `o` open, `x` stop.
- **Accept:** User can launch a session from Launcher with `Enter`, see live logs and URL, copy curl, and stop cleanly without hanging the terminal.
