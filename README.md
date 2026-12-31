# <img src="assets/logo.svg" alt="" width="40" align="top"> ModServe

Run or deploy any Hugging Face GGUF model as a private OpenAI-compatible API across multiple compute providers.

Uses **llama.cpp main** (`ghcr.io/ggml-org/llama.cpp:server-cuda`, rebuilt daily upstream; its `q8_0`/`q4_0` KV cache is Hadamard-rotated) by default, with optional **TurboQuant** KV images (`vito974/llama-cpp-turboquant:server-cuda12`, newer `ghadeb/llama-cpp-turboquant:v0.1.0`), **ContextSift** prompt compression, speculative decoding, and persistent KV slot caching on provider volumes.

## ModServe or Modal Model APIs?

Modal also sells [Model APIs](https://modal.com/pricing): shared, OpenAI-compatible endpoints billed per token, with nothing to deploy. ModServe bills GPU time instead.

**Use Modal Model APIs when** the model is in their catalog and your traffic is light or bursty. It is usually much cheaper there: for example, Qwen4 35B A3B was $0.06 input / $0.36 output per million tokens in December 2026, so one hour of an L4 (~$0.80) buys about 2.2 million output tokens, or ~600 tokens/s sustained. Modal also states [zero data retention](https://modal.com/docs/guide/security) for Model APIs.

**Use ModServe when**:
- the model is not in the catalog (your own fine-tune, a community GGUF, a specific quantization);
- you want to spend Modal's free monthly credits, which do not apply to Model APIs, or a Colab/Kaggle GPU;
- you need control of context size, KV cache type, speculative decoding or server flags;
- you keep the GPU busy with parallel or batch work, where paying by the hour wins.

Keep in mind with ModServe: there is a cold start; a Modal container stays up (and billed) for up to 20 minutes without requests; the KV slot cache writes your conversation to a Modal Volume, where an expired file is only removed when a container for that model starts again; and Colab/Kaggle traffic goes through a Cloudflare tunnel, which terminates TLS. Prices and catalog change often, so check them before deciding.

## Providers

Select a provider explicitly with `--provider modal|colab|kaggle|runpod|vast`, via `MODSERVE_PROVIDER`, or save a default with `modserve use <provider>`:

```bash
modserve providers          # Compare Modal, Google Colab, Kaggle, RunPod and Vast.ai
modserve use modal          # Save default provider in ~/.config/modserve/config.json
modserve usage --provider colab
```

| Aspect | Modal (`modal`) | Google Colab (`colab`) | Kaggle (`kaggle`) | RunPod (`runpod`) | Vast.ai (`vast`) |
|---|---|---|---|---|---|
| Focus | Serverless APIs, jobs & deploy (scale-to-zero, Volumes) | Interactive notebooks & rapid experimentation (via `google-colab-cli`) | Script kernels on the free weekly quota (via `kaggle` CLI) | On-demand GPU Pods via REST API v2 (Docker images, per-second billing) | On-demand marketplace GPU instances via REST API (Docker images, per-second billing) |
| Free tier / credits | Starter ($0/mo) with $30/mo free credits | Free ($0/mo), dynamic quota (usually T4) | Free, 30 GPU hours/week (`kaggle quota`) | None ($0/mo); prepaid account balance | None; prepaid account credit |
| Paid plans | Pay-per-second (GPU + CPU + RAM only while running) | PAYG ($9.99/100 CUs, $49.99/500 CUs); Pro ($9.99/mo, 100 CUs); Pro+ ($49.99/mo, 600 CUs) | None | Pay-per-second Pods (GPU + container disk while running) | Pay-per-second instances (GPU + allocated disk storage + bandwidth) |
| Idle behavior | Auto scale-to-zero (no charge when idle) | Disconnects on inactivity (up to 12h Free; background up to 24h Pro+) | Runs until `--timeout` or the server exits | Pod keeps billing until deleted; `run` deletes it on exit/timeout | Stopped instances keep billing storage; `run` destroys them on exit/timeout |
| GPUs | T4 ($0.59/h), L4 ($0.80/h), A10G ($0.99/h), A100 ($2.19–$2.69/h), H100 (~$3.95–$4.29/h), H200, B200 | T4 (~1.2–2 CUs/h), V100/A100 (~4–13+ CUs/h), L4/H100 prioritized on paid tiers | 2×T4 (32 GB) or CPU | RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100-80GB, H100 (live catalog prices) | RTX 4060 Ti, RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100 40/80GB, H100 80GB (live offer prices) |
| Credit expiry | Free credits renew monthly | Purchased/monthly Compute Units expire in 90 days | Quota resets weekly | Prepaid balance does not expire; Pods stop at $0 balance | Prepaid credit does not expire |
| `deploy` / `extend` / Volumes | Yes | No (interactive/ephemeral sessions) | No | No | No |

> **Practical summary:** Use `modal` for persistent OpenAI-compatible APIs (serverless deploy, scale-to-zero, Volumes, $30/mo free credits). Use `colab` for quick interactive experiments via Google's official `google-colab-cli` (`colab`), and `kaggle` for free batch GPU time (no custom images; phone verification required for GPU and internet). Use `runpod` for paid on-demand Docker Pods: `run` creates a Pod, waits for health, and deletes it on exit, timeout or signal; `ps` and `cancel` manage leftover Pods. Pods bill until deleted. The proxy URL is public and has a 100 s timeout, so an endpoint API key is required. Use `vast` for marketplace instances: `run` picks the cheapest suitable offer, rents it, waits for health through a cloudflared HTTPS tunnel, and destroys it on exit, timeout or signal; `ps` and `cancel` manage leftover instances. Instances bill until destroyed. This provider has not been tested with a real paid instance. Machines, fit and value: [docs/MACHINES.md](docs/MACHINES.md). Engines and images: [docs/ENGINES.md](docs/ENGINES.md).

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
modserve use modal
modserve auth --provider modal
modserve run --provider modal --gguf-model Qwen/Qwen3.5-4B-GGUF
```

Or run an ephemeral session on Google Colab (requires [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)):

```bash
modserve auth --provider colab
modserve run --provider colab --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu T4 --timeout 2h
```

Or without activating the venv:

```bash
.venv/bin/modserve auth --provider modal
.venv/bin/modserve run --provider modal --gguf-model Qwen/Qwen3.5-4B-GGUF
```

Default timeout is `4h`. The dashboard prints the live OpenAI-compatible endpoint and an example `curl` request once ready.

## CLI updates

The TUI checks once a day whether `modal`, `colab` or `kaggle` has a newer release on PyPI. It shows a notice and marks
the provider on the Connect screen with the exact command; `u` on the provider's screen runs it. Nothing is updated
without that key. Disable with `MODSERVE_UPDATE_CHECK=0` or `"update_check": false` in `config.json`.

## Authentication

Run `modserve auth` once, or export Modal credentials:

```bash
export MODAL_TOKEN_ID=...
export MODAL_TOKEN_SECRET=...
```

For RunPod, create an API key at `https://console.runpod.io/user/credentials` (scopes: `pods:write`, `pods:read`, `catalog:read`, `billing:read`) and either export it or save it with `modserve auth --provider runpod`:

```bash
export RUNPOD_API_KEY=...
```

### RunPod Pods

```bash
modserve run --provider runpod --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu "RTX 4090" --timeout 2h
modserve ps --provider runpod
modserve cancel --provider runpod --session <pod-id-or-session>
modserve open --provider runpod --session <pod-id-or-session>
```

- `run` refreshes the GPU catalog/prices, enforces a max hourly price, builds the Docker image and server command, creates one Pod, waits for its health endpoint, prints the public URL (`https://<pod-id>-<port>.proxy.runpod.net`), and deletes the Pod on normal exit, timeout, Ctrl+C, SIGTERM/SIGHUP or a failed health check. An in-Pod watchdog also attempts deletion at the timeout.
- The proxy URL is public, so an endpoint API key is mandatory. `run` generates one if `--api-key`/`MODSERVE_API_KEY` is empty and passes it as `LLAMA_API_KEY`; `--hf-token` becomes `HF_TOKEN` only for gated or private repos.
- Prices come from the live catalog (secure price, else community). Default ceilings are $0.80/h for ≤24 GB VRAM, $1.50/h for ≤48 GB and $4.00/h above that. Override with `--max-price USD` or `max_price` in the RunPod provider config / global config.
- `--fallback-gpu`/`auto` tries other fitting, available GPUs when placement fails with 400/403. `deploy`, `extend` and `--keep-alive` are not supported: a Pod keeps billing until deleted, and `run` manages the Pod while it is alive.
- GPU tiers: RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100-80GB, H100. Tiers missing from the live catalog are dropped.
- RunPod public proxy requests time out after 100 s.
- This provider has not been tested with a real paid Pod.

For Vast.ai, create an API key at `https://cloud.vast.ai/manage-keys/` and either export it or save it with `modserve auth --provider vast`:

```bash
export VAST_API_KEY=...
```

### Vast.ai instances

```bash
modserve run --provider vast --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu "RTX 4090" --api-key <secret> --timeout 2h
modserve ps --provider vast
modserve cancel --provider vast --session <instance-id-or-session>
modserve open --provider vast --session <instance-id-or-session>
```

- `run` searches Vast.ai offers (`POST /api/v0/bundles`, up to 1000 results) and selects the first ranked offer. Filters: supported LLM GPUs only, 1 GPU, ≥16 GB VRAM, enough VRAM for the model, enough disk (default 50 GB), CUDA compatible with the image (12.8 for RTX 5090), `rentable`, verified, reliability ≥0.98, a direct port, and an all-in hourly price at or under the ceiling. Offers are ranked by estimated session total (GPU + storage for the whole timeout, plus model download time and `inet_down_cost`), then hourly price, then higher reliability. Offers that vanish or fail the health check are skipped, up to 5 rent attempts.
- The hourly search price (`dph_total`) already includes storage for the requested disk size. `run` shows GPU, region and cost (GPU + storage per hour, plus transfer estimate and session total when the model size is known), then asks for confirmation unless `--yes`.
- Billing warning: Vast.ai instances keep billing until destroyed. `run` destroys the instance on normal exit, timeout, Ctrl+C, SIGTERM/SIGHUP, a failed health check, or if the server never becomes healthy; an in-instance watchdog also retries a timed destroy request at timeout + 120 s, and a dead `llama-server` triggers an in-instance destroy. During the session the CLI polls `/health` and destroys the instance if the server stops responding. If the first destroy fails after a failed health check, `run` keeps tracking that instance (never rents another), retries the destroy, and prints the `modserve cancel --provider vast --session <instance-id>` command to run if it still fails.
- Vast.ai direct ports are plain HTTP, so an endpoint API key is mandatory for the server; `run` generates one when `--api-key`/`MODSERVE_API_KEY` is empty and prints it once, and stores it in the 0600 local session record so `launch --session` works. It is passed as `LLAMA_API_KEY`; `--hf-token` becomes `HF_TOKEN`. HTTPS comes from a `cloudflared` quick tunnel started in the instance (`onstart`, pinned release downloaded from GitHub releases and verified with its SHA256), used as the model URL.
- Prices come from live offers. Default ceilings are $0.60/h for ≤24 GB VRAM, $1.20/h for ≤48 GB and $3.00/h above that (RunPod uses its own $0.80/$1.50/$4.00 ceilings). Override with `--max-price USD` or `max_price` in the Vast.ai provider config / global config. `--capacity-wait` keeps searching when no offer matches yet.
- GPU tiers: RTX 4060 Ti, RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100 40GB/80GB, H100 80GB. `refresh_catalog` fills tier prices from the best live offer per tier that passes the same eligibility filters as `run`; tiers with no eligible offers are dropped.
- `deploy`, `extend`, `--keep-alive` and GPU fallback are not supported: an instance keeps billing until destroyed, and `run` manages it while alive. Disk size is set with `disk_gb` in the Vast.ai provider config (default 50).
- This provider has not been tested with a real paid instance.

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

### Interactive TUI (`modserve ui`)

Pick a provider, a model and a machine in one screen; nothing is billed until you confirm.

1. **List** – trending/favorite GGUF models with the machine ModServe would pick (`< A100 40G ★ >`), a fit bar
   (`GB needed / GB usable`), cost and a one-line detail panel (architecture, parameters, quants, likes/downloads, DFlash drafter).
   Rows marked `~` / `≈ estimate` are guesses until the model's GGUF header is read (pause 0.5 s on a row, or press Enter).
   `◀ ▶` edit the active control (`⇧Tab` walks the top bar `GPU/KV/CTX/PROVIDER/ORDER/AUTO-STOP`, then the filter bar `DFLASH/AGE/LIKES/DOWNLOADS`; `ORDER` includes server-side `likes` and `downloads`), `l` relaunches the last confirmed config, `f` favorites, `/` opens the command bar.
2. **File picker** (when the repo has several quants) – sizes, fit per quant on the chosen machine, `★` = best quality that
   fits with headroom, and a DFlash-2 drafter checkbox (text only, needs mainline llama.cpp).
3. **Confirm** – `◀ ▶` machine, `↑ ↓` context (slider; red notches do not fit), cache type, image and the total estimate.
   A red state needs a second `y`, which adds `--force`.
4. **Run tab** – status goes `● running` only after `/v1/models` answers; then `a` copies the link or opens a coding agent
   (OpenCode) already configured for the endpoint (config via env, no files written).

Commands: `/search`, `/size`, `/days`, `/likes`, `/downloads`, `/limit`, `/context_size 128` (default context, 128 = 128k; `reset`), `/provider`,
`/connect`, `/ps`, `/usage`, `/settings`, `/help`.

How the numbers are computed: file size (+ drafter) + KV cache + 2 GB compute buffers, against 85% of the machine's VRAM.
The KV cache comes from the model's own GGUF header (layers, KV heads, head size, sliding-window/hybrid layers) at the
chosen cache type; `auto` uses `q8_0` (the default mainline image, Colab, Kaggle) or, on a TurboQuant image, walks `turbo4 -> turbo3 -> turbo2`
until it fits, exactly like `modserve run`. These are estimates: validate them on a real GPU with
`python scripts/measure_vram.py --model repo:file.gguf` (free: prints the plan only) and with `--run` (one short billed run).

### Coding agent (`up` / `launch`)

`modserve up [PROJECT_DIR]` starts (or `--reuse`s) a session and opens OpenCode in that folder, inside tmux with a status
bar (`--no-wrap` disables it). The agent is configured through environment variables only; no file is written or changed.
Per-project defaults go in `.modserve.toml` (`provider`, `model`, `gpu`, `timeout`, `agent`).

### Compiled llama-server cache (Colab / Kaggle)

Colab and Kaggle VMs are disposable, so `llama-server` used to be compiled again (10-20 min) on every run. Modal needs
none of this: it uses prebuilt Docker images and keeps models in the `hf-cache` volume (rows already there show `●`).

For the **upstream** fork (`q8_0`/`f16` KV) nothing is built at all when the VM's NVIDIA driver is R570+: the official
ggml-org Ubuntu CUDA 12.8 release is downloaded (sha256 from the GitHub API, checked before unpacking, then
`llama-server --version` must run). Pin a build with `MODSERVE_LLAMA_BUILD=b13714` (or `llama_build` in the config).
The TurboQuant fork (`turbo*` KV) has no official binary, so it uses the cache below, or builds.

After a build the binary is saved and reused, from the first source that has it:

1. **A release you host** (`MODSERVE_RELEASE_URL`): sha256-checked. Off by default; ModServe publishes no binaries.
2. **Your private Hugging Face repo**: `/bin_repo you/modserve-bin` in the TUI (or `bin_repo` in the config / `MODSERVE_BIN_REPO`).
   Needs an HF token with write access; the repo is created private and a repo you do not own is never used.

A cached tarball is only unpacked when it holds exactly the binary. Keys include fork, GPU architecture and CUDA version,
so an L4 (sm89) build is not reused on a T4 (sm75). `modserve publish-binary --session current` publishes the binary of a
live Colab session after the fact. To turn a cached binary into a Docker image: `scripts/make-image.sh --repo you/modserve-bin --tag ...`.

### TurboQuant KV cache (opt-in image)

The default image is mainline llama.cpp, which has no `turbo*` types. Pick a TurboQuant image (Settings, or `--image`):

```bash
modserve run --gguf-model unsloth/Qwen3.5-4B-GGUF \
  --image vito974/llama-cpp-turboquant:server-cuda12 \
  --cache-type-k turbo4 --cache-type-v turbo4
```

`turbo4` (4.5 bpv, 3.6× compression) is recommended for near-lossless quality. `turbo3` (3.5 bpv, 4.6× compression) trades quality for lower VRAM; `turbo2`, `q8_0`, `q4_0`, and `f16` are also supported.

### Speculative decoding (DFlash)

`--spec-type` defaults to `ngram-mod`. To use a Hugging Face DFlash draft model:

```bash
modserve run --gguf-model unsloth/Qwen3.5-4B-GGUF \
  --dflash-model owner/draft-model:quant \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 7
```

### Batch sizes

Tune prompt processing and time-to-first-token (TTFT) with `--batch-size` (default `8192`) and `--ubatch-size` (default `2048`). Supports `K` suffix (e.g. `4k`).

### ContextSift prompt compression

ContextSift (`context-sift`) is enabled by default. It only compresses once a conversation is large relative to the context window (about half of it), because rewriting earlier messages discards the server's prompt cache. System prompts, tool output, the current turn and code blocks are never compressed. Disable it with `--no-sift`:

```bash
modserve run --gguf-model Qwen/Qwen3.5-4B-GGUF --no-sift
```

### KV slot persistence

On Modal, the conversation's KV slot (the one with the longest prompt) is saved to the `kv-cache` Volume (mounted at `/kv-cache`) after 60s without requests and on shutdown, namespaced per model and session. Stale slots are pruned on container startup using `MODSERVE_SLOT_TTL` (default `14400`s / 4h). Colab and Kaggle VMs are ephemeral and do not persist it.

The in-RAM prompt cache on Modal defaults to 4096 MiB; override it with `MODSERVE_CACHE_RAM` (MiB). Modal bills memory actually used.

## Session behavior

On Colab, which allows one session at a time, starting a run closes every other session first: other TUI tabs, other terminals and sessions created with `colab new`.

On Modal, the confirmation screen has an `IMAGE` control (`i`, or Shift+Tab and the arrows) to run on a specific llama.cpp image; `auto` keeps the usual selection. A model architecture the chosen image cannot load is flagged before launch.

The list and the same screen have an `AUTO-STOP` control, how long the server stays up (`--timeout` in the CLI; Modal up to 24h, Kaggle up to 12h; Colab ends sessions by its own limits). In the sessions screen a running tab counts down the time left, plays a sound and notifies you 5 minutes before the end, and on Modal `e` (or `/extend 1h`) adds time.

Modal keeps the image built for a tag, so the mainline `server-cuda` image is used by digest and refreshed weekly (the first run after a refresh rebuilds it). `MODSERVE_IMAGE_REF` pins a specific reference; `MODSERVE_PIN_IMAGE=0` turns this off.

Before allocating anything, `run` checks that the model and drafter files exist and that your token can read them. On Colab it also warns when the compute-unit balance is lower than the run needs. When Google has no GPU of the requested type, it tries every other Colab GPU the model fits, cheapest first, and repeats the round for `--capacity-wait` (default `3m`). The list and its CUs/h are printed before the confirmation, since a fallback can cost more. Choose the list in TUI Settings (`COLAB → GPU fallback`: auto / none / ordered custom), with `--fallback-gpu L4,T4`, or via `MODSERVE_GPU_FALLBACK` / `gpu_fallback` in `config.json`; `--fallback-gpu none` disables it. Confirm shows the exact GPUs that will be tried. If every attempt fails, the balance and open sessions are printed.

## CLI options (`run` / `deploy`)

| Flag | Short | Default | Description |
|---|---|---|---|
| `--gguf-model` | | required | GGUF repo (`repo`, `repo:file.gguf`, or `owner/repo/file.gguf`) |
| `--timeout` | | `4h` | Session duration (`30m`, `1h`, `4h`, `1d`) |
| `--gpu` | | auto | GPU tier: `T4`, `L4`, `A10G`, `A100`, `A100-80GB`, `H100` |
| `--cpu` | | `false` | Run on CPU only (`n-gpu-layers=0`) |
| `--hf-token` | | env | Hugging Face token for gated models |
| `--api-key` | | `$MODSERVE_API_KEY` | Protect endpoint with Bearer auth |
| `--session` | | `current` | Session name for concurrent models |
| `--suffix` | | `""` | Deployment suffix (changes base URL) |
| `--port` | | `8080` | Container port (`1–65535`) |
| `--ctx-size` | | config `ctx_size`, else `220000` | Context window in tokens (`k`/`m` suffixes are binary: `128k` = 131072) |
| `--cache-type-k` | `--ctk` | `auto` | KV cache type for K: best the image supports (`turbo4/3/2` need a TurboQuant image) |
| `--cache-type-v` | `--ctv` | `auto` | KV cache type for V, same rules as K |
| `--kv-profile` | | `auto` | `auto`, `quality`, `balanced`, `low`, `min`, resolved against the image |
| `--batch-size` | | `8192` | Prompt processing batch size (higher = faster prefill, more VRAM) |
| `--ubatch-size` | | `2048` | Physical dispatch batch size (primary TTFT knob) |
| `--dflash-model` | `--hfd` | `""` | Hugging Face DFlash draft model (`repo` or `repo:quant`) |
| `--spec-type` | | `ngram-mod` | Speculative decoding type (use `draft-dflash2` with `--dflash-model`) |
| `--spec-draft-n-max` | | `7` | Maximum DFlash draft tokens |
| `--no-sift` | | enabled | Disable ContextSift prompt compression |
| `--yes` | `-y` | `false` | Skip confirmation prompt |
| `--force` | | `false` | Skip GPU fit check |
| `--provider` | | saved default | `modal`, `colab`, `kaggle`, `runpod`, `vast` |
| `--image` | | config / auto | llama-server Docker image (RunPod Pod / Vast.ai instance image) |
| `--max-price` | | auto | (`run` only, RunPod/Vast.ai) Max hourly GPU price in USD; defaults by GPU VRAM |
| `--engine`, `--engine-cmd` | | `llamacpp` | Custom engine, see [docs/ENGINES.md](docs/ENGINES.md) |
| `--extra-args` | | config | Appended to the engine command |
| `--capacity-wait` | | `3m` | (`run` only, Colab/Vast.ai/RunPod) Keep retrying/searching when no GPU or offer is available |
| `--fallback-gpu` | | `auto` | (`run` only, Colab/RunPod) Other GPUs to try, or `none` |
| `--keep-alive` | | `false` | (`run` only, Modal) Deploy the session: it outlives the CLI and scales to zero when idle (not supported on RunPod/Vast.ai) |
| `--ignore-sleep` | | `false` | (`run` only) Ignore system sleep/idle |

## Commands

| Command | Description |
|---|---|
| `providers` | Compare supported providers and show current default |
| `use <provider>` | Save default provider (`modal`, `colab`, `kaggle`, `runpod` or `vast`) |
| `usage` | Show provider quota/compute-unit usage |
| `auth` | Authenticate with the selected provider |
| `run` | Start an inference session |
| `deploy` | Deploy as persistent web endpoint (`modal` only) |
| `ps` | List active sessions |
| `cancel` | Cancel a session (stops its deployed Modal app or deletes its RunPod Pod / Vast.ai instance) |
| `open` | Open session URL in browser |
| `ui` | Interactive TUI |
| `up [dir]` | Start or reuse a session and open a coding agent (`--agent opencode`) |
| `launch <agent>` | Open a coding agent on a live session |
| `status-line <session>` | One-line session status for tmux |
| `publish-binary` | Publish the `llama-server` built in a live Colab session to your cache |
| `extend` | Add time to a running session's deadline (`--time` / `-t`, default `30m`, `modal` only) |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```
