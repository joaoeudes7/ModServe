# Machines, sizing & value

Single source for how modserve picks and judges a machine. Other docs link here instead of
repeating it. Code: `src/providers/__init__.py` (catalog), `src/sizing.py` (maths), `src/cli.py`
(CLI selection), `src/tui/state.py` (TUI columns).

## 1. Machine catalog (shared by every provider)

```python
@dataclass(frozen=True)
class MachineSpec:                      # src/providers/__init__.py
    vram_gb: int                        # per card
    rank: int                           # capability order (picks "smallest that fits")
    mem_bw_gbps: float | None = None    # bounds decode speed
    fp16_tflops: float | None = None    # bounds prompt processing
    arch: str = ""

MACHINE_SPECS: dict[str, MachineSpec]   # CPU T4 RTX 4060 Ti L4 G4 A10G RTX 3090 A30 A100 RTX 4090 RTX A6000 A40 A100-80GB RTX 5090 L40S H100

machine_tier(name, *, vram=None, rank=None, count=1, **pricing) -> dict
estimate_decode_tps(tier, active_weights_gb, efficiency=0.6) -> float | None
```

- A provider lists only **pricing**: `machine_tier("A100", cost_per_hour=2.19)`.
- A machine missing from the catalog must pass `vram=` and `rank=` (custom machine).
- `count > 1` = multi-GPU: `vram` is the total, bandwidth stays per card (Kaggle `T4` = `count=2`).
- `None` spec = unknown; calculations that need it return `None` instead of guessing.

| Provider | Machines (key → price field) |
|---|---|
| Modal | CPU T4 L4 A10G A100 A100-80GB H100 → `cost_per_hour` (USD) |
| Colab | CPU T4 L4 G4 A100 H100 → `cu_per_hour` (compute units) |
| Kaggle | CPU (30 GB), T4 = 2×T4 32 GB → `cu_per_hour: 0` (free quota) |
| RunPod | RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100-80GB, H100 → `cost_per_hour` (USD, from live catalog) |
| Vast.ai | RTX 4060 Ti, RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100, A100-80GB, H100 → `cost_per_hour` (USD, from live offers) |

RunPod tiers come from `GET /v2/catalog/gpus?include=AVAILABILITY&product=POD` (`refresh_catalog`),
matched by exact `gpu.id`; tiers missing from the catalog are dropped. Cost uses `price.secure`, else
`price.community`; availability is `availability != "NONE"`.

Vast.ai tiers come from `POST /api/v0/bundles` (`refresh_catalog`), matched by `gpu_name` (A100 40GB
vs 80GB by `gpu_ram`); each tier keeps its cheapest offer's all-in hourly price (`dph_total`, which
already includes disk for the searched `disk_gb`, default 50 GB). Tiers with no offers are dropped.

## 2. Fit (does it run?)

```python
# src/sizing.py
estimate_gguf_vram(params_b, ctx_size, cache_type=None) -> GB    # 0.75 GB/B + KV + 2 GB
estimate_vram_from_file_size(file_gb, ctx_size, cache_type) -> GB
vram_load(need_gb, machine_vram_gb) -> float                     # need / (vram × 0.85)
fitting_tiers(tiers, need_gb) -> [(name, tier)]                  # GPUs only, smallest first
```

`load <= 1.0` fits. 15 % of VRAM is kept free (`USABLE_VRAM_FRACTION`).

- KV cache types per image: `ImagePreset.kv_cache_types`; unsupported → `coerce_cache_type()`.
- Selection runs over the **active provider's** tiers (`recommend_gpu`, `resolve_gpu_tier`,
  `check_gpu_fit` take `tiers=`); nothing fits → error with the largest machine, `--force` bypasses.

## 3. Value (is it worth the price?)

Fit is a filter, value ranks the machines that pass it (`cost_benefit` in `src/tui/state.py`):

| Label | Rule |
|---|---|
| `★ best` | cheapest fitting machine (or equal cost) |
| `● ok Nx` | up to 1.6× the cheapest fitting machine (`VALUE_FAIR_RATIO`) |
| `▲ pricey Nx` | more than that |
| `—` | does not fit (see FIT) |

Cost is compared inside one provider only (USD vs CU are not mixed).

## 4. TUI columns

| Column | Source |
|---|---|
| `< A100 40G ★ >` | `effective_machine()`; ★ = automatic pick, no star = chosen with ◀ ▶ |
| `FIT (GB)` | `fit_life()`: bar = headroom, text = `need/usable GB`; green ≤90 %, yellow ≤100 %, red = no fit |
| `VALUE` | `cost_benefit()` |
| `IMAGE` | `resolve_docker_image()` (only with `docker_image: auto`) |

`effective_machine(provider, preset, ctx)`: keep the preset's GPU if the provider offers it **and**
the model fits; otherwise the cheapest machine that fits under the provider's price ceiling/availability
(price-first for `cheapest_gpu` marketplaces, rank-first otherwise); otherwise the provider's largest.

## 5. Free quota (Kaggle)

`kaggle quota --format json` → `{used, remaining, total, refresh_at}` (hours, cached 60 s).
Shown as `↗ spent 0.4h this week  ◉ balance 29.6h GPU · resets in 19h`. `run` refuses when the
quota is 0 or the requested `--timeout` exceeds what is left, and passes `-t <secs>` to the push.

## 6. RunPod price ceilings and proxy

`runpod.py` defaults the max hourly price by GPU VRAM (`default_max_price`):

| VRAM | Default max |
|---|---|
| ≤24 GB | $0.80/h |
| ≤48 GB | $1.50/h |
| >48 GB | $4.00/h |

Override with `--max-price USD`, `max_price` in the RunPod provider config, or `max_price` in the
global config. `selection_tiers` keeps only available tiers at or under the ceiling unless a GPU was
requested explicitly; `price_problem` reports a requested GPU over the ceiling. Automatic GPU choice
for RunPod sorts fitting tiers by price first (`cheapest_gpu`).

The model endpoint is the Pod's public proxy URL, `https://<pod-id>-<port>.proxy.runpod.net`. The
proxy is public and times out after 100 s, so an endpoint API key is required; `run` generates one
when `--api-key` is empty and passes it to the container as `LLAMA_API_KEY`.

This provider has not been tested with a real paid Pod.

## 7. Vast.ai offers, ceilings and tunnel

`vast.py` defaults the max hourly price by GPU VRAM (RunPod uses higher $0.80/$1.50/$4.00 ceilings):

| VRAM | Default max |
|---|---|
| ≤24 GB | $0.60/h |
| ≤48 GB | $1.20/h |
| >48 GB | $3.00/h |

Override with `--max-price USD`, `max_price` in the Vast.ai provider config, or `max_price` in the
global config. `selection_tiers`/`price_problem` reuse the shared ceiling helpers; automatic GPU
choice for Vast.ai sorts fitting tiers by price first (`cheapest_gpu`).

`select_offers` (pure, no HTTP) filters offers: supported LLM GPU tier, 1 GPU, ≥16 GB VRAM, VRAM
for the model from `sizing.py`, CUDA for the image (12.8 on RTX 5090), `rentable`, verified,
reliability ≥0.98, disk space ≥ `disk_gb`, `direct_port_count` ≥1, and all-in hourly price
(`dph_total`, GPU + storage) under the ceiling. Offers are ranked by estimated session total from
`estimate_offer_cost`: GPU + storage over the timeout, plus model download time and one-off
transfer (`inet_down_cost` × model size) when the model size is known. Upload bandwidth is included
only when `inet_up_cost` is zero; otherwise the total is labelled as excluding upload bandwidth
because response traffic is unknown. GPU and storage per hour come from
`search.gpuCostPerHour`/`search.diskHour` for display only; they are not added to `dph_total`.
`refresh_catalog` uses only offers that pass the same eligibility filters as `run` (not the price
cap), so catalog prices cannot come from rejected offers. Instances bill until destroyed; `run`
destroys on exit, timeout, signal or failed health check, keeps tracking/retrying the destroy if
that first destroy fails, and an `onstart` watchdog retries a timed destroy at timeout + 120 s.
The `onstart` monitor also destroys the instance if `llama-server` exits, and the CLI polls
`/health` during the session to destroy the instance when the server stops responding.

Direct ports are plain HTTP, so the endpoint API key is mandatory (`LLAMA_API_KEY`) and HTTPS
comes from a `cloudflared` quick tunnel (`https://<name>.trycloudflare.com`) started in the
instance from a pinned `cloudflared` release verified by SHA256; the URL is read from instance
logs (`MODSERVE_TUNNEL=` marker or URL match). `run` generates and prints the endpoint key when
none is given and stores it in the 0600 local session record so `launch --session` works.

This provider has not been tested with a real paid instance.

## 8. Images and engines

See [ENGINES.md](ENGINES.md): `IMAGE_PRESETS` maps model name / format → image → engine.
