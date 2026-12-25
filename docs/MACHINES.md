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

MACHINE_SPECS: dict[str, MachineSpec]   # CPU T4 L4 G4 A10G A100 A100-80GB H100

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
| `FIT (GB)` | `fit_life()`: bar = headroom, text = `need/usable GB`; green ≤70 %, yellow ≤100 %, red = no fit |
| `VALUE` | `cost_benefit()` |
| `IMAGE` | `resolve_docker_image()` (only with `docker_image: auto`) |

`effective_machine(provider, preset, ctx)`: keep the preset's GPU if the provider offers it **and**
the model fits; otherwise the cheapest machine that fits; otherwise the provider's largest.

## 5. Free quota (Kaggle)

`kaggle quota --format json` → `{used, remaining, total, refresh_at}` (hours, cached 60 s).
Shown as `↗ spent 0.4h this week  ◉ balance 29.6h GPU · resets in 19h`. `run` refuses when the
quota is 0 or the requested `--timeout` exceeds what is left, and passes `-t <secs>` to the push.

## 6. Images and engines

See [ENGINES.md](ENGINES.md): `IMAGE_PRESETS` maps model name / format → image → engine.
