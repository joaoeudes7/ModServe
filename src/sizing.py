"""VRAM sizing shared by the CLI and the TUI (no Modal/Textual imports)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

GGUF_VRAM_GB_PER_BILLION_PARAMS = 0.75
GGUF_RUNTIME_OVERHEAD_GB = 2.0
KV_CACHE_GB_PER_16K = 1.0  # f16 fallback when the model's dimensions are unknown: above typical measured models (0.4-1.6 GB), so a guess errs on the safe side
# KV cache size relative to f16 = bits per value / 16. turbo4 4.5 bpv, turbo3 3.5 bpv (README, "TurboQuant KV cache");
# turbo2 ~2.5 bpv; q8_0 8.5 bpv; q4_0 4.5 bpv. (The old table had turbo4 above q8_0, which penalised TurboQuant.)
KV_CACHE_FACTOR = {
    "f16": 1.0,
    "q8_0": 8.5 / 16,
    "q4_0": 4.5 / 16,
    "turbo4": 4.5 / 16,
    "turbo3": 3.5 / 16,
    "turbo2": 2.5 / 16,
}
CACHE_LADDER = ("turbo4", "turbo3", "turbo2")  # least to most aggressive; "auto" walks it until the model fits
USABLE_VRAM_FRACTION = 0.85  # headroom kept free for fragmentation / compute buffers


def kv_cache_gb(ctx_size: int, cache_type: str | None, dims: Any = None) -> float:
    """KV cache for `ctx_size` tokens. With the model's real dimensions (GGUF header: layers, KV heads,
    head size, sliding-window / hybrid layers) it is exact; without them, a flat per-16k constant."""
    factor = KV_CACHE_FACTOR.get(cache_type, 1.0) if cache_type else 1.0
    base = dims.kv_gb(ctx_size) if dims is not None else (ctx_size / 16384) * KV_CACHE_GB_PER_16K
    return base * factor


def runtime_overhead_gb(dims: Any = None, ubatch: int = 2048) -> float:
    """Compute buffers: a flat 2 GB. A vocabulary-sized logits term (ubatch x vocab x 4 B, ~3 GB for a 250k vocab)
    was tried and removed: llama.cpp only computes logits for the output rows, so it is probably a large
    overestimate, and an unmeasured term must not flip fit verdicts. Measure on a real GPU before refining."""
    return GGUF_RUNTIME_OVERHEAD_GB


def estimate_vram_from_file_size(file_size_gb: float, ctx_size: int = 16384, cache_type: str = "turbo4", dims: Any = None) -> float:
    return file_size_gb + kv_cache_gb(ctx_size, cache_type, dims) + runtime_overhead_gb(dims)


def estimate_gguf_vram(params_b: float, ctx_size: int = 16384, cache_type: str | None = None, dims: Any = None) -> float:
    return params_b * GGUF_VRAM_GB_PER_BILLION_PARAMS + kv_cache_gb(ctx_size, cache_type, dims) + runtime_overhead_gb(dims)


def vram_load(required_gb: float, machine_vram_gb: float) -> float:
    """Fraction of the machine's *usable* VRAM a run needs (<=1.0 fits, >1.0 does not)."""
    return required_gb / (machine_vram_gb * USABLE_VRAM_FRACTION)


# --- machine tiers (a provider's ``info.gpu_tiers``) ---------------------------------------------


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def tier_cost(tier: dict[str, Any]) -> float:
    """Comparable hourly cost: USD (Modal/RunPod/Vast.ai), compute units (Colab), 0 for free tiers; inf = unknown price."""
    usd = tier.get("cost_per_hour")
    if usd is not None:
        number = _finite_number(usd)
        return number if number is not None and number >= 0 else float("inf")
    cu = tier.get("cu_per_hour")
    if cu is not None:
        number = _finite_number(cu)
        return number if number is not None and number >= 0 else float("inf")
    return float("inf")


def tier_hourly_cost(tier: dict[str, Any]) -> float | None:
    """Hourly rate of a tier, or None when the price is unknown (never infinity)."""
    cost = tier_cost(tier)
    return cost if math.isfinite(cost) else None


def tier_price(tier: dict[str, Any]) -> str:
    usd = _finite_number(tier.get("cost_per_hour"))
    if tier.get("cost_per_hour") is not None:
        return f"${usd:.2f}/h" if usd is not None and usd >= 0 else "price unknown"
    cu = _finite_number(tier.get("cu_per_hour"))
    if tier.get("cu_per_hour") is not None:
        if cu is None or cu < 0:
            return "price unknown"
        return f"~{cu:.1f} CUs/h" if cu else "free quota"
    return "price unknown"


def sorted_tiers(tiers: dict[str, dict[str, Any]], include_cpu: bool = True) -> list[tuple[str, dict[str, Any]]]:
    """Smallest/cheapest machine first (rank, then cost)."""
    items = sorted(tiers.items(), key=lambda kv: (kv[1]["rank"], tier_cost(kv[1])))
    return items if include_cpu else [(n, t) for n, t in items if n != "CPU"]


def fitting_tiers(tiers: dict[str, dict[str, Any]], need_gb: float) -> list[tuple[str, dict[str, Any]]]:
    """GPU machines (CPU excluded) whose usable VRAM holds `need_gb`, smallest first."""
    return [(n, t) for n, t in sorted_tiers(tiers, include_cpu=False) if vram_load(need_gb, t["vram"]) <= 1.0]


def cache_ladder(allowed: tuple[str, ...] | list[str]) -> list[str]:
    """Cache types "auto" may use for an image: its TurboQuant ladder, else its preferred standard type."""
    turbo = [c for c in CACHE_LADDER if c in allowed]
    if turbo:
        return turbo
    first = allowed[0]  # standard types: preferred first, then smaller ones (never f16 as a "compressor")
    return [first] if first == "f16" else [first] + [c for c in allowed[1:] if c not in ("f16", first)]


def fit_cache(file_size_gb: float, ctx_size: int, vram_gb: float, allowed: tuple[str, ...] | list[str], dims: Any = None) -> tuple[str, float | None]:
    """Least aggressive cache type whose total VRAM fits `vram_gb`: (cache, need_gb), or (first, None) if none fits.
    The single rule behind "auto" for the CLI and the TUI."""
    ladder = cache_ladder(allowed)
    for cache in ladder:
        need = estimate_vram_from_file_size(file_size_gb, ctx_size, cache, dims)
        if need <= vram_gb * USABLE_VRAM_FRACTION:
            return cache, need
    return ladder[0], None


FIT_COMFORT = 0.9  # load at/below which a machine is recommended (above it, up to 1.0: fits, but tight)


@dataclass(frozen=True)
class FitBreakdown:
    """Every number behind a fit verdict. Pure data: the same inputs always give the same answer, and each
    screen can show the parts instead of one opaque total.

    Inputs are the selected quantized weights (+ DFlash drafter), the context, the KV cache type, the model's real
    dimensions (GGUF header) and the machine's VRAM; `source` says where the weights number came from.
    """

    weights_gb: float
    drafter_gb: float
    kv_gb: float
    overhead_gb: float
    cache: str
    ctx: int
    vram_gb: float
    source: str = ""
    kv_exact: bool = False  # True when the KV size came from the model's own GGUF dimensions

    @property
    def total_gb(self) -> float:
        return self.weights_gb + self.drafter_gb + self.kv_gb + self.overhead_gb

    @property
    def usable_gb(self) -> float:
        return self.vram_gb * USABLE_VRAM_FRACTION

    @property
    def load(self) -> float:
        if self.usable_gb <= 0:
            return float("inf") if self.total_gb > 0 else 0.0
        return self.total_gb / self.usable_gb

    @property
    def verdict(self) -> str:
        return "fits" if self.load <= FIT_COMFORT else "tight" if self.load <= 1.0 else "too_big"

    def describe(self, fmt_ctx: Any = None) -> str:
        ctx = fmt_ctx(self.ctx) if fmt_ctx else str(self.ctx)
        parts = [f"weights {self.weights_gb:.1f}"]
        if self.drafter_gb:
            parts.append(f"drafter {self.drafter_gb:.1f}")
        parts += [f"KV {'' if self.kv_exact else '≈'}{self.kv_gb:.1f} ({self.cache} @ {ctx})", f"buffers {self.overhead_gb:.1f}"]
        return " + ".join(parts) + f" = {self.total_gb:.1f} of {self.usable_gb:.1f} GB usable"


def fit_breakdown(
    weights_gb: float, ctx_size: int, cache_type: str, vram_gb: float, dims: Any = None, drafter_gb: float = 0.0, source: str = "",
) -> FitBreakdown:
    return FitBreakdown(
        weights_gb=weights_gb, drafter_gb=drafter_gb, kv_gb=kv_cache_gb(ctx_size, cache_type, dims),
        overhead_gb=runtime_overhead_gb(dims), cache=cache_type, ctx=ctx_size, vram_gb=vram_gb, source=source,
        kv_exact=dims is not None,
    )
