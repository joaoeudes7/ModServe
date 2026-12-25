"""VRAM sizing shared by the CLI and the TUI (no Modal/Textual imports)."""
from __future__ import annotations

from typing import Any

GGUF_VRAM_GB_PER_BILLION_PARAMS = 0.75
GGUF_RUNTIME_OVERHEAD_GB = 2.0
KV_CACHE_GB_PER_16K = 0.5
KV_CACHE_FACTOR = {
    "f16": 1.0,
    "q8_0": 0.75,
    "turbo4": 0.85,
    "turbo3": 0.62,
    "turbo2": 0.45,
}
USABLE_VRAM_FRACTION = 0.85  # headroom kept free for fragmentation / compute buffers


def estimate_vram_from_file_size(file_size_gb: float, ctx_size: int = 16384, cache_type: str = "turbo4") -> float:
    kv_cache_gb = (ctx_size / 16384) * KV_CACHE_GB_PER_16K * KV_CACHE_FACTOR.get(cache_type, 1.0)
    return file_size_gb + kv_cache_gb + GGUF_RUNTIME_OVERHEAD_GB


def estimate_gguf_vram(params_b: float, ctx_size: int = 16384, cache_type: str | None = None) -> float:
    factor = KV_CACHE_FACTOR.get(cache_type, 1.0) if cache_type else 1.0
    kv_cache_gb = (ctx_size / 16384) * KV_CACHE_GB_PER_16K * factor
    return params_b * GGUF_VRAM_GB_PER_BILLION_PARAMS + kv_cache_gb + GGUF_RUNTIME_OVERHEAD_GB


def vram_load(required_gb: float, machine_vram_gb: float) -> float:
    """Fraction of the machine's *usable* VRAM a run needs (<=1.0 fits, >1.0 does not)."""
    return required_gb / (machine_vram_gb * USABLE_VRAM_FRACTION)


# --- machine tiers (a provider's ``info.gpu_tiers``) ---------------------------------------------


def tier_cost(tier: dict[str, Any]) -> float:
    """Comparable hourly cost: USD (Modal), compute units (Colab), 0 for free tiers."""
    return float(tier.get("cost_per_hour", tier.get("cu_per_hour", 0.0)))


def tier_price(tier: dict[str, Any]) -> str:
    if "cost_per_hour" in tier:
        return f"${tier['cost_per_hour']:.2f}/h"
    cu = tier.get("cu_per_hour", 0.0)
    return f"~{cu:.1f} CUs/h" if cu else "free quota"


def sorted_tiers(tiers: dict[str, dict[str, Any]], include_cpu: bool = True) -> list[tuple[str, dict[str, Any]]]:
    """Smallest/cheapest machine first (rank, then cost)."""
    items = sorted(tiers.items(), key=lambda kv: (kv[1]["rank"], tier_cost(kv[1])))
    return items if include_cpu else [(n, t) for n, t in items if n != "CPU"]


def fitting_tiers(tiers: dict[str, dict[str, Any]], need_gb: float) -> list[tuple[str, dict[str, Any]]]:
    """GPU machines (CPU excluded) whose usable VRAM holds `need_gb`, smallest first."""
    return [(n, t) for n, t in sorted_tiers(tiers, include_cpu=False) if vram_load(need_gb, t["vram"]) <= 1.0]
