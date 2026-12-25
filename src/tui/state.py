from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from src.sizing import USABLE_VRAM_FRACTION, estimate_gguf_vram, fitting_tiers, sorted_tiers, tier_cost, vram_load
from src.engines import DEFAULT_ENGINE, Engine, get_engine
from src.providers import (
    DEFAULT_CTX_LABEL,
    DEFAULT_DOCKER_IMAGE,
    PROVIDERS,
    get_config_path,
    get_provider_config_path,
    load_config,
    load_default_provider,
    load_provider_config,
    save_config,
    save_default_provider,
    save_provider_config,
)

DEFAULT_PRESET_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_PRESET_GPU = "T4"
DEFAULT_PRESET_TIMEOUT = "4h"
DEFAULT_PRESET_CACHE = "turbo4"


@dataclass(frozen=True)
class ProviderStatus:
    name: str
    display_name: str
    cli_found: bool
    authenticated: bool
    config_path: str
    install_hint: str

    @property
    def ready(self) -> bool:
        return self.cli_found and self.authenticated

    @property
    def badge(self) -> str:
        return f"[{self.name}: OK]" if self.ready else f"[{self.name}: SETUP]"


def get_provider_status(provider_name: str) -> ProviderStatus:
    provider = PROVIDERS[provider_name]
    cli_found = provider.info.find_cli() is not None
    authenticated = False
    if cli_found:
        if provider_name == "modal":
            token_json = os.path.expanduser("~/.modal/token.json")
            token_toml = os.path.expanduser("~/.modal.toml")
            authenticated = (
                os.path.exists(token_json)
                or os.path.exists(token_toml)
                or bool(os.environ.get("MODAL_TOKEN_ID"))
            )
        elif provider_name == "kaggle":
            authenticated = provider._has_credentials()
        else:
            # google-colab-cli manages OAuth2/ADC on first call
            authenticated = True
    return ProviderStatus(
        name=provider_name,
        display_name=provider.info.display_name,
        cli_found=cli_found,
        authenticated=authenticated,
        config_path=str(get_provider_config_path(provider_name)),
        install_hint=provider.info.install_hint,
    )


def get_all_provider_statuses() -> list[ProviderStatus]:
    return [get_provider_status(name) for name in PROVIDERS]


def get_active_provider_name() -> str:
    saved = load_default_provider()
    if saved in PROVIDERS:
        return saved
    for status in get_all_provider_statuses():
        if status.ready:
            return status.name
    return next(iter(PROVIDERS))


def get_presets() -> list[dict[str, Any]]:
    cfg = load_config()
    presets = cfg.get("presets")
    if isinstance(presets, list) and presets:
        return [p for p in presets if isinstance(p, dict) and p.get("model_id")]
    return [
        {
            "model_id": DEFAULT_PRESET_MODEL,
            "gpu": DEFAULT_PRESET_GPU,
            "timeout": DEFAULT_PRESET_TIMEOUT,
            "cache": DEFAULT_PRESET_CACHE,
        }
    ]


def save_preset(preset: dict[str, Any]) -> None:
    cfg = load_config()
    raw = cfg.get("presets")
    presets = [p for p in raw if isinstance(p, dict) and p.get("model_id")] if isinstance(raw, list) else []
    mid = str(preset.get("model_id", ""))
    if not any(str(p.get("model_id", "")) == mid for p in presets):
        presets.append(preset)
    cfg["presets"] = presets
    save_config(cfg)


def remove_preset(model_id: str) -> bool:
    """Remove a model from saved favorites. Returns True if removed."""
    cfg = load_config()
    raw = cfg.get("presets")
    presets = [p for p in raw if isinstance(p, dict) and p.get("model_id")] if isinstance(raw, list) else []
    remaining = [p for p in presets if str(p.get("model_id", "")) != model_id]
    if len(remaining) == len(presets):
        return False
    cfg["presets"] = remaining
    save_config(cfg)
    return True


def get_hf_token() -> str:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or str(load_config().get("hf_token", ""))
    )


def get_max_params_b() -> float:
    raw = load_config().get("max_params_b", 60.0)
    try:
        val = float(raw)
        return val if val > 0 else 60.0
    except (TypeError, ValueError):
        return 60.0


def _get_int_setting(key: str, default: int, minimum: int = 1) -> int:
    try:
        val = int(load_config().get(key, default))
        return val if val >= minimum else default
    except (TypeError, ValueError):
        return default


def get_page_size() -> int:
    """How many trending models each fetch / 'Load more' adds."""
    return _get_int_setting("trending_page_size", 5)


def get_max_age_days() -> int:
    """Only models updated within this many days are listed."""
    return _get_int_setting("trending_max_age_days", 60)


def save_fetch_settings(
    max_params_b: float | None = None,
    page_size: int | None = None,
    max_age_days: int | None = None,
) -> None:
    cfg = load_config()
    if max_params_b is not None and max_params_b > 0:
        cfg["max_params_b"] = max_params_b
    if page_size is not None and page_size > 0:
        cfg["trending_page_size"] = page_size
    if max_age_days is not None and max_age_days > 0:
        cfg["trending_max_age_days"] = max_age_days
    save_config(cfg)


def _set_or_pop(cfg: dict[str, Any], key: str, value: str) -> None:
    if value:
        cfg[key] = value
    else:
        cfg.pop(key, None)


def get_active_engine() -> Engine:
    """The engine selected in the config (llama.cpp unless changed in Settings)."""
    cfg = load_config()
    return get_engine(
        str(cfg.get("engine", "")) or DEFAULT_ENGINE,
        cmd=str(cfg.get("engine_cmd", "")),
        health_path=str(cfg.get("engine_health", "")),
    )


def save_global_settings(
    default_provider: str,
    hf_token: str | None = None,
    max_params_b: float | None = None,
    page_size: int | None = None,
    max_age_days: int | None = None,
    docker_image: str | None = None,
    engine: str | None = None,
    engine_cmd: str | None = None,
    engine_health: str | None = None,
    ctx_size: str | None = None,
    extra_args: str | None = None,
) -> None:
    if default_provider in PROVIDERS:
        save_default_provider(default_provider)
    cfg = load_config()
    if hf_token is not None:
        _set_or_pop(cfg, "hf_token", hf_token.strip())
    if max_params_b is not None and max_params_b > 0:
        cfg["max_params_b"] = max_params_b
    if page_size is not None and page_size > 0:
        cfg["trending_page_size"] = page_size
    if max_age_days is not None and max_age_days > 0:
        cfg["trending_max_age_days"] = max_age_days
    if docker_image is not None:
        effective_engine = engine if engine is not None else str(cfg.get("engine", ""))
        is_default = docker_image.strip() == DEFAULT_DOCKER_IMAGE and effective_engine in ("", DEFAULT_ENGINE)
        if docker_image.strip() and not is_default:
            cfg["docker_image"] = docker_image.strip()
        else:
            cfg.pop("docker_image", None)
    if engine is not None:
        _set_or_pop(cfg, "engine", engine.strip() if engine.strip() != DEFAULT_ENGINE else "")
    if engine_cmd is not None:
        _set_or_pop(cfg, "engine_cmd", engine_cmd.strip())
    if engine_health is not None:
        _set_or_pop(cfg, "engine_health", engine_health.strip())
    if ctx_size is not None:
        _set_or_pop(cfg, "ctx_size", ctx_size.strip() if ctx_size.strip() != DEFAULT_CTX_LABEL else "")
    if extra_args is not None:
        _set_or_pop(cfg, "extra_args", extra_args.strip())
    save_config(cfg)


def redact_argv(argv: list[str]) -> list[str]:
    """Return a copy of argv with secret flag values replaced by '<redacted>'."""
    secret_flags = {"--hf-token", "--api-key"}
    safe = list(argv)
    for idx, token in enumerate(safe[:-1]):
        if token in secret_flags:
            safe[idx + 1] = "<redacted>"
    return safe


def machine_choices(provider_name: str, include_cpu: bool = False) -> list[str]:
    """Machines of `provider_name` for the list's left/right switch (smallest first).

    CPU is never picked automatically; with `include_cpu` it is the last stop of the manual cycle.
    """
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    names = [name for name, _ in sorted_tiers(tiers, include_cpu=False)]
    return [*names, "CPU"] if include_cpu and "CPU" in tiers else names


def effective_machine(provider_name: str, preset: dict[str, Any], ctx_size: int) -> str:
    """Machine a preset runs on for this provider.

    The preset's own GPU is kept only if the provider offers it *and* the model fits there
    (the preset heuristic ignores context size, so a 9B on a T4 can overflow at 220k).
    Otherwise pick the cheapest machine of the provider that fits, or its largest one.
    """
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    gpu = str(preset.get("gpu", ""))
    params_b = preset.get("params_b")
    need = estimate_gguf_vram(params_b, ctx_size, str(preset.get("cache", "turbo4"))) if params_b is not None else None
    if gpu in tiers and (need is None or vram_load(need, tiers[gpu]["vram"]) <= 1.0):
        return gpu
    choices = machine_choices(provider_name)
    if need is not None and (fit := fitting_tiers(tiers, need)):
        return fit[0][0]
    return choices[-1] if choices else gpu


def machine_label(provider_name: str, machine: str) -> str:
    """Display name with VRAM, so variants of one GPU read apart: "A100 40G" vs "A100 80G"."""
    tier = PROVIDERS[provider_name].info.gpu_tiers.get(machine)
    base = machine.split("-")[0]
    gpus = tier.get("gpus", 1) if tier else 1
    if machine == "CPU":
        return f"CPU {tier['vram']:g}G RAM" if tier else machine
    prefix = f"{gpus}×" if gpus > 1 else ""
    return f"{prefix}{base} {tier['vram']:g}G" if tier else machine


def fit_life(provider_name: str, machine: str, params_b: float | None, ctx_size: int, cache: str) -> tuple[float | None, str]:
    """Safe-run "life" of a model on a machine: (load ratio, colored bar).

    Bar = headroom left (full = lots of room, empty = no room); text = "GB needed/GB usable" (85% of the VRAM).
    Green = comfortable, yellow = tight, red = will not fit (needs more than 85% of the VRAM).
    Unknown size -> (None, dim placeholder).
    """
    tier = PROVIDERS[provider_name].info.gpu_tiers.get(machine)
    if params_b is None or not tier:
        return None, "[dim]·····  ?      [/]"
    need_gb = estimate_gguf_vram(params_b, ctx_size, cache)
    load = vram_load(need_gb, tier["vram"])
    filled = max(0, min(5, round((1 - min(load, 1.0)) * 5)))  # life left: full bar = lots of headroom
    color = "#3fa36a" if load <= 0.7 else "#d4a72c" if load <= 1.0 else "#d4574c"
    usable_gb = tier["vram"] * USABLE_VRAM_FRACTION
    label = f"{need_gb:.0f}/{usable_gb:.0f}G"  # GB needed / GB usable (85% of the machine's VRAM)
    return load, f"[{color}]{'█' * filled}{'░' * (5 - filled)}[/] {label:<7s}"


VALUE_FAIR_RATIO = 1.6  # up to this multiple of the cheapest fitting machine is "ok"


def cost_benefit(provider_name: str, machine: str, params_b: float | None, ctx_size: int, cache: str) -> tuple[str, str]:
    """Cost-benefit of `machine` for a model, relative to the provider's other machines.

    A machine can fit and still be a poor deal. Among the machines that fit, the cheapest is the
    reference: "best" is that one (or equal cost), "ok" costs up to 1.6x more, "pricey" more than that.
    Returns (label, colored text padded to 12 columns).
    """
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    tier = tiers.get(machine)
    if machine == "CPU":
        return "cpu", "[#d4a72c]⚠ CPU slow   [/]"
    if params_b is None or not tier:
        return "unknown", "[dim]?           [/]"
    need = estimate_gguf_vram(params_b, ctx_size, cache)
    if vram_load(need, tier["vram"]) > 1.0:
        return "nofit", "[dim]—           [/]"  # fit is the FIT column's job; value only ranks machines that fit
    fitting = [tier_cost(t) for _, t in fitting_tiers(tiers, need)]
    cheapest = min(fitting) if fitting else 0.0
    cost = tier_cost(tier)
    ratio = 1.0 if cost <= cheapest else (cost / cheapest if cheapest > 0 else float("inf"))
    if ratio <= 1.05:
        return "best", "[#3fa36a]★ best       [/]"
    suffix = f"{ratio:.1f}x" if ratio != float("inf") else "paid"
    if ratio <= VALUE_FAIR_RATIO:
        return "ok", f"[#8fa396]● ok {suffix:<6s}[/]"
    return "pricey", f"[#d4a72c]▲ pricey {suffix:<4s}[/]"


def estimate_preset_cost(provider_name: str, gpu_tier: str, timeout_label: str = "4h") -> str:
    info = PROVIDERS[provider_name].info
    tier = info.gpu_tiers.get(gpu_tier, {})
    hours = 4.0
    raw = timeout_label.strip().lower()
    try:
        if raw.endswith("d"):
            hours = int(raw[:-1]) * 24.0
        elif raw.endswith("h"):
            hours = float(raw[:-1])
        elif raw.endswith("m"):
            hours = int(raw[:-1]) / 60.0
    except ValueError:
        hours = 4.0

    if info.cost_unit == "cu":
        rate = float(tier.get("cu_per_hour", 0.0))
        return f"~{rate:.1f} CU/h (~{rate * hours:.1f} CU est.)"
    if info.cost_unit == "free":
        # shows the consumption too: free, but it spends the weekly quota
        left = getattr(PROVIDERS[provider_name], "cached_quota", lambda: None)()
        suffix = f" of {left['remaining']:.1f}h GPU left" if left else " of weekly quota"
        return f"free · up to {hours:g}h{suffix}"
    rate = float(tier.get("cost_per_hour", 0.0))
    return f"${rate:.2f}/h (${rate * hours:.2f} max)"


def parse_slash_command(raw: str) -> tuple[str, str]:
    """Parse a slash command like '/provider colab' -> ('provider', 'colab')."""
    text = raw.strip()
    if text.startswith(("/", ":")):
        text = text[1:].strip()
    if not text:
        return "", ""
    parts = text.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    return cmd, arg


def build_run_argv(
    provider_name: str,
    model_id: str,
    gpu: str = DEFAULT_PRESET_GPU,
    timeout: str = DEFAULT_PRESET_TIMEOUT,
    cache: str = DEFAULT_PRESET_CACHE,
    gguf_filename: str = "",
    ctx_size: str = "",
    api_key: str = "",
    hf_token: str = "",
    with_cache: bool = True,
) -> list[str]:
    model_spec = f"{model_id}:{gguf_filename}" if gguf_filename else model_id
    cmd = [
        "modserve",
        "run",
        "--provider",
        provider_name,
        "--gguf-model",
        model_spec,
        "--gpu",
        gpu,
        "--timeout",
        timeout,
        "--yes",
    ]
    if ctx_size:  # empty -> CLI uses the configured default
        cmd += ["--ctx-size", ctx_size]
    if with_cache:
        cmd += ["--cache-type-k", cache, "--cache-type-v", cache]
    if api_key:
        cmd += ["--api-key", api_key]
    if hf_token:
        cmd += ["--hf-token", hf_token]
    return cmd


_PARAMS_B_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/])")


def parse_params_b(model_id: str) -> float | None:
    """Extract parameter count in billions from a Hugging Face repo id (e.g. '7B' -> 7.0)."""
    match = _PARAMS_B_RE.search(model_id)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


MIN_RESULTS = 30  # a fetch / "Load more" always asks for at least this many models


def gpu_for_params_b(params_b: float | None) -> str:
    """Pick a conservative default GPU tier for a model's parameter count."""
    if params_b is None or params_b <= 14:
        return "T4"
    if params_b <= 24:
        return "L4"
    if params_b <= 40:
        return "A100"
    return "A100-80GB"


def fetch_trending_gguf_presets(
    max_params_b: float = 60.0,
    limit: int = 5,
    search: str = "",
    max_age_days: int = 60,
    model_format: str = "gguf",
) -> list[dict[str, Any]]:
    """Fetch trending Hugging Face models (of `model_format`, or any text-generation model if empty) up to `max_params_b` B updated within `max_age_days`."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=get_hf_token() or None)
        kwargs: dict[str, Any] = {
            "sort": "trending_score",
            "limit": max(limit * 10, 300),  # search/age/size filters drop most hits; look deeper
        }
        if model_format:
            kwargs["filter"] = model_format
        else:
            kwargs["pipeline_tag"] = "text-generation"
        if search.strip():
            kwargs["search"] = search.strip()
        models = api.list_models(**kwargs)
    except Exception:
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days) if max_age_days > 0 else None
    presets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in models:
        model_id = getattr(m, "id", "") or ""
        if not model_id or model_id in seen:
            continue
        ts = getattr(m, "last_modified", None) or getattr(m, "created_at", None)
        if cutoff is not None and isinstance(ts, datetime):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts < cutoff:
                continue
        params_b = parse_params_b(model_id)
        if params_b is None or params_b > max_params_b:
            continue
        seen.add(model_id)
        presets.append({
            "model_id": model_id,
            "gpu": gpu_for_params_b(params_b),
            "timeout": DEFAULT_PRESET_TIMEOUT,
            "cache": DEFAULT_PRESET_CACHE,
            "params_b": params_b,
        })
        if len(presets) >= limit:
            break
    return presets


__all__ = [
    "ProviderStatus",
    "build_run_argv",
    "estimate_preset_cost",
    "fetch_trending_gguf_presets",
    "get_active_provider_name",
    "get_all_provider_statuses",
    "get_config_path",
    "cost_benefit",
    "fit_life",
    "get_hf_token",
    "effective_machine",
    "MIN_RESULTS",
    "machine_choices",
    "machine_label",
    "get_max_params_b",
    "get_presets",
    "get_provider_status",
    "gpu_for_params_b",
    "load_provider_config",
    "parse_params_b",
    "parse_slash_command",
    "redact_argv",
    "remove_preset",
    "save_global_settings",
    "save_preset",
    "save_provider_config",
]


_BALANCE_RE = re.compile(r"Current balance:\s*([\d.,]+)\s*compute units", re.IGNORECASE)


def parse_colab_balance(output: str) -> str:
    """Extract e.g. '391.78 CU' from `colab usage` output ('' if not found)."""
    match = _BALANCE_RE.search(output)
    return f"{match.group(1)} CU" if match else ""


def _fetch_modal_spend() -> str:
    """Month-to-date spend via Modal's official billing API (uses the CLI's own token)."""
    try:
        from modal.billing import workspace_billing_report

        now = datetime.now(timezone.utc)
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        items = workspace_billing_report(start=start, end=now, resolution="d")
        return f"${sum(float(i['cost']) for i in items):.2f} this month"
    except Exception:
        return ""


def fetch_provider_balance(name: str) -> dict[str, str]:
    """Best-effort money info for a provider: {'spent': ..., 'balance': ...}.

    A key is present only when the provider lets us query it (otherwise hidden):
    Modal -> spent only (no wallet API); Colab -> balance only (no spend history).
    """
    if name == "modal":
        spent = _fetch_modal_spend()
        return {"spent": spent} if spent else {}
    if name == "colab":
        try:
            result = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return {}
        bal = parse_colab_balance((result.stdout or "") + (result.stderr or ""))
        return {"balance": bal} if bal else {}
    if name == "kaggle":
        from src.providers.kaggle import reset_in

        quota = PROVIDERS["kaggle"].quota()
        if not quota:
            return {"balance": "~30h GPU/wk"}
        # same shape as the other providers: amber "spent", green "balance"
        resets = reset_in(quota["refresh_at"])
        return {
            "spent": f"{quota['used']:.1f}h this week",
            "balance": f"{quota['remaining']:.1f}h GPU" + (f" · resets in {resets}" if resets else ""),
        }
    return {}
