from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src import preflight
from src.cli import (
    AUTO_CACHE_TYPE as DEFAULT_PRESET_CACHE,
    DEFAULT_GPU as DEFAULT_PRESET_GPU,
    DEFAULT_MODEL_ID as DEFAULT_PRESET_MODEL,
    DEFAULT_TIMEOUT as DEFAULT_PRESET_TIMEOUT,
    parse_duration,
)
from src.agents import normalize_base_url, redact_argv  # noqa: F401  (one implementation of each: the core's)
from src.sizing import FIT_COMFORT, GGUF_VRAM_GB_PER_BILLION_PARAMS, USABLE_VRAM_FRACTION, estimate_gguf_vram, fitting_tiers, sorted_tiers, tier_cost, tier_price, vram_load
from src.engines import DEFAULT_ENGINE, Engine, get_engine
from src.providers import (
    DEFAULT_CTX_LABEL,
    DEFAULT_DOCKER_IMAGE,
    PROVIDERS,
    _atomic_write_json,
    get_config_dir,
    get_config_path,
    get_provider_config_path,
    load_config,
    load_default_provider,
    load_provider_config,
    save_config,
    save_default_provider,
    save_provider_config,
)

TIMEOUT_STEPS = ("30m", "1h", "2h", "4h", "8h", "12h", "24h")


def clamp_timeout(current: str, provider: str = "") -> str:
    """Clamp `current` to the maximum timeout allowed by `provider` (falling back to the default if invalid)."""
    cap = PROVIDERS[provider or "modal"].info.max_timeout_secs
    try:
        secs = parse_duration(current)
    except ValueError:
        current = DEFAULT_PRESET_TIMEOUT
        secs = parse_duration(current)
    if secs <= cap:
        return current
    if cap % 3600 == 0:
        return f"{cap // 3600}h"
    if cap % 60 == 0:
        return f"{cap // 60}m"
    return f"{cap}s"


def step_timeout(current: str, step: int, provider: str = "") -> str:
    """The next/previous session timeout offered for `provider` (clamped at both ends)."""
    info = PROVIDERS[provider or "modal"].info
    cap = info.max_timeout_secs
    try:
        secs = parse_duration(current)
    except ValueError:
        secs = parse_duration(DEFAULT_PRESET_TIMEOUT)
    choices = [t for t in TIMEOUT_STEPS if parse_duration(t) <= cap]
    if step > 0:
        return next((t for t in choices if parse_duration(t) > secs), choices[-1])
    return next((t for t in reversed(choices) if parse_duration(t) < secs), choices[0])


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
            from src.providers.modal import has_modal_credentials

            authenticated = has_modal_credentials()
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


def saved_presets() -> list[dict[str, Any]]:
    """The user's favorites only (no built-in placeholder: it has no GGUF data and would show as a phantom ★)."""
    raw = load_config().get("presets")
    return [p for p in raw if isinstance(p, dict) and p.get("model_id")] if isinstance(raw, list) else []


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


_PRESETS_LOCK = threading.RLock()  # favorites are rewritten from the UI thread and from workers


def _saved_list(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw = cfg.get("presets")
    return [p for p in raw if isinstance(p, dict) and p.get("model_id")] if isinstance(raw, list) else []


def save_preset(preset: dict[str, Any]) -> None:
    with _PRESETS_LOCK:
        cfg = load_config()
        presets = _saved_list(cfg)
        mid = str(preset.get("model_id", ""))
        if not any(str(p.get("model_id", "")) == mid for p in presets):
            presets.append(preset)
        cfg["presets"] = presets
        save_config(cfg)


def update_preset_hints(model_id: str, hints: dict[str, Any]) -> bool:
    """Merge listing hints (arch, quants, ...) into a saved favorite; keeps the user's own settings."""
    with _PRESETS_LOCK:
        cfg = load_config()
        presets = _saved_list(cfg)
        changed = False
        for p in presets:
            if str(p.get("model_id", "")) == model_id:
                for key, value in hints.items():
                    if key == "params_b" and not value:
                        continue
                    if p.get(key) != value:
                        p[key] = value
                        changed = True
        if changed:
            cfg["presets"] = presets
            save_config(cfg)
        return changed


def fetch_repo_hints(model_id: str, token: str | None = None) -> dict[str, Any]:
    """Listing-style hints for one repo (a single request); {} when unavailable."""
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token or None).model_info(model_id, expand=["gguf", "siblings"], timeout=20)
        return repo_hints(info)
    except Exception:
        return {}


_LAST_LAUNCH_KEYS = (
    "model_id", "gguf_filename", "file_gb",
    "dflash", "dflash_file", "dflash_gb",
    "gpu", "timeout", "cache", "kv_profile", "ctx_size", "image",
    "params_b", "arch", "ctx_len", "quants", "n_files", "likes", "downloads",
)


def save_last_launch(provider_name: str, preset: dict[str, Any]) -> None:
    """Persist the last confirmed launch in config.json without secrets or transient flags."""
    model_id = str(preset.get("model_id") or "").strip()
    if not model_id:
        return
    entry: dict[str, Any] = {k: preset[k] for k in _LAST_LAUNCH_KEYS if preset.get(k) not in (None, "")}
    entry["model_id"] = model_id
    if provider_name in PROVIDERS:
        entry["provider"] = provider_name
    with _PRESETS_LOCK:
        cfg = load_config()
        cfg["last_launch"] = entry
        save_config(cfg)


def get_last_launch() -> dict[str, Any] | None:
    """Return the last confirmed launch (filtered through `_LAST_LAUNCH_KEYS`), or None."""
    raw = load_config().get("last_launch")
    if not isinstance(raw, dict) or not str(raw.get("model_id") or "").strip():
        return None
    entry = {k: raw[k] for k in _LAST_LAUNCH_KEYS if raw.get(k) not in (None, "")}
    provider = str(raw.get("provider") or "").strip().lower()
    if provider:
        entry["provider"] = provider
    return entry


def resolve_last_launch(
    saved: dict[str, Any],
    active_provider: str,
    statuses: list[ProviderStatus] | None = None,
) -> tuple[str, dict[str, Any], list[str]]:
    """Resolve a saved launch to a usable (provider, preset, warnings), falling back like a saved preset."""
    preset = dict(saved)
    notes: list[str] = []
    saved_provider = str(preset.get("provider") or "").strip().lower()
    if statuses is None:
        statuses = get_all_provider_statuses()
    ready_by_name = {s.name: bool(s.ready) for s in statuses}

    if saved_provider in PROVIDERS and ready_by_name.get(saved_provider):
        provider = saved_provider
    else:
        ready_fallback = (
            active_provider
            if active_provider in PROVIDERS and ready_by_name.get(active_provider)
            else next((s.name for s in statuses if s.ready and s.name in PROVIDERS), "")
        )
        if saved_provider not in PROVIDERS:
            provider = ready_fallback or (active_provider if active_provider in PROVIDERS else next(iter(PROVIDERS)))
            notes.append(f"Saved provider {saved_provider!r} is unavailable; using {provider}.")
        elif ready_fallback and ready_fallback != saved_provider:
            provider = ready_fallback
            notes.append(f"{saved_provider} is not connected; falling back to {provider}.")
        else:
            provider = active_provider if active_provider in PROVIDERS else saved_provider
            notes.append(f"{saved_provider} is not connected; connect it with c before launching.")
    preset["provider"] = provider

    saved_gpu = str(preset.get("gpu") or "")
    tiers = PROVIDERS[provider].info.gpu_tiers
    if saved_gpu not in tiers or provider != saved_provider:
        fallback_gpu = effective_machine(provider, preset, effective_ctx(preset))
        if saved_gpu and saved_gpu not in tiers:
            notes.append(f"Machine {saved_gpu!r} is unavailable on {provider}; using {machine_label(provider, fallback_gpu)}.")
        elif provider != saved_provider and fallback_gpu != saved_gpu:
            notes.append(f"Using {machine_label(provider, fallback_gpu)} on {provider}.")
        preset["gpu"] = fallback_gpu

    if preset.get("timeout") and PROVIDERS[provider].info.enforces_timeout:
        preset["timeout"] = clamp_timeout(str(preset["timeout"]), provider)
    return provider, preset, notes


def remove_preset(model_id: str) -> bool:
    """Remove a model from saved favorites. Returns True if removed."""
    with _PRESETS_LOCK:
        cfg = load_config()
        presets = _saved_list(cfg)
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


AGE_STEPS = (7, 30, 60, 90, 180, 365)  # days since last update; /days accepts any positive value
LIKES_STEPS = (0, 10, 50, 100, 500)  # minimum likes (0 = any)
DOWNLOADS_STEPS = (0, 1_000, 10_000, 100_000)  # minimum downloads (0 = any)


def get_min_likes() -> int:
    """Only models with at least this many likes are listed (0 = any)."""
    return _get_int_setting("trending_min_likes", 0, minimum=0)


def get_min_downloads() -> int:
    """Only models with at least this many downloads are listed (0 = any)."""
    return _get_int_setting("trending_min_downloads", 0, minimum=0)


def step_filter_value(current: int, steps: tuple[int, ...], step: int) -> int:
    """Move one stop along `steps`, keeping a custom value set via slash command reachable."""
    choices = sorted({*steps, current})
    return choices[max(0, min(len(choices) - 1, choices.index(current) + step))]


def fmt_count(value: int, zero: str = "0") -> str:
    """Compact count for labels and detail lines: 0 -> `zero`, 1000 -> '1k', 1500 -> '1.5k', 1000000 -> '1M'."""
    if value <= 0:
        return zero
    if value >= 1_000_000:
        m = value / 1_000_000
        return f"{m:.1f}M".replace(".0M", "M") if m < 10 else f"{m:.0f}M"
    if value >= 1_000:
        k = value / 1_000
        return f"{k:.1f}k".replace(".0k", "k") if k < 10 else f"{k:.0f}k"
    return str(value)


def parse_count_arg(text: str) -> int | None:
    """Parse a non-negative count like '0', 'any', '50', '1k', '10k', '1.5m'. None when invalid."""
    raw = text.strip().lower().replace(",", "").replace("_", "")
    if raw in ("any", "all", "off", "none"):
        return 0
    if not raw:
        return None
    mult = 1
    if raw.endswith("k"):
        mult, raw = 1_000, raw[:-1]
    elif raw.endswith("m"):
        mult, raw = 1_000_000, raw[:-1]
    try:
        val = float(raw) * mult
    except (ValueError, OverflowError):
        return None
    if not (0 <= val < 1e12):
        return None
    return int(val)


_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")


def get_bin_repo() -> str:
    """Private Hugging Face repo where compiled llama-server binaries are cached for Colab/Kaggle."""
    return str(load_config().get("bin_repo") or "").strip()


def save_bin_repo(repo: str) -> bool:
    """Set (or, with "", clear) `bin_repo`. False when `repo` does not look like `user/name`."""
    repo = repo.strip()
    if repo and not _REPO_RE.match(repo):
        return False
    with _PRESETS_LOCK:
        cfg = load_config()
        if repo:
            cfg["bin_repo"] = repo
        else:
            cfg.pop("bin_repo", None)
        save_config(cfg)
    return True


_UI_PREFS = {"ui_auto_stop": "", "ui_order": "trending", "ui_dflash_only": False, "ui_kv_profile": "auto"}


def get_ui_pref(key: str) -> Any:
    return load_config().get(key, _UI_PREFS[key])


def set_ui_pref(key: str, value: Any) -> None:
    """The list remembers its ORDER / DFLASH / KV controls between runs (stored with the other settings)."""
    with _PRESETS_LOCK:
        cfg = load_config()
        if value == _UI_PREFS[key]:
            cfg.pop(key, None)
        else:
            cfg[key] = value
        save_config(cfg)


def modal_cached_models() -> set[str]:
    """Repos already present in the Modal `hf-cache` volume (their weights need no download on a cold start).
    Empty when Modal is not reachable: this is only a hint for the list."""
    try:
        import modal

        entries = modal.Volume.from_name("hf-cache").listdir("/hub")
    except Exception:
        return set()
    found: set[str] = set()
    for entry in entries:
        name = str(getattr(entry, "path", "")).rsplit("/", 1)[-1]
        if name.startswith("models--"):
            parts = name.removeprefix("models--").split("--", 1)
            if len(parts) == 2 and parts[0] and parts[1]:
                found.add(f"{parts[0]}/{parts[1]}")
    return found


def parse_context_arg(text: str) -> int | None | str:
    """`/context_size` argument -> tokens. "128" and "128k" mean 128k tokens (a standard step snaps to its power of
    two: 131072), "1m" 1M, a bare number >= 4096 is taken as tokens. "default"/"reset"/"auto"/"off" -> "reset".
    Anything else -> None (invalid)."""
    raw = text.strip().lower().replace(" ", "")
    if raw in ("default", "reset", "auto", "off", ""):
        return "reset" if raw else None
    try:
        if raw.endswith("m"):
            tokens = int(float(raw[:-1]) * 1024 * 1024)
        elif raw.endswith("k"):
            tokens = int(float(raw[:-1]) * 1024)
        else:
            number = float(raw)
            tokens = int(number * 1024) if number < 4096 else int(number)
    except (ValueError, OverflowError):  # "inf", "1e400", "nan"
        return None
    if tokens < 1024 or tokens > 16 * 1024 * 1024:  # nothing real runs below 1k or above 16M tokens
        return None
    for step in CTX_STEPS:  # 128 -> 131072; an odd value like 100k stays 102400
        if abs(tokens - step) <= step * 0.04:
            return step
    return tokens


def save_default_ctx(tokens: int | None) -> None:
    """Persist the default context for every run (None restores the built-in default)."""
    with _PRESETS_LOCK:
        cfg = load_config()
        if tokens:
            cfg["ctx_size"] = str(tokens)
        else:
            cfg.pop("ctx_size", None)
        save_config(cfg)


def _set_int_or_pop(cfg: dict[str, Any], key: str, value: int | None) -> None:
    if value is None or value < 0:
        return
    if value > 0:
        cfg[key] = value
    else:
        cfg.pop(key, None)


def save_fetch_settings(
    max_params_b: float | None = None,
    page_size: int | None = None,
    max_age_days: int | None = None,
    min_likes: int | None = None,
    min_downloads: int | None = None,
) -> None:
    with _PRESETS_LOCK:
        cfg = load_config()
        if max_params_b is not None and max_params_b > 0:
            cfg["max_params_b"] = max_params_b
        if page_size is not None and page_size > 0:
            cfg["trending_page_size"] = page_size
        if max_age_days is not None and max_age_days > 0:
            cfg["trending_max_age_days"] = max_age_days
        _set_int_or_pop(cfg, "trending_min_likes", min_likes)
        _set_int_or_pop(cfg, "trending_min_downloads", min_downloads)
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
    min_likes: int | None = None,
    min_downloads: int | None = None,
    docker_image: str | None = None,
    engine: str | None = None,
    engine_cmd: str | None = None,
    engine_health: str | None = None,
    ctx_size: str | None = None,
    extra_args: str | None = None,
    gpu_fallback: str | None = None,
) -> None:
    with _PRESETS_LOCK:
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
        _set_int_or_pop(cfg, "trending_min_likes", min_likes)
        _set_int_or_pop(cfg, "trending_min_downloads", min_downloads)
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
        if gpu_fallback is not None:
            cfg["gpu_fallback"] = gpu_fallback.strip() or "auto"
        save_config(cfg)


def machine_choices(provider_name: str, include_cpu: bool = False) -> list[str]:
    """Machines of `provider_name` for the list's left/right switch (smallest first).

    CPU is never picked automatically; with `include_cpu` it is the last stop of the manual cycle.
    """
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    names = [name for name, _ in sorted_tiers(tiers, include_cpu=False)]
    return [*names, "CPU"] if include_cpu and "CPU" in tiers else names


CTX_STEPS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)


def fmt_ctx(tokens: int) -> str:
    if tokens >= 1048576 and tokens % 1048576 == 0:
        return f"{tokens // 1048576}M"
    return f"{tokens // 1024}k" if tokens % 1024 == 0 else f"{round(tokens / 1000)}k"  # 32768 -> 32k, 220000 -> 220k


def model_ctx_limit(preset: dict[str, Any]) -> int | None:
    """The model's own context limit: from the listing's GGUF metadata, else from the opened repo."""
    limit = int(preset.get("ctx_len") or 0)
    if not limit:
        files = _repo_files(str(preset.get("model_id", "")))
        limit = int(getattr(files, "ctx_len", 0) or 0)
    return limit or None


def default_ctx_size() -> int:
    """Configured default context size in tokens, falling back to DEFAULT_CTX_LABEL if malformed."""
    from src.providers import get_default_ctx_size, parse_ctx_size

    try:
        value = parse_ctx_size(get_default_ctx_size())
        return value if value > 0 else parse_ctx_size(DEFAULT_CTX_LABEL)
    except ValueError:
        return parse_ctx_size(DEFAULT_CTX_LABEL)


def effective_ctx(preset: dict[str, Any]) -> int:
    """Context the run uses: the user's choice, else the configured default, never above the model's limit."""
    wanted = int(preset.get("ctx_size") or 0) or default_ctx_size()
    limit = model_ctx_limit(preset)
    return min(wanted, limit) if limit else wanted


def ctx_choices(preset: dict[str, Any]) -> list[int]:
    """Steps up to the model's limit (the limit itself included), ascending."""
    limit = model_ctx_limit(preset)
    steps = [c for c in CTX_STEPS if limit is None or c <= limit]
    if limit and limit not in steps:
        steps.append(limit)
    return sorted(set(steps + [effective_ctx(preset)]))


def step_ctx(preset: dict[str, Any], step: int) -> int:
    """Next lower/higher context (no wrap: the limits are real)."""
    choices = ctx_choices(preset)
    now = effective_ctx(preset)
    if step > 0:
        return next((c for c in choices if c > now), choices[-1])
    return next((c for c in reversed(choices) if c < now), choices[0])


def repo_dims(preset: dict[str, Any]) -> Any:
    """The model's real dimensions (GGUF header) once its repo was opened; None before."""
    files = _repo_files(str(preset.get("model_id", "")))
    return getattr(files, "dims", None)


def preset_need_gb(preset: dict[str, Any], ctx_size: int, cache: str) -> float | None:
    """VRAM from the exact chosen file (+ drafter) when known; None -> callers estimate from parameters."""
    from src.sizing import estimate_vram_from_file_size

    file_gb = float(preset.get("file_gb") or 0)
    if not file_gb:
        return None
    return estimate_vram_from_file_size(file_gb + float(preset.get("dflash_gb") or 0), ctx_size, cache, repo_dims(preset))


# Approximate bits per weight of common GGUF quants: lets the list size a model from its file names
# (hints) before any file sizes were fetched, so a BF16-only repo is not judged as if it were Q4.
BITS_PER_WEIGHT = {
    "F32": 32.0, "BF16": 16.0, "F16": 16.0, "Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5, "Q5_0": 5.5,
    "Q4_K_M": 4.85, "Q4_K_S": 4.6, "Q4_K": 4.8, "Q4_K_XL": 4.9, "Q4_0": 4.5, "IQ4_XS": 4.3, "IQ4_NL": 4.5,
    "Q3_K_M": 3.9, "Q3_K_XL": 4.0, "Q3_K": 3.9, "IQ3_S": 3.5, "IQ3_XXS": 3.1, "Q2_K": 2.6, "Q2_K_XL": 3.0,
    "IQ2_S": 2.5, "IQ2_XS": 2.3, "IQ2_XXS": 2.1, "IQ2_M": 2.7, "IQ1_M": 1.8, "IQ1_S": 1.6,
    "Q8_K_XL": 9.0, "Q6_K_XL": 6.9, "Q5_K_XL": 5.9, "Q3_K_S": 3.5, "Q3_K_L": 4.3, "IQ3_M": 3.7, "IQ3_XS": 3.3,
    "Q4_1": 5.0, "Q5_1": 6.0,
}
_UNKNOWN_BPW = 8.5  # an unrecognised name is sized as a big quant: an underestimate flips "fits" to red later


def bits_per_weight(quant: str) -> float:
    """Bits per weight of a quant tag: the table, else derived from the digit in the name (Q6_* ~ 6.6, IQ3_* ~ 3.6)."""
    import re as _re

    name = quant.upper().removeprefix("UD-")
    if name in BITS_PER_WEIGHT:
        return BITS_PER_WEIGHT[name]
    m = _re.match(r"(?:IQ|Q)(\d)", name)
    return int(m.group(1)) + 0.6 if m else _UNKNOWN_BPW


def hint_quant(quants: list[str]) -> str:
    """The quant the list assumes for a repo, from file names only: the preferred one, else the smallest."""
    from src.gguf_files import PREFERRED_QUANTS

    clean = [q.removeprefix("UD-") for q in quants if q]
    for pref in PREFERRED_QUANTS:
        if pref in clean:
            return pref
    return min(clean, key=lambda q: bits_per_weight(q)) if clean else ""


def hint_need_gb(preset: dict[str, Any], ctx_size: int, cache: str) -> float | None:
    """VRAM estimate from the parameters and the repo's quant names (no file sizes needed); None if unknown."""
    from src.sizing import estimate_vram_from_file_size

    params_b = preset.get("params_b")
    quant = hint_quant(list(preset.get("quants") or []))
    if params_b is None or not quant:
        return None
    return estimate_vram_from_file_size(float(params_b) * bits_per_weight(quant) / 8, ctx_size, cache)


def weights_source(preset: dict[str, Any]) -> tuple[float | None, float, str]:
    """(weights GB, drafter GB, where the number comes from), most exact first:
    the file the user picked > the default quant's size from the repo listing > the quant names x parameters.
    (None, 0, "") when nothing is known (callers fall back to a parameter-count estimate)."""
    from src.gguf_files import default_model_index

    file_gb = float(preset.get("file_gb") or 0)
    drafter = float(preset.get("dflash_gb") or 0)
    if file_gb:
        return file_gb, drafter, "selected file"
    files = _repo_files(str(preset.get("model_id", "")))
    if files is not None and files.models:
        size = files.models[default_model_index(files.models)].size_gb
        if size:
            return size, drafter, "default quant (repo listing)"
    params_b, quant = preset.get("params_b"), hint_quant(list(preset.get("quants") or []))
    if params_b is not None and quant:
        return float(params_b) * bits_per_weight(quant) / 8, drafter, "quant names x parameters (estimate)"
    return None, drafter, ""


def weights_gb(preset: dict[str, Any]) -> float | None:
    """Weights + drafter GB the run loads; None when nothing is known."""
    weights, drafter, _ = weights_source(preset)
    return None if weights is None else weights + drafter


def breakdown_on(
    preset: dict[str, Any], provider_name: str, gpu: str, ctx_size: int, engine_name: str = "llamacpp", kv_types: bool = True,
    use_recommended: bool = False,
) -> Any:
    """The full `FitBreakdown` of `preset` on `gpu` at `ctx_size` with the cache type the run would use
    (None when the machine is unknown). Parameter-only models are estimated and say so in `source`."""
    from src.sizing import fit_breakdown

    tier = PROVIDERS[provider_name].info.gpu_tiers.get(gpu)
    if tier is None:
        return None
    if use_recommended and not preset.get("file_gb"):
        rec = recommended_file(preset, provider_name, gpu, ctx_size, engine_name, kv_types)
        if rec is not None and rec.size_gb:
            preset = {**preset, "file_gb": rec.size_gb}
    cache = ladder_cache(preset, provider_name, gpu, ctx_size, engine_name, kv_types)
    kv = cache if cache != "—" else DEFAULT_PRESET_CACHE
    weights, drafter, source = weights_source(preset)
    if weights is None:
        if preset.get("params_b") is None:
            return None
        weights, source = float(preset["params_b"]) * GGUF_VRAM_GB_PER_BILLION_PARAMS, "parameters x 0.75 GB (estimate)"
    return fit_breakdown(weights, ctx_size, kv, tier["vram"], repo_dims(preset), drafter, source)


def auto_need_gb(preset: dict[str, Any], ctx_size: int, cache: str) -> float | None:
    """VRAM for the model once its files (or at least its quant names) are known; None -> parameters estimate."""
    from src.sizing import estimate_vram_from_file_size

    weights = weights_gb(preset)
    return None if weights is None else estimate_vram_from_file_size(weights, ctx_size, cache, repo_dims(preset))


def preset_image(preset: dict[str, Any], engine_name: str = "llamacpp", provider_name: str = "") -> str:
    """Docker image the run uses; "" for notebook runners (Colab/Kaggle build their own llama.cpp: standard KV types)."""
    from src.providers import DEFAULT_DOCKER_IMAGE, UPSTREAM_CUDA_IMAGE, resolve_docker_image

    if provider_name and provider_name in PROVIDERS and PROVIDERS[provider_name].info.external_runner:
        return ""
    if preset.get("image"):
        return str(preset["image"])  # picked on the Confirm screen
    if preset.get("dflash_file"):
        return UPSTREAM_CUDA_IMAGE  # DFlash-2 needs mainline llama.cpp: no TurboQuant
    image = resolve_docker_image(str(preset.get("model_id", "")), "", str(preset.get("gguf_filename", "")), engine_name) or DEFAULT_DOCKER_IMAGE
    arch = str(preset.get("arch") or "")
    if arch and engine_name == "llamacpp":  # same switch the CLI makes at launch (`_ensure_arch_compatible`)
        from src.compat import check_image_arch, peek_supported_archs

        verdict = check_image_arch(image, str(preset.get("model_id", "")), arch_of=lambda m, t: arch, archs_for=peek_supported_archs)
        if verdict.status == "unsupported" and verdict.alternative:
            return verdict.alternative
    return image


def ladder_cache(preset: dict[str, Any], provider_name: str, gpu: str, ctx_size: int, engine_name: str = "llamacpp", kv_types: bool = True) -> str:
    """The cache type "auto" really runs with on `gpu`: the same rule as the CLI (least aggressive TurboQuant
    type that fits; the image's standard type otherwise). Explicit cache types are only coerced to the image."""
    from src.providers import KV_PROFILES, kv_cache_types_for_image, profile_cache
    from src.sizing import fit_cache

    image = preset_image(preset, engine_name, provider_name) if kv_types else ""
    resolved = resolve_preset_cache(preset, engine_name, kv_types, provider_name, image=image)
    requested = str(preset.get("cache") or DEFAULT_PRESET_CACHE)
    profile = str(preset.get("kv_profile") or "")
    if kv_types and profile in KV_PROFILES and requested in ("auto", ""):  # a profile means "whatever this image has"
        return profile_cache(profile, kv_cache_types_for_image(image))
    if not kv_types or requested not in ("auto", ""):
        return resolved
    weights, tier = weights_gb(preset), PROVIDERS[provider_name].info.gpu_tiers.get(gpu)
    if weights is None or tier is None:
        return resolved
    return fit_cache(weights, ctx_size, tier["vram"], kv_cache_types_for_image(image), repo_dims(preset))[0]


def auto_context(
    preset: dict[str, Any], provider_name: str, gpu: str, base_ctx: int, engine_name: str = "llamacpp", kv_types: bool = True,
    use_recommended: bool = False,
) -> int:
    """The context a run really uses when the user has not chosen one: the largest step <= `base_ctx` (and the
    model's limit) that fits `gpu` with headroom, preferring a milder cache type over a smaller context.
    Returns `base_ctx` unchanged when it already fits. When only tight fits exist it takes the lowest-load context
    >= 32k; when nothing fits at all, that same lowest-load usable context (or `base_ctx` below 32k)."""
    tier = PROVIDERS[provider_name].info.gpu_tiers.get(gpu)
    limit = model_ctx_limit(preset)
    base = min(base_ctx, limit) if limit else base_ctx
    if tier is None:
        return base
    candidates = [base, *[c for c in reversed(ctx_choices({**preset, "ctx_size": base})) if c < base]]

    def verdict(c: int) -> tuple[float | None, str]:
        need, cache = need_on(preset, provider_name, gpu, c, engine_name, kv_types, use_recommended)
        return (vram_load(need, tier["vram"]) if need is not None else None), cache

    verdicts = {c: verdict(c) for c in candidates}
    for rule in (
        lambda load, cache: load is not None and load <= FIT_COMFORT and cache != "turbo2",
        lambda load, cache: load is not None and load <= FIT_COMFORT,
        lambda load, cache: load is not None and load <= 0.95,
    ):
        chosen = next((c for c in candidates if rule(*verdicts[c])), None)
        if chosen is not None:
            return chosen
    # Only a tight fit exists: take the lowest-load context that is still usable (>= 32k), not the largest one.
    tight = [c for c in candidates if verdicts[c][0] is not None and verdicts[c][0] <= 1.0]
    usable_tight = [c for c in tight if c >= 32768]
    if usable_tight:
        return min(usable_tight, key=lambda c: verdicts[c][0])
    if tight:
        return tight[0]
    # Nothing fits: the weights alone leave no room. Keep a usable context (>= 32k) with the lowest load.
    usable = [c for c in candidates if c >= 32768 and verdicts[c][0] is not None]
    return min(usable, key=lambda c: verdicts[c][0]) if usable else base


def file_cache_arg(preset: dict[str, Any], allowed: tuple[str, ...] | list[str], kv_types: bool = True) -> str:
    """The cache argument `file_options` should judge with for `preset`: the shared rule used by the list, the
    file picker and Confirm (a KV profile or an exact cache type is honoured; "auto" walks the image's ladder)."""
    from src.providers import KV_PROFILES, profile_cache

    if not kv_types:
        return "f16"
    requested = str(preset.get("cache") or DEFAULT_PRESET_CACHE)
    profile = str(preset.get("kv_profile") or "")
    if profile in KV_PROFILES and requested in ("auto", ""):
        return profile_cache(profile, allowed)
    return requested


def recommended_file(
    preset: dict[str, Any], provider_name: str, gpu: str, ctx_size: int, engine_name: str = "llamacpp", kv_types: bool = True,
) -> Any:
    """The ★ file the picker pre-selects for `gpu` (best quality that fits with headroom), once the repo's files
    are known; None before that or when nothing fits."""
    from src.providers import kv_cache_types_for_image

    files = _repo_files(str(preset.get("model_id", "")))
    if files is None or not files.models:
        return None
    allowed = kv_cache_types_for_image(preset_image(preset, engine_name, provider_name))
    opts = file_options(files, provider_name, gpu, ctx_size, file_cache_arg(preset, allowed, kv_types), allowed)
    return next((o for o in opts if o.recommended), None)


def need_on(
    preset: dict[str, Any], provider_name: str, gpu: str, ctx_size: int, engine_name: str = "llamacpp", kv_types: bool = True,
    use_recommended: bool = False,
) -> tuple[float | None, str]:
    """(VRAM needed on `gpu`, cache type used) with the same cache rule as the CLI. need is None only when
    neither file/quant data nor a parameter count is known.

    `use_recommended` sizes the file the picker will pre-select for this machine (what the user gets on Enter)
    instead of the repo's default quant; machine *selection* keeps the default quant so "auto" never settles
    for a low-quality file just to fit a small card."""
    if use_recommended and not preset.get("file_gb"):
        rec = recommended_file(preset, provider_name, gpu, ctx_size, engine_name, kv_types)
        if rec is not None and rec.size_gb:
            preset = {**preset, "file_gb": rec.size_gb}
    bd = breakdown_on(preset, provider_name, gpu, ctx_size, engine_name, kv_types)
    if bd is None:
        return None, ladder_cache(preset, provider_name, gpu, ctx_size, engine_name, kv_types)
    return bd.total_gb, ("—" if not kv_types else bd.cache)


def repo_files_state(repo: str) -> str:
    return "ready" if _repo_files(repo) is not None else _REPO_STATE.get(repo, "idle")


def set_repo_files_state(repo: str, state: str) -> None:
    """"waiting" (pause on the row to load) | "fetching" | "failed"; "idle"/ready clears it."""
    if state == "idle":
        _REPO_STATE.pop(repo, None)
    else:
        _REPO_STATE[repo] = state


def resolve_preset_cache(preset: dict[str, Any], engine_name: str = "llamacpp", kv_types: bool = True, provider_name: str = "", image: str | None = None) -> str:
    """KV cache type a preset really runs with: "auto" (or an unsupported type) becomes what its image supports."""
    from src.providers import coerce_cache_type

    if not kv_types:
        return "—"
    if image is None:
        image = preset_image(preset, engine_name, provider_name)
    return coerce_cache_type(str(preset.get("cache") or DEFAULT_PRESET_CACHE), image)


def effective_machine(
    provider_name: str, preset: dict[str, Any], ctx_size: int, need_gb: float | None = None,
    need_fn: Any = None,
) -> str:
    """Machine a preset runs on for this provider ("auto").

    With `need_fn(machine) -> GB` (data-driven, cache type resolved per machine) it is the cheapest machine
    that fits, like `modserve run` without --gpu. Otherwise the preset's own heuristic GPU is kept while the
    parameter estimate fits there. When nothing fits: the provider's largest machine.
    """
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    choices = machine_choices(provider_name)
    if need_fn is not None:
        loads = {n: vram_load(need, t["vram"]) for n, t in sorted_tiers(tiers, include_cpu=False) if (need := need_fn(n)) is not None}
        # Prefer a machine where it fits with headroom (the picker recommends at <= FIT_COMFORT); else any that fits.
        for limit in (FIT_COMFORT, 1.0):
            fits = [n for n, load in loads.items() if load <= limit]
            if fits:
                return min(fits, key=lambda n: (tier_cost(tiers[n]), tiers[n]["rank"]))
        if loads:
            return choices[-1] if choices else str(preset.get("gpu", ""))
    gpu = str(preset.get("gpu", ""))
    params_b = preset.get("params_b")
    if need_gb is not None:
        need = need_gb
    elif params_b is not None:
        need = estimate_gguf_vram(params_b, ctx_size, resolve_preset_cache(preset))
    else:
        need = None
    if gpu in tiers and (need is None or vram_load(need, tiers[gpu]["vram"]) <= 1.0):
        return gpu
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


@dataclass(frozen=True)
class MachineOption:
    """One row of the machine picker: a provider machine judged for one model."""

    name: str
    label: str
    price: str
    load: float | None  # share of usable VRAM the run needs (<=1.0 fits); None = model size unknown
    status: str  # "fits" | "tight" | "too_big" | "unknown"
    recommended: bool = False  # cheapest machine that fits


RECOMMEND_CTX = 65536  # the starred quant is judged at this context when the default is larger


def machine_options(provider_name: str, params_b: float | None, ctx_size: int, cache: str, need_gb: float | None = None) -> list[MachineOption]:
    """Machines of the provider (smallest first) with fit status and the cheapest fitting one flagged."""
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    need = need_gb if need_gb is not None else (estimate_gguf_vram(params_b, ctx_size, cache) if params_b is not None else None)
    rows: list[tuple[str, dict[str, Any], float | None]] = []
    for name, tier in sorted_tiers(tiers, include_cpu=False):
        rows.append((name, tier, vram_load(need, tier["vram"]) if need is not None else None))
    comfortable = [(n, t) for n, t, load in rows if load is not None and load <= FIT_COMFORT]
    fitting = comfortable or [(n, t) for n, t, load in rows if load is not None and load <= 1.0]
    best = min(fitting, key=lambda nt: (tier_cost(nt[1]), nt[1]["rank"]))[0] if fitting else ""
    out: list[MachineOption] = []
    for name, tier, load in rows:
        status = "unknown" if load is None else "fits" if load <= FIT_COMFORT else "tight" if load <= 1.0 else "too_big"
        out.append(MachineOption(name, machine_label(provider_name, name), tier_price(tier), load, status, name == best))
    return out


def fit_life(provider_name: str, machine: str, params_b: float | None, ctx_size: int, cache: str, need_gb: float | None = None) -> tuple[float | None, str]:
    """Safe-run "life" of a model on a machine: (load ratio, colored bar).

    Bar = headroom left (full = lots of room, empty = no room); text = "GB needed/GB usable" (85% of the VRAM).
    Green = comfortable, yellow = tight, red = will not fit (needs more than 85% of the VRAM).
    Unknown size -> (None, dim placeholder).
    """
    tier = PROVIDERS[provider_name].info.gpu_tiers.get(machine)
    if (params_b is None and need_gb is None) or not tier:
        return None, "[dim]·····  ?      [/]"
    if need_gb is None:  # exact file size known -> caller passes it; else estimate from parameters
        need_gb = estimate_gguf_vram(params_b, ctx_size, cache)
    load = vram_load(need_gb, tier["vram"])
    filled = max(0, min(5, round((1 - min(load, 1.0)) * 5)))  # life left: full bar = lots of headroom
    color = "#3fa36a" if load <= FIT_COMFORT else "#d4a72c" if load <= 1.0 else "#d4574c"  # same bands as the verdicts
    usable_gb = tier["vram"] * USABLE_VRAM_FRACTION
    label = f"{need_gb:.0f}/{usable_gb:.0f}G"  # GB needed / GB usable (85% of the machine's VRAM)
    return load, f"[{color}]{'█' * filled}{'░' * (5 - filled)}[/] {label:<7s}"


VALUE_FAIR_RATIO = 1.6  # up to this multiple of the cheapest fitting machine is "ok"


def cost_benefit(provider_name: str, machine: str, params_b: float | None, ctx_size: int, cache: str, need_gb: float | None = None) -> tuple[str, str]:
    """Cost-benefit of `machine` for a model, relative to the provider's other machines.

    A machine can fit and still be a poor deal. Among the machines that fit, the cheapest is the
    reference: "best" is that one (or equal cost), "ok" costs up to 1.6x more, "pricey" more than that.
    Returns (label, colored text padded to 12 columns).
    """
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    tier = tiers.get(machine)
    if machine == "CPU":
        return "cpu", "[#d4a72c]⚠ CPU slow   [/]"
    if (params_b is None and need_gb is None) or not tier:
        return "unknown", "[dim]?           [/]"
    need = need_gb if need_gb is not None else estimate_gguf_vram(params_b, ctx_size, cache)
    if vram_load(need, tier["vram"]) > 1.0:
        return "nofit", "[dim]—           [/]"  # fit is the FIT column's job; value only ranks machines that fit
    if vram_load(need, tier["vram"]) > FIT_COMFORT:
        return "tight", "[#d4a72c]◔ tight      [/]"  # it fits, but with <10% headroom: not a "best" deal
    # Reference = cheapest machine that fits with headroom (what "auto" picks), else any that fits.
    comfortable = [tier_cost(t) for n, t in sorted_tiers(tiers, include_cpu=False) if vram_load(need, t["vram"]) <= FIT_COMFORT]
    fitting = comfortable or [tier_cost(t) for _, t in fitting_tiers(tiers, need)]
    cheapest = min(fitting) if fitting else 0.0
    cost = tier_cost(tier)
    ratio = 1.0 if cost <= cheapest else (cost / cheapest if cheapest > 0 else float("inf"))
    if ratio <= 1.05:
        return "best", "[#3fa36a]★ best       [/]"
    suffix = f"{ratio:.1f}x" if ratio != float("inf") else "paid"
    if ratio <= VALUE_FAIR_RATIO:
        return "ok", f"[#8fa396]● ok {suffix:<6s}[/]"
    return "pricey", f"[#d4a72c]▲ pricey {suffix:<4s}[/]"


def estimate_preset_cost(provider_name: str, gpu_tier: str, timeout_label: str = DEFAULT_PRESET_TIMEOUT) -> str:
    info = PROVIDERS[provider_name].info
    tier = info.gpu_tiers.get(gpu_tier, {})
    try:
        hours = parse_duration(timeout_label) / 3600.0
    except ValueError:
        hours = parse_duration(DEFAULT_PRESET_TIMEOUT) / 3600.0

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
    dflash_file: str = "",
    force: bool = False,
    kv_profile: str = "",
    session: str = "",
    image: str = "",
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
    if session:
        cmd += ["--session", session]
    if ctx_size:  # empty -> CLI uses the configured default
        cmd += ["--ctx-size", ctx_size]
    if with_cache:
        cmd += ["--cache-type-k", cache, "--cache-type-v", cache]
    if api_key:
        cmd += ["--api-key", api_key]
    if hf_token:
        cmd += ["--hf-token", hf_token]
    if kv_profile and kv_profile != "auto":
        cmd += ["--kv-profile", kv_profile]  # the CLI resolves it against the image it ends up using
    if force:  # the user confirmed twice despite a red "does not fit": the CLI must not refuse it again
        cmd += ["--force"]
    external = provider_name in PROVIDERS and PROVIDERS[provider_name].info.external_runner
    if image and not external and not dflash_file:
        cmd += ["--image", image]
    if dflash_file:
        # DFlash-2 needs mainline llama.cpp and is text-only; the options come from the shared core.
        from src.gguf_files import dflash_run_options
        from src.providers import UPSTREAM_CUDA_IMAGE, get_extra_args

        opts = dflash_run_options(model_id, dflash_file)
        extra = f"{get_extra_args()} {opts['extra_args']}".strip()
        cmd += [
            "--dflash-model", str(opts["dflash_model"]),
            "--spec-type", str(opts["spec_type"]),
            "--spec-draft-n-max", str(opts["spec_draft_n_max"]),
            f"--extra-args={extra}",  # one token: the value itself starts with "--"
        ]
        if not external:
            cmd += ["--image", image or UPSTREAM_CUDA_IMAGE]  # notebook runners build llama.cpp themselves: no Docker image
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


def repo_hints(model: Any) -> dict[str, Any]:
    """What a Hub listing entry already tells us about a GGUF repo (no extra request).

    Keys: arch, ctx_len, params_b (real, from GGUF metadata), quants (tags found in file names),
    dflash (a DFlash drafter file exists), n_files, likes, downloads. Missing data -> missing keys.
    """
    from src.gguf_files import group_repo_files

    hints: dict[str, Any] = {}
    gguf = getattr(model, "gguf", None)
    if isinstance(gguf, dict):
        if gguf.get("architecture"):
            hints["arch"] = str(gguf["architecture"])
        if gguf.get("context_length"):
            hints["ctx_len"] = int(gguf["context_length"])
        if gguf.get("total") and float(gguf["total"]) >= 1e8:  # a tiny/odd total (e.g. a LoRA) is not a parameter count
            hints["params_b"] = round(float(gguf["total"]) / 1e9, 1)
    for attr in ("likes", "downloads"):
        val = getattr(model, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            hints[attr] = int(val)
    siblings = getattr(model, "siblings", None)
    if siblings:
        grouped = group_repo_files([(getattr(sb, "rfilename", ""), 0) for sb in siblings])
        hints["quants"] = [c.quant or c.short for c in grouped.models]
        hints["n_files"] = len(grouped.models)
        hints["dflash"] = bool(grouped.models) and any("dflash" in c.filename.lower() for c in grouped.drafters)  # a drafter-only repo is not a model with a drafter
    return hints


_REPO_LOCK = threading.Lock()
_REPO_STATE: dict[str, str] = {}  # repo -> waiting | fetching | failed
_REPO_FILES: dict[str, Any] = {}  # repo -> RepoGgufs (with sizes), filled lazily, one request per repo
_REPO_INFLIGHT: dict[str, threading.Event] = {}  # repo -> event set when the request in flight ends


def _repo_files(repo: str) -> Any:
    """"Lock-guarded read of the repo-file cache (safe from UI and worker threads)."""
    with _REPO_LOCK:
        return _REPO_FILES.get(repo)


def cached_repo_files(repo: str) -> Any:
    return _repo_files(repo)


def load_repo_files(repo: str, token: str | None = None, fetch: Any = None) -> Any:
    """RepoGgufs with exact sizes for `repo` (one `model_info` request, then cached); None if unavailable.
    Concurrent callers for the same repo (list prefetch + file picker) share the single request."""
    with _REPO_LOCK:
        if repo in _REPO_FILES:
            return _REPO_FILES[repo]
        event = _REPO_INFLIGHT.get(repo)
        leader = event is None
        if leader:
            event = threading.Event()
            _REPO_INFLIGHT[repo] = event
    if not leader:
        event.wait()
        return _repo_files(repo)
    try:
        if fetch is None:
            from src.gguf_files import list_repo_ggufs as fetch
        result = fetch(repo, token)
        if result is not None:
            with _REPO_LOCK:
                _REPO_FILES[repo] = result
        return result
    finally:
        with _REPO_LOCK:
            _REPO_INFLIGHT.pop(repo, None)
            event.set()


@dataclass(frozen=True)
class FileOption:
    """One quant file of a repo judged against a machine."""

    filename: str
    quant: str
    label: str
    size_gb: float
    load: float | None
    status: str  # "fits" | "tight" | "too_big" | "unknown"
    recommended: bool = False
    cache: str = ""  # KV cache type the verdict assumes (what "auto" resolves to for this file)


def file_options(repo_files: Any, provider_name: str, machine: str, ctx_size: int, cache: str, allowed: Any = None, extra_gb: float = 0.0) -> list[FileOption]:
    """Quant files (smallest first) with fit on `machine`; flags the best quality that fits comfortably.

    `allowed` (the image's KV cache types) makes "auto" walk the same ladder as the CLI: a file counts as fitting
    when some cache type in the ladder makes it fit.
    """
    from src.gguf_files import PREFERRED_QUANTS, norm_quant
    from src.sizing import estimate_vram_from_file_size, fit_cache

    ctx_size = min(ctx_size, RECOMMEND_CTX)  # judged at a realistic context: Confirm lowers a too-big default to fit
    tier = PROVIDERS[provider_name].info.gpu_tiers.get(machine)
    dims = getattr(repo_files, "dims", None)
    rows: list[tuple[Any, float | None, str]] = []
    for c in repo_files.models:
        if not (tier and c.size_gb):
            rows.append((c, None, cache))
            continue
        if allowed is not None and cache in ("auto", ""):
            used, need = fit_cache(c.size_gb + extra_gb, ctx_size, tier["vram"], allowed, dims)
            need = need if need is not None else estimate_vram_from_file_size(c.size_gb + extra_gb, ctx_size, used, dims)
        else:
            used, need = cache, estimate_vram_from_file_size(c.size_gb + extra_gb, ctx_size, cache, dims)
        rows.append((c, vram_load(need, tier["vram"]), used))
    fitting = [(c, load) for c, load, _ in rows if load is not None and load <= FIT_COMFORT]
    best = ""
    if fitting:
        by_pref = [c for q in PREFERRED_QUANTS for c, _ in fitting if norm_quant(c.quant) == q]
        best = (by_pref[0] if by_pref else max(fitting, key=lambda cl: cl[0].size_gb)[0]).filename
    out: list[FileOption] = []
    for c, load, used in rows:
        status = "unknown" if load is None else "fits" if load <= FIT_COMFORT else "tight" if load <= 1.0 else "too_big"
        out.append(FileOption(c.filename, c.quant, c.label, c.size_gb, load, status, c.filename == best, used))
    return out


class PresetPage(list[dict[str, Any]]):
    """A page of HF presets that also records whether the Hub stream has more matches."""

    def __init__(self, items: list[dict[str, Any]] = (), has_more: bool = False) -> None:
        super().__init__(items)
        self.has_more = has_more


SERVER_SORT_BY_ORDER: dict[str, str] = {
    "trending": "trending_score",
    "likes": "likes",
    "downloads": "downloads",
}


def server_sort_for_order(order: str) -> str:
    """HF Hub `sort` argument for a UI ORDER choice (client-only sorts fetch by trending_score)."""
    return SERVER_SORT_BY_ORDER.get(order, "trending_score")


def _is_count(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def fetch_trending_gguf_presets(
    max_params_b: float = 60.0,
    limit: int = 5,
    search: str = "",
    max_age_days: int = 60,
    model_format: str = "gguf",
    min_likes: int = 0,
    min_downloads: int = 0,
    sort: str = "trending_score",
    dflash_only: bool = False,
    max_scan: int | None = None,
) -> PresetPage:
    """Fetch Hugging Face models (of `model_format`, or any text-generation model if empty) sorted by `sort`,
    up to `max_params_b` B updated within `max_age_days`, with at least `min_likes` likes and `min_downloads` downloads.

    Returns a `PresetPage` (list subclass with `.has_more`), scanning past rejected items so filtered pages
    fill `limit` whenever matches exist and reporting `has_more=False` once the stream is exhausted.
    """
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=get_hf_token() or None)
        # Keep scanning past filtered-out repos (age, size, likes/downloads, dflash) until `limit` matches are
        # found or the Hub stream ends; cap only as a runaway safety ceiling.
        scan_cap = max_scan if max_scan is not None else max(limit * 100, 10_000)
        kwargs: dict[str, Any] = {
            "sort": sort if sort in SERVER_SORT_BY_ORDER.values() else "trending_score",
            "limit": scan_cap,
        }
        if model_format:
            kwargs["filter"] = model_format
        else:
            kwargs["pipeline_tag"] = "text-generation"
        if search.strip():
            kwargs["search"] = search.strip()
        try:
            # gguf metadata, file names and popularity come with the listing: no extra calls.
            it = iter(api.list_models(**kwargs, expand=["gguf", "siblings", "lastModified", "createdAt", "likes", "downloads"]))
            first = next(it, None)
            models: Any = () if first is None else itertools.chain([first], it)
        except Exception:
            models = api.list_models(**kwargs)  # older client / API without `expand`
    except Exception:
        return PresetPage([], has_more=False)

    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days) if max_age_days > 0 else None
    active_sort = kwargs["sort"]
    presets: list[dict[str, Any]] = []
    seen: set[str] = set()
    has_more = False
    try:
        for m in models:
            model_id = getattr(m, "id", "") or ""
            if not model_id or model_id in seen:
                continue
            # Server-side descending sort guarantees no later item can meet the minimum once we drop below it.
            raw_likes = getattr(m, "likes", None)
            raw_downloads = getattr(m, "downloads", None)
            if active_sort == "likes" and min_likes > 0 and _is_count(raw_likes) and raw_likes < min_likes:
                break
            if active_sort == "downloads" and min_downloads > 0 and _is_count(raw_downloads) and raw_downloads < min_downloads:
                break
            ts = getattr(m, "last_modified", None) or getattr(m, "created_at", None)
            if cutoff is not None and isinstance(ts, datetime):
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if ts < cutoff:
                    continue
            if min_likes > 0 and (not _is_count(raw_likes) or raw_likes < min_likes):
                continue
            if min_downloads > 0 and (not _is_count(raw_downloads) or raw_downloads < min_downloads):
                continue
            try:
                hints = repo_hints(m)
            except (ValueError, TypeError, AttributeError, OverflowError):
                hints = {}  # odd metadata on one repo (e.g. `total: "n/a"`) must not hide the other 59
            if dflash_only and not hints.get("dflash"):
                continue
            params_b = hints.pop("params_b", None) or parse_params_b(model_id)
            if params_b is None or params_b > max_params_b:
                continue
            seen.add(model_id)
            presets.append({
                "model_id": model_id,
                "gpu": gpu_for_params_b(params_b),
                "timeout": DEFAULT_PRESET_TIMEOUT,
                "cache": DEFAULT_PRESET_CACHE,
                "params_b": params_b,
                **hints,
            })
            if len(presets) >= limit:
                has_more = True
                break
    except Exception:
        # The listing is lazy: a later page can time out or be rate limited. Keep what was already collected.
        has_more = False
    return PresetPage(presets, has_more=has_more)


def _format_cu(balance: float | None) -> str:
    return "" if balance is None else f"{balance:.2f} CU"


def parse_colab_balance(output: str) -> str:
    """Extract e.g. '391.78 CU' from `colab usage` output ('' if not found)."""
    return _format_cu(preflight.parse_colab_balance(output))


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
        bal = _format_cu(preflight.colab_balance())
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


API_ONLY_AGENT = "api_only"
_AGENT_STATE_ENV = "MODSERVE_AGENT_STATE_PATH"


def _agent_state_path(state_path: str | os.PathLike[str] | None = None) -> Path:
    if state_path is not None:
        return Path(state_path)
    env_path = os.environ.get(_AGENT_STATE_ENV)
    if env_path:
        return Path(env_path)
    return get_config_dir() / "agent_state.json"


def _load_agent_state(state_path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    path = _agent_state_path(state_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (OSError, ValueError):
        pass
    return {}


def record_last_agent(
    project_dir: str | os.PathLike[str],
    agent: str,
    state_path: str | os.PathLike[str] | None = None,
) -> None:
    """Persist the last chosen agent for a project directory."""
    key = str(os.path.abspath(project_dir))
    state = _load_agent_state(state_path)
    state[key] = agent
    path = _agent_state_path(state_path)
    try:
        _atomic_write_json(path, state)
    except OSError:
        pass


def get_last_agent(
    project_dir: str | os.PathLike[str],
    state_path: str | os.PathLike[str] | None = None,
) -> str | None:
    """Return the last chosen agent for a project directory, if any."""
    return _load_agent_state(state_path).get(str(os.path.abspath(project_dir)))


def build_agent_dialog_options(
    which: Any = shutil.which,
    project_dir: str | os.PathLike[str] | None = None,
    state_path: str | os.PathLike[str] | None = None,
) -> tuple[list[tuple[str, str]], int]:
    """Build (label, value) options from detected agents + 'só API', and pre-selected index."""
    from src.agents import detect_agents

    detected = detect_agents(which=which)
    options: list[tuple[str, str]] = [(preset.name, preset.name) for preset in detected]
    options.append(("só API", API_ONLY_AGENT))
    selected = get_last_agent(project_dir, state_path=state_path) if project_dir is not None else None
    default_idx = 0
    if selected is not None:
        for i, (_, value) in enumerate(options):
            if value == selected:
                default_idx = i
                break
    return options, default_idx


__all__ = [
    "AGE_STEPS",
    "DOWNLOADS_STEPS",
    "LIKES_STEPS",
    "PresetPage",
    "SERVER_SORT_BY_ORDER",
    "fmt_count",
    "get_min_downloads",
    "get_min_likes",
    "parse_count_arg",
    "save_fetch_settings",
    "server_sort_for_order",
    "step_filter_value",
    "API_ONLY_AGENT",
    "clamp_timeout",
    "default_ctx_size",
    "get_bin_repo",
    "save_bin_repo",
    "file_cache_arg",
    "get_ui_pref",
    "set_ui_pref",
    "modal_cached_models",
    "breakdown_on",
    "weights_source",
    "parse_context_arg",
    "save_default_ctx",
    "recommended_file",
    "auto_context",
    "saved_presets",
    "FIT_COMFORT",
    "need_on",
    "ladder_cache",
    "preset_image",
    "weights_gb",
    "fetch_repo_hints",
    "update_preset_hints",
    "BITS_PER_WEIGHT",
    "hint_need_gb",
    "hint_quant",
    "auto_need_gb",
    "repo_files_state",
    "set_repo_files_state",
    "preset_need_gb",
    "ctx_choices",
    "effective_ctx",
    "fmt_ctx",
    "model_ctx_limit",
    "step_ctx",
    "resolve_preset_cache",
    "FileOption",
    "cached_repo_files",
    "file_options",
    "load_repo_files",
    "repo_hints",
    "MachineOption",
    "machine_options",
    "ProviderStatus",
    "build_agent_dialog_options",
    "build_run_argv",
    "estimate_preset_cost",
    "fetch_provider_balance",
    "fetch_trending_gguf_presets",
    "get_active_provider_name",
    "get_all_provider_statuses",
    "get_config_path",
    "cost_benefit",
    "fit_life",
    "get_last_launch",
    "resolve_last_launch",
    "save_last_launch",
    "get_hf_token",
    "get_last_agent",
    "effective_machine",
    "MIN_RESULTS",
    "machine_choices",
    "machine_label",
    "get_max_params_b",
    "get_presets",
    "get_provider_status",
    "gpu_for_params_b",
    "load_provider_config",
    "parse_colab_balance",
    "parse_params_b",
    "parse_slash_command",
    "record_last_agent",
    "redact_argv",
    "remove_preset",
    "save_global_settings",
    "save_preset",
    "save_provider_config",
]
