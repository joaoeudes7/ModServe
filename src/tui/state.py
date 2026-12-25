from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import Any

from src.providers import (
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


def _install_hint(provider_name: str) -> str:
    if provider_name == "modal":
        return "pip install modal"
    if provider_name == "colab":
        return "uv tool install google-colab-cli"
    return ""


def get_provider_status(provider_name: str) -> ProviderStatus:
    provider = PROVIDERS[provider_name]
    cli_bin = "modal" if provider_name == "modal" else "colab"
    cli_found = shutil.which(cli_bin) is not None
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
        else:
            # google-colab-cli manages OAuth2/ADC on first call
            authenticated = True
    return ProviderStatus(
        name=provider_name,
        display_name=provider.info.display_name,
        cli_found=cli_found,
        authenticated=authenticated,
        config_path=str(get_provider_config_path(provider_name)),
        install_hint=_install_hint(provider_name),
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
    presets = list(get_presets())
    presets.append(preset)
    cfg["presets"] = presets
    save_config(cfg)


def remove_preset(model_id: str) -> bool:
    """Remove a model from saved favorites. Returns True if removed."""
    cfg = load_config()
    presets = list(get_presets())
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


def save_global_settings(default_provider: str, hf_token: str = "") -> None:
    if default_provider in PROVIDERS:
        save_default_provider(default_provider)
    cfg = load_config()
    if hf_token:
        cfg["hf_token"] = hf_token
    else:
        cfg.pop("hf_token", None)
    save_config(cfg)


def redact_argv(argv: list[str]) -> list[str]:
    """Return a copy of argv with secret flag values replaced by '<redacted>'."""
    secret_flags = {"--hf-token", "--api-key"}
    safe = list(argv)
    for idx, token in enumerate(safe[:-1]):
        if token in secret_flags:
            safe[idx + 1] = "<redacted>"
    return safe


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
    ctx_size: str = "220k",
    api_key: str = "",
    hf_token: str = "",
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
        "--ctx-size",
        ctx_size,
        "--cache-type-k",
        cache,
        "--cache-type-v",
        cache,
        "--yes",
    ]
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
) -> list[dict[str, Any]]:
    """Fetch trending Hugging Face GGUF models up to `max_params_b` billions of params."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=get_hf_token() or None)
        kwargs: dict[str, Any] = {
            "filter": "gguf",
            "sort": "trending_score",
            "limit": max(limit * 6, 30),
        }
        if search.strip():
            kwargs["search"] = search.strip()
        models = api.list_models(**kwargs)
    except Exception:
        return []

    presets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in models:
        model_id = getattr(m, "id", "") or ""
        if not model_id or model_id in seen:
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
    "get_hf_token",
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
