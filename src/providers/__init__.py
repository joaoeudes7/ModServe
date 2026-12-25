from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_CONFIG_PATH = pathlib.Path.home() / ".config" / "modserve" / "config.json"
PROVIDER_ENV_VAR = "MODSERVE_PROVIDER"


DEFAULT_DOCKER_IMAGE = "vito974/llama-cpp-turboquant:server-cuda12"
# (label, image). Non-turbo images only support standard KV types (f16, q8_0, q4_0...).
DOCKER_IMAGE_PRESETS: list[tuple[str, str]] = [
    ("TurboQuant CUDA 12 (default, turbo KV)", DEFAULT_DOCKER_IMAGE),
    ("llama.cpp upstream CUDA (q8_0/f16 KV)", "ghcr.io/ggml-org/llama.cpp:server-cuda"),
]


@dataclass(frozen=True)
class ProviderInfo:
    name: str
    display_name: str
    focus: str
    free_tier: str
    paid_plans: str
    idle_behavior: str
    gpus: str
    credit_expiry: str
    supports_deploy: bool
    supports_extend: bool
    supports_persistent_volumes: bool
    gpu_tiers: dict[str, dict[str, Any]]
    cost_unit: str  # "usd" or "cu"


class Provider(Protocol):
    info: ProviderInfo

    def check_available(self) -> bool: ...
    def ensure_auth(self) -> bool: ...
    def auth(self) -> None: ...
    def ps(self) -> None: ...
    def cancel(self, sid: str) -> None: ...
    def open(self, sid: str) -> None: ...
    def usage(self) -> None: ...


def get_config_path() -> pathlib.Path:
    override = os.environ.get("MODSERVE_CONFIG_PATH")
    if override:
        return pathlib.Path(override)
    return DEFAULT_CONFIG_PATH


def get_docker_image() -> str:
    """Reference llama.cpp server image (config `docker_image`, else the default)."""
    value = load_config().get("docker_image")
    return value.strip() if isinstance(value, str) and value.strip() else DEFAULT_DOCKER_IMAGE


def load_config() -> dict[str, Any]:
    path = get_config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_config(data: dict[str, Any]) -> pathlib.Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def get_config_dir() -> pathlib.Path:
    override = os.environ.get("MODSERVE_CONFIG_DIR")
    if override:
        return pathlib.Path(override)
    return get_config_path().parent


def get_provider_config_path(provider_name: str) -> pathlib.Path:
    normalized = provider_name.strip().lower()
    if normalized not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS.keys()))
        raise ValueError(f"Unknown provider: {provider_name!r}. Options: {valid}")
    return get_config_dir() / "providers" / f"{normalized}.json"


def load_provider_config(provider_name: str) -> dict[str, Any]:
    path = get_provider_config_path(provider_name)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_provider_config(provider_name: str, data: dict[str, Any]) -> pathlib.Path:
    path = get_provider_config_path(provider_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def load_default_provider() -> str:
    value = load_config().get("provider", "")
    return str(value).strip().lower() if value else ""


def save_default_provider(provider_name: str) -> pathlib.Path:
    normalized = provider_name.strip().lower()
    if normalized not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS.keys()))
        raise ValueError(f"Unknown provider: {provider_name!r}. Options: {valid}")
    cfg = load_config()
    cfg["provider"] = normalized
    return save_config(cfg)


def resolve_provider_name(cli_value: str = "") -> str:
    """Resolve provider name from CLI flag, MODSERVE_PROVIDER env, or config file.

    Raises ValueError when no provider is configured.
    """
    candidates = [
        (cli_value or "").strip().lower(),
        os.environ.get(PROVIDER_ENV_VAR, "").strip().lower(),
        load_default_provider(),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        if candidate not in PROVIDERS:
            valid = ", ".join(sorted(PROVIDERS.keys()))
            raise ValueError(f"Unknown provider: {candidate!r}. Options: {valid}")
        return candidate

    valid = ", ".join(sorted(PROVIDERS.keys()))
    raise ValueError(
        f"No provider selected. Pass --provider <{valid}>, "
        f"set {PROVIDER_ENV_VAR}=<provider>, or run: modserve use <provider>"
    )


def get_provider(name: str) -> Provider:
    normalized = name.strip().lower()
    if normalized not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS.keys()))
        raise ValueError(f"Unknown provider: {name!r}. Options: {valid}")
    return PROVIDERS[normalized]


def list_providers() -> list[Provider]:
    return list(PROVIDERS.values())


from .colab import ColabProvider  # noqa: E402
from .modal import ModalProvider  # noqa: E402

PROVIDERS: dict[str, Provider] = {
    "modal": ModalProvider(),
    "colab": ColabProvider(),
}

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "PROVIDER_ENV_VAR",
    "PROVIDERS",
    "Provider",
    "ProviderInfo",
    "get_config_dir",
    "get_config_path",
    "get_provider",
    "get_provider_config_path",
    "list_providers",
    "load_config",
    "load_default_provider",
    "load_provider_config",
    "resolve_provider_name",
    "save_config",
    "save_default_provider",
    "save_provider_config",
]
