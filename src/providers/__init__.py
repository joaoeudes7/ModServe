from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_CONFIG_PATH = pathlib.Path.home() / ".config" / "modserve" / "config.json"
PROVIDER_ENV_VAR = "MODSERVE_PROVIDER"


AUTO_DOCKER_IMAGE = "auto"
DEFAULT_DOCKER_IMAGE = "vito974/llama-cpp-turboquant:server-cuda12"


STANDARD_KV_TYPES: tuple[str, ...] = ("q8_0", "q4_0", "f16")
TURBO_KV_TYPES: tuple[str, ...] = ("turbo4", "turbo3", "turbo2", *STANDARD_KV_TYPES)


@dataclass(frozen=True)
class ImagePreset:
    """One row of the model ↔ docker image ↔ engine map.

    ``match`` holds lowercased substrings tested against ``"<model name> <gguf file>"``:
    model family/name ("bonsai"), quant format ("iq2_kt", "ptq1_0") or tech tag.
    A preset without ``match`` is the engine's fallback (first one wins).
    """

    label: str
    image: str
    engine: str = "llamacpp"
    match: tuple[str, ...] = ()
    # KV cache types this image's llama-server accepts (first = preferred default).
    kv_cache_types: tuple[str, ...] = STANDARD_KV_TYPES
    binary: str = "/app/llama-server"  # server executable inside the image
    drop_flags: tuple[str, ...] = ()  # llama-server flags this fork does not understand


# Single source of truth: add a row here to expose a new image in the CLI, TUI and auto-select.
# Non-turbo images only support standard KV types (f16, q8_0, q4_0...).
IMAGE_PRESETS: tuple[ImagePreset, ...] = (
    ImagePreset("TurboQuant CUDA 12 (default, turbo KV)", DEFAULT_DOCKER_IMAGE, kv_cache_types=TURBO_KV_TYPES),
    ImagePreset("llama.cpp upstream CUDA (q8_0/f16 KV)", "ghcr.io/ggml-org/llama.cpp:server-cuda"),
    ImagePreset(
        "Ternary Bonsai 2.5 27B CUDA (PTQ1_0/PQ2_0)",
        "mhald/ternary-bonsai-27b-gguf-llamacpp-cuda",
        match=("bonsai", "ptq1_0", "pq2_0"),
    ),
    ImagePreset(
        "ik_llama.cpp CUDA 12 (IQ_KT / MoE tuning)",
        "ghcr.io/ikawrakow/ik-llama-cpp:cu12-server",
        match=("iq1_kt", "iq2_kt", "iq3_kt", "iq4_kt"),
    ),
)

# (label, image) pairs for pickers, with the auto entry first.
DOCKER_IMAGE_PRESETS: list[tuple[str, str]] = [
    ("Auto-select (match by model name / format)", AUTO_DOCKER_IMAGE),
    *((p.label, p.image) for p in IMAGE_PRESETS),
]


def select_image_preset(model_name: str = "", gguf_filename: str = "", engine: str = "llamacpp") -> ImagePreset | None:
    """First preset for `engine` whose `match` hits the model name/format, else the engine fallback."""
    haystack = f"{model_name} {gguf_filename}".lower()
    candidates = [p for p in IMAGE_PRESETS if p.engine == engine]
    for preset in candidates:
        if any(pattern in haystack for pattern in preset.match):
            return preset
    return next((p for p in candidates if not p.match), None)


def kv_cache_types_for_image(image: str) -> tuple[str, ...]:
    """KV cache types supported by `image`; unknown/custom images get the standard set."""
    for preset in IMAGE_PRESETS:
        if preset.image == image:
            return preset.kv_cache_types
    return STANDARD_KV_TYPES


def image_preset_for(image: str) -> ImagePreset | None:
    return next((p for p in IMAGE_PRESETS if p.image == image), None)


def coerce_cache_type(cache: str, image: str) -> str:
    """`cache` if the image supports it, else the image's preferred type."""
    allowed = kv_cache_types_for_image(image)
    return cache if cache in allowed else allowed[0]


def resolve_docker_image(
    model_name: str = "",
    configured_image: str = "",
    gguf_filename: str = "",
    engine: str = "llamacpp",
) -> str:
    """Resolve the Docker image for a model.

    When configured_image (or saved config) is ``"auto"``, use ``select_image_preset``
    (model name + format + engine), falling back to ``DEFAULT_DOCKER_IMAGE``.
    """
    choice = (configured_image or get_docker_image()).strip()
    if choice.lower() != AUTO_DOCKER_IMAGE:
        return choice
    preset = select_image_preset(model_name, gguf_filename, engine)
    return preset.image if preset else DEFAULT_DOCKER_IMAGE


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
    cost_unit: str  # "usd", "cu", or "free"
    external_runner: bool = False  # runs via a notebook/CLI session instead of Modal deploy
    login_cmd: tuple[str, ...] = ()  # argv the TUI runs to start authentication
    cli_bin: str = ""  # executable name; defaults to `name`
    pip_package: str = ""  # package that provides the CLI/SDK (for guided install)

    @property
    def cli_name(self) -> str:
        return self.cli_bin or self.name

    @property
    def install_cmd(self) -> list[str]:
        """Install into the interpreter running modserve so the CLI is found next to it."""
        if not self.pip_package:
            return []
        if shutil.which("uv"):
            return ["uv", "pip", "install", "--python", sys.executable, self.pip_package]
        return [sys.executable, "-m", "pip", "install", self.pip_package]

    @property
    def install_hint(self) -> str:
        return " ".join(self.install_cmd) if self.pip_package else ""

    def find_cli(self) -> str | None:
        """Reuse an already-installed CLI: PATH first, then this interpreter's bin dir."""
        found = shutil.which(self.cli_name)
        if found:
            return found
        local = pathlib.Path(sys.executable).parent / self.cli_name
        return str(local) if local.is_file() and os.access(local, os.X_OK) else None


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


DEFAULT_CTX_LABEL = "220k"


def parse_ctx_size(value: str) -> int:
    """"128k" -> 128000, "65536" -> 65536 (raises ValueError when malformed)."""
    value = value.strip().lower()
    if value.endswith("k"):
        return int(value[:-1]) * 1000
    return int(value)


def get_default_ctx_size() -> str:
    """Default context size from config (`ctx_size`, e.g. "128k" or "65536")."""
    value = load_config().get("ctx_size")
    return str(value).strip() if value and str(value).strip() else DEFAULT_CTX_LABEL


def get_extra_args() -> str:
    """Extra server args appended to the engine command (config `extra_args`)."""
    value = load_config().get("extra_args")
    return value.strip() if isinstance(value, str) else ""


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
from .kaggle import KaggleProvider  # noqa: E402
from .modal import ModalProvider  # noqa: E402

PROVIDERS: dict[str, Provider] = {
    "modal": ModalProvider(),
    "colab": ColabProvider(),
    "kaggle": KaggleProvider(),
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
