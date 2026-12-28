from __future__ import annotations

import copy
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_CONFIG_PATH = pathlib.Path.home() / ".config" / "modserve" / "config.json"
PROVIDER_ENV_VAR = "MODSERVE_PROVIDER"
GPU_FALLBACK_ENV_VAR = "MODSERVE_GPU_FALLBACK"


AUTO_DOCKER_IMAGE = "auto"
UPSTREAM_CUDA_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"  # mainline llama.cpp (DFlash-2, newest architectures)
DEFAULT_DOCKER_IMAGE = UPSTREAM_CUDA_IMAGE  # default: llama.cpp main, rebuilt daily upstream (its q8_0/q4_0 KV is rotated since b8xxx)
TURBO_CUDA_IMAGE = "vito974/llama-cpp-turboquant:server-cuda12"  # TheTom fork, May 2026 build (turbo2/3/4 KV)
TURBO_CUDA_NEWER_IMAGE = "ghadeb/llama-cpp-turboquant:v0.1.0"  # same fork merged with upstream fca3093, Aug 2026, CUDA 12.8


_ARCH_UPSTREAM = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp"
# Pinned to the commit baked into TURBO_CUDA_IMAGE (build_info b1-c6ca418 in its logs); the branch head is newer.
_ARCH_TURBO = "https://raw.githubusercontent.com/TheTom/llama-cpp-turboquant/c6ca418/src/llama-arch.cpp"
# ghadeb's build tracks the fork's branch (upstream fca3093 merged in): the branch head is the closest public source.
_ARCH_TURBO_NEWER = "https://raw.githubusercontent.com/TheTom/llama-cpp-turboquant/feature/turboquant-kv-cache/src/llama-arch.cpp"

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
    short: str = ""  # name of the row in compact pickers ("" = not offered on its own)
    engine: str = "llamacpp"
    match: tuple[str, ...] = ()
    # KV cache types this image's llama-server accepts (first = preferred default).
    kv_cache_types: tuple[str, ...] = STANDARD_KV_TYPES
    device: str = "gpu"  # "gpu" (CUDA build) or "cpu" (no CUDA needed)
    binary: str = "/app/llama-server"  # server executable inside the image
    drop_flags: tuple[str, ...] = ()  # llama-server flags this fork does not understand
    arch_source: str = ""  # raw llama-arch.cpp of the fork, to check which model architectures it can load


# Single source of truth: add a row here to expose a new image in the CLI, TUI and auto-select.
# Non-turbo images only support standard KV types (f16, q8_0, q4_0...).
IMAGE_PRESETS: tuple[ImagePreset, ...] = (
    ImagePreset("llama.cpp upstream CUDA (default, q8_0/q4_0 KV)", UPSTREAM_CUDA_IMAGE, short="upstream", arch_source=_ARCH_UPSTREAM),
    ImagePreset("TurboQuant CUDA 12 (turbo KV, May build)", TURBO_CUDA_IMAGE, short="turbo May", kv_cache_types=TURBO_KV_TYPES, arch_source=_ARCH_TURBO),
    ImagePreset("TurboQuant CUDA 12.8 (turbo KV, newer: Aug build)", TURBO_CUDA_NEWER_IMAGE, short="turbo Aug", kv_cache_types=TURBO_KV_TYPES, arch_source=_ARCH_TURBO_NEWER),
    ImagePreset("llama.cpp upstream CPU (slow, no GPU)", "ghcr.io/ggml-org/llama.cpp:server", device="cpu", arch_source=_ARCH_UPSTREAM),
    ImagePreset(
        "llama.cpp upstream CUDA (Muse Glimmer; needs mainline llama.cpp)",
        UPSTREAM_CUDA_IMAGE,
        match=("muse-glimmer", "muse glimmer"),
        arch_source=_ARCH_UPSTREAM,
    ),
    ImagePreset(
        "Ternary Bonsai 2.5 27B CUDA (PTQ1_0/PQ2_0)",
        "mhald/ternary-bonsai-27b-gguf-llamacpp-cuda",
        short="bonsai",
        match=("bonsai", "ptq1_0", "pq2_0"),
    ),
    ImagePreset(
        "ik_llama.cpp CUDA 12 (IQ_KT / MoE tuning)",
        "ghcr.io/ikawrakow/ik-llama-cpp:cu12-server",
        short="ik_llama",
        match=("iq1_kt", "iq2_kt", "iq3_kt", "iq4_kt"),
        arch_source="https://raw.githubusercontent.com/ikawrakow/ik_llama.cpp/main/src/llama-arch.cpp",
    ),
)

# Dory 2.0 (NVIDIA Nemotron Labs) is not in any published image yet. Build one from NVIDIA's branch with
# `scripts/make-dory2-image.sh`, push it to your registry and set MODSERVE_DORY2_IMAGE=<your/image:tag>: it is then
# selected automatically for models whose name contains "dory" (Colab/Kaggle compile the same branch, no image needed).
_DORY2_IMAGE = os.environ.get("MODSERVE_DORY2_IMAGE", "").strip()
if _DORY2_IMAGE:
    IMAGE_PRESETS = (
        *IMAGE_PRESETS,
        ImagePreset(
            "llama.cpp Dory 2.0 (NVIDIA branch, your build)", _DORY2_IMAGE, short="dory", match=("dory",),
            arch_source="https://raw.githubusercontent.com/shan18/llama.cpp/nemotron-academia/src/llama-arch.cpp",
        ),
    )

# (label, image) pairs for pickers, with the auto entry first.
DOCKER_IMAGE_PRESETS: list[tuple[str, str]] = [
    ("Auto-select (match by model name / format)", AUTO_DOCKER_IMAGE),
    *((p.label, p.image) for p in IMAGE_PRESETS),
]


# Model architectures only a specific llama.cpp fork can load -> the fork Colab/Kaggle compile for them.
# Dory 2.0 is not in mainline yet (ggml-org/llama.cpp#32766): NVIDIA's model card builds shan18/llama.cpp@nemotron-academia.
ARCH_FORKS: dict[str, str] = {"dory": "dory"}


def fork_for_arch(arch: str) -> str:
    """Fork name (see binary_cache `_FORKS`) needed to load `arch`, "" when mainline/turbo can."""
    arch = (arch or "").lower()
    return next((fork for prefix, fork in ARCH_FORKS.items() if arch.startswith(prefix)), "")


def select_image_preset(model_name: str = "", gguf_filename: str = "", engine: str = "llamacpp", device: str = "gpu") -> ImagePreset | None:
    """First preset for `engine`/`device` whose `match` hits the model name/format, else the fallback."""
    haystack = f"{model_name} {gguf_filename}".lower()
    candidates = [p for p in IMAGE_PRESETS if p.engine == engine and p.device == device]
    for preset in candidates:
        if any(pattern in haystack for pattern in preset.match):
            return preset
    return next((p for p in candidates if not p.match), None)


def image_warnings(model_name: str, gguf_filename: str, device: str, image: str) -> list[str]:
    """Plain-text warnings for running `image` on `device` (shown by the CLI and the TUI)."""
    if device != "cpu":
        return []
    notes = [
        "CPU-only run: expect a few tokens/s (memory is system RAM, not VRAM). Best for small or 1-bit models.",
    ]
    preset = image_preset_for(image)
    if preset is not None and preset.device != "cpu":
        notes.append(f"Image {image} is a CUDA build and will not start without a GPU; pick the CPU image.")
    haystack = f"{model_name} {gguf_filename}".lower()
    for fork in IMAGE_PRESETS:
        if fork.device == "gpu" and fork.match and fork.arch_source != _ARCH_UPSTREAM and any(pat in haystack for pat in fork.match):
            notes.append(
                f"This model's format needs the '{fork.label}' fork, which has no CPU build; "
                "the upstream CPU image may fail to load it."
            )
            break
    return notes


def image_choices(engine: str = "llamacpp", dflash: bool = False) -> list[tuple[str, str]]:
    """(short name, image) rows a GPU run can pick from, automatic ("") first. DFlash-2 needs mainline."""
    rows = [(p.short, p.image) for p in IMAGE_PRESETS if p.short and p.engine == engine and p.device == "gpu"]
    if dflash:
        rows = [row for row in rows if row[1] == UPSTREAM_CUDA_IMAGE]
    return [("auto", ""), *rows]


def kv_cache_types_for_image(image: str) -> tuple[str, ...]:
    """KV cache types supported by `image`; unknown/custom images get the standard set."""
    for preset in IMAGE_PRESETS:
        if preset.image == image:
            return preset.kv_cache_types
    return STANDARD_KV_TYPES


# KV cache profiles: (label, TurboQuant type, standard type, note). The same profile resolves to whatever the
# run's image supports: a TurboQuant image gets the turbo type, a mainline image (or Colab/Kaggle) the standard one.
KV_PROFILES: dict[str, tuple[str, str, str, str]] = {
    "quality": ("quality", "f16", "f16", "full precision, most VRAM"),
    "balanced": ("balanced", "turbo4", "q8_0", "near-lossless (turbo4 4.5 bpv / q8_0 8.5 bpv)"),
    "low": ("low memory", "turbo3", "q4_0", "turbo3 3.5 bpv / q4_0 4.5 bpv"),
    "min": ("max compression", "turbo2", "q4_0", "turbo2 ~2.5 bpv on TurboQuant images; mainline has nothing below q4_0, so it equals low memory there"),
}


KV_PROFILE_ORDER: tuple[str, ...] = ("auto", "quality", "balanced", "low", "min")


def profile_cache(profile: str, allowed: tuple[str, ...] | list[str]) -> str:
    """The cache type `profile` means on an image that supports `allowed`."""
    _label, turbo, standard, _note = KV_PROFILES[profile]
    if turbo in allowed:
        return turbo
    return standard if standard in allowed else allowed[0]


def image_preset_for(image: str) -> ImagePreset | None:
    return next((p for p in IMAGE_PRESETS if p.image == image), None)


def engine_for_image(image: str, default: str = "llamacpp") -> str:
    """Engine that runs `image`: its preset's engine; custom/unknown images use `default`."""
    preset = image_preset_for(image)
    return preset.engine if preset else default


def coerce_cache_type(cache: str, image: str) -> str:
    """`cache` if the image supports it, else the image's preferred type."""
    allowed = kv_cache_types_for_image(image)
    return cache if cache in allowed else allowed[0]


def resolve_docker_image(
    model_name: str = "",
    configured_image: str = "",
    gguf_filename: str = "",
    engine: str = "llamacpp",
    device: str = "gpu",
) -> str:
    """Resolve the Docker image for a model.

    When configured_image (or saved config) is ``"auto"``, use ``select_image_preset``
    (model name + format + engine), falling back to ``DEFAULT_DOCKER_IMAGE``.
    """
    choice = (configured_image or get_docker_image()).strip()
    if choice.lower() != AUTO_DOCKER_IMAGE:
        return choice
    preset = select_image_preset(model_name, gguf_filename, engine, device)
    return preset.image if preset else DEFAULT_DOCKER_IMAGE


@dataclass(frozen=True)
class MachineSpec:
    """Hardware facts for one GPU/CPU machine, shared by every provider that offers it.

    Providers add only pricing (see ``machine_tier``). ``None`` means "not known": calculations
    that need the field are skipped instead of guessing. Figures are public vendor specs (per GPU).
    """

    vram_gb: int
    rank: int  # capability order used to pick the smallest machine that fits
    mem_bw_gbps: float | None = None  # memory bandwidth; bounds decode speed
    fp16_tflops: float | None = None  # dense tensor FP16; bounds prompt-processing speed
    arch: str = ""  # architecture / compute capability


MACHINE_SPECS: dict[str, MachineSpec] = {
    "CPU": MachineSpec(64, 0),
    "T4": MachineSpec(16, 1, 320, 65, "Turing sm75"),
    "L4": MachineSpec(24, 2, 300, 121, "Ada sm89"),
    "G4": MachineSpec(24, 2),  # Colab G4: VRAM kept from earlier config; other specs unverified
    "A10G": MachineSpec(24, 3, 600, 125, "Ampere sm86"),
    "A100": MachineSpec(40, 4, 1555, 312, "Ampere sm80"),
    "A100-80GB": MachineSpec(80, 5, 2039, 312, "Ampere sm80"),
    "H100": MachineSpec(80, 6, 3350, 989, "Hopper sm90"),
}


def machine_tier(
    name: str,
    *,
    vram: int | None = None,
    rank: int | None = None,
    count: int = 1,
    **pricing: Any,
) -> dict[str, Any]:
    """Tier entry for `name`: catalog specs + provider pricing.

    ``count`` > 1 models multi-GPU machines (VRAM is the total; bandwidth stays per GPU).
    A machine missing from the catalog must pass ``vram=`` and ``rank=`` itself.
    """
    spec = MACHINE_SPECS.get(name)
    if spec is None and (vram is None or rank is None):
        raise ValueError(f"Custom machine {name!r} needs explicit vram= and rank=")
    spec = spec or MachineSpec(0, 0)
    tier: dict[str, Any] = {
        "vram": (vram if vram is not None else spec.vram_gb * count),
        "rank": rank if rank is not None else spec.rank,
        "gpus": count,
        **pricing,
    }
    for key, value in (("mem_bw_gbps", spec.mem_bw_gbps), ("fp16_tflops", spec.fp16_tflops), ("arch", spec.arch)):
        if value:
            tier[key] = value
    return tier


def estimate_decode_tps(tier: dict[str, Any], active_weights_gb: float, efficiency: float = 0.6) -> float | None:
    """Rough decode tokens/s: memory bandwidth / bytes read per token.

    ``active_weights_gb`` is the weight data touched per token (the whole file for dense models,
    only the active experts for MoE). Returns None when the machine's bandwidth is unknown.
    """
    bw = tier.get("mem_bw_gbps")
    if not bw or active_weights_gb <= 0:
        return None
    return bw * efficiency / active_weights_gb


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
    enforces_timeout: bool = True  # the session really ends at --timeout
    max_timeout_secs: int = 24 * 3600
    login_cmd: tuple[str, ...] = ()  # argv the TUI runs to start authentication
    cli_bin: str = ""  # executable name; defaults to `name`
    pip_package: str = ""  # package that provides the CLI/SDK (for guided install)
    version_args: tuple[str, ...] = ("--version",)  # makes the CLI print its own version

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


_CONFIG_CACHE: tuple[str, int, int, dict[str, Any]] | None = None


def load_config() -> dict[str, Any]:
    global _CONFIG_CACHE
    path = get_config_path()
    try:
        st = path.stat()
    except OSError:
        _CONFIG_CACHE = None
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _CONFIG_CACHE
    if cached is not None and cached[:3] == key:
        return copy.deepcopy(cached[3])
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        data = raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
    _CONFIG_CACHE = (*key, data)
    return copy.deepcopy(data)


def _atomic_write_json(path: pathlib.Path, data: dict[str, Any]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def save_config(data: dict[str, Any]) -> pathlib.Path:
    """Write the config atomically (0600 temp file + rename): a crash or concurrent writer never leaves half a JSON."""
    global _CONFIG_CACHE
    path = _atomic_write_json(get_config_path(), data)
    _CONFIG_CACHE = None
    return path


_IMAGE_PIN_TTL = 7 * 24 * 3600


def _registry_digest(image: str) -> str:
    """Current `sha256:...` of a public ghcr.io `repo:tag` ('' when it cannot be read)."""
    import urllib.request

    repo, _, tag = image.removeprefix("ghcr.io/").partition(":")
    try:
        with urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{repo}:pull", timeout=10) as resp:
            token = json.loads(resp.read())["token"]
        accept = "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"
        request = urllib.request.Request(
            f"https://ghcr.io/v2/{repo}/manifests/{tag}", method="HEAD",
            headers={"Authorization": f"Bearer {token}", "Accept": accept},
        )
        with urllib.request.urlopen(request, timeout=10) as resp:
            digest = resp.headers.get("docker-content-digest", "")
    except Exception:
        return ""
    return digest if digest.startswith("sha256:") else ""


def pinned_upstream_ref(now: float | None = None) -> str:
    """The mainline image by digest, refreshed weekly ('' = use the tag).

    Modal keeps the image it built for a tag forever, so `server-cuda` would stay at whatever llama.cpp it had
    on the first build. `MODSERVE_IMAGE_REF` overrides it; `MODSERVE_PIN_IMAGE=0` turns pinning off.
    """
    if os.environ.get("MODSERVE_IMAGE_REF"):
        return os.environ["MODSERVE_IMAGE_REF"]
    if os.environ.get("MODSERVE_PIN_IMAGE") == "0":
        return ""
    now = time.time() if now is None else now
    config = dict(load_config())
    pin = config.get("upstream_pin") or {}
    if pin.get("ref") and now - float(pin.get("at") or 0) < _IMAGE_PIN_TTL:
        return str(pin["ref"])
    digest = _registry_digest(UPSTREAM_CUDA_IMAGE)
    if not digest:
        return str(pin.get("ref") or "")  # offline: keep the last one
    ref = f"{UPSTREAM_CUDA_IMAGE.rsplit(':', 1)[0]}@{digest}"
    config["upstream_pin"] = {"ref": ref, "at": now}
    try:
        save_config(config)
    except OSError:
        pass
    return ref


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
    return _atomic_write_json(get_provider_config_path(provider_name), data)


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

def gpu_fallback_choices(provider_name: str = "colab") -> tuple[str, ...]:
    """Non-CPU GPU tiers of `provider_name`, cheapest first (no hardcoded list)."""
    tiers = PROVIDERS[provider_name].info.gpu_tiers
    return tuple(
        sorted(
            (name for name in tiers if name != "CPU"),
            key=lambda name: (tiers[name].get("cu_per_hour", tiers[name].get("cost_per_hour", 0)), tiers[name].get("rank", 0)),
        )
    )


def parse_gpu_fallback(raw: str, provider_name: str = "colab") -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Parse a `gpu_fallback` string ('auto' | 'none' | 'L4,T4') -> (mode, ordered_gpus, invalid_tokens)."""
    text = (raw or "").strip()
    if not text or text.lower() == "auto":
        return "auto", (), ()
    if text.lower() == "none":
        return "none", (), ()
    provider = PROVIDERS[provider_name]
    normalize = getattr(provider, "normalize_gpu", None)
    tiers = provider.info.gpu_tiers
    gpus: list[str] = []
    invalid: list[str] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            gpu = normalize(token) if normalize is not None else token
        except ValueError:
            invalid.append(token)
            continue
        if gpu == "CPU" or gpu not in tiers:
            invalid.append(token)
            continue
        if gpu not in gpus:
            gpus.append(gpu)
    return "custom", tuple(gpus), tuple(invalid)


def resolve_gpu_fallback_setting(
    cli_value: str = "",
    provider_name: str = "colab",
) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    """Resolve fallback precedence (--fallback-gpu > MODSERVE_GPU_FALLBACK > config.json > 'auto').

    Returns (source, mode, ordered_gpus, invalid_tokens) with source in ('cli', 'env', 'config', 'default').
    """
    sources = (
        ("cli", lambda: cli_value or ""),
        ("env", lambda: os.environ.get(GPU_FALLBACK_ENV_VAR, "")),
        ("config", lambda: str(load_config().get("gpu_fallback") or "")),
    )
    for source, read in sources:
        if raw := read().strip():
            return (source, *parse_gpu_fallback(raw, provider_name))
    return "default", "auto", (), ()


def format_gpu_fallback(mode: str, gpus: tuple[str, ...] | list[str] = ()) -> str:
    """Serialize a fallback mode and ordered GPU list to the config.json value."""
    normalized = (mode or "auto").strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized == "none":
        return "none"
    cleaned = [g.strip() for g in gpus if g and g.strip()]
    return ",".join(dict.fromkeys(cleaned)) if cleaned else "none"


def fallback_gpu_candidates(
    provider_name: str,
    primary_gpu: str,
    *,
    mode: str,
    gpus: tuple[str, ...] = (),
    fits_fn: Any = None,
) -> tuple[str, ...]:
    """Ordered fallback GPUs excluding `primary_gpu`, optionally filtered by `fits_fn(gpu) -> bool`."""
    if mode == "none":
        return ()
    pool = gpu_fallback_choices(provider_name) if mode == "auto" else gpus
    out: list[str] = []
    for gpu in pool:
        if gpu == primary_gpu or gpu in out:
            continue
        if fits_fn is None or fits_fn(gpu):
            out.append(gpu)
    return tuple(out)


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "GPU_FALLBACK_ENV_VAR",
    "PROVIDER_ENV_VAR",
    "PROVIDERS",
    "Provider",
    "ProviderInfo",
    "fallback_gpu_candidates",
    "format_gpu_fallback",
    "get_config_dir",
    "get_config_path",
    "get_provider",
    "get_provider_config_path",
    "gpu_fallback_choices",
    "list_providers",
    "load_config",
    "load_default_provider",
    "load_provider_config",
    "parse_gpu_fallback",
    "resolve_gpu_fallback_setting",
    "resolve_provider_name",
    "save_config",
    "save_default_provider",
    "save_provider_config",
]
