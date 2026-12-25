from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

MODAL_ROOT = pathlib.Path(__file__).resolve().parent.parent / "app.py"
APP_NAME = "modserve"
DEFAULT_SESSION_ID = "current"
DEFAULT_GPU = "T4"
DEFAULT_TIMEOUT = "4h"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_CTX_SIZE = 220000
from src.providers import parse_ctx_size  # noqa: E402  (re-exported for callers/tests)

DEFAULT_TIMEOUT_SECS = 14400
DEFAULT_CACHE_TYPE_K = "turbo4"
DEFAULT_CACHE_TYPE_V = "turbo4"
DEFAULT_BATCH_SIZE = 8192
DEFAULT_UBATCH_SIZE = 2048
from src.sizing import (  # noqa: E402,F401  (re-exported for callers/tests)
    GGUF_RUNTIME_OVERHEAD_GB,
    GGUF_VRAM_GB_PER_BILLION_PARAMS,
    KV_CACHE_FACTOR,
    KV_CACHE_GB_PER_16K,
    estimate_gguf_vram,
    estimate_vram_from_file_size,
    fitting_tiers,
    sorted_tiers,
    tier_price,
)
OUTPUT_BUFFER_LINES = 5000
LOG_PARSE_WINDOW = 200
REMOTE_SYNC_INTERVAL = 30
EXTEND_SHORTCUT_SECONDS = 1800
LOW_TIME_WARN_SECONDS = 300
LOG_PARSE_INTERVAL = 5
_LOG_PARSE_SHORT_INTERVAL = 2
_ERROR_CONTEXT_LINES = 10

_ERROR_PATTERNS: list[tuple[str, str]] = [
    (r"FileNotFoundError:.*", "Binary not found"),
    (r"Runner failed with exception", "Modal runtime crashed"),
    (r"Runner terminated", "Server process killed (OOM or segfault)"),
    (r"CUDA error: out of memory", "GPU out of memory (OOM)"),
    (r"failed to download model", "Model download failed"),
    (r"No such file or directory", "File not found"),
    (r"CUDA out of memory", "GPU out of memory (OOM)"),
    (r"cudaMalloc failed: out of memory", "GPU out of memory (OOM)"),
    (r"failed to fit params to free device memory", "GPU out of memory (OOM)"),
    (r"failed to allocate.*buffer", "GPU out of memory (OOM)"),
    (r"ggml_cuda_error", "CUDA backend error"),
    (r"error:\s+failed to", "Server error"),
]
_RECOVERABLE_SERVER_ERRORS = {
    "Server process killed (OOM or segfault)",
    "GPU out of memory (OOM)",
}
RENDER_INTERVAL = 0.25
SUSPEND_GAP_SECONDS = 5
IDLE_RESET_SECONDS = 60
IDLE_CANCEL_SECONDS = 600
IDLE_WARN_GRACE_SECONDS = 120
PROCESS_EXIT_TIMEOUT = 5
IOREG_TIMEOUT = 2
EXIT_LOG_TAIL_LINES = 40
AUTH_LOGO = """
     ▟█▀▀▀▀▜▖  ▗█▛▀▀▀▀▙
    ▟▘▝▙    ▜▖▗▛ ▜▖   ▝▙
   ▟▘  ▝▙▄▄▄▄█▛   ▜▖   ▝▙
  ▟▘   ▟▘   ▗▛▜▖   ▜▖   ▝▙
 ▟▘   ▟▘   ▗▛  ▜▖   ▜▖   ▝▙
▟▘   ▟▘   ▗▛    ▜▖   ▜▄▄▄▄▟▙
▝▙  ▟▘   ▗▛      ▜▖ ▗▛    ▟▘
 ▝▙▟▘   ▗▛        ▜▄▛    ▟▘
  ▝▀▀▀▀▀▀          ▀▀▀▀▀▀▘
""".strip("\n")

from src.providers.modal import MODAL_GPU_TIERS as GPU_TIERS  # noqa: E402  (Modal machines; other providers pass their own tiers)

GPU_CLASS_MAP = {
    "CPU": "cpu",
    "T4": "t4",
    "L4": "l4",
    "A10G": "a10g",
    "A100": "a100",
    "A100-80GB": "a100_80gb",
    "H100": "h100",
}


@dataclass(frozen=True)
class ModelSelection:
    model_name: str
    gguf_model: str
    gguf_filename: str


@dataclass(frozen=True)
class SessionConfig:
    sid: str
    model_id: str
    hf_token: str
    api_key: str
    timeout_secs: int
    gpu_tier: str
    suffix: str
    gguf_model: str
    gguf_filename: str
    port: int = 8080
    ctx_size: int = DEFAULT_CTX_SIZE
    ctk: str = DEFAULT_CACHE_TYPE_K
    ctv: str = DEFAULT_CACHE_TYPE_V
    batch_size: int = DEFAULT_BATCH_SIZE
    ubatch_size: int = DEFAULT_UBATCH_SIZE
    dflash_model: str = ""
    spec_type: str = "ngram-mod"
    spec_draft_n_max: int = 7
    sift: bool = True
    max_containers: int = 1
    extra_args: str = ""

    @property
    def ngl(self) -> int:
        return 0 if self.gpu_tier == "CPU" else 999

    def to_session_payload(self) -> dict[str, Any]:
        payload = {
            "model_id": self.model_id,
            "hf_token": self.hf_token,
            "api_key": self.api_key,
            "timeout": self.timeout_secs,
            "gpu": self.gpu_tier,
            "suffix": self.suffix,
            "gguf_model": self.gguf_model,
            "gguf_filename": self.gguf_filename,
            "port": self.port,
            "ctx_size": self.ctx_size,
            "ctk": self.ctk,
            "ctv": self.ctv,
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "dflash_model": self.dflash_model,
            "spec_type": self.spec_type,
            "spec_draft_n_max": self.spec_draft_n_max,
            "ngl": self.ngl,
            "max_containers": self.max_containers,
            "sift": self.sift,
            "cancelled": False,
        }
        if self.extra_args:
            payload["extra_args"] = self.extra_args
        # Engine selection is only recorded when set, so default sessions keep the legacy shape.
        for key, env in (("engine", "MODSERVE_ENGINE"), ("engine_cmd", "MODSERVE_ENGINE_CMD"), ("engine_health", "MODSERVE_ENGINE_HEALTH")):
            if os.environ.get(env):
                payload[key] = os.environ[env]
        return payload


@dataclass
class DashboardState:
    start: float
    hourly_cost: float
    last_render: float
    last_idle_check: float = 0.0
    last_parse: float = 0.0
    last_remote_sync: float = 0.0
    idle_warned_at: float = 0.0
    gpu_cache: str = "?"
    throughput: str = "?"
    download_pct: str = "?"
    modal_run_id: str = "?"


@dataclass
class ProcessFailure(RuntimeError):
    returncode: int
    log_tail: list[str]

    def format_message(self) -> str:
        lines = [f"modal serve exited with code {self.returncode}."]
        if self.log_tail:
            lines.append("Last logs:")
            lines.extend(line.rstrip("\n") for line in self.log_tail)
        return "\n".join(lines)


def parse_duration(value: str) -> int:
    value = value.strip().lower()
    if value.endswith("d"):
        num = int(value[:-1])
        multiplier = 86400
    elif value.endswith("h"):
        num = int(value[:-1])
        multiplier = 3600
    elif value.endswith("m"):
        num = int(value[:-1])
        multiplier = 60
    elif value.endswith("s"):
        num = int(value[:-1])
        multiplier = 1
    else:
        num = int(value)
        multiplier = 1
    if num <= 0:
        raise ValueError(f"Duration must be positive: {value}")
    return num * multiplier


def parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def _default_ctx_size() -> int:
    from src.providers import get_default_ctx_size, parse_ctx_size

    try:
        return parse_ctx_size(get_default_ctx_size())
    except ValueError:
        return DEFAULT_CTX_SIZE


def _default_extra_args() -> str:
    from src.providers import get_extra_args

    return get_extra_args()


def fmt(secs: int) -> str:
    hours, remainder = divmod(secs, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def check_modal() -> bool:
    from src.providers import PROVIDERS

    return PROVIDERS["modal"].check_available()


def ensure_auth() -> bool:
    if not check_modal():
        return False
    token_json = os.path.expanduser("~/.modal/token.json")
    token_toml = os.path.expanduser("~/.modal.toml")
    if not os.path.exists(token_json) and not os.path.exists(token_toml) and not os.environ.get("MODAL_TOKEN_ID"):
        print("  Modal not authenticated.")
        print("  Run:  modserve auth")
        print("  Or:   export MODAL_TOKEN_ID=...")
        print("        export MODAL_TOKEN_SECRET=...")
        return False
    return True


def get_sessions():
    import modal

    return modal.Dict.from_name("llm-sessions", create_if_missing=True)


def get_workspace() -> str:
    try:
        import modal

        return modal.config._profile.active_workspace or "ws"
    except Exception:
        return "ws"


def gpu_url_name(gpu: str) -> str:
    return GPU_CLASS_MAP.get(gpu, gpu.lower().replace("-", "_"))


_ROUTING_REGION = os.environ.get("MODSERVE_REGION", "us-east")


def _modal_domain(ws: str, gpu: str, suffix: str, dev: bool) -> str:
    gpu_cls = gpu_url_name(gpu)
    app_name = f"llm-{suffix}" if suffix else "llm"
    dev_part = "-dev" if dev else ""
    return f"https://{ws}--{app_name}-{gpu_cls}{dev_part}.{_ROUTING_REGION}.modal.direct"


def make_base_url(ws: str, gpu: str, suffix: str = "") -> str:
    return _modal_domain(ws, gpu, suffix, dev=False)


def make_url(ws: str, gpu: str, sid: str, suffix: str = "") -> str:
    base_url = make_base_url(ws, gpu, suffix)
    if sid == DEFAULT_SESSION_ID:
        return base_url
    return f"{base_url}?s={sid}"


def dev_app_suffix(suffix: str, sid: str) -> str:
    return "-".join(part for part in (suffix, sid) if part)


def make_api_url(ws: str, gpu: str, sid: str, suffix: str = "", dev: bool = False) -> str:
    app_suffix = dev_app_suffix(suffix, sid) if dev else suffix
    base_url = _modal_domain(ws, gpu, app_suffix, dev=dev)
    api_url = f"{base_url}/v1/chat/completions"
    if dev or sid == DEFAULT_SESSION_ID:
        return api_url
    return f"{api_url}?s={sid}"


def make_dev_url(ws: str, gpu: str, sid: str, suffix: str = "") -> str:
    return _modal_domain(ws, gpu, dev_app_suffix(suffix, sid), dev=True)


def get_gguf_file_size(model_id: str, filename: str, hf_token: str = "") -> int | None:
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    try:
        url = hf_hub_url(model_id, filename=filename)
        metadata = get_hf_file_metadata(url, token=hf_token or None)
        return metadata.size
    except Exception:
        return None


def estimate_model_params(model_id: str, hf_token: str = "", gguf_filename: str = "") -> dict:
    from huggingface_hub import hf_hub_download

    result: dict[str, Any] = {"params_b": None, "file_size_gb": None}

    if gguf_filename:
        file_size = get_gguf_file_size(model_id, gguf_filename, hf_token)
        if file_size:
            result["file_size_gb"] = round(file_size / (1024**3), 2)

    try:
        config_path = hf_hub_download(model_id, "config.json", token=hf_token or None)
        with open(config_path) as file_obj:
            config = json.load(file_obj)
    except (OSError, json.JSONDecodeError) as exc:
        result["error"] = str(exc)
        return result

    hidden = config.get("hidden_size") or config.get("d_model") or 0
    layers = config.get("num_hidden_layers") or config.get("num_layers") or config.get("n_layer") or 0
    vocab = config.get("vocab_size") or 0
    heads = config.get("num_attention_heads") or 0
    kv_heads = config.get("num_key_value_heads") or heads
    head_dim = config.get("head_dim") or (hidden // heads if heads else 0)
    intermediate = config.get("intermediate_size") or hidden * 4

    if not hidden or not layers or not vocab:
        result["error"] = "Cannot estimate size"
        return result

    embed = hidden * vocab
    attn = layers * 4 * hidden * (head_dim * 2 * kv_heads if kv_heads else hidden)
    mlp = layers * 3 * hidden * intermediate
    params = (embed + attn + mlp) / 1e9

    result["params_b"] = round(params, 1)
    result["model_type"] = config.get("model_type", "unknown")
    return result


def gpu_tiers_sorted(tiers: dict[str, dict] | None = None) -> list[tuple[str, dict]]:
    """Tiers of the active provider (default: Modal), smallest/cheapest first."""
    return sorted_tiers(tiers or GPU_TIERS)


def gpu_tiers_auto(tiers: dict[str, dict] | None = None) -> list[tuple[str, dict]]:
    """GPU tiers for automatic recommendation (CPU excluded — opt-in via --cpu)."""
    return sorted_tiers(tiers or GPU_TIERS, include_cpu=False)


def best_gpu_for_vram(required_vram: float, tiers: dict[str, dict] | None = None) -> tuple[str, dict] | None:
    """Smallest tier that fits `required_vram`, or None when the provider has nothing big enough."""
    fit = fitting_tiers(tiers or GPU_TIERS, required_vram)
    return fit[0] if fit else None


def recommend_gpu(params_b: float | None, file_size_gb: float | None = None, ctx_size: int = 16384, cache_type: str = "turbo4", tiers: dict[str, dict] | None = None) -> str:
    """Smallest fitting tier of `tiers`; the largest one when none fits (check_gpu_fit then reports it)."""
    if file_size_gb is not None:
        required_vram = estimate_vram_from_file_size(file_size_gb, ctx_size, cache_type)
    elif params_b is not None:
        required_vram = estimate_gguf_vram(params_b, ctx_size)
    else:
        return DEFAULT_GPU

    fit = best_gpu_for_vram(required_vram, tiers)
    if fit:
        return fit[0]
    return gpu_tiers_auto(tiers)[-1][0]


def check_gpu_fit(params_b: float | None, gpu: str, file_size_gb: float | None = None, ctx_size: int = 16384, cache_type: str = "turbo4", tiers: dict[str, dict] | None = None) -> tuple[bool, str, str]:
    if params_b is None and file_size_gb is None:
        return True, "", ""

    tiers = tiers or GPU_TIERS
    gpu_info = tiers.get(gpu)
    if not gpu_info:
        return True, "", ""

    if file_size_gb is not None:
        required_vram = estimate_vram_from_file_size(file_size_gb, ctx_size, cache_type)
        model_desc = f"{file_size_gb:.1f} GiB file"
    else:
        required_vram = estimate_gguf_vram(params_b, ctx_size)
        model_desc = f"~{params_b}B params"

    available_vram = gpu_info["vram"] * 0.85
    if required_vram <= available_vram:
        return True, "", ""

    message = f"  Model {model_desc} needs ~{math.ceil(required_vram)} GB VRAM.\n  {gpu} has only {gpu_info['vram']} GB."
    fit = best_gpu_for_vram(required_vram, tiers)
    if fit is None:
        biggest = gpu_tiers_auto(tiers)[-1]
        suggestion = (
            f"  No machine on this provider fits it (largest: {biggest[0]}, {biggest[1]['vram']} GB).\n"
            "  Try a smaller quant or --ctx-size, or another provider."
        )
    else:
        suggestion = f"  Suggested: --gpu {fit[0]} ({fit[1]['vram']} GB, {tier_price(fit[1])})"
    return False, message, suggestion


def get_idle_seconds() -> float:
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["/usr/sbin/ioreg", "-c", "IOHIDSystem"],
                capture_output=True,
                text=True,
                timeout=IOREG_TIMEOUT,
            )
            for line in result.stdout.split("\n"):
                if "HIDIdleTime" not in line:
                    continue
                match = re.search(r"(\d+)", line)
                if match:
                    return int(match.group(1)) / 1_000_000_000
        except Exception:
            pass
    return 0.0


_ALLOWED_ENV_VARS = frozenset({
    "PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL", "TMPDIR",
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ENV",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
    "MODSERVE_SUFFIX", "MODSERVE_REGION", "MODSERVE_SIFT", "MODSERVE_IMAGE",
    "MODSERVE_ENGINE", "MODSERVE_ENGINE_CMD", "MODSERVE_ENGINE_HEALTH",
})


def build_modal_env(suffix: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ALLOWED_ENV_VARS}
    if suffix:
        env["MODSERVE_SUFFIX"] = suffix
    return env


def get_default_hf_token() -> str:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    )


def build_modal_dev_env(suffix: str, sid: str) -> dict[str, str]:
    env = build_modal_env(suffix)
    env["MODSERVE_SESSION"] = sid
    return env


def build_modal_target_class(gpu_tier: str) -> str:
    return gpu_url_name(gpu_tier)


def build_modal_serve_dev_env(suffix: str, sid: str, gpu_tier: str) -> dict[str, str]:
    env = build_modal_dev_env(dev_app_suffix(suffix, sid), sid)
    env["MODSERVE_TARGET_CLASS"] = build_modal_target_class(gpu_tier)
    return env


def build_modal_runtime_env(config: SessionConfig) -> dict[str, str]:
    return {
        "MODSERVE_PORT": str(config.port),
        "MODSERVE_MODEL_ID": config.model_id,
        "MODSERVE_HF_TOKEN": config.hf_token,
        "MODSERVE_API_KEY": config.api_key,
        "MODSERVE_TIMEOUT": str(config.timeout_secs),
        "MODSERVE_GGUF_FILENAME": config.gguf_filename,
        "MODSERVE_CTX_SIZE": str(config.ctx_size),
        "MODSERVE_CTK": config.ctk,
        "MODSERVE_CTV": config.ctv,
        "MODSERVE_EXTRA_ARGS": config.extra_args,
        "MODSERVE_BATCH_SIZE": str(config.batch_size),
        "MODSERVE_UBATCH_SIZE": str(config.ubatch_size),
        "MODSERVE_DFLASH_MODEL": config.dflash_model,
        "MODSERVE_SPEC_TYPE": config.spec_type,
        "MODSERVE_SPEC_DRAFT_N_MAX": str(config.spec_draft_n_max),
        "MODSERVE_NGL": str(config.ngl),
        "MODSERVE_SIFT": "1" if config.sift else "0",
        "MODSERVE_SLOT_PATH": "/kv-cache",
    }


def session_config_from_record(sid: str, record: dict[str, Any]) -> SessionConfig:
    return SessionConfig(
        sid=sid,
        model_id=record.get("model_id", DEFAULT_MODEL_ID),
        hf_token=record.get("hf_token", ""),
        api_key=record.get("api_key", ""),
        timeout_secs=record.get("timeout", DEFAULT_TIMEOUT_SECS),
        gpu_tier=record.get("gpu", DEFAULT_GPU),
        suffix=record.get("suffix", ""),
        gguf_model=record.get("gguf_model", ""),
        gguf_filename=record.get("gguf_filename", ""),
        port=record.get("port", 8080),
        ctx_size=record.get("ctx_size", DEFAULT_CTX_SIZE),
        ctk=record.get("ctk", DEFAULT_CACHE_TYPE_K),
        ctv=record.get("ctv", DEFAULT_CACHE_TYPE_V),
        batch_size=record.get("batch_size", DEFAULT_BATCH_SIZE),
        ubatch_size=record.get("ubatch_size", DEFAULT_UBATCH_SIZE),
        dflash_model=record.get("dflash_model", ""),
        spec_type=record.get("spec_type", "ngram-mod"),
        spec_draft_n_max=record.get("spec_draft_n_max", 7),
        sift=record.get("sift", record.get("headroom", True)),
        extra_args=record.get("extra_args", ""),
    )


def get_session_record(sid: str) -> dict[str, Any]:
    sessions = get_sessions()
    return sessions.get(sid, {})


def get_deploy_config(suffix: str, sid: str = DEFAULT_SESSION_ID) -> SessionConfig | None:
    record = get_session_record(sid)
    if not record:
        return None
    config = session_config_from_record(sid, record)
    if suffix:
        config = SessionConfig(
            sid=config.sid,
            model_id=config.model_id,
            hf_token=config.hf_token,
            api_key=config.api_key,
            timeout_secs=config.timeout_secs,
            gpu_tier=config.gpu_tier,
            suffix=suffix,
            gguf_model=config.gguf_model,
            gguf_filename=config.gguf_filename,
            port=config.port,
            ctx_size=config.ctx_size,
            ctk=config.ctk,
            ctv=config.ctv,
            batch_size=config.batch_size,
            ubatch_size=config.ubatch_size,
            dflash_model=config.dflash_model,
            spec_type=config.spec_type,
            spec_draft_n_max=config.spec_draft_n_max,
            sift=config.sift,
            extra_args=config.extra_args,
        )
    return config


def build_modal_deploy_env(suffix: str, sid: str = DEFAULT_SESSION_ID) -> dict[str, str]:
    config = get_deploy_config(suffix, sid)
    if config is None:
        return build_modal_env(suffix)

    env = build_modal_dev_env(config.suffix, config.sid)
    env["MODSERVE_TARGET_CLASS"] = build_modal_target_class(config.gpu_tier)
    env.update(build_modal_runtime_env(config))
    return env


def resolve_session_id(raw_session: str) -> str:
    return raw_session or DEFAULT_SESSION_ID


def normalize_gpu_tier(raw_gpu: str) -> str:
    gpu_tier = raw_gpu.upper() if raw_gpu else ""
    if gpu_tier and gpu_tier not in GPU_TIERS:
        valid = ", ".join(GPU_TIERS.keys())
        raise ValueError(f"Unknown GPU: {gpu_tier}. Options: {valid}")
    return gpu_tier


def resolve_model_selection(args: argparse.Namespace) -> ModelSelection:
    raw = args.gguf_model or ""
    gguf_model = raw
    gguf_filename = ""
    model_name = raw

    if not raw:
        print("  --gguf-model is required")
        sys.exit(1)

    if raw.startswith("hf://"):
        model_name = raw
    elif ":" in raw:
        gguf_model, gguf_filename = raw.split(":", 1)
        model_name = gguf_model
    elif raw.count("/") == 2 and raw.lower().endswith(".gguf"):
        parts = raw.split("/", 2)
        gguf_model = f"{parts[0]}/{parts[1]}"
        gguf_filename = parts[2]
        model_name = gguf_model
    else:
        model_name = raw

    return ModelSelection(model_name, gguf_model, gguf_filename)


def _fit_with_cache(params_b: float | None, gpu: str, file_size_gb: float | None, ctx_size: int, tiers: dict[str, dict] | None = None, image: str | None = None) -> tuple[str, float | None]:
    """Return the least aggressive cache type that fits `gpu`, or (default, None)."""
    from src.providers import DEFAULT_DOCKER_IMAGE, kv_cache_types_for_image

    # Most compressed last; only types the active image supports are considered.
    if image is None:
        image = os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE
    allowed = kv_cache_types_for_image(image)
    ladder = [c for c in ("turbo4", "turbo3", "turbo2") if c in allowed] or [allowed[0]]
    if file_size_gb is None:
        return ladder[0], None
    info = (tiers or GPU_TIERS).get(gpu)
    if not info:
        return ladder[0], None
    for cache in ladder:
        vram = estimate_vram_from_file_size(file_size_gb, ctx_size, cache)
        if vram <= info["vram"] * 0.85:
            return cache, vram
    return ladder[0], None


def resolve_gpu_tier(requested_gpu: str, params_b: float | None, force: bool, file_size_gb: float | None = None, ctx_size: int = 16384, tiers: dict[str, dict] | None = None, image: str | None = None) -> tuple[str, str]:
    """Resolve the machine from the active provider's `tiers` (default: Modal), cheapest that fits.

    `image` is the Docker image in use ("" for runners without one). Returns (gpu_tier, cache_type).
    """
    if not requested_gpu:
        if file_size_gb is not None:
            for name, _info in gpu_tiers_auto(tiers):
                cache, cache_vram = _fit_with_cache(params_b, name, file_size_gb, ctx_size, tiers, image)
                if cache_vram is not None:
                    return name, cache
        gpu = recommend_gpu(params_b, file_size_gb, ctx_size, tiers=tiers)
        cache, _ = _fit_with_cache(params_b, gpu, file_size_gb, ctx_size, tiers, image)
        if tiers is not None and not force:
            ok, message, suggestion = check_gpu_fit(params_b, gpu, file_size_gb, ctx_size, cache, tiers)
            if not ok:
                print()
                print(message)
                print(suggestion)
                print("\n  To bypass: add --force")
                sys.exit(1)
        return gpu, cache

    cache, _ = _fit_with_cache(params_b, requested_gpu, file_size_gb, ctx_size, tiers, image)
    ok, message, suggestion = check_gpu_fit(params_b, requested_gpu, file_size_gb, ctx_size, cache, tiers)
    if ok or force:
        return requested_gpu, cache

    print()
    print(message)
    print(suggestion)
    print()
    print("  To bypass: add --force")
    sys.exit(1)


def build_session_config(args: argparse.Namespace, selection: ModelSelection, timeout_secs: int, gpu_tier: str, port: int, file_size_gb: float | None = None, image: str | None = None) -> SessionConfig:
    """`image` is the Docker image in use; pass "" for runners without one (Colab/Kaggle: upstream llama-server)."""
    from src.providers import DEFAULT_DOCKER_IMAGE, coerce_cache_type

    if image is None:
        image = os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE
    for attr in ("cache_type_k", "cache_type_v"):
        requested = getattr(args, attr)
        supported = coerce_cache_type(requested, image)
        if supported != requested:
            print(f"  KV cache {requested} isn't supported by this image; using {supported}.")
            setattr(args, attr, supported)
    return SessionConfig(
        sid=resolve_session_id(args.session),
        model_id=selection.model_name,
        hf_token=args.hf_token or get_default_hf_token(),
        api_key=args.api_key or "",
        timeout_secs=timeout_secs,
        gpu_tier=gpu_tier,
        suffix=args.suffix or "",
        gguf_model=selection.gguf_model,
        gguf_filename=selection.gguf_filename,
        port=port,
        ctx_size=args.ctx_size,
        extra_args=getattr(args, "extra_args", "") or "",
        ctk=args.cache_type_k,
        ctv=args.cache_type_v,
        batch_size=getattr(args, "batch_size", DEFAULT_BATCH_SIZE),
        ubatch_size=getattr(args, "ubatch_size", DEFAULT_UBATCH_SIZE),
        dflash_model=getattr(args, "dflash_model", ""),
        spec_type=getattr(args, "spec_type", "ngram-mod"),
        spec_draft_n_max=getattr(args, "spec_draft_n_max", 7),
        sift=getattr(args, "sift", True),
        max_containers=1,
    )


def prompt_for_confirmation(skip_confirmation: bool) -> None:
    if skip_confirmation:
        return

    try:
        response = input("  Confirm? [Y/n]: ").strip().lower()
    except EOFError:
        return

    if response and response != "y":
        print("  Cancelled.")
        sys.exit(0)


def store_session(config: SessionConfig) -> None:
    sessions = get_sessions()
    sessions[config.sid] = config.to_session_payload()


def extend_session(sid: str, seconds: int = 1800) -> None:
    sessions = get_sessions()
    config = sessions.get(sid, {})
    if not config:
        return
    ext_until = time.time() + seconds
    config["extended_until"] = ext_until
    sessions[sid] = config


def extend_session_safe(sid: str, seconds: int = 1800) -> bool:
    """Extend a session, returning False when the Modal dict is unreachable."""
    try:
        extend_session(sid, seconds)
    except Exception:
        return False
    return True


def read_single_key(fd: int, timeout: float = 0.1) -> str:
    """Read one keypress from an already-open tty fd in cbreak mode.

    Returns "" when nothing was pressed within ``timeout``. cbreak (not raw)
    keeps output processing (OPOST) intact so a concurrent Rich live render
    does not flicker, unlike toggling setraw on every read.
    """
    import select
    import termios

    try:
        if not select.select([fd], [], [], timeout)[0]:
            return ""
        return os.read(fd, 1).decode("utf-8", "replace")
    except (OSError, termios.error):
        return ""


def restore_tty() -> None:
    """Restore the terminal attributes saved by the keyboard listener.

    Idempotent and safe to call multiple times. The listener runs in a daemon
    thread, which is killed abruptly when the main process exits (e.g. via
    ``stop_process`` -> ``sys.exit``), so its ``finally`` may never run. The
    main process must restore the tty itself or the terminal stays in cbreak
    mode and subsequent output becomes misaligned.
    """
    import termios

    state = _tty_state
    fd = state["fd"]
    if fd is None:
        return
    state["fd"] = None
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, state["old"])
    except (termios.error, OSError):
        pass
    try:
        os.close(fd)
    except OSError:
        pass


_tty_state: dict[str, Any] = {"fd": None, "old": None}


def keyboard_extend_listener(sid: str, last_extend: list[float]) -> None:
    """Daemon: on 'x'/'e', extend the session and record the extension time.

    Opens /dev/tty once and keeps it in cbreak mode for the lifetime of the
    thread. cbreak disables canonical mode (no Enter needed) but preserves
    output processing, so the Rich dashboard renders cleanly. The saved
    terminal state is exposed via ``_tty_state`` so the main process can
    restore it with ``restore_tty()`` if the thread is killed on exit.
    """
    import termios
    import tty

    try:
        tty_path = os.open("/dev/tty", os.O_RDONLY)
    except OSError:
        return
    try:
        old = termios.tcgetattr(tty_path)
        try:
            tty.setcbreak(tty_path)
            _tty_state["fd"] = tty_path
            _tty_state["old"] = old
            while True:
                key = read_single_key(tty_path)
                if key in ("x", "e"):
                    if extend_session_safe(sid, EXTEND_SHORTCUT_SECONDS):
                        last_extend[0] = time.time()
        finally:
            restore_tty()
    except (termios.error, OSError):
        pass


def request_session_stop(sid: str) -> None:
    sessions = get_sessions()
    config = sessions.get(sid, {})
    if not config:
        return
    config["cancelled"] = True
    sessions[sid] = config


def delete_session(sid: str) -> None:
    sessions = get_sessions()
    try:
        del sessions[sid]
    except KeyError:
        pass


def delete_session_unless_cancelled(sid: str) -> None:
    sessions = get_sessions()
    config = sessions.get(sid, {})
    if config.get("cancelled"):
        return
    try:
        del sessions[sid]
    except KeyError:
        pass


def print_model_estimate(model_name: str, hf_token: str, gguf_filename: str = "") -> dict[str, Any]:
    estimate_id = model_name
    if model_name.startswith("hf://"):
        parts = model_name.removeprefix("hf://").split("/")
        if len(parts) >= 2:
            estimate_id = f"{parts[0]}/{parts[1]}"
    print("  Checking model size...", end="", flush=True)
    result: dict[str, Any] = {"params_b": None, "file_size_gb": None}
    t = threading.Thread(
        target=lambda: result.update(estimate_model_params(estimate_id, hf_token, gguf_filename)),
        daemon=True,
    )
    t.start()
    t.join(timeout=8)
    if t.is_alive():
        print(" (timeout, using default GPU)")
        return result
    if result.get("file_size_gb") is not None:
        print(f" {result['file_size_gb']:.1f} GiB")
    elif result.get("params_b") is not None:
        print(f" ~{result['params_b']}B ({result.get('model_type', '?')})")
    else:
        print(" (unknown)")
    return result


def print_run_summary(args: argparse.Namespace, gpu_tier: str, timeout_secs: int) -> dict[str, Any]:
    gpu_info = GPU_TIERS.get(gpu_tier, {})
    total_cost = gpu_info.get("cost_per_hour", 0) * (timeout_secs / 3600)
    print(f"  GPU:      {gpu_tier} ({gpu_info.get('vram', '?')} GB)")
    print(f"  Duration: {args.timeout} (${total_cost:.2f} max)")
    print()
    return gpu_info


def print_keep_alive_details(config: SessionConfig, url: str, gpu_info: dict[str, Any], timeout_label: str) -> None:
    print()
    print("  Engine: llamacpp (TurboQuant)")
    print("  Session started (keep-alive)")
    print(f"  URL:  {url}")
    print(f"  GPU:  {config.gpu_tier} (${gpu_info.get('cost_per_hour', 0):.2f}/h)")
    max_cost = gpu_info.get("cost_per_hour", 0) * (config.timeout_secs / 3600)
    print(f"  Cost: ${max_cost:.2f} max ({timeout_label})")
    print()
    print(f"  KV Cache: K={config.ctk} / V={config.ctv}")
    print()
    api_url = make_api_url(
        get_workspace(),
        config.gpu_tier,
        config.sid,
        config.suffix,
    )
    print(f"  curl {api_url} \\")
    print("    -H 'Content-Type: application/json' \\")
    if config.api_key:
        print(f"    -H 'Authorization: Bearer {config.api_key}' \\")
    print(f"    -d '{{\"model\":\"{config.model_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}'")
    print()
    print("  Need to deploy first:")
    print("    modserve deploy")


def start_modal_serve_process(config: SessionConfig) -> subprocess.Popen[str]:
    cmd = ["modal", "serve", str(MODAL_ROOT)]
    env = build_modal_serve_dev_env(config.suffix, config.sid, config.gpu_tier)
    env.update(build_modal_runtime_env(config))
    devnull = os.open(os.devnull, os.O_RDONLY)
    try:
        return subprocess.Popen(
            cmd,
            env=env,
            stdin=devnull,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    finally:
        os.close(devnull)


def extract_errors(lines: list[str]) -> list[tuple[str, str]]:
    for line in reversed(lines):
        stripped = line.strip()
        for pattern, label in _ERROR_PATTERNS:
            if re.search(pattern, stripped):
                return [(label, stripped)]
    return []


def is_recoverable_server_error(label: str) -> bool:
    return label in _RECOVERABLE_SERVER_ERRORS


def error_context(lines: list[str], err_line: str, context_lines: int = _ERROR_CONTEXT_LINES) -> list[str]:
    for idx, line in enumerate(lines):
        if err_line in line:
            start = max(0, idx - context_lines)
            end = min(len(lines), idx + context_lines + 1)
            return [l.rstrip("\n") for l in lines[start:end]]
    return []


def extract_dashboard_metrics(lines: list[str], previous: DashboardState) -> None:
    from src.engines import get_engine

    engine = get_engine()
    for line in reversed(lines[-LOG_PARSE_WINDOW:]):
        metrics = engine.parse_metrics(line)
        if "gpu_cache" in metrics:
            previous.gpu_cache = metrics["gpu_cache"]
        if "throughput" in metrics:
            previous.throughput = metrics["throughput"]

        download_match = re.search(r"^\s*(\d+)%\|", line)
        if download_match and previous.download_pct == "?":
            previous.download_pct = download_match.group(1)


def extract_modal_dev_base_url(lines: list[str]) -> str | None:
    for line in reversed(lines):
        match = re.search(r"https://[A-Za-z0-9-]+--llm-[A-Za-z0-9_-]+(-dev)\.([A-Za-z-]+\.)?modal\.(direct|run)/?", line)
        if match:
            return match.group(0).rstrip("/")
    return None


def extract_modal_run_id(lines: list[str]) -> str | None:
    for line in reversed(lines):
        match = re.search(r"/apps/(?:[^/]+/)+(ap-[A-Za-z0-9]+)", line)
        if match:
            return match.group(1)
    return None


def make_api_url_from_base(base_url: str, sid: str) -> str:
    api_url = f"{base_url}/v1/chat/completions"
    if sid == DEFAULT_SESSION_ID:
        return api_url
    return f"{api_url}?s={sid}"


def sync_remote_remaining_seconds(sid: str, state: DashboardState, timeout_secs: int, now: float) -> float | None:
    """Return the server-reported remaining seconds, or None when unsynced/unreachable.

    Keeps the dashboard's countdown in sync with the session's actual expiry
    deadline (which the server extends via `extended_until`).
    """
    if now - state.last_remote_sync <= REMOTE_SYNC_INTERVAL:
        return None

    state.last_remote_sync = now
    try:
        import modal as modal_module

        sessions = modal_module.Dict.from_name("llm-sessions", create_if_missing=True)
        cached = sessions.get(sid, {})
        remaining = cached.get("remaining_seconds")
        if remaining is not None:
            return max(0, int(remaining))
    except (OSError, AttributeError, ImportError):
        pass
    return None


def maybe_handle_suspend(proc: subprocess.Popen[str], state: DashboardState, ignore_sleep: bool, live: Any = None) -> bool:
    if ignore_sleep or state.last_render <= 0:
        return False

    gap = time.time() - state.last_render
    if gap <= SUSPEND_GAP_SECONDS:
        return False

    paused_since = time.time()
    console = live.console if live else print
    console.print(f"\n  ⏸ System suspended ({gap:.0f}s). Paused (Ctrl+C to stop)...")
    while proc.poll() is None:
        check = time.time()
        time.sleep(1)
        if time.time() - check <= 2:
            break
    else:
        raise RuntimeError("Session ended during suspend.")

    suspended = time.time() - paused_since
    console.print(f"  ▶ Resumed after {suspended:.0f}s.")
    state.last_render = time.time()
    return True


def maybe_handle_idle(state: DashboardState, ignore_sleep: bool, now: float) -> str | None:
    if ignore_sleep or now - state.last_idle_check <= REMOTE_SYNC_INTERVAL:
        return None

    state.last_idle_check = now
    idle = get_idle_seconds()
    if idle < IDLE_RESET_SECONDS:
        state.idle_warned_at = 0.0
        return None
    if idle > IDLE_CANCEL_SECONDS and state.idle_warned_at == 0.0:
        state.idle_warned_at = time.time()
        return None
    if idle > IDLE_CANCEL_SECONDS and time.time() - state.idle_warned_at > IDLE_WARN_GRACE_SECONDS:
        return f"System idle for {int(idle)}s. Cancelling session..."
    return None


def build_dashboard_table(url: str, model_name: str, gpu_tier: str, remaining: float, elapsed: float, state: DashboardState, ignore_sleep: bool):
    from rich.panel import Panel
    from rich.table import Table

    table = Table.grid(padding=(0, 2), expand=True)
    table.add_column()
    table.add_column(ratio=1)
    table.add_row("Model", f"[bold]{model_name}[/]")
    table.add_row("GPU", f"{gpu_tier}  [dim]${state.hourly_cost:.2f}/h[/]")
    table.add_row("Status", "[bold green]Running[/]" if remaining > 0 else "[red]Expired[/]")
    if remaining > 0:
        remaining_style = "[bold yellow]" if remaining <= LOW_TIME_WARN_SECONDS else "[bold]"
        table.add_row("Remaining", f"{remaining_style}{fmt(int(remaining))}[/]")
    else:
        table.add_row("Remaining", "[red]0:00:00[/]")
    table.add_row("Elapsed", f"[dim]{fmt(int(elapsed))}[/]")
    if not ignore_sleep:
        table.add_row("Sleep", "[dim]pause on sleep[/]")
    if state.download_pct != "?":
        table.add_row("Download", f"{state.download_pct}%")
    if state.throughput != "?":
        table.add_row("Throughput", f"{state.throughput} tok/s")
    if state.modal_run_id != "?":
        table.add_row("Run ID", state.modal_run_id)
    cost = state.hourly_cost * (elapsed / 3600)
    if cost >= 0.01:
        table.add_row("Cost", f"${cost:.2f}  [dim]running[/]")
    if url:
        table.add_row("URL", url)
    return Panel(table, title=f"[bold]{APP_NAME}[/]", border_style="blue", expand=True)


def _send_warmup_request(api_url: str, model_name: str, api_key: str = "") -> None:
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5,
    }).encode()
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        urlopen(Request(api_url, data=payload, headers=headers), timeout=30)
    except (URLError, OSError):
        pass


def build_curl_command(api_url: str, model_name: str, api_key: str = "") -> str:
    payload = json.dumps(
        {
            "model": model_name,
            "messages": [{"role": "user", "content": "hi"}],
        },
        separators=(",", ":"),
    )
    parts = [
        "curl",
        "-X", "POST",
        shlex.quote(api_url),
        "-H",
        shlex.quote("Content-Type: application/json"),
    ]
    if api_key:
        parts += ["-H", shlex.quote(f"Authorization: Bearer {api_key}")]
    parts += ["-d", shlex.quote(payload)]
    return " ".join(parts)


def live_dashboard(
    sid: str,
    timeout_secs: int,
    proc: subprocess.Popen[str],
    url: str,
    api_url: str,
    model_name: str,
    gpu_tier: str,
    api_key: str = "",
    ignore_sleep: bool = False,
) -> bool:
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
    from rich.table import Table
    from rich.text import Text

    if proc.stdout is None:
        return False

    killed = [False]
    warmup_sent = [False]
    output_buffer: collections.deque[str] = collections.deque(maxlen=OUTPUT_BUFFER_LINES)
    current_url = [url]
    current_api_url = [api_url]
    last_extend = [0.0]
    local_deadline = [time.time() + timeout_secs]
    state = DashboardState(
        start=time.time(),
        hourly_cost=GPU_TIERS.get(gpu_tier, {}).get("cost_per_hour", 0),
        last_render=time.time(),
    )

    threading.Thread(target=keyboard_extend_listener, args=(sid, last_extend), daemon=True).start()
    # The listener runs in a daemon thread that is killed on process exit, so
    # its finally may never run. Restore the tty from the main process instead.
    import atexit
    atexit.register(restore_tty)

    def reader() -> None:
        for line in proc.stdout:
            output_buffer.append(line)
        proc.stdout.close()

    def stop_process(reason: str = "", exit_code: int = 0) -> None:
        if not killed[0]:
            killed[0] = True
            request_session_stop(sid)
            proc.kill()
        sys.exit(exit_code)

    def handle_sigint(sig: int, frame: Any) -> None:
        del sig, frame
        stop_process("Shutting down session by user...")

    signal.signal(signal.SIGINT, handle_sigint)
    threading.Thread(target=reader, daemon=True).start()



    main_progress = Progress(
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        BarColumn(),
        TimeElapsedColumn(),
    )
    main_task = main_progress.add_task("", total=timeout_secs)
    gpu_progress = Progress(
        TextColumn("[bold]GPU Cache[/]"),
        BarColumn(),
        TextColumn("{task.percentage:.1f}%"),
    )
    gpu_task = gpu_progress.add_task("", total=100)

    with Live(refresh_per_second=4, screen=True) as live:
        low_warned = False
        while proc.poll() is None:
            now = time.time()
            if last_extend[0] > state.start:
                local_deadline[0] = max(local_deadline[0], last_extend[0] + EXTEND_SHORTCUT_SECONDS)
            remote_remaining = sync_remote_remaining_seconds(sid, state, timeout_secs, now)
            if remote_remaining is not None:
                local_deadline[0] = max(local_deadline[0], now + remote_remaining)
            remaining = max(0, int(local_deadline[0] - now))
            span = local_deadline[0] - state.start
            elapsed = min(now - state.start, span)
            main_progress.update(main_task, total=span, completed=elapsed)

            try:
                if maybe_handle_suspend(proc, state, ignore_sleep, live):
                    continue
            except RuntimeError as exc:
                stop_process(str(exc))

            state.last_render = now

            if remaining > 0 and remaining <= LOW_TIME_WARN_SECONDS and not low_warned:
                low_warned = True
                live.console.print(
                    f"\n  [bold yellow]⚠ Less than {LOW_TIME_WARN_SECONDS // 60} minutes remaining. "
                    "Press x to extend +30m.[/]"
                )

            idle_message = maybe_handle_idle(state, ignore_sleep, now)
            if idle_message:
                stop_process(idle_message)

            if now - state.last_parse >= LOG_PARSE_INTERVAL:
                state.last_parse = now
                buffered_lines = list(output_buffer)
                errors = extract_errors(buffered_lines)
                if errors:
                    label, err_line = errors[0]
                    ctx = error_context(buffered_lines, err_line)
                    if is_recoverable_server_error(label):
                        output_buffer.clear()
                        live.console.print(
                            f"\n  [bold yellow]⚠ {label}. Waiting for replacement container...[/]"
                        )
                    else:
                        live.stop()
                        print(f"\n  ✕ Error detected: {label}")
                        print(f"  {'─' * 50}")
                        for ctx_line in ctx:
                            print(f"  {ctx_line}")
                        print(f"  {'─' * 50}")
                        stop_process(f"Session stopped: {label}", exit_code=1)

                extract_dashboard_metrics(buffered_lines, state)
                real_base_url = extract_modal_dev_base_url(buffered_lines)
                if real_base_url:
                    current_url[0] = real_base_url
                    current_api_url[0] = make_api_url_from_base(real_base_url, sid)
                    if not warmup_sent[0]:
                        warmup_sent[0] = True
                        threading.Thread(
                            target=_send_warmup_request,
                            args=(current_api_url[0], model_name, api_key),
                            daemon=True,
                        ).start()
                modal_run_id = extract_modal_run_id(buffered_lines)
                if modal_run_id:
                    state.modal_run_id = modal_run_id
                if state.gpu_cache != "?":
                    gpu_progress.update(gpu_task, completed=float(state.gpu_cache))

            grid = Table.grid(expand=True)
            grid.add_column(ratio=1)
            grid.add_row(build_dashboard_table(current_url[0], model_name, gpu_tier, remaining, elapsed, state, ignore_sleep))
            grid.add_row(Panel(main_progress, border_style="dim"))
            if state.gpu_cache != "?":
                grid.add_row(Panel(gpu_progress, border_style="dim"))
            hint = (
                build_curl_command(current_api_url[0], model_name, api_key)
                if current_api_url[0]
                else "waiting for server..."
            )
            grid.add_row(
                Panel(
                    Text(f"[x] extend +30m | Ctrl+C to stop | {hint}", style="dim"),
                    border_style="dim",
                    expand=True,
                )
            )
            live.update(grid)
            time.sleep(RENDER_INTERVAL)

    returncode = proc.poll()
    if returncode not in (None, 0) and not killed[0]:
        raise ProcessFailure(returncode, list(output_buffer)[-EXIT_LOG_TAIL_LINES:])

    return killed[0]


def _resolve_provider(args: argparse.Namespace):
    from src.providers import get_provider, resolve_provider_name

    raw = getattr(args, "provider", "") or ""
    try:
        name = resolve_provider_name(raw)
    except ValueError as exc:
        print(f"  {exc}")
        sys.exit(1)
    return get_provider(name)


def cmd_providers(args: argparse.Namespace) -> None:
    del args
    from rich.console import Console
    from rich.table import Table

    from src.providers import (
        PROVIDER_ENV_VAR,
        get_config_path,
        get_provider_config_path,
        list_providers,
        load_default_provider,
    )

    default_provider = load_default_provider() or os.environ.get(PROVIDER_ENV_VAR, "") or "(none)"
    table = Table(title="Supported Providers", expand=True)
    table.add_column("Aspect", style="bold")
    providers = list_providers()
    for p in providers:
        table.add_column(f"{p.info.display_name} ({p.info.name})")

    table.add_row("Focus", *(p.info.focus for p in providers))
    table.add_row("Free tier / credits", *(p.info.free_tier for p in providers))
    table.add_row("Paid plans", *(p.info.paid_plans for p in providers))
    table.add_row("Idle behavior", *(p.info.idle_behavior for p in providers))
    table.add_row("GPUs", *(p.info.gpus for p in providers))
    table.add_row("Credit expiry", *(p.info.credit_expiry for p in providers))
    table.add_row("deploy", *("yes" if p.info.supports_deploy else "no" for p in providers))
    table.add_row("extend", *("yes" if p.info.supports_extend else "no" for p in providers))
    table.add_row("Persistent Volumes", *("yes" if p.info.supports_persistent_volumes else "no" for p in providers))
    table.add_row("Config file", *(str(get_provider_config_path(p.info.name)) for p in providers))

    Console().print(table)
    print(f"\n  Default provider: {default_provider} (config: {get_config_path()})")
    print(f"  Override with: --provider <name>, {PROVIDER_ENV_VAR}=<name>, or `modserve use <name>`")


def cmd_use(args: argparse.Namespace) -> None:
    from src.providers import save_default_provider

    try:
        path = save_default_provider(args.provider)
    except ValueError as exc:
        print(f"  {exc}")
        sys.exit(1)
    print(f"  Default provider set to '{args.provider.lower()}' ({path}).")


def cmd_usage(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    provider.usage()


def cmd_ui(args: argparse.Namespace) -> None:
    del args
    from src.tui import launch_tui

    code = launch_tui()
    if code != 0:
        sys.exit(code)


def cmd_auth(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    if provider.info.name == "modal":
        print()
        print(AUTH_LOGO)
        print()
    provider.auth()


def cmd_deploy(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    if provider.info.external_runner:
        provider.deploy()
        sys.exit(1)

    if not ensure_auth():
        sys.exit(1)

    selection = resolve_model_selection(args)
    _apply_docker_image(getattr(args, "image", ""), selection.model_name, selection.gguf_filename, _device(args))
    try:
        requested_gpu = normalize_gpu_tier(args.gpu)
    except ValueError as exc:
        print(f"  {exc}")
        sys.exit(1)
    if getattr(args, "cpu", False):
        requested_gpu = "CPU"
    try:
        timeout_secs = parse_duration(args.timeout)
    except ValueError:
        print(f"  Invalid duration: {args.timeout}")
        sys.exit(1)
    model_info = print_model_estimate(selection.model_name, args.hf_token or "", selection.gguf_filename)
    gpu_tier, cache_type = resolve_gpu_tier(requested_gpu, model_info["params_b"], args.force, model_info.get("file_size_gb"), args.ctx_size)
    args.cache_type_k = cache_type
    args.cache_type_v = cache_type
    port = args.port
    config = build_session_config(args, selection, timeout_secs, gpu_tier, port, model_info.get("file_size_gb"))
    print_run_summary(args, gpu_tier, timeout_secs)
    prompt_for_confirmation(args.yes)
    store_session(config)

    env = build_modal_serve_dev_env(config.suffix, config.sid, config.gpu_tier)
    env.update(build_modal_runtime_env(config))

    print(f"  Deploying {config.model_id} ({config.gpu_tier}, llamacpp)...")
    try:
        result = subprocess.run(
            ["modal", "deploy", str(MODAL_ROOT)],
            env=env, capture_output=True, text=True,
        )
    except BaseException:
        delete_session(config.sid)
        raise
    if result.returncode != 0:
        delete_session(config.sid)
        print(f"  Deploy failed (code {result.returncode}):")
        for line in result.stderr.strip().split("\n"):
            print(f"    {line}")
        sys.exit(1)

    ws = get_workspace()
    url = make_url(ws, config.gpu_tier, config.sid, config.suffix)
    print(f"  URL:  {url}")
    print(f"  API:  {make_api_url(ws, config.gpu_tier, config.sid, config.suffix)}")


def cmd_run(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    if provider.info.external_runner:
        if not provider.ensure_auth():
            sys.exit(1)
        selection = resolve_model_selection(args)
        try:
            requested_gpu = "CPU" if getattr(args, "cpu", False) else (args.gpu or "")
            if requested_gpu:
                requested_gpu = provider.normalize_gpu(requested_gpu)
        except ValueError as exc:
            print(f"  {exc}")
            sys.exit(1)
        try:
            timeout_secs = parse_duration(args.timeout)
        except ValueError:
            print(f"  Invalid duration: {args.timeout}")
            sys.exit(1)
        model_info = print_model_estimate(selection.model_name, args.hf_token or "", selection.gguf_filename)
        gpu_tier, cache_type = resolve_gpu_tier(
            requested_gpu, model_info["params_b"], args.force, model_info.get("file_size_gb"),
            args.ctx_size, tiers=provider.info.gpu_tiers, image="",
        )
        args.cache_type_k = cache_type
        args.cache_type_v = cache_type
        config = build_session_config(args, selection, timeout_secs, gpu_tier, args.port, image="")
        print(f"  Provider: {provider.info.display_name} ({provider.info.name})")
        if provider.info.cost_unit == "cu":
            cu_rate = provider.info.gpu_tiers.get(gpu_tier, {}).get("cu_per_hour", 0)
            est_cu = cu_rate * (timeout_secs / 3600)
            print(f"  GPU:      {gpu_tier} (~{cu_rate:.1f} CUs/h)")
            print(f"  Duration: {args.timeout} (~{est_cu:.1f} CUs est.)")
        else:
            print(f"  GPU:      {gpu_tier} (free quota)")
            print(f"  Duration: {args.timeout} (spends up to {timeout_secs / 3600:g}h of the weekly quota)")
        print()
        prompt_for_confirmation(args.yes)
        code = provider.run(config, keep_alive=args.keep_alive)
        if code != 0:
            sys.exit(code)
        return

    if not ensure_auth():
        sys.exit(1)

    selection = resolve_model_selection(args)
    _apply_docker_image(getattr(args, "image", ""), selection.model_name, selection.gguf_filename, _device(args))
    try:
        requested_gpu = normalize_gpu_tier(args.gpu)
    except ValueError as exc:
        print(f"  {exc}")
        sys.exit(1)
    if getattr(args, "cpu", False):
        requested_gpu = "CPU"
    args.ignore_sleep = args.ignore_sleep or args.keep_alive
    try:
        timeout_secs = parse_duration(args.timeout)
    except ValueError:
        print(f"  Invalid duration: {args.timeout}")
        sys.exit(1)
    port = args.port
    model_info = print_model_estimate(selection.model_name, args.hf_token or "", selection.gguf_filename)
    gpu_tier, cache_type = resolve_gpu_tier(requested_gpu, model_info["params_b"], args.force, model_info.get("file_size_gb"), args.ctx_size)
    args.cache_type_k = cache_type
    args.cache_type_v = cache_type
    config = build_session_config(args, selection, timeout_secs, gpu_tier, port, model_info.get("file_size_gb"))
    gpu_info = print_run_summary(args, gpu_tier, timeout_secs)
    prompt_for_confirmation(args.yes)
    store_session(config)

    workspace = get_workspace()
    public_url = make_url(workspace, config.gpu_tier, config.sid, config.suffix)

    if args.keep_alive:
        print_keep_alive_details(config, public_url, gpu_info, args.timeout)
        return

    try:
        proc = start_modal_serve_process(config)
    except BaseException:
        delete_session_unless_cancelled(config.sid)
        raise
    try:
        live_dashboard(
            config.sid,
            config.timeout_secs,
            proc,
            make_dev_url(workspace, config.gpu_tier, config.sid, config.suffix),
            make_api_url(workspace, config.gpu_tier, config.sid, config.suffix, dev=True),
            config.model_id,
            config.gpu_tier,
            api_key=config.api_key,
            ignore_sleep=args.ignore_sleep,
        )
    except ProcessFailure as exc:
        print()
        print(exc.format_message(), file=sys.stderr)
        sys.exit(1)
    finally:
        delete_session_unless_cancelled(config.sid)


def session_url_from_record(sid: str, record: dict[str, Any]) -> str:
    return make_url(
        get_workspace(),
        record.get("gpu", DEFAULT_GPU),
        sid,
        record.get("suffix", ""),
    )


def cmd_ps_modal() -> None:
    if not ensure_auth():
        sys.exit(1)

    sessions = get_sessions()
    keys = list(sessions.keys())
    if not keys:
        print("  No active sessions.")
        return

    for sid in keys:
        record = sessions.get(sid, {})
        model = record.get("model_id", "?")
        gpu = record.get("gpu", "?")
        timeout = record.get("timeout", "?")
        suffix = record.get("suffix", "")
        tag = f"[{suffix}]" if suffix else ""
        url = session_url_from_record(str(sid), record)
        print(f"  {str(sid):20s}  {str(model):40s}  {str(gpu):6s}  llamacpp  {str(timeout)+'s':8s}  {url}  {tag}")


def cancel_modal_session(sid: str) -> None:
    if not ensure_auth():
        sys.exit(1)

    sessions = get_sessions()
    config = sessions.get(sid)
    if not config:
        print(f"  Session '{sid}' not found.")
        return
    config["cancelled"] = True
    sessions[sid] = config
    print(f"  Session '{sid}' cancelled.")


def open_modal_session(sid: str) -> None:
    if not ensure_auth():
        sys.exit(1)

    import webbrowser

    sessions = get_sessions()
    record = sessions.get(sid)
    if not record:
        print(f"  Session '{sid}' not found.")
        return
    url = session_url_from_record(sid, record)
    webbrowser.open(url)
    print(f"  Opened: {url}")


def cmd_ps(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    provider.ps()


def cmd_cancel(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    sid = resolve_session_id(args.session)
    provider.cancel(sid)


def cmd_open(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    sid = resolve_session_id(args.session)
    provider.open(sid)


def cmd_extend(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    if provider.info.external_runner:
        provider.extend()
        sys.exit(1)

    if not ensure_auth():
        sys.exit(1)

    try:
        seconds = parse_duration(args.time)
    except ValueError:
        print(f"  Invalid duration: {args.time}")
        sys.exit(1)

    sid = resolve_session_id(args.session)
    extend_session(sid, seconds)
    print(f"  Session '{sid}' extended by {args.time}.")


def _provider_choices() -> tuple[str, ...]:
    from src.providers import PROVIDERS

    return tuple(PROVIDERS.keys())


def _add_provider_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        choices=_provider_choices(),
        default="",
        help="Compute provider (or set MODSERVE_PROVIDER / run `modserve use <provider>`)",
    )


def _apply_engine(args: argparse.Namespace) -> None:
    """Precedence: --engine/--engine-cmd > env > config (`engine`, `engine_cmd`, `engine_health`)."""
    from src.engines import ENGINES
    from src.providers import load_config

    cfg = load_config()
    name = getattr(args, "engine", "") or os.environ.get("MODSERVE_ENGINE") or cfg.get("engine", "")
    if name and name not in ENGINES:
        print(f"  Unknown engine '{name}'. Available: {', '.join(ENGINES)}", file=sys.stderr)
        sys.exit(2)
    if not name:
        from src.providers import engine_for_image

        image = getattr(args, "image", "") or os.environ.get("MODSERVE_IMAGE", "") or str(cfg.get("docker_image", ""))
        name = engine_for_image(image, default="") if image else ""
    if name:
        os.environ["MODSERVE_ENGINE"] = name
    cmd = getattr(args, "engine_cmd", "") or os.environ.get("MODSERVE_ENGINE_CMD") or cfg.get("engine_cmd", "")
    if cmd:
        os.environ["MODSERVE_ENGINE_CMD"] = cmd
    health = os.environ.get("MODSERVE_ENGINE_HEALTH") or cfg.get("engine_health", "")
    if health:
        os.environ["MODSERVE_ENGINE_HEALTH"] = health


def _device(args: argparse.Namespace) -> str:
    """"cpu" when the run asks for the CPU machine (--cpu or --gpu CPU)."""
    return "cpu" if getattr(args, "cpu", False) or str(getattr(args, "gpu", "") or "").upper() == "CPU" else "gpu"


def _apply_docker_image(cli_image: str, model_name: str = "", gguf_filename: str = "", device: str = "gpu") -> None:
    """Precedence: --image > $MODSERVE_IMAGE > config `docker_image` > built-in default.

    The chosen value may be "auto", which is resolved against `model_name`.
    """
    from src.providers import DEFAULT_DOCKER_IMAGE, resolve_docker_image

    choice = cli_image or os.environ.get("MODSERVE_IMAGE", "")
    engine = os.environ.get("MODSERVE_ENGINE") or "llamacpp"
    image = resolve_docker_image(model_name, choice, gguf_filename, engine, device)
    if device == "cpu":
        from src.providers import image_warnings

        for note in image_warnings(model_name, gguf_filename, device, image):
            print(f"  ⚠ {note}")
    if cli_image or os.environ.get("MODSERVE_IMAGE") or image != DEFAULT_DOCKER_IMAGE:
        os.environ["MODSERVE_IMAGE"] = image


_ENGINE_HELP = "Inference engine: llamacpp (default) or custom (any OpenAI-compatible image; needs --image and --engine-cmd)"
_ENGINE_CMD_HELP = "Custom engine start command template; placeholders: {model} {port} {ctx_size} {api_key}"
_IMAGE_HELP = "Docker image for llama-server (default: config `docker_image`; non-turbo images need --cache-type-k q8_0)"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="Deploy or run Hugging Face GGUF models across compute providers (Modal, Google Colab, Kaggle).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s providers
  %(prog)s use modal
  %(prog)s run --provider modal --gguf-model Qwen/Qwen3.5-4B-GGUF --timeout 2h
  %(prog)s run --provider colab --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu T4 --timeout 2h
  %(prog)s run --provider kaggle --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu T4 --timeout 2h
  %(prog)s deploy --provider modal --gguf-model unsloth/Qwen3.5-4B-GGUF --timeout 1h --gpu T4
  %(prog)s usage --provider colab

First time? Run:  %(prog)s auth --provider modal   (or colab, kaggle)
""",
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("providers", help="Compare supported providers and show default").set_defaults(func=cmd_providers)

    use_parser = sub.add_parser("use", help="Save the default compute provider")
    use_parser.add_argument("provider", choices=_provider_choices(), help="Provider name")
    use_parser.set_defaults(func=cmd_use)

    usage_parser = sub.add_parser("usage", help="Show provider quota/compute-unit usage")
    _add_provider_arg(usage_parser)
    usage_parser.set_defaults(func=cmd_usage)

    sub.add_parser("ui", help="Launch interactive TUI (requires `textual`)").set_defaults(func=cmd_ui)

    auth_parser = sub.add_parser("auth", help="Authenticate with the selected provider")
    _add_provider_arg(auth_parser)
    auth_parser.set_defaults(func=cmd_auth)

    deploy_parser = sub.add_parser("deploy", help="Deploy as a persistent web endpoint (Modal)")
    _add_provider_arg(deploy_parser)
    deploy_parser.add_argument("--gguf-model", required=True, help="GGUF model repo (or repo:filename)")
    deploy_parser.add_argument("--timeout", default=DEFAULT_TIMEOUT, help=f"Duration: 30m, 1h, 2h, 1d (default: {DEFAULT_TIMEOUT})")
    deploy_parser.add_argument("--gpu", default="", help="GPU tier (default: auto): T4, L4, A10G, A100, A100-80GB, H100")
    deploy_parser.add_argument("--cpu", action="store_true", help="Run on CPU only (cheapest, slowest)")
    deploy_parser.add_argument("--image", default="", help=_IMAGE_HELP)
    deploy_parser.add_argument("--engine", default="", help=_ENGINE_HELP)
    deploy_parser.add_argument("--engine-cmd", default="", help=_ENGINE_CMD_HELP)
    deploy_parser.add_argument("--hf-token", default="", help="Hugging Face token (for gated models)")
    deploy_parser.add_argument("--api-key", default="", help="Protect endpoint with Bearer auth")
    deploy_parser.add_argument("--session", default="", help="Session name for multiple concurrent models")
    deploy_parser.add_argument("--suffix", default="", help="Deployment suffix (changes base URL)")
    deploy_parser.add_argument("--port", type=parse_port, default=8080, help="Container port (default: 8080)")
    deploy_parser.add_argument("--ctx-size", type=parse_ctx_size, default=_default_ctx_size(), help="Context window in tokens, supports K suffix (default: config `ctx_size`, else 220k)")
    deploy_parser.add_argument("--extra-args", default=_default_extra_args(), help="Extra args appended to the engine command, e.g. \"--rope-scaling yarn --jinja\" (default: config `extra_args`)")
    deploy_parser.add_argument("--cache-type-k", "--ctk", default=DEFAULT_CACHE_TYPE_K, help=f"KV cache type for K (default: {DEFAULT_CACHE_TYPE_K}; TheTom fork: turbo4, turbo3, turbo2)")
    deploy_parser.add_argument("--cache-type-v", "--ctv", default=DEFAULT_CACHE_TYPE_V, help=f"KV cache type for V (default: {DEFAULT_CACHE_TYPE_V}; TheTom fork: turbo4, turbo3, turbo2)")
    deploy_parser.add_argument("--batch-size", type=parse_ctx_size, default=DEFAULT_BATCH_SIZE, help=f"Prompt processing batch size (default: {DEFAULT_BATCH_SIZE}; higher = faster prefill, more VRAM)")
    deploy_parser.add_argument("--ubatch-size", type=parse_ctx_size, default=DEFAULT_UBATCH_SIZE, help=f"Physical dispatch batch size (default: {DEFAULT_UBATCH_SIZE}; primary TTFT knob)")
    deploy_parser.add_argument("--dflash-model", "--hfd", default="", help="Hugging Face DFlash draft model (repo or repo:quant)")
    deploy_parser.add_argument("--spec-type", default="ngram-mod", help="Speculative decoding type (use draft-dflash with --dflash-model)")
    deploy_parser.add_argument("--spec-draft-n-max", type=int, default=7, help="Maximum DFlash draft tokens (default: 7)")
    deploy_parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    deploy_parser.add_argument("--force", action="store_true", help="Skip GPU fit check")
    deploy_parser.add_argument("--sift", dest="sift", action="store_true", help=argparse.SUPPRESS)
    deploy_parser.add_argument("--no-sift", dest="sift", action="store_false", help="Disable ContextSift prompt compression (default: enabled)")
    deploy_parser.set_defaults(sift=True)
    deploy_parser.set_defaults(func=cmd_deploy)

    run_parser = sub.add_parser("run", help="Start an inference session")
    _add_provider_arg(run_parser)
    run_parser.add_argument("--gguf-model", required=True, help="GGUF model repo (or repo:filename)")
    run_parser.add_argument("--timeout", default=DEFAULT_TIMEOUT, help=f"Duration: 30m, 1h, 2h, 1d (default: {DEFAULT_TIMEOUT})")
    run_parser.add_argument("--gpu", default="", help="GPU tier (default: auto): T4, L4, A10G, A100, A100-80GB, H100")
    run_parser.add_argument("--cpu", action="store_true", help="Run on CPU only (cheapest, slowest)")
    run_parser.add_argument("--image", default="", help=_IMAGE_HELP)
    run_parser.add_argument("--engine", default="", help=_ENGINE_HELP)
    run_parser.add_argument("--engine-cmd", default="", help=_ENGINE_CMD_HELP)
    run_parser.add_argument("--hf-token", default="", help="Hugging Face token (for gated models)")
    run_parser.add_argument("--api-key", default="", help="Protect endpoint with Bearer auth")
    run_parser.add_argument("--session", default="", help="Session name for multiple concurrent models")
    run_parser.add_argument("--suffix", default="", help="Deployment suffix (changes base URL)")
    run_parser.add_argument("--keep-alive", action="store_true", help="Keep server running after CLI exits")
    run_parser.add_argument("--port", type=parse_port, default=8080, help="Container port (default: 8080)")
    run_parser.add_argument("--ctx-size", type=parse_ctx_size, default=_default_ctx_size(), help="Context window in tokens, supports K suffix (default: config `ctx_size`, else 220k)")
    run_parser.add_argument("--extra-args", default=_default_extra_args(), help="Extra args appended to the engine command, e.g. \"--rope-scaling yarn --jinja\" (default: config `extra_args`)")
    run_parser.add_argument("--cache-type-k", "--ctk", default=DEFAULT_CACHE_TYPE_K, help=f"KV cache type for K (default: {DEFAULT_CACHE_TYPE_K}; TheTom fork: turbo4, turbo3, turbo2)")
    run_parser.add_argument("--cache-type-v", "--ctv", default=DEFAULT_CACHE_TYPE_V, help=f"KV cache type for V (default: {DEFAULT_CACHE_TYPE_V}; TheTom fork: turbo4, turbo3, turbo2)")
    run_parser.add_argument("--batch-size", type=parse_ctx_size, default=DEFAULT_BATCH_SIZE, help=f"Prompt processing batch size (default: {DEFAULT_BATCH_SIZE}; higher = faster prefill, more VRAM)")
    run_parser.add_argument("--ubatch-size", type=parse_ctx_size, default=DEFAULT_UBATCH_SIZE, help=f"Physical dispatch batch size (default: {DEFAULT_UBATCH_SIZE}; primary TTFT knob)")
    run_parser.add_argument("--dflash-model", "--hfd", default="", help="Hugging Face DFlash draft model (repo or repo:quant)")
    run_parser.add_argument("--spec-type", default="ngram-mod", help="Speculative decoding type (use draft-dflash with --dflash-model)")
    run_parser.add_argument("--spec-draft-n-max", type=int, default=7, help="Maximum DFlash draft tokens (default: 7)")
    run_parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    run_parser.add_argument("--force", action="store_true", help="Skip GPU fit check")
    run_parser.add_argument("--ignore-sleep", action="store_true", help="Ignore system sleep/idle — keep session alive")
    run_parser.add_argument("--sift", dest="sift", action="store_true", help=argparse.SUPPRESS)
    run_parser.add_argument("--no-sift", dest="sift", action="store_false", help="Disable ContextSift prompt compression (default: enabled)")
    run_parser.set_defaults(sift=True)
    run_parser.set_defaults(func=cmd_run)

    ps_parser = sub.add_parser("ps", help="List active sessions")
    _add_provider_arg(ps_parser)
    ps_parser.set_defaults(func=cmd_ps)

    cancel_parser = sub.add_parser("cancel", help="Cancel a running session")
    _add_provider_arg(cancel_parser)
    cancel_parser.add_argument("--session", default=DEFAULT_SESSION_ID, help="Session name (default: current)")
    cancel_parser.set_defaults(func=cmd_cancel)

    open_parser = sub.add_parser("open", help="Open session URL in browser")
    _add_provider_arg(open_parser)
    open_parser.add_argument("--session", default=DEFAULT_SESSION_ID, help="Session name (default: current)")
    open_parser.set_defaults(func=cmd_open)

    extend_parser = sub.add_parser("extend", help="Extend a running session by N minutes (Modal)")
    _add_provider_arg(extend_parser)
    extend_parser.add_argument("--session", default=DEFAULT_SESSION_ID, help="Session name (default: current)")
    extend_parser.add_argument("--time", "-t", default="30m", help="Duration to extend: 30m, 1h, 2h (default: 30m)")
    extend_parser.set_defaults(func=cmd_extend)

    args = parser.parse_args()
    _apply_engine(args)
    args.func(args)


if __name__ == "__main__":
    main()
