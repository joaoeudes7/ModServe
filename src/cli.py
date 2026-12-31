from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import json
import math
import os
import shutil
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
from src.providers import LLM_GPU_TIERS, USER_AGENT, load_default_provider  # noqa: E402
from src.providers import parse_ctx_size  # noqa: E402  (re-exported for callers/tests)

DEFAULT_TIMEOUT_SECS = 14400
DEFAULT_CACHE_TYPE_K = "q8_0"  # fallback for records without a cache type: valid on every image (turbo* is fork-only)
AUTO_CACHE_TYPE = "auto"  # CLI/TUI default: resolved per image (turbo4 where supported)
DEFAULT_CACHE_TYPE_V = "q8_0"
DEFAULT_BATCH_SIZE = 8192
DEFAULT_UBATCH_SIZE = 2048
from src.sizing import (  # noqa: E402,F401  (re-exported for callers/tests)
    FIT_COMFORT,
    vram_load,
    GGUF_RUNTIME_OVERHEAD_GB,
    GGUF_VRAM_GB_PER_BILLION_PARAMS,
    KV_CACHE_FACTOR,
    KV_CACHE_GB_PER_16K,
    estimate_gguf_vram,
    estimate_vram_from_file_size,
    fitting_tiers,
    sorted_tiers,
    tier_cost,
    tier_hourly_cost,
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
    (r"unknown model architecture", "Model architecture not supported by this image"),
    (r"unknown speculative type", "This image's llama.cpp is too old for this speculative decoding type"),
    (r"ERROR: engine server exited with code \d+ during startup", "Server failed to start"),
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
    capacity_wait: int = 0  # Colab/Vast.ai/RunPod: seconds to keep retrying when capacity/offers are missing
    fallback_gpus: tuple[str, ...] = ()  # Colab/RunPod: then try these, in order (only those the model fits)
    image: str = ""  # Docker image in use (RunPod Pod; empty for Modal/notebook providers)
    file_size_gb: float | None = None  # weights size for download/transfer cost estimates
    required_vram_gb: float = 0.0  # model VRAM from sizing.py (Vast.ai offer selection)
    gpu_filter: str = ""  # canonical --gpu filter when the user asked for one
    max_price: str = ""  # --max-price override for marketplace providers
    yes: bool = False  # --yes: skip the provider's own offer confirmation
    pre_start: str = ""  # user hooks (src/providers/hooks.py), resolved here: the remote has no config
    post_start: str = ""
    binary: str = ""
    drop_flags: tuple[str, ...] = ()

    @property
    def ngl(self) -> int:
        return 0 if self.gpu_tier == "CPU" else 999

    def to_session_payload(self) -> dict[str, Any]:
        hooks = {"pre_start": self.pre_start, "post_start": self.post_start,
                 "binary": self.binary, "drop_flags": list(self.drop_flags)}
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
            **{key: value for key, value in hooks.items() if value},  # only what the user configured
            "max_containers": self.max_containers,
            "sift": self.sift,
            "cancelled": False,
        }
        if self.extra_args:
            payload["extra_args"] = self.extra_args
        if self.image:
            payload["image"] = self.image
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
    from src.providers.modal import has_modal_credentials

    if not has_modal_credentials():
        print("  Modal not authenticated.")
        print("  Run:  modserve auth")
        print("  Or:   export MODAL_TOKEN_ID=...")
        print("        export MODAL_TOKEN_SECRET=...")
        return False
    return True


def get_sessions():
    import modal

    return modal.Dict.from_name("llm-sessions", create_if_missing=True)


def get_running_session(sid: str) -> dict[str, Any] | None:
    """A running session's record: notebook/marketplace runs live in a local file, Modal ones in the Modal Dict."""
    from src.local_sessions import load_local_sessions

    local = load_local_sessions().get(sid)
    if local:
        return local
    try:
        raw = get_sessions().get(sid)
    except Exception:
        return None
    return raw if isinstance(raw, dict) else None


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


def estimate_model_params(model_id: str, hf_token: str = "", gguf_filename: str = "", progress: Any = None) -> dict:
    from huggingface_hub import hf_hub_download

    result: dict[str, Any] = {"params_b": None, "file_size_gb": None}

    def _set(key: str, value: Any) -> None:
        result[key] = value
        if progress is not None:
            progress({key: value})

    if gguf_filename:
        from src.gguf_files import gguf_total_size
        from src.gguf_meta import fetch_gguf_dims

        if not gguf_filename.lower().endswith(".gguf"):  # a `repo:Q4_K_M` quant tag: size the file it points to
            from src.gguf_files import resolve_quant_file

            gguf_filename = resolve_quant_file(model_id, gguf_filename, hf_token) or gguf_filename
        file_size = gguf_total_size(model_id, gguf_filename, hf_token) or get_gguf_file_size(model_id, gguf_filename, hf_token)
        if file_size:
            _set("file_size_gb", round(file_size / 1e9, 2))  # GB, like the TUI (all shards of a split file summed)
        _set("dims", fetch_gguf_dims(model_id, gguf_filename, hf_token or None, timeout=8))  # real KV cache size, or None

    try:
        config_path = hf_hub_download(model_id, "config.json", token=hf_token or None)
        with open(config_path) as file_obj:
            config = json.load(file_obj)
    except Exception as exc:
        _set("error", str(exc))
        return result

    hidden = config.get("hidden_size") or config.get("d_model") or 0
    layers = config.get("num_hidden_layers") or config.get("num_layers") or config.get("n_layer") or 0
    vocab = config.get("vocab_size") or 0
    heads = config.get("num_attention_heads") or 0
    kv_heads = config.get("num_key_value_heads") or heads
    head_dim = config.get("head_dim") or (hidden // heads if heads else 0)
    intermediate = config.get("intermediate_size") or hidden * 4

    if not hidden or not layers or not vocab:
        _set("error", "Cannot estimate size")
        return result

    embed = hidden * vocab
    attn = layers * 4 * hidden * (head_dim * 2 * kv_heads if kv_heads else hidden)
    mlp = layers * 3 * hidden * intermediate
    params = (embed + attn + mlp) / 1e9

    _set("params_b", round(params, 1))
    _set("model_type", config.get("model_type", "unknown"))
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


def recommend_gpu(params_b: float | None, file_size_gb: float | None = None, ctx_size: int = 16384, cache_type: str | None = None, tiers: dict[str, dict] | None = None, dims: Any = None) -> str:
    """Smallest fitting tier of `tiers`; the largest one when none fits (check_gpu_fit then reports it)."""
    if file_size_gb is not None:
        required_vram = estimate_vram_from_file_size(file_size_gb, ctx_size, cache_type, dims)
    elif params_b is not None:
        required_vram = estimate_gguf_vram(params_b, ctx_size, cache_type, dims)
    else:
        return DEFAULT_GPU

    fit = best_gpu_for_vram(required_vram, tiers)
    if fit:
        return fit[0]
    return gpu_tiers_auto(tiers)[-1][0]


def check_gpu_fit(params_b: float | None, gpu: str, file_size_gb: float | None = None, ctx_size: int = 16384, cache_type: str | None = None, tiers: dict[str, dict] | None = None, dims: Any = None) -> tuple[bool, str, str]:
    if params_b is None and file_size_gb is None:
        return True, "", ""

    tiers = tiers or GPU_TIERS
    gpu_info = tiers.get(gpu)
    if not gpu_info:
        return True, "", ""

    if file_size_gb is not None:
        required_vram = estimate_vram_from_file_size(file_size_gb, ctx_size, cache_type, dims)
        model_desc = f"{file_size_gb:.1f} GB file"
    else:
        required_vram = estimate_gguf_vram(params_b, ctx_size, cache_type, dims)
        model_desc = f"~{params_b}B params"

    from src.sizing import USABLE_VRAM_FRACTION

    available_vram = gpu_info["vram"] * USABLE_VRAM_FRACTION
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
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ENV", "MODAL_CONFIG_PATH",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
    "MODSERVE_SUFFIX", "MODSERVE_REGION", "MODSERVE_SIFT", "MODSERVE_IMAGE",
    "MODSERVE_PIN_IMAGE", "MODSERVE_PROVIDER",
    "MODSERVE_CONFIG_PATH", "MODSERVE_CONFIG_DIR",
    "MODSERVE_ENGINE", "MODSERVE_ENGINE_CMD", "MODSERVE_ENGINE_HEALTH",
    "MODSERVE_DORY2_IMAGE", "MODSERVE_SLOT_TTL", "MODSERVE_CACHE_RAM",
})


def build_modal_env(suffix: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ALLOWED_ENV_VARS}
    if suffix:
        env["MODSERVE_SUFFIX"] = suffix
    return env


def get_default_hf_token() -> str:
    from src.providers import load_config

    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or str(load_config().get("hf_token", "") or "")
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
        image=record.get("image", ""),
        pre_start=record.get("pre_start", ""),
        post_start=record.get("post_start", ""),
        binary=record.get("binary", ""),
        drop_flags=tuple(record.get("drop_flags", ())),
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
        config = dataclasses.replace(config, suffix=suffix)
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


def _with_default_file(selection: ModelSelection, hf_token: str) -> ModelSelection:
    """`--gguf-model repo` with no file: pick the main model file ourselves.

    llama-server's own `-hf repo` choice is by name and can land on a DFlash drafter or mmproj sitting in the same repo
    (e.g. `neutrino-2-draft.gguf`, arch `dflash`), which then fails to load. Same file the TUI pre-selects.
    """
    if selection.gguf_filename or selection.model_name.startswith(("hf://", "/", ".", "~")) or "/" not in selection.gguf_model:
        return selection
    from src.gguf_files import default_model_index, list_repo_ggufs

    files = list_repo_ggufs(selection.gguf_model, hf_token or None)
    if files is None or not files.models:
        return selection
    choice = files.models[default_model_index(files.models)]
    others = len(files.models) - 1
    extra = f" ({others} other file{'s' if others != 1 else ''}; pass repo:file to choose)" if others else ""
    print(f"  Model file: {choice.filename}{extra}")
    return ModelSelection(selection.model_name, selection.gguf_model, choice.filename)


def _fit_with_cache(params_b: float | None, gpu: str, file_size_gb: float | None, ctx_size: int, tiers: dict[str, dict] | None = None, image: str | None = None, dims: Any = None, cache_request: str = "auto") -> tuple[str, float | None]:
    """Return the least aggressive cache type that fits `gpu`, or (default, None). Same rule as the TUI ("auto")."""
    from src.providers import DEFAULT_DOCKER_IMAGE, kv_cache_types_for_image
    from src.sizing import cache_ladder, fit_cache

    if image is None:
        image = os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE
    allowed = kv_cache_types_for_image(image)
    explicit = cache_request not in ("auto", "")
    if explicit:  # the user chose a KV cache type (TUI confirm, --cache-type-k): honour it, only judge the fit
        from src.providers import coerce_cache_type

        chosen = coerce_cache_type(cache_request, image)
        info = (tiers or GPU_TIERS).get(gpu)
        if file_size_gb is None or not info:
            return chosen, None
        need = estimate_vram_from_file_size(file_size_gb, ctx_size, chosen, dims)
        from src.sizing import USABLE_VRAM_FRACTION

        return chosen, (need if need <= info["vram"] * USABLE_VRAM_FRACTION else None)
    if file_size_gb is None:
        return cache_ladder(allowed)[0], None
    info = (tiers or GPU_TIERS).get(gpu)
    if not info:
        return cache_ladder(allowed)[0], None
    return fit_cache(file_size_gb, ctx_size, info["vram"], allowed, dims)


def resolve_gpu_tier(requested_gpu: str, params_b: float | None, force: bool, file_size_gb: float | None = None, ctx_size: int = 16384, tiers: dict[str, dict] | None = None, image: str | None = None, dims: Any = None, cache_request: str = "auto", cheapest: bool = False) -> tuple[str, str]:
    """Resolve the machine from the active provider's `tiers` (default: Modal), cheapest that fits.

    `image` is the Docker image in use ("" for runners without one). Returns (gpu_tier, cache_type).
    """
    if not requested_gpu:
        ordered = sorted(gpu_tiers_auto(tiers), key=lambda nt: (tier_cost(nt[1]), nt[1]["rank"])) if cheapest else gpu_tiers_auto(tiers)
        if file_size_gb is not None:
            tight: tuple[str, str] | None = None
            for name, info in ordered:
                cache, cache_vram = _fit_with_cache(params_b, name, file_size_gb, ctx_size, tiers, image, dims, cache_request)
                if cache_vram is None:
                    continue
                # Same rule as the TUI's effective_machine: headroom first, a tight fit only when nothing else fits.
                if vram_load(cache_vram, info["vram"]) <= FIT_COMFORT:
                    return name, cache
                tight = tight or (name, cache)
            if tight:
                return tight
        # Nothing fit the auto ladder: recommend with the cache type this image/request really uses, not a stale default.
        fallback_cache, _ = _fit_with_cache(params_b, "", file_size_gb, ctx_size, tiers, image, dims, cache_request)
        if cheapest:
            gpu = next(
                (name for name, _info in ordered
                 if check_gpu_fit(params_b, name, file_size_gb, ctx_size, fallback_cache, tiers, dims)[0]),
                ordered[-1][0] if ordered else recommend_gpu(params_b, file_size_gb, ctx_size, fallback_cache, tiers=tiers, dims=dims),
            )
        else:
            gpu = recommend_gpu(params_b, file_size_gb, ctx_size, fallback_cache, tiers=tiers, dims=dims)
        cache, _ = _fit_with_cache(params_b, gpu, file_size_gb, ctx_size, tiers, image, dims, cache_request)
        if not force:
            ok, message, suggestion = check_gpu_fit(params_b, gpu, file_size_gb, ctx_size, cache, tiers, dims)
            if not ok:
                print()
                print(message)
                print(suggestion)
                print("\n  To bypass: add --force")
                sys.exit(1)
        return gpu, cache

    cache, _ = _fit_with_cache(params_b, requested_gpu, file_size_gb, ctx_size, tiers, image, dims, cache_request)
    ok, message, suggestion = check_gpu_fit(params_b, requested_gpu, file_size_gb, ctx_size, cache, tiers, dims)
    if ok or force:
        return requested_gpu, cache

    print()
    print(message)
    print(suggestion)
    print()
    print("  To bypass: add --force")
    sys.exit(1)


def build_session_config(args: argparse.Namespace, selection: ModelSelection, timeout_secs: int, gpu_tier: str, port: int, file_size_gb: float | None = None, image: str | None = None, store_image: str = "", required_vram_gb: float = 0.0, gpu_filter: str = "") -> SessionConfig:
    """`image` is the Docker image in use; pass "" for runners without one (Colab/Kaggle: upstream llama-server)."""
    from src.providers import DEFAULT_DOCKER_IMAGE, coerce_cache_type

    if image is None:
        image = os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE
    for attr in ("cache_type_k", "cache_type_v"):
        requested = getattr(args, attr)
        supported = coerce_cache_type(requested, image)
        if supported != requested:
            if requested != "auto":
                print(f"  KV cache {requested} isn't supported by this image; using {supported}.")
            setattr(args, attr, supported)
    from src.providers import resolve_provider_name
    from src.providers.hooks import session_hooks

    try:
        provider_name = resolve_provider_name(getattr(args, "provider", None))
    except ValueError:  # none selected (library callers): only image hooks can apply
        provider_name = ""
    hooks, post_start = session_hooks(provider_name, image)
    extra_args = " ".join(p for p in (hooks.extra_args, getattr(args, "extra_args", "") or "") if p)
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
        extra_args=extra_args,
        pre_start=hooks.pre_start,
        post_start=post_start,
        binary=hooks.binary,
        drop_flags=hooks.drop_flags,
        ctk=args.cache_type_k,
        ctv=args.cache_type_v,
        batch_size=getattr(args, "batch_size", DEFAULT_BATCH_SIZE),
        ubatch_size=getattr(args, "ubatch_size", DEFAULT_UBATCH_SIZE),
        dflash_model=getattr(args, "dflash_model", ""),
        spec_type=getattr(args, "spec_type", "ngram-mod"),
        spec_draft_n_max=getattr(args, "spec_draft_n_max", 7),
        sift=getattr(args, "sift", True),
        max_containers=1,
        image=store_image,
        file_size_gb=file_size_gb,
        required_vram_gb=required_vram_gb,
        gpu_filter=gpu_filter,
        max_price=str(getattr(args, "max_price", "") or ""),
        yes=bool(getattr(args, "yes", False)),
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


def store_session(config: SessionConfig, provider: str = "") -> None:
    from src.providers import PROVIDERS

    sessions = get_sessions()
    payload = config.to_session_payload()
    # Launcher metadata (status line / reuse); kept out of to_session_payload to preserve its shape.
    payload["started_at"] = time.time()
    provider_name = provider or os.environ.get("MODSERVE_PROVIDER") or load_default_provider()
    payload["provider"] = provider_name
    info = PROVIDERS.get(provider_name).info if provider_name in PROVIDERS else None
    rate = tier_hourly_cost(info.gpu_tiers.get(config.gpu_tier, {})) if info is not None else None
    if rate is not None:
        payload["hourly_cost"] = rate
    previous = sessions.get(config.sid)
    if isinstance(previous, dict) and previous.get("deployed_app"):
        payload["deployed_app"] = previous["deployed_app"]  # `cancel` still has to stop that app
    sessions[config.sid] = payload


def extend_session(sid: str, seconds: int = 1800) -> bool:
    """Add `seconds` to the session's current deadline. False when there is no such session."""
    sessions = get_sessions()
    config = sessions.get(sid, {})
    if not config:
        return False
    deadline = config.get("expires_at") or float(config.get("started_at") or 0) + float(config.get("timeout") or 0)
    config["extended_until"] = max(time.time(), float(deadline), float(config.get("extended_until") or 0)) + seconds
    sessions[sid] = config
    return True


def play_alert() -> bool:
    """Play a short system sound. False when there is no player, so the caller can ring the terminal bell."""
    for player, sound in (
        ("afplay", "/System/Library/Sounds/Glass.aiff"),
        ("paplay", "/usr/share/sounds/freedesktop/stereo/complete.oga"),
    ):
        if shutil.which(player) and os.path.exists(sound):
            try:
                subprocess.Popen([player, sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                return True
            except OSError:
                break
    return False


def session_deadline(sid: str) -> float:
    """When the server will stop this session (epoch seconds), 0 when unknown or unreachable."""
    try:
        return float(get_sessions().get(sid, {}).get("expires_at") or 0)
    except Exception:
        return 0.0


def extend_session_safe(sid: str, seconds: int = 1800) -> bool:
    """Extend a session, returning False when the Modal dict is unreachable."""
    try:
        return extend_session(sid, seconds)
    except Exception:
        return False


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
    if config.get("cancelled") or config.get("deployed_app"):  # a deployed container reads its config from it
        return
    try:
        del sessions[sid]
    except KeyError:
        pass


def print_model_estimate(model_name: str, hf_token: str, gguf_filename: str = "", extra_gguf: str = "") -> dict[str, Any]:
    estimate_id = model_name
    if model_name.startswith("hf://"):
        parts = model_name.removeprefix("hf://").split("/")
        if len(parts) >= 2:
            estimate_id = f"{parts[0]}/{parts[1]}"
    print("  Checking model size...", end="", flush=True)
    result: dict[str, Any] = {"params_b": None, "file_size_gb": None}
    lock = threading.Lock()
    done = threading.Event()

    def _apply(partial: dict[str, Any]) -> None:  # the worker reports values as they are found, not only at the end
        with lock:
            if not done.is_set():
                result.update(partial)

    t = threading.Thread(
        target=lambda: _apply(estimate_model_params(estimate_id, hf_token, gguf_filename, progress=_apply)),
        daemon=True,
    )
    t.start()
    t.join(timeout=12)
    timed_out = t.is_alive()
    with lock:  # snapshot and ignore anything the still-running worker reports afterwards
        snapshot = dict(result)
        done.set()
    result = snapshot
    if timed_out:
        print(" (timeout, using partial info)")
    if extra_gguf.lower().endswith(".gguf") and ":" in extra_gguf and result.get("file_size_gb") is not None:
        from src.gguf_files import gguf_total_size  # the DFlash drafter sits in VRAM next to the model

        repo, _, name = extra_gguf.rpartition(":")
        extra = gguf_total_size(repo, name, hf_token or None)
        if extra:
            result["file_size_gb"] = round(result["file_size_gb"] + extra / 1e9, 2)
    if result.get("file_size_gb") is not None:
        print(f" {result['file_size_gb']:.1f} GB")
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
    print("  Engine: llamacpp")
    print("  Deployed (keep-alive): starts on the first request, scales to zero when idle")
    print(f"  URL:  {url}")
    print(f"  GPU:  {config.gpu_tier} (${gpu_info.get('cost_per_hour', 0):.2f}/h)")
    max_cost = gpu_info.get("cost_per_hour", 0) * (config.timeout_secs / 3600)
    print(f"  Cost: ${max_cost:.2f} max ({timeout_label})")
    print()
    print(f"  KV Cache: K={config.ctk} / V={config.ctv}")
    print()
    print(f"  {build_curl_command(f'{url}/v1/chat/completions', config.model_id, config.api_key)}")
    print()
    print(f"  Stop it with: modserve cancel --provider modal --session {config.sid}")


def _image_pin_env() -> dict[str, str]:
    """MODSERVE_IMAGE_REF when the run uses the mainline image (see `pinned_upstream_ref`)."""
    from src.providers import DEFAULT_DOCKER_IMAGE, UPSTREAM_CUDA_IMAGE, pinned_upstream_ref

    if (os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE) != UPSTREAM_CUDA_IMAGE:
        return {}
    ref = pinned_upstream_ref()
    return {"MODSERVE_IMAGE_REF": ref} if ref else {}


def start_modal_serve_process(config: SessionConfig) -> subprocess.Popen[str]:
    cmd = ["modal", "serve", str(MODAL_ROOT)]
    env = build_modal_serve_dev_env(config.suffix, config.sid, config.gpu_tier)
    env.update(build_modal_runtime_env(config))
    env.update(_image_pin_env())
    if not sys.stdout.isatty():
        env["COLUMNS"] = "220"  # a wrapped endpoint URL could not be read back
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


_GENERIC_KILL = "Server process killed (OOM or segfault)"


def extract_errors(lines: list[str]) -> list[tuple[str, str]]:
    """Most recent error in the window; a specific cause (bad architecture, failed start) beats the generic
    "Runner terminated" that always follows it."""
    generic: list[tuple[str, str]] = []
    for line in reversed(lines):
        stripped = line.strip()
        for pattern, label in _ERROR_PATTERNS:
            if re.search(pattern, stripped):
                if label != _GENERIC_KILL:
                    return [(label, stripped)]
                generic = generic or [(label, stripped)]
                break
    return generic


def is_recoverable_server_error(label: str) -> bool:
    return label in _RECOVERABLE_SERVER_ERRORS


def error_context(lines: list[str], err_line: str, context_lines: int = _ERROR_CONTEXT_LINES) -> list[str]:
    for idx, line in enumerate(lines):
        if err_line in line:
            start = max(0, idx - context_lines)
            end = min(len(lines), idx + context_lines + 1)
            return [line.rstrip("\n") for line in lines[start:end]]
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
    say = live.console.print if live else (lambda msg: print(msg, flush=True))
    say(f"\n  ⏸ System suspended ({gap:.0f}s). Paused (Ctrl+C to stop)...")
    while proc.poll() is None:
        check = time.time()
        time.sleep(1)
        if time.time() - check <= 2:
            break
    else:
        raise RuntimeError("Session ended during suspend.")

    suspended = time.time() - paused_since
    say(f"  ▶ Resumed after {suspended:.0f}s.")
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
    headers: dict[str, str] = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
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
    if proc.stdout is None:
        return False

    killed = [False]
    warmup_sent = [False]
    output_buffer: collections.deque[str] = collections.deque(maxlen=OUTPUT_BUFFER_LINES)
    buf_lock = threading.Lock()
    line_count = [0]
    error_offset = [0]
    current_url = [url]
    current_api_url = [api_url]
    last_extend = [0.0]
    local_deadline = [time.time() + timeout_secs]
    state = DashboardState(
        start=time.time(),
        hourly_cost=GPU_TIERS.get(gpu_tier, {}).get("cost_per_hour", 0),
        last_render=time.time(),
    )

    # Piped (TUI, CI): rich.Live draws nothing and /dev/tty belongs to whoever is reading the pipe.
    headless = not sys.stdout.isatty()
    if not headless:
        threading.Thread(target=keyboard_extend_listener, args=(sid, last_extend), daemon=True).start()
    # The listener runs in a daemon thread that is killed on process exit, so
    # its finally may never run. Restore the tty from the main process instead.
    import atexit
    atexit.register(restore_tty)

    def reader() -> None:
        for line in proc.stdout:
            with buf_lock:
                output_buffer.append(line)
                line_count[0] += 1
            if headless:
                with contextlib.suppress(OSError):  # keep draining even if our reader went away
                    sys.stdout.write(line)
                    sys.stdout.flush()
        proc.stdout.close()

    def stop_process(reason: str = "", exit_code: int = 0) -> None:
        if not killed[0]:
            killed[0] = True
            for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # a second signal must not interrupt the shutdown
                if hasattr(signal, name):
                    signal.signal(getattr(signal, name), signal.SIG_IGN)
            try:
                request_session_stop(sid)
            finally:
                if proc.poll() is None:
                    try:
                        proc.send_signal(signal.SIGINT)  # lets `modal serve` stop the app
                    except (ProcessLookupError, OSError):
                        pass
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        sys.exit(exit_code)

    def handle_sigint(sig: int, frame: Any) -> None:
        del sig, frame
        stop_process("Shutting down session by user...")

    for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # the TUI stops a tab with SIGTERM
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), handle_sigint)
    threading.Thread(target=reader, daemon=True).start()

    if headless:
        live_ctx: Any = contextlib.nullcontext(None)
        main_progress = gpu_progress = main_task = gpu_task = None
    else:
        from rich.live import Live
        from rich.panel import Panel
        from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
        from rich.table import Table
        from rich.text import Text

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
        live_ctx = Live(refresh_per_second=4, screen=True)

    with live_ctx as live:
        low_warned = False
        applied_extend = 0.0
        while proc.poll() is None:
            now = time.time()
            if last_extend[0] > applied_extend:
                applied_extend = last_extend[0]
                local_deadline[0] += EXTEND_SHORTCUT_SECONDS
            remote_remaining = sync_remote_remaining_seconds(sid, state, timeout_secs, now)
            if remote_remaining is not None:
                local_deadline[0] = max(local_deadline[0], now + remote_remaining)
            remaining = max(0, int(local_deadline[0] - now))
            span = local_deadline[0] - state.start
            elapsed = min(now - state.start, span)
            if main_progress is not None:
                main_progress.update(main_task, total=span, completed=elapsed)

            try:
                if maybe_handle_suspend(proc, state, ignore_sleep, live):
                    continue
            except RuntimeError as exc:
                stop_process(str(exc))

            state.last_render = now

            if remaining > 0 and remaining <= LOW_TIME_WARN_SECONDS and not low_warned:
                low_warned = True
                warn_msg = (
                    f"\n  ⚠ Less than {LOW_TIME_WARN_SECONDS // 60} minutes remaining. "
                    "Press x to extend +30m."
                )
                if live is not None:
                    if not play_alert():  # in the TUI the tab plays it
                        print("\a", end="", flush=True)
                    live.console.print(f"[bold yellow]{warn_msg}[/]")
                else:
                    print(warn_msg, flush=True)

            idle_message = maybe_handle_idle(state, ignore_sleep, now)
            if idle_message:
                stop_process(idle_message)

            if now - state.last_parse >= LOG_PARSE_INTERVAL:
                state.last_parse = now
                with buf_lock:
                    buffered_lines = list(output_buffer)
                    total_seen = line_count[0]
                first_index = total_seen - len(buffered_lines)
                scan_start = max(0, error_offset[0] - first_index)
                errors = extract_errors(buffered_lines[scan_start:])
                if errors:
                    label, err_line = errors[0]
                    ctx = error_context(buffered_lines, err_line)
                    if is_recoverable_server_error(label):
                        error_offset[0] = total_seen
                        msg = f"\n  ⚠ {label}. Waiting for replacement container..."
                        if live is not None:
                            live.console.print(f"[bold yellow]{msg}[/]")
                        else:
                            print(msg, flush=True)
                    else:
                        if live is not None:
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
                    if real_base_url != current_url[0]:
                        def _persist_dev_url(live_url: str = real_base_url) -> None:
                            try:
                                sess = get_sessions()
                                rec = sess.get(sid)
                                if isinstance(rec, dict) and rec.get("url") != live_url:
                                    sess[sid] = {**rec, "url": live_url}
                            except Exception:
                                pass

                        threading.Thread(target=_persist_dev_url, daemon=True).start()
                    if headless and real_base_url != current_url[0]:
                        print(f"  URL:  {real_base_url}", flush=True)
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
                if gpu_progress is not None and state.gpu_cache != "?":
                    try:
                        gpu_progress.update(gpu_task, completed=float(state.gpu_cache))
                    except ValueError:
                        pass

            if live is not None:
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
    table = Table(title="Supported Providers", expand=True, padding=(0, 0))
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


def _warn_new_arch(model: str, hf_token: str) -> None:
    from src.compat import model_architecture, new_arch_warning

    warning = new_arch_warning(model_architecture(model, hf_token or None) or "")
    if warning:
        print(f"  ⚠ {warning}")


def _preflight(args: argparse.Namespace, selection: ModelSelection) -> None:
    from src.preflight import model_problems

    problems = model_problems(
        selection.model_name, selection.gguf_filename, getattr(args, "dflash_model", ""),
        args.hf_token or get_default_hf_token(),
    )
    if problems:
        for problem in problems:
            print(f"  ✗ {problem}")
        print("  Nothing was allocated.")
        sys.exit(1)


def _fallback_gpus(args: argparse.Namespace, provider: Any, config: SessionConfig, model_info: dict[str, Any], tiers: dict[str, dict] | None = None) -> tuple[str, ...]:
    """GPUs to try when the provider has none of the requested one, keeping what the model fits.

    From --fallback-gpu, $MODSERVE_GPU_FALLBACK or the provider's saved `gpu_fallback` (legacy config.json key for
    Colab); `auto` (the default) means every other GPU of the provider, cheapest first, and `none` disables it.
    """
    from src.providers import fallback_gpu_candidates, resolve_gpu_fallback_setting

    provider_name = provider.info.name
    check_tiers = tiers if tiers is not None else provider.info.gpu_tiers
    _source, mode, gpus, invalid = resolve_gpu_fallback_setting(getattr(args, "fallback_gpu", ""), provider_name)
    for bad in invalid:
        print(f"  Fallback ignored: unknown GPU {bad!r} for {provider_name}")
    usable: list[str] = []
    for gpu in fallback_gpu_candidates(provider_name, config.gpu_tier, mode=mode, gpus=gpus):
        if gpu not in check_tiers or check_tiers[gpu].get("available") is False:
            continue
        fits = args.force or check_gpu_fit(
            model_info["params_b"], gpu, model_info.get("file_size_gb"), config.ctx_size, config.ctk,
            check_tiers, model_info.get("dims"),
        )[0]
        if fits:
            usable.append(gpu)
        elif mode == "custom":
            print(f"  Fallback {gpu} ignored: the model does not fit it.")
    return tuple(usable)


def _prepare_modal_run(args: argparse.Namespace):
    """Shared by `run` and `up`: resolve model, image, GPU tier, KV cache and print the estimate.
    Returns (selection, timeout_secs, gpu_tier, model_info)."""
    selection = _with_default_file(resolve_model_selection(args), args.hf_token or get_default_hf_token())
    _ensure_dflash_image(args, device=_device(args))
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
    _preflight(args, selection)
    model_info = print_model_estimate(selection.model_name, args.hf_token or get_default_hf_token(), selection.gguf_filename, getattr(args, "dflash_model", ""))
    _warn_new_arch(selection.model_name, args.hf_token or get_default_hf_token())
    _apply_kv_profile(args, None)
    gpu_tier, cache_type = resolve_gpu_tier(requested_gpu, model_info["params_b"], args.force, model_info.get("file_size_gb"), args.ctx_size, dims=model_info.get("dims"), cache_request=getattr(args, "cache_type_k", "auto"))
    args.cache_type_k = cache_type
    if getattr(args, "cache_type_v", "auto") in ("auto", ""):
        args.cache_type_v = cache_type
    _print_fit_breakdown(model_info, gpu_tier, cache_type, args.ctx_size, None)
    return selection, timeout_secs, gpu_tier, model_info


def cmd_deploy(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    if provider.info.external_runner:
        provider.deploy()
        sys.exit(1)

    if not ensure_auth():
        sys.exit(1)

    selection, timeout_secs, gpu_tier, model_info = _prepare_modal_run(args)
    port = args.port
    config = build_session_config(args, selection, timeout_secs, gpu_tier, port, model_info.get("file_size_gb"))
    print_run_summary(args, gpu_tier, timeout_secs)
    prompt_for_confirmation(args.yes)
    store_session(config, provider=provider.info.name)

    url = deploy_modal_app(config)
    print(f"  URL:  {url}")
    print(f"  API:  {url}/v1/chat/completions")


def deploy_modal_app(config: SessionConfig) -> str:
    """`modal deploy` the (already stored) session and record where it lives. Returns its base URL."""
    env = build_modal_serve_dev_env(config.suffix, config.sid, config.gpu_tier)
    env.update(build_modal_runtime_env(config))
    env.update(_image_pin_env())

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

    app_suffix = dev_app_suffix(config.suffix, config.sid)
    url = _modal_domain(get_workspace(), config.gpu_tier, app_suffix, dev=False)
    sessions = get_sessions()
    record = sessions.get(config.sid)
    if isinstance(record, dict):
        sessions[config.sid] = {**record, "url": url, "deployed_app": f"llm-{app_suffix}" if app_suffix else "llm"}
    return url


def cmd_run(args: argparse.Namespace) -> None:
    provider = _resolve_provider(args)
    if provider.info.external_runner:
        if not provider.ensure_auth():
            sys.exit(1)
        selection = _with_default_file(resolve_model_selection(args), args.hf_token or get_default_hf_token())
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
        uses_image = provider.info.uses_docker_image
        image = ""
        if uses_image:
            from src.providers import resolve_docker_image

            _ensure_dflash_image(args, device=_device(args))
            _apply_docker_image(getattr(args, "image", ""), selection.model_name, selection.gguf_filename, _device(args))
            choice = getattr(args, "image", "") or os.environ.get("MODSERVE_IMAGE", "")
            image = os.environ.get("MODSERVE_IMAGE") or resolve_docker_image(
                selection.model_name, choice, selection.gguf_filename,
                os.environ.get("MODSERVE_ENGINE") or "llamacpp", _device(args),
            )
            image_for_fit = image
        else:
            from src.providers import TURBO_CUDA_IMAGE

            if getattr(args, "dflash_model", ""):  # DFlash-2 is mainline only: the TurboQuant fork has no `draft-dflash2`
                for attr in ("cache_type_k", "cache_type_v"):
                    if str(getattr(args, attr, "")).startswith("turbo"):
                        print(f"  DFlash-2 needs mainline llama.cpp: KV {getattr(args, attr)} -> auto (no TurboQuant).")
                        setattr(args, attr, "auto")
            image_for_fit = (
                TURBO_CUDA_IMAGE
                if any(str(getattr(args, a, "")).startswith("turbo") for a in ("cache_type_k", "cache_type_v"))
                else ""
            )
        _preflight(args, selection)
        model_info = print_model_estimate(selection.model_name, args.hf_token or get_default_hf_token(), selection.gguf_filename, getattr(args, "dflash_model", ""))
        _warn_new_arch(selection.model_name, args.hf_token or get_default_hf_token())
        _apply_kv_profile(args, image_for_fit)
        max_price = getattr(args, "max_price", "")
        if max_price and provider.info.cost_unit == "usd":
            from src.providers import configured_max_price

            try:
                configured_max_price(provider.info.name, max_price)
            except ValueError as exc:
                print(f"  {exc}")
                sys.exit(1)
        refresh_catalog = getattr(provider, "refresh_catalog", None)
        if refresh_catalog is not None:
            try:
                refresh_catalog()
            except Exception as exc:
                print(f"  {exc}")
                sys.exit(1)
        from src.providers import provider_selection_tiers

        # Vast.ai searches offers again during --capacity-wait: a GPU missing from this snapshot is not final.
        wait_for_offer = False
        if provider.info.name == "vast" and requested_gpu in LLM_GPU_TIERS and requested_gpu not in provider.info.gpu_tiers:
            try:
                wait_for_offer = parse_duration(getattr(args, "capacity_wait", "0")) > 0
            except ValueError:
                pass
        try:
            if getattr(provider, "price_problem", None) is not None and requested_gpu and not wait_for_offer:
                problem = provider.price_problem(requested_gpu, max_price)
                if problem:
                    print(f"  {problem}")
                    sys.exit(1)
            tiers_for_resolve = provider_selection_tiers(
                provider.info.name, max_price, only_available=not bool(requested_gpu),
            )
        except ValueError as exc:
            print(f"  {exc}")
            sys.exit(1)
        if wait_for_offer:
            from src.providers import machine_tier

            tiers_for_resolve = {**tiers_for_resolve, requested_gpu: machine_tier(requested_gpu, available=True)}
        if not tiers_for_resolve:
            print(f"  No {provider.info.display_name} GPU fits the max hourly price. Raise --max-price or set `max_price` in the provider config.")
            sys.exit(1)
        gpu_tier, cache_type = resolve_gpu_tier(
            requested_gpu, model_info["params_b"], args.force, model_info.get("file_size_gb"),
            args.ctx_size, tiers=tiers_for_resolve, image=image_for_fit, dims=model_info.get("dims"), cache_request=getattr(args, "cache_type_k", "auto"),
            cheapest=provider.info.cheapest_gpu,
        )
        args.cache_type_k = cache_type
        if getattr(args, "cache_type_v", "auto") in ("auto", ""):
            args.cache_type_v = cache_type
        _print_fit_breakdown(model_info, gpu_tier, cache_type, args.ctx_size, tiers_for_resolve)
        if provider.info.requires_endpoint_api_key and not getattr(args, "api_key", ""):
            import secrets
            args.api_key = secrets.token_urlsafe(24)
            print(f"  Generated an API key for this endpoint: {args.api_key}")
        from src.sizing import estimate_gguf_vram, estimate_vram_from_file_size

        required_vram_gb = 0.0
        if model_info.get("file_size_gb") is not None:
            required_vram_gb = estimate_vram_from_file_size(
                model_info["file_size_gb"], args.ctx_size, cache_type, model_info.get("dims"),
            )
        elif model_info.get("params_b") is not None:
            required_vram_gb = estimate_gguf_vram(
                model_info["params_b"], args.ctx_size, cache_type, model_info.get("dims"),
            )
        config = build_session_config(
            args, selection, timeout_secs, gpu_tier, args.port,
            file_size_gb=model_info.get("file_size_gb"),
            image=image_for_fit, store_image=image if uses_image else "",
            required_vram_gb=required_vram_gb,
            gpu_filter=requested_gpu if getattr(args, "gpu", "") else "",
        )
        try:
            capacity_wait = parse_duration(getattr(args, "capacity_wait", "0"))
        except ValueError:
            capacity_wait = 0
        config = dataclasses.replace(config, capacity_wait=capacity_wait)
        print(f"  Provider: {provider.info.display_name} ({provider.info.name})")
        tier = provider.info.gpu_tiers.get(gpu_tier, {})
        if provider.info.cost_unit == "cu":
            cu_rate = tier.get("cu_per_hour", 0)
            est_cu = cu_rate * (timeout_secs / 3600)
            print(f"  GPU:      {gpu_tier} (~{cu_rate:.1f} CUs/h)")
            print(f"  Duration: {args.timeout} (~{est_cu:.1f} CUs est.)")
        elif provider.info.cost_unit == "usd" and callable(getattr(provider, "estimate_cost", None)):
            from src.providers import format_cost_estimate, provider_cost_estimate

            est = provider_cost_estimate(
                provider, gpu_tier, timeout_secs, model_size_gb=model_info.get("file_size_gb"),
            )
            print(f"  GPU:      {gpu_tier} ({format_cost_estimate(est)})")
            print(f"  Duration: {args.timeout}")
        elif provider.info.cost_unit == "usd":
            rate = float(tier.get("cost_per_hour", 0.0))
            print(f"  GPU:      {gpu_tier} (${rate:.2f}/h)")
            print(f"  Duration: {args.timeout} (${rate * timeout_secs / 3600:.2f} max)")
        else:
            print(f"  GPU:      {gpu_tier} (free quota)")
            print(f"  Duration: {args.timeout} (spends up to {timeout_secs / 3600:g}h of the weekly quota)")
        if provider.info.name == "colab":
            from src.preflight import colab_balance

            balance = colab_balance()
            needed = provider.info.gpu_tiers.get(gpu_tier, {}).get("cu_per_hour", 0) * timeout_secs / 3600
            if balance is not None and balance < needed:  # not fatal: the free tier has 0 CUs and still gets a T4
                print(f"  ⚠ {balance:.1f} CUs left, this run needs about {needed:.1f}: it may stop before the timeout.")
            fallbacks = _fallback_gpus(args, provider, config, model_info)
            if fallbacks:  # shown before the confirmation: a fallback may cost more per hour
                rates = ", ".join(f"{g} ~{provider.info.gpu_tiers[g].get('cu_per_hour', 0):.1f} CUs/h" for g in fallbacks)
                print(f"  If Google has no {gpu_tier}: {rates}  (--fallback-gpu none disables)")
            config = dataclasses.replace(config, fallback_gpus=fallbacks)
        elif provider.info.supports_gpu_fallback:
            fallbacks = _fallback_gpus(args, provider, config, model_info, tiers=tiers_for_resolve)
            if fallbacks:
                rates = ", ".join(f"{g} (${float(provider.info.gpu_tiers[g].get('cost_per_hour', 0.0)):.2f}/h)" for g in fallbacks)
                print(f"  If {provider.info.display_name} has no {gpu_tier}: {rates}  (--fallback-gpu none disables)")
            config = dataclasses.replace(config, fallback_gpus=fallbacks)
        print()
        if not provider.info.confirm_in_run:
            prompt_for_confirmation(args.yes)
        code = provider.run(config, keep_alive=args.keep_alive)
        if code != 0:
            sys.exit(code)
        return

    if not ensure_auth():
        sys.exit(1)

    args.ignore_sleep = args.ignore_sleep or args.keep_alive
    port = args.port
    selection, timeout_secs, gpu_tier, model_info = _prepare_modal_run(args)
    config = build_session_config(args, selection, timeout_secs, gpu_tier, port, model_info.get("file_size_gb"))
    gpu_info = print_run_summary(args, gpu_tier, timeout_secs)
    prompt_for_confirmation(args.yes)
    store_session(config, provider=provider.info.name)

    if args.keep_alive:  # detached = deployed: it scales to zero and outlives this command
        print_keep_alive_details(config, deploy_modal_app(config), gpu_info, args.timeout)
        return

    workspace = get_workspace()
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
        if proc.poll() is None:  # the dashboard failed: `modal serve` must not keep the GPU on its own
            proc.terminate()
        delete_session_unless_cancelled(config.sid)


def session_url_from_record(sid: str, record: dict[str, Any]) -> str:
    if record.get("url"):  # local-session providers store their tunnel/proxy URL
        return str(record["url"])
    if record.get("provider") in ("colab", "kaggle") or "pid" in record:
        return ""  # a local session whose tunnel is not up yet has no endpoint: never invent a Modal URL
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
    app_name = config.get("deployed_app")
    if app_name:  # stop before marking cancelled so a failed stop doesn't claim cancelled while still deployed
        from src.providers import PROVIDERS

        modal_bin = PROVIDERS["modal"].info.find_cli() or "modal"
        result = subprocess.run([modal_bin, "app", "stop", str(app_name), "--yes"], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  Could not stop the deployed app {app_name}: {result.stderr.strip()}")
            print(f"  Stop it with: {modal_bin} app stop {app_name}")
            sys.exit(1)
        print(f"  Stopped deployed app {app_name}.")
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
    if not extend_session(sid, seconds):
        print(f"  Session '{sid}' not found.")
        sys.exit(1)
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


def _ensure_arch_compatible(image: str, model_name: str, *, explicit: bool, device: str) -> str:
    """Pre-flight: warn, or switch to a compatible image, when the image's llama.cpp can't load the model.

    Fail-open: unknown answers (offline, no metadata, custom image) keep `image` and the run continues.
    """
    if device == "cpu" or not model_name:
        return image
    try:
        from src.compat import check_image_arch

        verdict = check_image_arch(image, model_name, os.environ.get("HF_TOKEN") or None)
    except Exception:
        return image
    if verdict.status != "unsupported":
        return image
    if verdict.alternative and not explicit:
        print(f"  ⚠ {verdict.message} Switching image to {verdict.alternative}.")
        return verdict.alternative
    hint = f" Try --image {verdict.alternative}." if verdict.alternative else ""
    print(f"  ⚠ {verdict.message} The run may fail while loading the model.{hint}")
    return image


def _print_fit_breakdown(model_info: dict[str, Any], gpu_tier: str, cache_type: str, ctx_size: int, tiers: dict[str, dict] | None) -> None:
    """One line with the parts of the memory estimate (same arithmetic as the TUI's confirmation)."""
    size = model_info.get("file_size_gb")
    info = (tiers or GPU_TIERS).get(gpu_tier)
    if size is None or not info:
        return
    from src.sizing import fit_breakdown

    bd = fit_breakdown(float(size), ctx_size, cache_type, info["vram"], model_info.get("dims"), source="selected file")
    print(f"  Memory: {bd.describe()} ({bd.load * 100:.0f}% of usable on {gpu_tier})")


def _ensure_dflash_image(args: argparse.Namespace, device: str = "gpu") -> None:
    """A DFlash-2 drafter needs mainline llama.cpp: the core rule, so the CLI no longer depends on the TUI adding --image."""
    from src.providers import UPSTREAM_CUDA_IMAGE

    if device == "cpu" or not getattr(args, "dflash_model", ""):
        return
    if getattr(args, "image", "") or os.environ.get("MODSERVE_IMAGE"):
        return  # explicit image: the user knows
    os.environ["MODSERVE_IMAGE"] = UPSTREAM_CUDA_IMAGE
    print(f"  DFlash-2 drafter: using the mainline image {UPSTREAM_CUDA_IMAGE} (no TurboQuant).")


def _apply_kv_profile(args: argparse.Namespace, image: str | None) -> None:
    """--kv-profile -> the cache type that profile means on the image in use (`image=""`: notebook runners)."""
    profile = getattr(args, "kv_profile", "auto") or "auto"
    from src.providers import DEFAULT_DOCKER_IMAGE, KV_PROFILES, kv_cache_types_for_image, profile_cache

    if profile == "auto" or profile not in KV_PROFILES:
        return
    if image is None:
        image = os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE
    cache = profile_cache(profile, kv_cache_types_for_image(image))
    for attr in ("cache_type_k", "cache_type_v"):
        if getattr(args, attr, AUTO_CACHE_TYPE) == AUTO_CACHE_TYPE:  # an explicit --ctk/--ctv wins over the profile
            setattr(args, attr, cache)
    print(f"  KV profile '{KV_PROFILES[profile][0]}' -> {cache} on this image")


def _apply_docker_image(cli_image: str, model_name: str = "", gguf_filename: str = "", device: str = "gpu") -> None:
    """Precedence: --image > $MODSERVE_IMAGE > config `docker_image` > built-in default.

    The chosen value may be "auto", which is resolved against `model_name`.
    """
    from src.providers import DEFAULT_DOCKER_IMAGE, resolve_docker_image

    choice = cli_image or os.environ.get("MODSERVE_IMAGE", "")
    engine = os.environ.get("MODSERVE_ENGINE") or "llamacpp"
    image = resolve_docker_image(model_name, choice, gguf_filename, engine, device)
    image = _ensure_arch_compatible(image, model_name, explicit=bool(choice and choice.lower() != "auto"), device=device)
    if device == "cpu":
        from src.providers import image_warnings

        for note in image_warnings(model_name, gguf_filename, device, image):
            print(f"  ⚠ {note}")
    # Also export when a later resolve would pick something else (config image replaced by the arch check).
    if (cli_image or os.environ.get("MODSERVE_IMAGE") or image != DEFAULT_DOCKER_IMAGE
            or image != resolve_docker_image(model_name, "", gguf_filename, engine, device)):
        os.environ["MODSERVE_IMAGE"] = image
    _apply_image_command(image)
    return image


def _apply_image_command(image: str) -> None:
    """An image with its own `cmd` (config `images`) runs as the custom engine; --engine/--engine-cmd win."""
    from src.providers.hooks import image_hooks

    hooks = image_hooks(image)
    if not hooks.cmd or os.environ.get("MODSERVE_ENGINE") or os.environ.get("MODSERVE_ENGINE_CMD"):
        return
    os.environ["MODSERVE_ENGINE"] = "custom"
    os.environ["MODSERVE_ENGINE_CMD"] = hooks.cmd
    os.environ["MODSERVE_IMAGE"] = image
    if hooks.health_path:
        os.environ["MODSERVE_ENGINE_HEALTH"] = hooks.health_path


_ENGINE_HELP = "Inference engine: llamacpp (default) or custom (any OpenAI-compatible image; needs --image and --engine-cmd)"
_ENGINE_CMD_HELP = "Custom engine start command template; placeholders: {model} {port} {ctx_size} {api_key}"
_CACHE_HELP_K = "KV cache type for K (default: auto = best type the image supports; TheTom fork: turbo4, turbo3, turbo2)"
_CACHE_HELP_V = _CACHE_HELP_K.replace("for K", "for V")
_IMAGE_HELP = "Docker image for llama-server (default: config `docker_image`; the default mainline image supports q8_0/q4_0/f16 KV only; turbo4/3/2 need a TurboQuant image)"
_GPU_HELP = "GPU tier (default: auto). Modal/Colab: T4, L4, A10G, A100, A100-80GB, H100; RunPod/Vast.ai: e.g. RTX 4090, A100-80GB, H100"


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, got {value}")
    return number


def _add_serve_args(parser: argparse.ArgumentParser) -> None:
    _add_provider_arg(parser)
    parser.add_argument("--gguf-model", required=True, help="GGUF model repo (or repo:filename)")
    parser.add_argument("--timeout", default=DEFAULT_TIMEOUT, help=f"Duration: 30m, 1h, 2h, 1d (default: {DEFAULT_TIMEOUT})")
    parser.add_argument("--gpu", default="", help=_GPU_HELP)
    parser.add_argument("--cpu", action="store_true", help="Run on CPU only (cheapest, slowest)")
    parser.add_argument("--image", default="", help=_IMAGE_HELP)
    parser.add_argument("--engine", default="", help=_ENGINE_HELP)
    parser.add_argument("--engine-cmd", default="", help=_ENGINE_CMD_HELP)
    parser.add_argument("--hf-token", default="", help="Hugging Face token (for gated models)")
    parser.add_argument("--api-key", default=os.environ.get("MODSERVE_API_KEY", ""), help="Protect endpoint with Bearer auth (default: $MODSERVE_API_KEY)")
    parser.add_argument("--session", default="", help="Session name for multiple concurrent models")
    parser.add_argument("--suffix", default="", help="Deployment suffix (changes base URL)")
    parser.add_argument("--port", type=parse_port, default=8080, help="Container port (default: 8080)")
    parser.add_argument("--ctx-size", type=parse_ctx_size, default=_default_ctx_size(), help="Context window in tokens, supports K suffix (default: config `ctx_size`, else 220k)")
    parser.add_argument("--extra-args", default=_default_extra_args(), help="Extra args appended to the engine command, e.g. \"--rope-scaling yarn --jinja\" (default: config `extra_args`)")
    parser.add_argument("--cache-type-k", "--ctk", default=AUTO_CACHE_TYPE, help=_CACHE_HELP_K)
    parser.add_argument("--kv-profile", choices=("auto", "quality", "balanced", "low", "min"), default="auto", help="KV cache profile: auto (mildest type that fits), quality (f16), balanced (turbo4/q8_0), low (turbo3/q4_0), min (turbo2/q4_0); resolved against the image in use")
    parser.add_argument("--cache-type-v", "--ctv", default=AUTO_CACHE_TYPE, help=_CACHE_HELP_V)
    parser.add_argument("--batch-size", type=parse_ctx_size, default=DEFAULT_BATCH_SIZE, help=f"Prompt processing batch size (default: {DEFAULT_BATCH_SIZE}; higher = faster prefill, more VRAM)")
    parser.add_argument("--ubatch-size", type=parse_ctx_size, default=DEFAULT_UBATCH_SIZE, help=f"Physical dispatch batch size (default: {DEFAULT_UBATCH_SIZE}; primary TTFT knob)")
    parser.add_argument("--dflash-model", "--hfd", default="", help="Hugging Face DFlash draft model (repo or repo:quant)")
    parser.add_argument("--spec-type", default="ngram-mod", help="Speculative decoding type (draft-dflash2 with a DFlash-2 drafter via --dflash-model; ngram-mod by default)")
    parser.add_argument("--spec-draft-n-max", type=_positive_int, default=7, help="Maximum DFlash draft tokens (default: 7)")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--force", action="store_true", help="Skip GPU fit check")
    parser.add_argument("--max-price", default="", help="Max hourly GPU price in USD (RunPod/Vast.ai; default by GPU VRAM)")
    parser.add_argument("--sift", dest="sift", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-sift", dest="sift", action="store_false", help="Disable ContextSift prompt compression (default: enabled)")
    parser.set_defaults(sift=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="Deploy or run Hugging Face GGUF models across compute providers (Modal, Google Colab, Kaggle, RunPod, Vast.ai).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s providers
  %(prog)s use modal
  %(prog)s run --provider modal --gguf-model Qwen/Qwen3.5-4B-GGUF --timeout 2h
  %(prog)s run --provider colab --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu T4 --timeout 2h
  %(prog)s run --provider kaggle --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu T4 --timeout 2h
  %(prog)s run --provider runpod --gguf-model Qwen/Qwen3.5-4B-GGUF --gpu "RTX 4090" --timeout 2h
  %(prog)s deploy --provider modal --gguf-model unsloth/Qwen3.5-4B-GGUF --timeout 1h --gpu T4
  %(prog)s usage --provider colab

First time? Run:  %(prog)s auth --provider modal   (or colab, kaggle, runpod, vast)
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
    _add_serve_args(deploy_parser)
    deploy_parser.set_defaults(func=cmd_deploy)

    run_parser = sub.add_parser("run", help="Start an inference session")
    _add_serve_args(run_parser)
    run_parser.add_argument("--keep-alive", action="store_true", help="Keep server running after CLI exits")
    run_parser.add_argument("--capacity-wait", default="3m", help="Colab/Vast.ai/RunPod: keep retrying/searching when no GPU or offer is available (default: 3m, 0s disables)")
    run_parser.add_argument("--fallback-gpu", default="", help="Colab/RunPod: GPUs to try when the requested one is unavailable, e.g. L4,T4 (default: auto = every other GPU the model fits; none disables)")
    run_parser.add_argument("--ignore-sleep", action="store_true", help="Ignore system sleep/idle — keep session alive")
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

    launch_parser = sub.add_parser("launch", help="Open a coding agent connected to an active session")
    launch_parser.add_argument("agent", help="Agent preset name (e.g. opencode)")
    launch_parser.add_argument("--session", default=DEFAULT_SESSION_ID, help="Session name (default: current)")
    launch_parser.add_argument("--no-wrap", action="store_true", help="Run agent directly without tmux status bar")
    launch_parser.set_defaults(func=cmd_launch)

    status_line_parser = sub.add_parser("status-line", help="Print a single-line status summary for tmux")
    status_line_parser.add_argument("sid", help="Session id")
    status_line_parser.add_argument("--tmux", action="store_true", help="Format color markers for tmux status bar")
    status_line_parser.set_defaults(func=cmd_status_line)

    up_parser = sub.add_parser("up", help="Start or reuse a session and optionally open a coding agent")
    up_parser.add_argument("project_dir", nargs="?", default=".", help="Project directory (default: .)")
    _add_provider_arg(up_parser)
    up_parser.add_argument("--model", default="", help="Model repo (or repo:filename)")
    up_parser.add_argument("--gpu", default="", help=_GPU_HELP)
    up_parser.add_argument("--timeout", default="", help="Duration: 30m, 1h, 2h, 1d")
    up_parser.add_argument("--agent", default="", help="Agent to launch (opencode or none)")
    up_keep_group = up_parser.add_mutually_exclusive_group()
    up_keep_group.add_argument("--keep", action="store_true", help="Keep session alive after agent exits")
    up_keep_group.add_argument("--stop", action="store_true", help="Stop session after agent exits")
    up_parser.add_argument("--no-wrap", action="store_true", help="Run agent directly without tmux status bar")
    up_parser.add_argument("--reuse", action="store_true", help="Reuse an existing compatible live session")
    up_parser.add_argument("--yes", "-y", action="store_true", help="Do not ask before starting a billable session")
    up_parser.set_defaults(func=cmd_up)

    pb_parser = sub.add_parser("publish-binary", help="Publish the llama-server compiled in a live Colab session to your binary cache")
    pb_parser.add_argument("--session", default=DEFAULT_SESSION_ID, help="Colab session name (default: current)")
    pb_parser.add_argument("--repo", default="", help="Private Hugging Face repo (default: config `bin_repo`, see /bin_repo in the TUI)")
    pb_parser.add_argument("--fork", choices=("upstream", "turbo", "dory"), default="upstream", help="Which llama.cpp fork the binary was built from")
    pb_parser.set_defaults(func=cmd_publish_binary)

    args = parser.parse_args()
    _apply_engine(args)
    args.func(args)


def _record_session_agent(sid: str, agent: str) -> None:
    try:
        from src.local_sessions import load_local_sessions, update_local_session

        if sid in load_local_sessions():
            update_local_session(sid, agent=agent)
            return
    except Exception:
        pass
    try:
        sessions = get_sessions()
        record = sessions.get(sid)
        if isinstance(record, dict):
            sessions[sid] = {**record, "agent": agent}
    except Exception:
        pass


def _env_ctx_size() -> int:
    """Parse MODSERVE_CTX_SIZE (accepts K suffix) or fall back to config default."""
    raw = os.environ.get("MODSERVE_CTX_SIZE", "").strip()
    if not raw:
        return _default_ctx_size()
    try:
        ctx = parse_ctx_size(raw)
    except ValueError:
        sys.exit(f"Invalid MODSERVE_CTX_SIZE {raw!r}. Use a token count such as 32k or 32768.")
    if ctx <= 0:
        sys.exit(f"Invalid MODSERVE_CTX_SIZE {raw!r}. Context size must be positive.")
    return ctx


def _session_deadline(record: dict[str, Any], *, default_timeout: float = 0.0) -> float:
    """Effective expiry epoch seconds for a session record (0 if unknown)."""
    started = float(record.get("started_at") or record.get("created_at") or 0.0)
    timeout = float(record.get("timeout") or default_timeout or 0.0)
    base = (started + timeout) if (started > 0 and timeout > 0) else 0.0
    expires_at = float(record.get("expires_at") or 0.0)
    extended_until = float(record.get("extended_until") or 0.0)
    return max(expires_at or base, extended_until)


def _session_endpoint(sid: str) -> tuple[str, str, str, int] | None:
    """(base_url, api_key, model_id, ctx_size) of a running session record, or None."""
    record = get_running_session(sid)
    if not isinstance(record, dict) or record.get("cancelled"):
        return None
    url = session_url_from_record(sid, record)
    if not url:
        return None
    return url, str(record.get("api_key", "")), str(record.get("model_id", DEFAULT_MODEL_ID)), int(record.get("ctx_size", _default_ctx_size()))


def cmd_launch(args: argparse.Namespace) -> None:
    from src.agents import AGENT_PRESETS, Endpoint, build_launch_spec, check_agent_binary, launch_agent, status_line_command

    agent_name = args.agent
    if agent_name not in AGENT_PRESETS:
        available = ", ".join(sorted(AGENT_PRESETS))
        sys.exit(f"Unknown agent {agent_name!r}. Available: {available}")

    preset = AGENT_PRESETS[agent_name]
    if check_agent_binary(preset) is None:
        print(f"Agent {preset.name!r} binary {preset.binary!r} not found.")
        print(preset.install_hint)
        sys.exit(1)

    sid = args.session or DEFAULT_SESSION_ID
    base_url = os.environ.get("MODSERVE_BASE_URL", "")
    api_key = os.environ.get("MODSERVE_API_KEY", "")
    model_id = os.environ.get("MODSERVE_MODEL_ID", DEFAULT_MODEL_ID)
    ctx_size = _env_ctx_size()
    if not base_url:  # no explicit endpoint: use the running session's record
        found = _session_endpoint(sid)
        if found:
            base_url, api_key, model_id, ctx_size = found

    if not base_url:
        sys.exit(f"No active endpoint URL found for session {sid!r}. Start one with `modserve run`/`modserve up`, or set MODSERVE_BASE_URL.")

    endpoint = Endpoint(
        base_url=base_url,
        api_key=api_key,
        model_id=model_id,
        ctx_size=ctx_size,
    )
    spec = build_launch_spec(agent_name, endpoint, pathlib.Path.cwd())
    _record_session_agent(sid, agent_name)
    rc = launch_agent(
        spec,
        use_tmux=not getattr(args, "no_wrap", False),
        status_line_cmd=status_line_command(sid),
    )
    if rc != 0:
        sys.exit(rc)


def cmd_publish_binary(args: argparse.Namespace) -> None:
    from src.providers import load_config
    from src.providers.colab import ColabProvider

    repo = (args.repo or os.environ.get("MODSERVE_BIN_REPO") or str(load_config().get("bin_repo") or "")).strip()
    if not repo:
        sys.exit("No cache repo: pass --repo user/modserve-bin, or set it once with /bin_repo in the TUI (or MODSERVE_BIN_REPO).")
    token = get_default_hf_token()
    if not token:
        sys.exit("A Hugging Face token with write access is needed (set HF_TOKEN).")
    print(f"  Publishing the llama-server of Colab session {args.session!r} ({args.fork}) to {repo} (private)...")
    rc = ColabProvider().publish_binary(args.session, repo, token, args.fork)
    sys.exit(rc)


def _session_hourly_cost(record: dict[str, Any], tiers: dict[str, dict], gpu: str) -> float | None:
    rate = tier_hourly_cost({"cost_per_hour": record.get("hourly_cost")})
    if rate is not None:
        return rate
    if not gpu:
        return 0.0
    return tier_hourly_cost(tiers.get(gpu, {}))


def cmd_status_line(args: argparse.Namespace) -> None:
    from src.agents import format_status_line

    sid = args.sid
    color_mode = "tmux" if getattr(args, "tmux", False) else "ansi"
    record = get_running_session(sid)

    if not record:  # notebook/marketplace runs live locally and a Modal one may be gone: do not claim "0m left"
        dot = "#[fg=yellow]○#[default]" if color_mode == "tmux" else "\033[33m○\033[0m"
        print(f"{dot} {sid} · session not found (not an active session, or already stopped)")
        return
    if record.get("cancelled"):
        model = str(record.get("model_id", sid))
        provider = str(record.get("provider", "modal"))
        gpu = str(record.get("gpu", ""))
        total = float(record.get("timeout", DEFAULT_TIMEOUT_SECS))
        ctx_size = int(record.get("ctx_size", _default_ctx_size()))
        print(
            format_status_line(
                model, provider, gpu, 0.0, total, 0.0, ctx_size,
                agent=str(record.get("agent", "")),
                alive=False,
                color_mode=color_mode,
            )
        )
        return

    model = str(record.get("model_id", sid))
    provider = str(record.get("provider", "modal"))
    gpu = str(record.get("gpu", ""))
    total = float(record.get("timeout", DEFAULT_TIMEOUT_SECS))
    now = time.time()
    started_at = float(record.get("started_at") or record.get("created_at") or 0.0)
    elapsed = max(0.0, now - started_at) if started_at > 0 else 0.0
    deadline = _session_deadline(record, default_timeout=total)
    if deadline > 0:
        remaining = max(0.0, deadline - now)
        expired = now >= deadline
        if started_at > 0:
            total = max(total, deadline - started_at)
    else:
        remaining = total
        expired = False
    from src.providers import PROVIDERS

    info = PROVIDERS[provider].info if provider in PROVIDERS else None
    tiers = info.gpu_tiers if info else GPU_TIERS
    cost_unit = info.cost_unit if info else "usd"
    hourly = _session_hourly_cost(record, tiers, gpu)
    est_cost = hourly * (elapsed / 3600.0) if hourly is not None else None
    ctx_size = int(record.get("ctx_size", _default_ctx_size()))
    agent = str(record.get("agent", ""))
    print(
        format_status_line(
            model, provider, gpu, remaining, total, est_cost, ctx_size,
            agent=agent,
            alive=True,
            color_mode=color_mode,
            cost_unit=cost_unit,
            expired=expired,
        )
    )


def _find_reusable_session(model: str = "", gpu: str = "", provider: str = "") -> tuple[str, dict[str, Any]] | None:
    from src.local_sessions import load_local_sessions

    candidates: list[tuple[str, Any]] = list(load_local_sessions().items())
    try:
        sessions = get_sessions()
        candidates += [(str(sid), sessions.get(sid)) for sid in sessions.keys()]
    except Exception:
        pass
    now = time.time()
    wanted = model.split(":", 1)[0]  # `--model repo:file.gguf` names the repo plus a file; sessions store the repo
    for sid, record in candidates:
        if not isinstance(record, dict) or record.get("cancelled"):
            continue
        rec_provider = str(record.get("provider") or "modal")
        if provider and rec_provider != provider:
            continue
        if not record.get("url") and (rec_provider in ("colab", "kaggle") or "pid" in record):
            continue  # a local session whose tunnel is not up yet has no endpoint to reuse
        deadline = _session_deadline(record)
        if deadline > 0 and now >= deadline:
            continue  # expired keep-alive record
        if wanted and record.get("model_id") != wanted:
            continue
        if gpu and str(record.get("gpu", "")).upper() != gpu.upper():
            continue
        return str(sid), record
    return None


def _wait_endpoint(base_url: str, api_key: str, timeout: float = 900) -> None:
    """Block until /v1/models answers (a cold start downloads and loads the model) before opening the agent."""
    import urllib.request

    from src.agents import normalize_base_url

    request = urllib.request.Request(
        normalize_base_url(base_url) + "/models", headers={"Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT}
    )
    print("  Waiting for the model to load...", flush=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(request, timeout=30) as resp:  # noqa: S310 (the user's own endpoint)
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    sys.exit(f"  The endpoint did not answer within {int(timeout // 60)} min. Check: modal app logs")


def cmd_up(args: argparse.Namespace) -> None:
    from src.agents import (
        AGENT_PRESETS,
        Endpoint,
        build_launch_spec,
        check_agent_binary,
        launch_agent,
        resolve_launch_config,
        status_line_command,
    )
    from src.providers import PROVIDER_ENV_VAR, load_default_provider

    project_dir = pathlib.Path(args.project_dir).resolve()
    cli_overrides = {
        "provider": (getattr(args, "provider", None) or os.environ.get(PROVIDER_ENV_VAR, "").strip().lower() or None),
        "model": getattr(args, "model", None) or None,
        "gpu": getattr(args, "gpu", None) or None,
        "timeout": getattr(args, "timeout", None) or None,
        "agent": getattr(args, "agent", None) or None,
    }
    try:
        cfg = resolve_launch_config(
            cli_overrides,
            project_dir,
            defaults={
                "provider": load_default_provider() or "modal",  # `modserve use <provider>` is respected, like `run`
                "timeout": DEFAULT_TIMEOUT,
                "agent": "none",
            },
        )
    except ValueError as exc:
        sys.exit(f"  {exc}")
    toml_file = project_dir / ".modserve.toml"
    if toml_file.is_file():  # these values come from the project: say so before anything can bill
        shown = ", ".join(f"{k}={cfg[k]}" for k in ("provider", "model", "gpu", "timeout", "agent") if cfg.get(k))
        print(f"  Settings from {toml_file}: {shown}")
    provider = str(cfg.get("provider", "modal"))
    agent_wanted = str(cfg.get("agent", "none") or "none")
    from src.providers import PROVIDERS as _PROVIDERS

    info_wanted = _PROVIDERS[provider].info if provider in _PROVIDERS else None
    is_external = info_wanted is not None and info_wanted.external_runner
    if agent_wanted != "none":  # fail before a billable session starts, not after
        if agent_wanted not in AGENT_PRESETS:
            sys.exit(f"Unknown agent {agent_wanted!r}. Available: {', '.join(sorted(AGENT_PRESETS))}, none")
        preset_wanted = AGENT_PRESETS[agent_wanted]
        if check_agent_binary(preset_wanted) is None:
            print(f"Agent {preset_wanted.name!r} binary {preset_wanted.binary!r} not found.")
            print(preset_wanted.install_hint)
            sys.exit(1)
        if is_external:
            sys.exit(
                f"`up --agent` supports Modal only: {info_wanted.display_name} runs through `modserve run` "
                f"(a blocking session). Start it with `modserve run --provider {provider} ...` (or the TUI), "
                "then press `a` for the agent."
            )
    model = str(cfg.get("model", ""))
    gpu = str(cfg.get("gpu", ""))
    timeout = str(cfg.get("timeout", DEFAULT_TIMEOUT))
    agent = str(cfg.get("agent", "none") or "none")
    sid = getattr(args, "session", None) or DEFAULT_SESSION_ID

    base_url = os.environ.get("MODSERVE_BASE_URL", "")
    api_key = os.environ.get("MODSERVE_API_KEY", "")
    ctx_size = _env_ctx_size()
    record: dict[str, Any] | None = None
    started_now = False
    if not base_url and getattr(args, "reuse", False):
        found = _find_reusable_session(model=model, gpu=gpu, provider=provider)
        if found is not None:
            sid, record = found
            base_url = session_url_from_record(sid, record)
            if not base_url:  # nothing to connect to (e.g. Modal workspace unknown): start a fresh session instead
                record = None
            else:
                api_key = str(record.get("api_key", api_key))
                model = str(record.get("model_id", model))
                ctx_size = int(record.get("ctx_size", ctx_size))

    if not base_url and record is None:
        if not model:
            print(f"Resolved config for {project_dir}: provider={provider} model=(default) gpu={gpu or 'auto'} timeout={timeout}")
            sys.exit("No active session found and no --model provided. Pass --model <repo> or configure .modserve.toml.")
        if not api_key:  # a NEW endpoint is public: protect it (never invent a key for an endpoint that already exists)
            import secrets

            api_key = secrets.token_urlsafe(24)
            print(f"  Generated an API key for this endpoint: {api_key}")
        run_args = argparse.Namespace(
            provider=provider,
            gguf_model=model,
            timeout=timeout,
            gpu=gpu,
            cpu=gpu.upper() == "CPU",
            image="",
            engine="",
            engine_cmd="",
            hf_token=os.environ.get("HF_TOKEN", ""),
            api_key=api_key,
            session=sid,
            suffix="",
            keep_alive=not is_external,
            port=8080,
            ctx_size=ctx_size,
            extra_args=_default_extra_args(),
            cache_type_k=AUTO_CACHE_TYPE,
            cache_type_v=AUTO_CACHE_TYPE,
            kv_profile="auto",
            batch_size=DEFAULT_BATCH_SIZE,
            ubatch_size=DEFAULT_UBATCH_SIZE,
            dflash_model="",
            spec_type="ngram-mod",
            spec_draft_n_max=7,
            yes=bool(getattr(args, "yes", False)),  # `up` reads a project file: the plan and cost are confirmed unless --yes
            force=False,
            max_price="",
            capacity_wait="3m",
            fallback_gpu="",
            ignore_sleep=False,
            sift=True,
        )
        cmd_run(run_args)
        started_now = True
        started = get_running_session(sid)  # checks local_sessions (notebook/marketplace) and Modal Dict
        if isinstance(started, dict):
            record = started
            base_url = session_url_from_record(sid, record)
            api_key = str(record.get("api_key", api_key))
            ctx_size = int(record.get("ctx_size", ctx_size))

    if not agent or agent == "none":
        print(f"Session {sid!r} ready: {base_url or '(API-only)'}")
        return

    if agent not in AGENT_PRESETS:
        available = ", ".join(sorted(AGENT_PRESETS))
        sys.exit(f"Unknown agent {agent!r}. Available: {available}")

    preset = AGENT_PRESETS[agent]
    if check_agent_binary(preset) is None:
        print(f"Agent {preset.name!r} binary {preset.binary!r} not found.")
        print(preset.install_hint)
        sys.exit(1)

    if not base_url:
        sys.exit(f"No active endpoint URL found for session {sid!r}. Set MODSERVE_BASE_URL or start a session first.")

    endpoint = Endpoint(
        base_url=base_url,
        api_key=api_key,
        model_id=model or DEFAULT_MODEL_ID,
        ctx_size=ctx_size,
    )
    if started_now and not is_external:
        _wait_endpoint(endpoint.base_url, endpoint.api_key)

    while True:
        spec = build_launch_spec(agent, endpoint, project_dir)
        _record_session_agent(sid, agent)
        launch_agent(
            spec,
            use_tmux=not getattr(args, "no_wrap", False),
            status_line_cmd=status_line_command(sid),
        )
        if getattr(args, "stop", False):
            cancel_modal_session(sid)
            return
        if getattr(args, "keep", False) or not sys.stdin.isatty():
            return
        choice = input("[k] keep session · [s] stop · [r] reopen · [m] switch agent > ").strip().lower()
        if choice == "s":
            cancel_modal_session(sid)
            return
        if choice == "r":
            continue
        if choice == "m":
            print(f"Available agents: {', '.join(sorted(AGENT_PRESETS))}")
            next_agent = input("Agent name (empty to keep session): ").strip()
            if not next_agent:
                return
            if next_agent in AGENT_PRESETS:
                agent = next_agent
                continue
            print(f"Unknown agent {next_agent!r}; keeping session.")
            return
        return


if __name__ == "__main__":
    main()
