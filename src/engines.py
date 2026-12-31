from __future__ import annotations

import os
import pathlib
import re
import shlex
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import modal

from src.providers import AUTO_DOCKER_IMAGE, DEFAULT_DOCKER_IMAGE, DOCKER_IMAGE_PRESETS, TURBO_KV_TYPES, UPSTREAM_CUDA_IMAGE, image_preset_for

DEFAULT_ENGINE = "llamacpp"


def _local_draft_path(spec: str) -> str:
    """`repo:file.gguf` -> local path (all shards downloaded with hf-xet); anything else -> "" (use `-hfd` as is)."""
    if not spec.lower().endswith(".gguf") or ":" not in spec:
        return ""
    repo, filename = spec.rsplit(":", 1)
    try:
        try:
            from gguf_files import download_gguf
        except ImportError:
            from src.gguf_files import download_gguf  # type: ignore[import-not-found]

        return download_gguf(repo, filename, os.environ.get("HF_TOKEN") or None)
    except Exception as exc:
        print(f"[draft] could not fetch {spec} ({type(exc).__name__}); speculative decoding may fail", flush=True)
        return ""


def _hub_draft_spec(spec: str) -> str:
    """`repo:name-Q8_0.gguf` -> `repo:Q8_0`, the form llama-server's `-hfd` downloads by itself."""
    if not spec.lower().endswith(".gguf") or ":" not in spec:
        return spec
    repo, filename = spec.rsplit(":", 1)
    quants = re.findall(r"(?<![A-Za-z0-9])((?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])", filename, re.IGNORECASE)
    return f"{repo}:{quants[-1]}" if quants else spec


def _bundle_src(img: modal.Image) -> modal.Image:
    return img.add_local_dir(
        pathlib.Path(__file__).parent,
        "/root",
        ignore=["*.pyc", "__pycache__"],
    )


def _runtime_image(base_image: str) -> modal.Image:
    """Base engine image + the Python runtime modserve's proxy needs."""
    import modal

    if base_image == UPSTREAM_CUDA_IMAGE:  # a floating tag is never pulled again: use the digest the CLI pinned
        base_image = os.environ.get("MODSERVE_IMAGE_REF") or base_image
    # Allow pinning context-sift to a commit/tag/branch via env for reproducible builds
    # without hardcoding a SHA that drifts from upstream.
    sift_ref = os.environ.get("MODSERVE_CONTEXT_SIFT_REF", "").strip()
    sift_pkg = "context-sift @ git+https://github.com/joaoeudes7/compact_llm_summary.git"
    if sift_ref:
        sift_pkg = f"{sift_pkg}@{sift_ref}"
    return _bundle_src(
        modal.Image.from_registry(base_image, add_python="3.12")
        .entrypoint([])
        .apt_install("git")
        .pip_install(
            "huggingface-hub", "hf-xet", "httpx", "starlette",
            sift_pkg,
        )
        .env({
            "HF_XET_ENABLE": "1",
            "HF_HUB_ENABLE_XET": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HUB_DOWNLOAD_TIMEOUT": "120",
        })
    )


class Engine:
    """An inference server that exposes an OpenAI-compatible API.

    Subclasses declare *capabilities*; the CLI, TUI and runtime only use the
    features an engine supports (KV cache types, KV slot persistence, ...).
    """

    name = ""
    label = ""
    health_path = "/health"
    model_format = ""  # HF library tag of supported weights ("gguf"); "" = any text-generation model
    supports_kv_slots = False
    supports_speculative = False
    kv_cache_types: tuple[str, ...] = ()  # empty -> hide KV cache options
    image_presets: tuple[tuple[str, str], ...] = ()  # (label, image)

    @property
    def default_image(self) -> str:
        return next((img for _, img in self.image_presets if img != AUTO_DOCKER_IMAGE), "")

    def image(self) -> modal.Image:
        ref = os.environ.get("MODSERVE_IMAGE") or self.default_image
        if not ref:
            raise RuntimeError(f"Engine '{self.name}' needs a Docker image (--image or Settings).")
        return _runtime_image(ref)

    def serve_cmd(self, model: str, api_key: str = "", port: int = 8080, ctx_size: int = 65536, **options: Any) -> list[str]:
        raise NotImplementedError

    _CACHE_RE = re.compile(r"GPU\s*KV\s*cache\s*usage:\s*([\d.]+)%")
    _THROUGHPUT_RE = re.compile(r"Avg\s*(?:request|prompt)\s*throughput:\s*([\d.]+)\s*tok/s")

    def parse_metrics(self, line: str) -> dict[str, str]:
        """Extract dashboard metrics ('gpu_cache', 'throughput') from a log line.

        The default matches the common llama.cpp/vLLM log formats; override per engine.
        """
        found: dict[str, str] = {}
        if m := self._CACHE_RE.search(line):
            found["gpu_cache"] = m.group(1)
        if m := self._THROUGHPUT_RE.search(line):
            found["throughput"] = m.group(1)
        return found


class LlamaCppEngine(Engine):
    name = "llamacpp"
    label = "llama.cpp (llama-server)"
    model_format = "gguf"
    supports_kv_slots = True
    supports_speculative = True
    kv_cache_types = TURBO_KV_TYPES
    image_presets = tuple(DOCKER_IMAGE_PRESETS)

    def image(self) -> modal.Image:
        return _runtime_image(os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE)

    def serve_cmd(
        self,
        model: str,
        api_key: str = "",
        port: int = 8080,
        ctx_size: int = 65536,
        ctk: str = "turbo4",
        ctv: str = "turbo4",
        batch_size: int = 8192,
        ubatch_size: int = 2048,
        ngl: int = 999,
        slot_save_path: str = "",
        dflash_model: str = "",
        spec_type: str = "ngram-mod",
        spec_draft_n_max: int = 7,
        extra_args: str = "",
        local_draft: bool = True,
        binary: str = "",
        drop_flags: tuple[str, ...] = (),
    ) -> list[str]:
        _is_local = model.startswith(("/", ".", "~"))
        preset = image_preset_for(os.environ.get("MODSERVE_IMAGE") or DEFAULT_DOCKER_IMAGE)
        binary = binary or (preset.binary if preset else "/app/llama-server")
        cmd = [
            binary,
            "--host", "0.0.0.0",
            "--port", str(port),
            "--n-gpu-layers", str(ngl),
            "--ctx-size", str(ctx_size),
            "--batch-size", str(batch_size),
            "--ubatch-size", str(ubatch_size),
            "--cache-type-k", ctk,
            "--cache-type-v", ctv,
            "--flash-attn", "on",
            "--cache-prompt",
            "--cache-reuse", "256",
            "--cache-ram", os.environ.get("MODSERVE_CACHE_RAM") or "4096",
            "--cache-idle-slots",
            "--kv-unified",
            "--no-mmap",
            "--mlock",
        ]
        if slot_save_path:
            cmd += ["--slot-save-path", slot_save_path]
        if _is_local or model.startswith("hf://"):
            cmd += ["--model", model]
        else:
            cmd += ["-hf", model]
        if dflash_model:
            draft_path = _local_draft_path(dflash_model) if local_draft else ""
            if not local_draft:
                dflash_model = _hub_draft_spec(dflash_model)
            cmd += (["-md", draft_path] if draft_path else ["-hfd", dflash_model]) + ["--spec-draft-n-max", str(spec_draft_n_max)]
        cmd += ["--spec-type", spec_type]
        if api_key:
            cmd += ["--api-key", api_key]
        drop = tuple(dict.fromkeys([*(preset.drop_flags if preset else ()), *drop_flags, *_probe_unsupported_flags(binary)]))
        cmd = _drop_flags(cmd, drop)
        return [*cmd, *shlex.split(extra_args)] if extra_args.strip() else cmd


_PROBE_OPTIONAL_FLAGS: tuple[str, ...] = (
    "--spec-type", "--spec-draft-n-max", "--cache-reuse", "--cache-ram",
    "--cache-idle-slots", "--kv-unified", "--slot-save-path", "--mlock",
)
_UNSUPPORTED_FLAGS_CACHE: dict[str, tuple[str, ...]] = {}


def _probe_unsupported_flags(binary: str) -> tuple[str, ...]:
    """Optional flags that `binary` does not list in `--help` (fail-open when `binary` is not present locally)."""
    if binary in _UNSUPPORTED_FLAGS_CACHE:
        return _UNSUPPORTED_FLAGS_CACHE[binary]
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        return ()
    try:
        import subprocess

        res = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=10, check=False)
        help_text = (res.stdout or "") + "\n" + (res.stderr or "")
    except Exception:
        return ()
    if "--ctx-size" not in help_text:
        return ()
    missing = tuple(f for f in _PROBE_OPTIONAL_FLAGS if f not in help_text)
    _UNSUPPORTED_FLAGS_CACHE[binary] = missing
    return missing


def _drop_flags(cmd: list[str], flags: tuple[str, ...]) -> list[str]:
    """Remove unsupported flags (and their value when the next token isn't a flag)."""
    out: list[str] = []
    skip_value = False
    for i, arg in enumerate(cmd):
        if skip_value:
            skip_value = False
            continue
        if arg in flags:
            skip_value = i + 1 < len(cmd) and not cmd[i + 1].startswith("-")
            continue
        out.append(arg)
    return out


class CustomEngine(Engine):
    """Any OpenAI-compatible server image, started from a user command template.

    Placeholders: {model} {port} {ctx_size} {api_key}.
    """

    name = "custom"
    label = "Custom (OpenAI-compatible)"

    def __init__(self, cmd: str = "", health_path: str = "") -> None:
        self.cmd = cmd or os.environ.get("MODSERVE_ENGINE_CMD", "")
        self.health_path = health_path or os.environ.get("MODSERVE_ENGINE_HEALTH", "") or "/health"

    def serve_cmd(self, model: str, api_key: str = "", port: int = 8080, ctx_size: int = 65536, **options: Any) -> list[str]:
        if not self.cmd:
            raise RuntimeError("Custom engine needs a command template (--engine-cmd or Settings).")
        # Substitute per token (no str.format): braces in the template and spaces/quotes
        # in values cannot break the argv.
        values = {"{model}": model, "{port}": str(port), "{ctx_size}": str(ctx_size), "{api_key}": api_key}
        argv = []
        for token in shlex.split(self.cmd):
            for placeholder, value in values.items():
                token = token.replace(placeholder, value)
            argv.append(token)
        extra = options.get("extra_args", "")
        return [*argv, *shlex.split(extra)] if extra.strip() else argv


ENGINES: dict[str, Engine] = {
    "llamacpp": LlamaCppEngine(),
    "custom": CustomEngine(),
}


def get_engine(name: str = "", *, cmd: str = "", health_path: str = "") -> Engine:
    """Resolve an engine by name (falls back to llama.cpp); `custom` takes its options here."""
    name = name or os.environ.get("MODSERVE_ENGINE", "") or DEFAULT_ENGINE
    if name == "custom":
        return CustomEngine(cmd, health_path)
    return ENGINES.get(name, ENGINES[DEFAULT_ENGINE])
