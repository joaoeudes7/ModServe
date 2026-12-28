"""Model ↔ image compatibility and GGUF prefetch helpers (shared by the CLI, TUI and the Modal app).

Everything here is fail-open: network or parsing problems return "unknown" so a run can continue.
"""
from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from typing import Callable

from src.gguf_files import _SHARD_RE

_ARCH_RE = re.compile(r"\{\s*LLM_ARCH_\w+\s*,\s*\"([^\"]+)\"\s*\}")
DEFAULT_QUANTS = ("Q4_K_M", "Q4_0")


_ARCHS: dict[str, frozenset[str]] = {}

# Widely used, long-supported architectures. Anything else gets a heads-up before the run is paid for; add one
# here once its llama.cpp support has settled.
ESTABLISHED_ARCHS = frozenset({
    "llama", "llama4", "mistral3", "qwen2", "qwen2moe", "qwen2vl", "qwen3", "qwen3moe", "qwen3vl", "qwen3vlmoe",
    "qwen35", "qwen35moe", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4", "phi2", "phi3", "command-r", "cohere2",
    "deepseek2", "chatglm", "glm4", "glm4moe", "falcon", "starcoder2", "stablelm", "internlm2", "minicpm",
    "minicpm3", "granite", "exaone", "olmo2", "gpt-oss",
})


def new_arch_warning(arch: str) -> str:
    """Heads-up for a new or uncommon architecture ('' when established or unknown)."""
    if not arch or arch in ESTABLISHED_ARCHS:
        return ""
    return (
        f"New or uncommon architecture '{arch}': llama.cpp support may be recent. Memory estimates, the chat "
        "template / tool calling and speculative decoding may not work as expected; try a short timeout first."
    )


def fetch_supported_archs(url: str, timeout: float = 8.0) -> frozenset[str] | None:
    """Architecture names a llama.cpp checkout knows, parsed from its `src/llama-arch.cpp`.
    Only successes are cached: one offline moment must not mark every later check "unknown"."""
    if not url or not url.startswith("https://"):
        return None
    if url in _ARCHS:
        return _ARCHS[url]
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https sources)
            text = resp.read(8_000_000).decode("utf-8", "replace")
    except Exception:
        return None
    archs = frozenset(_ARCH_RE.findall(text))
    if archs:
        _ARCHS[url] = archs
    return archs or None


def peek_supported_archs(url: str) -> frozenset[str] | None:
    """Already-fetched architecture set (no network): lets the UI mark rows without blocking."""
    return _ARCHS.get(url)


def model_architecture(model: str, token: str | None = None) -> str | None:
    """`general.architecture` of a Hugging Face GGUF repo (from the Hub's gguf metadata), if available."""
    repo = model.split(":", 1)[0]
    if not repo or repo.startswith(("/", ".", "~")):
        return None
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token or None).model_info(repo, expand=["gguf"])
        gguf = getattr(info, "gguf", None) or {}
        arch = gguf.get("architecture") if isinstance(gguf, dict) else None
        return str(arch) if arch else None
    except Exception:
        return None


@dataclass(frozen=True)
class ImageVerdict:
    status: str  # "ok" | "unsupported" | "unknown"
    arch: str = ""
    alternative: str = ""  # image that supports the architecture, when `status == "unsupported"`
    message: str = ""


def check_image_arch(
    image: str,
    model: str,
    token: str | None = None,
    *,
    arch_of: Callable[[str, str | None], str | None] = model_architecture,
    archs_for: Callable[[str], frozenset[str] | None] = fetch_supported_archs,
) -> ImageVerdict:
    """Can `image`'s llama.cpp load `model`? Unknown answers never block the run."""
    from src.providers import IMAGE_PRESETS, image_preset_for

    preset = image_preset_for(image)
    if preset is None or not preset.arch_source:  # custom/unknown image: no Hub metadata call needed
        return ImageVerdict("unknown", "")
    arch = arch_of(model, token)
    if not arch:
        return ImageVerdict("unknown", "")
    supported = archs_for(preset.arch_source)
    if supported is None:
        return ImageVerdict("unknown", arch)
    if arch in supported:
        return ImageVerdict("ok", arch)
    incomplete = False
    for other in IMAGE_PRESETS:
        if other is preset or not other.arch_source or other.engine != preset.engine or other.device != preset.device or other.match:
            continue
        other_archs = archs_for(other.arch_source)
        if other_archs is None:
            incomplete = True  # not loaded yet: cannot claim that no image supports it
            continue
        if arch in other_archs:
            return ImageVerdict(
                "unsupported", arch, other.image,
                f"Model architecture '{arch}' is not supported by '{preset.label}'; '{other.label}' supports it.",
            )
    if incomplete:
        return ImageVerdict("unknown", arch)
    return ImageVerdict(
        "unsupported", arch, "",
        f"Model architecture '{arch}' is not supported by '{preset.label}' (no known image supports it yet).",
    )


def pick_gguf_files(files: list[str], quant: str = "") -> list[str]:
    """Files `llama-server -hf <repo>[:quant]` would use: one GGUF, or all shards of one split GGUF.

    Returns [] when the choice is ambiguous, so callers fall back to letting llama-server decide.
    """
    ggufs = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    tags = [quant] if quant else list(DEFAULT_QUANTS)
    for tag in tags:
        tag_pat = re.compile(rf"(?:^|[^A-Za-z0-9]){re.escape(tag)}(?:[^A-Za-z0-9]|$)", re.IGNORECASE)
        hits = [f for f in ggufs if tag_pat.search(f)]
        if not hits:
            continue
        groups: dict[str, list[str]] = {}
        for f in hits:
            m = _SHARD_RE.match(f)
            groups.setdefault(m.group("stem") if m else f, []).append(f)
        if len(groups) != 1:
            return []
        chosen = sorted(next(iter(groups.values())))
        m = _SHARD_RE.match(chosen[0])
        if m and len(chosen) != int(m.group("total")):
            return []  # incomplete shard set
        return chosen
    if not quant and len(ggufs) == 1:
        return ggufs
    return []


def prefetch_hf_gguf(model: str, token: str | None = None, log: Callable[[str], None] = print) -> bool:
    """Warm the HF cache with hf-xet (multi-connection) so `llama-server -hf` finds the file already there.

    Never raises: on any doubt it returns False and llama-server downloads on its own.
    """
    repo, _, quant = model.partition(":")
    if not repo or repo.startswith(("/", ".", "~")) or "://" in repo:
        return False
    try:
        from huggingface_hub import HfApi, hf_hub_download

        files = pick_gguf_files(HfApi(token=token or None).list_repo_files(repo), quant)
        if not files:
            return False
        for name in files:
            log(f"[prefetch] {repo}/{name}")
            hf_hub_download(repo, filename=name, token=token or None)
        return True
    except Exception as exc:
        log(f"[prefetch] skipped ({type(exc).__name__}); llama-server will download it")
        return False
