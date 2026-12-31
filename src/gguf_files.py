"""Pick GGUF files inside a Hugging Face repo: quant variants of the model and optional DFlash-2 drafters.

Pure helpers (`group_repo_files`, `dflash_run_options`) are separated from the one network call
(`list_repo_ggufs`) so the CLI, TUI and tests share the same rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

DFLASH_SPEC_TYPE = "draft-dflash2"
DFLASH_N_MAX = 15
# Text-only, single slot: what the model card recommends alongside the drafter.
DFLASH_EXTRA_ARGS = "--no-mmproj -np 1"
PREFERRED_QUANTS = ("Q4_K_M", "Q4_K_XL", "Q4_0", "Q5_K_M", "Q5_K_XL", "Q8_0")  # a leading "UD-" (Unsloth Dynamic) is ignored
PREFERRED_DRAFTER_QUANTS = ("Q4_0", "Q8_0")

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(r"((?:UD-)?(?:IQ|Q)\d(?:_[A-Z0-9]+)*|MXFP4(?:_[A-Z0-9]+)*|TQ[12]_0|BF16|F16|F32)(?=[-_.]|$)", re.IGNORECASE)
_EXTRA_TOKENS = (("mmproj", "mmproj"), ("lora", "lora"), ("imatrix", "imatrix"))
_DRAFT_TOKENS = ("dflash", "dspark", "mtp", "draft")  # "eagle" is also a real model family (RWKV-Eagle): not a marker
_DRAFT_ARCHS = ("dflash", "dspark", "mtp", "eagle", "draft")
_DRAFT_SIZE_FRACTION = 0.05  # a "model" under 5% of the repo's largest one is a drafter/helper, not the main model


def norm_quant(quant: str) -> str:
    return quant.removeprefix("UD-")


@dataclass(frozen=True)
class GgufChoice:
    filename: str  # exact path in the repo (first shard for split models)
    quant: str
    size_gb: float
    short: str = ""  # filename minus the prefix shared by the repo's files (tells variants apart)

    @property
    def label(self) -> str:
        size = f"{self.size_gb:.1f} GB" if self.size_gb else "size n/a"
        return f"{self.quant or self.short or self.filename}  ·  {size}"


@dataclass(frozen=True)
class RepoGgufs:
    models: list[GgufChoice] = field(default_factory=list)
    drafters: list[GgufChoice] = field(default_factory=list)
    has_mmproj: bool = False
    skipped: int = 0  # LoRA / imatrix files kept out of the picker
    ctx_len: int = 0  # the model's own context limit (GGUF `context_length`), 0 = unknown
    arch: str = ""
    dims: Any = None  # ModelDims from the GGUF header (KV cache sizing), None = unknown


def quant_of(filename: str) -> str:
    stem = filename.rsplit("/", 1)[-1]
    stem = re.sub(r"\.gguf$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
    found = _QUANT_RE.findall(stem)
    if not found and "/" in filename:  # unsloth-style layout: <QUANT>/<model>-00001-of-0000N.gguf
        found = _QUANT_RE.findall(filename.rsplit("/", 1)[0].rsplit("/", 1)[-1])
    return found[-1].upper() if found else ""


def classify(filename: str) -> str:
    """"model" | "draft" | "mmproj" | "lora" | "imatrix" | "other" - by whole name tokens, not substrings
    (`RWKV-Eagle-7B` is a model, `Flora-3B` is not a LoRA)."""
    low = filename.lower()
    if not low.endswith(".gguf"):
        return "other"
    tokens = set(re.split(r"[^a-z0-9]+", low))
    for token, kind in _EXTRA_TOKENS:
        if token in tokens:
            return kind
    if tokens & set(_DRAFT_TOKENS):
        return "draft"
    return "model"


def _common_prefix_len(names: list[str]) -> int:
    if len(names) < 2:
        return 0
    first, last = min(names), max(names)
    n = 0
    while n < min(len(first), len(last)) and first[n] == last[n]:
        n += 1
    cut = max(first.rfind("-", 0, n), first.rfind("_", 0, n), first.rfind("/", 0, n))
    return cut + 1 if cut > 0 else 0


def group_repo_files(files: list[tuple[str, int]]) -> RepoGgufs:
    """`files` = (path, size_bytes). Handles root files and one-folder-per-quant layouts; split GGUFs
    collapse into one choice (first shard, summed size)."""
    buckets: dict[str, dict[str, list[tuple[str, int]]]] = {"model": {}, "draft": {}}
    has_mmproj = False
    skipped = 0
    for name, size in files:
        kind = classify(name)
        if kind == "mmproj":
            has_mmproj = True
            continue
        if kind in ("lora", "imatrix"):
            skipped += 1
            continue
        if kind == "other":
            continue
        base = name.rsplit("/", 1)[-1]
        m = _SHARD_RE.match(base)
        folder = name.rsplit("/", 1)[0] + "/" if "/" in name else ""
        key = folder + (m.group("stem") if m else base)
        buckets[kind].setdefault(key, []).append((name, size or 0))

    def to_choices(groups: dict[str, list[tuple[str, int]]]) -> list[GgufChoice]:
        firsts = [sorted(parts)[0][0] for parts in groups.values()]
        cut = _common_prefix_len(firsts)
        out = [
            GgufChoice(first, quant_of(first), round(sum(sz for _, sz in parts) / 1e9, 2), first[cut:])
            for first, parts in zip(firsts, groups.values(), strict=True)
        ]
        return sorted(out, key=lambda c: (c.size_gb, c.filename))

    models, drafters = to_choices(buckets["model"]), to_choices(buckets["draft"])
    if models and models[-1].size_gb >= 3.0:
        floor = models[-1].size_gb * _DRAFT_SIZE_FRACTION
        tiny = [c for c in models if c.size_gb < floor]
        if tiny:  # e.g. 0.5 GB helper files next to a 20+ GB model: never offer them as "the model"
            models = [c for c in models if c.size_gb >= floor]
            drafters = sorted(drafters + tiny, key=lambda c: (c.size_gb, c.filename))
    return RepoGgufs(models, drafters, has_mmproj, skipped)


def _preferred_index(choices: list[GgufChoice], preferred: tuple[str, ...]) -> int:
    for quant in preferred:
        for i, c in enumerate(choices):
            if norm_quant(c.quant) == quant:
                return i
    for prefix in ("Q4", "Q5", "Q6", "Q8"):  # no preferred quant: a mainstream one beats the smallest (often IQ2) file
        for i, c in enumerate(choices):
            if norm_quant(c.quant).upper().startswith(prefix):
                return i
    return max(len(choices) - 1, 0)  # sorted by size: the largest is the best quality


def default_model_index(choices: list[GgufChoice]) -> int:
    return _preferred_index(choices, PREFERRED_QUANTS)


def default_drafter_index(choices: list[GgufChoice]) -> int:
    return _preferred_index(choices, PREFERRED_DRAFTER_QUANTS)


def dflash_run_options(repo: str, drafter_filename: str) -> dict[str, object]:
    """Engine settings that go with a DFlash-2 drafter stored in `repo` (`repo:file.gguf` form)."""
    return {
        "dflash_model": f"{repo}:{drafter_filename}",
        "spec_type": DFLASH_SPEC_TYPE,
        "spec_draft_n_max": DFLASH_N_MAX,
        "extra_args": DFLASH_EXTRA_ARGS,
    }


def list_repo_ggufs(repo: str, token: str | None = None) -> RepoGgufs | None:
    """GGUF files of a Hub repo with sizes; None when it cannot be listed (callers keep the manual path)."""
    if not repo or repo.startswith(("/", ".", "~")) or "/" not in repo:
        return None
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token or None)
        info = api.model_info(repo, files_metadata=True, timeout=20)
        grouped = group_repo_files([(s.rfilename, getattr(s, "size", 0) or 0) for s in (info.siblings or [])])
        dims = None
        if grouped.models:  # the header of the default quant holds the model's dimensions (same for every quant)
            try:
                from gguf_meta import fetch_gguf_dims
            except ImportError:
                from src.gguf_meta import fetch_gguf_dims  # type: ignore[import-not-found]

            first = default_model_index(grouped.models)
            order = [first] + [i for i in range(len(grouped.models)) if i != first][:2]  # a couple of fallbacks
            for i in order:
                found = fetch_gguf_dims(repo, grouped.models[i].filename, token)
                if found is not None and not any(tok in found.arch.lower() for tok in _DRAFT_ARCHS):
                    dims = found
                    break
        if dims is not None:
            return replace(grouped, ctx_len=dims.ctx_len, arch=dims.arch, dims=dims)
        try:  # header unreadable: fall back to the Hub's own summary (`expand` can't combine with files_metadata)
            gguf = getattr(api.model_info(repo, expand=["gguf"], timeout=20), "gguf", None) or {}
        except Exception:
            gguf = {}
        return replace(grouped, ctx_len=int(gguf.get("context_length") or 0), arch=str(gguf.get("architecture") or ""))
    except Exception:
        return None


def download_gguf(repo: str, filename: str, token: str | None = None) -> str:
    """hf-xet download of one GGUF; for split files (...-00001-of-0000N.gguf) fetch every shard first."""
    from huggingface_hub import hf_hub_download

    m = _SHARD_RE.match(filename.rsplit("/", 1)[-1])
    if m:
        from huggingface_hub import list_repo_files

        stem, total = m.group("stem"), m.group("total")
        # the prefix may live in a folder: keep the folder, replace only the shard stem/total
        folder = filename.rsplit("/", 1)[0] + "/" if "/" in filename else ""
        pat = re.compile(re.escape(folder + stem) + r"-\d{5}-of-" + re.escape(total) + r"\.gguf", re.IGNORECASE)
        for name in sorted(list_repo_files(repo, token=token)):
            if name != filename and pat.fullmatch(name):  # exactly this shard set, not another quant sharing a prefix
                hf_hub_download(repo, filename=name, token=token)
    return hf_hub_download(repo, filename=filename, token=token)


def gguf_total_size(repo: str, filename: str, token: str | None = None) -> float | None:
    """Bytes of `filename`, summing every shard of a split GGUF (`...-00001-of-0000N.gguf`)."""
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token or None).model_info(repo, files_metadata=True, timeout=20)
        sizes = {s.rfilename: (getattr(s, "size", 0) or 0) for s in (info.siblings or [])}
        m = _SHARD_RE.match(filename)
        if m is None:
            return float(sizes.get(filename, 0)) or None
        shard = re.compile(re.escape(m.group("stem")) + r"-\d{5}-of-" + re.escape(m.group("total")) + r"\.gguf", re.IGNORECASE)
        parts = [sz for name, sz in sizes.items() if shard.fullmatch(name)]  # exactly this set, not `m-Q8-0000…` too
        return float(sum(parts)) or None
    except Exception:
        return None


def resolve_quant_file(repo: str, tag: str, token: str | None = None) -> str:
    """The model file behind a `repo:Q4_K_M` quant tag (llama.cpp's `-hf` form); "" when unknown."""
    try:
        from huggingface_hub import HfApi

        info = HfApi(token=token or None).model_info(repo, files_metadata=True, timeout=20)
        models = group_repo_files([(s.rfilename, getattr(s, "size", 0) or 0) for s in (info.siblings or [])]).models
    except Exception:
        return ""
    wanted = tag.upper()
    return next((c.filename for c in models if wanted in (c.quant, norm_quant(c.quant))), "")
