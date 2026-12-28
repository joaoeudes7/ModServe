"""Read the model's own dimensions from the GGUF header (one partial HTTP request) to size the KV cache.

Why: the KV cache grows with layers x KV heads x head size, which differs wildly between models
(0.1 - 4+ GB per 16k tokens at f16). A constant is wrong; the header has the real numbers.
Everything here is fail-open: unreadable header -> None -> callers keep their estimate.
"""
from __future__ import annotations

import struct
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STOP_PREFIX = "tokenizer."  # arch keys come before the (huge) tokenizer arrays
_MAX_LIST = 1024


class _Truncated(Exception):
    pass


def _take(buf: bytes, off: int, fmt: str) -> tuple[Any, int]:
    size = struct.calcsize("<" + fmt)
    if off + size > len(buf):
        raise _Truncated
    return struct.unpack_from("<" + fmt, buf, off)[0], off + size


def _value(buf: bytes, off: int, vtype: int) -> tuple[Any, int]:
    if vtype in _SCALARS:
        return _take(buf, off, _SCALARS[vtype])
    if vtype == 8:
        n, off = _take(buf, off, "Q")
        if off + n > len(buf):
            raise _Truncated
        return buf[off:off + n].decode("utf-8", "replace"), off + n
    if vtype == 9:
        etype, off = _take(buf, off, "I")
        if etype == 9:
            raise ValueError("nested GGUF arrays are not part of any model header")  # also stops recursion bombs
        n, off = _take(buf, off, "Q")
        if n > len(buf) - off:
            raise _Truncated
        out: list[Any] = []
        for _ in range(n):
            item, off = _value(buf, off, etype)
            if len(out) < _MAX_LIST:
                out.append(item)
        return out, off
    raise ValueError(f"unknown GGUF value type {vtype}")


def read_metadata(buf: bytes) -> dict[str, Any]:
    """Key/values up to the tokenizer section. Raises `_Truncated` if `buf` ends before they do."""
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    _version, off = _take(buf, 4, "I")
    _n_tensors, off = _take(buf, off, "Q")
    n_kv, off = _take(buf, off, "Q")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        key, off = _value(buf, off, 8)
        vtype, off = _take(buf, off, "I")
        if key.startswith(_STOP_PREFIX) and vtype == 9:
            if key == "tokenizer.ggml.tokens":  # only the count (= vocabulary size); the strings are never parsed
                _etype, off = _take(buf, off, "I")
                meta["tokenizer.vocab_size"], off = _take(buf, off, "Q")
            break  # the first tokenizer array starts the huge part of the header
        meta[key], off = _value(buf, off, vtype)
    return meta


@dataclass(frozen=True)
class ModelDims:
    arch: str
    n_layer: int
    kv_head_sum: float  # sum over layers of KV heads (layers without attention count 0)
    head_dim_sum: int  # key_length + value_length
    n_expert: int = 0
    n_expert_used: int = 0
    window: int = 0  # sliding-window size (0 = none)
    swa_layers: int = 0  # layers that only keep `window` tokens
    ctx_len: int = 0
    vocab: int = 0  # vocabulary size (sizes the logits buffer)

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1

    def kv_gb(self, ctx_tokens: int) -> float:
        """KV cache at f16 for `ctx_tokens` (callers scale by the cache type's factor)."""
        layers_with_kv = max(1, self.n_layer)
        per_layer_bytes = (self.kv_head_sum / layers_with_kv) * self.head_dim_sum * 2  # K+V, f16
        full_layers = max(0, self.n_layer - self.swa_layers)
        swa_tokens = min(ctx_tokens, self.window + 2048) if self.window else ctx_tokens
        total = per_layer_bytes * (full_layers * ctx_tokens + self.swa_layers * swa_tokens)
        return total / 1e9


def dims_from_metadata(meta: dict[str, Any]) -> ModelDims | None:
    arch = str(meta.get("general.architecture") or "")
    if not arch:
        return None
    get = lambda name: meta.get(f"{arch}.{name}")  # noqa: E731
    try:
        return _dims(meta, arch, get)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None  # a header with nonsense numbers means "unknown", never "fits"


def _dims(meta: dict[str, Any], arch: str, get: Any) -> ModelDims | None:
    n_layer = int(get("block_count") or 0)
    if not 0 < n_layer <= 1024:
        return None
    n_head = get("attention.head_count")
    n_kv = get("attention.head_count_kv")
    emb = int(get("embedding_length") or 0)
    if not n_layer or (n_kv is None and n_head is None):
        return None
    heads = n_head if not isinstance(n_head, list) else (sum(n_head) / len(n_head) if n_head else 0)
    if isinstance(n_kv, list):
        kv_sum = float(sum(n_kv))
        n_layer_kv = len(n_kv) or n_layer
    else:
        kv_sum = float(n_kv if n_kv is not None else heads) * n_layer
        n_layer_kv = n_layer
    key_len = int(get("attention.key_length") or (emb // int(heads) if emb and heads else 0))
    val_len = int(get("attention.value_length") or key_len)
    if not 0 < key_len <= 8192 or not 0 < val_len <= 8192 or kv_sum < 0 or kv_sum > 1024 * 1024:
        return None
    # Hybrid models: only every Nth layer is full attention (the rest keep no KV cache).
    interval = int(get("full_attention_interval") or 0)
    if interval > 1 and not isinstance(n_kv, list):
        kv_sum = float(n_kv if n_kv is not None else heads) * -(-n_layer // interval)
    layer_pattern = get("layer_pattern")  # hybrid stacks (e.g. "M-M-M*-..."): only the `*` layers keep a KV cache
    if isinstance(layer_pattern, str) and "*" in layer_pattern and not isinstance(n_kv, list):
        kv_sum = float(n_kv if n_kv is not None else heads) * layer_pattern.count("*")
    window = int(get("attention.sliding_window") or 0)
    pattern = get("attention.sliding_window_pattern")
    swa = 0
    if window and isinstance(pattern, list):
        swa = sum(1 for p in pattern if p is True or p == 1)
    elif window and isinstance(pattern, int) and pattern > 1:
        swa = n_layer - -(-n_layer // pattern)  # every `pattern`-th layer is global
    swa = min(swa, n_layer_kv)  # cannot have more sliding-window layers than layers
    if n_layer_kv != n_layer:
        n_layer = n_layer_kv
    return ModelDims(
        arch=arch, n_layer=n_layer, kv_head_sum=kv_sum, head_dim_sum=key_len + val_len,
        n_expert=int(get("expert_count") or 0), n_expert_used=int(get("expert_used_count") or 0),
        window=window if swa else 0, swa_layers=swa, ctx_len=int(get("context_length") or 0),
        vocab=int(meta.get("tokenizer.vocab_size") or get("vocab_size") or 0),
    )


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects (the Hub serves files from a CDN) but never forward the bearer token to another host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_u, new_u = urllib.parse.urlparse(req.full_url), urllib.parse.urlparse(newurl)
            if new_u.netloc != old_u.netloc or new_u.scheme != old_u.scheme:
                new.remove_header("Authorization")
        return new


def fetch_gguf_dims(repo: str, filename: str, token: str | None = None, timeout: float = 20.0) -> ModelDims | None:
    """Dimensions from the first bytes of `filename` in `repo` (grows the range until the header fits)."""
    try:
        from huggingface_hub import hf_hub_url

        url = hf_hub_url(repo, filename)
        for size in (1_000_000, 4_000_000, 8_000_000):  # arch keys come before the tokenizer arrays: the header is small
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            opener = urllib.request.build_opener(_SameHostRedirects)
            with opener.open(req, timeout=timeout) as resp:  # noqa: S310 (Hub URL)
                buf = resp.read(size)  # never more than asked for, even if the server ignored the Range header
            try:
                return dims_from_metadata(read_metadata(buf))
            except _Truncated:
                continue
        return None
    except Exception:
        return None
