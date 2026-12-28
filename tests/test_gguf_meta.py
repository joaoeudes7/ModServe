import struct

import pytest

from src import gguf_meta
from src.gguf_meta import ModelDims, dims_from_metadata, read_metadata


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + payload


def _header(kvs: list[bytes]) -> bytes:
    return b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs)) + b"".join(kvs)


def _u32(v: int) -> bytes:
    return struct.pack("<I", v)


def test_read_metadata_stops_before_the_tokenizer():
    big_tokenizer_array = _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 10**9))  # claims 1e9 strings: never parsed
    buf = _header([
        _kv("general.architecture", 8, _s("qwen3moe")),
        _kv("qwen3moe.block_count", 4, _u32(48)),
        big_tokenizer_array,
    ])
    meta = read_metadata(buf)
    assert meta["general.architecture"] == "qwen3moe" and meta["qwen3moe.block_count"] == 48
    assert meta["tokenizer.vocab_size"] == 10**9  # the count is read, the (absent) strings are never parsed


def test_dims_dense_moe_swa_and_hybrid():
    base = {"general.architecture": "x", "x.block_count": 40, "x.attention.head_count": 32, "x.attention.head_count_kv": 8,
            "x.embedding_length": 4096, "x.attention.key_length": 128, "x.attention.value_length": 128, "x.context_length": 131072}
    dense = dims_from_metadata(base)
    assert isinstance(dense, ModelDims) and dense.kv_head_sum == 320 and dense.head_dim_sum == 256 and not dense.is_moe
    # 40 layers x 8 heads x 256 dims x 2 bytes x 16384 tokens
    assert abs(dense.kv_gb(16384) - 40 * 8 * 256 * 2 * 16384 / 1e9) < 1e-6
    moe = dims_from_metadata({**base, "x.expert_count": 128, "x.expert_used_count": 8})
    assert moe.is_moe and moe.n_expert_used == 8 and moe.kv_gb(16384) == dense.kv_gb(16384)  # experts don't change KV
    swa = dims_from_metadata({**base, "x.attention.sliding_window": 2048, "x.attention.sliding_window_pattern": [True, True, True, False] * 10})
    assert swa.swa_layers == 30 and swa.kv_gb(220000) < dense.kv_gb(220000) * 0.4  # 3 of 4 layers keep ~2k tokens only
    hybrid = dims_from_metadata({**base, "x.full_attention_interval": 4})
    assert abs(hybrid.kv_gb(16384) - dense.kv_gb(16384) / 4) < 1e-6  # only every 4th layer has a KV cache
    pattern = dims_from_metadata({**base, "x.layer_pattern": "M-M-M*-" * 5 + "M-"})
    assert pattern.kv_head_sum == 8 * 5  # only the `*` layers


def test_incomplete_or_foreign_metadata_returns_none():
    assert dims_from_metadata({}) is None
    assert dims_from_metadata({"general.architecture": "x"}) is None


def test_vocab_size_comes_from_the_token_count():
    from src.sizing import runtime_overhead_gb

    tokens = _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 202048))  # count only; no strings follow
    buf = _header([_kv("general.architecture", 8, _s("x")), _kv("x.block_count", 4, _u32(2)), tokens])
    assert read_metadata(buf)["tokenizer.vocab_size"] == 202048
    dims = ModelDims(arch="x", n_layer=2, kv_head_sum=4, head_dim_sum=256, vocab=202048)
    assert runtime_overhead_gb(dims) == runtime_overhead_gb(None) == 2.0  # the vocab is parsed, but no unmeasured term is applied

    # Scalar tokenizer key BEFORE the tokens array (Muse, Qwen...) must not stop reading vocab_size.
    buf_with_scalar = _header([
        _kv("general.architecture", 8, _s("x")),
        _kv("x.block_count", 4, _u32(2)),
        _kv("tokenizer.ggml.model", 8, _s("gpt2")),
        _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 151936)),
    ])
    assert read_metadata(buf_with_scalar)["tokenizer.vocab_size"] == 151936


def test_array_count_exceeding_remaining_bytes_raises_truncated():
    from src.gguf_meta import _Truncated

    bogus_array = _kv("x.huge", 9, struct.pack("<IQ", 4, 10**12))
    buf = _header([_kv("general.architecture", 8, _s("x")), bogus_array])
    with pytest.raises(_Truncated):
        read_metadata(buf)


def _serve(handler_cls):
    import socketserver
    import threading

    srv = socketserver.TCPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_bearer_token_is_not_forwarded_to_another_host_and_reads_are_capped(monkeypatch):
    import http.server

    seen = {}
    body = b"GGUF" + b"\0" * 3_000_000  # a server that ignores Range and sends everything

    class Target(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen["auth"] = self.headers.get("Authorization")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    target = _serve(Target)

    class Origin(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen["origin_auth"] = self.headers.get("Authorization")
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{target.server_address[1]}/f")  # another host name
            self.end_headers()

        def log_message(self, *a):
            pass

    origin = _serve(Origin)
    monkeypatch.setattr("huggingface_hub.hf_hub_url", lambda repo, filename: f"http://127.0.0.1:{origin.server_address[1]}/f")
    read_sizes = []
    real = gguf_meta.read_metadata

    def spy(buf):
        read_sizes.append(len(buf))
        return real(buf)

    monkeypatch.setattr(gguf_meta, "read_metadata", spy)
    try:
        assert gguf_meta.fetch_gguf_dims("o/r", "f.gguf", token="hf_SECRET", timeout=5) is None  # junk body: unknown, no crash
    finally:
        origin.shutdown()
        target.shutdown()
    assert seen["origin_auth"] == "Bearer hf_SECRET"  # the Hub itself gets the token
    assert seen["auth"] is None  # the CDN host does not
    assert read_sizes and max(read_sizes) <= 8_000_000  # never the whole body


@pytest.mark.parametrize("meta", [
    {"general.architecture": "x", "x.block_count": -40, "x.attention.head_count": 8, "x.attention.head_count_kv": 8, "x.attention.key_length": 128},
    {"general.architecture": "x", "x.block_count": 4, "x.attention.head_count": 0.5, "x.embedding_length": 64},
    {"general.architecture": "x", "x.block_count": 10 ** 9, "x.attention.head_count": 8, "x.attention.key_length": 128},
    {"general.architecture": "x", "x.block_count": 4, "x.attention.head_count": 8, "x.attention.key_length": 10 ** 9},
])
def test_hostile_dimensions_mean_unknown_never_fits(meta):
    assert dims_from_metadata(meta) is None


def test_more_swa_layers_than_layers_is_clamped_and_nested_arrays_are_refused():
    d = dims_from_metadata({
        "general.architecture": "x", "x.block_count": 4, "x.attention.head_count": 8, "x.attention.head_count_kv": 4,
        "x.attention.key_length": 128, "x.attention.sliding_window": 1024, "x.attention.sliding_window_pattern": [True] * 50,
    })
    assert d is not None and d.swa_layers <= d.n_layer
    nested = _kv("x.nested", 9, struct.pack("<IQ", 9, 1) + struct.pack("<IQ", 4, 0))  # array of arrays
    with pytest.raises(ValueError):
        read_metadata(_header([_kv("general.architecture", 8, _s("x")), nested]))
