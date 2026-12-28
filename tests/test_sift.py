"""Tests for ContextSift config integration.

context-sift is installed inside the Modal container, not locally.
These tests validate how the sift toggle flows through session config,
payloads, and runtime env.
"""

import pytest

from tests.test_kv_slots import _install_fake_starlette, kv_app  # noqa: F401


class TestSiftIntegration:
    @pytest.mark.parametrize("sift", [True, False])
    def test_session_config_and_runtime_env_sift(self, sift):
        from src.cli import SessionConfig, build_modal_runtime_env

        config = SessionConfig(
            sid="test",
            model_id="test/model",
            hf_token="",
            api_key="",
            timeout_secs=3600,
            gpu_tier="T4",
            suffix="",
            gguf_model="test/model",
            gguf_filename="",
            sift=sift,
        )
        assert config.to_session_payload()["sift"] is sift
        assert build_modal_runtime_env(config)["MODSERVE_SIFT"] == ("1" if sift else "0")

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ({"model_id": "test/model", "sift": False}, False),
            ({"model_id": "test/model"}, True),
            ({"model_id": "test/model", "headroom": False}, False),
        ],
    )
    def test_session_record_sift_resolution(self, record, expected):
        from src.cli import session_config_from_record

        assert session_config_from_record("test", record).sift is expected


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ({"sift": False}, False),
        ({"sift": True}, True),
        ({}, True),
    ],
)
def test_parse_sift_flag_handles_bool_false_in_session_dict(kv_app, monkeypatch, record, expected):  # noqa: F811
    monkeypatch.delenv("MODSERVE_SIFT", raising=False)
    assert kv_app._parse_sift_flag(record) is expected


def test_compress_body_ignores_multimodal_length_and_returns_raw_when_unchanged(kv_app, monkeypatch):  # noqa: F811
    import asyncio
    import json
    import types

    _install_fake_starlette(monkeypatch)
    monkeypatch.setattr(kv_app, "_config", lambda: {"sift": True, "ctx": 1000})
    sift_calls = []
    sent_bodies = []

    class _FakeUpstreamResp:
        status_code = 200
        headers = {}

        async def aiter_bytes(self):
            yield b"{}"

        async def aclose(self):
            return None

    class _FakeClient:
        def build_request(self, method, path, headers=None, content=None, params=None):
            sent_bodies.append(content)
            return content

        async def send(self, req, stream=True):
            return _FakeUpstreamResp()

    server = kv_app._S()
    server._server_ready = True
    server._sift_ready = True
    server._sift = lambda text: sift_calls.append(text) or text
    server._client = _FakeClient()
    web_app = server.web()
    proxy_fn = next(r.endpoint for r in web_app.routes if r.path == "/{path:path}")

    # 1) Huge multimodal list content must not be counted as string chars.
    multimodal_raw = json.dumps({
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 90000}}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next question"},
        ]
    }).encode()

    class _Req:
        method = "POST"
        url = types.SimpleNamespace(path="/v1/chat/completions")
        headers = {}
        query_params = {}

        def __init__(self, body):
            self._body = body

        async def body(self):
            return self._body

    asyncio.run(proxy_fn(_Req(multimodal_raw)))
    assert sent_bodies[-1] is multimodal_raw
    assert sift_calls == []

    # 2) Tool-calling conversation over char threshold where compressor saves 0 chars
    #    must return exact raw bytes (no needless json.dumps re-encoding).
    long_text = "x" * 90000
    tool_raw = json.dumps({
        "messages": [
            {"role": "user", "content": long_text},
            {"role": "assistant", "content": "calling", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "result"},
            {"role": "user", "content": "done?"},
        ]
    }, indent=2).encode()  # formatting distinguishes raw bytes from json.dumps(payload)

    asyncio.run(proxy_fn(_Req(tool_raw)))
    assert sent_bodies[-1] is tool_raw
    assert len(sift_calls) == 1
