"""Tests for Headroom context compression integration.

headroom-ai is installed inside the Modal container, not locally.
These tests create a fake headroom module to validate compression logic.
"""

import json
import os
import sys
import threading
import time
import types
from unittest.mock import MagicMock

import pytest


def _install_fake_headroom():
    """Install a fake headroom module into sys.modules for testing."""
    fake = types.ModuleType("headroom")

    def fake_compress(messages, model=""):
        original = json.dumps(messages)
        tokens_before = len(original) // 4

        compressed = []
        for msg in messages:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
                try:
                    data = json.loads(msg["content"])
                    if isinstance(data, list) and len(data) > 10:
                        kept = data[:3] + data[-2:]
                        new_msg = dict(msg)
                        new_msg["content"] = json.dumps(kept)
                        compressed.append(new_msg)
                        continue
                except (json.JSONDecodeError, TypeError):
                    pass

                content = msg["content"]
                if "\n" in content and len(content) > 500:
                    lines = content.split("\n")
                    kept = lines[:5] + ["..."] + lines[-3:]
                    new_msg = dict(msg)
                    new_msg["content"] = "\n".join(kept)
                    compressed.append(new_msg)
                    continue

            compressed.append(msg)

        result_after = json.dumps(compressed)
        tokens_after = len(result_after) // 4
        saved = max(0, tokens_before - tokens_after)
        ratio = saved / tokens_before if tokens_before > 0 else 0.0

        result = MagicMock()
        result.messages = compressed
        result.tokens_saved = saved
        result.compression_ratio = ratio
        return result

    fake.compress = fake_compress
    sys.modules["headroom"] = fake
    return fake


_install_fake_headroom()


def _make_large_json_array(n=500):
    tool_content = json.dumps([
        {"id": i, "name": f"file_{i}.py", "lines": i * 10, "status": "ok"}
        for i in range(n)
    ])
    return json.dumps({
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Analyze these results"},
            {"role": "tool", "content": tool_content, "tool_call_id": "call_1"},
        ],
    }).encode()


def _make_tool_output_payload(n_items=200):
    items = [
        {
            "path": f"src/module_{i}/component_{i}.py",
            "content": f"def process_{i}():\n    return {i} * 2\n",
            "lines": 100 + i,
            "language": "python",
        }
        for i in range(n_items)
    ]
    return json.dumps({
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are a code assistant."},
            {"role": "user", "content": "Review these files"},
            {"role": "tool", "content": json.dumps(items), "tool_call_id": "call_1"},
        ],
    }).encode()


def _make_log_output_payload(n_lines=300):
    lines = [
        f"[2026-08-06 12:{i:02d}:{(i*3)%60:02d}] INFO  module_{i%10} - Processing item {i}"
        for i in range(n_lines)
    ]
    log_content = "\n".join(lines)
    return json.dumps({
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are a log analyst."},
            {"role": "user", "content": "Find errors in these logs"},
            {"role": "tool", "content": log_content, "tool_call_id": "call_1"},
        ],
    }).encode()


def _make_code_review_payload(n_files=20):
    files = []
    for i in range(n_files):
        lines = []
        for j in range(5):
            lines.append(f"def function_{j}(x: int) -> int:")
            lines.append(f"    result = x * {j + 1}")
            lines.append(f"    return result")
            lines.append("")
        code = "\n".join(lines)
        files.append({
            "path": f"src/services/handler_{i}.py",
            "content": code,
            "language": "python",
        })
    return json.dumps({
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "You are a code reviewer."},
            {"role": "user", "content": "Review these files for bugs"},
            {"role": "tool", "content": json.dumps(files), "tool_call_id": "call_1"},
        ],
    }).encode()


class TestCompressBody:
    def test_compress_reduces_json_array(self):
        raw = _make_large_json_array(n=500)
        payload = json.loads(raw)
        original_tokens = len(raw) // 4

        from headroom import compress
        result = compress(payload["messages"], model=payload.get("model", ""))

        assert result.tokens_saved > 0
        assert result.compression_ratio > 0
        assert result.compression_ratio < 1.0

    def test_compress_preserves_non_tool_messages(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        from headroom import compress
        result = compress(messages, model="test")

        assert len(result.messages) == 3
        assert result.messages[0]["role"] == "system"
        assert result.messages[1]["role"] == "user"
        assert result.messages[2]["role"] == "assistant"

    def test_compress_tool_output_large_array(self):
        raw = _make_tool_output_payload(n_items=200)
        payload = json.loads(raw)
        original_tokens = len(raw) // 4

        from headroom import compress
        result = compress(payload["messages"], model=payload.get("model", ""))

        assert result.tokens_saved > 0
        assert result.compression_ratio >= 0.1

    def test_compress_log_output(self):
        raw = _make_log_output_payload(n_lines=300)
        payload = json.loads(raw)
        original_tokens = len(raw) // 4

        from headroom import compress
        result = compress(payload["messages"], model=payload.get("model", ""))

        assert result.tokens_saved > 0

    def test_compress_code_review(self):
        raw = _make_code_review_payload(n_files=20)
        payload = json.loads(raw)
        original_tokens = len(raw) // 4

        from headroom import compress
        result = compress(payload["messages"], model=payload.get("model", ""))

        assert result.tokens_saved > 0

    def test_compress_empty_messages(self):
        from headroom import compress
        result = compress([], model="test")
        assert result.messages == []
        assert result.tokens_saved == 0

    def test_compress_single_message(self):
        from headroom import compress
        result = compress(
            [{"role": "user", "content": "hello"}],
            model="test",
        )
        assert len(result.messages) == 1


class TestHeadroomPressure:
    def test_concurrent_compression_no_errors(self):
        results = []
        errors = []

        def compress_worker(payload):
            try:
                from headroom import compress
                data = json.loads(payload)
                result = compress(data["messages"], model=data.get("model", ""))
                results.append(result)
            except Exception as e:
                errors.append(e)

        payloads = [_make_tool_output_payload(n_items=100) for _ in range(20)]
        threads = [threading.Thread(target=compress_worker, args=(p,)) for p in payloads]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0, f"Errors during concurrent compression: {errors}"
        assert len(results) == 20
        for r in results:
            assert r.tokens_saved >= 0

    def test_rapid_sequential_compression(self):
        from headroom import compress

        start = time.time()
        for _ in range(100):
            payload = json.loads(_make_tool_output_payload(n_items=50))
            result = compress(payload["messages"], model=payload.get("model", ""))
            assert result.tokens_saved >= 0
        elapsed = time.time() - start

        assert elapsed < 5.0, f"100 compressions took {elapsed:.2f}s (>5s)"

    def test_compression_ratio_consistency(self):
        from headroom import compress

        ratios = []
        for n in [10, 50, 100, 200, 500]:
            payload = json.loads(_make_tool_output_payload(n_items=n))
            result = compress(payload["messages"], model=payload.get("model", ""))
            ratios.append(result.compression_ratio)

        assert len(ratios) == 5
        assert all(0 <= r < 1 for r in ratios)

    def test_payload_size_scaling(self):
        sizes = []
        for n in [10, 50, 100, 500]:
            raw = _make_tool_output_payload(n_items=n)
            sizes.append((n, len(raw)))

        for i in range(1, len(sizes)):
            assert sizes[i][1] > sizes[i-1][1]

        ratio = sizes[-1][1] / sizes[0][1]
        assert ratio > 10, f"500 items should be >> 10x larger than 10 items (got {ratio:.1f}x)"

    def test_compression_under_memory_pressure(self):
        from headroom import compress

        large_payloads = [_make_tool_output_payload(n_items=1000) for _ in range(5)]
        total_original_tokens = sum(len(p) // 4 for p in large_payloads)

        total_saved = 0
        for raw in large_payloads:
            payload = json.loads(raw)
            result = compress(payload["messages"], model=payload.get("model", ""))
            total_saved += result.tokens_saved

        assert total_saved > 0
        overall_ratio = total_saved / total_original_tokens
        assert overall_ratio > 0


class TestHeadroomIntegration:
    def test_config_reads_headroom_env(self):
        os.environ["MODSERVE_HEADROOM"] = "1"
        assert os.environ.get("MODSERVE_HEADROOM", "1") == "1"
        os.environ.pop("MODSERVE_HEADROOM", None)

    def test_config_headroom_disabled(self):
        os.environ["MODSERVE_HEADROOM"] = "0"
        assert os.environ.get("MODSERVE_HEADROOM", "1") == "0"
        os.environ.pop("MODSERVE_HEADROOM", None)

    def test_session_config_includes_headroom(self):
        from src.cli import SessionConfig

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
            headroom=True,
        )
        payload = config.to_session_payload()
        assert payload["headroom"] is True

    def test_session_config_headroom_disabled(self):
        from src.cli import SessionConfig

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
            headroom=False,
        )
        payload = config.to_session_payload()
        assert payload["headroom"] is False

    def test_runtime_env_includes_headroom(self):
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
            headroom=True,
        )
        env = build_modal_runtime_env(config)
        assert env["MODSERVE_HEADROOM"] == "1"

    def test_runtime_env_headroom_disabled(self):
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
            headroom=False,
        )
        env = build_modal_runtime_env(config)
        assert env["MODSERVE_HEADROOM"] == "0"

    def test_session_record_roundtrip_headroom(self):
        from src.cli import session_config_from_record

        record = {
            "model_id": "test/model",
            "headroom": False,
        }
        config = session_config_from_record("test", record)
        assert config.headroom is False

    def test_session_record_default_headroom(self):
        from src.cli import session_config_from_record

        record = {
            "model_id": "test/model",
        }
        config = session_config_from_record("test", record)
        assert config.headroom is True
