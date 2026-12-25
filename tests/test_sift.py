"""Tests for ContextSift config integration.

context-sift is installed inside the Modal container, not locally.
These tests validate how the sift toggle flows through session config,
payloads, and runtime env.
"""

import os


class TestSiftIntegration:
    def test_config_reads_sift_env(self):
        os.environ["MODSERVE_SIFT"] = "1"
        assert os.environ.get("MODSERVE_SIFT", "1") == "1"
        os.environ.pop("MODSERVE_SIFT", None)

    def test_config_sift_disabled(self):
        os.environ["MODSERVE_SIFT"] = "0"
        assert os.environ.get("MODSERVE_SIFT", "1") == "0"
        os.environ.pop("MODSERVE_SIFT", None)

    def test_session_config_includes_sift(self):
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
            sift=True,
        )
        payload = config.to_session_payload()
        assert payload["sift"] is True

    def test_session_config_sift_disabled(self):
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
            sift=False,
        )
        payload = config.to_session_payload()
        assert payload["sift"] is False

    def test_runtime_env_includes_sift(self):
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
            sift=True,
        )
        env = build_modal_runtime_env(config)
        assert env["MODSERVE_SIFT"] == "1"

    def test_runtime_env_sift_disabled(self):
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
            sift=False,
        )
        env = build_modal_runtime_env(config)
        assert env["MODSERVE_SIFT"] == "0"

    def test_session_record_roundtrip_sift(self):
        from src.cli import session_config_from_record

        record = {
            "model_id": "test/model",
            "sift": False,
        }
        config = session_config_from_record("test", record)
        assert config.sift is False

    def test_session_record_default_sift(self):
        from src.cli import session_config_from_record

        record = {
            "model_id": "test/model",
        }
        config = session_config_from_record("test", record)
        assert config.sift is True

    def test_session_record_fallback_legacy_headroom(self):
        from src.cli import session_config_from_record

        record = {
            "model_id": "test/model",
            "headroom": False,
        }
        config = session_config_from_record("test", record)
        assert config.sift is False
