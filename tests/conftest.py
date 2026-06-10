import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest


@pytest.fixture
def mock_shutil_which(monkeypatch):
    def _mock(cmd_exists: bool = True):
        if cmd_exists:
            monkeypatch.setattr(
                shutil, "which", lambda cmd: "/usr/local/bin/modal" if cmd == "modal" else None
            )
        else:
            monkeypatch.setattr(shutil, "which", lambda cmd: None)
        return cmd_exists

    return _mock


@pytest.fixture
def mock_token_file(monkeypatch):
    def _mock(token_json: bool = True, token_toml: bool = False, env_token: bool = False):
        real_exists = os.path.exists

        def _exists(path):
            if ".modal/token.json" in str(path):
                return token_json
            if ".modal.toml" in str(path):
                return token_toml
            return real_exists(path)

        monkeypatch.setattr(os.path, "exists", _exists)

        if env_token:
            monkeypatch.setenv("MODAL_TOKEN_ID", "test-id")
            monkeypatch.setenv("MODAL_TOKEN_SECRET", "test-secret")
        else:
            monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
            monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    return _mock


@pytest.fixture
def mock_hf_download(monkeypatch, tmp_path) -> Callable[[dict[str, Any] | None], Path]:
    def _make_config(overrides: dict[str, Any] | None = None) -> Path:
        config = {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "num_attention_heads": 32,
            "head_dim": 128,
            "num_key_value_heads": 32,
            "intermediate_size": 11008,
            "model_type": "llama",
        }
        if overrides:
            config.update(overrides)
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        import huggingface_hub

        monkeypatch.setattr(
            huggingface_hub, "hf_hub_download", lambda *args, **kwargs: str(config_path)
        )
        return config_path

    return _make_config
