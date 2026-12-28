import json
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any, Callable

import pytest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _FakeImage:
    @classmethod
    def from_registry(cls, *args, **kwargs):
        return cls()

    def add_local_dir(self, *args, **kwargs):
        return self

    def entrypoint(self, *args, **kwargs):
        return self

    def env(self, *args, **kwargs):
        return self

    def apt_install(self, *args, **kwargs):
        return self

    def run_commands(self, *args, **kwargs):
        return self

    def pip_install(self, *args, **kwargs):
        return self


def _make_fake_modal():
    def concurrent(**kwargs):
        del kwargs
        return lambda obj: obj

    return types.SimpleNamespace(
        Image=_FakeImage,
        concurrent=concurrent,
        config=types.SimpleNamespace(_profile=types.SimpleNamespace(active_workspace="test-ws")),
        exception=types.SimpleNamespace(ApiError=RuntimeError),
    )


def pytest_configure(config):
    del config
    if "modal" not in sys.modules:
        sys.modules["modal"] = _make_fake_modal()


@pytest.fixture(autouse=True)
def stub_modal_module(monkeypatch, request):
    if "e2e" in request.keywords:
        yield
        return
    fake_modal = _make_fake_modal()
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    yield fake_modal


@pytest.fixture
def mock_shutil_which(monkeypatch):
    def _mock(cmd_exists: bool = True):
        if cmd_exists:
            monkeypatch.setattr(
                shutil, "which", lambda cmd: "/usr/local/bin/modal" if cmd == "modal" else None
            )
        else:
            monkeypatch.setattr(shutil, "which", lambda cmd: None)
            # also hide CLIs installed next to the test interpreter
            monkeypatch.setattr("src.providers.ProviderInfo.find_cli", lambda self: None)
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


@pytest.fixture(autouse=True)
def _no_network_for_tui(monkeypatch):
    """TUI tests must not hit the Hugging Face API from background threads (flaky, and the event loop may be closed)."""
    try:
        import src.tui.app as tui_app
    except Exception:  # textual/modal not installed in this interpreter
        return
    monkeypatch.setattr(tui_app, "fetch_trending_gguf_presets", lambda **kwargs: [])
    monkeypatch.setattr(tui_app, "fetch_repo_hints", lambda *args, **kwargs: {})
    monkeypatch.setattr(tui_app, "fetch_provider_balance", lambda name: {})
    monkeypatch.setattr(tui_app, "modal_cached_models", lambda: set())
    monkeypatch.setattr(tui_app, "check_cli_updates", lambda: {})


@pytest.fixture(autouse=True)
def _no_arch_fetch_in_tui(monkeypatch):
    try:
        import src.tui.app as tui_app
    except Exception:
        return
    monkeypatch.setattr(tui_app.ModserveApp, "_load_arch_sets", lambda self: None)


@pytest.fixture(autouse=True)
def _no_arch_lookup_in_cli(monkeypatch):
    """`run` must not ask the Hub for the architecture during tests."""
    import src.cli

    monkeypatch.setattr(src.cli, "_warn_new_arch", lambda *a: None)
    monkeypatch.setattr(src.cli, "_preflight", lambda *a: None)
    monkeypatch.setattr("src.preflight.colab_balance", lambda: None)


@pytest.fixture(autouse=True)
def _no_image_pin(monkeypatch):
    """Launch tests must not ask the registry for digests (nor write the pin to the real config)."""
    monkeypatch.setenv("MODSERVE_PIN_IMAGE", "0")
    monkeypatch.delenv("MODSERVE_IMAGE_REF", raising=False)


@pytest.fixture(autouse=True)
def _isolated_local_sessions(monkeypatch, tmp_path_factory):
    """Colab/Kaggle session records must never touch (or read) the developer's real config directory."""
    tmp = tmp_path_factory.mktemp("local-sessions")
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp / "local-sessions.json"))
    monkeypatch.setenv("MODSERVE_COLAB_SESSIONS_PATH", str(tmp / "colab-sessions.json"))


@pytest.fixture
def turbo_default(monkeypatch):
    """The default image is upstream llama.cpp; tests about the TurboQuant path opt into it explicitly."""
    import src.engines as engines
    import src.providers as providers

    monkeypatch.setattr(providers, "DEFAULT_DOCKER_IMAGE", providers.TURBO_CUDA_IMAGE)
    monkeypatch.setattr(engines, "DEFAULT_DOCKER_IMAGE", providers.TURBO_CUDA_IMAGE)
    monkeypatch.setattr(providers, "get_docker_image", lambda: providers.TURBO_CUDA_IMAGE)
    import src.tui.app as tui_app
    import src.tui.state as tui_state

    for module in (tui_app, tui_state):
        if hasattr(module, "DEFAULT_DOCKER_IMAGE"):
            monkeypatch.setattr(module, "DEFAULT_DOCKER_IMAGE", providers.TURBO_CUDA_IMAGE)
