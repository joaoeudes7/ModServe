from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.providers import PROVIDERS
from src.providers.kaggle import KaggleProvider


def _sample_config() -> SimpleNamespace:
    return SimpleNamespace(
        sid="abc123",
        model_id="Qwen/Qwen3.5-4B-GGUF",
        gguf_filename="Qwen3.5-4B-Q4_K_M.gguf",
        port=8080,
        ctx_size=4096,
        ctk="q8_0",
        ctv="q8_0",
        batch_size=512,
        ubatch_size=256,
        ngl=-1,
        dflash_model="",
        spec_type="",
        spec_draft_n_max=0,
        timeout_secs=3600,
        extra_args="--jinja",
    )


def test_providers_registry_includes_kaggle() -> None:
    assert "kaggle" in PROVIDERS
    assert PROVIDERS["kaggle"].info.name == "kaggle"
    assert PROVIDERS["kaggle"].info.cost_unit == "free"


def test_normalize_gpu() -> None:
    provider = KaggleProvider()
    assert provider.normalize_gpu("") == "CPU"
    assert provider.normalize_gpu("CPU") == "CPU"
    assert provider.normalize_gpu("cpu") == "CPU"
    assert provider.normalize_gpu("T4") == "T4"
    assert provider.normalize_gpu("t4") == "T4"
    with pytest.raises(ValueError, match="not supported on Kaggle"):
        provider.normalize_gpu("H100")


def test_build_metadata_gpu_and_cpu() -> None:
    provider = KaggleProvider()
    gpu_meta = provider.build_metadata("sess1", "alice", gpu_tier="T4")
    assert gpu_meta["id"] == "alice/modserve-sess1"
    assert gpu_meta["title"] == "modserve-sess1"
    assert gpu_meta["code_file"] == "server.py"
    assert gpu_meta["is_private"] is True
    assert gpu_meta["enable_gpu"] is True
    assert gpu_meta["enable_tpu"] is False
    assert gpu_meta["enable_internet"] is True
    assert gpu_meta["machine_shape"] == "NvidiaTeslaT4"
    assert gpu_meta["dataset_sources"] == []
    assert gpu_meta["competition_sources"] == []
    assert gpu_meta["kernel_sources"] == []
    assert gpu_meta["model_sources"] == []

    cpu_meta = provider.build_metadata("sess2", "alice", gpu_tier="CPU")
    assert cpu_meta["enable_gpu"] is False
    assert cpu_meta["is_private"] is True
    assert cpu_meta["enable_internet"] is True
    assert "machine_shape" not in cpu_meta


def test_build_push_cmd() -> None:
    provider = KaggleProvider()
    gpu_cmd = provider.build_push_cmd("/tmp/stage", gpu_tier="T4")
    assert gpu_cmd == ["kaggle", "kernels", "push", "-p", "/tmp/stage", "--accelerator", "NvidiaTeslaT4"]

    cpu_cmd = provider.build_push_cmd("/tmp/stage", gpu_tier="CPU")
    assert cpu_cmd == ["kaggle", "kernels", "push", "-p", "/tmp/stage"]


def test_generate_server_script() -> None:
    provider = KaggleProvider()
    script = provider.generate_server_script(_sample_config())
    compile(script, "<kaggle-server>", "exec")
    assert "127.0.0.1" in script
    assert "hf-xet" in script
    assert "threading.Thread(target=_drain" in script
    assert "UserSecretsClient" in script
    assert "<redacted>" in script


def test_unsupported_operations_print_messages(capsys: pytest.CaptureFixture[str]) -> None:
    provider = KaggleProvider()
    provider.deploy()
    provider.extend()
    provider.cancel("sess1")
    out = capsys.readouterr().out
    assert "`deploy` is not supported on Kaggle" in out
    assert "`extend` is not supported on Kaggle" in out
    assert "`cancel` is not supported via the Kaggle CLI" in out


def test_credentials_come_from_kaggle_sources_only(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    from src.providers import save_provider_config

    provider = KaggleProvider()
    # modserve's provider `api_key` is the *server* key, never a Kaggle credential
    save_provider_config("kaggle", {"username": "bob", "api_key": "server-key"})
    assert not provider._has_credentials()
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "kaggle.json").write_text('{"username": "alice", "key": "k"}')
    assert provider._credentials() == ("alice", "k")
    assert provider._cli_env()["KAGGLE_USERNAME"] == "alice"


def test_run_requires_credentials(monkeypatch, capsys) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/kaggle")
    monkeypatch.setattr(KaggleProvider, "_has_credentials", lambda self: False)
    assert KaggleProvider().run(_sample_config()) == 1
