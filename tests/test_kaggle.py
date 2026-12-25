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
    out = capsys.readouterr().out
    assert "`deploy` is not supported on Kaggle" in out
    assert "`extend` is not supported on Kaggle" in out


def test_credentials_come_from_kaggle_sources_only(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    from src.providers import save_provider_config

    provider = KaggleProvider()
    # modserve's provider `api_key` is the *server* key, never a Kaggle credential
    save_provider_config("kaggle", {"username": "bob", "api_key": "server-key"})
    monkeypatch.setattr(KaggleProvider, "_cli_config", lambda self: None)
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


def test_token_and_cli_oauth_auth(tmp_path, monkeypatch) -> None:
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    provider = KaggleProvider()
    monkeypatch.setattr(KaggleProvider, "_cli_config", lambda self: None)
    assert not provider._has_credentials()
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok")
    assert provider._has_credentials()
    monkeypatch.delenv("KAGGLE_API_TOKEN")
    # OAuth cache: only `kaggle config view` succeeding proves it; username parsed from it
    monkeypatch.setattr(KaggleProvider, "_cli_config", lambda self: "- username: carol\n- path: x")
    assert provider._has_credentials()
    assert provider._resolve_username() == "carol"
    assert provider.info.login_cmd == ("kaggle", "auth", "login")


def test_machine_catalog_shared_and_custom() -> None:
    import pytest as _pt

    from src.providers import PROVIDERS, machine_tier

    # common machines share specs across providers; only pricing differs
    assert PROVIDERS["modal"].info.gpu_tiers["A100"]["vram"] == PROVIDERS["colab"].info.gpu_tiers["A100"]["vram"] == 40
    # provider-specific override and fully custom machines
    assert PROVIDERS["kaggle"].info.gpu_tiers["CPU"]["vram"] == 30
    assert machine_tier("P100", vram=16, rank=1, cu_per_hour=0)["vram"] == 16
    with _pt.raises(ValueError):
        machine_tier("MYSTERY")


def test_auto_select_uses_provider_tiers(capsys) -> None:
    from src.cli import recommend_gpu, resolve_gpu_tier
    from src.providers import PROVIDERS

    kaggle = PROVIDERS["kaggle"].info.gpu_tiers
    colab = PROVIDERS["colab"].info.gpu_tiers
    assert recommend_gpu(7.0, tiers=kaggle) == "T4"
    assert resolve_gpu_tier("", None, False, 21.0, 220000, tiers=colab, image="")[0] == "A100"
    with pytest.raises(SystemExit):  # 35B Q8 fits nothing on Kaggle
        resolve_gpu_tier("", None, False, 37.0, 220000, tiers=kaggle, image="")
    assert "No machine on this provider fits" in capsys.readouterr().out


def test_machine_specs_and_decode_estimate() -> None:
    from src.providers import PROVIDERS, estimate_decode_tps, machine_tier

    a100 = PROVIDERS["modal"].info.gpu_tiers["A100"]
    assert a100["mem_bw_gbps"] == 1555 and a100["arch"].startswith("Ampere")
    assert estimate_decode_tps(a100, 20.0) == pytest.approx(1555 * 0.6 / 20.0)
    assert estimate_decode_tps(PROVIDERS["colab"].info.gpu_tiers["G4"], 20.0) is None  # unknown bw
    two_t4 = machine_tier("T4", count=2, cu_per_hour=0.0)
    assert two_t4["vram"] == 32 and two_t4["gpus"] == 2 and two_t4["mem_bw_gbps"] == 320


def test_kaggle_t4_is_two_cards() -> None:
    from src.providers import PROVIDERS
    from src.tui.state import machine_label

    t4 = PROVIDERS["kaggle"].info.gpu_tiers["T4"]
    assert t4["gpus"] == 2 and t4["vram"] == 32
    assert machine_label("kaggle", "T4") == "2×T4 32G"


def test_parse_quota_and_prevent_over_quota(monkeypatch, capsys) -> None:
    from src.providers.kaggle import parse_quota, quota_label

    raw = '[{"resource":"GPU","used":"0.41h","remaining":"29.59h","total":"30.00h","refreshAt":"2026-12-26T00:00:00+00:00"},' \
          '{"resource":"TPU","used":"0.00h","remaining":"20.00h","total":"20.00h","refreshAt":"x"}]'
    quota = parse_quota(raw)
    assert quota["remaining"] == pytest.approx(29.59) and quota["total"] == 30.0
    assert quota_label(quota) == "29.6h left of 30h" and quota_label(None) == "~30h/wk free"
    assert parse_quota("not json") is None

    provider = KaggleProvider()
    monkeypatch.setattr(KaggleProvider, "ensure_auth", lambda self: True)
    monkeypatch.setattr(KaggleProvider, "_resolve_username", lambda self: "alice")
    monkeypatch.setattr(KaggleProvider, "quota", lambda self: {"used": 29.5, "remaining": 0.5, "total": 30.0, "refresh_at": "2026-12-26T00:00:00"})
    cfg = _sample_config()
    cfg.gpu_tier = "T4"
    assert provider.run(cfg) == 1  # 1h requested, 0.5h left
    assert "only 0.5h of quota is left" in capsys.readouterr().out


def test_find_public_url() -> None:
    from src.providers.kaggle import find_public_url

    assert find_public_url("[kaggle] Public URL: https://abc-def.trycloudflare.com") == "https://abc-def.trycloudflare.com"
    assert find_public_url("[kaggle] llama-server ready on port 8080") == ""


def test_cancel_deletes_only_modserve_kernel(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(KaggleProvider, "ensure_auth", lambda self: True)
    monkeypatch.setattr(KaggleProvider, "_resolve_username", lambda self: "alice")
    monkeypatch.setattr("subprocess.run", lambda cmd, **kw: calls.append(cmd))
    KaggleProvider().cancel("sess1")
    assert calls[0][-3:] == ["delete", "alice/modserve-sess1", "-y"]
