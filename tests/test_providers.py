from __future__ import annotations

import json
import sys

import pytest

import src.cli as cli
from src.providers import (
    PROVIDER_ENV_VAR,
    get_provider,
    get_provider_config_path,
    list_providers,
    load_default_provider,
    load_provider_config,
    resolve_provider_name,
    save_default_provider,
    save_provider_config,
)
from src.providers.colab import ColabProvider
from src.providers.modal import ModalProvider


class TestProviderRegistry:
    def test_lists_modal_and_colab(self):
        names = [p.info.name for p in list_providers()]
        assert "modal" in names
        assert "colab" in names

    def test_get_provider_case_insensitive(self):
        assert isinstance(get_provider("Modal"), ModalProvider)
        assert isinstance(get_provider("COLAB"), ColabProvider)

    def test_get_provider_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("aws")


class TestResolveProviderName:
    def test_errors_when_unset(self, monkeypatch, tmp_path):
        monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        with pytest.raises(ValueError, match="No provider selected"):
            resolve_provider_name("")

    def test_prefers_cli_over_env_and_config(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps({"provider": "colab"}), encoding="utf-8")
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.setenv(PROVIDER_ENV_VAR, "colab")
        assert resolve_provider_name("modal") == "modal"

    def test_prefers_env_over_config(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps({"provider": "modal"}), encoding="utf-8")
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.setenv(PROVIDER_ENV_VAR, "colab")
        assert resolve_provider_name("") == "colab"

    def test_falls_back_to_config(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps({"provider": "colab"}), encoding="utf-8")
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)
        assert resolve_provider_name("") == "colab"

    def test_save_and_load_default_provider(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        saved = save_default_provider("colab")
        assert saved == cfg_path
        assert load_default_provider() == "colab"

    def test_save_unknown_provider_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        with pytest.raises(ValueError, match="Unknown provider"):
            save_default_provider("gcp")

    def test_per_provider_configs_are_isolated(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        modal_path = save_provider_config("modal", {"region": "us-east", "gpu": "L4"})
        colab_path = save_provider_config("colab", {"gpu": "T4", "high_mem": True})

        assert modal_path == tmp_path / "providers" / "modal.json"
        assert colab_path == tmp_path / "providers" / "colab.json"
        assert modal_path != colab_path
        assert load_provider_config("modal") == {"region": "us-east", "gpu": "L4"}
        assert load_provider_config("colab") == {"gpu": "T4", "high_mem": True}
        assert get_provider_config_path("modal") == modal_path

    def test_per_provider_config_unknown_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider_config_path("azure")


class TestColabProvider:
    def test_build_new_cmd_gpu(self):
        p = ColabProvider()
        assert p.build_new_cmd("s1", "T4") == ["colab", "new", "-s", "s1", "--gpu", "T4"]

    def test_build_new_cmd_cpu_omits_gpu_flag(self):
        p = ColabProvider()
        assert p.build_new_cmd("s1", "CPU") == ["colab", "new", "-s", "s1"]

    def test_build_new_cmd_high_mem(self):
        p = ColabProvider()
        assert p.build_new_cmd("s1", "A100", high_mem=True) == [
            "colab", "new", "-s", "s1", "--gpu", "A100", "--high-mem"
        ]

    def test_normalize_gpu_maps_modal_aliases(self):
        p = ColabProvider()
        assert p.normalize_gpu("A100-80GB") == "A100"
        assert p.normalize_gpu("A10G") == "L4"

    def test_normalize_gpu_rejects_unknown(self):
        p = ColabProvider()
        with pytest.raises(ValueError, match="not supported on Colab"):
            p.normalize_gpu("H200")

    def test_build_exec_cmd(self):
        p = ColabProvider()
        assert p.build_exec_cmd("s1", "/tmp/run.py", timeout=0) == [
            "colab", "exec", "-s", "s1", "-f", "/tmp/run.py", "--timeout", "0"
        ]
        assert p.build_exec_cmd(
            "s1", "/tmp/run.py", timeout=0, env={"HF_TOKEN": "hf_x", "MODSERVE_API_KEY": "k"}
        ) == [
            "colab", "exec", "-s", "s1", "-f", "/tmp/run.py", "--timeout", "0",
            "--env", "HF_TOKEN=hf_x",
            "--env", "MODSERVE_API_KEY=k",
        ]

    def test_generate_server_script_is_valid_python(self):
        p = ColabProvider()
        cfg = cli.SessionConfig(
            sid="s1",
            model_id="Qwen/Qwen3.5-4B-GGUF",
            hf_token="hf_test",
            api_key="secret",
            timeout_secs=3600,
            gpu_tier="T4",
            suffix="",
            gguf_model="Qwen/Qwen3.5-4B-GGUF",
            gguf_filename="model.gguf",
            port=8080,
        )
        script = p.generate_server_script(cfg)
        compile(script, "<colab_script>", "exec")
        assert '"model_id": "Qwen/Qwen3.5-4B-GGUF"' in script
        assert '"gguf_filename": "model.gguf"' in script
        assert "hf_test" not in script
        assert "secret" not in script
        assert "MODSERVE_API_KEY" in script
        assert "trycloudflare" in script

    def test_deploy_and_extend_report_unsupported(self, capsys):
        p = ColabProvider()
        p.deploy()
        out = capsys.readouterr().out
        assert "not supported on Google Colab" in out
        p.extend()
        out2 = capsys.readouterr().out
        assert "not supported on Google Colab" in out2

    def test_run_rejects_keep_alive(self, monkeypatch, capsys):
        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg, keep_alive=True) == 1
        assert "not yet supported" in capsys.readouterr().out

    def test_run_stops_session_on_success(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd))
            return sp.CompletedProcess(cmd, 0)

        monkeypatch.setattr(sp, "run", fake_run)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="hf_tok", api_key="k",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 0
        assert calls[0][:4] == ["colab", "new", "-s", "s1"]
        assert calls[1][:4] == ["colab", "exec", "-s", "s1"]
        assert calls[2] == ["colab", "stop", "-s", "s1"]

    def test_run_skips_exec_when_new_fails(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd))
            return sp.CompletedProcess(cmd, 2)

        monkeypatch.setattr(sp, "run", fake_run)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 2
        assert len(calls) == 1

    def test_run_stops_session_on_keyboard_interrupt(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd))
            if cmd[1] == "exec":
                raise KeyboardInterrupt()
            return sp.CompletedProcess(cmd, 0)

        monkeypatch.setattr(sp, "run", fake_run)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 0
        assert calls[-1] == ["colab", "stop", "-s", "s1"]


class TestProviderCliCommands:
    def test_providers_command_renders_comparison(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)
        monkeypatch.setattr(sys, "argv", ["modserve", "providers"])
        cli.main()
        out = capsys.readouterr().out
        assert "Modal" in out
        assert "Google Colab" in out
        assert "Default provider: (none)" in out

    def test_use_command_persists_provider(self, monkeypatch, tmp_path, capsys):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.setattr(sys, "argv", ["modserve", "use", "colab"])
        cli.main()
        assert json.loads(cfg_path.read_text(encoding="utf-8"))["provider"] == "colab"
        assert "Default provider set to 'colab'" in capsys.readouterr().out

    def test_deploy_colab_exits_nonzero(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        monkeypatch.setattr(
            sys,
            "argv",
            ["modserve", "deploy", "--provider", "colab", "--gguf-model", "org/model"],
        )
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
