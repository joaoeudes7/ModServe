from __future__ import annotations

import json

from src.tui import state


class TestTuiState:
    def test_default_presets_returned_when_empty(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        presets = state.get_presets()
        assert len(presets) == 1
        assert presets[0]["model_id"] == state.DEFAULT_PRESET_MODEL
        assert presets[0]["gpu"] == "T4"

    def test_save_preset_appends(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        state.save_preset({"model_id": "org/custom", "gpu": "L4", "timeout": "2h", "cache": "turbo4"})
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert len(data["presets"]) == 1
        assert data["presets"][0]["model_id"] == "org/custom"
        assert state.remove_preset("org/custom") is True
        assert state.remove_preset("org/custom") is False
        assert json.loads(cfg_path.read_text(encoding="utf-8"))["presets"] == []

    def test_save_global_settings_persists_provider_and_hf_token(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        state.save_global_settings("colab", hf_token="hf_abc123")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert data["provider"] == "colab"
        assert data["hf_token"] == "hf_abc123"
        assert state.get_hf_token() == "hf_abc123"

    def test_estimate_preset_cost_modal_and_colab(self):
        modal_est = state.estimate_preset_cost("modal", "T4", "4h")
        colab_est = state.estimate_preset_cost("colab", "T4", "4h")
        assert "$0.59/h" in modal_est
        assert "$2.36 max" in modal_est
        assert "CU/h" in colab_est
        assert "6.4 CU est." in colab_est

    def test_provider_status_missing_cli_shows_setup_badge(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        monkeypatch.setattr("shutil.which", lambda _name: None)
        status = state.get_provider_status("colab")
        assert status.ready is False
        assert status.badge == "[colab: SETUP]"
        assert "google-colab-cli" in status.install_hint

    def test_parse_slash_command(self):
        assert state.parse_slash_command("/provider colab") == ("provider", "colab")
        assert state.parse_slash_command(":settings") == ("settings", "")
        assert state.parse_slash_command("") == ("", "")

    def test_build_run_argv(self):
        argv = state.build_run_argv(
            "colab",
            "Qwen/Qwen3.5-4B-GGUF",
            gpu="T4",
            timeout="2h",
            cache="turbo4",
            gguf_filename="model.gguf",
            api_key="secret",
            hf_token="hf_tok",
        )
        assert argv[:5] == ["modserve", "run", "--provider", "colab", "--gguf-model"]
        assert "Qwen/Qwen3.5-4B-GGUF:model.gguf" in argv
        assert "--api-key" in argv
        assert "--hf-token" in argv
        assert "--yes" in argv

    def test_redact_argv_masks_secrets(self):
        argv = state.build_run_argv(
            "modal",
            "org/model",
            api_key="top-secret",
            hf_token="hf_private",
        )
        safe = state.redact_argv(argv)
        assert "top-secret" not in safe
        assert "hf_private" not in safe
        assert safe[safe.index("--api-key") + 1] == "<redacted>"
        assert safe[safe.index("--hf-token") + 1] == "<redacted>"

    def test_save_global_settings_clears_hf_token(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        state.save_global_settings("modal", hf_token="hf_old")
        assert state.get_hf_token() == "hf_old"
        state.save_global_settings("modal", hf_token="")
        assert state.get_hf_token() == ""
        assert "hf_token" not in json.loads(cfg_path.read_text(encoding="utf-8"))

    def test_parse_params_b(self):
        assert state.parse_params_b("Qwen/Qwen3.5-4B-GGUF") == 4.0
        assert state.parse_params_b("unsloth/GLM-4.7-32B-Instruct-GGUF") == 32.0
        assert state.parse_params_b("org/Llama-70B-GGUF") == 70.0
        assert state.parse_params_b("org/no-size-gguf") is None

    def test_gpu_for_params_b(self):
        assert state.gpu_for_params_b(4.0) == "T4"
        assert state.gpu_for_params_b(14.0) == "T4"
        assert state.gpu_for_params_b(24.0) == "L4"
        assert state.gpu_for_params_b(32.0) == "A100"
        assert state.gpu_for_params_b(56.0) == "A100-80GB"

    def test_fetch_trending_gguf_presets_filters_over_60b(self, monkeypatch):
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)

        class FakeModel:
            def __init__(self, mid: str, last_modified=None):
                self.id = mid
                self.last_modified = last_modified

        class FakeApi:
            def __init__(self, token=None):
                del token

            def list_models(self, *, filter=None, sort=None, limit=None, search=None):
                assert filter == "gguf"
                assert sort == "trending_score"
                assert limit is not None
                del search
                return [
                    FakeModel("org/big-70B-GGUF", now),
                    FakeModel("org/stale-8B-GGUF", now - timedelta(days=90)),
                    FakeModel("org/small-4B-GGUF", now - timedelta(days=10)),
                    FakeModel("org/unknown-GGUF", now),
                    FakeModel("org/mid-32B-GGUF", now - timedelta(days=30)),
                    FakeModel("org/small-4B-GGUF", now - timedelta(days=10)),
                ]

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        presets = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=5)
        assert [p["model_id"] for p in presets] == [
            "org/small-4B-GGUF",
            "org/mid-32B-GGUF",
        ]
        assert presets[0]["gpu"] == "T4"
        assert presets[1]["gpu"] == "A100"


class TestTuiAppMount:
    def test_app_mounts_and_toggles_provider(self, monkeypatch, tmp_path):
        import asyncio

        import pytest

        pytest.importorskip("textual")
        from src.tui.app import ModserveApp, PickerScreen, SettingsScreen

        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        monkeypatch.setenv("KAGGLE_USERNAME", "testuser")
        monkeypatch.setenv("KAGGLE_KEY", "testkey")
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

        async def _run():
            app = ModserveApp()
            async with app.run_test() as pilot:
                await pilot.pause()
                initial = app.active_provider
                await pilot.press("p")
                await pilot.pause()
                assert app.active_provider != initial
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app.active_provider != initial
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app.active_provider == initial
                await pilot.press("s")
                await pilot.pause()
                assert isinstance(app.screen, SettingsScreen)
                await pilot.press("escape")
                await pilot.pause()
                await pilot.press("m")
                await pilot.pause()
                assert isinstance(app.screen, PickerScreen)
                await pilot.press("escape")
                await pilot.pause()

        asyncio.run(_run())


def test_parse_colab_balance() -> None:
    from src.tui.state import parse_colab_balance

    out = "[colab] x\n\nCurrent balance: 391.78 compute units\nUsage rate: 0.00/hr"
    assert parse_colab_balance(out) == "391.78 CU"
    assert parse_colab_balance("nothing") == ""


def test_docker_image_config_roundtrip(tmp_path, monkeypatch) -> None:
    from src.providers import DEFAULT_DOCKER_IMAGE, get_docker_image
    from src.tui.state import save_global_settings

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    assert get_docker_image() == DEFAULT_DOCKER_IMAGE
    save_global_settings("modal", docker_image="me/llama:custom")
    assert get_docker_image() == "me/llama:custom"
    save_global_settings("modal", docker_image=DEFAULT_DOCKER_IMAGE)
    assert get_docker_image() == DEFAULT_DOCKER_IMAGE


def test_resolve_docker_image_auto() -> None:
    from src.providers import AUTO_DOCKER_IMAGE, DEFAULT_DOCKER_IMAGE, resolve_docker_image

    assert (
        resolve_docker_image("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", AUTO_DOCKER_IMAGE)
        == "mhald/ternary-bonsai-27b-gguf-llamacpp-cuda"
    )
    assert (
        resolve_docker_image("someone/model-IQ2_KT.gguf", AUTO_DOCKER_IMAGE)
        == "ghcr.io/ikawrakow/ik-llama-cpp:cu12-server"
    )
    assert resolve_docker_image("unsloth/Qwen3-30B-GGUF", AUTO_DOCKER_IMAGE) == DEFAULT_DOCKER_IMAGE
    assert (
        resolve_docker_image("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "me/custom:latest")
        == "me/custom:latest"
    )


def test_auto_image_applied_to_env(monkeypatch, tmp_path) -> None:
    from src import cli

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "c.json"))
    monkeypatch.delenv("MODSERVE_IMAGE", raising=False)
    from src.providers import save_config

    save_config({"docker_image": "auto"})
    cli._apply_docker_image("", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF")
    assert __import__("os").environ["MODSERVE_IMAGE"] == "mhald/ternary-bonsai-27b-gguf-llamacpp-cuda"
    monkeypatch.delenv("MODSERVE_IMAGE")
    cli._apply_docker_image("", "unsloth/Qwen3-30B-GGUF")
    assert "MODSERVE_IMAGE" not in __import__("os").environ


def test_select_image_preset_map() -> None:
    from src.providers import DEFAULT_DOCKER_IMAGE, resolve_docker_image, select_image_preset

    # format match via the gguf filename, not just the repo name
    assert select_image_preset("acme/model-GGUF", "model-IQ3_KT.gguf").image.startswith("ghcr.io/ikawrakow")
    assert select_image_preset("acme/plain-GGUF", "plain-Q4_K_M.gguf").image == DEFAULT_DOCKER_IMAGE
    # unknown engine -> no preset -> default image
    assert select_image_preset("x", "", engine="vllm") is None
    assert resolve_docker_image("x", "auto", "", "vllm") == DEFAULT_DOCKER_IMAGE


def test_kv_cache_types_follow_image() -> None:
    from src.providers import DEFAULT_DOCKER_IMAGE, coerce_cache_type, kv_cache_types_for_image

    assert "turbo4" in kv_cache_types_for_image(DEFAULT_DOCKER_IMAGE)
    upstream = "ghcr.io/ggml-org/llama.cpp:server-cuda"
    assert "turbo4" not in kv_cache_types_for_image(upstream)
    assert coerce_cache_type("turbo4", upstream) == "q8_0"
    assert coerce_cache_type("q4_0", upstream) == "q4_0"
    assert coerce_cache_type("turbo3", "me/custom:latest") == "q8_0"


def test_drop_flags_removes_flag_and_value() -> None:
    from src.engines import _drop_flags

    cmd = ["bin", "--kv-unified", "--cache-reuse", "256", "--mlock", "--port", "1"]
    assert _drop_flags(cmd, ("--kv-unified", "--cache-reuse")) == ["bin", "--mlock", "--port", "1"]


def test_ctx_and_extra_args_settings_roundtrip(tmp_path, monkeypatch) -> None:
    from src.engines import LlamaCppEngine
    from src.tui.state import save_global_settings
    from src.providers import get_default_ctx_size, get_extra_args, parse_ctx_size

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "c.json"))
    assert get_default_ctx_size() == "220k" and get_extra_args() == ""
    save_global_settings("modal", ctx_size="128k", extra_args="--jinja --rope-scaling yarn")
    assert parse_ctx_size(get_default_ctx_size()) == 128000
    assert get_extra_args() == "--jinja --rope-scaling yarn"
    cmd = LlamaCppEngine().serve_cmd("m/x", extra_args=get_extra_args())
    assert cmd[-3:] == ["--jinja", "--rope-scaling", "yarn"]
    save_global_settings("modal", ctx_size="220k", extra_args="")
    assert get_extra_args() == ""


def test_machine_choices_and_fit_life() -> None:
    from src.tui.state import fit_life, machine_choices

    assert machine_choices("kaggle") == ["T4"]
    assert machine_choices("modal")[0] == "T4" and "CPU" not in machine_choices("modal")
    load, bar = fit_life("modal", "A100", 35.0, 32000, "turbo4")  # ~21 GB weights+kv on 40 GB
    assert load is not None and load < 1.0 and "3fa36a" in bar or "d4a72c" in bar
    load, bar = fit_life("kaggle", "T4", 35.0, 220000, "turbo4")
    assert load is not None and load > 1.0 and "d4574c" in bar  # does not fit on a T4
    assert fit_life("modal", "A100", None, 32000, "turbo4")[0] is None


def test_cost_benefit_relative_to_other_machines() -> None:
    from src.tui.state import cost_benefit

    # 7B model: fits everywhere, cheapest fit is the T4 -> A100/H100 are poor deals
    assert cost_benefit("modal", "T4", 7.0, 32000, "turbo4")[0] == "best"
    assert cost_benefit("modal", "H100", 7.0, 32000, "turbo4")[0] == "pricey"
    # 35B model: T4 can't hold it; A100 is the cheapest fit, 80GB/H100 cost more
    assert cost_benefit("modal", "T4", 35.0, 32000, "turbo4")[0] == "nofit"
    assert cost_benefit("modal", "A100", 35.0, 32000, "turbo4")[0] == "best"
    assert cost_benefit("modal", "A100-80GB", 35.0, 32000, "turbo4")[0] == "ok"  # 2.69/2.19
    assert cost_benefit("modal", "H100", 35.0, 32000, "turbo4")[0] == "pricey"
    assert cost_benefit("kaggle", "T4", 7.0, 32000, "turbo4")[0] == "best"  # free, only option
    assert cost_benefit("modal", "A100", None, 32000, "turbo4")[0] == "unknown"


def test_machine_label_tells_variants_apart() -> None:
    from src.tui.state import machine_label

    assert machine_label("modal", "A100") == "A100 40G"
    assert machine_label("modal", "A100-80GB") == "A100 80G"
    assert machine_label("modal", "Unknown") == "Unknown"


def test_effective_machine_uses_provider_machines() -> None:
    from src.tui.state import effective_machine

    big = {"gpu": "A100-80GB", "params_b": 35.0, "cache": "turbo4"}
    assert effective_machine("modal", big, 32000) == "A100-80GB"  # offered by Modal: kept
    colab = effective_machine("colab", big, 32000)
    assert colab in ("A100", "H100") and colab != "A100-80GB"  # Colab has no 80GB A100
    assert effective_machine("kaggle", {"gpu": "A10G", "params_b": 7.0}, 32000) == "T4"


def test_effective_machine_upgrades_when_preset_gpu_overflows() -> None:
    from src.tui.state import effective_machine

    nine_b = {"gpu": "T4", "params_b": 9.0, "cache": "turbo4"}
    assert effective_machine("modal", nine_b, 220000) != "T4"  # 9B @220k does not fit 16 GB
    assert effective_machine("modal", nine_b, 8000) == "T4"  # short context: preset kept
