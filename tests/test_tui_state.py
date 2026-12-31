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

    def test_save_global_settings_provider_and_hf_token(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        state.save_global_settings("colab", hf_token="hf_abc123")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert data["provider"] == "colab"
        assert data["hf_token"] == "hf_abc123"
        assert state.get_hf_token() == "hf_abc123"
        state.save_global_settings("modal", hf_token="")
        assert state.get_hf_token() == ""
        assert "hf_token" not in json.loads(cfg_path.read_text(encoding="utf-8"))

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
            dflash_file="d.gguf",
            image="me/custom:latest",
            api_key="secret",
            hf_token="hf_tok",
        )
        assert argv[:5] == ["modserve", "run", "--provider", "colab", "--gguf-model"]
        assert "Qwen/Qwen3.5-4B-GGUF:model.gguf" in argv
        assert "--api-key" in argv
        assert "--hf-token" in argv
        assert "--yes" in argv
        assert "--image" not in argv and "--dflash-model" in argv
        modal = state.build_run_argv("modal", "o/m-GGUF", dflash_file="d.gguf", image="me/custom:latest")
        assert "--image" in modal and "me/custom:latest" in modal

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
        assert safe[safe.index("--api-key") + 1] == "***"
        assert safe[safe.index("--hf-token") + 1] == "***"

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

    def test_fetch_trending_filters_likes_and_downloads_and_scans_deeper(self, monkeypatch):
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        seen_calls: list[dict] = []

        class FakeModel:
            def __init__(self, mid: str, likes=None, downloads=None):
                self.id = mid
                self.last_modified = now
                self.likes = likes
                self.downloads = downloads

        class FakeApi:
            def __init__(self, token=None):
                del token

            def list_models(self, **kwargs):
                seen_calls.append(kwargs)
                return iter([
                    FakeModel("org/low-4B-GGUF", likes=5, downloads=500),
                    FakeModel("org/no-dl-4B-GGUF", likes=200, downloads=900),
                    FakeModel("org/no-meta-4B-GGUF", likes=None, downloads=None),
                    FakeModel("org/good-8B-GGUF", likes=120, downloads=12_000),
                    FakeModel("org/hit-14B-GGUF", likes=50, downloads=1_500),
                ])

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        presets = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=5, min_likes=50, min_downloads=1000)
        assert [p["model_id"] for p in presets] == ["org/good-8B-GGUF", "org/hit-14B-GGUF"]
        assert presets[0]["likes"] == 120 and presets[0]["downloads"] == 12_000
        assert "likes" in seen_calls[0]["expand"] and "downloads" in seen_calls[0]["expand"]
        assert seen_calls[0]["limit"] >= 600

        assert state.fmt_count(0, "any") == "any"
        assert state.fmt_count(1_000) == "1k"
        assert state.fmt_count(1_500) == "1.5k"
        assert state.fmt_count(100_000) == "100k"
        assert state.parse_count_arg("any") == 0
        assert state.parse_count_arg("10k") == 10_000
        assert state.parse_count_arg("1.5m") == 1_500_000
        assert state.parse_count_arg("-1") is None
        assert state.step_filter_value(25, state.LIKES_STEPS, 1) == 50
        assert state.step_filter_value(25, state.LIKES_STEPS, -1) == 10


def test_last_launch_strips_secrets_and_falls_back(monkeypatch, tmp_path) -> None:
    import json

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    assert state.get_last_launch() is None

    state.save_last_launch(
        "modal",
        {
            "model_id": "org/model-8B-GGUF",
            "gguf_filename": "m-Q4_K_M.gguf",
            "gpu": "A10G",
            "timeout": "24h",
            "cache": "auto",
            "kv_profile": "balanced",
            "ctx_size": 65536,
            "image": "ghcr.io/ggml-org/llama.cpp:server-cuda",
            "params_b": 8.0,
            "api_key": "must-not-persist",
            "hf_token": "hf_must_not_persist",
            "force": True,
        },
    )
    raw = json.loads((tmp_path / "config.json").read_text())["last_launch"]
    assert "api_key" not in raw and "hf_token" not in raw and "force" not in raw

    saved = state.get_last_launch()
    assert saved is not None
    # saved provider disconnected -> falls back to connected provider + valid machine + clamped timeout
    statuses = [
        state.ProviderStatus("modal", "Modal", True, False, "", ""),
        state.ProviderStatus("kaggle", "Kaggle", True, True, "", ""),
    ]
    provider, preset, notes = state.resolve_last_launch(saved, "modal", statuses)
    assert provider == "kaggle"
    assert preset["gpu"] in state.PROVIDERS["kaggle"].info.gpu_tiers
    assert preset["timeout"] == "12h"
    assert any("modal is not connected" in n for n in notes)

    # unknown machine on a connected provider -> falls back via effective_machine + warns
    statuses_ok = [state.ProviderStatus("modal", "Modal", True, True, "", "")]
    provider, preset, notes = state.resolve_last_launch({**saved, "gpu": "NO_SUCH_GPU"}, "modal", statuses_ok)
    assert provider == "modal"
    assert preset["gpu"] in state.PROVIDERS["modal"].info.gpu_tiers
    assert any("NO_SUCH_GPU" in n for n in notes)


def test_fetch_trending_scans_past_old_cap_sorts_server_side_and_exhausts(monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone

    import huggingface_hub

    now = datetime.now(timezone.utc)
    old = now - timedelta(days=120)
    calls: list[dict] = []

    class FakeModel:
        def __init__(self, mid: str, last_modified, likes: int, downloads: int, dflash: bool = False):
            self.id = mid
            self.last_modified = last_modified
            self.likes = likes
            self.downloads = downloads
            self.siblings = [type("S", (), {"rfilename": "m-Q4_K_M.gguf"})()]
            if dflash:
                self.siblings.append(type("S", (), {"rfilename": "dflash-Q4_0.gguf"})())

    # 1,500 filtered-out models (> old scan cap of 600/1200) followed by 60 matching ones
    stream = [FakeModel(f"org/skip-{i}-8B-GGUF", now, likes=1, downloads=10) for i in range(1500)]
    stream += [FakeModel(f"org/hit-{i}-8B-GGUF", now, likes=600, downloads=200_000, dflash=(i % 2 == 0)) for i in range(60)]

    class FakeApi:
        def __init__(self, token=None):
            del token

        def list_models(self, **kwargs):
            calls.append(kwargs)
            return iter(stream[: kwargs["limit"]])

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    page1 = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=30, max_age_days=60, min_likes=500, min_downloads=100_000)
    assert len(page1) == 30 and page1.has_more is True
    page2 = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=60, max_age_days=60, min_likes=500, min_downloads=100_000)
    assert len(page2) == 60 and page2.has_more is True
    page3 = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=65, max_age_days=60, min_likes=500, min_downloads=100_000)
    assert len(page3) == 60 and page3.has_more is False
    df_page = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=30, max_age_days=60, min_likes=500, min_downloads=100_000, dflash_only=True)
    assert len(df_page) == 30 and df_page.has_more is True

    # Server-side likes sort skips older repos to fill page, then exits early once likes < min_likes
    consumed = {"n": 0}
    likes_stream = [
        *[FakeModel(f"org/old-{i}-8B-GGUF", old, likes=5000 - i, downloads=50_000) for i in range(80)],
        *[FakeModel(f"org/new-{i}-8B-GGUF", now, likes=1000 - i, downloads=50_000) for i in range(5)],
        FakeModel("org/cutoff-8B-GGUF", now, likes=400, downloads=50_000),
        FakeModel("org/never-reached-8B-GGUF", now, likes=100, downloads=50_000),
    ]

    class LikesApi:
        def __init__(self, token=None):
            del token

        def list_models(self, **kwargs):
            calls.append(kwargs)
            for m in likes_stream:
                consumed["n"] += 1
                yield m

    monkeypatch.setattr(huggingface_hub, "HfApi", LikesApi)
    likes_page = state.fetch_trending_gguf_presets(
        max_params_b=60.0, limit=10, max_age_days=60, min_likes=500, sort=state.server_sort_for_order("likes"),
    )
    assert calls[-1]["sort"] == "likes"
    assert [p["model_id"] for p in likes_page] == [f"org/new-{i}-8B-GGUF" for i in range(5)]
    assert likes_page.has_more is False
    assert consumed["n"] == 86  # stopped right at org/cutoff without reading org/never-reached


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
                # Shift+Tab no longer flips the provider: it moves between the GPU / KV / CTX / PROVIDER controls
                await pilot.press("shift+tab")
                await pilot.pause()
                assert app._field == 1 and app.active_provider != initial
                await pilot.press("shift+tab", "shift+tab")  # -> PROVIDER
                await pilot.pause()
                assert app._field == 3
                await pilot.press("left")  # ◀ on the PROVIDER control switches the provider back
                await pilot.pause()
                assert app.active_provider == initial
                await pilot.press("s")
                await pilot.pause()
                assert isinstance(app.screen, SettingsScreen)
                await pilot.press("escape")
                await pilot.pause()
                app._trending = [{"model_id": "o/m-GGUF", "params_b": 4.0, "gpu": "T4", "timeout": "4h", "cache": "auto"}]
                app._render_view()  # the model editor needs a highlighted model (it no longer opens on a placeholder)
                await pilot.pause()
                await pilot.press("m")
                await pilot.pause()
                assert isinstance(app.screen, PickerScreen)
                await pilot.press("escape")
                await pilot.pause()

        asyncio.run(_run())


def test_colab_balance_parsing_and_fetch(monkeypatch) -> None:
    from src.tui.state import fetch_provider_balance, parse_colab_balance

    out = "[colab] x\n\nCurrent balance: 391.78 compute units\nUsage rate: 0.00/hr"
    assert parse_colab_balance(out) == "391.78 CU"
    assert parse_colab_balance("nothing") == ""
    monkeypatch.setattr("src.preflight.colab_balance", lambda: 12.34)
    assert fetch_provider_balance("colab") == {"balance": "12.34 CU"}
    monkeypatch.setattr("src.preflight.colab_balance", lambda: None)
    assert fetch_provider_balance("colab") == {}


def test_save_global_settings_image_ctx_and_extra_args(tmp_path, monkeypatch) -> None:
    from src.engines import LlamaCppEngine
    from src.providers import DEFAULT_DOCKER_IMAGE, get_default_ctx_size, get_docker_image, get_extra_args, parse_ctx_size
    from src.tui.state import save_global_settings

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    assert get_docker_image() == DEFAULT_DOCKER_IMAGE
    assert get_default_ctx_size() == "220000" and get_extra_args() == ""
    save_global_settings("modal", docker_image="me/llama:custom", ctx_size="128k", extra_args="--jinja --rope-scaling yarn")
    assert get_docker_image() == "me/llama:custom"
    assert parse_ctx_size(get_default_ctx_size()) == 131072
    assert get_extra_args() == "--jinja --rope-scaling yarn"
    assert LlamaCppEngine().serve_cmd("m/x", extra_args=get_extra_args())[-3:] == ["--jinja", "--rope-scaling", "yarn"]
    save_global_settings("modal", docker_image=DEFAULT_DOCKER_IMAGE, ctx_size="220k", extra_args="")
    assert get_docker_image() == DEFAULT_DOCKER_IMAGE and get_extra_args() == ""


def test_docker_image_preset_resolution() -> None:
    from src.providers import (
        AUTO_DOCKER_IMAGE, DEFAULT_DOCKER_IMAGE, IMAGE_PRESETS, TURBO_CUDA_IMAGE,
        TURBO_CUDA_NEWER_IMAGE, UPSTREAM_CUDA_IMAGE, resolve_docker_image, select_image_preset,
    )

    assert DEFAULT_DOCKER_IMAGE == UPSTREAM_CUDA_IMAGE
    assert (
        resolve_docker_image("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", AUTO_DOCKER_IMAGE)
        == "mhald/ternary-bonsai-27b-gguf-llamacpp-cuda"
    )
    assert (
        resolve_docker_image("someone/model-IQ2_KT.gguf", AUTO_DOCKER_IMAGE)
        == "ghcr.io/ikawrakow/ik-llama-cpp:cu12-server"
    )
    assert resolve_docker_image("unsloth/Qwen3-30B-GGUF", AUTO_DOCKER_IMAGE) == DEFAULT_DOCKER_IMAGE
    assert resolve_docker_image("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "me/custom:latest") == "me/custom:latest"
    # format match via the gguf filename, not just the repo name
    assert select_image_preset("acme/model-GGUF", "model-IQ3_KT.gguf").image.startswith("ghcr.io/ikawrakow")
    assert select_image_preset("acme/plain-GGUF", "plain-Q4_K_M.gguf").image == UPSTREAM_CUDA_IMAGE
    # unknown engine -> no preset -> default image
    assert select_image_preset("x", "", engine="vllm") is None
    assert resolve_docker_image("x", "auto", "", "vllm") == DEFAULT_DOCKER_IMAGE
    for image in (TURBO_CUDA_IMAGE, TURBO_CUDA_NEWER_IMAGE):  # both TurboQuant builds stay selectable
        assert any(p.image == image and p.arch_source for p in IMAGE_PRESETS)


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


def test_kv_cache_types_follow_image() -> None:
    from src.providers import TURBO_CUDA_IMAGE, TURBO_CUDA_NEWER_IMAGE, UPSTREAM_CUDA_IMAGE, coerce_cache_type, kv_cache_types_for_image

    assert "turbo4" in kv_cache_types_for_image(TURBO_CUDA_IMAGE)
    for image in (TURBO_CUDA_IMAGE, TURBO_CUDA_NEWER_IMAGE):
        assert "turbo3" in kv_cache_types_for_image(image)
    assert "turbo4" not in kv_cache_types_for_image(UPSTREAM_CUDA_IMAGE)
    assert coerce_cache_type("turbo4", UPSTREAM_CUDA_IMAGE) == "q8_0"
    assert coerce_cache_type("q4_0", UPSTREAM_CUDA_IMAGE) == "q4_0"
    assert coerce_cache_type("turbo3", "me/custom:latest") == "q8_0"


def test_drop_flags_removes_flag_and_value() -> None:
    from src.engines import _drop_flags

    cmd = ["bin", "--kv-unified", "--cache-reuse", "256", "--mlock", "--port", "1"]
    assert _drop_flags(cmd, ("--kv-unified", "--cache-reuse")) == ["bin", "--mlock", "--port", "1"]
    # trailing flag without a value and missing flags must not crash or drop neighbors
    assert _drop_flags(["bin", "--port", "1", "--cache-reuse"], ("--cache-reuse", "--absent")) == ["bin", "--port", "1"]


def test_machine_choices_and_fit_life() -> None:
    from src.tui.state import fit_life, machine_choices

    assert machine_choices("kaggle") == ["T4"]
    assert machine_choices("modal")[0] == "T4" and "CPU" not in machine_choices("modal")
    load, bar = fit_life("modal", "A100", 35.0, 32000, "turbo4")  # ~21 GB weights+kv on 40 GB
    assert load is not None and load < 1.0 and ("3fa36a" in bar or "d4a72c" in bar)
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
    # 27B-class need sitting between 90% and 100% of an L4's usable VRAM
    label, text = cost_benefit("modal", "L4", 27.0, 32768, "q8_0", need_gb=19.0)
    assert label == "tight" and "tight" in text


def test_machine_label_tells_variants_apart() -> None:
    from src.tui.state import machine_label

    assert machine_label("modal", "A100") == "A100 40G"
    assert machine_label("modal", "A100-80GB") == "A100 80G"
    assert machine_label("modal", "Unknown") == "Unknown"


def test_effective_machine_respects_provider_and_vram() -> None:
    from src.tui.state import effective_machine

    big = {"gpu": "A100-80GB", "params_b": 35.0, "cache": "turbo4"}
    assert effective_machine("modal", big, 32000) == "A100-80GB"  # offered by Modal: kept
    colab = effective_machine("colab", big, 32000)
    assert colab in ("A100", "H100") and colab != "A100-80GB"  # Colab has no 80GB A100
    assert effective_machine("kaggle", {"gpu": "A10G", "params_b": 7.0}, 32000) == "T4"
    nine_b = {"gpu": "T4", "params_b": 9.0, "cache": "f16"}  # uncompressed KV cache overflows a T4
    assert effective_machine("modal", nine_b, 220000) != "T4"  # 9B @220k does not fit 16 GB
    assert effective_machine("modal", nine_b, 8000) == "T4"  # short context: preset kept


def test_effective_machine_respects_max_price_availability_and_cheapest_order(monkeypatch, tmp_path) -> None:
    from src.providers import PROVIDERS
    from src.tui.state import effective_machine, machine_choices, machine_options

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    provider = PROVIDERS["runpod"]
    saved = {k: dict(v) for k, v in provider.info.gpu_tiers.items()}
    try:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update({
            # Over RunPod's $0.80/h <=24GB ceiling, even though it is the cheapest fitting card.
            "RTX 4090": {"vram": 24, "rank": 4, "cost_per_hour": 0.90, "available": True},
            "RTX 5090": {"vram": 32, "rank": 5, "cost_per_hour": 0.50, "available": True},
            "A100-80GB": {"vram": 80, "rank": 5, "cost_per_hour": 2.50, "available": True},
            "H100": {"vram": 80, "rank": 6, "cost_per_hour": 3.50, "available": False},
        })
        preset = {"gpu": "RTX 4090", "params_b": 7.0, "cache": "q8_0"}
        need = lambda gpu: 20.0  # noqa: E731
        # 4090 is over the ceiling, H100 unavailable; 5090 is cheapest available under the ceiling.
        assert effective_machine("runpod", preset, 32000, need_fn=need) == "RTX 5090"
        assert machine_choices("runpod") == ["RTX 5090", "A100-80GB", "H100"]
        assert [o.name for o in machine_options("runpod", 7.0, 32000, "q8_0", need_gb=20.0)] == ["RTX 5090", "A100-80GB"]
        assert next(o for o in machine_options("runpod", 7.0, 32000, "q8_0", need_gb=20.0) if o.name == "RTX 5090").recommended
    finally:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update(saved)


def test_provider_snapshot_refresh_and_balance_never_mutate_live_catalog_off_thread(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.providers import PROVIDERS, apply_provider_snapshot, refresh_catalog_snapshot
    from src.tui.state import fetch_provider_balance

    class Fake:
        info = SimpleNamespace(gpu_tiers={"Old": {"vram": 16, "rank": 1, "cost_per_hour": 1.0}})
        _catalog_loaded_at = 0.0

        def refresh_catalog(self):
            self.info.gpu_tiers.clear()
            self.info.gpu_tiers.update({"New": {"vram": 24, "rank": 2, "cost_per_hour": 0.5}})
            self._catalog_loaded_at = 12.0

        def balance(self):
            self.refresh_catalog()
            return {"balance": "$1.00"}

    fake = Fake()
    live_before = fake.info.gpu_tiers
    clone = refresh_catalog_snapshot(fake)
    assert set(fake.info.gpu_tiers) == {"Old"} and fake._catalog_loaded_at == 0.0  # live untouched during refresh
    assert clone is not None and set(clone.info.gpu_tiers) == {"New"}
    apply_provider_snapshot(fake, clone)
    assert set(fake.info.gpu_tiers) == {"New"} and fake.info.gpu_tiers is not live_before and fake._catalog_loaded_at == 12.0

    monkeypatch.setitem(PROVIDERS, "runpod", fake)
    fake.info.gpu_tiers = {"Old": {"vram": 16, "rank": 1, "cost_per_hour": 1.0}}
    assert fetch_provider_balance("runpod") == {"balance": "$1.00"}
    assert set(fake.info.gpu_tiers) == {"Old"}  # balance's internal refresh stays on its copy


def test_agent_dialog_options_and_last_agent_persistence(tmp_path, monkeypatch) -> None:
    import stat

    from src.agents import AGENT_PRESETS
    from src.tui.state import API_ONLY_AGENT, build_agent_dialog_options, get_last_agent, record_last_agent

    state_file = tmp_path / "agent_state.json"
    monkeypatch.setenv("MODSERVE_AGENT_STATE_PATH", str(state_file))
    first_name = next(iter(AGENT_PRESETS))
    first_bin = AGENT_PRESETS[first_name].binary

    options, idx = build_agent_dialog_options(which=lambda name: f"/usr/bin/{name}" if name == first_bin else None, project_dir=tmp_path)
    assert options == [(first_name, first_name), ("só API", API_ONLY_AGENT)]
    assert idx == 0

    record_last_agent(tmp_path, API_ONLY_AGENT)
    assert state_file.is_file()
    assert stat.S_IMODE(state_file.stat().st_mode) == 0o600
    assert get_last_agent(tmp_path) == API_ONLY_AGENT
    options, idx = build_agent_dialog_options(which=lambda _name: None, project_dir=tmp_path)
    assert options == [("só API", API_ONLY_AGENT)]
    assert idx == 0


def test_launch_agent_dialog_escape_returns_none() -> None:
    import asyncio

    import pytest

    pytest.importorskip("textual")
    from textual.app import App
    from src.tui.app import LaunchAgentDialog

    results: list[str | None] = []

    class DummyApp(App[None]):
        def on_mount(self) -> None:
            self.push_screen(LaunchAgentDialog(which=lambda _name: None), results.append)

    async def _run() -> None:
        app = DummyApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(_run())
    assert results == [None]


def test_state_all_exports_helpers() -> None:
    from src.tui import state

    for name in (
        "parse_colab_balance",
        "fetch_provider_balance",
        "API_ONLY_AGENT",
        "record_last_agent",
        "get_last_agent",
        "build_agent_dialog_options",
    ):
        assert name in state.__all__


def test_timeout_helpers_respect_provider_cap() -> None:
    assert state.clamp_timeout("24h", "modal") == "24h"
    assert state.clamp_timeout("24h", "kaggle") == "12h"
    assert state.clamp_timeout("8h", "kaggle") == "8h"
    assert state.clamp_timeout("invalid", "modal") == state.DEFAULT_PRESET_TIMEOUT
    assert state.step_timeout("4h", 1, "modal") == "8h"
    assert state.step_timeout("24h", 1, "modal") == "24h"
    assert state.step_timeout("12h", 1, "kaggle") == "12h"
    assert state.step_timeout("30m", -1) == "30m"


def test_update_preset_hints_persists_and_ignores_zero(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    state.save_preset({"model_id": "o/m-4B-GGUF", "gpu": "T4", "timeout": "4h", "cache": "auto", "params_b": 4.0})
    assert state.update_preset_hints("o/m-4B-GGUF", {"quants": ["BF16"], "arch": "dory2", "params_b": 4.1})
    saved = next(p for p in state.get_presets() if p["model_id"] == "o/m-4B-GGUF")
    assert saved["quants"] == ["BF16"] and saved["arch"] == "dory2" and saved["params_b"] == 4.1 and saved["gpu"] == "T4"
    assert not state.update_preset_hints("o/m-4B-GGUF", {"quants": ["BF16"]})  # nothing new: no rewrite
    state.save_preset({"model_id": "o/m-30B-GGUF", "params_b": 30.0, "gpu": "A100"})
    state.update_preset_hints("o/m-30B-GGUF", {"params_b": 0.0, "arch": "x"})
    saved = next(p for p in state.get_presets() if p["model_id"] == "o/m-30B-GGUF")
    assert saved["params_b"] == 30.0 and saved["arch"] == "x"


def test_repo_hints_filters_bogus_params_and_detects_dflash() -> None:
    from types import SimpleNamespace

    bogus = SimpleNamespace(gguf={"architecture": "x", "total": 5_000, "context_length": 4096}, siblings=[])
    assert "params_b" not in state.repo_hints(bogus)

    def listing(names):
        return SimpleNamespace(gguf=None, siblings=[SimpleNamespace(rfilename=n) for n in names])

    assert state.repo_hints(listing(["m-Q4_K_M.gguf", "MTP/dflash-m-Q4_0.gguf"]))["dflash"] is True
    assert state.repo_hints(listing(["m-Q4_K_M.gguf"]))["dflash"] is False
    assert state.repo_hints(listing(["dflash-m-Q4_0.gguf", "dflash-m-Q8_0.gguf"]))["dflash"] is False


def test_state_reuses_core_defaults_and_parse_duration(monkeypatch) -> None:
    import src.cli as cli

    assert state.DEFAULT_PRESET_MODEL is cli.DEFAULT_MODEL_ID
    assert state.DEFAULT_PRESET_GPU is cli.DEFAULT_GPU
    assert state.DEFAULT_PRESET_TIMEOUT is cli.DEFAULT_TIMEOUT
    assert state.DEFAULT_PRESET_CACHE is cli.AUTO_CACHE_TYPE
    assert state.parse_duration is cli.parse_duration
    called: list[str] = []
    monkeypatch.setattr(state, "parse_duration", lambda raw: called.append(raw) or 7200)
    assert "$1.18 max" in state.estimate_preset_cost("modal", "T4", "2h")
    assert called == ["2h"]


def test_default_ctx_size_handles_invalid_config(monkeypatch, tmp_path) -> None:
    from src.providers import DEFAULT_CTX_LABEL, parse_ctx_size

    cfg_path = tmp_path / "config.json"
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
    cfg_path.write_text(json.dumps({"ctx_size": "not-a-number"}), encoding="utf-8")
    expected = parse_ctx_size(DEFAULT_CTX_LABEL)
    assert state.default_ctx_size() == expected
    assert state.effective_ctx({"model_id": "o/m"}) == expected
    cfg_path.write_text(json.dumps({"ctx_size": "0"}), encoding="utf-8")
    assert state.default_ctx_size() == expected


def test_trending_keeps_matches_when_a_later_hub_page_fails(monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from src.tui import state

    def listing(self, **kwargs):
        yield SimpleNamespace(id="org/Model-7B-GGUF")
        raise TimeoutError("page 2")

    monkeypatch.setattr(huggingface_hub.HfApi, "list_models", listing)
    page = state.fetch_trending_gguf_presets(max_params_b=60.0, limit=5, max_age_days=0)
    assert [p["model_id"] for p in page] == ["org/Model-7B-GGUF"] and page.has_more is False
