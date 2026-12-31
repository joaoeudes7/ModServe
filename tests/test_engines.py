import pytest

from src.engines import ENGINES, LlamaCppEngine


def _fake_modal_image(monkeypatch):
    import sys
    import types

    called: dict[str, object] = {}

    class FakeImage:
        def add_local_dir(self, *args, **kwargs):
            return self

        def entrypoint(self, *args, **kwargs):
            return self

        def env(self, *args, **kwargs):
            called["env_kwargs"] = args[0] if args else kwargs
            return self

        def run_commands(self, *args, **kwargs):
            return self

        def apt_install(self, *args, **kwargs):
            return self

        def pip_install(self, *packages):
            called["packages"] = packages
            return self

    def fake_from_registry(image, **kwargs):
        called["image"] = image
        called["kwargs"] = kwargs
        return FakeImage()

    fake_modal = types.SimpleNamespace(Image=types.SimpleNamespace(from_registry=fake_from_registry))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    return called


class TestLlamaCppEngine:
    def test_name(self):
        assert LlamaCppEngine.name == "llamacpp"

    def test_image_uses_turboquant_registry_and_sift_ref_env(self, monkeypatch, turbo_default):
        called = _fake_modal_image(monkeypatch)
        monkeypatch.delenv("MODSERVE_CONTEXT_SIFT_REF", raising=False)
        LlamaCppEngine().image()

        assert called["image"] == "vito974/llama-cpp-turboquant:server-cuda12"
        assert called["kwargs"] == {"add_python": "3.12"}
        assert "huggingface-hub" in called["packages"]
        assert "hf-xet" in called["packages"]
        assert called["env_kwargs"]["HF_XET_ENABLE"] == "1"
        assert called["env_kwargs"]["HF_XET_HIGH_PERFORMANCE"] == "1"
        sift_unpinned = next(p for p in called["packages"] if p.startswith("context-sift"))
        assert sift_unpinned == "context-sift @ git+https://github.com/joaoeudes7/compact_llm_summary.git"

        monkeypatch.setenv("MODSERVE_CONTEXT_SIFT_REF", " v1.2.3 ")
        LlamaCppEngine().image()
        sift_pinned = next(p for p in called["packages"] if p.startswith("context-sift"))
        assert sift_pinned == "context-sift @ git+https://github.com/joaoeudes7/compact_llm_summary.git@v1.2.3"

    @pytest.mark.parametrize(
        ("model", "flag", "absent"),
        [
            ("/path/to/model.gguf", "--model", "-hf"),
            ("~/models/model.gguf", "--model", "-hf"),
            ("org/model", "-hf", "--model"),
            ("hf://org/repo/file.gguf", "--model", "-hf"),
        ],
    )
    def test_serve_cmd_model_formats(self, model, flag, absent):
        cmd = LlamaCppEngine().serve_cmd(model)
        assert flag in cmd
        assert model in cmd
        assert absent not in cmd

    def test_serve_cmd_defaults(self):
        cmd = LlamaCppEngine().serve_cmd("/model.gguf")
        assert cmd[cmd.index("--cache-type-k") + 1] == "turbo4"
        assert cmd[cmd.index("--cache-type-v") + 1] == "turbo4"
        assert "--flash-attn" in cmd
        assert "--no-mmap" not in cmd  # removed from mainline llama.cpp (--load-mode)
        assert "--mlock" not in cmd
        assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
        assert "--cache-prompt" in cmd
        assert cmd[cmd.index("--cache-reuse") + 1] == "256"
        assert cmd[cmd.index("--cache-ram") + 1] == "4096"
        assert "--cache-idle-slots" in cmd
        assert "--kv-unified" in cmd
        assert cmd[cmd.index("--n-gpu-layers") + 1] == "999"

    def test_serve_cmd_overrides(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf", api_key="sk-456", ctk="turbo3", ctv="turbo2", ctx_size=32768)
        assert cmd[cmd.index("--api-key") + 1] == "sk-456"
        assert cmd[cmd.index("--cache-type-k") + 1] == "turbo3"
        assert cmd[cmd.index("--cache-type-v") + 1] == "turbo2"
        assert cmd[cmd.index("--ctx-size") + 1] == "32768"

    def test_serve_cmd_with_dflash_model(self):
        cmd = LlamaCppEngine().serve_cmd(
            "ggml-org/Qwen3.8-27B-GGUF:Q4_K_M",
            dflash_model="incoai/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M",
            spec_type="draft-dflash",
            spec_draft_n_max=7,
        )

        assert cmd[cmd.index("-hfd") + 1] == "incoai/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M"
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash"
        assert cmd[cmd.index("--spec-draft-n-max") + 1] == "7"
        assert cmd.index("-hfd") < cmd.index("--spec-type")


class TestEnginesDict:
    def test_engines_dict(self):
        assert "llamacpp" in ENGINES
        assert isinstance(ENGINES["llamacpp"], LlamaCppEngine)
        assert set(ENGINES) == {"llamacpp", "custom"}


class TestEngineAgnostic:
    def test_custom_engine_cmd_template(self):
        from src.engines import CustomEngine

        eng = CustomEngine("vllm serve {model} --port {port} --max-model-len {ctx_size}", "/v1/models")
        assert eng.serve_cmd("org/m", port=9090, ctx_size=4096) == [
            "vllm", "serve", "org/m", "--port", "9090", "--max-model-len", "4096",
        ]
        assert eng.health_path == "/v1/models"
        assert not eng.kv_cache_types and not eng.supports_kv_slots

    def test_custom_engine_requires_cmd(self):
        import pytest

        from src.engines import CustomEngine

        with pytest.raises(RuntimeError):
            CustomEngine("").serve_cmd("m")

    def test_get_engine_falls_back_to_llamacpp(self):
        from src.engines import get_engine

        assert get_engine("nope").name == "llamacpp"

    def test_llamacpp_parse_metrics(self):
        from src.engines import LlamaCppEngine

        out = LlamaCppEngine().parse_metrics("GPU KV cache usage: 12.5%, Avg prompt throughput: 33.1 tok/s")
        assert out == {"gpu_cache": "12.5", "throughput": "33.1"}

    def test_run_argv_without_cache_flags_and_with_session(self):
        from src.tui.state import build_run_argv

        argv = build_run_argv("modal", "org/m", with_cache=False)
        assert "--cache-type-k" not in argv
        sess_argv = build_run_argv("colab", "org/m", session="ui-run-2")
        assert "--session" in sess_argv and sess_argv[sess_argv.index("--session") + 1] == "ui-run-2"


def test_custom_engine_template_with_braces_and_spaces():
    from src.engines import CustomEngine

    eng = CustomEngine("srv {model} --opt '{\"a\": 1}' --key {api_key}")
    argv = eng.serve_cmd("org/m", api_key="sk with space")
    assert argv == ["srv", "org/m", "--opt", '{"a": 1}', "--key", "sk with space"]


def test_custom_engine_keeps_default_looking_image(tmp_path, monkeypatch):
    from src.providers import DEFAULT_DOCKER_IMAGE, get_docker_image
    from src.tui.state import save_global_settings

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "c.json"))
    save_global_settings("modal", docker_image=DEFAULT_DOCKER_IMAGE, engine="custom", engine_cmd="x {model}")
    assert get_docker_image() == DEFAULT_DOCKER_IMAGE
    from src.providers import load_config
    assert load_config()["docker_image"] == DEFAULT_DOCKER_IMAGE


def test_import_engines_does_not_require_modal(monkeypatch):
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "modal", None)
    import src.engines as engines_mod

    reloaded = importlib.reload(engines_mod)
    assert reloaded.DEFAULT_ENGINE == "llamacpp"


def test_local_draft_path_reuses_download_gguf(monkeypatch):
    import src.engines as engines
    import src.gguf_files as gguf_files

    calls = []

    def fake_download_gguf(repo, filename, token=None):
        calls.append((repo, filename, token))
        return "/cache/draft-00001-of-00002.gguf"

    monkeypatch.setenv("HF_TOKEN", "tok-123")
    monkeypatch.setattr(gguf_files, "download_gguf", fake_download_gguf)

    assert engines._local_draft_path("org/repo:draft-00001-of-00002.gguf") == "/cache/draft-00001-of-00002.gguf"
    assert calls == [("org/repo", "draft-00001-of-00002.gguf", "tok-123")]
