from src.engines import ENGINES, LlamaCppEngine


class TestLlamaCppEngine:
    def test_name(self):
        assert LlamaCppEngine.name == "llamacpp"

    def test_image_uses_turboquant_registry(self, monkeypatch):
        called = {}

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

        monkeypatch.setattr("src.engines.modal.Image.from_registry", fake_from_registry)

        engine = LlamaCppEngine()
        engine.image()

        assert called["image"] == "vito974/llama-cpp-turboquant:server-cuda12"
        assert called["kwargs"] == {"add_python": "3.12"}
        assert "huggingface-hub" in called["packages"]
        assert "hf-xet" in called["packages"]
        assert called["env_kwargs"]["HF_XET_ENABLE"] == "1"
        assert called["env_kwargs"]["HF_XET_HIGH_PERFORMANCE"] == "1"

    def test_serve_cmd_local_model(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/path/to/model.gguf")
        assert "--model" in cmd
        assert "/path/to/model.gguf" in cmd
        assert "-hf" not in cmd

    def test_serve_cmd_home_relative_model(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("~/models/model.gguf")
        assert "--model" in cmd
        assert "-hf" not in cmd

    def test_serve_cmd_repo_id_uses_hf(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("org/model")
        assert "-hf" in cmd
        assert "org/model" in cmd

    def test_serve_cmd_hf_uri(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("hf://org/repo/file.gguf")
        assert "--model" in cmd
        assert "hf://org/repo/file.gguf" in cmd
        assert "-hf" not in cmd

    def test_serve_cmd_with_api_key(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf", api_key="sk-456")
        assert "--api-key" in cmd
        assert "sk-456" in cmd
        assert cmd[cmd.index("--api-key") + 1] == "sk-456"

    def test_serve_cmd_turboquant_defaults(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf")
        k_idx = cmd.index("--cache-type-k")
        v_idx = cmd.index("--cache-type-v")
        assert cmd[k_idx + 1] == "turbo4"
        assert cmd[v_idx + 1] == "turbo4"

    def test_serve_cmd_custom_ctk_ctv(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf", ctk="turbo3", ctv="turbo2")
        k_idx = cmd.index("--cache-type-k")
        v_idx = cmd.index("--cache-type-v")
        assert cmd[k_idx + 1] == "turbo3"
        assert cmd[v_idx + 1] == "turbo2"

    def test_serve_cmd_has_turboquant_flags(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf")
        assert "--cache-type-k" in cmd
        assert "--cache-type-v" in cmd
        assert "--flash-attn" in cmd
        assert "--no-mmap" in cmd
        assert "--mlock" in cmd
        assert "--cache-ram" in cmd

    def test_serve_cmd_uses_model_free_speculative_decoding(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf")

        assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"

    def test_serve_cmd_with_dflash_model(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd(
            "ggml-org/Qwen3.8-27B-GGUF:Q4_K_M",
            dflash_model="incoai/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M",
            spec_type="draft-dflash",
            spec_draft_n_max=7,
        )

        assert cmd[cmd.index("-hfd") + 1] == "incoai/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M"
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash"
        assert cmd[cmd.index("--spec-draft-n-max") + 1] == "7"
        assert cmd.index("-hfd") < cmd.index("--spec-type")

    def test_serve_cmd_reuses_cached_prompt_chunks(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf")

        assert "--cache-prompt" in cmd
        assert cmd[cmd.index("--cache-reuse") + 1] == "256"
        assert cmd[cmd.index("--cache-ram") + 1] == "1024"
        assert "--cache-idle-slots" in cmd
        assert "--kv-unified" in cmd

    def test_serve_cmd_ctx_size(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf", ctx_size=32768)
        ctx_idx = cmd.index("--ctx-size")
        assert cmd[ctx_idx + 1] == "32768"

    def test_serve_cmd_ngl_flag(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/model.gguf")
        ngl_idx = cmd.index("--n-gpu-layers")
        assert cmd[ngl_idx + 1] == "999"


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

    def test_run_argv_without_cache_flags(self):
        from src.tui.state import build_run_argv

        argv = build_run_argv("modal", "org/m", with_cache=False)
        assert "--cache-type-k" not in argv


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
