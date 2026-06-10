from src.engines import ENGINES, LlamaCppEngine, VllmEngine


class TestVllmEngine:
    def test_name(self):
        assert VllmEngine.name == "vllm"

    def test_shutdown_pattern(self):
        assert VllmEngine.shutdown_pattern == "vllm.entrypoints"

    def test_serve_cmd_default(self):
        engine = VllmEngine()
        cmd = engine.serve_cmd("test/model")
        assert cmd[:3] == ["vllm", "serve", "test/model"]
        assert "--api-key" not in cmd

    def test_serve_cmd_with_api_key(self):
        engine = VllmEngine()
        cmd = engine.serve_cmd("test/model", api_key="sk-123")
        assert "--api-key" in cmd
        assert "sk-123" in cmd
        assert cmd[cmd.index("--api-key") + 1] == "sk-123"


class TestLlamaCppEngine:
    def test_name(self):
        assert LlamaCppEngine.name == "llamacpp"

    def test_shutdown_pattern(self):
        assert LlamaCppEngine.shutdown_pattern == "llama-server"

    def test_serve_cmd_hf_model(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("org/model")
        assert "-hf" in cmd
        assert "-m" not in cmd
        assert "org/model" in cmd

    def test_serve_cmd_local_model_abs(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/path/to/model.gguf")
        assert "-m" in cmd
        assert "/path/to/model.gguf" in cmd

    def test_serve_cmd_local_model_relative(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("./model.gguf")
        assert "-m" in cmd

    def test_serve_cmd_local_model_home(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("~/model.gguf")
        assert "-m" in cmd

    def test_serve_cmd_with_api_key(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("test/model", api_key="sk-456")
        assert "--api-key" in cmd
        assert "sk-456" in cmd
        assert cmd[cmd.index("--api-key") + 1] == "sk-456"

    def test_serve_cmd_hf_model_with_filename(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("org/model", filename="subdir/file.gguf")
        assert "-hf" in cmd
        assert "--hf-filename" in cmd
        assert cmd[cmd.index("--hf-filename") + 1] == "subdir/file.gguf"

    def test_serve_cmd_hf_model_no_filename(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("org/model")
        assert "--hf-filename" not in cmd

    def test_serve_cmd_local_model_ignores_filename(self):
        engine = LlamaCppEngine()
        cmd = engine.serve_cmd("/local/model.gguf", filename="subdir/file.gguf")
        assert "-m" in cmd
        assert "--hf-filename" not in cmd


class TestEnginesDict:
    def test_engines_dict(self):
        assert "vllm" in ENGINES
        assert "llamacpp" in ENGINES
        assert isinstance(ENGINES["vllm"], VllmEngine)
        assert isinstance(ENGINES["llamacpp"], LlamaCppEngine)
