import modal


class VllmEngine:
    name = "vllm"
    shutdown_pattern = "vllm.entrypoints"

    def image(self) -> modal.Image:
        return modal.Image.from_registry("vllm/vllm-openai:latest")

    def serve_cmd(self, model: str, api_key: str = "") -> list[str]:
        cmd = [
            "vllm", "serve", model,
            "--host", "0.0.0.0",
            "--port", "8000",
            "--trust-remote-code",
            "--dtype", "bfloat16",
            "--gpu-memory-utilization", "0.90",
            "--max-model-len", "auto",
            "--enable-prefix-caching",
            "--max-num-seqs", "256",
            "--block-size", "16",
        ]
        if api_key:
            cmd += ["--api-key", api_key]
        return cmd


class LlamaCppEngine:
    name = "llamacpp"
    shutdown_pattern = "llama-server"

    def image(self) -> modal.Image:
        return modal.Image.from_registry(
            "ghcr.io/ggml-org/llama.cpp:server-cuda",
            add_python="3.12",
        )

    def serve_cmd(self, model: str, api_key: str = "") -> list[str]:
        if model.startswith("/") or model.startswith(".") or ":" in model:
            model_flag = "-m"
        else:
            model_flag = "-hf"
        cmd = [
            "/app/llama-server",
            model_flag, model,
            "--host", "0.0.0.0",
            "--port", "8000",
            "-ngl", "999",
            "-fa", "on",
            "-c", "0",
            "--jinja",
            "--cont-batching",
            "-b", "2048",
            "-ub", "512",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--parallel", "4",
        ]
        if api_key:
            cmd += ["--api-key", api_key]
        return cmd


ENGINES: dict[str, VllmEngine | LlamaCppEngine] = {
    "vllm": VllmEngine(),
    "llamacpp": LlamaCppEngine(),
}
