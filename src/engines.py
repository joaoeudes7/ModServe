import pathlib

import modal

VLLM_IMAGE = "vllm/vllm-openai:v0.8.3"
LLAMACPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"


def _bundle_src(img: modal.Image) -> modal.Image:
    return img.add_local_dir(
        pathlib.Path(__file__).parent,
        "/root",
        ignore=["*.pyc", "__pycache__"],
    )


class VllmEngine:
    name = "vllm"
    shutdown_pattern = "vllm.entrypoints"

    def image(self) -> modal.Image:
        return _bundle_src(modal.Image.from_registry(VLLM_IMAGE))

    def serve_cmd(self, model: str, api_key: str = "", filename: str = "") -> list[str]:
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
        return _bundle_src(
            modal.Image.from_registry(LLAMACPP_IMAGE, add_python="3.12")
        )

    def serve_cmd(self, model: str, api_key: str = "", filename: str = "") -> list[str]:
        _is_local = model.startswith("/") or model.startswith(".") or model.startswith("~")
        model_flag = "-m" if _is_local else "-hf"
        cmd = [
            "/app/llama-server",
            model_flag, model,
        ]
        if not _is_local and filename:
            cmd += ["--hf-filename", filename]
        cmd += [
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
