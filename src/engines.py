import pathlib

import modal

LLAMACPP_TURBOQUANT_IMAGE = "vito974/llama-cpp-turboquant:server-cuda12"


def _bundle_src(img: modal.Image) -> modal.Image:
    return img.add_local_dir(
        pathlib.Path(__file__).parent,
        "/root",
        ignore=["*.pyc", "__pycache__"],
    )


class LlamaCppEngine:
    name = "llamacpp"

    def image(self) -> modal.Image:
        return _bundle_src(
            modal.Image.from_registry(LLAMACPP_TURBOQUANT_IMAGE, add_python="3.12")
            .entrypoint([])
            .pip_install("huggingface-hub", "hf-xet", "httpx", "headroom-ai", "starlette")
            .env({
                "HF_XET_ENABLE": "1",
                "HF_HUB_ENABLE_XET": "1",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HUB_DOWNLOAD_TIMEOUT": "120",
            })
        )

    def serve_cmd(
        self,
        model: str,
        api_key: str = "",
        port: int = 8080,
        ctx_size: int = 65536,
        ctk: str = "turbo4",
        ctv: str = "turbo4",
    ) -> list[str]:
        _is_local = model.startswith(("/", ".", "~"))
        cmd = [
            "/app/llama-server",
            "--host", "0.0.0.0",
            "--port", str(port),
            "--n-gpu-layers", "999",
            "--ctx-size", str(ctx_size),
            "--cache-type-k", ctk,
            "--cache-type-v", ctv,
            "--flash-attn", "on",
            "--no-mmap",
            "--mlock",
            "--cache-ram", "0",
        ]
        if _is_local or model.startswith("hf://"):
            cmd += ["--model", model]
        else:
            cmd += ["-hf", model]
        if api_key:
            cmd += ["--api-key", api_key]
        return cmd


ENGINES: dict[str, LlamaCppEngine] = {
    "llamacpp": LlamaCppEngine(),
}
