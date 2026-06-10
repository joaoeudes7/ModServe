import modal
import os
import signal
import threading
import time
from src.engines import ENGINES

app = modal.App("llm")
sessions = modal.Dict.from_name("llm-sessions", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
API_KEY = os.environ.get("API_KEY", "")
TIMEOUT_SEC = int(os.environ.get("TIMEOUT", "3600"))
GPU_TIER = os.environ.get("GPU", "L4")
ENGINE_NAME = os.environ.get("ENGINE", "vllm")


def get_gpu_config(tier: str):
    tier_map = {
        "T4": modal.gpu.T4(),
        "L4": modal.gpu.L4(),
        "A10G": modal.gpu.A10G(),
        "A100": modal.gpu.A100(size="40GB"),
        "A100-80GB": modal.gpu.A100(size="80GB"),
        "H100": modal.gpu.H100(),
    }
    return tier_map.get(tier.upper(), modal.gpu.L4())


engine = ENGINES.get(ENGINE_NAME, ENGINES["vllm"])


@app.cls(
    gpu=get_gpu_config(GPU_TIER),
    timeout=min(TIMEOUT_SEC + 300, 86400),
    image=engine.image(),
    volumes={"/root/.cache/huggingface": hf_vol},
    concurrency_limit=1,
    allow_concurrent_inputs=100,
    container_idle_timeout=300,
)
class Srv:
    sid: str = modal.parameter(default="")

    @modal.enter()
    def setup(self):
        key = self.sid or "current"
        cfg = sessions.get(key, {})
        self.model_id = cfg.get("model_id", MODEL_ID)
        self.hf_token = cfg.get("hf_token", HF_TOKEN)
        self.api_key = cfg.get("api_key", API_KEY)
        self.user_timeout = cfg.get("timeout", TIMEOUT_SEC)
        self.engine_name = cfg.get("engine", ENGINE_NAME)

        if self.hf_token:
            os.environ["HF_TOKEN"] = self.hf_token

        shutdown_timer = threading.Thread(target=self._auto_shutdown, daemon=True)
        shutdown_timer.start()

    def _auto_shutdown(self):
        time.sleep(self.user_timeout)
        os.kill(os.getpid(), signal.SIGTERM)

    @modal.web_server(8000, startup_timeout=600)
    def v1(self):
        import subprocess
        eng = ENGINES.get(self.engine_name, ENGINES["vllm"])
        cmd = eng.serve_cmd(self.model_id, self.api_key)
        subprocess.run(cmd)


@app.local_entrypoint()
def main(
    model: str = MODEL_ID,
    timeout: int = TIMEOUT_SEC,
    gpu: str = GPU_TIER,
    hf_token: str = HF_TOKEN,
    api_key: str = API_KEY,
    sid: str = "",
    keep_alive: bool = False,
    engine_name: str = ENGINE_NAME,
):
    key = sid or "current"
    sessions[key] = {
        "model_id": model,
        "hf_token": hf_token,
        "api_key": api_key,
        "timeout": timeout,
        "gpu": gpu,
        "engine": engine_name,
        "gguf_model": model,
    }

    print(f"Session {key} configured")
    print(f"Model: {model}")
    print(f"GPU: {gpu}")
    print(f"Engine: {engine_name}")
    print(f"Timeout: {timeout}s")
    if api_key:
        print(f"API Key: enabled")
    print(f"Keep-alive: {keep_alive}")
    print(f"URL: https://ws--llm-srv-v1.modal.run?sid={key}")
