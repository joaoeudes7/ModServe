import modal
import os
import signal
import subprocess
import threading
import time

from engines import ENGINES

app = modal.App("llm")
sessions = modal.Dict.from_name("llm-sessions", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

BASE_CONFIG = dict(
    timeout=86400,
    volumes={"/root/.cache/huggingface": hf_vol},
    max_containers=1,
    scaledown_window=300,
)

GPU_TIERS = [
    ("t4", "T4"),
    ("l4", "L4"),
    ("a10g", "A10G"),
    ("a100", "A100"),
    ("a100_80gb", "A100-80GB"),
    ("h100", "H100"),
]


def build_cls(gpu_label, engine, cls_name):
    ns = {"s": modal.parameter(default="")}

    def setup(self):
        key = self.s or "current"
        c = sessions.get(key, {})
        self._model_id = c.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct")
        self._hf_token = c.get("hf_token", "")
        self._api_key = c.get("api_key", "")
        self._user_timeout = c.get("timeout", 3600)

        if self._hf_token:
            os.environ["HF_TOKEN"] = self._hf_token

        def shutdown():
            time.sleep(self._user_timeout)
            subprocess.run(["pkill", "-f", engine.shutdown_pattern], capture_output=True)
            os.kill(os.getpid(), signal.SIGKILL)

        threading.Thread(target=shutdown, daemon=True).start()

    def serve(self):
        cmd = engine.serve_cmd(self._model_id, self._api_key)
        subprocess.run(cmd)

    ns["setup"] = modal.enter()(setup)
    ns["v1"] = modal.web_server(8000, startup_timeout=600)(serve)
    cls = type(cls_name, (), ns)
    cls.__annotations__ = {"s": str}
    return cls


for name, gpu in GPU_TIERS:
    for eng_name, engine in ENGINES.items():
        cls_name = f"{name}_{eng_name}"
        cls = build_cls(gpu, engine, cls_name)
        cls.__module__ = __name__
        globals()[cls_name] = app.cls(
            gpu=gpu,
            image=engine.image(),
            **BASE_CONFIG,
        )(cls)
