from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from typing import Any

import modal

# Dual import path:
#   Container:  _bundle_src copies src/ -> /root/, engines.py at root level
#   Local run:  src/ in sys.path (added by modal run), engines.py under src/
try:
    from engines import ENGINES
except ImportError:
    from src.engines import ENGINES  # type: ignore[import-not-found]

_SUFFIX = os.environ.get("MODERVE_SUFFIX", "")
app = modal.App(f"llm-{_SUFFIX}" if _SUFFIX else "llm")
sessions = modal.Dict.from_name("llm-sessions", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

_BASE_CONFIG: dict[str, Any] = dict(
    timeout=86400,
    volumes={"/root/.cache/huggingface": hf_vol},
    max_containers=1,
    scaledown_window=300,
)

_GPU_TIERS: list[tuple[str, str]] = [
    ("t4", "T4"),
    ("l4", "L4"),
    ("a10g", "A10G"),
    ("a100", "A100"),
    ("a100_80gb", "A100-80GB"),
    ("h100", "H100"),
]

_DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
_DEFAULT_TIMEOUT = 3600
_WEB_PORT = 8000
_WEB_STARTUP_TIMEOUT = 600
_HEARTBEAT_INTERVAL = 30
_KILL_GRACE_SECONDS = 5
_PGREP_TIMEOUT = 3


def _kill_proc_tree(grace_s: int = _KILL_GRACE_SECONDS) -> None:
    pid = os.getpid()
    try:
        children = subprocess.run(
            ["pgrep", "-P", str(pid)],
            capture_output=True, text=True, timeout=_PGREP_TIMEOUT,
        )
        for cpid in children.stdout.strip().split():
            if cpid:
                os.kill(int(cpid), signal.SIGTERM)
        os.kill(pid, signal.SIGTERM)
        time.sleep(grace_s)
        os.kill(pid, signal.SIGKILL)
    except Exception:
        os.kill(pid, signal.SIGKILL)


def _build_cls(gpu: str, engine: Any, cls_name: str) -> type:
    ns: dict[str, Any] = {"s": modal.parameter(default="")}

    def setup(self: Any) -> None:
        key = self.s or "current"
        c = sessions.get(key, {})
        self._model_id = c.get("model_id", _DEFAULT_MODEL)
        self._hf_token = c.get("hf_token", "")
        self._api_key = c.get("api_key", "")
        self._user_timeout = c.get("timeout", _DEFAULT_TIMEOUT)
        self._gguf_filename = c.get("gguf_filename", "")
        self._start_time = time.time()

        if self._hf_token:
            os.environ["HF_TOKEN"] = self._hf_token

        def shutdown() -> None:
            time.sleep(self._user_timeout)
            _kill_proc_tree()

        def heartbeat() -> None:
            while True:
                elapsed = time.time() - self._start_time
                remaining = max(0, int(self._user_timeout - elapsed))
                c = sessions.get(key, {})
                c["remaining_seconds"] = remaining
                sessions[key] = c
                if remaining <= 0:
                    break
                time.sleep(_HEARTBEAT_INTERVAL)

        threading.Thread(target=shutdown, daemon=True).start()
        threading.Thread(target=heartbeat, daemon=True).start()

    def serve(self: Any) -> None:
        cmd = engine.serve_cmd(self._model_id, self._api_key, self._gguf_filename)
        subprocess.run(cmd)

    ns["setup"] = modal.enter()(setup)
    ns["v1"] = modal.web_server(_WEB_PORT, startup_timeout=_WEB_STARTUP_TIMEOUT)(serve)
    cls = type(cls_name, (), ns)
    cls.__annotations__ = {"s": str}
    return cls


for name, gpu in _GPU_TIERS:
    for eng_name, engine in ENGINES.items():
        cls_name = f"{name}_{eng_name}"
        cls = _build_cls(gpu, engine, cls_name)
        cls.__module__ = __name__
        globals()[cls_name] = app.cls(
            gpu=gpu,
            image=engine.image(),
            **_BASE_CONFIG,
        )(cls)
