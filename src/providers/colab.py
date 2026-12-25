from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import tempfile
from typing import Any

from . import ProviderInfo

# Colab CLI supports: T4, L4, G4, H100, A100 (and CPU when omitted).
COLAB_GPU_TIERS: dict[str, dict[str, Any]] = {
    "CPU": {"vram": 64, "cu_per_hour": 0.1, "rank": 0},
    "T4": {"vram": 16, "cu_per_hour": 1.6, "rank": 1},
    "L4": {"vram": 24, "cu_per_hour": 4.0, "rank": 2},
    "G4": {"vram": 24, "cu_per_hour": 4.0, "rank": 2},
    "A100": {"vram": 40, "cu_per_hour": 10.0, "rank": 3},
    "H100": {"vram": 80, "cu_per_hour": 13.0, "rank": 4},
}

COLAB_SUPPORTED_GPUS = frozenset({"T4", "L4", "G4", "A100", "H100"})

COLAB_INFO = ProviderInfo(
    name="colab",
    display_name="Google Colab",
    focus="Interactive notebooks & rapid experimentation (via google-colab-cli)",
    free_tier="Free ($0/mo), dynamic quota (usually T4)",
    paid_plans="PAYG ($9.99/100 CUs, $49.99/500 CUs); Pro ($9.99/mo, 100 CUs); Pro+ ($49.99/mo, 600 CUs)",
    idle_behavior="Disconnects on inactivity (up to 12h Free; background up to 24h Pro+)",
    gpus="T4 (~1.2-2 CUs/h), V100/A100 (~4-13+ CUs/h), L4/H100 prioritized on paid tiers",
    credit_expiry="Purchased/monthly Compute Units expire in 90 days",
    supports_deploy=False,
    supports_extend=False,
    supports_persistent_volumes=False,
    gpu_tiers=COLAB_GPU_TIERS,
    cost_unit="cu",
    external_runner=True,
    pip_package="google-colab-cli",
    login_cmd=("colab", "usage"),  # triggers Google OAuth on first call
)

_COLAB_SERVER_SCRIPT_TEMPLATE = """\
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

CONFIG = {config_json}

def _ensure_packages():
    pkgs = ["huggingface-hub", "hf-xet"]
    os.environ.setdefault("HF_XET_ENABLE", "1")
    os.environ.setdefault("HF_HUB_ENABLE_XET", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs],
        check=True,
    )

def _find_or_install_llama_server():
    existing = shutil.which("llama-server")
    if existing:
        return existing
    candidate = "/usr/local/bin/llama-server"
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    print("[colab] llama-server not found in PATH; attempting install via llama.cpp release...", flush=True)
    # Try prebuilt CUDA binary fallback or guide the user
    raise RuntimeError(
        "llama-server binary not found on Colab VM. "
        "Install llama-server first (e.g. build llama.cpp or use a prebuilt binary in /usr/local/bin/llama-server)."
    )

def _resolve_model(cfg):
    model = cfg["model_id"]
    gguf = cfg.get("gguf_filename", "")
    token = os.environ.get("HF_TOKEN") or None
    if model.startswith(("/", ".", "~/", "hf://")) or not gguf:
        return model
    if not gguf.lower().endswith(".gguf"):
        return f"{{model}}:{{gguf}}"
    from huggingface_hub import hf_hub_download
    print(f"[colab] Downloading {{model}} ({{gguf}})...", flush=True)
    path = hf_hub_download(model, filename=gguf, token=token)
    print(f"[colab] Ready: {{path}}", flush=True)
    return path

def _build_llama_cmd(binary, model, cfg):
    is_local = model.startswith(("/", ".", "~"))
    cmd = [
        binary,
        "--host", "127.0.0.1",
        "--port", str(cfg["port"]),
        "--n-gpu-layers", str(cfg["ngl"]),
        "--ctx-size", str(cfg["ctx_size"]),
        "--batch-size", str(cfg["batch_size"]),
        "--ubatch-size", str(cfg["ubatch_size"]),
        "--cache-type-k", cfg["ctk"],
        "--cache-type-v", cfg["ctv"],
        "--flash-attn", "on",
    ]
    if is_local or model.startswith("hf://"):
        cmd += ["--model", model]
    else:
        cmd += ["-hf", model]
    if cfg.get("dflash_model"):
        cmd += ["-hfd", cfg["dflash_model"], "--spec-draft-n-max", str(cfg["spec_draft_n_max"])]
    if cfg.get("spec_type"):
        cmd += ["--spec-type", cfg["spec_type"]]
    api_key = os.environ.get("MODSERVE_API_KEY", "")
    if api_key:
        cmd += ["--api-key", api_key]
    cmd += shlex.split(cfg.get("extra_args", ""))
    return cmd

def _start_cloudflared(port):
    cf = shutil.which("cloudflared")
    if not cf:
        subprocess.run(
            ["bash", "-lc",
             "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"],
            check=False,
        )
        cf = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if not os.path.isfile(cf):
        return None, None
    proc = subprocess.Popen(
        [cf, "tunnel", "--url", f"http://127.0.0.1:{{port}}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 30
    url = None
    while time.time() < deadline and proc.poll() is None:
        line = proc.stdout.readline() if proc.stdout else ""
        if not line:
            time.sleep(0.2)
            continue
        match = re.search(r"https://[A-Za-z0-9-]+\\.trycloudflare\\.com", line)
        if match:
            url = match.group(0)
            break
    if proc.stdout is not None:
        def _drain(stream):
            for _ in stream:
                pass
        threading.Thread(target=_drain, args=(proc.stdout,), daemon=True).start()
    return proc, url

def _wait_health(port, server=None, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server is not None and server.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False

def main():
    _ensure_packages()
    binary = _find_or_install_llama_server()
    model = _resolve_model(CONFIG)
    cmd = _build_llama_cmd(binary, model, CONFIG)
    safe = list(cmd)
    if "--api-key" in safe:
        safe[safe.index("--api-key") + 1] = "<redacted>"
    print(f"[colab] Starting: {{safe}}", flush=True)
    server = subprocess.Popen(cmd)
    tunnel = None
    try:
        if _wait_health(CONFIG["port"], server=server):
            print(f"[colab] llama-server ready on port {{CONFIG['port']}}", flush=True)
        elif server.poll() is not None:
            print(f"[colab] llama-server exited early with code {{server.returncode}}", flush=True)
            return
        else:
            print("[colab] Warning: health check timed out", flush=True)
        tunnel, public_url = _start_cloudflared(CONFIG["port"])
        if public_url:
            print(f"[colab] Public URL: {{public_url}}", flush=True)
            print(f"[colab] OpenAI API: {{public_url}}/v1/chat/completions", flush=True)
        else:
            print(f"[colab] Local endpoint only: http://127.0.0.1:{{CONFIG['port']}}", flush=True)
        deadline = time.time() + CONFIG["timeout"]
        while time.time() < deadline and server.poll() is None:
            time.sleep(5)
    finally:
        if tunnel is not None:
            tunnel.terminate()
        if server.poll() is None:
            server.terminate()

if __name__ == "__main__":
    main()
"""


class ColabProvider:
    info: ProviderInfo = COLAB_INFO

    def check_available(self) -> bool:
        if not self.info.find_cli():
            print("  Google Colab CLI (`colab`) not found.")
            print(f"  Install: {self.info.install_hint}  (or run `modserve` TUI and press c to connect)")
            return False
        return True

    def ensure_auth(self) -> bool:
        if not self.check_available():
            return False
        return True

    def auth(self) -> None:
        if not self.check_available():
            return
        print("  Google Colab CLI uses Google OAuth2 (default) or ADC.")
        print("  Checking account access via `colab usage`...")
        print()
        result = subprocess.run(["colab", "usage"])
        if result.returncode != 0:
            print()
            print("  If OAuth is not yet configured, see:")
            print("    https://github.com/googlecolab/google-colab-cli")
            print("  Or run with ADC: colab --auth adc usage")

    def normalize_gpu(self, gpu_tier: str) -> str:
        gpu = (gpu_tier or "").upper()
        if not gpu or gpu == "CPU":
            return "CPU"
        if gpu in COLAB_SUPPORTED_GPUS:
            return gpu
        if gpu == "A100-80GB":
            return "A100"
        if gpu == "A10G":
            return "L4"
        valid = ", ".join(["CPU", *sorted(COLAB_SUPPORTED_GPUS)])
        raise ValueError(f"GPU {gpu_tier!r} is not supported on Colab. Options: {valid}")

    def build_new_cmd(self, sid: str, gpu_tier: str = "", high_mem: bool = False) -> list[str]:
        cmd = ["colab", "new", "-s", sid]
        normalized = self.normalize_gpu(gpu_tier)
        if normalized != "CPU":
            cmd += ["--gpu", normalized]
        if high_mem:
            cmd.append("--high-mem")
        return cmd

    def build_exec_cmd(
        self,
        sid: str,
        script_path: str,
        timeout: float = 0,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        cmd = [
            "colab", "exec",
            "-s", sid,
            "-f", script_path,
            "--timeout", str(timeout),
        ]
        if env:
            for key, value in env.items():
                cmd += ["--env", f"{key}={value}"]
        return cmd

    def generate_server_script(self, config: Any) -> str:
        payload = {
            "model_id": config.model_id,
            "gguf_filename": config.gguf_filename,
            "port": config.port,
            "ctx_size": config.ctx_size,
            "ctk": config.ctk,
            "ctv": config.ctv,
            "batch_size": config.batch_size,
            "ubatch_size": config.ubatch_size,
            "ngl": config.ngl,
            "dflash_model": config.dflash_model,
            "spec_type": config.spec_type,
            "spec_draft_n_max": config.spec_draft_n_max,
            "extra_args": config.extra_args,
            "timeout": config.timeout_secs,
        }
        return _COLAB_SERVER_SCRIPT_TEMPLATE.format(
            config_json=json.dumps(payload, indent=2)
        )

    def run(self, config: Any, keep_alive: bool = False) -> int:
        if not self.ensure_auth():
            return 1
        if keep_alive:
            print("  --keep-alive is not yet supported on Google Colab (colab exec runs synchronously).")
            print("  Use Modal for detached/persistent sessions: modserve run --provider modal --keep-alive ...")
            return 1

        new_cmd = self.build_new_cmd(config.sid, config.gpu_tier)
        print(f"  Creating Colab session '{config.sid}' ({config.gpu_tier})...")
        print(f"  $ {' '.join(shlex.quote(p) for p in new_cmd)}")
        created = subprocess.run(new_cmd)
        if created.returncode != 0:
            print("  Failed to create Colab session.")
            return created.returncode

        script_source = self.generate_server_script(config)
        fd, script_path = tempfile.mkstemp(prefix="modserve_colab_", suffix=".py")
        stopped = False

        def _stop_session() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            print(f"  Stopping Colab session '{config.sid}'...")
            subprocess.run(["colab", "stop", "-s", config.sid])

        def _handle_term(sig: int, frame: Any) -> None:
            del sig, frame
            _stop_session()
            raise SystemExit(143)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sighup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None
        signal.signal(signal.SIGTERM, _handle_term)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, _handle_term)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(script_source)

            exec_env: dict[str, str] = {}
            if config.hf_token:
                exec_env["HF_TOKEN"] = config.hf_token
            if config.api_key:
                exec_env["MODSERVE_API_KEY"] = config.api_key
            exec_cmd = self.build_exec_cmd(config.sid, script_path, timeout=0, env=exec_env)
            print(f"  Launching server on Colab session '{config.sid}'...")
            print(f"  Open notebook UI anytime: modserve open --provider colab --session {config.sid}")
            try:
                result = subprocess.run(exec_cmd)
                return result.returncode
            except KeyboardInterrupt:
                print("\n  Interrupted.")
                return 0
            finally:
                _stop_session()
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sighup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, prev_sighup)
            try:
                os.unlink(script_path)
            except OSError:
                pass

    def deploy(self) -> None:
        print("  `deploy` is not supported on Google Colab.")
        print("  Colab is designed for interactive/ephemeral sessions without scale-to-zero or persistent Volumes.")
        print("  Use Modal for persistent OpenAI-compatible API deploys:")
        print("    modserve deploy --provider modal --gguf-model <repo>")

    def extend(self) -> None:
        print("  `extend` is not supported on Google Colab.")
        print("  Colab session lifetime is controlled by inactivity limits (up to 12h Free / 24h background Pro+).")

    def ps(self) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["colab", "sessions"])

    def cancel(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["colab", "stop", "-s", sid])

    def open(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["colab", "url", "-s", sid, "--open"])

    def usage(self) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["colab", "usage"])
