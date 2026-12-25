from __future__ import annotations

import json
import os
import pathlib
import shlex
import subprocess
import tempfile
import webbrowser
from typing import Any

from . import ProviderInfo

KAGGLE_GPU_TIERS: dict[str, dict[str, Any]] = {
    "CPU": {"vram": 30, "cu_per_hour": 0.0, "rank": 0},
    "T4": {"vram": 16, "cu_per_hour": 0.0, "rank": 1},
}
KAGGLE_ACCELERATOR = "NvidiaTeslaT4"

KAGGLE_INFO = ProviderInfo(
    name="kaggle",
    display_name="Kaggle",
    focus="Free GPU notebooks & background script runs (via kaggle CLI)",
    free_tier="Free ($0/mo), ~30h/week GPU quota (T4 x2, phone verification required)",
    paid_plans="None (free quota only)",
    idle_behavior="Max 9h-12h per session; background runs persist after push",
    gpus="T4 (free, ~30h/week quota), CPU (30 GB RAM)",
    credit_expiry="Weekly GPU quota resets automatically",
    supports_deploy=False,
    supports_extend=False,
    supports_persistent_volumes=False,
    gpu_tiers=KAGGLE_GPU_TIERS,
    cost_unit="free",
    external_runner=True,
    login_cmd=("kaggle", "config", "view"),
    pip_package="kaggle",
)

_KAGGLE_SERVER_SCRIPT_TEMPLATE = """\
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

CONFIG = __CONFIG_JSON__


def _get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name, "")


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
    src_dir = "/kaggle/working/llama.cpp"
    binary = os.path.join(src_dir, "build", "bin", "llama-server")
    if os.path.isfile(binary):
        return binary
    print("[kaggle] llama-server not found; building llama.cpp from source (CUDA, ~10 min)...", flush=True)
    if not os.path.isdir(src_dir):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", src_dir],
            check=True,
        )
    cuda = "ON" if shutil.which("nvidia-smi") else "OFF"
    subprocess.run(
        ["cmake", "-S", src_dir, "-B", os.path.join(src_dir, "build"),
         f"-DGGML_CUDA={cuda}", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", os.path.join(src_dir, "build"), "--target", "llama-server", "-j", str(os.cpu_count() or 2)],
        check=True,
    )
    return binary


def _resolve_model(cfg):
    model = cfg["model_id"]
    gguf = cfg.get("gguf_filename", "")
    token = _get_secret("HF_TOKEN") or None
    if model.startswith(("/", ".", "~/", "hf://")) or not gguf:
        return model
    if not gguf.lower().endswith(".gguf"):
        return f"{model}:{gguf}"
    from huggingface_hub import hf_hub_download
    print(f"[kaggle] Downloading {model} ({gguf})...", flush=True)
    path = hf_hub_download(model, filename=gguf, token=token)
    print(f"[kaggle] Ready: {path}", flush=True)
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
    api_key = _get_secret("MODSERVE_API_KEY")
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
        [cf, "tunnel", "--url", f"http://127.0.0.1:{port}"],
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
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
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
    print(f"[kaggle] Starting: {safe}", flush=True)
    server = subprocess.Popen(cmd)
    tunnel = None
    try:
        if _wait_health(CONFIG["port"], server=server):
            print(f"[kaggle] llama-server ready on port {CONFIG['port']}", flush=True)
        elif server.poll() is not None:
            print(f"[kaggle] llama-server exited early with code {server.returncode}", flush=True)
            return
        else:
            print("[kaggle] Warning: health check timed out", flush=True)
        tunnel, public_url = _start_cloudflared(CONFIG["port"])
        if public_url:
            print(f"[kaggle] Public URL: {public_url}", flush=True)
            print(f"[kaggle] OpenAI API: {public_url}/v1/chat/completions", flush=True)
        else:
            print(f"[kaggle] Local endpoint only: http://127.0.0.1:{CONFIG['port']}", flush=True)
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


class KaggleProvider:
    info: ProviderInfo = KAGGLE_INFO

    def _kaggle_json_path(self) -> pathlib.Path:
        return pathlib.Path.home() / ".kaggle" / "kaggle.json"

    def _credentials(self) -> tuple[str, str]:
        """(username, key): env vars, then ~/.kaggle/kaggle.json (the Kaggle CLI's own sources)."""
        user = os.environ.get("KAGGLE_USERNAME", "").strip()
        key = os.environ.get("KAGGLE_KEY", "").strip()
        if user and key:
            return user, key
        path = self._kaggle_json_path()
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("username") and data.get("key"):
                    return str(data["username"]).strip(), str(data["key"]).strip()
            except (OSError, json.JSONDecodeError):
                pass
        return "", ""

    def _has_credentials(self) -> bool:
        return all(self._credentials())

    def _resolve_username(self) -> str:
        return self._credentials()[0]

    def _cli_env(self) -> dict[str, str]:
        user, key = self._credentials()
        return {**os.environ, "KAGGLE_USERNAME": user, "KAGGLE_KEY": key}

    def check_available(self) -> bool:
        if not self.info.find_cli():
            print("  Kaggle CLI (`kaggle`) not found.")
            print(f"  Install: {self.info.install_hint}  (or run `modserve` TUI and press c to connect)")
            return False
        return True

    def ensure_auth(self) -> bool:
        if not self.check_available():
            return False
        if not self._has_credentials():
            print("  Kaggle credentials not found.")
            print("  Place your API token at ~/.kaggle/kaggle.json (chmod 600),")
            print("  or set KAGGLE_USERNAME / KAGGLE_KEY.")
            print("  Note: Phone verification is required on Kaggle for GPU + Internet access.")
            return False
        return True

    def auth(self) -> None:
        if not self.check_available():
            return
        print("  Kaggle CLI uses ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY env vars.")
        print("  Generate an API token at: https://www.kaggle.com/settings")
        print("  Note: Phone verification is required for GPU and Internet access in kernels.")
        print()
        subprocess.run(["kaggle", "config", "view"])

    def normalize_gpu(self, gpu_tier: str) -> str:
        gpu = (gpu_tier or "").upper()
        if not gpu or gpu == "CPU":
            return "CPU"
        if gpu in KAGGLE_GPU_TIERS:
            return gpu
        valid = ", ".join(KAGGLE_GPU_TIERS)
        raise ValueError(f"GPU {gpu_tier!r} is not supported on Kaggle. Options: {valid}")

    def build_metadata(self, sid: str, username: str, gpu_tier: str = "T4") -> dict[str, Any]:
        normalized = self.normalize_gpu(gpu_tier)
        enable_gpu = normalized != "CPU"
        meta: dict[str, Any] = {
            "id": f"{username}/modserve-{sid}",
            "title": f"modserve-{sid}",
            "code_file": "server.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": enable_gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        if enable_gpu:
            meta["machine_shape"] = KAGGLE_ACCELERATOR
        return meta

    def build_push_cmd(self, staging_dir: str | pathlib.Path, gpu_tier: str = "T4") -> list[str]:
        normalized = self.normalize_gpu(gpu_tier)
        cmd = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
        if normalized != "CPU":
            cmd += ["--accelerator", KAGGLE_ACCELERATOR]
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
        return _KAGGLE_SERVER_SCRIPT_TEMPLATE.replace("__CONFIG_JSON__", json.dumps(payload, indent=2))

    def run(self, config: Any, keep_alive: bool = False) -> int:
        if not self.ensure_auth():
            return 1
        if keep_alive:
            print("  --keep-alive is not supported on Kaggle (pushed kernels already run in the background).")
            print("  Omit --keep-alive or use Modal for managed persistent sessions: modserve run --provider modal --keep-alive ...")
            return 1

        username = self._resolve_username()
        if not username:
            print("  Could not determine Kaggle username (env or ~/.kaggle/kaggle.json).")
            return 1

        metadata = self.build_metadata(config.sid, username, config.gpu_tier)
        script_source = self.generate_server_script(config)

        with tempfile.TemporaryDirectory(prefix="modserve_kaggle_") as staging_dir:
            meta_path = pathlib.Path(staging_dir) / "kernel-metadata.json"
            script_path = pathlib.Path(staging_dir) / "server.py"
            meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            script_path.write_text(script_source, encoding="utf-8")

            push_cmd = self.build_push_cmd(staging_dir, config.gpu_tier)
            print(f"  Pushing Kaggle kernel 'modserve-{config.sid}' ({config.gpu_tier})...")
            print(f"  $ {' '.join(shlex.quote(p) for p in push_cmd)}")
            result = subprocess.run(push_cmd, env=self._cli_env())
            if result.returncode != 0:
                print("  Failed to push Kaggle kernel.")
                return result.returncode

        kernel_url = f"https://www.kaggle.com/code/{username}/modserve-{config.sid}"
        print(f"  Kernel URL: {kernel_url}")
        print(f"  Open in browser: modserve open --provider kaggle --session {config.sid}")
        return 0

    def deploy(self) -> None:
        print("  `deploy` is not supported on Kaggle.")
        print("  Kaggle kernels do not support scale-to-zero or persistent Volumes.")
        print("  Use Modal for persistent OpenAI-compatible API deploys:")
        print("    modserve deploy --provider modal --gguf-model <repo>")

    def extend(self) -> None:
        print("  `extend` is not supported on Kaggle.")
        print("  Kaggle kernel lifetime is controlled by Kaggle's session limits.")

    def ps(self) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["kaggle", "kernels", "list", "--mine"], env=self._cli_env())

    def cancel(self, sid: str) -> None:
        print("  `cancel` is not supported via the Kaggle CLI.")
        print(f"  Stop kernel 'modserve-{sid}' manually in the Kaggle web UI.")

    def open(self, sid: str) -> None:
        username = self._resolve_username()
        if not username:
            print("  Could not determine Kaggle username (env or ~/.kaggle/kaggle.json).")
            return
        url = f"https://www.kaggle.com/code/{username}/modserve-{sid}"
        webbrowser.open(url)
        print(f"  Opened: {url}")

    def usage(self) -> None:
        print("  Kaggle GPU quota (~30h/week free) is shown in your account settings:")
        print("    https://www.kaggle.com/settings")
