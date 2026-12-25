from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess
import tempfile
import threading
import time
import webbrowser
from typing import Any

from . import ProviderInfo, machine_tier

KAGGLE_GPU_TIERS: dict[str, dict[str, Any]] = {
    "CPU": machine_tier("CPU", vram=30, cu_per_hour=0.0),  # Kaggle CPU kernels have 30 GB RAM
    # Kaggle's `NvidiaTeslaT4` accelerator is "GPU T4 x2" (CLI help): two 16 GB cards, split by llama.cpp
    "T4": machine_tier("T4", count=2, cu_per_hour=0.0),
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
    login_cmd=("kaggle", "auth", "login"),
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


_CONFIG_CACHE: dict[str, Any] = {"at": 0.0, "out": None}
_QUOTA_CACHE: dict[str, Any] = {"at": 0.0, "value": None}


def _hours(text: Any) -> float:
    return float(str(text).strip().rstrip("h") or 0)


def parse_quota(raw: str) -> dict[str, Any] | None:
    """GPU row of `kaggle quota --format json` -> {used, remaining, total (hours), refresh_at}."""
    try:
        rows = json.loads(raw)
        gpu = next(r for r in rows if str(r.get("resource", "")).upper() == "GPU")
        return {
            "used": _hours(gpu["used"]),
            "remaining": _hours(gpu["remaining"]),
            "total": _hours(gpu["total"]),
            "refresh_at": str(gpu.get("refreshAt", "")),
        }
    except (ValueError, StopIteration, KeyError, TypeError, AttributeError):
        return None


def reset_in(refresh_at: str) -> str:
    """"23h" / "45m" until the quota resets ('' when unknown)."""
    from datetime import datetime, timezone

    try:
        delta = datetime.fromisoformat(refresh_at) - datetime.now(timezone.utc)
    except ValueError:
        return ""
    minutes = int(delta.total_seconds() // 60)
    if minutes <= 0:
        return ""
    return f"{minutes // 60}h" if minutes >= 90 else f"{minutes}m"


_PUBLIC_URL_RE = re.compile(r"Public URL:\s*(https://\S+)")


def find_public_url(line: str) -> str:
    """Tunnel URL from a kernel log line ('' if the line has none)."""
    match = _PUBLIC_URL_RE.search(line)
    return match.group(1) if match else ""


def quota_label(quota: dict[str, Any] | None) -> str:
    """"29.6h left of 30h" (or a generic note when the quota could not be read)."""
    if not quota:
        return "~30h/wk free"
    return f"{quota['remaining']:.1f}h left of {quota['total']:.0f}h"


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

    def _token_auth(self) -> bool:
        """Kaggle CLI 2.x token auth: KAGGLE_API_TOKEN or ~/.kaggle/access_token."""
        if os.environ.get("KAGGLE_API_TOKEN", "").strip():
            return True
        token = self._kaggle_json_path().parent / "access_token"
        return token.is_file() and bool(token.read_text(encoding="utf-8", errors="ignore").strip())

    def _cli_config(self) -> str | None:
        """`kaggle config view` output when the CLI is authenticated (OAuth cache included), else None.

        Cached briefly because the TUI re-checks status on every render.
        """
        now = time.monotonic()
        if _CONFIG_CACHE["at"] and now - _CONFIG_CACHE["at"] < 30:
            return _CONFIG_CACHE["out"]
        out: str | None = None
        cli = self.info.find_cli()
        if cli:
            try:
                res = subprocess.run([cli, "config", "view"], capture_output=True, text=True, timeout=15)
                out = res.stdout if res.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                out = None
        _CONFIG_CACHE.update(at=now, out=out)
        return out

    def invalidate(self) -> None:
        """Forget the cached auth and quota checks (call after login or a run)."""
        _CONFIG_CACHE.update(at=0.0, out=None)
        _QUOTA_CACHE.update(at=0.0, value=None)

    def cached_quota(self) -> dict[str, Any] | None:
        """Last GPU quota seen, without running anything (safe to call while rendering)."""
        return _QUOTA_CACHE["value"]

    def quota(self) -> dict[str, Any] | None:
        """Weekly GPU quota from `kaggle quota`: hours used/remaining/total + reset time.

        Cached for 60 s. None when the CLI is missing, signed out, or the output is unreadable.
        """
        now = time.monotonic()
        if _QUOTA_CACHE["at"] and now - _QUOTA_CACHE["at"] < 60:
            return _QUOTA_CACHE["value"]
        value: dict[str, Any] | None = None
        cli = self.info.find_cli()
        if cli:
            try:
                res = subprocess.run([cli, "quota", "--format", "json"], capture_output=True, text=True, timeout=20)
                if res.returncode == 0:
                    value = parse_quota(res.stdout)
            except (OSError, subprocess.SubprocessError):
                value = None
        _QUOTA_CACHE.update(at=now, value=value)
        return value

    def _has_credentials(self) -> bool:
        return all(self._credentials()) or self._token_auth() or self._cli_config() is not None

    def _resolve_username(self) -> str:
        user = self._credentials()[0]
        if user:
            return user
        match = re.search(r"username\W+([\w.-]+)", self._cli_config() or "", re.IGNORECASE)
        return match.group(1) if match else ""

    def _cli_env(self) -> dict[str, str]:
        user, key = self._credentials()
        return {**os.environ, "KAGGLE_USERNAME": user, "KAGGLE_KEY": key} if user and key else dict(os.environ)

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
            print("  Sign in with:  kaggle auth login   (or the TUI: press c, pick kaggle)")
            print("  Or set KAGGLE_API_TOKEN / save the token to ~/.kaggle/access_token.")
            print("  Note: Phone verification is required on Kaggle for GPU + Internet access.")
            return False
        return True

    def auth(self) -> None:
        if not self.check_available():
            return
        print("  Sign in with `kaggle auth login` (OAuth), or set KAGGLE_API_TOKEN / ~/.kaggle/access_token.")
        print("  Tokens: https://www.kaggle.com/settings/api")
        print("  Note: Phone verification is required for GPU and Internet access in kernels.")
        print()
        subprocess.run([self.info.find_cli() or "kaggle", "auth", "login"])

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
            print("  Could not determine Kaggle username (run `kaggle auth login`).")
            return 1

        if self.normalize_gpu(config.gpu_tier) != "CPU":
            quota = self.quota()
            if quota:
                wanted_h = config.timeout_secs / 3600
                print(f"  GPU quota: {quota_label(quota)} this week (resets {quota['refresh_at'][:10]})")
                if quota["remaining"] <= 0:
                    print("  Weekly GPU quota is used up; wait for the reset or use another provider.")
                    return 1
                if wanted_h > quota["remaining"]:
                    print(f"  This run asks for up to {wanted_h:.1f}h but only {quota['remaining']:.1f}h of quota is left.")
                    print(f"  Re-run with --timeout {max(1, int(quota['remaining'] * 60))}m or less.")
                    return 1

        metadata = self.build_metadata(config.sid, username, config.gpu_tier)
        script_source = self.generate_server_script(config)

        with tempfile.TemporaryDirectory(prefix="modserve_kaggle_") as staging_dir:
            meta_path = pathlib.Path(staging_dir) / "kernel-metadata.json"
            script_path = pathlib.Path(staging_dir) / "server.py"
            meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            script_path.write_text(script_source, encoding="utf-8")

            push_cmd = self.build_push_cmd(staging_dir, config.gpu_tier) + ["-t", str(config.timeout_secs)]
            print(f"  Pushing Kaggle kernel 'modserve-{config.sid}' ({config.gpu_tier})...")
            print(f"  $ {' '.join(shlex.quote(p) for p in push_cmd)}")
            result = subprocess.run(push_cmd, env=self._cli_env())
            if result.returncode != 0:
                print("  Failed to push Kaggle kernel.")
                return result.returncode

        self.invalidate()  # quota changed
        kernel_url = f"https://www.kaggle.com/code/{username}/modserve-{config.sid}"
        print(f"  Kernel URL: {kernel_url}")
        # same output shape as Modal/Colab: the endpoint, once the tunnel is up
        public = self._wait_for_public_url(f"{username}/modserve-{config.sid}")
        if public:
            print(f"  URL:  {public}")
            print(f"  API:  {public}/v1/chat/completions")
        else:
            print("  Endpoint not ready yet (the first llama.cpp build can take ~10 min).")
            print(f"  Follow it with: kaggle kernels logs -f {username}/modserve-{config.sid}")
        print(f"  Open in browser: modserve open --provider kaggle --session {config.sid}")
        return 0

    def _wait_for_public_url(self, ref: str, wait_secs: int = 600) -> str:
        """Follow the kernel log until the tunnel URL appears (or `wait_secs` pass)."""
        cli = self.info.find_cli()
        if not cli:
            return ""
        print("  Waiting for the endpoint (Ctrl+C to stop waiting; the kernel keeps running)...")
        try:
            proc = subprocess.Popen([cli, "kernels", "logs", "-f", ref], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=self._cli_env())
        except OSError:
            return ""
        timer = threading.Timer(wait_secs, proc.kill)
        timer.start()
        try:
            for line in proc.stdout or []:
                url = find_public_url(line)
                if url:
                    return url
        except KeyboardInterrupt:
            return ""
        finally:
            timer.cancel()
            proc.kill()
        return ""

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
        subprocess.run([self.info.find_cli() or "kaggle", "kernels", "list", "--mine", "-s", "modserve-"], env=self._cli_env())

    def cancel(self, sid: str) -> None:
        """Stops the run by deleting its (modserve-*) kernel, like `colab stop` / Modal cancel."""
        if not self.ensure_auth():
            return
        username = self._resolve_username()
        if not username or not sid:
            print("  Could not determine the Kaggle username or session.")
            return
        subprocess.run([self.info.find_cli() or "kaggle", "kernels", "delete", f"{username}/modserve-{sid}", "-y"], env=self._cli_env())
        self.invalidate()

    def open(self, sid: str) -> None:
        username = self._resolve_username()
        if not username:
            print("  Could not determine Kaggle username (run `kaggle auth login`).")
            return
        url = f"https://www.kaggle.com/code/{username}/modserve-{sid}"
        webbrowser.open(url)
        print(f"  Opened: {url}")

    def usage(self) -> None:
        quota = self.quota()
        if quota:
            print(f"  Kaggle GPU quota: {quota['used']:.2f}h used, {quota_label(quota)} (resets {quota['refresh_at'][:10]})")
        else:
            print("  Could not read the quota (`kaggle quota`). It is also shown at https://www.kaggle.com/settings")
