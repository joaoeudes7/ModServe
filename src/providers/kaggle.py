from __future__ import annotations

import contextlib
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
import webbrowser
from typing import Any

from . import ProviderInfo, load_config, machine_tier
from .binary_cache import BINARY_CACHE_SNIPPET, fork_for_model
from .remote_common import REMOTE_COMMON_SNIPPET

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
    uses_docker_image=False,
    max_timeout_secs=12 * 3600,
    login_cmd=("kaggle", "auth", "login"),
    pip_package="kaggle",
)

_KAGGLE_SERVER_SCRIPT_TEMPLATE = """\
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

CONFIG = json.loads(__CONFIG_JSON__)
TAG = "kaggle"
__BINARY_CACHE__
__REMOTE_COMMON__


def _get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name, "")


def _find_or_install_llama_server():
    target = "/kaggle/working/llama-server"
    existing = reusable_binary(target)
    if existing:
        return existing
    cached = resolve_prebuilt(target)
    if cached:
        return cached
    fork, cap, cuda, _name = bc_key()
    repo, ref = _FORKS[fork]
    src_dir = "/kaggle/working/llama.cpp-" + fork
    print("[kaggle] llama-server not found; building llama.cpp from source (CUDA, ~10 min)...", flush=True)
    shutil.rmtree(src_dir, ignore_errors=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", ref, repo, src_dir], check=True)
    cuda_flag = "ON" if shutil.which("nvidia-smi") else "OFF"
    # static ggml/llama: one self-contained file, so it can be cached and reused on another VM
    subprocess.run(["apt-get", "install", "-y", "-qq", "ninja-build", "libcurl4-openssl-dev"], check=False)
    has_curl = any(os.path.exists(p) for p in ("/usr/include/x86_64-linux-gnu/curl/curl.h", "/usr/include/curl/curl.h"))
    generator = ["-G", "Ninja"] if shutil.which("ninja") else []
    subprocess.run(
        ["cmake", "-S", src_dir, "-B", os.path.join(src_dir, "build"), "-DGGML_CUDA=" + cuda_flag,
         "-DCMAKE_CUDA_ARCHITECTURES=" + (cap or "75"), "-DLLAMA_CURL=" + ("ON" if has_curl else "OFF"),
         "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_BUILD_TYPE=Release",
         "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", *generator],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", os.path.join(src_dir, "build"), "--target", "llama-server", "-j", str(os.cpu_count() or 2)],
        check=True,
    )
    subprocess.run(["install", "-m755", os.path.join(src_dir, "build", "bin", "llama-server"), target], check=True)
    stamp_binary_fork(target, fork)
    publish_cached_binary(target)
    return target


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
    path = _download_gguf(model, gguf, token)
    print(f"[kaggle] Ready: {path}", flush=True)
    return path


def main():
    token = _get_secret("HF_TOKEN")
    if token:  # llama-server, the draft download and the private bin_repo all read it from the environment
        os.environ["HF_TOKEN"] = token
    _ensure_packages()
    binary = _find_or_install_llama_server()
    model = _resolve_model(CONFIG)
    serve("kaggle", binary, model, CONFIG, _get_secret("MODSERVE_API_KEY") or CONFIG.get("api_key", ""))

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
        if not token.is_file():
            return False
        try:
            return bool(token.read_text(encoding="utf-8", errors="ignore").strip())
        except OSError:
            return False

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

    def is_authenticated(self) -> bool:
        return self._has_credentials()

    def balance(self) -> dict[str, str]:
        quota = self.quota()
        if not quota:
            return {"balance": "~30h GPU/wk"}
        resets = reset_in(quota["refresh_at"])
        return {
            "spent": f"{quota['used']:.1f}h this week",
            "balance": f"{quota['remaining']:.1f}h GPU" + (f" · resets in {resets}" if resets else ""),
        }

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
        api_key = getattr(config, "api_key", "")
        if api_key:
            print(
                "  Warning: embedding api_key in plain text in the pushed Kaggle server.py "
                "(private kernel fallback). Prefer a Kaggle Secret named MODSERVE_API_KEY."
            )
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
            "pre_start": getattr(config, "pre_start", ""),
            "post_start": getattr(config, "post_start", ""),
            "provider": "kaggle",
            "timeout": config.timeout_secs,
            "fork": fork_for_model(config.model_id),
            "bin_repo": os.environ.get("MODSERVE_BIN_REPO") or str(load_config().get("bin_repo") or ""),
            "llama_build": os.environ.get("MODSERVE_LLAMA_BUILD") or str(load_config().get("llama_build") or ""),
            "api_key": api_key,  # the kernel is private (is_private); without this the public tunnel would have no key
        }
        return _KAGGLE_SERVER_SCRIPT_TEMPLATE.replace("__BINARY_CACHE__", BINARY_CACHE_SNIPPET).replace("__REMOTE_COMMON__", REMOTE_COMMON_SNIPPET).replace("__CONFIG_JSON__", repr(json.dumps(payload)))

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

        if getattr(config, "hf_token", ""):
            print("  Note: your local HF token is not sent to Kaggle. Private/gated models need a Kaggle Secret named HF_TOKEN.")

        metadata = self.build_metadata(config.sid, username, config.gpu_tier)
        script_source = self.generate_server_script(config)

        # Run from a TUI tab, this command owns the kernel: stopping the tab deletes it. From a shell it outlives us.
        owned = os.environ.get("MODSERVE_CANCEL_ON_EXIT") == "1"
        pushing, asked_to_stop = True, False

        def _cancel_and_exit() -> None:
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            self.cancel(config.sid)
            raise SystemExit(143)

        def _on_stop(sig: int, frame: Any) -> None:
            nonlocal asked_to_stop
            del sig, frame
            if pushing:  # cancel only once the kernel exists
                asked_to_stop = True
                return
            _cancel_and_exit()

        previous = {
            getattr(signal, n): signal.getsignal(getattr(signal, n))
            for n in ("SIGTERM", "SIGHUP") if owned and hasattr(signal, n)
        }
        for sig in previous:
            signal.signal(sig, _on_stop)

        try:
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

            pushing = False
            if asked_to_stop:
                _cancel_and_exit()
            self.invalidate()  # quota changed
            kernel_url = f"https://www.kaggle.com/code/{username}/modserve-{config.sid}"
            print(f"  Kernel URL: {kernel_url}")
            # same output shape as Modal/Colab: the endpoint, once the tunnel is up
            public = self._wait_for_public_url(f"{username}/modserve-{config.sid}")
            if not public and self._kernel_failed(f"{username}/modserve-{config.sid}"):
                print(f"  The Kaggle kernel failed. See: kaggle kernels logs {username}/modserve-{config.sid}")
                return 1
            from src.local_sessions import save_local_session

            save_local_session(config.sid, {  # the kernel keeps running after this command: no pid, expires with its timeout
                "provider": "kaggle", "model_id": config.model_id, "gpu": config.gpu_tier, "timeout": config.timeout_secs,
                "ctx_size": config.ctx_size, "api_key": config.api_key, "url": public, "suffix": "",
            })
            if public:
                print(f"  URL:  {public}")
                print(f"  API:  {public}/v1/chat/completions")
            else:
                print("  Endpoint not ready yet (the first llama.cpp build can take ~10 min).")
                print(f"  Follow it with: kaggle kernels logs -f {username}/modserve-{config.sid}")
            print(f"  Open in browser: modserve open --provider kaggle --session {config.sid}")
            return 0
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def _kernel_failed(self, ref: str) -> bool:
        cli = self.info.find_cli()
        if not cli:
            return False
        try:
            res = subprocess.run([cli, "kernels", "status", ref], capture_output=True, text=True, timeout=20, env=self._cli_env())
        except (OSError, subprocess.SubprocessError):
            return False
        return res.returncode == 0 and "error" in res.stdout.lower().replace(ref.lower(), "")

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
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                pass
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
        done = subprocess.run(  # captured: a closed pipe must not abort the delete
            [self.info.find_cli() or "kaggle", "kernels", "delete", f"{username}/modserve-{sid}", "-y"],
            env=self._cli_env(), capture_output=True, text=True,
        )
        with contextlib.suppress(OSError):
            print(f"{getattr(done, 'stdout', '') or ''}{getattr(done, 'stderr', '') or ''}", end="", flush=True)
        self.invalidate()
        from src.local_sessions import remove_local_session

        remove_local_session(sid)  # the kernel is gone: status-line / up --reuse must not point at its dead tunnel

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
