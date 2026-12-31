from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

from . import ProviderInfo, load_config, machine_tier
from .binary_cache import BINARY_CACHE_SNIPPET, fork_for_model
from .remote_common import REMOTE_COMMON_SNIPPET

# Colab CLI supports: T4, L4, G4, H100, A100 (and CPU when omitted).
COLAB_GPU_TIERS: dict[str, dict[str, Any]] = {
    name: machine_tier(name, cu_per_hour=cu)
    for name, cu in (("CPU", 0.1), ("T4", 1.6), ("L4", 4.0), ("G4", 4.0), ("A100", 10.0), ("H100", 13.0))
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
    supports_gpu_fallback=True,
    uses_docker_image=False,
    pip_package="google-colab-cli",
    version_args=("version",),
    login_cmd=("colab", "usage"),  # triggers Google OAuth on first call
)

_COLAB_SERVER_SCRIPT_TEMPLATE = """\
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

CONFIG = json.loads({config_json})
TAG = "colab"

def _find_or_install_llama_server():
    candidate = "/usr/local/bin/llama-server"
    existing = reusable_binary(candidate)
    if existing:
        return existing
    cached = resolve_prebuilt(candidate)
    if cached:
        return cached
    print("[colab] llama-server not found; building llama.cpp from source (first run only, ~20 min on free Colab)...", flush=True)
    built = _build_llama_server(candidate)
    stamp_binary_fork(built)
    publish_cached_binary(built)
    return built

def _sh(cmd, **kw):
    _bc_run(cmd, **kw)

{binary_cache}
{remote_common}

def _build_llama_server(target):
    fork, cap, cuda, _name = bc_key()
    repo, ref = _FORKS[fork]
    src = "/content/llama.cpp-src"
    subprocess.run(["rm", "-rf", src], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "cmake", "ninja-build", "libcurl4-openssl-dev"], check=False)
    _sh(["git", "clone", "--depth", "1", "--branch", ref, repo, src])
    # Static ggml/llama so the single binary can be copied/cached without its .so files.
    args = ["cmake", "-S", src, "-B", src + "/build", "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_CURL=ON", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"]
    if shutil.which("ninja"):
        args += ["-G", "Ninja"]
    if cuda != "none":
        args.append("-DGGML_CUDA=ON")
        if cap:
            args.append("-DCMAKE_CUDA_ARCHITECTURES=" + cap)
    _sh(args)
    _sh(["cmake", "--build", src + "/build", "--config", "Release", "--target", "llama-server", "-j", str(os.cpu_count() or 2)],
        env=dict(os.environ, PYTHONUNBUFFERED="1"))
    _sh(["install", "-m755", src + "/build/bin/llama-server", target])
    print("[colab] llama-server built: " + target, flush=True)
    return target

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
    path = _download_gguf(model, gguf, token)
    print(f"[colab] Ready: {{path}}", flush=True)
    return path

def main():
    _ensure_packages()
    binary = _find_or_install_llama_server()
    model = _resolve_model(CONFIG)
    serve("colab", binary, model, CONFIG, os.environ.get("MODSERVE_API_KEY", ""))

if __name__ == "__main__":
    main()
"""


_CAPACITY_RETRY_SECONDS = 30


def _last_error_line(stderr: str) -> str:
    """The `colab` CLI prints a screen-long traceback; its last line says what happened."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    found = next((line for line in reversed(lines) if "Error" in line), lines[-1] if lines else "")
    return "  colab: " + re.sub(r"\?\S*?(?=:?\s|$)", "", found)


def _run_streaming(cmd: list[str], on_line: Any) -> int:
    """Run `cmd` showing its output as usual while letting `on_line` watch it (e.g. for the tunnel URL)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            on_line(line)
        return proc.wait()
    except BaseException:  # Ctrl+C or the SIGTERM handler's SystemExit: `colab exec` must not outlive us
        proc.terminate()
        raise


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

    def is_authenticated(self) -> bool:
        return True  # google-colab-cli manages OAuth2/ADC on first call

    def balance(self) -> dict[str, str]:
        from src.preflight import colab_balance

        balance = colab_balance()
        return {"balance": f"{balance:.2f} CU"} if balance is not None else {}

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

    def publish_binary(self, sid: str, repo: str, token: str, fork: str = "upstream") -> int:
        """Pack the llama-server compiled in a LIVE session and publish it to the binary cache (HF repo).
        The token travels inside a 0600 temporary script, never as a command-line argument."""
        if not self.ensure_auth():
            return 1
        secrets_env = {"HF_TOKEN": token} if token else {}
        config = {"ctk": "turbo4" if fork == "turbo" else "q8_0", "bin_repo": repo, "fork": fork if fork in ("upstream", "turbo", "dory") else ""}
        script = (
            f"import os\nos.environ.update({secrets_env!r})\nimport shutil, subprocess\nCONFIG = {config!r}\nTAG = 'colab'\n"
            + BINARY_CACHE_SNIPPET
            + "\nif not os.path.isfile('/usr/local/bin/llama-server'):\n    raise SystemExit('no llama-server in /usr/local/bin: build one first')\n"
            + "with open('/usr/local/bin/llama-server', 'rb') as _f:\n    _magic = _f.read(4)\n"
            + "if _magic != b'\\x7fELF':\n    raise SystemExit('/usr/local/bin/llama-server is a wrapper (official release), not a build: nothing to publish')\n"
            + "publish_cached_binary('/usr/local/bin/llama-server')\n"
        )
        fd, path = tempfile.mkstemp(prefix="modserve_publish_", suffix=".py")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(script)
            return subprocess.run(self.build_exec_cmd(sid, path, timeout=900)).returncode
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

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
            "pre_start": getattr(config, "pre_start", ""),
            "post_start": getattr(config, "post_start", ""),
            "provider": "colab",
            "timeout": config.timeout_secs,
            "fork": fork_for_model(config.model_id),
            "bin_repo": os.environ.get("MODSERVE_BIN_REPO") or str(load_config().get("bin_repo") or ""),
            "llama_build": os.environ.get("MODSERVE_LLAMA_BUILD") or str(load_config().get("llama_build") or ""),
        }
        return _COLAB_SERVER_SCRIPT_TEMPLATE.format(
            config_json=repr(json.dumps(payload)), binary_cache=BINARY_CACHE_SNIPPET, remote_common=REMOTE_COMMON_SNIPPET
        )

    def _colab_sessions_file(self) -> Any:
        import pathlib

        override = os.environ.get("MODSERVE_COLAB_SESSIONS_PATH")
        if override:
            return pathlib.Path(override)
        return pathlib.Path.home() / ".config" / "colab-cli" / "sessions.json"

    def _tracked_colab_sessions(self) -> list[str]:
        path = self._colab_sessions_file()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return [str(k) for k in data.keys()] if isinstance(data, dict) else []
        except (OSError, ValueError):
            return []

    def _stop_owner(self, record: dict[str, Any], wait: float = 90.0) -> None:
        """End the `modserve run` that owns a session, and wait: left alive, its own `colab stop` could hit a
        new session with the same name."""
        from src.local_sessions import _alive

        pid = int(record.get("pid") or 0)
        started = str(record.get("pid_started") or "")
        if not pid or pid == os.getpid():
            return
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        for sig, timeout in ((signal.SIGTERM, wait), (sigkill, min(wait, 10.0))):
            if not _alive(pid, started):
                return
            with contextlib.suppress(OSError):
                os.kill(pid, sig)
            deadline = time.time() + timeout
            while time.time() < deadline and _alive(pid, started):
                time.sleep(0.5)

    def _stop_all_sessions(self) -> None:
        """Colab allows one session at a time: release every other one (tabs, other terminals, manual `colab new`)."""
        from src.local_sessions import load_local_sessions, remove_local_session

        owned = {sid: rec for sid, rec in load_local_sessions().items() if rec.get("provider") == "colab"}
        for sid, record in owned.items():
            print(f"  Closing the running session '{sid}' (Colab allows one at a time)...", flush=True)
            self._stop_owner(record)
            remove_local_session(sid)
        if not self._tracked_colab_sessions():
            return
        # `colab sessions` drops entries the server no longer has; `colab stop` on one of those crashes (404).
        subprocess.run(["colab", "sessions"], capture_output=True, timeout=60, check=False)
        for sid in self._tracked_colab_sessions():
            print(f"  Stopping Colab session '{sid}'...", flush=True)
            try:
                subprocess.run(["colab", "stop", "-s", sid], timeout=60, check=False)
            except (subprocess.TimeoutExpired, OSError) as exc:
                print(f"  Warning: failed to stop Colab session '{sid}' ({exc}).", flush=True)

    def _report_account(self) -> None:
        """What `colab usage` and `colab sessions` say, so a failed launch does not send the user to run them."""
        from src.preflight import colab_balance

        balance = colab_balance()
        if balance is not None:
            print(f"  Compute units left: {balance:.1f}" + (" (only the free T4 quota is available)" if balance <= 0 else ""))
        try:
            done = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            return
        listing = (done.stdout or "").strip()
        if listing:
            print("  Colab sessions:\n    " + listing.replace("\n", "\n    "))
        print("  Close any Colab tab open in the browser and try again later, or use another provider.")

    def _create_session(
        self, config: Any, gpus: list[str], detach: dict[str, Any], interrupted: Callable[[], bool],
    ) -> tuple[Any, list[str]]:
        """`colab new` until Google assigns one of `gpus`: each round asks for all of them in turn, and rounds repeat
        for `config.capacity_wait` seconds. Returns the last result and the GPUs asked for, the last one being its GPU."""
        tried: list[str] = []
        deadline = time.time() + getattr(config, "capacity_wait", 0)
        while True:
            for position, gpu in enumerate(gpus):
                new_cmd = self.build_new_cmd(config.sid, gpu)
                print(f"  Creating Colab session '{config.sid}' ({gpu})...")
                print(f"  $ {' '.join(shlex.quote(p) for p in new_cmd)}", flush=True)
                created = subprocess.run(new_cmd, stderr=subprocess.PIPE, text=True, **detach)
                if gpu in tried:
                    tried.remove(gpu)
                tried.append(gpu)
                errors = str(getattr(created, "stderr", None) or "")
                no_capacity = created.returncode != 0 and "Service Unavailable" in errors
                if errors:
                    print(_last_error_line(errors) if created.returncode else errors, flush=True)
                if interrupted() or not no_capacity:
                    return created, tried
                if position + 1 < len(gpus):
                    print(f"  No {gpu} available; falling back to {gpus[position + 1]}.", flush=True)
            if time.time() >= deadline:
                return created, tried
            print(f"  Google has no {' / '.join(gpus)} right now; trying again in {_CAPACITY_RETRY_SECONDS}s (Ctrl+C to stop).", flush=True)
            for _ in range(_CAPACITY_RETRY_SECONDS):
                if interrupted():
                    return created, tried
                time.sleep(1)

    def run(self, config: Any, keep_alive: bool = False) -> int:
        if not self.ensure_auth():
            return 1
        if keep_alive:
            print("  --keep-alive is not yet supported on Google Colab (colab exec runs synchronously).")
            print("  Use Modal for detached/persistent sessions: modserve run --provider modal --keep-alive ...")
            return 1

        from src.local_sessions import remove_local_session, save_local_session, update_local_session

        self._stop_all_sessions()
        record = {
            "provider": "colab", "model_id": config.model_id, "gpu": config.gpu_tier, "timeout": config.timeout_secs,
            "ctx_size": config.ctx_size, "api_key": config.api_key, "pid": os.getpid(), "url": "", "suffix": "",
        }
        # Registered before `colab new`, so a parallel launch never takes this session for an orphan.
        save_local_session(config.sid, record)
        stopped = False
        creating = True
        pending_signal = 0

        def _stop_session() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            for sig in previous:  # a second signal (terminal closed + tab stopped) must not abort the stop
                signal.signal(sig, signal.SIG_IGN)
            with contextlib.suppress(OSError):
                print(f"  Stopping Colab session '{config.sid}'...", flush=True)
            try:
                # Captured: `colab stop` prints before it releases the VM, so a closed pipe would abort it halfway.
                done = subprocess.run(
                    ["colab", "stop", "-s", config.sid],
                    capture_output=True,
                    text=True,
                    start_new_session=True,
                    timeout=60,
                )
                with contextlib.suppress(OSError):
                    print(f"{getattr(done, 'stdout', '') or ''}{getattr(done, 'stderr', '') or ''}", end="", flush=True)
            except (subprocess.TimeoutExpired, OSError) as exc:
                with contextlib.suppress(OSError):
                    print(f"  Warning: failed to stop Colab session '{config.sid}' ({exc}).", flush=True)
            remove_local_session(config.sid)

        def _handle_term(sig: int, frame: Any) -> None:
            nonlocal pending_signal
            del frame
            if creating:  # aborting `colab new` halfway could leave a VM that nothing knows about
                pending_signal = sig
                return
            _stop_session()
            raise SystemExit(143)

        # In place before `colab new`: closing the tab or the program at any point must release the VM.
        names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
        previous = {getattr(signal, n): signal.getsignal(getattr(signal, n)) for n in names}
        for sig in previous:
            signal.signal(sig, _handle_term)

        def _restore_signals() -> None:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

        session_created = False
        script_path: str | None = None
        try:
            # `colab new` ignores a closing terminal: killed halfway, it could leave a VM it never recorded.
            hup = getattr(signal, "SIGHUP", None)
            detach = {"preexec_fn": lambda: signal.signal(hup, signal.SIG_IGN)} if hup else {}
            gpus = [config.gpu_tier, *getattr(config, "fallback_gpus", ())]
            created, tried = self._create_session(config, gpus, detach, interrupted=lambda: bool(pending_signal))
            gpu = tried[-1]
            creating = False
            if pending_signal:
                _stop_session()
                return 143
            if created.returncode != 0:
                remove_local_session(config.sid)
                print("  Failed to create Colab session.")
                print(f"  Google did not assign a GPU ({', '.join(tried)}): no capacity/quota right now, or a session is open in the browser.")
                self._report_account()
                return created.returncode
            session_created = True
            if gpu != config.gpu_tier:
                rate = COLAB_GPU_TIERS.get(gpu, {}).get("cu_per_hour", 0)
                print(f"  Running on {gpu} instead of {config.gpu_tier} (~{rate:.1f} CUs/h).", flush=True)
                update_local_session(config.sid, gpu=gpu)

            script_source = self.generate_server_script(config)
            fd, script_path = tempfile.mkstemp(prefix="modserve_colab_", suffix=".py")
            if signal.SIGINT in previous:
                signal.signal(signal.SIGINT, previous[signal.SIGINT])
            # Secrets travel inside the (0600, deleted afterwards) script file, not as `--env K=V` arguments:
            # argv is readable by every local user through `ps` for the whole session.
            secrets_env = {k: v for k, v in (("HF_TOKEN", config.hf_token), ("MODSERVE_API_KEY", config.api_key)) if v}
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                if secrets_env:
                    fh.write(f"import os\nos.environ.update({secrets_env!r})\n")
                fh.write(script_source)

            exec_env: dict[str, str] = {}
            exec_cmd = self.build_exec_cmd(config.sid, script_path, timeout=0, env=exec_env)
            print(f"  Launching server on Colab session '{config.sid}'...")
            print(f"  Open notebook UI anytime: modserve open --provider colab --session {config.sid}")
            remote_failed = False

            def _on_line(line: str) -> None:
                nonlocal remote_failed
                match = re.search(r"https://[A-Za-z0-9-]+\.trycloudflare\.com", line)
                if match:
                    # the remote deadline starts now, not before the VM was built
                    update_local_session(config.sid, url=match.group(0), started_at=time.time())
                if "[colab] llama-server exited early" in line or "[colab] ERROR:" in line:
                    remote_failed = True

            try:
                rc = _run_streaming(exec_cmd, _on_line)
                return rc or (1 if remote_failed else 0)
            except KeyboardInterrupt:
                print("\n  Interrupted.")
                return 0
            finally:
                remove_local_session(config.sid)
                _stop_session()
        finally:
            if session_created or pending_signal:
                _stop_session()  # covers a failure before the server script even ran
            else:
                remove_local_session(config.sid)
            _restore_signals()
            if script_path:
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
        from src.local_sessions import remove_local_session

        remove_local_session(sid)

    def open(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["colab", "url", "-s", sid, "--open"])

    def usage(self) -> None:
        if not self.ensure_auth():
            return
        subprocess.run(["colab", "usage"])
