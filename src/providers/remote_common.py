"""Remote-side code shared by the Colab and Kaggle server scripts (one copy, injected into both templates).

Plain Python source (no str.format escaping): each template inserts it where its `binary cache` snippet goes.
Needs the template's own imports plus `start_server` / `server_started` from `binary_cache.BINARY_CACHE_SNIPPET`.
"""
import inspect

from .hooks import hook_values, run_hook

REMOTE_COMMON_SNIPPET = r'''
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request


def _ensure_packages():
    """huggingface-hub + hf-xet: pip only when one is missing (a reused VM or a recent Colab image has them)."""
    os.environ.setdefault("HF_XET_ENABLE", "1")
    os.environ.setdefault("HF_HUB_ENABLE_XET", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    import importlib.util
    if all(importlib.util.find_spec(m) for m in ("huggingface_hub", "hf_xet")):
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface-hub", "hf-xet"], check=True)


def _download_gguf(model, gguf, token):
    # hf-xet download of one GGUF; split files (-00001-of-0000N.gguf) need every shard fetched first
    import re as _re
    from huggingface_hub import hf_hub_download
    m = _re.match(r"^(.*)-([0-9]{5})-of-([0-9]{5})[.]gguf$", gguf, _re.IGNORECASE)
    if m:
        from huggingface_hub import list_repo_files
        stem, total = m.group(1), m.group(3)
        pat = _re.compile(_re.escape(stem) + r"-[0-9]{5}-of-" + _re.escape(total) + r"[.]gguf", _re.IGNORECASE)
        for name in sorted(list_repo_files(model, token=token)):
            if name != gguf and pat.fullmatch(name):  # exactly this shard set, not another quant that shares a prefix
                hf_hub_download(model, filename=name, token=token)
    return hf_hub_download(model, filename=gguf, token=token)


def _draft_args(spec):
    if spec.lower().endswith(".gguf") and ":" in spec:
        repo, fname = spec.rsplit(":", 1)
        try:
            from huggingface_hub import hf_hub_download
            return ["-md", hf_hub_download(repo, filename=fname, token=os.environ.get("HF_TOKEN") or None)]
        except Exception as exc:
            print("[draft] could not fetch " + spec + " (" + type(exc).__name__ + ")", flush=True)
    return ["-hfd", spec]


_OPTIONAL_FLAGS_WITH_VALUE = ("--spec-type", "--spec-draft-n-max", "--cache-reuse", "--cache-ram")
_OPTIONAL_BOOL_FLAGS = ("--cache-idle-slots", "--kv-unified")


def _filter_supported_flags(binary, cmd):
    """Drop optional newer llama-server flags that an older/forked binary does not understand (fail-open)."""
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        return cmd
    try:
        out = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=10)
        help_text = (out.stdout or "") + "\n" + (out.stderr or "")
    except Exception:
        return cmd
    if "--ctx-size" not in help_text:  # unexpected --help output: do not guess
        return cmd
    unsupported = {f for f in (*_OPTIONAL_FLAGS_WITH_VALUE, *_OPTIONAL_BOOL_FLAGS) if f not in help_text}
    if not unsupported:
        return cmd
    cleaned = []
    skip_next = False
    for i, token in enumerate(cmd):
        if skip_next:
            skip_next = False
            continue
        if token in unsupported:
            if token in _OPTIONAL_FLAGS_WITH_VALUE and i + 1 < len(cmd) and not cmd[i + 1].startswith("-"):
                skip_next = True
            continue
        cleaned.append(token)
    return cleaned


def _build_llama_cmd(binary, model, cfg, api_key=""):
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
        "--cache-reuse", "256",
    ]
    if is_local or model.startswith("hf://"):
        cmd += ["--model", model]
    else:
        cmd += ["-hf", model]
    if cfg.get("dflash_model"):
        cmd += _draft_args(cfg["dflash_model"]) + ["--spec-draft-n-max", str(cfg["spec_draft_n_max"])]
    if cfg.get("spec_type"):
        cmd += ["--spec-type", cfg["spec_type"]]
    if api_key:
        cmd += ["--api-key", api_key]
    cmd = _filter_supported_flags(binary, cmd)
    cmd += shlex.split(cfg.get("extra_args", ""))
    return cmd


def _ensure_cloudflared():
    import hashlib
    import json
    import platform
    import tempfile
    cf = shutil.which("cloudflared")
    if cf and os.path.isfile(cf) and os.access(cf, os.X_OK):
        return cf
    for dest in ("/usr/local/bin/cloudflared", "/tmp/cloudflared"):
        if os.path.isfile(dest) and os.access(dest, os.X_OK):
            return dest
    machine = platform.machine().lower()
    asset_name = "cloudflared-linux-arm64" if machine in ("aarch64", "arm64") else "cloudflared-linux-amd64"
    api_url = "https://api.github.com/repos/cloudflare/cloudflared/releases/latest"
    dl_prefix = "https://github.com/cloudflare/cloudflared/releases/download/"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "modserve", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read())
        assets = {a.get("name"): a for a in release.get("assets", [])}
        asset = assets.get(asset_name) or {}
        url = str(asset.get("browser_download_url", ""))
        digest = str(asset.get("digest", ""))
        if not url.startswith(dl_prefix) or not digest.startswith("sha256:"):
            raise RuntimeError("cloudflared release asset without a checkable sha256")
        want = digest.split(":", 1)[1].lower()
        if len(want) != 64 or not all(c in "0123456789abcdef" for c in want):
            raise RuntimeError("invalid cloudflared sha256 digest")
    except Exception:
        return None
    for dest in ("/usr/local/bin/cloudflared", "/tmp/cloudflared"):
        parent = os.path.dirname(dest)
        if not os.access(parent, os.W_OK):
            continue
        try:
            fd, tmp = tempfile.mkstemp(dir=parent, prefix=".cloudflared-")
            os.close(fd)
        except OSError:
            continue
        try:
            h = hashlib.sha256()
            dl_req = urllib.request.Request(url, headers={"User-Agent": "modserve"})
            with urllib.request.urlopen(dl_req, timeout=60) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    out.write(chunk)
            if h.hexdigest() != want:
                print("[cloudflared] sha256 mismatch for " + asset_name, flush=True)
                os.unlink(tmp)
                return None
            os.chmod(tmp, 0o755)
            os.replace(tmp, dest)
            return dest
        except Exception:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            continue
    return None


def _terminate_proc(proc, timeout=5):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            pass
    except OSError:
        pass


def _start_cloudflared_once(cf, port):
    proc = subprocess.Popen(
        [cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    # A reader thread feeds the lines: `readline()` on the pipe would block past the deadline
    # if cloudflared prints nothing (or a partial line). Lines are discarded once we stop waiting.
    import queue
    lines = queue.Queue()
    quiet = threading.Event()

    def _pump():
        try:
            for line in proc.stdout or ():
                if not quiet.is_set():
                    lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    threading.Thread(target=_pump, daemon=True).start()
    deadline = time.time() + 30
    url = None
    while time.time() < deadline and proc.poll() is None:
        try:
            line = lines.get(timeout=min(0.5, max(0.05, deadline - time.time())))
        except queue.Empty:
            continue
        if line is None:
            break
        match = re.search(r"https://[A-Za-z0-9-]+\.trycloudflare\.com", line)
        if match:
            url = match.group(0)
            break
    quiet.set()
    if not url and proc.poll() is None:
        _terminate_proc(proc)
    return (proc, url) if url else (None, None)


def _start_cloudflared(port):
    cf = _ensure_cloudflared()
    if not cf:
        return None, None
    for attempt in range(2):  # Quick Tunnels occasionally hit a transient Cloudflare 502 on the first try
        proc, url = _start_cloudflared_once(cf, port)
        if url:
            return proc, url
        if attempt == 0:
            time.sleep(2)
    return None, None


def _wait_health(port, server=None, timeout=900, tag=""):
    started = time.time()
    last_note = started
    deadline = started + timeout
    while time.time() < deadline:
        if server is not None and server.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            now = time.time()
            if tag and now - last_note >= 60:
                last_note = now
                print(f"[{tag}] Still loading model into VRAM ({int(now - started)}s elapsed)...", flush=True)
            time.sleep(2)
    return False


def _cleanup_stale_servers():
    """Reclaim GPU VRAM / tunnel processes left behind if an earlier exec on this VM was interrupted."""
    for name in ("llama-server", "cloudflared"):
        try:
            res = subprocess.run(["pkill", "-TERM", "-x", name], capture_output=True, timeout=3, check=False)
            if res.returncode == 0:
                time.sleep(1)
                subprocess.run(["pkill", "-KILL", "-x", name], capture_output=True, timeout=3, check=False)
        except Exception:
            pass


def _port_free(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return False  # occupied (e.g. Google Colab's own notebook runtime listens on 8080)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
            s.listen(1)
        return True
    except OSError:
        return False


def _pick_port(preferred):
    import socket
    if _port_free(preferred):
        return preferred
    for candidate in range(18080, 18100):
        if _port_free(candidate):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _redact_cmd(cmd):
    safe = []
    redact_next = False
    for token in cmd:
        if redact_next:
            safe.append("<redacted>")
            redact_next = False
        elif token == "--api-key":
            safe.append(token)
            redact_next = True
        elif token.startswith("--api-key="):
            safe.append("--api-key=<redacted>")
        else:
            safe.append(token)
    return safe


def _hook_values(model, cfg, api_key):
    return hook_values(cfg.get("provider", ""), cfg.get("model", "") or model, cfg["port"], api_key)


def serve(tag, binary, model, cfg, api_key=""):
    """Start llama-server, wait for health, open the tunnel, then keep it up until the timeout."""
    _cleanup_stale_servers()
    port = _pick_port(int(cfg["port"]))
    if port != int(cfg["port"]):
        print(f"[{tag}] Port {cfg['port']} is already in use on this VM; using port {port}", flush=True)
        cfg = {**cfg, "port": port}
    cmd = _build_llama_cmd(binary, model, cfg, api_key)
    if cfg.get("pre_start") and not run_hook("pre_start", cfg["pre_start"], _hook_values(model, cfg, api_key)):
        sys.exit(1)
    safe = _redact_cmd(cmd)
    print(f"[{tag}] Starting: {safe}", flush=True)
    server = start_server(cmd)
    tunnel = None
    try:
        if _wait_health(cfg["port"], server=server, tag=tag):
            server_started(server, False)
            print(f"[{tag}] llama-server ready on port {cfg['port']}", flush=True)
            if cfg.get("post_start"):  # user hook; a failure only shows in the log
                args = ("post_start", cfg["post_start"], _hook_values(model, cfg, api_key))
                threading.Thread(target=run_hook, args=args, daemon=True).start()
        elif server.poll() is not None:
            print(f"[{tag}] llama-server exited early with code {server.returncode}", flush=True)
            server_started(server, True)
            sys.exit(server.returncode or 1)
        else:
            server_started(server, True)
            print(f"[{tag}] ERROR: llama-server health check timed out; aborting before opening tunnel", flush=True)
            sys.exit(1)
        tunnel, public_url = _start_cloudflared(cfg["port"])
        if public_url:
            print(f"[{tag}] Public URL: {public_url}", flush=True)
            print(f"[{tag}] OpenAI API: {public_url}/v1/chat/completions", flush=True)
        else:
            print(f"[{tag}] ERROR: cloudflared tunnel could not open a public URL (VM localhost:{cfg['port']} is not reachable externally)", flush=True)
            sys.exit(1)
        deadline = time.time() + cfg["timeout"]
        while time.time() < deadline and server.poll() is None:
            time.sleep(5)
        if server.poll() is not None and time.time() < deadline:
            print(f"[{tag}] ERROR: llama-server crashed during session with code {server.returncode}", flush=True)
            server_started(server, True)
            sys.exit(server.returncode or 1)
    finally:
        _terminate_proc(tunnel)
        _terminate_proc(server)
'''

# Shared with the Modal container: inject the source instead of keeping a copy.
REMOTE_COMMON_SNIPPET += "".join("\n\n" + inspect.getsource(f) for f in (hook_values, run_hook))
