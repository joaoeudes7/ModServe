from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from typing import Any

import modal

try:
    from engines import ENGINES, get_engine
except ImportError:
    from src.engines import ENGINES, get_engine  # type: ignore[import-not-found]  # noqa: F401  (ENGINES re-exported for tests)

from src.providers.hooks import hook_values, run_hook

# MODERVE_SUFFIX is a legacy typo, still read so existing deploys keep working.
_SUFFIX = os.environ.get("MODSERVE_SUFFIX") or os.environ.get("MODERVE_SUFFIX", "")
app = modal.App(f"llm-{_SUFFIX}" if _SUFFIX else "llm")
engine = get_engine()  # build time: MODSERVE_ENGINE env (selected by the CLI)
sessions = modal.Dict.from_name("llm-sessions", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
kv_vol = modal.Volume.from_name("kv-cache", create_if_missing=True)
_target = os.environ.get("MODSERVE_TARGET_CLASS", "")

_INTERNAL_PORT = 9090
_BOOT = time.time()  # container start, for the phase timings printed to the log
_HEARTBEAT = 30
_KILL_GRACE = 5
_SERVER_READY_TIMEOUT = 120
_SERVER_STARTUP_LIMIT = 1500  # model download + load can take minutes; give up only after this
_SERVER_PROC: "subprocess.Popen | None" = None
_SLOT_API_KEY: str = ""
_SERVER_READY_INTERVAL = 2
_MAX_CONCURRENT_INPUTS = 2
_KV_SAVE_IDLE = 60  # seconds without a chat request before the slot is written to the Volume
_SLOT_API_TIMEOUT = 120  # KV cache slot save/restore moves gigabytes on a Volume

_KV_SLOT_PATH = os.environ.get("MODSERVE_SLOT_PATH", "/kv-cache")
# Max age of a slot before it is considered stale and removed (not updated
# within this window). Pruned on container startup for the serving model.
_KV_SLOT_TTL_SECONDS = int(os.environ.get("MODSERVE_SLOT_TTL", "14400"))

_DEV_SESSION = "MODSERVE_SESSION"
_DEV_MODEL = "MODSERVE_MODEL_ID"
_DEV_HF = "MODSERVE_HF_TOKEN"
_DEV_KEY = "MODSERVE_API_KEY"
_DEV_TIMEOUT = "MODSERVE_TIMEOUT"
_DEV_GGUF = "MODSERVE_GGUF_FILENAME"
_DEV_CTX = "MODSERVE_CTX_SIZE"
_DEV_CTK = "MODSERVE_CTK"
_DEV_CTV = "MODSERVE_CTV"
_DEV_SIFT = "MODSERVE_SIFT"
_DEV_BATCH = "MODSERVE_BATCH_SIZE"
_DEFAULT_BATCH_SIZE = 8192
_DEV_UBATCH = "MODSERVE_UBATCH_SIZE"
_DEFAULT_UBATCH_SIZE = 2048
_DEV_NGL = "MODSERVE_NGL"
_DEV_DFLASH = "MODSERVE_DFLASH_MODEL"
_DEV_SPEC_TYPE = "MODSERVE_SPEC_TYPE"
_DEV_SPEC_DRAFT_N_MAX = "MODSERVE_SPEC_DRAFT_N_MAX"
_DEV_EXTRA_ARGS = "MODSERVE_EXTRA_ARGS"


def _get_session_dict(key: str) -> dict[str, Any]:
    """Read a session record from the Modal Dict with retries for transient errors."""
    for attempt in range(3):  # a transient Dict error must not silently drop session config
        try:
            return sessions.get(key, {})
        except Exception:
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    return {}


def _runtime_engine():
    """Engine for this container: env (dev) or the session record (deployed)."""
    key = os.environ.get(_DEV_SESSION, "current")
    sc = _get_session_dict(key)
    return get_engine(
        os.environ.get("MODSERVE_ENGINE", "") or sc.get("engine", ""),
        cmd=os.environ.get("MODSERVE_ENGINE_CMD", "") or sc.get("engine_cmd", ""),
        health_path=os.environ.get("MODSERVE_ENGINE_HEALTH", "") or sc.get("engine_health", ""),
    )


def _parse_sift_flag(sc: dict[str, Any]) -> bool:
    raw_env = os.environ.get(_DEV_SIFT)
    if raw_env is not None:
        return raw_env.strip().lower() not in ("0", "false", "no", "off", "")
    val = sc.get("sift", sc.get("headroom", True))
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() not in ("0", "false", "no", "off", "")


def _config() -> dict[str, Any]:
    key = os.environ.get(_DEV_SESSION, "current")
    sc = _get_session_dict(key)
    return {
        "hf": os.environ.get(_DEV_HF, sc.get("hf_token", "")),
        "key": os.environ.get(_DEV_KEY, sc.get("api_key", "")),
        "timeout": int(os.environ.get(_DEV_TIMEOUT, sc.get("timeout", 14400))),
        "gguf": os.environ.get(_DEV_GGUF, sc.get("gguf_filename", "")),
        "ctx": int(os.environ.get(_DEV_CTX, sc.get("ctx_size", 220000))),
        "ctk": os.environ.get(_DEV_CTK, sc.get("ctk", "turbo4")),
        "ctv": os.environ.get(_DEV_CTV, sc.get("ctv", "turbo4")),
        "model": os.environ.get(_DEV_MODEL, sc.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct")),
        "sift": _parse_sift_flag(sc),
        "batch": int(os.environ.get(_DEV_BATCH, sc.get("batch_size", _DEFAULT_BATCH_SIZE))),
        "ubatch": int(os.environ.get(_DEV_UBATCH, sc.get("ubatch_size", _DEFAULT_UBATCH_SIZE))),
        "ngl": int(os.environ.get(_DEV_NGL, sc.get("ngl", 999))),
        "dflash": os.environ.get(_DEV_DFLASH, sc.get("dflash_model", "")),
        "spec_type": os.environ.get(_DEV_SPEC_TYPE, sc.get("spec_type", "ngram-mod")),
        "extra_args": os.environ.get(_DEV_EXTRA_ARGS, sc.get("extra_args", "")),
        "pre_start": sc.get("pre_start", ""),  # user hooks: resolved on the client, stored with the session
        "post_start": sc.get("post_start", ""),
        "binary": sc.get("binary", ""),
        "drop_flags": tuple(sc.get("drop_flags", ())),
        "spec_draft_n_max": int(os.environ.get(_DEV_SPEC_DRAFT_N_MAX, sc.get("spec_draft_n_max", 7))),
    }


def _modal_hook_values(c: dict[str, Any]) -> dict[str, str]:
    return hook_values("modal", c["model"], _INTERNAL_PORT, c["key"])


def _kill_children() -> None:
    pid = os.getpid()
    try:
        subprocess.run(["pkill", "-TERM", "-P", str(pid)], capture_output=True, timeout=3)
    except Exception:
        pass
    time.sleep(_KILL_GRACE)
    try:
        subprocess.run(["pkill", "-KILL", "-P", str(pid)], capture_output=True, timeout=3)
    except Exception:
        pass


def _kill_all() -> None:
    pid = os.getpid()
    _kill_children()
    os.kill(pid, signal.SIGTERM)
    time.sleep(_KILL_GRACE)
    os.kill(pid, signal.SIGKILL)


def _download_gguf(model, gguf, token):
    """Download one GGUF (all shards of a split file first); shared implementation in gguf_files."""
    try:
        from gguf_files import download_gguf
    except ImportError:
        from src.gguf_files import download_gguf  # type: ignore[import-not-found]
    return download_gguf(model, gguf, token)


def _resolve_model(model: str, gguf: str, hf_token: str = "") -> str:
    if model.startswith(("/", ".", "~/", "hf://")) or not gguf:
        return model
    if not gguf.lower().endswith(".gguf"):
        return f"{model}:{gguf}"

    print(f"Downloading {model} ({gguf})", flush=True)
    path = _download_gguf(model, gguf, hf_token or None)
    print(f"Ready: {path}", flush=True)
    return path


def _serve() -> "KVSlotStore | None":
    key = os.environ.get(_DEV_SESSION, "current")
    c = _config()
    global _SLOT_API_KEY
    _SLOT_API_KEY = c["key"]

    if c["hf"]:
        os.environ["HF_TOKEN"] = c["hf"]
        os.environ["HUGGINGFACE_HUB_TOKEN"] = c["hf"]

    _t_model = time.time()
    model = _resolve_model(c["model"], c["gguf"], c["hf"])
    if model.split(":", 1)[0] == c["model"].split(":", 1)[0] and not model.endswith(".gguf") and not model.startswith(("/", ".", "~")):
        try:
            try:
                from compat import prefetch_hf_gguf
            except ImportError:
                from src.compat import prefetch_hf_gguf  # type: ignore[import-not-found]
            prefetch_hf_gguf(model, c["hf"] or None, log=lambda m: print(m, flush=True))
        except Exception as exc:  # never block startup on the optimisation
            print(f"[prefetch] unavailable ({type(exc).__name__})", flush=True)
    print(f"[timing] model resolved in {time.time() - _t_model:.0f}s (boot +{time.time() - _BOOT:.0f}s)", flush=True)

    rt_engine = _runtime_engine()
    slot_store: KVSlotStore | None = None
    if rt_engine.supports_kv_slots and (os.path.isdir(_KV_SLOT_PATH) or os.path.isdir(os.path.dirname(_KV_SLOT_PATH))):
        slot_store = KVSlotStore(_KV_SLOT_PATH, c["model"], key, ttl_seconds=_KV_SLOT_TTL_SECONDS, volume=kv_vol)
        slot_store.cleanup_stale()  # prune stale slots for this model on container start

    cmd = rt_engine.serve_cmd(model, c["key"], port=_INTERNAL_PORT, ctx_size=c["ctx"], ctk=c["ctk"], ctv=c["ctv"], batch_size=c["batch"], ubatch_size=c["ubatch"], ngl=c["ngl"], slot_save_path=_KV_SLOT_PATH if slot_store else "", dflash_model=c["dflash"], spec_type=c["spec_type"], spec_draft_n_max=c["spec_draft_n_max"], extra_args=c["extra_args"], binary=c.get("binary", ""), drop_flags=c.get("drop_flags", ()))
    redact_key = c["key"] if len(c["key"]) >= 8 else ""
    safe = [arg.replace(redact_key, "<redacted>") if redact_key else arg for arg in cmd]
    if "--api-key" in safe:
        idx = safe.index("--api-key")
        if idx + 1 < len(safe):
            safe[idx + 1] = "<redacted>"
    print(f"Starting: {safe}", flush=True)

    def _check_expiry():
        expires = time.time() + c["timeout"]
        while True:
            now = time.time()
            if now >= expires:
                _kill_all()
                break
            try:
                cfg = sessions.get(key, {})
                if cfg.get("cancelled"):
                    _kill_all()
                    break
                ext = cfg.get("extended_until", 0)
                if ext > expires:
                    expires = ext
                now = time.time()
                if now >= expires:
                    _kill_all()
                    break
                remaining = max(0, int(expires - now))
                # Re-read right before writing so concurrent CLI updates aren't clobbered.
                latest = dict(sessions.get(key, {}) or {})
                if latest.get("cancelled"):
                    _kill_all()
                    break
                latest_ext = latest.get("extended_until", 0)
                if latest_ext > expires:
                    expires = latest_ext
                    remaining = max(0, int(expires - now))
                latest["remaining_seconds"] = remaining
                latest["expires_at"] = expires  # `modserve extend` adds to this deadline
                sessions[key] = latest
            except Exception:
                pass
            time.sleep(min(_HEARTBEAT, max(0.1, expires - time.time())))
    threading.Thread(target=_check_expiry, daemon=True).start()

    global _SERVER_PROC
    if c.get("pre_start"):  # raises on failure: never start a server on a half-prepared container
        if not run_hook("pre_start", c["pre_start"], _modal_hook_values(c)):
            raise RuntimeError("pre_start failed")
    _SERVER_PROC = subprocess.Popen(cmd)
    return slot_store


# Modal containers do not inherit the launcher's shell: what the module needs to rebuild itself there
# (which session, app, class and image) has to be sent along explicitly.
_FORWARDED_ENV = (
    "MODSERVE_SUFFIX", "MODSERVE_TARGET_CLASS", "MODSERVE_IMAGE", "MODSERVE_IMAGE_REF", "MODSERVE_DORY2_IMAGE",
    "MODSERVE_ENGINE", "MODSERVE_ENGINE_CMD", "MODSERVE_ENGINE_HEALTH", "MODSERVE_SLOT_TTL", "MODSERVE_CACHE_RAM",
)


def _container_env() -> dict[str, str]:
    env = {name: os.environ[name] for name in _FORWARDED_ENV if os.environ.get(name)}
    env[_DEV_SESSION] = os.environ.get(_DEV_SESSION) or "current"  # never empty: same dependencies on both sides
    return env


def _session_refusal() -> str:
    """Why this container must not serve ('' = serve). Refuses missing/cancelled records so a container
    never boots with the default model and no API key, but fails open on transient Dict errors."""
    key = os.environ.get(_DEV_SESSION, "current")
    try:
        record = sessions.get(key)
    except Exception:
        return ""  # transient Dict error: keep the previous behaviour
    if record is None and not os.environ.get(_DEV_MODEL):
        return f"session '{key}' not found"
    if record and record.get("cancelled"):
        return f"session '{key}' was cancelled"
    return ""


def _fn_defaults(_gpu_tier: str) -> dict:
    key = os.environ.get(_DEV_SESSION, "current")
    try:
        cfg = sessions.get(key, {})
    except Exception:
        cfg = {}
    timeout = int(cfg.get("timeout") or os.environ.get(_DEV_TIMEOUT, 14400))
    ext = cfg.get("extended_until", 0)
    if ext:
        timeout = max(timeout, int(ext - time.time()))
    return dict(
        image=engine.image(),
        env=_container_env(),
        volumes={
            "/root/.cache/huggingface": hf_vol,
            "/kv-cache": kv_vol,
        },
        scaledown_window=1200,
        startup_timeout=900,
        timeout=timeout,
        max_containers=1,
    )


class KVSlotStore:
    """Persist llama.cpp KV cache slots on the kv-cache Volume.

    Slot files are ``{base_dir}/{model_key}@{session}.bin``, namespaced per model
    and per session. They are flat because llama-server rejects a ``filename``
    with a path separator: it only takes a name inside ``--slot-save-path``. Stale slots (older than the TTL) are treated
    as missing and cleaned up so the Volume does not grow unboundedly.

    ``volume`` is the Modal Volume mounted at ``base_dir``. When provided,
    writes and removals are followed by ``volume.commit()`` so they propagate
    beyond the current container. Without a commit, os-level changes stay
    local to the container's snapshot and may be lost on shutdown.
    """

    def __init__(
        self,
        base_dir: str,
        model_id: str,
        session_id: str,
        ttl_seconds: int = 1800,
        volume: Any = None,
    ):
        self.base_dir = base_dir
        self.model_id = model_id
        self.session_id = session_id
        self.ttl_seconds = ttl_seconds
        self.volume = volume
        self._lock = threading.Lock()
        self._state = threading.Lock()
        self._active = 0
        self._dirty = False
        self._last_chat = 0.0
        self.prefix = f"{_sanitize_slot_component(model_id)[:150]}@"  # "@" never survives sanitizing
        self.slot_path = os.path.join(base_dir, f"{self.prefix}{_sanitize_slot_component(session_id)[:90]}.bin")

    def _commit(self) -> None:
        if self.volume is not None:
            try:
                self.volume.commit()
            except Exception:
                pass

    def _ensure_dir(self) -> None:
        os.makedirs(self.base_dir, exist_ok=True)

    def _session_active(self, now: float | None = None) -> bool:
        """A session counts as active while it has been extended into the future.

        This ties the KV slot's lifetime to the session's extended deadline
        (``extended_until`` set by ``modserve extend``), so extending the
        session also keeps its slot from being pruned, even if no request has
        re-saved it recently.
        """
        return _is_session_active(self.session_id, now)

    def is_fresh(self, now: float | None = None) -> bool:
        if not os.path.exists(self.slot_path):
            return False
        now = time.time() if now is None else now
        if now - os.path.getmtime(self.slot_path) <= self.ttl_seconds:
            return True
        return self._session_active(now)

    def cleanup_stale(self, now: float | None = None) -> None:
        if not os.path.isdir(self.base_dir):
            return
        now = time.time() if now is None else now
        removed = False
        for name in os.listdir(self.base_dir):
            path = os.path.join(self.base_dir, name)
            if not name.startswith(self.prefix) or not os.path.isfile(path):
                continue
            if now - os.path.getmtime(path) <= self.ttl_seconds:
                continue
            if _slot_session_active(name[len(self.prefix):], now):
                continue
            try:
                os.remove(path)
                removed = True
                print(f"kv-slot: pruned stale {name}", flush=True)
            except OSError:
                pass
        if removed:
            self._commit()

    def restore(self) -> bool:
        """Restore the slot if a fresh snapshot exists. Returns whether a restore happened."""
        if not self.is_fresh():
            return False
        with self._lock:
            try:
                self._ensure_dir()
                _slot_api_post(self.slot_path, "restore")
                return True
            except Exception as exc:
                print(f"kv-slot: restore failed ({exc}), continuing cold", flush=True)
                return False

    def chat_started(self) -> None:
        with self._state:
            self._active += 1

    def chat_finished(self, now: float | None = None) -> None:
        with self._state:
            self._active = max(0, self._active - 1)
            self._dirty = True
            self._last_chat = time.time() if now is None else now

    def save_if_idle(self, now: float | None = None, idle: float = _KV_SAVE_IDLE) -> bool:
        """Write the slot once the conversation pauses: a save moves gigabytes, too much for every reply."""
        now = time.time() if now is None else now
        with self._state:
            if not self._dirty or self._active or now - self._last_chat < idle:
                return False
            self._dirty = False
        if self.save(blocking=False):
            return True
        with self._state:
            self._dirty = True
        return False

    def save(self, blocking: bool = True) -> bool:
        if not self._lock.acquire(blocking=blocking):
            return False
        try:
            self._ensure_dir()
            slot = _main_slot()
            _slot_api_post(self.slot_path, "save", **({"slot": slot} if slot else {}))
            self._commit()
            return True
        except Exception as exc:
            print(f"kv-slot: save failed ({exc})", flush=True)
            return False
        finally:
            self._lock.release()


def _sanitize_slot_component(value: str) -> str:
    """Make a filesystem-safe component from a model/session id."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", value)
    return safe.strip("._") or "default"


def _is_session_active(session_id: str, now: float | None = None) -> bool:
    """Whether a session has an uncancelled ``extended_until`` deadline in the future."""
    now = time.time() if now is None else now
    try:
        cfg = sessions.get(session_id, {})
        if cfg.get("cancelled"):
            return False
        return cfg.get("extended_until", 0) > now
    except Exception:
        return False


def _slot_session_active(filename: str, now: float | None = None) -> bool:
    """Whether the session owning a slot file (``{session}.bin``) is active.

    A session is active while its ``extended_until`` (set by ``modserve
    extend``) is still in the future. This keeps the slot alive as long as the
    session deadline, even if no request re-saved it recently.
    """
    session_id = filename[:-4] if filename.endswith(".bin") else filename
    return _is_session_active(session_id, now)


def _main_slot() -> int:
    """The slot holding the longest prompt: side requests (titles, summaries) must not replace the conversation."""
    import urllib.request

    headers = {"Authorization": f"Bearer {_SLOT_API_KEY}"} if _SLOT_API_KEY else {}
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{_INTERNAL_PORT}/slots", headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            slots = json.loads(resp.read())
        return int(max(slots, key=lambda s: s.get("n_prompt_tokens", 0))["id"])
    except Exception:
        return 0


def _slot_api_post(slot_path: str, action: str, api_key: str = "", slot: int = 0) -> None:
    """POST a save/restore action to one slot of the local llama-server."""
    import urllib.request

    payload = json.dumps({"filename": os.path.basename(slot_path)}).encode()
    headers = {"Content-Type": "application/json"}
    token = api_key or _SLOT_API_KEY
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{_INTERNAL_PORT}/slots/{slot}?action={action}",
        data=payload,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_SLOT_API_TIMEOUT) as resp:
        resp.read()


class _S:
    _client: Any = None
    _sift: Any = None
    _server_ready: bool = False
    _sift_ready: bool = False
    _slot_store: "KVSlotStore | None" = None

    @modal.enter()
    def _start(self):
        import httpx
        self._refusal = _session_refusal()
        if self._refusal:
            print(f"Not starting the model server: {self._refusal}", flush=True)
            return
        self._slot_store = _serve()
        self._client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{_INTERNAL_PORT}",
            timeout=httpx.Timeout(None, connect=10),
        )
        if _config()["sift"]:
            threading.Thread(target=self._init_sift, daemon=True).start()
        else:
            self._sift_ready = True
        threading.Thread(target=self._wait_for_server, daemon=True).start()
        if self._slot_store is not None:
            threading.Thread(target=self._save_when_idle, daemon=True).start()

    def _save_when_idle(self) -> None:
        while True:
            time.sleep(5)
            try:
                self._slot_store.save_if_idle()
            except Exception as exc:
                print(f"kv-slot: idle save error ({exc})", flush=True)

    def _init_sift(self):
        try:
            from context_sift import CompactorService
            self._sift = CompactorService(autostart=True)
            self._sift_ready = True
            print("ContextSift ready", flush=True)
        except Exception as exc:
            print(f"ContextSift init failed, skipping: {exc}", flush=True)
            self._sift = None
            self._sift_ready = True  # no retry — let requests pass through

    def _health_url(self) -> str:
        if getattr(self, "_engine_obj", None) is None:
            self._engine_obj = _runtime_engine()  # resolve once, not on every poll
        return f"http://127.0.0.1:{_INTERNAL_PORT}{self._engine_obj.health_path}"

    def _wait_for_server(self):
        import urllib.request
        from urllib.error import URLError

        started = time.time()
        last_note = started
        while time.time() - started < _SERVER_STARTUP_LIMIT:
            proc = _SERVER_PROC
            if proc is not None and proc.poll() is not None:
                # llama-server died (e.g. unknown model architecture): fail fast instead of
                # idling on a paid GPU until the session times out.
                print(
                    f"ERROR: engine server exited with code {proc.returncode} during startup. "
                    "The log above says why; an unsupported architecture or flag means this image's llama.cpp is too old.",
                    flush=True,
                )
                _kill_all()
                return
            try:
                urllib.request.urlopen(self._health_url(), timeout=5)
                self._server_ready = True
                print(f"{self._engine_obj.name} server ready ([timing] boot +{time.time() - _BOOT:.0f}s)", flush=True)
                self._restore_slot_once()
                self._run_post_start()
                self._watch_server()
                return
            except (URLError, OSError):
                if time.time() - last_note >= 60:
                    last_note = time.time()
                    print(f"[timing] waiting for engine server… {time.time() - started:.0f}s (downloading/loading model)", flush=True)
                time.sleep(_SERVER_READY_INTERVAL)
        print("Warning: engine server did not respond within the startup limit", flush=True)

    def _run_post_start(self) -> None:
        c = _config()
        script = c.get("post_start")
        if not script:
            return
        threading.Thread(target=run_hook, args=("post_start", script, _modal_hook_values(c)), daemon=True).start()

    def _restore_slot_once(self) -> None:
        """Load the session's KV slot into this container once, at boot.

        Must run after llama-server is ready (the /slots/{id}/restore endpoint
        only exists then). Restoring here — not per request — lets the fresh
        container skip re-prefilling the conversation without risking repeated
        restores clobbering newer in-VRAM state.
        """
        if self._slot_store is None:
            return
        try:
            restored = self._slot_store.restore()
            print(f"kv-slot: {'restored' if restored else 'cold start (no fresh slot)'}", flush=True)
        except Exception as exc:
            print(f"kv-slot: boot restore failed ({exc})", flush=True)

    def _watch_server(self):
        def loop():
            while True:
                time.sleep(_SERVER_READY_INTERVAL)
                proc = _SERVER_PROC
                if proc is not None and proc.poll() is not None:
                    self._server_ready = False
                    print(
                        f"ERROR: engine server exited permanently with code {proc.returncode}; shutting down container",
                        flush=True,
                    )
                    _kill_all()
                    return
                try:
                    import urllib.request
                    from urllib.error import URLError
                    urllib.request.urlopen(self._health_url(), timeout=5)
                    if not self._server_ready:
                        self._server_ready = True
                        print("engine server recovered", flush=True)
                except (URLError, OSError):
                    if self._server_ready:
                        self._server_ready = False
                        print("engine server unavailable, will retry", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    @modal.exit()
    def _stop(self):
        if self._sift:
            try:
                self._sift.stop()
            except Exception:
                pass
        # Persist the latest KV state and prune stale slots before the
        # container shuts down, so a restart can restore a fresh slot.
        if self._slot_store is not None:
            try:
                self._slot_store.save()
            except Exception:
                pass
            try:
                self._slot_store.cleanup_stale()
            except Exception:
                pass
        if self._client:
            import asyncio
            try:
                loop = asyncio.new_event_loop()
                loop.run_until_complete(self._client.aclose())
                loop.close()
            except Exception:
                pass
        _kill_children()

    @modal.asgi_app()
    def web(self):
        import asyncio
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, StreamingResponse
        from starlette.routing import Route

        _cfg = _config()
        _sift_enabled = bool(_cfg["sift"])
        _sift_cache: dict[str, str] = {}
        _SIFT_MIN_LEN = 200
        _SIFT_MAX_CACHE = 64
        _sift_lock = threading.Lock()
        _SIFT_KEEP_LAST = 10
        _SIFT_MAX_CHARS = max(80000, int(_cfg.get("ctx", 80000)) * 2)
        _SIFT_MIN_MSGS = 3
        _SIFT_MIN_WORDS = 3

        def _compress_content(content: str, cache_key: str | None = None) -> str:
            if not content or len(content) < _SIFT_MIN_LEN:
                return content
            key = cache_key or content
            with _sift_lock:
                if key in _sift_cache:
                    return _sift_cache[key]
            compressed = self._sift(content)
            with _sift_lock:
                if len(_sift_cache) >= _SIFT_MAX_CACHE:
                    _sift_cache.pop(next(iter(_sift_cache)))
                _sift_cache[key] = compressed
            return compressed

        async def _compress_body(raw: bytes) -> bytes:
            if not _sift_enabled or not raw or not self._sift:
                return raw
            try:
                import json

                payload = json.loads(raw)
                messages = payload.get("messages")
                if not messages or not isinstance(messages, list):
                    return raw

                has_tools = any(
                    m.get("role") == "tool" or bool(m.get("tool_calls"))
                    for m in messages if isinstance(m, dict)
                )
                total_chars = sum(
                    len(m["content"])
                    for m in messages
                    if isinstance(m, dict) and isinstance(m.get("content"), str)
                )
                if total_chars <= _SIFT_MAX_CHARS:  # it fits: rewriting history would only discard the prompt cache
                    return raw
                windowed = False
                if not has_tools and len(messages) > _SIFT_MIN_MSGS:
                    last_user = next(
                        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
                        None,
                    )
                    if last_user is None:
                        return raw
                    current = messages[last_user:]
                    prior = messages[:last_user]
                    system_msgs = [m for m in prior if m.get("role") in ("system", "developer")]
                    history = [m for m in prior if m.get("role") not in ("system", "developer")]
                    substantive = [
                        m for m in history
                        if isinstance(m.get("content"), str)
                        and len(m.get("content", "").split()) > _SIFT_MIN_WORDS
                    ]
                    recent = substantive[-_SIFT_KEEP_LAST:]
                    recent_text = "\n\n".join(
                        f"[{m.get('role')}] {m.get('content')}"
                        for m in recent if isinstance(m.get("content"), str)
                    )
                    summary = await asyncio.to_thread(self._sift, recent_text) if recent_text else ""
                    summary_msg = [{"role": "system", "content": f"Summary of earlier conversation:\n{summary}"}] if summary else []
                    new_messages = system_msgs + summary_msg + current
                    if new_messages != messages:
                        messages[:] = new_messages
                        windowed = True
                        print(
                            f"context-sift: sliding window {len(messages)} msgs, "
                            f"{len(recent)} recent msgs summarized",
                            flush=True,
                        )

                total_saved = 0
                current_turn = next(
                    (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), 0
                )
                for msg in messages[:current_turn]:
                    content = msg.get("content", "")
                    if msg.get("role") not in ("user", "assistant"):  # system prompts and tool output stay verbatim
                        continue
                    if not isinstance(content, str) or len(content) < _SIFT_MIN_LEN or "```" in content:
                        continue

                    original_len = len(content)
                    compressed = await asyncio.to_thread(_compress_content, content)
                    saved = original_len - len(compressed)
                    if saved > 0:
                        msg["content"] = compressed
                        total_saved += saved

                if not windowed and total_saved == 0:
                    return raw

                if total_saved > 0:
                    compressed_count = sum(
                        1 for m in messages
                        if isinstance(m.get("content"), str)
                        and len(m.get("content", "")) >= _SIFT_MIN_LEN
                    )
                    print(
                        f"context-sift: {total_saved} chars saved, "
                        f"{compressed_count} msgs compressed",
                        flush=True,
                    )

                return json.dumps(payload).encode()
            except Exception as exc:
                print(f"context-sift: compress failed, passthrough: {exc}", flush=True)
                return raw

        async def proxy(request: Request):
            refusal = getattr(self, "_refusal", "")
            if refusal:
                return JSONResponse({"error": {"message": refusal, "type": "session_closed"}}, status_code=410)

            if not self._server_ready:
                deadline = time.time() + _SERVER_READY_TIMEOUT
                while time.time() < deadline and not self._server_ready:
                    await asyncio.sleep(0.5)
            if not self._server_ready:
                return JSONResponse(
                    {"error": {"message": "inference server is still starting", "type": "not_ready"}},
                    status_code=503,
                    headers={"Retry-After": "10"},
                )

            if _sift_enabled and not self._sift_ready:
                deadline = time.time() + 60
                while time.time() < deadline and not self._sift_ready:
                    await asyncio.sleep(0.5)

            is_chat = request.method == "POST" and str(request.url.path).endswith("/chat/completions")
            slot_store = self._slot_store if is_chat else None

            body = await request.body()
            if request.method in ("POST", "PUT", "PATCH"):
                body = await _compress_body(body)

            headers = {
                k: v for k, v in request.headers.items()
                if k.lower() not in ("host", "content-length", "transfer-encoding")
            }

            if slot_store is not None:
                slot_store.chat_started()

            try:
                req = self._client.build_request(
                    request.method,
                    str(request.url.path),
                    headers=headers,
                    content=body,
                    params=dict(request.query_params),
                )
                resp = await self._client.send(req, stream=True)
            except Exception as exc:
                if slot_store is not None:
                    slot_store.chat_finished()
                print(f"proxy error: {exc}", flush=True)
                err_msg = str(exc)
                if "refused" in err_msg.lower() or "closed" in err_msg.lower() or "reset" in err_msg.lower():
                    self._server_ready = False
                    return JSONResponse(
                        {"error": {"message": "inference server unavailable, retry", "type": "not_ready"}},
                        status_code=503,
                        headers={"Retry-After": "5"},
                    )
                return JSONResponse(
                    {"error": {"message": str(exc), "type": "proxy_error"}},
                    status_code=502,
                )

            async def stream():
                try:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                finally:
                    await resp.aclose()
                    if slot_store is not None:  # saved later, when idle
                        slot_store.chat_finished()

            resp_headers = {
                k: v for k, v in resp.headers.items()
                if k.lower() not in ("transfer-encoding", "content-length", "content-encoding")
            }
            return StreamingResponse(
                stream(),
                status_code=resp.status_code,
                headers=resp_headers,
            )

        async def health(request: Request):
            if not self._server_ready:
                return JSONResponse({"status": "loading"}, status_code=503)
            return JSONResponse({"status": "ok"})

        return Starlette(routes=[
            Route("/health", health, methods=["GET"]),
            Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]),
        ])


if not _target or _target == "cpu":

    @app.cls(**_fn_defaults("CPU"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class cpu(_S):
        pass

if not _target or _target == "t4":

    @app.cls(gpu="T4", **_fn_defaults("T4"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class t4(_S):
        pass

if not _target or _target == "l4":

    @app.cls(gpu="L4", **_fn_defaults("L4"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class l4(_S):
        pass

if not _target or _target == "a10g":

    @app.cls(gpu="A10G", **_fn_defaults("A10G"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class a10g(_S):
        pass

if not _target or _target == "a100":

    @app.cls(gpu="A100", **_fn_defaults("A100"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class a100(_S):
        pass

if not _target or _target == "a100_80gb":

    @app.cls(gpu="A100-80GB", **_fn_defaults("A100-80GB"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class a100_80gb(_S):
        pass

if not _target or _target == "h100":

    @app.cls(gpu="H100", **_fn_defaults("H100"))
    @modal.concurrent(max_inputs=_MAX_CONCURRENT_INPUTS)
    class h100(_S):
        pass
