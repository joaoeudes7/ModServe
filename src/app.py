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

# MODERVE_SUFFIX is a legacy typo, still read so existing deploys keep working.
_SUFFIX = os.environ.get("MODSERVE_SUFFIX") or os.environ.get("MODERVE_SUFFIX", "")
app = modal.App(f"llm-{_SUFFIX}" if _SUFFIX else "llm")
engine = get_engine()  # build time: MODSERVE_ENGINE env (selected by the CLI)
sessions = modal.Dict.from_name("llm-sessions", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
kv_vol = modal.Volume.from_name("kv-cache", create_if_missing=True)
_target = os.environ.get("MODSERVE_TARGET_CLASS", "")

_INTERNAL_PORT = 9090
_HEARTBEAT = 30
_KILL_GRACE = 5
_SERVER_READY_TIMEOUT = 120
_SERVER_READY_INTERVAL = 2
_MAX_CONCURRENT_INPUTS = 2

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


def _runtime_engine():
    """Engine for this container: env (dev) or the session record (deployed)."""
    key = os.environ.get(_DEV_SESSION, "current")
    sc: dict[str, Any] = {}
    for attempt in range(3):  # a transient Dict error must not silently select llama.cpp
        try:
            sc = sessions.get(key, {})
            break
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return get_engine(
        os.environ.get("MODSERVE_ENGINE", "") or sc.get("engine", ""),
        cmd=os.environ.get("MODSERVE_ENGINE_CMD", "") or sc.get("engine_cmd", ""),
        health_path=os.environ.get("MODSERVE_ENGINE_HEALTH", "") or sc.get("engine_health", ""),
    )


def _config() -> dict[str, Any]:
    key = os.environ.get(_DEV_SESSION, "current")
    sc = sessions.get(key, {})
    return {
        "hf": os.environ.get(_DEV_HF, sc.get("hf_token", "")),
        "key": os.environ.get(_DEV_KEY, sc.get("api_key", "")),
        "timeout": int(os.environ.get(_DEV_TIMEOUT, sc.get("timeout", 14400))),
        "gguf": os.environ.get(_DEV_GGUF, sc.get("gguf_filename", "")),
        "ctx": int(os.environ.get(_DEV_CTX, sc.get("ctx_size", 220000))),
        "ctk": os.environ.get(_DEV_CTK, sc.get("ctk", "turbo4")),
        "ctv": os.environ.get(_DEV_CTV, sc.get("ctv", "turbo4")),
        "model": os.environ.get(_DEV_MODEL, sc.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct")),
        "sift": os.environ.get(_DEV_SIFT, sc.get("sift", sc.get("headroom", "1"))) == "1",
        "batch": int(os.environ.get(_DEV_BATCH, sc.get("batch_size", _DEFAULT_BATCH_SIZE))),
        "ubatch": int(os.environ.get(_DEV_UBATCH, sc.get("ubatch_size", _DEFAULT_UBATCH_SIZE))),
        "ngl": int(os.environ.get(_DEV_NGL, sc.get("ngl", 999))),
        "dflash": os.environ.get(_DEV_DFLASH, sc.get("dflash_model", "")),
        "spec_type": os.environ.get(_DEV_SPEC_TYPE, sc.get("spec_type", "ngram-mod")),
        "extra_args": os.environ.get(_DEV_EXTRA_ARGS, sc.get("extra_args", "")),
        "spec_draft_n_max": int(os.environ.get(_DEV_SPEC_DRAFT_N_MAX, sc.get("spec_draft_n_max", 7))),
    }


def _kill_all() -> None:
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
    os.kill(pid, signal.SIGTERM)
    time.sleep(_KILL_GRACE)
    os.kill(pid, signal.SIGKILL)


def _resolve_model(model: str, gguf: str, hf_token: str = "") -> str:
    if model.startswith(("/", ".", "~/", "hf://")) or not gguf:
        return model
    if not gguf.lower().endswith(".gguf"):
        return f"{model}:{gguf}"

    from huggingface_hub import hf_hub_download
    print(f"Downloading {model} ({gguf})", flush=True)
    path = hf_hub_download(model, filename=gguf, token=hf_token or None)
    print(f"Ready: {path}", flush=True)
    return path


def _serve() -> "KVSlotStore | None":
    key = os.environ.get(_DEV_SESSION, "current")
    try:
        cfg = sessions.get(key, {})
        if cfg.get("cancelled"):
            cfg["cancelled"] = False
            sessions[key] = cfg
    except Exception:
        pass
    c = _config()

    if c["hf"]:
        os.environ["HF_TOKEN"] = c["hf"]
        os.environ["HUGGINGFACE_HUB_TOKEN"] = c["hf"]

    model = _resolve_model(c["model"], c["gguf"], c["hf"])

    rt_engine = _runtime_engine()
    slot_store: KVSlotStore | None = None
    if rt_engine.supports_kv_slots and (os.path.isdir(_KV_SLOT_PATH) or os.path.isdir(os.path.dirname(_KV_SLOT_PATH))):
        slot_store = KVSlotStore(_KV_SLOT_PATH, c["model"], key, ttl_seconds=_KV_SLOT_TTL_SECONDS, volume=kv_vol)
        slot_store.cleanup_stale()  # prune stale slots for this model on container start

    cmd = rt_engine.serve_cmd(model, c["key"], port=_INTERNAL_PORT, ctx_size=c["ctx"], ctk=c["ctk"], ctv=c["ctv"], batch_size=c["batch"], ubatch_size=c["ubatch"], ngl=c["ngl"], slot_save_path=_KV_SLOT_PATH if slot_store else "", dflash_model=c["dflash"], spec_type=c["spec_type"], spec_draft_n_max=c["spec_draft_n_max"], extra_args=c["extra_args"])
    safe = [arg.replace(c["key"], "<redacted>") if c["key"] else arg for arg in cmd]
    if "--api-key" in safe:
        safe[safe.index("--api-key") + 1] = "<redacted>"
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
                remaining = max(0, int(expires - now))
                cfg["remaining_seconds"] = remaining
                sessions[key] = cfg
            except Exception:
                pass
            time.sleep(min(_HEARTBEAT, max(0.1, expires - time.time())))
    threading.Thread(target=_check_expiry, daemon=True).start()

    subprocess.Popen(cmd)
    return slot_store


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

    Slot files live under ``{base_dir}/{model_key}/{session}.bin`` so slots are
    namespaced per model and per session, aligned with the image's llama-server
    ``--slot-save-path`` support. Stale slots (older than the TTL) are treated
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
        self.model_dir = os.path.join(base_dir, _sanitize_slot_component(model_id))
        self.slot_path = os.path.join(self.model_dir, f"{_sanitize_slot_component(session_id)}.bin")

    def _commit(self) -> None:
        if self.volume is not None:
            try:
                self.volume.commit()
            except Exception:
                pass

    def _ensure_dir(self) -> None:
        os.makedirs(self.model_dir, exist_ok=True)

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
        if not os.path.isdir(self.model_dir):
            return
        now = time.time() if now is None else now
        removed = False
        for name in os.listdir(self.model_dir):
            path = os.path.join(self.model_dir, name)
            if not os.path.isfile(path):
                continue
            if now - os.path.getmtime(path) <= self.ttl_seconds:
                continue
            if _slot_session_active(name, now):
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
        try:
            self._ensure_dir()
            _slot_api_post(self.slot_path, "restore")
            return True
        except Exception as exc:
            print(f"kv-slot: restore failed ({exc}), continuing cold", flush=True)
            return False

    def save(self) -> bool:
        try:
            self._ensure_dir()
            _slot_api_post(self.slot_path, "save")
            self._commit()
            return True
        except Exception as exc:
            print(f"kv-slot: save failed ({exc})", flush=True)
            return False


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


def _slot_api_post(slot_path: str, action: str) -> None:
    """POST a save/restore action to slot 0 on the local llama-server."""
    import urllib.request

    payload = json.dumps({"filename": slot_path}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{_INTERNAL_PORT}/slots/0?action={action}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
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
        self._slot_store = _serve()
        self._client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{_INTERNAL_PORT}",
            timeout=httpx.Timeout(None, connect=10),
        )
        threading.Thread(target=self._init_sift, daemon=True).start()
        threading.Thread(target=self._wait_for_server, daemon=True).start()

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
        deadline = time.time() + _SERVER_READY_TIMEOUT
        while time.time() < deadline:
            try:
                import urllib.request
                from urllib.error import URLError
                urllib.request.urlopen(self._health_url(), timeout=5)
                self._server_ready = True
                print(f"{self._engine_obj.name} server ready", flush=True)
                self._restore_slot_once()
                self._watch_server()
                return
            except (URLError, OSError):
                time.sleep(_SERVER_READY_INTERVAL)
        print("Warning: engine server did not respond within timeout", flush=True)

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
        _kill_all()

    @modal.asgi_app()
    def web(self):
        import asyncio
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, StreamingResponse
        from starlette.routing import Route

        _sift_enabled = os.environ.get(_DEV_SIFT, "1") == "1"
        _sift_cache: dict[str, str] = {}
        _SIFT_MIN_LEN = 200
        _SIFT_MAX_CACHE = 64
        _sift_lock = threading.Lock()
        _SIFT_KEEP_LAST = 10
        _SIFT_MAX_CHARS = 80000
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

                total_chars = sum(len(m.get("content", "")) for m in messages if isinstance(m.get("content"), str))
                if total_chars > _SIFT_MAX_CHARS and len(messages) > _SIFT_MIN_MSGS:
                    last_user = next(
                        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
                        None,
                    )
                    if last_user is None:
                        return raw
                    current = messages[last_user:]
                    prior = messages[:last_user]
                    substantive = [
                        m for m in prior
                        if isinstance(m.get("content"), str)
                        and len(m.get("content", "").split()) > _SIFT_MIN_WORDS
                    ]
                    recent = substantive[-_SIFT_KEEP_LAST:]
                    recent_text = "\n\n".join(
                        f"[{m.get('role')}] {m.get('content')}"
                        for m in recent if isinstance(m.get("content"), str)
                    )
                    summary = await asyncio.to_thread(self._sift, recent_text) if recent_text else ""
                    messages[:] = [{"role": "system", "content": f"Resumo das últimas mensagens:\n{summary}"}] + current
                    print(
                        f"context-sift: sliding window {len(messages)} msgs, "
                        f"{len(recent)} recent msgs summarized",
                        flush=True,
                    )

                total_saved = 0
                for msg in messages:
                    content = msg.get("content", "")
                    if not isinstance(content, str) or len(content) < _SIFT_MIN_LEN:
                        continue

                    original_len = len(content)
                    compressed = await asyncio.to_thread(_compress_content, content)
                    saved = original_len - len(compressed)
                    if saved > 0:
                        msg["content"] = compressed
                        total_saved += saved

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
                    # Persist the updated KV slot after the response completes.
                    if slot_store is not None:
                        try:
                            await asyncio.to_thread(slot_store.save)
                        except Exception:
                            pass

            resp_headers = {
                k: v for k, v in resp.headers.items()
                if k.lower() not in ("transfer-encoding",)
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
