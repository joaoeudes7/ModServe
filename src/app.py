from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from typing import Any

import modal

try:
    from engines import ENGINES
except ImportError:
    from src.engines import ENGINES  # type: ignore[import-not-found]

_SUFFIX = os.environ.get("MODERVE_SUFFIX", "")
app = modal.App(f"llm-{_SUFFIX}" if _SUFFIX else "llm")
engine = ENGINES["llamacpp"]
sessions = modal.Dict.from_name("llm-sessions", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
_target = os.environ.get("MODSERVE_TARGET_CLASS", "")

_INTERNAL_PORT = 9090
_HEARTBEAT = 30
_KILL_GRACE = 5
_SERVER_READY_TIMEOUT = 120
_SERVER_READY_INTERVAL = 2

_DEV_SESSION = "MODSERVE_SESSION"
_DEV_MODEL = "MODSERVE_MODEL_ID"
_DEV_HF = "MODSERVE_HF_TOKEN"
_DEV_KEY = "MODSERVE_API_KEY"
_DEV_TIMEOUT = "MODSERVE_TIMEOUT"
_DEV_GGUF = "MODSERVE_GGUF_FILENAME"
_DEV_CTX = "MODSERVE_CTX_SIZE"
_DEV_CTK = "MODSERVE_CTK"
_DEV_CTV = "MODSERVE_CTV"
_DEV_HEADROOM = "MODSERVE_HEADROOM"


def _config() -> dict[str, Any]:
    key = os.environ.get(_DEV_SESSION, "current")
    sc = sessions.get(key, {})
    return {
        "hf": os.environ.get(_DEV_HF, sc.get("hf_token", "")),
        "key": os.environ.get(_DEV_KEY, sc.get("api_key", "")),
        "timeout": int(os.environ.get(_DEV_TIMEOUT, sc.get("timeout", 3600))),
        "gguf": os.environ.get(_DEV_GGUF, sc.get("gguf_filename", "")),
        "ctx": int(os.environ.get(_DEV_CTX, sc.get("ctx_size", 220000))),
        "ctk": os.environ.get(_DEV_CTK, sc.get("ctk", "turbo4")),
        "ctv": os.environ.get(_DEV_CTV, sc.get("ctv", "turbo4")),
        "model": os.environ.get(_DEV_MODEL, sc.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct")),
        "headroom": os.environ.get(_DEV_HEADROOM, sc.get("headroom", "1")) == "1",
    }


def _kill_all() -> None:
    pid = os.getpid()
    try:
        r = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True, timeout=3)
        for c in r.stdout.strip().split():
            if c:
                try:
                    os.kill(int(c), signal.SIGTERM)
                except ProcessLookupError:
                    pass
    except Exception:
        pass
    os.kill(pid, signal.SIGTERM)
    time.sleep(_KILL_GRACE)
    os.kill(pid, signal.SIGKILL)


def _serve() -> None:
    key = os.environ.get(_DEV_SESSION, "current")
    c = _config()

    if c["hf"]:
        os.environ["HF_TOKEN"] = c["hf"]
        os.environ["HUGGINGFACE_HUB_TOKEN"] = c["hf"]

    model = c["model"]
    if not (model.startswith("/") or model.startswith(".") or model.startswith("~/")):
        if not model.startswith("hf://") and c["gguf"]:
            from huggingface_hub import hf_hub_download
            print(f"Downloading {model} ({c['gguf']})", flush=True)
            model = hf_hub_download(model, filename=c["gguf"], token=c["hf"] or None)
            print(f"Ready: {model}", flush=True)

    cmd = engine.serve_cmd(model, c["key"], port=_INTERNAL_PORT, ctx_size=c["ctx"], ctk=c["ctk"], ctv=c["ctv"])
    safe = list(cmd)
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
                remaining = int(expires - now)
                cfg["remaining_seconds"] = remaining
                sessions[key] = cfg
            except Exception:
                pass
            time.sleep(min(_HEARTBEAT, int(expires - time.time())))
    threading.Thread(target=_check_expiry, daemon=True).start()

    subprocess.Popen(cmd)


_fn_defaults = dict(
    image=engine.image(),
    volumes={"/root/.cache/huggingface": hf_vol},
    scaledown_window=600,
    startup_timeout=900,
)


class _S:
    _client: Any = None

    @modal.enter()
    def _start(self):
        import httpx
        _serve()
        self._client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{_INTERNAL_PORT}",
            timeout=httpx.Timeout(None, connect=10),
        )
        self._wait_for_server()

    def _wait_for_server(self):
        import time
        import urllib.request
        from urllib.error import URLError

        deadline = time.time() + _SERVER_READY_TIMEOUT
        while time.time() < deadline:
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{_INTERNAL_PORT}/health",
                    timeout=5,
                )
                print("llama-server ready", flush=True)
                return
            except (URLError, OSError):
                time.sleep(_SERVER_READY_INTERVAL)
        print("Warning: llama-server did not respond within timeout", flush=True)

    @modal.exit()
    def _stop(self):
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
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, StreamingResponse
        from starlette.routing import Route

        _headroom_enabled = os.environ.get(_DEV_HEADROOM, "1") == "1"

        def _compress_body(raw: bytes) -> bytes:
            if not _headroom_enabled or not raw:
                return raw
            try:
                import json
                from headroom import compress

                payload = json.loads(raw)
                messages = payload.get("messages")
                if not messages or not isinstance(messages, list):
                    return raw

                result = compress(messages, model=payload.get("model", ""))
                payload["messages"] = result.messages
                compressed = json.dumps(payload).encode()
                print(
                    f"headroom: {result.tokens_saved} tokens saved "
                    f"({result.compression_ratio:.0%})",
                    flush=True,
                )
                return compressed
            except Exception as exc:
                print(f"headroom: compress failed, passthrough: {exc}", flush=True)
                return raw

        async def proxy(request: Request):
            body = await request.body()
            if request.method in ("POST", "PUT", "PATCH"):
                body = _compress_body(body)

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
                return JSONResponse(
                    {"error": {"message": str(exc), "type": "proxy_error"}},
                    status_code=502,
                )

            async def stream():
                try:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                finally:
                    resp.aclose()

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
            return JSONResponse({"status": "ok"})

        return Starlette(routes=[
            Route("/health", health, methods=["GET"]),
            Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]),
        ])


if not _target or _target == "t4":

    @app.cls(gpu="T4", **_fn_defaults)
    class t4(_S):
        pass

if not _target or _target == "l4":

    @app.cls(gpu="L4", **_fn_defaults)
    class l4(_S):
        pass

if not _target or _target == "a10g":

    @app.cls(gpu="A10G", **_fn_defaults)
    class a10g(_S):
        pass

if not _target or _target == "a100":

    @app.cls(gpu="A100", **_fn_defaults)
    class a100(_S):
        pass

if not _target or _target == "a100_80gb":

    @app.cls(gpu="A100-80GB", **_fn_defaults)
    class a100_80gb(_S):
        pass

if not _target or _target == "h100":

    @app.cls(gpu="H100", **_fn_defaults)
    class h100(_S):
        pass
