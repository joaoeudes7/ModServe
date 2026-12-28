"""RunPod GPU Pods provider (REST API v2, public HTTP proxy, pay-per-second)."""
from __future__ import annotations

import contextlib
import contextvars
import functools
import getpass
import json
import math
import os
import re
import secrets
import shlex
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from . import (
    MACHINE_SPECS,
    CostEstimate,
    ProviderInfo,
    configured_max_price,
    external_engine_serve_cmd,
    load_provider_config,
    machine_tier,
    min_cuda_for_image,
    normalize_llm_gpu,
    price_problem_for,
    save_provider_config,
    selection_tiers_for,
)

API_BASE = "https://api.runpod.io/v2"
DEFAULT_DISK_GB = 50
DEFAULT_PROXY_PORT = 8080
HEALTH_POLL_SECONDS = 3
STATUS_POLL_SECONDS = 10
SESSION_POLL_SECONDS = 1
CREATE_RECOVERY_SECONDS = 20
CREATE_ATTEMPTS = 3
CATALOG_TTL_SECONDS = 60
DEFAULT_TIMEOUT_SECS = 14400
CAPACITY_POLL_SECONDS = 10
RATE_LIMIT_RETRIES = 5
# stopAt stops (does not terminate) the Pod, and the in-Pod watchdog only starts
# after the container starts (scheduling/image pull). Keep stopAt well after it.
STOP_AT_MARGIN_SECONDS = 30 * 60
# Container disk while running: $0.10/GB/month, billed per second (https://docs.runpod.io/pods/pricing).
STORAGE_USD_PER_GB_MONTH = 0.10
HOURS_PER_MONTH = 730
RUNPOD_CONSOLE_CREDENTIALS = "https://console.runpod.io/user/credentials"
RUNPOD_CONSOLE_BILLING = "https://console.runpod.io/user/billing"

# Tier -> exact Runpod `gpu.id` from https://docs.runpod.io/references/gpu-types
# (only common inference GPUs, >=16 GB; Runpod has no RTX 4060 Ti device type).
GPU_IDS: dict[str, str] = {
    "RTX 3090": "NVIDIA GeForce RTX 3090",
    "RTX 4090": "NVIDIA GeForce RTX 4090",
    "RTX 5090": "NVIDIA GeForce RTX 5090",
    "RTX A6000": "NVIDIA RTX A6000",
    "A30": "NVIDIA A30",
    "A40": "NVIDIA A40",
    "L40S": "NVIDIA L40S",
    "A100-80GB": "NVIDIA A100 80GB PCIe",
    "H100": "NVIDIA H100 PCIe",
}

# Static shape for pickers before the first catalog refresh; prices come from /v2/catalog/gpus.
RUNPOD_GPU_TIERS: dict[str, dict[str, Any]] = {
    name: machine_tier(name, available=True) for name in GPU_IDS
}

RUNPOD_INFO = ProviderInfo(
    name="runpod",
    display_name="RunPod",
    focus="On-demand GPU Pods (Docker images via REST API v2, per-second billing)",
    free_tier="None ($0/mo); prepaid account balance",
    paid_plans="Pay-per-second on-demand GPU Pods (GPU + container disk while running)",
    idle_behavior="Pod keeps billing until deleted; modserve deletes it on exit/timeout",
    gpus="RTX 3090, RTX 4090, RTX 5090, RTX A6000, A30, A40, L40S, A100 80GB, H100 80GB",
    credit_expiry="Prepaid balance does not expire; Pods stop at $0 balance",
    supports_deploy=False,
    supports_extend=False,
    supports_persistent_volumes=False,
    gpu_tiers=RUNPOD_GPU_TIERS,
    cost_unit="usd",
    external_runner=True,
    uses_docker_image=True,
    requires_cli=False,
    cheapest_gpu=True,
    supports_gpu_fallback=True,
    requires_endpoint_api_key=True,
    account_key_in_config=True,
    max_timeout_secs=24 * 3600,
)


class RunPodError(RuntimeError):
    """RunPod API failure; `status` is None when no HTTP response arrived."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class _Stopped(Exception):
    def __init__(self, sig: int):
        super().__init__(f"signal {sig}")
        self.sig = sig


# Active run's stop_signal list (same thread/context only) and whether a retry
# sleep is between attempts, so a 429 backoff does not delay Ctrl+C / SIGTERM.
_RUN_STOP: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar("runpod_stop_signal", default=None)
_RETRY_SLEEPING: contextvars.ContextVar[bool] = contextvars.ContextVar("runpod_retry_sleeping", default=False)


def api_key() -> str:
    """RUNPOD_API_KEY or provider config (`api_key` / `runpod_api_key`)."""
    env = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env:
        return env
    cfg = load_provider_config("runpod")
    return str(cfg.get("api_key") or cfg.get("runpod_api_key") or "").strip()


def _scrub(text: str, *secrets_: str) -> str:
    for secret in secrets_:
        if secret:
            text = text.replace(secret, "***")
    return text


def _valid_price(value: Any) -> float | None:
    """Finite positive hourly price, or None when unknown/invalid."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _error_message(exc: urllib.error.HTTPError, body: str, *secrets_: str) -> str:
    detail = ""
    try:
        data = json.loads(body) if body else {}
    except ValueError:
        data = {}
    if isinstance(data, dict):
        parts = [str(data.get("detail") or data.get("title") or "").strip()]
        errors = data.get("errors")
        if isinstance(errors, list) and errors:
            parts.append("; ".join(str(e) for e in errors))
        code = data.get("code")
        if code:
            parts.append(str(code))
        detail = ": ".join(p for p in parts if p)
    if not detail:
        detail = exc.reason or exc.msg or f"HTTP {exc.code}"
    return _scrub(f"RunPod API {exc.code}: {detail}", *secrets_)


def _retry_after_seconds(exc: urllib.error.HTTPError, attempt: int) -> float:
    headers = getattr(exc, "headers", None)
    raw = ""
    if headers:
        raw = str(headers.get("Retry-After") or headers.get("retry-after") or "").strip()
    if raw:
        try:
            number = float(raw)
        except ValueError:
            try:
                when = parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
        else:
            if math.isfinite(number):
                return max(0.0, number)
    return float(2 ** attempt)


def _request(
    method: str,
    path: str,
    key: str,
    *,
    payload: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    scrub: tuple[str, ...] = (),
    timeout: float = 30,
) -> Any:
    url = API_BASE + path
    if query:
        clean = {k: v for k, v in query.items() if v is not None and v != ""}
        if clean:
            url += "?" + urllib.parse.urlencode(clean)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    sensitive = (key, *scrub)
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                raw = response.read()
                status = int(getattr(response, "status", 200))
            break
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            if exc.code == 429 and attempt < RATE_LIMIT_RETRIES:
                stop = _RUN_STOP.get()
                if method == "POST" and stop is not None and stop[0]:
                    raise _Stopped(stop[0])
                delay = _retry_after_seconds(exc, attempt)
                attempt += 1
                if method == "POST" and stop is not None:
                    token = _RETRY_SLEEPING.set(True)
                    try:
                        time.sleep(delay)
                    finally:
                        _RETRY_SLEEPING.reset(token)
                    if stop[0]:
                        raise _Stopped(stop[0])
                else:
                    time.sleep(delay)
                continue
            raise RunPodError(_error_message(exc, body, *sensitive), status=exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise RunPodError(_scrub(f"RunPod API request failed: {reason}", *sensitive), status=None) from None
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise RunPodError(f"RunPod API returned invalid JSON (HTTP {status})", status=status) from exc


def list_pods(key: str) -> list[dict[str, Any]]:
    pods: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(100):
        query: dict[str, Any] = {"limit": 1000}
        if cursor:
            query["cursor"] = cursor
        data = _request("GET", "/pods", key, query=query)
        if not isinstance(data, dict):
            break
        pods.extend(p for p in data.get("pods", []) if isinstance(p, dict))
        pagination = data.get("pagination") or {}
        cursor = pagination.get("nextCursor") if pagination.get("hasNextPage") else None
        if not cursor:
            break
    return pods


def get_pod(key: str, pod_id: str) -> dict[str, Any]:
    data = _request("GET", f"/pods/{urllib.parse.quote(pod_id, safe='')}", key)
    return data if isinstance(data, dict) else {}


def create_pod(key: str, payload: dict[str, Any], idempotency_key: str = "") -> dict[str, Any]:
    headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
    env = payload.get("env") if isinstance(payload, dict) else None
    scrub = tuple(
        str(v) for k, v in (env or {}).items()
        if k in ("HF_TOKEN", "LLAMA_API_KEY") and v
    )
    data = _request("POST", "/pods", key, payload=payload, headers=headers, scrub=scrub)
    return data if isinstance(data, dict) else {}


def delete_pod(key: str, pod_id: str) -> bool:
    """Delete (terminate) a Pod. False when it was already gone (404)."""
    try:
        _request("DELETE", f"/pods/{urllib.parse.quote(pod_id, safe='')}", key)
    except RunPodError as exc:
        if exc.status == 404:
            return False
        raise
    return True


def fetch_catalog(key: str) -> list[dict[str, Any]]:
    data = _request(
        "GET", "/catalog/gpus", key,
        query={"include": "AVAILABILITY", "product": "POD"},
    )
    return [g for g in data.get("gpus", []) if isinstance(g, dict)] if isinstance(data, dict) else []


def fetch_balance(key: str) -> dict[str, Any]:
    data = _request("GET", "/billing/balance", key)
    return data if isinstance(data, dict) else {}


def default_max_price(vram_gb: float) -> float:
    """RunPod default hourly ceilings: <=24 GB $0.80, 32-48 GB $1.50, >48 GB $4.00."""
    if vram_gb <= 24:
        return 0.80
    if vram_gb <= 48:
        return 1.50
    return 4.00


def normalise_gpu(gpu_tier: str) -> str:
    canonical = normalize_llm_gpu(gpu_tier, "RunPod")
    if not canonical:
        return ""
    if canonical not in GPU_IDS:
        valid = ", ".join(GPU_IDS)
        raise ValueError(f"GPU {gpu_tier!r} is not supported on RunPod. Options: {valid}")
    return canonical


def proxy_url(pod_id: str, port: int) -> str:
    return f"https://{pod_id}-{port}.proxy.runpod.net"


def watchdog_script(timeout_secs: int) -> str:
    """In-Pod watchdog: deletes the Pod after --timeout.

    The PID 1 shell runs the server as a child, so the watchdog can kill the
    child and let PID 1 exit; `restarts.terminateOnExit` then deletes the Pod
    even when no delete tool, key scope or network access works (signals to
    PID 1 with default handlers are ignored inside the container). Delete
    calls have bounded timeouts so a wedged network cannot keep the watcher
    alive.
    """
    seconds = max(1, int(timeout_secs))
    return (
        '"$@" &\n'
        'server_pid=$!\n'
        '(\n'
        f'  sleep {seconds}\n'
        '  if command -v runpodctl >/dev/null 2>&1 && [ -n "$RUNPOD_POD_ID" ]; then\n'
        '    timeout 15 runpodctl pod delete "$RUNPOD_POD_ID" >/dev/null 2>&1 || true\n'
        '  fi\n'
        '  if command -v curl >/dev/null 2>&1 && [ -n "$RUNPOD_API_KEY" ] && [ -n "$RUNPOD_POD_ID" ]; then\n'
        '    curl -fsS --connect-timeout 5 --max-time 15 -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" '
        '"https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" >/dev/null 2>&1 || true\n'
        '  fi\n'
        '  kill -TERM "$server_pid" 2>/dev/null || true\n'
        '  sleep 5\n'
        '  kill -KILL "$server_pid" 2>/dev/null || true\n'
        ') &\n'
        'watchdog_pid=$!\n'
        'stop_server() {\n'
        '  trap - HUP INT TERM\n'
        '  kill "$watchdog_pid" 2>/dev/null || true\n'
        '  kill -TERM "$server_pid" 2>/dev/null || true\n'
        '  exit "$1"\n'
        '}\n'
        "trap 'stop_server 129' HUP\n"
        "trap 'stop_server 130' INT\n"
        "trap 'stop_server 143' TERM\n"
        'wait "$server_pid"\n'
        'status=$?\n'
        'kill "$watchdog_pid" 2>/dev/null || true\n'
        'exit "$status"\n'
    )


@functools.lru_cache(maxsize=64)
def _repo_needs_token(repo: str) -> bool:
    """True when the Hugging Face repo is gated/private (anonymous read fails)."""
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            info = HfApi(token=False).model_info(repo, timeout=10)
            return bool(getattr(info, "gated", False))
        except (GatedRepoError, RepositoryNotFoundError):
            return True
        except Exception:
            return False
    except Exception:
        return False


def _hf_token_needed(config: Any) -> bool:
    """Whether the model download needs HF_TOKEN (gated/private Hub repo)."""
    raw = str(getattr(config, "gguf_model", "") or getattr(config, "model_id", "") or "").strip()
    if not raw or raw.startswith(("/", ".", "~")) or "://" in raw:
        return False
    repo = raw.split(":", 1)[0]
    return _repo_needs_token(repo) if repo else False


def build_pod_request(
    config: Any,
    *,
    image: str,
    serve_cmd: list[str],
    gpu_id: str,
    pod_name: str,
    stop_at: datetime,
    disk_gb: int = DEFAULT_DISK_GB,
) -> dict[str, Any]:
    endpoint_key = str(getattr(config, "api_key", "") or "").strip()
    if not endpoint_key:
        raise ValueError("RunPod proxy URL is public: an endpoint API key is required")
    timeout_secs = int(getattr(config, "timeout_secs", DEFAULT_TIMEOUT_SECS) or DEFAULT_TIMEOUT_SECS)
    port = int(getattr(config, "port", DEFAULT_PROXY_PORT) or DEFAULT_PROXY_PORT)
    env = {"LLAMA_API_KEY": endpoint_key}
    hf_token = str(getattr(config, "hf_token", "") or "").strip()
    # RunPod secrets require the secrets:write scope and a pre-created secret (`{{ RUNPOD_SECRET_<name> }}`),
    # so they are not practical for a per-run key; send HF_TOKEN only when the Hub repo is gated/private.
    if hf_token and _hf_token_needed(config):
        env["HF_TOKEN"] = hf_token
    return {
        "name": pod_name,
        "image": image,
        "entrypoint": ["/bin/sh", "-c", watchdog_script(timeout_secs), "sh"],
        "cmd": serve_cmd,
        "ports": [f"{port}/http"],
        "disk": int(disk_gb),
        "env": env,
        "gpu": {"id": gpu_id, "count": 1, "minCudaVersion": min_cuda_for_image(image)},
        "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
    }


def build_serve_cmd(config: Any) -> list[str]:
    """The engine command; llama.cpp gets LLAMA_API_KEY only in env, custom engines get {api_key} in argv."""
    from src.engines import get_engine

    engine = get_engine()
    model = str(getattr(config, "model_id", "") or "")
    gguf_filename = str(getattr(config, "gguf_filename", "") or "")
    extra_args = str(getattr(config, "extra_args", "") or "")
    endpoint_key = str(getattr(config, "api_key", "") or "").strip()
    if engine.name == "llamacpp" and gguf_filename:
        if gguf_filename.lower().endswith(".gguf"):
            extra_args = " ".join(p for p in (f"--hf-file {shlex.quote(gguf_filename)}", extra_args.strip()) if p)
        else:
            model = f"{model}:{gguf_filename}"
    return external_engine_serve_cmd(
        engine,
        model,
        endpoint_key,
        provider_display="RunPod",
        port=int(getattr(config, "port", DEFAULT_PROXY_PORT) or DEFAULT_PROXY_PORT),
        ctx_size=int(getattr(config, "ctx_size", 65536) or 65536),
        ctk=str(getattr(config, "ctk", "q8_0") or "q8_0"),
        ctv=str(getattr(config, "ctv", "q8_0") or "q8_0"),
        batch_size=int(getattr(config, "batch_size", 8192) or 8192),
        ubatch_size=int(getattr(config, "ubatch_size", 2048) or 2048),
        ngl=int(getattr(config, "ngl", 999) or 999),
        dflash_model=str(getattr(config, "dflash_model", "") or ""),
        spec_type=str(getattr(config, "spec_type", "ngram-mod") or "ngram-mod"),
        spec_draft_n_max=int(getattr(config, "spec_draft_n_max", 7) or 7),
        extra_args=extra_args,
    )


def _safe_sid(sid: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(sid or "current"))[:40]


def _safe_tier(tier: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in str(tier or "gpu"))[:20]


def _pod_name(sid: str, tier: str) -> str:
    return f"modserve-{_safe_sid(sid)}-{_safe_tier(tier)}-{secrets.token_hex(3)}"


def _session_pod_pattern(sid: str) -> re.Pattern[str]:
    """Exact generated Pod name pattern for a session (handles sanitised/truncated sids)."""
    tiers = "|".join(re.escape(_safe_tier(name)) for name in GPU_IDS)
    return re.compile(
        rf"^modserve-{re.escape(_safe_sid(sid))}-(?i:{tiers})-[0-9a-fA-F]{{6}}$"
    )


def _create_pod_with_recovery(key: str, payload: dict[str, Any], pod_name: str) -> dict[str, Any]:
    """Create a Pod; on a lost/ambiguous response retry with the same Idempotency-Key and look it up by name."""
    deadline = time.time() + CREATE_RECOVERY_SECONDS
    attempts = 0
    failure: RunPodError | None = None
    while True:
        if attempts < CREATE_ATTEMPTS:
            attempts += 1
            try:
                pod = create_pod(key, payload, idempotency_key=pod_name)
                if pod.get("id"):
                    return pod
                failure = RunPodError("RunPod create response has no pod id")
            except RunPodError as exc:
                if exc.status is not None and 400 <= exc.status < 500 and exc.status != 409:
                    raise
                failure = exc
        try:
            found = next((p for p in list_pods(key) if p.get("name") == pod_name and p.get("id")), None)
        except RunPodError as exc:
            found = None
            failure = failure or exc
        if found:
            return found
        if time.time() >= deadline:
            break
        time.sleep(min(1.0, max(0.0, deadline - time.time())))
    detail = f" ({failure})" if failure else ""
    raise RunPodError(
        f"RunPod did not confirm whether Pod '{pod_name}' was created{detail}; "
        "check `modserve ps --provider runpod` and delete it with "
        f"`modserve cancel --provider runpod --session {pod_name}` if it exists."
    )


def _health_ok(url: str, endpoint_key: str) -> bool:
    headers = {"Authorization": f"Bearer {endpoint_key}"} if endpoint_key else {}
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            return int(getattr(response, "status", 200)) == 200
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return False


def _wait_for_health(
    api_key_value: str,
    base_url: str,
    health_path: str,
    pod_id: str,
    deadline: float,
    endpoint_key: str,
) -> tuple[bool, str]:
    if not health_path.startswith("/"):
        health_path = "/" + health_path
    health_url = base_url + health_path
    last_status_check = 0.0
    status = ""
    while time.time() < deadline:
        now = time.time()
        if now - last_status_check >= STATUS_POLL_SECONDS:
            last_status_check = now
            try:
                pod = get_pod(api_key_value, pod_id)
                status = str(pod.get("status") or status)
                if status in ("ERROR", "EXITED", "TERMINATED"):
                    return False, status
            except RunPodError as exc:
                if exc.status == 404:
                    return False, "TERMINATED"
        if _health_ok(health_url, endpoint_key):
            return True, status or "RUNNING"
        time.sleep(min(HEALTH_POLL_SECONDS, max(0.0, deadline - time.time())))
    return False, "timeout"


def _delete_pod_quietly(key: str, pod_id: str) -> bool:
    last: RunPodError | None = None
    for attempt in range(3):
        try:
            delete_pod(key, pod_id)
            return True
        except RunPodError as exc:
            if exc.status == 404:
                return True
            last = exc
            if attempt < 2:
                time.sleep(1)
    print(
        f"  ⚠ Could not delete Pod {pod_id}: {last}. "
        f"Delete it with: modserve cancel --provider runpod --session {pod_id}",
        flush=True,
    )
    return False


def _resolve_pod(key: str, sid: str) -> tuple[str, dict[str, Any]]:
    from src.local_sessions import load_local_sessions

    rec = load_local_sessions().get(sid)
    local_rec = rec if rec and rec.get("provider") == "runpod" else {}
    if local_rec.get("pod_id"):
        return str(local_rec["pod_id"]), local_rec
    pods = list_pods(key)
    pod = next((p for p in pods if str(p.get("id")) == sid), None)
    if pod is None:
        matches = [p for p in pods if str(p.get("name")) == sid]
        if len(matches) > 1:
            names = ", ".join(str(p.get("id") or "?") for p in matches)
            raise RunPodError(f"Multiple RunPod Pods match session '{sid}' ({names}); pass the Pod id instead.")
        pod = matches[0] if matches else None
    if pod is None:
        pattern = _session_pod_pattern(sid)
        matches = [p for p in pods if pattern.match(str(p.get("name") or ""))]
        if len(matches) > 1:
            names = ", ".join(f"{p.get('id') or '?'} ({p.get('name')})" for p in matches)
            raise RunPodError(
                f"Multiple RunPod Pods match session '{sid}' ({names}); pass the Pod id instead."
            )
        pod = matches[0] if matches else None
    if pod is None:
        return "", local_rec or {}
    return str(pod.get("id") or ""), local_rec or pod


class RunPodProvider:
    info: ProviderInfo = RUNPOD_INFO

    def __init__(self) -> None:
        self._catalog_loaded_at = 0.0

    def api_key(self) -> str:
        return api_key()

    def is_authenticated(self) -> bool:
        return bool(self.api_key())

    def check_available(self) -> bool:
        return True

    def ensure_auth(self) -> bool:
        if self.api_key():
            return True
        print("  RunPod API key not found.")
        print(f"  Create one at {RUNPOD_CONSOLE_CREDENTIALS} (scopes: pods:write, pods:read, catalog:read, billing:read).")
        print("  Run:  modserve auth --provider runpod")
        print("  Or:   export RUNPOD_API_KEY=...")
        return False

    def auth(self) -> None:
        print("  RunPod API key: create one at")
        print(f"    {RUNPOD_CONSOLE_CREDENTIALS}")
        print("  Paste it below (saved to the provider config, 0600), or set RUNPOD_API_KEY.")
        try:
            value = getpass.getpass("  RunPod API key: ").strip()
        except (EOFError, KeyboardInterrupt):
            value = ""
        if value:
            cfg = load_provider_config("runpod")
            cfg["api_key"] = value
            save_provider_config("runpod", cfg)
            print("  RunPod API key saved.")
        else:
            print("  No key saved.")

    def balance(self) -> dict[str, str]:
        key = self.api_key()
        if not key:
            return {}
        with contextlib.suppress(Exception):
            self.refresh_catalog()
        try:
            data = fetch_balance(key)
            amount = float(data["balanceAmount"])
        except Exception:
            return {}
        mode = str(data.get("billingMode") or "").strip()
        return {"balance": f"${amount:.2f}" + (f" ({mode})" if mode else "")}

    def normalize_gpu(self, gpu_tier: str) -> str:
        return normalise_gpu(gpu_tier)

    def refresh_catalog(self) -> list[dict[str, Any]]:
        key = self.api_key()
        if not key:
            raise RunPodError("RunPod API key not found")
        gpus = fetch_catalog(key)
        by_id = {str(g.get("id")): g for g in gpus if g.get("id")}
        tiers: dict[str, dict[str, Any]] = {}
        for tier, gpu_id in GPU_IDS.items():
            gpu = by_id.get(gpu_id)
            spec = MACHINE_SPECS.get(tier)
            if not gpu or spec is None:
                continue
            prices = gpu.get("price") if isinstance(gpu.get("price"), dict) else {}
            # Pods default to SECURE cloud; fall back to community only when secure is absent.
            price = prices.get("secure")
            if price is None:
                price = prices.get("community")
            hourly = _valid_price(price)
            if hourly is None:
                continue
            memory = int(gpu.get("memory") or spec.vram_gb)
            available = str(gpu.get("availability") or "").upper() != "NONE"
            tiers[tier] = machine_tier(
                tier, vram=memory, rank=spec.rank,
                cost_per_hour=hourly, available=available,
            )
        if not tiers:
            raise RunPodError("RunPod catalog returned no supported GPUs with a price")
        self.info.gpu_tiers.clear()
        self.info.gpu_tiers.update(tiers)
        self._catalog_loaded_at = time.time()
        return gpus

    def max_price_limit(self, vram_gb: float, override: str = "") -> float:
        value = configured_max_price("runpod", override)
        if value is None:
            return default_max_price(vram_gb)
        if not math.isfinite(value):
            raise ValueError("Invalid max price: must be a finite positive number")
        return value

    def selection_tiers(self, max_price: str = "", *, only_available: bool = True) -> dict[str, dict[str, Any]]:
        self.max_price_limit(0, max_price)  # validate override/config (including nan/inf) even before a catalog
        # Resolve RunPod's provider-specific ceiling per VRAM band, then let the core filter each band.
        groups: dict[str, dict[str, dict[str, Any]]] = {}
        for name, tier in self.info.gpu_tiers.items():
            if _valid_price(tier.get("cost_per_hour")) is None:
                continue
            limit = self.max_price_limit(float(tier.get("vram", 0)), max_price)
            groups.setdefault(f"{limit:.10g}", {})[name] = tier
        out: dict[str, dict[str, Any]] = {}
        for limit, tiers in groups.items():
            out.update(selection_tiers_for(tiers, "runpod", limit, only_available=only_available))
        return out

    def price_problem(self, gpu_tier: str, max_price: str = "") -> str:
        tier = self.info.gpu_tiers.get(gpu_tier)
        limit = self.max_price_limit(float((tier or {}).get("vram", 0) or 0), max_price)
        if tier is not None and _valid_price(tier.get("cost_per_hour")) is None:
            return f"{gpu_tier} price is unknown; cannot verify it against the max hourly price."
        return price_problem_for(gpu_tier, self.info.gpu_tiers, "runpod", f"{limit:.10g}")

    def estimate_cost(
        self,
        gpu_tier: str,
        timeout_secs: int,
        *,
        disk_gb: int | None = None,
        model_size_gb: float | None = None,
    ) -> CostEstimate:
        del model_size_gb  # Runpod does not charge data ingress/egress (https://docs.runpod.io/pods/pricing)
        hours = max(0, int(timeout_secs)) / 3600.0
        disk = max(0, int(disk_gb)) if disk_gb is not None else self._disk_gb()
        storage = disk * STORAGE_USD_PER_GB_MONTH / HOURS_PER_MONTH
        rate = _valid_price((self.info.gpu_tiers.get(gpu_tier) or {}).get("cost_per_hour"))
        if rate is None:
            return CostEstimate(storage_per_hour=storage, unit="usd", duration_hours=hours)
        hourly = rate + storage
        return CostEstimate(
            gpu_per_hour=rate,
            storage_per_hour=storage,
            total_session=hourly * hours,
            hourly_total=hourly,
            unit="usd",
            duration_hours=hours,
        )

    def _disk_gb(self) -> int:
        return int(load_provider_config("runpod").get("disk_gb") or DEFAULT_DISK_GB)

    def _catalog_stale(self, tiers: list[str]) -> bool:
        """True when the catalog must be refreshed before trusting prices."""
        if not self.info.gpu_tiers:
            return True
        if self._catalog_loaded_at == 0:  # seeded catalog: refresh only when a candidate has no known price
            for raw in tiers:
                try:
                    canonical = normalise_gpu(raw)
                except ValueError:
                    continue
                if _valid_price((self.info.gpu_tiers.get(canonical) or {}).get("cost_per_hour")) is None:
                    return True
            return False
        return time.time() - self._catalog_loaded_at > CATALOG_TTL_SECONDS

    def usage(self) -> None:
        if not self.ensure_auth():
            return
        try:
            data = fetch_balance(self.api_key())
        except RunPodError as exc:
            print(f"  {exc}")
            return
        amount = data.get("balanceAmount")
        mode = data.get("billingMode", "")
        if amount is not None:
            print(f"  RunPod account balance: ${float(amount):.2f}" + (f" ({mode})" if mode else ""))
        print(f"  Billing dashboard: {RUNPOD_CONSOLE_BILLING}")

    def ps(self) -> None:
        if not self.ensure_auth():
            return
        try:
            pods = list_pods(self.api_key())
        except RunPodError as exc:
            print(f"  {exc}")
            return
        if not pods:
            print("  No active Pods.")
            return
        for pod in pods:
            pod_id = str(pod.get("id", "?"))
            name = str(pod.get("name", ""))
            status = str(pod.get("status", "?"))
            gpu = pod.get("gpu") or {}
            gpu_label = str(gpu.get("id", "?")) if isinstance(gpu, dict) else "?"
            cost = pod.get("cost")
            cost_label = f"${float(cost):.2f}/h" if isinstance(cost, (int, float)) else "?"
            print(f"  {pod_id:22s}  {status:12s}  {gpu_label:34s}  {cost_label:8s}  {name}")

    def cancel(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        key = self.api_key()
        try:
            pod_id, _rec = _resolve_pod(key, sid)
        except RunPodError as exc:
            print(f"  {exc}")
            return
        if not pod_id:
            print(f"  Pod for session '{sid}' not found.")
            return
        try:
            existed = delete_pod(key, pod_id)
        except RunPodError as exc:
            print(f"  {exc}")
            return
        from src.local_sessions import load_local_sessions, remove_local_session

        for local_sid, local_rec in load_local_sessions().items():
            if local_sid == sid or local_rec.get("pod_id") == pod_id:
                remove_local_session(local_sid)
        if existed:
            print(f"  Pod '{pod_id}' deleted.")
        else:
            print(f"  Pod '{pod_id}' was already deleted.")

    def open(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        key = self.api_key()
        try:
            pod_id, rec = _resolve_pod(key, sid)
        except RunPodError as exc:
            print(f"  {exc}")
            return
        if not pod_id:
            print(f"  Pod for session '{sid}' not found.")
            return
        url = str(rec.get("url") or "")
        if not url:
            port = int(rec.get("port") or DEFAULT_PROXY_PORT)
            url = proxy_url(pod_id, port)
        import webbrowser

        webbrowser.open(url)
        print(f"  Opened: {url}")

    def deploy(self) -> None:
        print("  `deploy` is not supported on RunPod.")
        print("  RunPod Pods are on-demand and keep billing until deleted; use `run` with a timeout.")
        print("  Use Modal for persistent OpenAI-compatible API deploys:")
        print("    modserve deploy --provider modal --gguf-model <repo>")

    def extend(self) -> None:
        print("  `extend` is not supported on RunPod.")
        print("  RunPod Pods end at --timeout (and are deleted); start a new run for more time.")

    def run(self, config: Any, keep_alive: bool = False) -> int:
        if not self.ensure_auth():
            return 1
        if keep_alive:
            print("  --keep-alive is not supported on RunPod (the Pod keeps billing until deleted).")
            print("  Use Modal for detached/persistent sessions: modserve run --provider modal --keep-alive ...")
            return 1
        key = self.api_key()
        endpoint_key = str(getattr(config, "api_key", "") or "").strip()
        if not endpoint_key:
            print("  RunPod proxy URLs are public: an endpoint API key is mandatory (--api-key or MODSERVE_API_KEY).")
            return 1
        hf_token = str(getattr(config, "hf_token", "") or "").strip()
        secrets_to_scrub = (endpoint_key, hf_token, key)
        image = str(getattr(config, "image", "") or "").strip()
        if not image:
            from src.providers import DEFAULT_DOCKER_IMAGE, resolve_docker_image

            image = resolve_docker_image(
                str(getattr(config, "model_id", "")), "",
                str(getattr(config, "gguf_filename", "")),
            ) or DEFAULT_DOCKER_IMAGE
        try:
            serve_cmd = build_serve_cmd(config)
        except Exception as exc:
            print(f"  Could not build the server command: {_scrub(str(exc), *secrets_to_scrub)}")
            return 1
        from src.engines import get_engine

        health_path = get_engine().health_path
        disk_gb = self._disk_gb()
        timeout_secs = int(getattr(config, "timeout_secs", DEFAULT_TIMEOUT_SECS) or DEFAULT_TIMEOUT_SECS)
        capacity_wait = max(0, int(getattr(config, "capacity_wait", 0) or 0))
        port = int(getattr(config, "port", DEFAULT_PROXY_PORT) or DEFAULT_PROXY_PORT)
        sid = str(getattr(config, "sid", "current") or "current")
        max_price = str(getattr(config, "max_price", "") or "")
        tiers: list[str] = []
        for raw in (getattr(config, "gpu_tier", ""), *tuple(getattr(config, "fallback_gpus", ()) or ())):
            tier = str(raw or "").strip()
            if tier and tier not in tiers:
                tiers.append(tier)
        try:
            self.max_price_limit(0, max_price)  # validate before any API call or Pod creation
            if self._catalog_stale(tiers):
                self.refresh_catalog()
        except (ValueError, RunPodError) as exc:
            print(f"  RunPod error: {_scrub(str(exc), *secrets_to_scrub)}", flush=True)
            return 1
        if hf_token and _hf_token_needed(config):
            print(
                "  ⚠ HF_TOKEN is sent in the Pod env (visible in the RunPod API/console). "
                "RunPod secrets require the secrets:write scope; create one manually to avoid plaintext env.",
                flush=True,
            )

        from src.local_sessions import remove_local_session, save_local_session, update_local_session

        previous: dict[int, Any] = {}
        stop_signal = [0]
        creating = [True]
        cleaning = [False]
        pod_id = ""
        pod_name = ""
        active_tier = str(getattr(config, "gpu_tier", "") or "")
        active_rate = 0.0
        deleted = False
        session_saved = False

        def _handle_signal(sig: int, _frame: Any) -> None:
            if cleaning[0]:
                return
            stop_signal[0] = sig
            if not creating[0] or _RETRY_SLEEPING.get():
                raise _Stopped(sig)

        names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
        for name in names:
            sig = int(getattr(signal, name))
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

        stop_token = _RUN_STOP.set(stop_signal)
        try:
            last_exc: RunPodError | None = None
            capacity_deadline = time.time() + capacity_wait
            waiting_notice = False
            pod: dict[str, Any] | None = None
            while pod is None:
                capacity_exc: RunPodError | None = None
                for index, tier in enumerate(tiers):
                    if stop_signal[0]:
                        raise _Stopped(stop_signal[0])
                    try:
                        canonical = normalise_gpu(tier)
                    except ValueError as exc:
                        last_exc = RunPodError(str(exc))
                        if index + 1 < len(tiers):
                            continue
                        raise last_exc from None
                    problem = self.price_problem(canonical, max_price)
                    if problem:
                        last_exc = RunPodError(problem)
                        if index + 1 < len(tiers):
                            print(f"  Skipping {canonical}: {problem}", flush=True)
                            continue
                        raise last_exc
                    limit = self.max_price_limit(float(MACHINE_SPECS[canonical].vram_gb), max_price)
                    gpu_id = GPU_IDS[canonical]
                    pod_name = _pod_name(sid, canonical)
                    created_at = time.time()
                    deadline = created_at + timeout_secs
                    stop_at = datetime.now(timezone.utc) + timedelta(
                        seconds=timeout_secs + STOP_AT_MARGIN_SECONDS
                    )
                    payload = build_pod_request(
                        config, image=image, serve_cmd=serve_cmd, gpu_id=gpu_id,
                        pod_name=pod_name, stop_at=stop_at, disk_gb=disk_gb,
                    )
                    if stop_signal[0]:
                        raise _Stopped(stop_signal[0])
                    creating[0] = True
                    try:
                        pod = _create_pod_with_recovery(key, payload, pod_name)
                    except RunPodError as exc:
                        creating[0] = False
                        if stop_signal[0]:
                            print(f"  RunPod error: {_scrub(str(exc), *secrets_to_scrub)}", flush=True)
                            raise _Stopped(stop_signal[0]) from None
                        last_exc = exc
                        if exc.status in (400, 403):
                            if index + 1 < len(tiers):
                                print(
                                    f"  RunPod could not place {canonical} "
                                    f"({_scrub(str(exc), *secrets_to_scrub)}); trying {tiers[index + 1]}...",
                                    flush=True,
                                )
                                continue
                            capacity_exc = exc
                            break
                        raise
                    pod_id = str(pod.get("id") or "")
                    if not pod_id:
                        raise RunPodError("RunPod create response has no pod id")
                    actual_cost = _valid_price(pod.get("cost"))
                    if actual_cost is None:
                        raise RunPodError(f"Created Pod {pod_id} has an unknown hourly cost; deleting it.")
                    if actual_cost > limit + 1e-9:
                        raise RunPodError(
                            f"Created Pod {pod_id} costs ${actual_cost:.2f}/h, above the max hourly price "
                            f"${limit:.2f}; deleting it."
                        )
                    active_tier = canonical
                    active_rate = actual_cost
                    break
                if pod is not None:
                    break
                if stop_signal[0]:
                    raise _Stopped(stop_signal[0])
                now = time.time()
                if capacity_exc is None or now >= capacity_deadline:
                    raise capacity_exc or last_exc or RunPodError("Pod creation failed")
                if not waiting_notice:
                    print(f"  No RunPod capacity right now; retrying for up to {capacity_wait}s...", flush=True)
                    waiting_notice = True
                remaining = max(0.0, capacity_deadline - now)
                creating[0] = False
                time.sleep(min(CAPACITY_POLL_SECONDS, remaining))
                if stop_signal[0]:
                    raise _Stopped(stop_signal[0])
                if time.time() >= capacity_deadline:
                    raise capacity_exc
            if not pod_id:
                raise last_exc or RunPodError("Pod creation failed")
            creating[0] = False
            save_local_session(sid, {
                "provider": "runpod", "pod_id": pod_id, "pod_name": pod_name,
                "model_id": str(getattr(config, "model_id", "")),
                "gpu": active_tier, "hourly_cost": active_rate, "timeout": timeout_secs,
                "ctx_size": int(getattr(config, "ctx_size", 0) or 0),
                "port": port, "api_key": endpoint_key, "url": "", "pid": os.getpid(),
            })
            session_saved = True
            if active_tier != str(getattr(config, "gpu_tier", "")):
                print(f"  Running on {active_tier} instead of {config.gpu_tier} (${active_rate:.2f}/h).", flush=True)
            if stop_signal[0]:
                return 0 if stop_signal[0] == signal.SIGINT else 143
            print(f"  RunPod Pod {pod_id} created ({active_tier}, {image.rsplit('/', 1)[-1]}).", flush=True)
            print("  Waiting for the model to load...", flush=True)
            base_url = proxy_url(pod_id, port)
            ok, status = _wait_for_health(key, base_url, health_path, pod_id, deadline, endpoint_key)
            if stop_signal[0]:
                return 0 if stop_signal[0] == signal.SIGINT else 143
            if not ok:
                if status == "timeout":
                    print("  Startup health check timed out; deleting the Pod.", flush=True)
                else:
                    print(f"  Pod ended before becoming healthy (status: {status}).", flush=True)
                return 1
            update_local_session(sid, url=base_url, started_at=time.time())
            print("  Provider: RunPod (runpod)")
            print(f"  GPU:      {active_tier} (${active_rate:.2f}/h)")
            print(f"  Pod:      {pod_id}")
            print(f"  URL:  {base_url}", flush=True)
            print(f"  API:  {base_url}/v1/chat/completions", flush=True)
            print("  Ctrl+C deletes the Pod. Leave this process running while using the API.", flush=True)

            next_status_check = time.time() + STATUS_POLL_SECONDS
            while time.time() < deadline:
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                now = time.time()
                if now >= next_status_check:
                    next_status_check = now + STATUS_POLL_SECONDS
                    try:
                        pod_now = get_pod(key, pod_id)
                        state = str(pod_now.get("status") or "")
                        if state in ("ERROR", "EXITED", "TERMINATED"):
                            print(f"  Pod ended (status: {state}).", flush=True)
                            return 1
                    except RunPodError as exc:
                        if exc.status == 404:
                            print("  Pod was deleted outside modserve.", flush=True)
                            return 1
                time.sleep(min(SESSION_POLL_SECONDS, max(0.0, deadline - time.time())))
            print("  Session timeout reached; deleting the Pod.", flush=True)
            return 0
        except _Stopped as exc:
            print("\n  Interrupted.", flush=True)
            return 0 if exc.sig == signal.SIGINT else 143
        except RunPodError as exc:
            print(f"  RunPod error: {_scrub(str(exc), *secrets_to_scrub)}", flush=True)
            return 1
        except KeyboardInterrupt:
            print("\n  Interrupted.", flush=True)
            return 0
        finally:
            cleaning[0] = True
            _RUN_STOP.reset(stop_token)
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            if pod_id and not deleted:
                deleted = _delete_pod_quietly(key, pod_id)
                if deleted:
                    print(f"  Pod {pod_id} deleted.", flush=True)
            if pod_id and deleted:
                remove_local_session(sid)
            elif pod_id:
                print(f"  Pod {pod_id} may still be running: modserve cancel --provider runpod --session {pod_id}", flush=True)
            elif session_saved:
                remove_local_session(sid)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if pod_id and not deleted and sys.exc_info()[0] is None:
                return 1
