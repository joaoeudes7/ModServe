"""Vast.ai GPU instances provider (REST API v0/v1, direct offers, cloudflared quick tunnel, pay-per-second)."""
from __future__ import annotations

import hashlib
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
from dataclasses import dataclass
from typing import Any

from src.sizing import USABLE_VRAM_FRACTION, vram_load

from . import (
    LLM_GPU_TIERS,
    MACHINE_SPECS,
    CostEstimate,
    ProviderInfo,
    configured_max_price,
    default_max_price,
    load_provider_config,
    machine_tier,
    min_cuda_for_image,
    normalize_llm_gpu,
    price_problem_for,
    save_provider_config,
    selection_tiers_for,
    remote_serve_cmd,
    USER_AGENT,
)
from .hooks import hook_env, post_start_shell, pre_start_shell

API_BASE = "https://console.vast.ai"
API_KEY_URL = "https://cloud.vast.ai/manage-keys/"
DEFAULT_DISK_GB = 50
DEFAULT_PORT = 8080
MIN_RELIABILITY = 0.98
MIN_GPU_VRAM_GB = 16
HEALTH_TIMEOUT_SECONDS = 900
LOG_FETCH_ATTEMPTS = 6
LOG_FETCH_DELAY_SECONDS = 1.5
STATUS_POLL_SECONDS = 10
HEALTH_POLL_SECONDS = 3
SESSION_POLL_SECONDS = 1
SESSION_HEALTH_POLL_SECONDS = 5
SESSION_HEALTH_FAILURE_LIMIT = 3
MAX_RENT_ATTEMPTS = 5
CREATE_RECOVERY_SECONDS = 15
TUNNEL_MARKER = "MODSERVE_TUNNEL="
TUNNEL_FAILED = "failed"  # the instance printed an empty marker: it has no tunnel and never will
TUNNEL_RE = re.compile(r"https://[A-Za-z0-9-]+\.trycloudflare\.com")
VAST_SEARCH_LIMIT = 1000
# Pinned cloudflared release + official GitHub release SHA256 digests (verified on instance download).
CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED_SHA256 = {
    "cloudflared-linux-amd64": "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2",
    "cloudflared-linux-arm64": "4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947",
}

# Offer `gpu_name` display names accepted by the search filter; keys are MACHINE_SPECS tier names.
VAST_GPU_NAMES: dict[str, tuple[str, ...]] = {
    "RTX 4060 Ti": ("RTX 4060 Ti",),
    "RTX 3090": ("RTX 3090",),
    "RTX 4090": ("RTX 4090",),
    "A30": ("A30",),
    "RTX 5090": ("RTX 5090",),
    "A100": ("A100 PCIE", "A100 SXM4"),
    "RTX A6000": ("RTX A6000",),
    "A40": ("A40",),
    "L40S": ("L40S",),
    "A100-80GB": ("A100 PCIE", "A100 SXM4"),
    "H100": ("H100 PCIE", "H100 SXM"),
}

# Static shape for pickers before the first catalog refresh; prices come from POST /api/v0/bundles/.
VAST_GPU_TIERS: dict[str, dict[str, Any]] = {
    name: machine_tier(name, available=True) for name in LLM_GPU_TIERS
}

VAST_INFO = ProviderInfo(
    name="vast",
    display_name="Vast.ai",
    focus="On-demand marketplace GPU instances (Docker images via REST API, per-second billing)",
    free_tier="None; prepaid account credit",
    paid_plans="Pay-per-second on-demand instances (GPU + allocated disk storage + bandwidth)",
    idle_behavior="Stopped instances keep billing storage; modserve destroys them on exit/timeout",
    gpus="RTX 4060 Ti, RTX 3090, RTX 4090, A30, RTX 5090, RTX A6000, A40, L40S, A100 40/80GB, H100 80GB",
    credit_expiry="Prepaid credit does not expire",
    supports_deploy=False,
    supports_extend=False,
    supports_persistent_volumes=False,
    gpu_tiers=VAST_GPU_TIERS,
    cost_unit="usd",
    external_runner=True,
    uses_docker_image=True,
    requires_cli=False,
    cheapest_gpu=True,
    supports_gpu_fallback=False,
    requires_endpoint_api_key=True,
    account_key_in_config=True,
    confirm_in_run=True,
    max_timeout_secs=24 * 3600,
)


class VastError(RuntimeError):
    """Vast.ai API failure; `status` is None when no HTTP response arrived."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class _Stopped(Exception):
    def __init__(self, sig: int):
        super().__init__(f"signal {sig}")
        self.sig = sig


@dataclass(frozen=True)
class OfferRequirements:
    """Pure inputs for select_offers (sizing comes from sizing.py in the caller)."""

    required_vram_gb: float
    model_size_gb: float | None = None
    timeout_secs: int = 14400
    disk_gb: int = DEFAULT_DISK_GB
    min_cuda: str = "12.1"
    gpu: str = ""  # optional canonical tier filter
    max_price: float | None = None  # explicit hourly ceiling override; None = default by GPU VRAM
    min_reliability: float = MIN_RELIABILITY


def api_key() -> str:
    """VAST_API_KEY or provider config (`api_key` / `vast_api_key`)."""
    env = os.environ.get("VAST_API_KEY", "").strip()
    if env:
        return env
    cfg = load_provider_config("vast")
    return str(cfg.get("api_key") or cfg.get("vast_api_key") or "").strip()


def _scrub(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Turn API redirects into HTTPError: urllib drops POST bodies and fails on PUT/307/308."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _open_api(request: urllib.request.Request, timeout: float = 30):
    return _OPENER.open(request, timeout=timeout)


def _error_message(exc: urllib.error.HTTPError, body: str, key: str) -> str:
    detail = ""
    try:
        data = json.loads(body) if body else {}
    except ValueError:
        data = {}
    if isinstance(data, dict):
        parts = [str(data.get("msg") or data.get("detail") or "").strip()]
        error = str(data.get("error") or "").strip()
        if error:
            parts.append(error)
        detail = ": ".join(p for p in parts if p)
    if not detail:
        detail = exc.reason or exc.msg or f"HTTP {exc.code}"
    return _scrub(f"Vast.ai API {exc.code}: {detail}", key)


def _request(
    method: str,
    path: str,
    key: str,
    *,
    payload: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    timeout: float = 30,
) -> Any:
    url = API_BASE + path
    if query:
        clean = {k: v for k, v in query.items() if v is not None and v != ""}
        if clean:
            url += "?" + urllib.parse.urlencode(clean)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _open_api(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read()
            status = int(getattr(response, "status", 200))
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            location = exc.headers.get("location") if exc.headers else None
            where = f" to {location}" if location else ""
            raise VastError(
                _scrub(
                    f"Vast.ai API unexpected redirect (HTTP {exc.code}) for {method} {path}{where}; refusing to follow",
                    key,
                ),
                status=exc.code,
            ) from None
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:
            pass
        raise VastError(_error_message(exc, body, key), status=exc.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise VastError(_scrub(f"Vast.ai API request failed: {reason}", key), status=None) from None
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise VastError(f"Vast.ai API returned invalid JSON (HTTP {status})", status=status) from exc


def _spendable(user: dict[str, Any]) -> float | None:
    """Prepaid funds show up as `credit` while `balance` stays 0; None when neither is reported."""
    values = [_num(user.get(k)) for k in ("credit", "balance")]
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def search_offers(key: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = _request("POST", "/api/v0/bundles/", key, payload=payload)
    offers = data.get("offers", []) if isinstance(data, dict) else []
    return [o for o in offers if isinstance(o, dict)]


def rent_instance(key: str, offer_id: Any, payload: dict[str, Any]) -> dict[str, Any]:
    data = _request("PUT", f"/api/v0/asks/{offer_id}/", key, payload=payload)
    return data if isinstance(data, dict) else {}


def destroy_instance(key: str, instance_id: Any) -> bool:
    """Delete (destroy) an instance. False when it was already gone (404)."""
    try:
        data = _request("DELETE", f"/api/v0/instances/{instance_id}/", key)
    except VastError as exc:
        if exc.status == 404:
            return False
        raise
    if isinstance(data, dict) and data.get("success") is False:
        parts = [str(data.get("msg") or data.get("detail") or "").strip()]
        error = str(data.get("error") or "").strip()
        if error:
            parts.append(error)
        detail = ": ".join(p for p in parts if p) or "success=false"
        raise VastError(_scrub(f"Vast.ai API destroy failed: {detail}", key), status=200)
    return True


def show_instance(key: str, instance_id: Any) -> dict[str, Any]:
    data = _request("GET", f"/api/v0/instances/{instance_id}/", key)
    if not isinstance(data, dict):
        return {}
    inst = data.get("instances")
    if "instances" in data and not inst:  # Vast answers 200 {"instances": null} once the instance is gone
        raise VastError(f"Vast.ai instance {instance_id} not found", status=404)
    return inst if isinstance(inst, dict) else data


def list_instances(key: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    token: str | None = None
    for _ in range(100):
        query: dict[str, Any] = {"limit": 25, "order_by": '[{"col":"id","dir":"asc"}]'}
        if token:
            query["after_token"] = token
        data = _request("GET", "/api/v1/instances/", key, query=query)
        if not isinstance(data, dict):
            break
        out.extend(i for i in data.get("instances", []) if isinstance(i, dict))
        token = data.get("next_token")
        if not token:
            break
    return out


def request_logs(key: str, instance_id: Any, tail: int = 4000) -> str:
    """Ask Vast for instance logs and return the text from the generated URL ('' if not ready yet)."""
    data = _request(
        "PUT", f"/api/v0/instances/request_logs/{instance_id}/", key, payload={"tail": str(tail)},
    )
    url = str(data.get("result_url") or "") if isinstance(data, dict) else ""
    if not url:
        return ""
    for attempt in range(LOG_FETCH_ATTEMPTS):
        try:
            with _open_api(urllib.request.Request(url), timeout=20) as response:  # noqa: S310
                return response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code not in (403, 404):  # the file is only uploaded a few seconds after the request
                return ""
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return ""
        if attempt < LOG_FETCH_ATTEMPTS - 1:
            time.sleep(LOG_FETCH_DELAY_SECONDS)
    return ""


def fetch_user(key: str) -> dict[str, Any]:
    data = _request("GET", "/api/v0/users/current/", key)
    return data if isinstance(data, dict) else {}


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _version_tuple(value: Any) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(value or "").replace("_", ".").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            continue
        parts.append(int(digits))
    return tuple(parts) if parts else (0,)


def _version_ge(have: Any, need: str) -> bool:
    a, b = _version_tuple(have), _version_tuple(need)
    n = max(len(a), len(b))
    a = (*a, *((0,) * (n - len(a))))
    b = (*b, *((0,) * (n - len(b))))
    return a >= b


def _norm_gpu_name(name: Any) -> str:
    return " ".join(str(name or "").replace("_", " ").split()).upper()


def offer_gpu_tier(offer: dict[str, Any]) -> str:
    """Canonical MACHINE_SPECS tier for an offer's `gpu_name` ('' if not one of the supported LLM GPUs)."""
    raw = _norm_gpu_name(offer.get("gpu_name"))
    if not raw:
        return ""
    if raw.startswith("RTX 4060 TI"):
        return "RTX 4060 Ti"
    if raw.startswith("RTX 3090"):
        return "RTX 3090"
    if raw.startswith("RTX 4090"):  # modded 48 GB cards are a different machine (and price) than the 24 GB tier
        return "" if (_num(offer.get("gpu_ram")) or 0.0) > 30 * 1024 else "RTX 4090"
    if raw.startswith("RTX 5090"):
        return "RTX 5090"
    if raw == "A30" or raw.startswith("A30 "):
        return "A30"
    if raw == "A100" or raw.startswith("A100 "):
        vram_mb = _num(offer.get("gpu_ram")) or 0.0
        return "A100-80GB" if vram_mb / 1024.0 >= 75 else "A100"
    if raw.startswith("RTX A6000") or raw == "A6000":
        return "RTX A6000"
    if raw == "A40" or raw.startswith("A40 "):
        return "A40"
    if raw == "L40S" or raw.startswith("L40S "):
        return "L40S"
    if (raw == "H100" or raw.startswith("H100 ")) and "NVL" not in raw:
        return "H100"
    return ""


def _required_cuda(requirements: OfferRequirements, tier: str) -> str:
    need = requirements.min_cuda or "12.1"
    if tier == "RTX 5090":  # Blackwell needs CUDA 12.8 (docs.vast.ai/rtx-5-series)
        need = max((need, "12.8"), key=_version_tuple)
    return need


def _offer_hourly_total(offer: dict[str, Any]) -> float | None:
    """All-in hourly price (GPU + allocated storage, per search allocated_storage); no double count."""
    for key in ("dph_total", "dph"):
        if offer.get(key) is not None:
            value = _num(offer.get(key))  # explicit invalid price is unknown, never replaced silently
            return value if value is not None and value >= 0 else None
    search = offer.get("search")
    if isinstance(search, dict) and search.get("totalHour") is not None:
        value = _num(search.get("totalHour"))
        return value if value is not None and value >= 0 else None
    return None


def estimate_offer_cost(
    offer: dict[str, Any],
    *,
    timeout_secs: int,
    model_size_gb: float | None = None,
    disk_gb: int | None = None,
    priced_disk_gb: int | None = None,
) -> CostEstimate:
    """Single cost model for Vast offers: GPU + storage (all-in `dph_total`), transfer and session total.

    The offer search passes `allocated_storage`, so `dph_total` already includes storage for that allocation;
    `search.gpuCostPerHour`/`search.diskHour` are the breakdown and must never be added on top of `dph_total`.
    When `priced_disk_gb` is known and differs from `disk_gb`, the storage part is rescaled to `disk_gb`.
    """
    hours = max(0, int(timeout_secs)) / 3600.0
    raw_hourly = _offer_hourly_total(offer)
    if raw_hourly is None:
        return CostEstimate(unit="usd", duration_hours=hours)
    search = offer.get("search") if isinstance(offer.get("search"), dict) else {}
    gpu = _num(search.get("gpuCostPerHour"))
    storage = _num(search.get("diskHour"))
    if storage is None:
        storage = _num(offer.get("storage_total_cost"))
    hourly: float | None = raw_hourly
    requested_disk = max(0, int(disk_gb)) if disk_gb is not None else None
    priced_disk = max(0, int(priced_disk_gb)) if priced_disk_gb is not None else None
    monthly = _num(offer.get("storage_cost"))
    adjust = requested_disk is not None and (
        (priced_disk is not None and requested_disk != priced_disk)
        or (priced_disk is None and monthly is not None)
    )
    if adjust:
        new_storage: float | None = None
        if monthly is not None:
            new_storage = monthly * requested_disk / 720.0  # Vast bills storage on a 720 h month
        elif storage is not None and priced_disk is not None and priced_disk > 0:
            new_storage = storage * requested_disk / priced_disk
        if new_storage is not None:
            if storage is not None:
                hourly = raw_hourly - storage + new_storage
            else:
                hourly = gpu + new_storage if gpu is not None else None
            storage = new_storage
        else:
            storage = None
            hourly = None
    transfer: float | None = None
    total: float | None = None
    if hourly is not None and model_size_gb is not None:
        size = max(0.0, float(model_size_gb))
        inet_cost = _num(offer.get("inet_down_cost"))
        inet = _num(offer.get("inet_down"))  # Mbps per Vast docs (offer card: network bandwidth in Mbps)
        transfer = size * inet_cost if inet_cost is not None else None
        download_secs: float | None
        if size <= 0:
            download_secs = 0.0
        elif inet is None or inet <= 0:
            download_secs = None
        else:
            download_secs = size * 8000.0 / inet
        if transfer is not None and download_secs is not None:
            total = hourly * (timeout_secs + download_secs) / 3600.0 + transfer
    # Upload bytes depend on traffic; only a zero upload rate makes them known (free).
    upload_cost = _num(offer.get("inet_up_cost"))
    excludes_upload = total is not None and upload_cost != 0.0
    return CostEstimate(
        gpu_per_hour=gpu,
        storage_per_hour=storage,
        transfer_one_off=transfer,
        total_session=total,
        hourly_total=hourly,
        unit="usd",
        duration_hours=hours,
        excludes_upload=excludes_upload,
    )


def _offer_vram_gb(offer: dict[str, Any]) -> float:
    """`gpu_ram` in the REST API is MB per GPU (CLI shows GB)."""
    mb = _num(offer.get("gpu_ram")) or 0.0
    return mb / 1024.0


def _offer_is_verified(offer: dict[str, Any]) -> bool:
    if offer.get("verified") is True:
        return True
    if str(offer.get("verification") or "").lower() == "verified":
        return True
    return False


def _offer_meets_requirements(offer: dict[str, Any], requirements: OfferRequirements) -> bool:
    """Eligibility filters shared by run's offer selection and the catalog price refresh (price excluded)."""
    if not isinstance(offer, dict):
        return False
    tier = offer_gpu_tier(offer)
    if not tier or tier not in LLM_GPU_TIERS:
        return False
    spec = MACHINE_SPECS.get(tier)
    if spec is None or spec.vram_gb < MIN_GPU_VRAM_GB:
        return False
    if requirements.gpu and tier != requirements.gpu:
        return False
    if (_num(offer.get("num_gpus")) or 0) != 1:
        return False
    if offer.get("rentable") is not True:
        return False
    if not _offer_is_verified(offer):
        return False
    reliability = _num(offer.get("reliability"))
    if reliability is None or reliability < requirements.min_reliability:
        return False
    vram_gb = _offer_vram_gb(offer)
    if vram_gb < MIN_GPU_VRAM_GB - 0.1:  # "16 GB" cards report 16380 MB
        return False
    if requirements.required_vram_gb > 0 and vram_load(requirements.required_vram_gb, vram_gb) > 1.0:
        return False
    if not _version_ge(offer.get("cuda_max_good"), _required_cuda(requirements, tier)):
        return False
    disk_space = _num(offer.get("disk_space"))
    if disk_space is None or disk_space < requirements.disk_gb:
        return False
    if int(_num(offer.get("direct_port_count")) or 0) < 1:
        return False
    if not offer.get("id"):
        return False
    return True


def _validated_max_price(requirements: OfferRequirements) -> float | None:
    if requirements.max_price is None:
        return None
    try:
        value = float(requirements.max_price)
    except (TypeError, ValueError):
        raise ValueError("Max hourly price must be a finite positive number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Max hourly price must be a finite positive number")
    return value


def select_offers(offers: list[dict[str, Any]], requirements: OfferRequirements) -> list[dict[str, Any]]:
    """Filter and rank Vast offers by estimated session cost (pure; no HTTP).

    Requirements: supported LLM GPUs only, >=16 GB, rentable, verified, 1 GPU, reliability >= 0.98,
    enough VRAM (sizing.py), CUDA compatible with the image/GPU, enough disk, a direct port, and the
    hourly price ceiling (explicit override or default by GPU VRAM). Download time and inet_down_cost
    are part of the session cost through `estimate_offer_cost`.
    """
    max_price = _validated_max_price(requirements)
    ranked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for offer in offers:
        if not _offer_meets_requirements(offer, requirements):
            continue
        vram_gb = _offer_vram_gb(offer)
        reliability = _num(offer.get("reliability")) or 0.0
        est = estimate_offer_cost(
            offer,
            timeout_secs=requirements.timeout_secs,
            model_size_gb=requirements.model_size_gb,
            disk_gb=requirements.disk_gb,
            priced_disk_gb=requirements.disk_gb,
        )
        if est.hourly_total is None:
            continue
        limit = max_price if max_price is not None else default_max_price(vram_gb)
        if est.hourly_total > limit + 1e-9:
            continue
        total = est.total_session
        sort_key = (
            total is None,
            total if total is not None else 0.0,
            est.hourly_total,
            -float(reliability),
            str(offer.get("id")),
        )
        ranked.append((sort_key, offer))
    ranked.sort(key=lambda item: item[0])
    return [offer for _, offer in ranked]


def default_max_price_for(vram_gb: float) -> float:
    return default_max_price(vram_gb)


def _safe_sid(sid: str) -> str:
    raw = str(sid or "current")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in raw)
    if len(safe) <= 40:
        return safe
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{safe[:31]}-{digest}"


def _safe_tier(tier: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in str(tier or "gpu"))[:20]


def _instance_label(sid: str, tier: str) -> str:
    return f"modserve-{_safe_sid(sid)}-{_safe_tier(tier)}-{secrets.token_hex(3)}"


def _session_label_pattern(sid: str) -> re.Pattern[str]:
    """Exact generated instance label pattern for a session (handles sanitised/truncated sids)."""
    tiers = "|".join(re.escape(_safe_tier(name)) for name in LLM_GPU_TIERS)
    return re.compile(
        rf"^modserve-{re.escape(_safe_sid(sid))}-(?i:{tiers})-[0-9a-fA-F]{{6}}$"
    )


def build_serve_cmd(config: Any) -> list[str]:
    return remote_serve_cmd(config, provider_display="Vast.ai", default_port=DEFAULT_PORT)


def build_onstart(serve_cmd: list[str], *, port: int, timeout_secs: int, health_path: str = "/health") -> str:
    """onstart script: retrying watchdog destroys, llama-server monitor, verified cloudflared tunnel, marker."""
    del health_path
    watchdog_secs = max(1, int(timeout_secs) + 120)
    serve = shlex.join(serve_cmd)
    version = CLOUDFLARED_VERSION
    amd_sha = CLOUDFLARED_SHA256["cloudflared-linux-amd64"]
    arm_sha = CLOUDFLARED_SHA256["cloudflared-linux-arm64"]
    destroy = (
        'D() { n=0; while [ "$n" -lt 5 ]; do '
        'curl -fsS --connect-timeout 10 --max-time 30 -X DELETE '
        '-H "Authorization: Bearer ${CONTAINER_API_KEY:-}" '
        '"https://console.vast.ai/api/v0/instances/${CONTAINER_ID:-}/" >/dev/null 2>&1 && return 0; '
        'n=$((n+1)); sleep 10; done; kill -TERM 1 2>/dev/null || true; }; '
    )
    logging = (
        "T=${TMPDIR:-/tmp}; S=$T/modserve-server.log; C=$T/cloudflared.log; B=$T/cloudflared; "
        'O=${MODSERVE_LOG:-/proc/1/fd/1}; ( : >> "$O" ) 2>/dev/null || O=/dev/stdout; '
        'L() { printf \'%s\\n\' "$*"; if [ "$O" != /dev/stdout ]; then printf \'%s\\n\' "$*" >> "$O" 2>/dev/null; fi; }; '
        'E() { { tail -n 100 "$S" 2>/dev/null; [ -f "$C" ] && tail -n 50 "$C"; } | awk \''
        'BEGIN { for (n in ENVIRON) if (n ~ /(KEY|TOKEN|SECRET|PASSWORD)/ && length(ENVIRON[n]) >= 1) s[++c] = ENVIRON[n]; '
        'for (i = 1; i <= c; i++) for (j = i + 1; j <= c; j++) if (length(s[j]) > length(s[i])) { t = s[i]; s[i] = s[j]; s[j] = t } } '
        'function scrub(x, i, t, j) { for (j = 1; j <= c; j++) { t = s[j]; i = index(x, t); while (i) { x = substr(x, 1, i - 1) "***" substr(x, i + length(t)); i = index(x, t) } } return x } '
        '{ l = scrub($0); ll = tolower(l); if (ll ~ /error|fail|fatal|panic|exception|traceback|out of memory|refused|cannot|unable|killed|not found|no such|denied|invalid|unsupported|abort|segmentation|could not|err/) print l }\''
        ' | while IFS= read -r e; do L "$e"; done; }; '
    )
    script = (
        "set -u; " + logging + destroy +
        f"( sleep {watchdog_secs}; D ) >/dev/null 2>&1 & "
        + pre_start_shell(port, "D; exit 1") +
        f"nohup {serve} >\"$S\" 2>&1 & SP=$!; "
        + post_start_shell(port) +
        '( while kill -0 "$SP" 2>/dev/null; do sleep 5; done; E; D ) >/dev/null 2>&1 & '
        'ARCH=$(uname -m); if [ "$ARCH" = "aarch64" ]; then CF=cloudflared-linux-arm64; '
        f"SHA={arm_sha}; else CF=cloudflared-linux-amd64; SHA={amd_sha}; fi; "
        "if curl -fsSL --connect-timeout 10 --max-time 120 "
        f'"https://github.com/cloudflare/cloudflared/releases/download/{version}/$CF" '
        '-o "$B" 2>>"$S" && printf \'%s  %s\\n\' "$SHA" "$B" | sha256sum -c - >/dev/null 2>&1 '
        '&& chmod +x "$B"; then '
        ':; else E; L "cloudflared download or checksum failed"; D; fi; '
        'U=""; a=0; while [ $a -lt 3 ] && [ -z "$U" ]; do [ $a -gt 0 ] && sleep 20; '  # quick tunnels get HTTP 429
        f'nohup "$B" tunnel --no-autoupdate --url http://127.0.0.1:{int(port)} >"$C" 2>&1 & CP=$!; '
        'i=0; while [ $i -lt 30 ] && [ -z "$U" ]; do sleep 2; '
        'U=$(grep -o "https://[a-z0-9-]*\\.trycloudflare\\.com" "$C" 2>/dev/null | head -1); '
        'i=$((i+1)); kill -0 $CP 2>/dev/null || break; done; '
        '[ -z "$U" ] && kill $CP 2>/dev/null; a=$((a+1)); done; '
        'E; '
        f'L "{TUNNEL_MARKER}$U"'
    )
    if len(script) > 4048:
        raise ValueError("onstart script exceeds Vast.ai's 4048 character limit")
    return script


def build_instance_request(
    config: Any,
    *,
    image: str,
    onstart: str,
    label: str,
    disk_gb: int = DEFAULT_DISK_GB,
    port: int = DEFAULT_PORT,
) -> dict[str, Any]:
    endpoint_key = str(getattr(config, "api_key", "") or "").strip()
    if not endpoint_key:
        raise ValueError("Vast.ai direct ports are plain HTTP: an endpoint API key is required")
    env_vars: dict[str, str] = {
        "LLAMA_API_KEY": endpoint_key,
        f"-p {int(port)}:{int(port)}": "1",
    }
    hf_token = str(getattr(config, "hf_token", "") or "").strip()
    if hf_token:
        env_vars["HF_TOKEN"] = hf_token
    env_vars.update(hook_env(config, "vast"))
    return {
        "image": image,
        "disk": int(disk_gb),
        "runtype": "ssh",
        "label": label,
        "onstart": onstart,
        "env": env_vars,
        "cancel_unavail": True,
        "target_state": "running",
    }


def build_search_payload(
    requirements: OfferRequirements,
    *,
    limit: int = VAST_SEARCH_LIMIT,
) -> dict[str, Any]:
    names: list[str] = []
    for tier in ([requirements.gpu] if requirements.gpu else LLM_GPU_TIERS):
        names.extend(VAST_GPU_NAMES.get(tier, ()))
    payload: dict[str, Any] = {
        "limit": int(limit),
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "num_gpus": {"eq": 1},
        "reliability": {"gte": requirements.min_reliability},
        "direct_port_count": {"gte": 1},
        "disk_space": {"gte": requirements.disk_gb},
        # Search prices include storage for this allocation (docs: pass disk size so dph_total includes it).
        "allocated_storage": requirements.disk_gb,
        "gpu_name": {"in": list(dict.fromkeys(names))},
        "order": [["dph_total", "asc"]],
    }
    if requirements.required_vram_gb > 0:
        payload["gpu_ram"] = {
            "gte": math.ceil(requirements.required_vram_gb / USABLE_VRAM_FRACTION * 1024),
        }
    return payload


def _find_instance_by_label(key: str, label: str) -> dict[str, Any] | None:
    for inst in list_instances(key):
        if str(inst.get("label") or "") == label:
            return inst
    return None


def _ambiguous_create_error(exc: VastError) -> bool:
    """A failed request may still have rented an instance (lost response, server error, invalid 2xx body)."""
    if exc.status is None or exc.status == 408 or exc.status >= 500:
        return True
    return 200 <= exc.status < 300


def _create_instance_with_recovery(key: str, offer_id: Any, payload: dict[str, Any], label: str) -> dict[str, Any]:
    """Rent; if the outcome is lost/ambiguous, recover the instance by its unique label.

    Covers network errors, invalid JSON, 5xx and 200 responses without `new_contract`. If the listing
    is slow, keeps polling until the deadline; if the instance never appears, reports the label so it
    can be found/destroyed instead of silently orphaning it.
    """
    failure: VastError
    try:
        data = rent_instance(key, offer_id, payload)
    except VastError as exc:
        if not _ambiguous_create_error(exc):
            raise
        failure = exc
    else:
        if isinstance(data, dict):
            instance_id = data.get("new_contract") or data.get("id")
            if instance_id:
                return data if data.get("new_contract") else {**data, "new_contract": instance_id}
        failure = VastError("Vast.ai create response has no new_contract id")
    deadline = time.time() + CREATE_RECOVERY_SECONDS
    last_list_error: VastError | None = None
    attempts = 0
    while True:
        attempts += 1
        try:
            found = _find_instance_by_label(key, label)
        except VastError as exc:
            last_list_error = exc
            found = None
        if found and found.get("id"):
            return {"success": True, "new_contract": found["id"]}
        if time.time() >= deadline and attempts >= 2:  # a slow first listing still gets a second look
            detail = f"; last listing error: {last_list_error}" if last_list_error else ""
            raise VastError(
                f"{failure}; could not confirm an instance labelled {label!r}{detail}. "
                f"If it was created it may still be running: check with `modserve ps --provider vast` "
                f"and destroy it with `modserve cancel --provider vast --session {label}`.",
                status=failure.status,
            ) from failure
        time.sleep(1)


def _unavailable_error(exc: VastError) -> bool:
    if exc.status in (404, 410):
        return True
    text = str(exc).lower()
    return exc.status == 400 and ("no_such_ask" in text or "not available" in text)


def _health_ok(url: str, endpoint_key: str) -> bool:
    headers = {"User-Agent": USER_AGENT}
    if endpoint_key:
        headers["Authorization"] = f"Bearer {endpoint_key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            return int(getattr(response, "status", 200)) == 200
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return False


def _tunnel_url_from_logs(key: str, instance_id: Any) -> str:
    try:
        text = request_logs(key, instance_id)
    except VastError:
        return ""
    if not text:
        return ""
    marker = text.rfind(TUNNEL_MARKER)
    if marker >= 0:
        line = text[marker + len(TUNNEL_MARKER):].partition("\n")[0].strip()
        match = TUNNEL_RE.search(line)
        if match:
            return match.group(0)
        if not line:
            return TUNNEL_FAILED
    match = TUNNEL_RE.search(text)
    return match.group(0) if match else ""


def _startup_stage(status: str, url: str) -> str:
    """What a booting instance is doing, "" before Vast reports anything."""
    if url:
        return "downloading and loading the model"
    if status == "running":
        return "starting the server and opening the tunnel"
    if status == "loading":
        return "pulling the Docker image"
    return ""


def _wait_for_ready(
    key: str,
    instance_id: Any,
    deadline: float,
    health_path: str,
    endpoint_key: str,
) -> tuple[bool, str, str]:
    if not health_path.startswith("/"):
        health_path = "/" + health_path
    ready_deadline = min(deadline, time.time() + HEALTH_TIMEOUT_SECONDS)
    last_status = 0.0
    last_log = 0.0
    url = ""
    status = ""
    missing = 0
    started, stage = time.time(), ""
    while time.time() < ready_deadline:
        now = time.time()
        if now - last_status >= STATUS_POLL_SECONDS:
            last_status = now
            try:
                inst = show_instance(key, instance_id)
                missing = 0
                status = str(inst.get("actual_status") or status)
                if status in ("exited", "unknown", "offline"):
                    return False, url, status
            except VastError as exc:
                if exc.status == 404:
                    missing += 1
                    if missing >= 2:  # a just-rented instance may not be visible on the first read
                        return False, url, "gone"
        if not url and now - last_log >= 5:
            last_log = now
            url = _tunnel_url_from_logs(key, instance_id)
            if url == TUNNEL_FAILED:
                return False, "", "no tunnel"
        current = _startup_stage(status, url)
        if current and current != stage:
            stage = current
            print(f"  … {stage} ({time.time() - started:.0f}s)", flush=True)
        if url and _health_ok(url + health_path, endpoint_key):
            return True, url, status or "running"
        time.sleep(min(HEALTH_POLL_SECONDS, max(0.0, ready_deadline - time.time())))
    return False, url, "timeout"


_LOG_NOISE_RE = re.compile(r"^(Get:|Hit:|Unpacking|Setting up|Preparing|Selecting|Reading|Building)|already the newest")


def _print_log_tail(key: str, instance_id: Any, endpoint_key: str, lines: int = 8) -> None:
    """Show why an instance failed: its logs are lost once it is destroyed."""
    try:
        text = request_logs(key, instance_id, tail=200)
    except VastError:
        return
    useful = [line for line in text.splitlines() if line.strip() and not _LOG_NOISE_RE.search(line)]
    if useful:
        print("  Last instance log lines:", flush=True)
        for line in useful[-lines:]:
            print(f"    {_scrub(_scrub(line, key), endpoint_key)[:200]}", flush=True)


def _destroy_instance_quietly(key: str, instance_id: Any) -> bool:
    last: VastError | None = None
    for attempt in range(3):
        try:
            destroy_instance(key, instance_id)
            return True
        except VastError as exc:
            if exc.status == 404:
                return True
            last = exc
            if attempt < 2:
                time.sleep(1)
    print(
        f"  ⚠ Could not destroy instance {instance_id}: {last}. "
        f"Destroy it with: modserve cancel --provider vast --session {instance_id}",
        flush=True,
    )
    return False


def _resolve_instance(key: str, sid: str) -> tuple[str, dict[str, Any]]:
    from src.local_sessions import load_local_sessions

    rec = load_local_sessions().get(sid)
    local_rec = rec if rec and rec.get("provider") == "vast" else {}
    if local_rec.get("instance_id"):
        return str(local_rec["instance_id"]), local_rec
    instances = list_instances(key)
    inst = next((i for i in instances if str(i.get("id")) == sid), None)
    if inst is None:
        matches = [i for i in instances if str(i.get("label") or "") == sid]
        if len(matches) > 1:
            names = ", ".join(str(i.get("id") or "?") for i in matches)
            raise VastError(f"Multiple Vast.ai instances match session '{sid}' ({names}); pass the instance id instead.")
        inst = matches[0] if matches else None
    if inst is None:
        pattern = _session_label_pattern(sid)
        matches = [i for i in instances if pattern.match(str(i.get("label") or ""))]
        if len(matches) > 1:
            names = ", ".join(f"{i.get('id') or '?'} ({i.get('label')})" for i in matches)
            raise VastError(f"Multiple Vast.ai instances match session '{sid}' ({names}); pass the instance id instead.")
        inst = matches[0] if matches else None
    if inst is None:
        return "", local_rec
    return str(inst.get("id") or ""), local_rec or inst


class VastProvider:
    info: ProviderInfo = VAST_INFO

    def __init__(self) -> None:
        self._catalog_loaded = False
        self._tier_offers: dict[str, dict[str, Any]] = {}

    def api_key(self) -> str:
        return api_key()

    def is_authenticated(self) -> bool:
        return bool(self.api_key())

    def check_available(self) -> bool:
        return True

    def ensure_auth(self) -> bool:
        if self.api_key():
            return True
        print("  Vast.ai API key not found.")
        print(f"  Create one at {API_KEY_URL}.")
        print("  Run:  modserve auth --provider vast")
        print("  Or:   export VAST_API_KEY=...")
        return False

    def auth(self) -> None:
        print("  Vast.ai API key: create one at")
        print(f"    {API_KEY_URL}")
        print("  Paste it below (saved to the provider config, 0600), or set VAST_API_KEY.")
        try:
            value = input("  Vast.ai API key: ").strip()
        except (EOFError, KeyboardInterrupt):
            value = ""
        if value:
            cfg = load_provider_config("vast")
            cfg["api_key"] = value
            save_provider_config("vast", cfg)
            print("  Vast.ai API key saved.")
        else:
            print("  No key saved.")

    def balance(self) -> dict[str, str]:
        key = self.api_key()
        if not key:
            return {}
        try:
            amount = _spendable(fetch_user(key))
        except Exception:
            return {}
        if amount is None:
            return {}
        return {"balance": f"${amount:.2f}"}

    def normalize_gpu(self, gpu_tier: str) -> str:
        return normalize_llm_gpu(gpu_tier, "Vast.ai")

    def _catalog_disk_gb(self) -> int:
        return int(load_provider_config("vast").get("disk_gb") or DEFAULT_DISK_GB)

    def refresh_catalog(self) -> list[dict[str, Any]]:
        key = self.api_key()
        if not key:
            raise VastError("Vast.ai API key not found")
        disk_gb = self._catalog_disk_gb()
        req = OfferRequirements(
            required_vram_gb=0.0,
            model_size_gb=None,
            timeout_secs=3600,
            disk_gb=disk_gb,
            min_cuda="12.1",
        )
        payload = build_search_payload(req)
        offers = search_offers(key, payload)
        best: dict[str, tuple[float, dict[str, Any]]] = {}
        for offer in offers:
            # Catalog prices must reflect offers `run` would accept (eligibility filters, not the user's price cap).
            if not _offer_meets_requirements(offer, req):
                continue
            tier = offer_gpu_tier(offer)
            if tier not in LLM_GPU_TIERS:
                continue
            est = estimate_offer_cost(
                offer, timeout_secs=3600, model_size_gb=0.0, disk_gb=disk_gb, priced_disk_gb=disk_gb,
            )
            if est.hourly_total is None:
                continue
            prev = best.get(tier)
            if prev is None or est.hourly_total < prev[0]:
                best[tier] = (est.hourly_total, offer)
        best = {tier: offer for tier, (_price, offer) in best.items()}
        tiers: dict[str, dict[str, Any]] = {}
        for tier, offer in best.items():
            spec = MACHINE_SPECS.get(tier)
            if spec is None:
                continue
            est = estimate_offer_cost(
                offer, timeout_secs=3600, model_size_gb=0.0, disk_gb=disk_gb, priced_disk_gb=disk_gb,
            )
            if est.hourly_total is None:
                continue
            tiers[tier] = machine_tier(
                tier, vram=spec.vram_gb, rank=spec.rank,
                cost_per_hour=float(est.hourly_total),
                available=bool(offer.get("rentable")),
            )
            tiers[tier]["live"] = True
        if not tiers:
            raise VastError("Vast.ai search returned no available offers")
        self.info.gpu_tiers.clear()
        self.info.gpu_tiers.update(tiers)
        self._tier_offers = {tier: {**offer, "_priced_disk_gb": disk_gb} for tier, offer in best.items()}
        self._catalog_loaded = True
        return offers

    def max_price_limit(self, vram_gb: float, override: str = "") -> float:
        from . import max_price_limit

        return max_price_limit(vram_gb, "vast", override)

    def selection_tiers(self, max_price: str = "", *, only_available: bool = True) -> dict[str, dict[str, Any]]:
        return selection_tiers_for(self.info.gpu_tiers, "vast", max_price, only_available=only_available)

    def price_problem(self, gpu_tier: str, max_price: str = "") -> str:
        return price_problem_for(gpu_tier, self.info.gpu_tiers, "vast", max_price)

    def estimate_cost(
        self,
        gpu_tier: str,
        timeout_secs: int,
        *,
        disk_gb: int | None = None,
        model_size_gb: float | None = None,
    ) -> CostEstimate:
        hours = max(0, int(timeout_secs)) / 3600.0
        offer = self._tier_offers.get(gpu_tier) if self._catalog_loaded else None
        if offer is None:
            return CostEstimate(unit="usd", duration_hours=hours)
        priced = _num(offer.get("_priced_disk_gb"))
        return estimate_offer_cost(
            offer,
            timeout_secs=timeout_secs,
            model_size_gb=model_size_gb,
            disk_gb=disk_gb if disk_gb is not None else self._catalog_disk_gb(),
            priced_disk_gb=int(priced) if priced is not None else self._catalog_disk_gb(),
        )

    def usage(self) -> None:
        if not self.ensure_auth():
            return
        try:
            data = fetch_user(self.api_key())
        except VastError as exc:
            print(f"  {exc}")
            return
        amount = _spendable(data)
        if amount is not None:
            print(f"  Vast.ai account balance: ${amount:.2f}")
        else:
            print("  Vast.ai account balance: unknown")

    def ps(self) -> None:
        if not self.ensure_auth():
            return
        try:
            instances = list_instances(self.api_key())
        except VastError as exc:
            print(f"  {exc}")
            return
        if not instances:
            print("  No active instances.")
            return
        for inst in instances:
            inst_id = str(inst.get("id", "?"))
            status = str(inst.get("actual_status") or inst.get("cur_state") or "?")
            gpu = str(inst.get("gpu_name", "?"))
            count = inst.get("num_gpus") or 1
            dph = _num(inst.get("dph_total"))
            cost_label = f"${dph:.2f}/h" if dph is not None else "?"
            region = str(inst.get("geolocation") or "?")
            label = str(inst.get("label") or "")
            print(f"  {inst_id:12s}  {status:12s}  {gpu:20s}  {count}x  {cost_label:9s}  {region:24s}  {label}")

    def cancel(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        key = self.api_key()
        try:
            instance_id, _rec = _resolve_instance(key, sid)
        except VastError as exc:
            print(f"  {exc}")
            return
        if not instance_id:
            print(f"  Instance for session '{sid}' not found.")
            return
        try:
            existed = destroy_instance(key, instance_id)
        except VastError as exc:
            print(f"  {exc}")
            return
        from src.local_sessions import load_local_sessions, remove_local_session

        for local_sid, local_rec in load_local_sessions().items():
            if local_sid == sid or str(local_rec.get("instance_id")) == instance_id:
                remove_local_session(local_sid)
        if existed:
            print(f"  Instance '{instance_id}' destroyed.")
        else:
            print(f"  Instance '{instance_id}' was already destroyed.")

    def open(self, sid: str) -> None:
        if not self.ensure_auth():
            return
        key = self.api_key()
        try:
            instance_id, rec = _resolve_instance(key, sid)
        except VastError as exc:
            print(f"  {exc}")
            return
        if not instance_id:
            print(f"  Instance for session '{sid}' not found.")
            return
        url = str(rec.get("url") or "")
        if not url:
            print(f"  No HTTPS URL recorded for instance '{instance_id}' (direct ports are plain HTTP).")
            return
        import webbrowser

        webbrowser.open(url)
        print(f"  Opened: {url}")

    def deploy(self) -> None:
        print("  `deploy` is not supported on Vast.ai.")
        print("  Vast.ai instances are rented on demand and keep billing until destroyed; use `run` with a timeout.")
        print("  Use Modal for persistent OpenAI-compatible API deploys:")
        print("    modserve deploy --provider modal --gguf-model <repo>")

    def extend(self) -> None:
        print("  `extend` is not supported on Vast.ai.")
        print("  Instances end at --timeout (and are destroyed); start a new run for more time.")

    def _search_for(self, requirements: OfferRequirements) -> list[dict[str, Any]]:
        key = self.api_key()
        payload = build_search_payload(requirements)
        return search_offers(key, payload)

    def run(self, config: Any, keep_alive: bool = False) -> int:
        if not self.ensure_auth():
            return 1
        if keep_alive:
            print("  --keep-alive is not supported on Vast.ai (instances keep billing until destroyed).")
            print("  Use Modal for detached/persistent sessions: modserve run --provider modal --keep-alive ...")
            return 1
        key = self.api_key()
        endpoint_key = str(getattr(config, "api_key", "") or "").strip()
        if not endpoint_key:
            print("  Vast.ai direct ports are plain HTTP: an endpoint API key is mandatory (--api-key or MODSERVE_API_KEY).")
            return 1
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
            print(f"  Could not build the server command: {exc}")
            return 1
        from src.engines import get_engine

        health_path = get_engine().health_path
        if not health_path.startswith("/"):
            health_path = "/" + health_path
        disk_gb = int(load_provider_config("vast").get("disk_gb") or DEFAULT_DISK_GB)
        raw_timeout = getattr(config, "timeout_secs", 14400)
        timeout_secs = 14400 if raw_timeout is None else max(0, int(raw_timeout))
        port = int(getattr(config, "port", DEFAULT_PORT) or DEFAULT_PORT)
        sid = str(getattr(config, "sid", "current") or "current")
        gpu_filter = str(getattr(config, "gpu_filter", "") or "").strip()
        if gpu_filter:
            try:
                gpu_filter = normalize_llm_gpu(gpu_filter, "Vast.ai")
            except ValueError as exc:
                print(f"  {exc}")
                return 1
        required_vram = float(getattr(config, "required_vram_gb", 0.0) or 0.0)
        if required_vram <= 0:
            tier = str(getattr(config, "gpu_tier", "") or "")
            spec = MACHINE_SPECS.get(tier)
            required_vram = float(spec.vram_gb) * USABLE_VRAM_FRACTION if spec else 0.0
        model_size_gb = getattr(config, "file_size_gb", None)
        try:
            max_price = configured_max_price("vast", str(getattr(config, "max_price", "") or ""))
        except ValueError as exc:
            print(f"  {exc}")
            return 1
        capacity_wait = max(0, int(getattr(config, "capacity_wait", 0) or 0))
        confirm = not bool(getattr(config, "yes", False))

        from src.local_sessions import remove_local_session, save_local_session, update_local_session

        previous: dict[int, Any] = {}
        stop_signal = [0]
        creating = [False]
        cleaning = [False]
        instance_id = ""
        label = ""
        deleted = False
        session_saved = False
        attempts = 0
        skipped_machines: set[str] = set()
        skipped_offers: set[str] = set()
        search_deadline = time.time() + capacity_wait
        confirmed = not confirm

        def _handle_signal(sig: int, _frame: Any) -> None:
            if cleaning[0]:
                return
            stop_signal[0] = sig
            if not creating[0]:
                raise _Stopped(sig)

        names = [n for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
        for name in names:
            sig = int(getattr(signal, name))
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

        try:
            while attempts < MAX_RENT_ATTEMPTS:
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                creating[0] = False
                requirements = OfferRequirements(
                    required_vram_gb=required_vram,
                    model_size_gb=model_size_gb,
                    timeout_secs=timeout_secs,
                    disk_gb=disk_gb,
                    min_cuda=min_cuda_for_image(image),
                    gpu=gpu_filter,
                    max_price=max_price,
                )
                try:
                    offers = self._search_for(requirements)
                except VastError as exc:
                    print(f"  Vast.ai error: {exc}", flush=True)
                    return 1
                ranked = [
                    o for o in select_offers(offers, requirements)
                    if str(o.get("machine_id")) not in skipped_machines
                    and str(o.get("id")) not in skipped_offers
                ]
                if not ranked:
                    if time.time() < search_deadline:
                        time.sleep(min(5.0, max(0.0, search_deadline - time.time())))
                        continue
                    print("  No Vast.ai offer matches the model VRAM, disk, CUDA and max hourly price right now.", flush=True)
                    if skipped_machines:
                        print("  Some machines failed health checks and were skipped.", flush=True)
                    return 1
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                offer = ranked[0]
                tier = offer_gpu_tier(offer)
                est = estimate_offer_cost(
                    offer, timeout_secs=timeout_secs, model_size_gb=model_size_gb, disk_gb=disk_gb,
                    priced_disk_gb=disk_gb,
                )
                gpu_name = str(offer.get("gpu_name") or tier)
                region = str(offer.get("geolocation") or "unknown")
                machine_id = str(offer.get("machine_id") or "")
                if not confirmed:
                    if stop_signal[0]:
                        return 0 if stop_signal[0] == signal.SIGINT else 143
                    from . import format_cost_estimate

                    print(
                        f"  Offer:    {gpu_name} ({_offer_vram_gb(offer):.0f} GB), {region}, "
                        f"{format_cost_estimate(est)}",
                        flush=True,
                    )
                    print(f"  Session:  up to {timeout_secs / 3600:g}h, ${est.hourly_total:.2f}/h all-in (GPU + disk)", flush=True)
                    try:
                        answer = input("  Confirm rent? [Y/n]: ").strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        answer = "n"
                    if answer and answer != "y":
                        print("  Cancelled.")
                        return 0
                    if stop_signal[0]:
                        return 0 if stop_signal[0] == signal.SIGINT else 143
                    confirmed = True
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                attempts += 1
                label = _instance_label(sid, tier)
                try:
                    onstart = build_onstart(serve_cmd, port=port, timeout_secs=timeout_secs, health_path=health_path)
                    payload = build_instance_request(
                        config, image=image, onstart=onstart, label=label, disk_gb=disk_gb, port=port,
                    )
                except ValueError as exc:
                    print(f"  {exc}")
                    return 1
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                created_at = time.time()
                deadline = created_at + timeout_secs
                creating[0] = True
                try:
                    data = _create_instance_with_recovery(key, offer.get("id"), payload, label)
                except VastError as exc:
                    creating[0] = False
                    if stop_signal[0]:
                        if not _unavailable_error(exc):
                            print(f"  Vast.ai error: {exc}", flush=True)
                        return 0 if stop_signal[0] == signal.SIGINT else 143
                    if _unavailable_error(exc):
                        print(f"  Offer {offer.get('id')} vanished ({exc}); trying the next one...", flush=True)
                        skipped_offers.add(str(offer.get("id")))
                        continue
                    raise
                creating[0] = False
                instance_id = str(data.get("new_contract") or data.get("id") or "")
                if not instance_id:
                    raise VastError("Vast.ai create response has no new_contract id")
                record = {
                    "provider": "vast", "instance_id": instance_id, "label": label,
                    "model_id": str(getattr(config, "model_id", "")),
                    "gpu": tier, "timeout": timeout_secs,
                    "ctx_size": int(getattr(config, "ctx_size", 0) or 0),
                    "port": port, "api_key": endpoint_key, "url": "", "pid": os.getpid(),
                }
                if est.hourly_total is not None:
                    record["hourly_cost"] = float(est.hourly_total)
                save_local_session(sid, record)
                session_saved = True
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                print(f"  Vast.ai instance {instance_id} created ({gpu_name}, {image.rsplit('/', 1)[-1]}).", flush=True)
                print("  Waiting for the model to load...", flush=True)
                ok, page_url, status = _wait_for_ready(key, instance_id, deadline, health_path, endpoint_key)
                if stop_signal[0]:
                    return 0 if stop_signal[0] == signal.SIGINT else 143
                if not ok:
                    if status == "timeout":
                        print("  Startup health check timed out; destroying the instance.", flush=True)
                    else:
                        print(f"  Instance ended before becoming healthy ({status}); destroying it.", flush=True)
                    _print_log_tail(key, instance_id, endpoint_key)
                    if not _destroy_instance_quietly(key, instance_id):
                        # Keep tracking this instance (the finally block retries the destroy); never rent another.
                        print(
                            f"  Instance {instance_id} is still tracked; not renting another. "
                            f"Cancel it with: modserve cancel --provider vast --session {instance_id}",
                            flush=True,
                        )
                        return 1
                    instance_id = ""
                    remove_local_session(sid)
                    session_saved = False
                    if machine_id:
                        skipped_machines.add(machine_id)
                    if attempts >= MAX_RENT_ATTEMPTS:
                        break
                    continue
                update_local_session(sid, url=page_url, started_at=time.time())
                print("  Provider: Vast.ai (vast)")
                print(f"  GPU:      {gpu_name} (${est.hourly_total:.2f}/h GPU + disk)")
                print(f"  Region:   {region}")
                print(f"  Instance: {instance_id}")
                print(f"  URL:  {page_url}", flush=True)
                print(f"  API:  {page_url}/v1/chat/completions", flush=True)
                print("  Ctrl+C destroys the instance. Leave this process running while using the API.", flush=True)

                next_status_check = time.time() + STATUS_POLL_SECONDS
                next_health_check = time.time()
                health_failures = 0
                while time.time() < deadline:
                    if stop_signal[0]:
                        return 0 if stop_signal[0] == signal.SIGINT else 143
                    now = time.time()
                    if now >= next_status_check:
                        next_status_check = now + STATUS_POLL_SECONDS
                        try:
                            inst_now = show_instance(key, instance_id)
                            state = str(inst_now.get("actual_status") or "")
                            if state in ("exited", "unknown", "offline"):
                                print(f"  Instance ended (status: {state}).", flush=True)
                                return 1
                        except VastError as exc:
                            if exc.status == 404:
                                print("  Instance was destroyed outside modserve.", flush=True)
                                return 1
                    if now >= next_health_check:
                        next_health_check = now + SESSION_HEALTH_POLL_SECONDS
                        if _health_ok(page_url + health_path, endpoint_key):
                            health_failures = 0
                        else:
                            health_failures += 1
                            if health_failures >= SESSION_HEALTH_FAILURE_LIMIT:
                                print(
                                    "  llama-server stopped responding to health checks; destroying the instance.",
                                    flush=True,
                                )
                                return 1
                    time.sleep(min(SESSION_POLL_SECONDS, max(0.0, deadline - time.time())))
                print("  Session timeout reached; destroying the instance.", flush=True)
                return 0
            if attempts >= MAX_RENT_ATTEMPTS:
                print("  Could not start a healthy Vast.ai instance after several attempts.", flush=True)
                return 1
            return 1
        except _Stopped as exc:
            print("\n  Interrupted.", flush=True)
            return 0 if exc.sig == signal.SIGINT else 143
        except VastError as exc:
            print(f"  Vast.ai error: {exc}", flush=True)
            return 1
        except KeyboardInterrupt:
            print("\n  Interrupted.", flush=True)
            return 0
        finally:
            cleaning[0] = True
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            if instance_id and not deleted:
                deleted = _destroy_instance_quietly(key, instance_id)
                if deleted:
                    print(f"  Instance {instance_id} destroyed.", flush=True)
            if instance_id and deleted:
                remove_local_session(sid)
            elif instance_id:
                print(f"  Instance {instance_id} may still be running: modserve cancel --provider vast --session {instance_id}", flush=True)
            elif session_saved:
                remove_local_session(sid)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if instance_id and not deleted and sys.exc_info()[0] is None:
                return 1
