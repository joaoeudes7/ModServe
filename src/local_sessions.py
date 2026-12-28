"""Sessions of notebook-style providers (Colab, Kaggle), which have no Modal Dict to store them in.

A small JSON file (0600: it holds the endpoint key) lets `status-line`, `launch --session` and `up --reuse`
see them. Entries expire with the session's timeout, and a Colab entry also dies with the `modserve run`
process that owns it, so a crash never leaves a "running" ghost behind.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _path() -> Path:
    override = os.environ.get("MODSERVE_LOCAL_SESSIONS_PATH")
    if override:
        return Path(override)
    from src.providers import get_config_dir

    return get_config_dir() / "local-sessions.json"


def _pid_started(pid: int) -> str:
    """The process start time (`ps -o lstart=`): with the pid it identifies a process even after the pid is reused."""
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=3)
        return (out.stdout or "").strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _alive(pid: int, started: str = "") -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if not started:
        return True
    current = _pid_started(pid)
    return current == started if current else False  # if ps cannot confirm start time, do not assume a reused pid is ours


def _read() -> dict[str, dict[str, Any]]:
    path = _path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        import sys

        print(f"[local_sessions] warning: corrupt {path} ({exc}); moving to .bak", file=sys.stderr)
        with contextlib.suppress(OSError):  # keep a corrupt file for inspection instead of silently overwriting it
            os.replace(path, path.with_suffix(".bak"))
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def _is_live(rec: dict[str, Any], now: float) -> bool:
    try:
        started, timeout = float(rec.get("started_at") or 0), float(rec.get("timeout") or 0)
        pid = int(rec.get("pid") or 0)
    except (TypeError, ValueError):
        return False  # a hand-edited/corrupt entry must not crash listing or writing
    if pid:  # the owning process is the session: its own deadline starts only after the model loaded
        return _alive(pid, str(rec.get("pid_started") or ""))
    return not (started and timeout and now > started + timeout)


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """Serialise read-modify-write across processes (a Colab tab and a Kaggle tab may save at the same time)."""
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows: no flock; the window for a lost update stays small
        yield
        return
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _write(data: dict[str, dict[str, Any]]) -> None:
    now = time.time()
    data = {sid: rec for sid, rec in data.items() if _is_live(rec, now)}  # never keep expired entries (and their keys)
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".local-sessions-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError as exc:
        import sys

        print(f"[local_sessions] warning: failed to write {path}: {exc}", file=sys.stderr)
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def load_local_sessions() -> dict[str, dict[str, Any]]:
    """Live entries only: not past their timeout, and (when bound to a process) with that process still running."""
    now = time.time()
    return {sid: rec for sid, rec in _read().items() if _is_live(rec, now)}


def _with_hourly_cost(record: dict[str, Any]) -> dict[str, Any]:
    """Persist the refreshed catalog rate for marketplace sessions so status-line works in another process."""
    if "hourly_cost" in record:
        return record
    provider_name, gpu = str(record.get("provider") or ""), str(record.get("gpu") or "")
    if not provider_name or not gpu:
        return record
    try:
        from src.providers import PROVIDERS
        from src.sizing import tier_hourly_cost

        provider = PROVIDERS.get(provider_name)
        if provider is None or not callable(getattr(provider, "refresh_catalog", None)):
            return record
        rate = tier_hourly_cost(provider.info.gpu_tiers.get(gpu, {}))
    except Exception:
        return record
    return {**record, "hourly_cost": rate} if rate is not None else record


def save_local_session(sid: str, record: dict[str, Any]) -> None:
    entry = {"started_at": time.time(), **_with_hourly_cost(record)}
    if entry.get("pid") and "pid_started" not in entry:
        entry["pid_started"] = _pid_started(int(entry["pid"]))
    with _locked():
        data = _read()
        data[sid] = entry
        _write(data)


def update_local_session(sid: str, **fields: Any) -> None:
    with _locked():
        data = _read()
        if sid in data:
            data[sid].update(fields)
            _write(data)


def remove_local_session(sid: str) -> None:
    with _locked():
        data = _read()
        if data.pop(sid, None) is not None:
            _write(data)
