"""Is there a newer release of a provider's CLI? Best effort: every failure means "no notice"."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass

from packaging.version import InvalidVersion, Version

from src.providers import PROVIDERS, ProviderInfo, _atomic_write_json, get_config_dir, load_config

UPDATE_CHECK_ENV_VAR = "MODSERVE_UPDATE_CHECK"
_CACHE_TTL_SECS = 24 * 3600
_VERSION_RE = re.compile(r"\d+(?:\.\d+)+\S*")


@dataclass(frozen=True)
class CliUpdate:
    provider: str
    current: str
    latest: str
    argv: tuple[str, ...]  # runs the update, for the environment the CLI is installed in

    @property
    def command(self) -> str:
        return " ".join(self.argv)


def update_check_enabled() -> bool:
    env = os.environ.get(UPDATE_CHECK_ENV_VAR, "").strip().lower()
    if env:
        return env not in ("0", "false", "no", "off")
    return load_config().get("update_check") is not False


def installed_version(info: ProviderInfo, cli: str) -> str:
    """What the CLI says about itself: it may live in another environment than modserve."""
    try:
        done = subprocess.run([cli, *info.version_args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    match = _VERSION_RE.search(done.stdout or "") if done.returncode == 0 else None
    return match.group(0) if match else ""


def update_argv(info: ProviderInfo, cli: str) -> tuple[str, ...]:
    """Upgrade where the CLI really is: a `uv tool`, else the interpreter named in its script."""
    real = os.path.realpath(cli)
    if f"/uv/tools/{info.pip_package}/" in real:
        return ("uv", "tool", "upgrade", info.pip_package)
    try:
        with open(real, "rb") as fh:
            first = fh.readline().decode("utf-8", "replace").strip()
    except OSError:
        first = ""
    shebang = first[2:].strip() if first.startswith("#!") else ""
    # A whole existing path may contain spaces; otherwise it is `interpreter args...`, e.g. `/usr/bin/env python3`.
    python = [shebang] if os.path.isfile(shebang) else shebang.split()
    if any("python" in os.path.basename(token) for token in python):
        return (*python, "-m", "pip", "install", "--upgrade", info.pip_package)
    return (*info.install_cmd[:-1], "--upgrade", info.pip_package)


def _fetch_latest(package: str) -> str:
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=8) as resp:
            return str(json.load(resp)["info"]["version"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def _latest_versions(packages: list[str]) -> dict[str, str]:
    """PyPI's latest release of each package, asked at most once a day."""
    path = get_config_dir() / "update-check.json"
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - float(cache["at"]) < _CACHE_TTL_SECS and set(packages) <= set(cache["latest"]):
            return dict(cache["latest"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    latest = {package: version for package in packages if (version := _fetch_latest(package))}
    if latest:
        try:
            _atomic_write_json(path, {"at": time.time(), "latest": latest})
        except OSError:
            pass
    return latest


def check_cli_updates() -> dict[str, CliUpdate]:
    """Outdated provider CLIs, by provider name. Blocking: call it from a worker."""
    if not update_check_enabled():
        return {}
    found = {name: (p.info, cli) for name, p in PROVIDERS.items() if p.info.pip_package and (cli := p.info.find_cli())}
    latest = _latest_versions([info.pip_package for info, _ in found.values()])
    updates: dict[str, CliUpdate] = {}
    for name, (info, cli) in found.items():
        current, newest = installed_version(info, cli), latest.get(info.pip_package, "")
        try:
            outdated = bool(current and newest) and Version(newest) > Version(current)
        except InvalidVersion:
            continue
        if outdated:
            updates[name] = CliUpdate(name, current, newest, update_argv(info, cli))
    return updates
