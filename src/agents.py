from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

LOW_TIME_THRESHOLD_SECONDS = 600
_SECRET_FLAGS = ("--api-key", "--token", "--hf-token", "--bearer")

_ANSI_GREEN = "\033[32m"
_ANSI_YELLOW = "\033[33m"
_ANSI_RED = "\033[31m"
_ANSI_RESET = "\033[0m"

_TMUX_COLORS = {
    "green": ("#[fg=green]", "#[default]"),
    "yellow": ("#[fg=yellow]", "#[default]"),
    "red": ("#[fg=red]", "#[default]"),
}


def normalize_base_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned:
        return ""
    import urllib.parse

    parts = urllib.parse.urlsplit(cleaned)
    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path = f"{path}/v1"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def detect_opencode_version(which: Callable[[str], str | None] = shutil.which) -> str | None:
    binary = which("opencode")
    if not binary:
        return None
    try:
        res = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    text = (res.stdout or res.stderr or "").strip()
    return text or None


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    api_key: str
    model_id: str
    ctx_size: int


@dataclass(frozen=True)
class LaunchSpec:
    argv: list[str]
    env: dict[str, str]
    cwd: Path


@dataclass(frozen=True)
class AgentPreset:
    name: str
    binary: str
    install_hint: str
    build: Callable[[Endpoint, Path], LaunchSpec]


def _build_opencode(endpoint: Endpoint, project_dir: Path, *, version: str | None = None) -> LaunchSpec:
    base_url = normalize_base_url(endpoint.base_url)
    config = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "modserve": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "ModServe",
                "options": {
                    "baseURL": base_url,
                    "apiKey": "{env:MODSERVE_API_KEY}",
                },
                "models": {
                    endpoint.model_id: {
                        "name": endpoint.model_id,
                        "limit": {
                            "context": endpoint.ctx_size,
                            "output": 8192,
                        },
                    }
                },
            }
        },
        "model": f"modserve/{endpoint.model_id}",
    }
    return LaunchSpec(
        argv=["opencode", "--standalone"],
        env={
            "OPENCODE_CONFIG_CONTENT": json.dumps(config),
            "MODSERVE_API_KEY": endpoint.api_key,
        },
        cwd=project_dir,
    )


AGENT_PRESETS: dict[str, AgentPreset] = {
    "opencode": AgentPreset(
        name="opencode",
        binary="opencode",
        install_hint="Install OpenCode: curl -fsSL https://opencode.ai/install | bash  (or: npm install -g opencode-ai)",
        build=_build_opencode,
    ),
}


def check_agent_binary(
    preset: AgentPreset,
    which: Callable[[str], str | None] = shutil.which,
) -> str | None:
    return which(preset.binary)


def detect_agents(
    which: Callable[[str], str | None] = shutil.which,
) -> list[AgentPreset]:
    return [preset for preset in AGENT_PRESETS.values() if check_agent_binary(preset, which) is not None]


def build_launch_spec(
    agent_name: str,
    endpoint: Endpoint,
    project_dir: Path,
) -> LaunchSpec:
    if agent_name not in AGENT_PRESETS:
        available = ", ".join(sorted(AGENT_PRESETS))
        raise ValueError(f"Unknown agent {agent_name!r}. Available: {available}")
    return AGENT_PRESETS[agent_name].build(endpoint, project_dir)


def _format_hm(seconds: float) -> str:
    total_mins = max(0, -(-int(seconds) // 60))  # round up: 2h59m59s left reads 3h00m, not 2h59m
    hours, mins = divmod(total_mins, 60)
    if hours > 0:
        return f"{hours}h{mins:02d}m"
    return f"{mins}m"


def _format_total_h(seconds: float) -> str:
    hours = max(0, seconds / 3600)
    if hours == int(hours):
        return f"{int(hours)}h"
    return f"{hours:.1f}h"


def format_status_line(
    model: str,
    provider: str,
    gpu: str,
    remaining_seconds: float,
    total_seconds: float,
    est_cost: float | None,
    ctx_size: int,
    agent: str = "",
    alive: bool = True,
    color_mode: str = "ansi",
    cost_unit: str = "usd",
    expired: bool = False,
) -> str:
    if not alive or expired:
        color_name = "red"
        ansi_color = _ANSI_RED
    elif remaining_seconds < LOW_TIME_THRESHOLD_SECONDS:
        color_name = "yellow"
        ansi_color = _ANSI_YELLOW
    else:
        color_name = "green"
        ansi_color = _ANSI_GREEN

    if color_mode == "tmux":
        prefix, suffix = _TMUX_COLORS[color_name]
        dot = f"{prefix}●{suffix}"
    else:
        dot = f"{ansi_color}●{_ANSI_RESET}"

    ctx_label = (f"{ctx_size // 1024}k" if ctx_size % 1024 == 0 else f"{round(ctx_size / 1000)}k") if ctx_size > 0 else "?"
    known_cost = est_cost is not None and math.isfinite(est_cost)
    if cost_unit == "free":
        cost = "free"
    elif cost_unit == "cu":
        cost = f"~{est_cost:.1f} CUs" if known_cost else "cost unknown"
    elif known_cost:
        cost = f"~${est_cost:.2f}"
    else:
        cost = "cost unknown"
    time_part = "expired" if expired else f"{_format_hm(remaining_seconds)}/{_format_total_h(total_seconds)}"
    parts = [
        f"{dot} {model}",
        f"{provider} {gpu}".strip(),
        time_part,
        cost,
        f"ctx {ctx_label}",
    ]
    if agent:
        parts.append(agent)
    return " · ".join(parts)


def redact_argv(argv: list[str]) -> list[str]:
    result: list[str] = []
    redact_next = False
    for token in argv:
        if redact_next:
            result.append("***")
            redact_next = False
            continue
        if token in _SECRET_FLAGS:
            result.append(token)
            redact_next = True
            continue
        matched_prefix = next((f"{flag}=" for flag in _SECRET_FLAGS if token.startswith(f"{flag}=")), None)
        if matched_prefix:
            result.append(f"{matched_prefix}***")
            continue
        result.append(token)
    return result


def load_project_config(project_dir: Path) -> dict[str, Any]:
    config_path = Path(project_dir) / ".modserve.toml"
    if not config_path.is_file():
        return {}
    try:
        with config_path.open("rb") as fh:
            data = tomllib.load(fh)
    except (tomllib.TOMLDecodeError, OSError) as exc:
        raise ValueError(f"cannot read {config_path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def resolve_launch_config(
    cli_args: dict[str, Any],
    project_dir: Path,
    global_config: dict[str, Any] | None = None,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    if defaults:
        for k, v in defaults.items():
            if v is not None:
                resolved[k] = v
    if global_config:
        for k, v in global_config.items():
            if v is not None:
                resolved[k] = v
    project_cfg = load_project_config(project_dir)
    for k, v in project_cfg.items():
        if v is not None:
            resolved[k] = v
    for k, v in cli_args.items():
        if v is not None and v != "":
            resolved[k] = v
    return resolved


def _tmux_session_name(project_dir: Path, env: dict[str, str] | None = None) -> str:
    """One tmux session per (project, endpoint): a new endpoint must not reattach to an agent holding the old one."""
    material = str(project_dir.resolve()) + "|" + "|".join(f"{k}={v}" for k, v in sorted((env or {}).items()))
    return f"modserve-{hashlib.sha256(material.encode('utf-8')).hexdigest()[:10]}"


def status_line_command(sid: str) -> str:
    """Shell command tmux runs for the status bar; works without an activated venv."""
    import re as _re
    import shlex
    import sys

    if not _re.fullmatch(r"[A-Za-z0-9_.-]+", sid):
        raise ValueError(f"invalid session id: {sid!r}")
    exe = shutil.which("modserve")
    if exe:
        base = shlex.quote(exe)
    else:  # source checkout: tmux runs in the project dir, so point PYTHONPATH at this checkout
        root = Path(__file__).resolve().parent.parent
        base = f"env PYTHONPATH={shlex.quote(str(root))} {shlex.quote(sys.executable)} -m src.cli"
    return f"{base} status-line {shlex.quote(sid)} --tmux"


def _format_tmux_status_cmd(cmd: str) -> str:
    """Keep a command safe inside tmux's `#(...)` format directive."""
    if "\n" in cmd or "\r" in cmd or "\0" in cmd or ")" in cmd:
        raise ValueError("refusing unsafe characters in tmux status-left command")
    return cmd.replace("#", "##")


def _escape_tmux_value(value: str) -> str:
    if "\n" in value or "\r" in value or "\0" in value:  # a newline would start a new tmux command in `source-file -`
        raise ValueError("refusing to put a newline/NUL into a tmux environment value")
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")


def _inject_tmux_env(tmux_bin: str, session: str, env_vars: dict[str, str], env: dict[str, str]) -> None:
    import re as _re

    if not env_vars:
        return
    if not _re.fullmatch(r"[A-Za-z0-9_.-]+", session):
        raise ValueError(f"invalid tmux session name: {session!r}")
    for k in env_vars:
        if not _re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"invalid environment variable name: {k!r}")
    lines = [
        f'set-environment -t {session} {k} "{_escape_tmux_value(v)}"'
        for k, v in env_vars.items()
    ]
    script = "\n".join(lines) + "\n"
    res = subprocess.run([tmux_bin, "source-file", "-"], input=script, text=True, env=env, check=False)
    if res.returncode != 0:
        print(
            f"warning: tmux could not set the session environment (exit {res.returncode}); "
            "the agent may start without the endpoint/api key",
            file=sys.stderr,
        )


def launch_agent(
    spec: LaunchSpec,
    *,
    use_tmux: bool = True,
    tmux_session: str | None = None,
    status_line_cmd: str | None = None,
    exec_fn: Callable[..., Any] | None = None,
) -> int:
    env = {**os.environ, **spec.env}
    tmux_bin = shutil.which("tmux") if use_tmux else None

    if tmux_bin:
        safe_status_cmd = _format_tmux_status_cmd(status_line_cmd) if status_line_cmd else None
        session = tmux_session or _tmux_session_name(spec.cwd, spec.env)
        if exec_fn is not None:
            cmd = [tmux_bin, "has-session", "-t", session]
            return int(exec_fn(cmd, env=env, cwd=spec.cwd))

        has_session = subprocess.run(
            [tmux_bin, "has-session", "-t", session],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0

        if not has_session:
            # Start an idle shell, inject env, then respawn the agent so it sees the session env
            # (`new-session <cmd>` would start the agent before the env is set, and an already
            # running tmux server would not pass the client env to the new session).
            create_cmd = [tmux_bin, "new-session", "-d", "-s", session, "-c", str(spec.cwd)]
            create_rc = subprocess.run(create_cmd, env=env, cwd=spec.cwd, check=False).returncode
            if create_rc != 0:
                return create_rc
            try:
                # Secrets go via stdin (no argv, no files).
                _inject_tmux_env(tmux_bin, session, spec.env, env)
                respawn_rc = subprocess.run(
                    [tmux_bin, "respawn-pane", "-k", "-t", session, "-c", str(spec.cwd), *spec.argv],
                    env=env,
                    check=False,
                ).returncode
            except BaseException:
                subprocess.run([tmux_bin, "kill-session", "-t", session], env=env, check=False)
                raise
            if respawn_rc != 0:
                subprocess.run([tmux_bin, "kill-session", "-t", session], env=env, check=False)
                return respawn_rc
        else:
            _inject_tmux_env(tmux_bin, session, spec.env, env)

        if safe_status_cmd:
            subprocess.run(
                [
                    tmux_bin, "set-option", "-t", session, "status-position", "top",
                    ";", "set-option", "-t", session, "status-interval", "5",
                    ";", "set-option", "-t", session, "status-left-length", "120",
                    ";", "set-option", "-t", session, "status-left", f"#({safe_status_cmd})",
                ],
                env=env,
                check=False,
            )

        if os.environ.get("TMUX"):
            return subprocess.run([tmux_bin, "switch-client", "-t", session], env=env, check=False).returncode
        return subprocess.run([tmux_bin, "attach-session", "-t", session], env=env, check=False).returncode

    if exec_fn is not None:
        return int(exec_fn(spec.argv, env=env, cwd=spec.cwd))
    result = subprocess.run(spec.argv, env=env, cwd=spec.cwd, check=False)
    return result.returncode
