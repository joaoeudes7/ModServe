"""User commands around the model server: per Docker image (config.json) and per provider (providers/<name>.json).

config.json:          {"images": {"<image ref>": {"pre_start": ["..."], "extra_args": "...",
                                                 "drop_flags": ["--x"], "binary": "/path/llama-server"}}}
                      or, for a server other than llama.cpp (`{model} {port} {ctx_size} {api_key}`):
                      {"images": {"<image ref>": {"cmd": "vllm serve {model} --port {port} --api-key {api_key}",
                                                 "health_path": "/health"}}}
providers/<name>.json: {"pre_start": ["..."], "post_start": ["..."]}

Read on the client and shipped to the remote machine, which has no modserve config. A failing
`pre_start` aborts the start; a failing `post_start` only warns. Both run with `sh -e`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from . import load_config, load_provider_config

PRE_ENV = "MODSERVE_PRE_START_B64"
POST_ENV = "MODSERVE_POST_START_B64"


@dataclass(frozen=True)
class ImageHooks:
    pre_start: str = ""
    extra_args: str = ""
    drop_flags: tuple[str, ...] = ()
    binary: str = ""
    cmd: str = ""  # a whole server command (any OpenAI-compatible server): the image then runs the `custom` engine
    health_path: str = ""


def _script(value: Any) -> str:
    """A command or a list of commands as one shell script."""
    lines = value if isinstance(value, list) else [value]
    return "\n".join(str(line).strip() for line in lines if isinstance(line, str) and line.strip())


def image_hooks(image: str) -> ImageHooks:
    images = load_config().get("images")
    row = images.get(image) if isinstance(images, dict) else None
    if not isinstance(row, dict):
        return ImageHooks()
    drop = row.get("drop_flags")
    return ImageHooks(
        pre_start=_script(row.get("pre_start")),
        extra_args=str(row.get("extra_args") or "").strip(),
        drop_flags=tuple(str(f) for f in drop) if isinstance(drop, list) else (),
        binary=str(row.get("binary") or "").strip(),
        cmd=str(row.get("cmd") or "").strip(),
        health_path=str(row.get("health_path") or "").strip(),
    )


def provider_hooks(provider: str) -> tuple[str, str]:
    """(pre_start, post_start) configured for `provider`."""
    cfg = load_provider_config(provider)
    return _script(cfg.get("pre_start")), _script(cfg.get("post_start"))


def session_hooks(provider: str, image: str) -> tuple[ImageHooks, str]:
    """Hooks of one session: the image's settings (with the provider's pre_start first) and the post_start."""
    pre_start, post_start = provider_hooks(provider) if provider else ("", "")
    # Colab/Kaggle run no Docker image: image settings do not apply there
    image_settings = image_hooks("" if provider in ("colab", "kaggle") else image)
    combined = "\n".join(s for s in (pre_start, image_settings.pre_start) if s)
    return replace(image_settings, pre_start=combined), post_start


def run_hook(name: str, script: str, values: dict) -> bool:
    """Run one hook with `values` in its environment. False when it fails.

    Self-contained: its source is also injected into the Colab/Kaggle scripts.
    """
    import os
    import subprocess

    print(f"modserve: running {name}", flush=True)
    env = {**os.environ, **{key: str(value) for key, value in values.items()}}
    ok = subprocess.run(["sh", "-ec", script], env=env, check=False).returncode == 0
    if not ok:
        print(f"modserve: {name} failed", flush=True)
    return ok


def hook_values(provider: str, model: str, port: int, api_key: str) -> dict[str, str]:
    """The environment every hook gets, on every provider."""
    return {
        "MODSERVE_PROVIDER": provider, "MODSERVE_MODEL": model,
        "MODSERVE_PORT": str(port), "MODSERVE_API_KEY": api_key,
    }


def hook_env(config: Any, provider: str) -> dict[str, str]:
    """Env vars carrying the hooks (base64: quotes and newlines survive any provider's env handling)."""
    import base64

    values = {PRE_ENV: getattr(config, "pre_start", ""), POST_ENV: getattr(config, "post_start", "")}
    env = {k: base64.b64encode(v.encode()).decode() for k, v in values.items() if v}
    if env:
        env["MODSERVE_PROVIDER"] = provider
        env["MODSERVE_MODEL"] = str(getattr(config, "model_id", "") or "")
    return env


def _export_shell(port: int) -> str:
    """Shell form of `hook_values`: provider and model come from `hook_env`, the key from the server's env."""
    return (
        f'MODSERVE_PORT={int(port)}; MODSERVE_API_KEY="${{LLAMA_API_KEY:-}}"; '
        'export MODSERVE_PORT MODSERVE_API_KEY; '
    )


def pre_start_shell(port: int, on_failure: str) -> str:
    """POSIX sh that runs the pre_start hook, if any; `on_failure` runs when it fails."""
    return (
        f'if [ -n "${{{PRE_ENV}:-}}" ]; then echo "modserve: running pre_start"; {_export_shell(port)}'
        f'echo "${PRE_ENV}" | base64 -d | sh -e || {{ echo "modserve: pre_start failed"; {on_failure}; }}; fi; '
    )


def post_start_shell(port: int) -> str:
    """POSIX sh that waits (in the background) for the server's /health and then runs the post_start hook."""
    return (
        f'if [ -n "${{{POST_ENV}:-}}" ]; then ( i=0; '
        f'until curl -fsS --max-time 5 http://127.0.0.1:{int(port)}/health >/dev/null 2>&1; do '
        'i=$((i+1)); [ $i -ge 360 ] && exit 0; sleep 5; done; echo "modserve: running post_start"; '
        f'{_export_shell(port)}echo "${POST_ENV}" | base64 -d | sh -e || echo "modserve: post_start failed" ) & fi; '
    )
