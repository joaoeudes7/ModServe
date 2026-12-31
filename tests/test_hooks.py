"""User hooks: per image (config.json) and per provider (providers/<name>.json)."""
from __future__ import annotations

import base64
import json
import subprocess
from types import SimpleNamespace

import pytest

from src.engines import LlamaCppEngine
from src.providers import save_config, save_provider_config
from src.providers import hooks


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))


def test_image_and_provider_hooks_are_read_from_config():
    save_config({"images": {"me/img:1": {
        "pre_start": ["echo a", "echo b"], "extra_args": "--foo 1", "drop_flags": ["--x"], "binary": "/bin/s",
    }}})
    save_provider_config("vast", {"post_start": "echo up"})
    got = hooks.image_hooks("me/img:1")
    assert got == hooks.ImageHooks("echo a\necho b", "--foo 1", ("--x",), "/bin/s")
    assert hooks.image_hooks("other") == hooks.ImageHooks()
    assert hooks.provider_hooks("vast") == ("", "echo up")
    assert hooks.provider_hooks("runpod") == ("", "")


def test_engine_honours_image_binary_and_drop_flags():
    cmd = LlamaCppEngine().serve_cmd("a/b", binary="/bin/s", drop_flags=("--kv-unified",))
    assert cmd[0] == "/bin/s"
    assert "--kv-unified" not in cmd


def _env(**scripts):
    return hooks.hook_env(SimpleNamespace(model_id="a/b", **scripts), "vast")


def test_pre_start_shell_runs_the_script_and_stops_on_failure():
    script = hooks.pre_start_shell(8080, "exit 7") + "echo server"
    ok = subprocess.run(["sh", "-c", script], env={"PATH": "/usr/bin:/bin", **_env(pre_start="echo 'quoted \"x\"'")}, capture_output=True, text=True)
    assert ok.returncode == 0
    assert 'quoted "x"' in ok.stdout and "server" in ok.stdout
    bad = subprocess.run(["sh", "-c", script], env={"PATH": "/usr/bin:/bin", **_env(pre_start="false\necho no")}, capture_output=True, text=True)
    assert bad.returncode == 7
    assert "server" not in bad.stdout


def test_post_start_shell_waits_for_health_then_runs(tmp_path):
    (tmp_path / "curl").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "curl").chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "LLAMA_API_KEY": "k", **_env(post_start='echo "$MODSERVE_PORT $MODSERVE_API_KEY"')}
    out = subprocess.run(["sh", "-c", hooks.post_start_shell(8080) + "wait"], env=env, capture_output=True, text=True, timeout=20)
    assert "8080 k" in out.stdout
    assert base64.b64decode(env[hooks.POST_ENV]).decode().startswith("echo")
    assert json.dumps(env)


def test_no_hooks_no_env():
    assert _env(pre_start="", post_start="") == {}


def test_image_command_switches_to_the_custom_engine(monkeypatch):
    import os

    from src import cli

    save_config({"images": {"me/vllm": {"cmd": "vllm serve {model} --api-key {api_key}", "health_path": "/ping"}}})
    for name in ("MODSERVE_ENGINE", "MODSERVE_ENGINE_CMD", "MODSERVE_ENGINE_HEALTH", "MODSERVE_IMAGE"):
        monkeypatch.setenv(name, "")
    cli._apply_image_command("me/vllm")
    assert os.environ["MODSERVE_ENGINE"] == "custom"
    assert os.environ["MODSERVE_ENGINE_HEALTH"] == "/ping"
    assert os.environ["MODSERVE_IMAGE"] == "me/vllm"

    monkeypatch.setenv("MODSERVE_ENGINE", "llamacpp")  # an explicit --engine wins
    monkeypatch.setenv("MODSERVE_ENGINE_CMD", "")
    cli._apply_image_command("me/vllm")
    assert os.environ["MODSERVE_ENGINE"] == "llamacpp"


def test_every_provider_gives_hooks_the_same_variables(capfd):
    """Shell (RunPod/Vast) and Python (Modal/Colab/Kaggle) runners expose one environment."""
    show = 'echo "$MODSERVE_PROVIDER $MODSERVE_MODEL $MODSERVE_PORT $MODSERVE_API_KEY"'
    env = {"PATH": "/usr/bin:/bin", "LLAMA_API_KEY": "k", **_env(pre_start=show)}
    shell = subprocess.run(["sh", "-c", hooks.pre_start_shell(8080, "exit 1")], env=env, capture_output=True, text=True)
    assert "vast a/b 8080 k" in shell.stdout
    assert hooks.run_hook("pre_start", show, hooks.hook_values("vast", "a/b", 8080, "k")) is True
    assert "vast a/b 8080 k" in capfd.readouterr().out
    assert hooks.run_hook("pre_start", "false", {}) is False


def test_notebook_script_carries_the_shared_runner():
    from src.providers.remote_common import REMOTE_COMMON_SNIPPET

    assert "def run_hook(" in REMOTE_COMMON_SNIPPET
    assert 'run_hook("pre_start"' in REMOTE_COMMON_SNIPPET
    compile(REMOTE_COMMON_SNIPPET, "<remote>", "exec")
