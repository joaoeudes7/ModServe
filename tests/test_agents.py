from __future__ import annotations

import json
import pathlib
from unittest.mock import patch

import pytest

from src.agents import (
    AGENT_PRESETS,
    Endpoint,
    build_launch_spec,
    check_agent_binary,
    detect_agents,
    detect_opencode_version,
    format_status_line,
    launch_agent,
    load_project_config,
    normalize_base_url,
    redact_argv,
    resolve_launch_config,
)


def _sample_endpoint() -> Endpoint:
    return Endpoint(
        base_url="https://example.modal.run/v1",
        api_key="sk-secret-value-123",
        model_id="Qwen/Qwen3-Coder-30B",
        ctx_size=32768,
    )


def test_opencode_build_spec_inline_json_and_no_secret_in_json_or_argv(tmp_path: pathlib.Path) -> None:
    endpoint = _sample_endpoint()
    with patch("pathlib.Path.write_text", side_effect=AssertionError("must not write files")), \
         patch("pathlib.Path.write_bytes", side_effect=AssertionError("must not write files")):
        spec = build_launch_spec("opencode", endpoint, tmp_path)

    assert spec.argv == ["opencode", "--standalone"]
    assert spec.cwd == tmp_path
    assert spec.env["MODSERVE_API_KEY"] == endpoint.api_key
    assert endpoint.api_key not in " ".join(spec.argv)

    raw_cfg = spec.env["OPENCODE_CONFIG_CONTENT"]
    assert endpoint.api_key not in raw_cfg
    cfg = json.loads(raw_cfg)
    assert cfg["$schema"] == "https://opencode.ai/config.json"
    assert cfg["model"] == f"modserve/{endpoint.model_id}"
    modserve = cfg["provider"]["modserve"]
    assert modserve["npm"] == "@ai-sdk/openai-compatible"
    assert modserve["options"]["baseURL"] == endpoint.base_url
    assert modserve["options"]["apiKey"] == "{env:MODSERVE_API_KEY}"
    assert modserve["models"][endpoint.model_id]["limit"] == {"context": 32768, "output": 8192}


def test_resolve_launch_config_precedence(tmp_path: pathlib.Path) -> None:
    toml_file = tmp_path / ".modserve.toml"
    toml_file.write_text(
        'provider = "colab"\nmodel = "toml-model"\ngpu = "L4"\nagent = "opencode"\n',
        encoding="utf-8",
    )

    resolved = resolve_launch_config(
        cli_args={"gpu": "A100", "model": ""},
        project_dir=tmp_path,
        global_config={"provider": "kaggle", "timeout": "2h", "gpu": "T4"},
        defaults={"provider": "modal", "timeout": "4h", "extra": "default-val"},
    )
    assert resolved["gpu"] == "A100"           # cli wins
    assert resolved["model"] == "toml-model"   # .modserve.toml beats empty cli
    assert resolved["provider"] == "colab"     # .modserve.toml beats global
    assert resolved["timeout"] == "2h"         # global beats defaults
    assert resolved["extra"] == "default-val"  # default used when unset elsewhere
    assert resolved["agent"] == "opencode"


def test_load_project_config_missing_and_malformed(tmp_path: pathlib.Path) -> None:
    assert load_project_config(tmp_path) == {}
    (tmp_path / ".modserve.toml").write_text("provider = [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        load_project_config(tmp_path)


@pytest.mark.parametrize(
    ("color_mode", "green", "yellow", "red"),
    [
        ("ansi", "\033[32m●\033[0m", "\033[33m●\033[0m", "\033[31m●\033[0m"),
        ("tmux", "#[fg=green]●#[default]", "#[fg=yellow]●#[default]", "#[fg=red]●#[default]"),
    ],
)
def test_format_status_line_states(color_mode: str, green: str, yellow: str, red: str) -> None:
    ok = format_status_line(
        "Qwen-30B", "modal", "A100", 9660, 14400, 1.42, 32768,
        agent="opencode", alive=True, color_mode=color_mode,
    )
    assert green in ok
    assert "Qwen-30B" in ok
    assert "modal A100" in ok
    assert "2h41m/4h" in ok
    assert "~$1.42" in ok
    assert "ctx 32k" in ok
    assert ok.endswith("· opencode")

    low = format_status_line("Qwen-30B", "modal", "A100", 300, 3600, 0.5, 32000, alive=True, color_mode=color_mode)
    assert yellow in low
    assert "· opencode" not in low

    down = format_status_line("Qwen-30B", "modal", "A100", 0, 3600, 0.5, 32000, alive=False, color_mode=color_mode)
    assert red in down


def test_detect_agents_and_missing_binary_hint() -> None:
    present = detect_agents(which=lambda name: f"/usr/bin/{name}" if name == "opencode" else None)
    assert [p.name for p in present] == ["opencode"]

    missing = detect_agents(which=lambda _name: None)
    assert missing == []

    preset = AGENT_PRESETS["opencode"]
    assert check_agent_binary(preset, which=lambda _name: None) is None
    assert "opencode" in preset.install_hint.lower()


def test_redact_argv() -> None:
    argv = [
        "cmd",
        "--api-key",
        "sk-123",
        "--token=tok-456",
        "--hf-token",
        "hf_789",
        "--model",
        "Qwen",
    ]
    assert redact_argv(argv) == [
        "cmd",
        "--api-key",
        "***",
        "--token=***",
        "--hf-token",
        "***",
        "--model",
        "Qwen",
    ]


def test_build_launch_spec_unknown_agent(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="Unknown agent"):
        build_launch_spec("nonexistent", _sample_endpoint(), tmp_path)


def test_normalize_base_url() -> None:
    assert normalize_base_url("https://example.modal.run") == "https://example.modal.run/v1"
    assert normalize_base_url("https://example.modal.run/") == "https://example.modal.run/v1"
    assert normalize_base_url("https://example.modal.run/v1") == "https://example.modal.run/v1"
    assert normalize_base_url("https://example.modal.run/v1/") == "https://example.modal.run/v1"
    assert normalize_base_url("https://ws--llm-t4.us-east.modal.direct?s=sess1") == (
        "https://ws--llm-t4.us-east.modal.direct/v1?s=sess1"
    )
    assert normalize_base_url("") == ""


def test_detect_opencode_version() -> None:
    assert detect_opencode_version(which=lambda _n: None) is None

    fake_res = type("Res", (), {"returncode": 0, "stdout": "opencode 0.2.1\n", "stderr": ""})()
    with patch("src.agents.subprocess.run", return_value=fake_res):
        assert detect_opencode_version(which=lambda _n: "/usr/bin/opencode") == "opencode 0.2.1"


@pytest.mark.parametrize("in_tmux", [True, False])
def test_launch_agent_tmux_injects_env_via_stdin_before_respawn(tmp_path: pathlib.Path, monkeypatch, in_tmux: bool) -> None:
    import subprocess

    endpoint = _sample_endpoint()
    spec = build_launch_spec("opencode", endpoint, tmp_path)
    calls: list[tuple[list[str], str | None]] = []

    def fake_run(cmd, input=None, **kwargs):
        calls.append((list(cmd), input))
        return subprocess.CompletedProcess(cmd, 1 if "has-session" in cmd else 0)

    monkeypatch.setattr("src.agents.shutil.which", lambda name: "/usr/bin/tmux")
    monkeypatch.setattr("src.agents.subprocess.run", fake_run)
    if in_tmux:
        monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,1,0")
    else:
        monkeypatch.delenv("TMUX", raising=False)

    rc = launch_agent(spec, use_tmux=True, tmux_session="modserve-test", status_line_cmd="modserve status-line s1 --tmux")

    assert rc == 0
    verbs = [c[0][1] for c in calls]
    assert verbs.index("new-session") < verbs.index("source-file") < verbs.index("respawn-pane")
    new_session = next(c for c in calls if c[0][1] == "new-session")[0]
    assert "opencode" not in new_session
    for cmd, _stdin in calls:
        assert endpoint.api_key not in " ".join(cmd)
    source_calls = [(cmd, stdin) for cmd, stdin in calls if "source-file" in cmd]
    assert len(source_calls) == 1
    assert source_calls[0][1] is not None
    assert f'set-environment -t modserve-test MODSERVE_API_KEY "{endpoint.api_key}"' in source_calls[0][1]
    assert any("status-left-length" in cmd and "120" in cmd for cmd, _ in calls)
    assert any("switch-client" in cmd for cmd, _ in calls) is in_tmux


def test_launch_agent_kills_orphaned_session_on_respawn_or_env_failure(monkeypatch):
    import subprocess
    from pathlib import Path

    from src import agents

    calls: list[list[str]] = []

    def fake_run(cmd, input=None, **kwargs):
        calls.append(list(cmd))
        verb = cmd[1]
        rc = 1 if verb in ("has-session", "respawn-pane") else 0
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr(agents.shutil, "which", lambda name: "/usr/bin/tmux")
    monkeypatch.setattr(agents.subprocess, "run", fake_run)
    spec = agents.LaunchSpec(argv=["opencode"], env={"MODSERVE_API_KEY": "k"}, cwd=Path("/tmp"))
    assert agents.launch_agent(spec, use_tmux=True, tmux_session="orphan-1") == 1
    assert any(c[1] == "kill-session" and "orphan-1" in c for c in calls)

    calls.clear()

    def fake_run_ok(cmd, input=None, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1 if cmd[1] == "has-session" else 0)

    monkeypatch.setattr(agents.subprocess, "run", fake_run_ok)
    monkeypatch.setattr(agents, "_inject_tmux_env", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad env")))
    with pytest.raises(ValueError, match="bad env"):
        agents.launch_agent(spec, use_tmux=True, tmux_session="orphan-2")
    assert any(c[1] == "kill-session" and "orphan-2" in c for c in calls)


def test_status_line_command_and_tmux_reject_or_escape_directives(monkeypatch):
    import subprocess
    from pathlib import Path

    from src import agents

    for bad_sid in ("s1)#(id)", "s1#{pane_pid}", "s1#foo", "a;b", "a b"):
        with pytest.raises(ValueError, match="invalid session id"):
            agents.status_line_command(bad_sid)

    assert "s_1.a-b" in agents.status_line_command("s_1.a-b")

    calls: list[list[str]] = []

    def fake_run(cmd, input=None, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1 if cmd[1] == "has-session" else 0)

    monkeypatch.setattr(agents.shutil, "which", lambda name: "/usr/bin/tmux")
    monkeypatch.setattr(agents.subprocess, "run", fake_run)
    spec = agents.LaunchSpec(argv=["opencode"], env={}, cwd=Path("/tmp"))

    with pytest.raises(ValueError, match="unsafe characters"):
        agents.launch_agent(spec, use_tmux=True, tmux_session="t-bad", status_line_cmd="echo s1)#(id)")
    assert calls == []  # fails before creating a tmux session

    agents.launch_agent(spec, use_tmux=True, tmux_session="t-hash", status_line_cmd="echo '#{pane_pid}'")
    set_opt = next(c for c in calls if "status-left" in c)
    assert set_opt[set_opt.index("status-left") + 1] == "#(echo '##{pane_pid}')"

    assert agents._escape_tmux_value('a"b$c') == 'a\\"b\\$c'
    for bad in ("x\nrun-shell 'id'", "x\r", "x\0"):
        with pytest.raises(ValueError):
            agents._escape_tmux_value(bad)


def test_agent_state_uses_the_configured_config_dir(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.delenv("MODSERVE_AGENT_STATE_PATH", raising=False)
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path / "cfg"))
    from src.tui.state import _agent_state_path

    assert _agent_state_path() == tmp_path / "cfg" / "agent_state.json"


def test_launch_agent_dialog_returns_api_only_when_selected() -> None:
    import asyncio

    pytest.importorskip("textual")
    from textual.app import App
    from textual.widgets import OptionList
    from src.tui.app import LaunchAgentDialog
    from src.tui.state import API_ONLY_AGENT

    results: list[str | None] = []

    class DummyApp(App[None]):
        def on_mount(self) -> None:
            self.push_screen(LaunchAgentDialog(which=lambda _name: None), results.append)

    async def _run() -> None:
        app = DummyApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            app.screen.query_one("#agent-list", OptionList).action_select()
            await pilot.pause()

    asyncio.run(_run())
    assert results == [API_ONLY_AGENT]
