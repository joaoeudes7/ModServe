from __future__ import annotations

import json
import sys

import pytest

import src.cli as cli
from src.providers import (
    PROVIDER_ENV_VAR,
    get_provider,
    get_provider_config_path,
    list_providers,
    load_default_provider,
    load_provider_config,
    resolve_provider_name,
    save_default_provider,
    save_provider_config,
)
from src.providers import runpod, vast
from src.providers.colab import ColabProvider
from src.providers.modal import ModalProvider, has_modal_credentials
from src.providers.runpod import RunPodProvider
from src.providers.vast import VastProvider
from conftest import make_session_config as _config


class TestProviderRegistry:
    def test_lists_modal_and_colab(self):
        names = [p.info.name for p in list_providers()]
        assert "modal" in names
        assert "colab" in names

    def test_get_provider_case_insensitive(self):
        assert isinstance(get_provider("Modal"), ModalProvider)
        assert isinstance(get_provider("COLAB"), ColabProvider)

    def test_get_provider_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("aws")


class TestResolveProviderName:
    def test_errors_when_unset(self, monkeypatch, tmp_path):
        monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        with pytest.raises(ValueError, match="No provider selected"):
            resolve_provider_name("")

    @pytest.mark.parametrize(
        ("cli_arg", "env_val", "cfg_val", "expected"),
        [
            ("modal", "colab", "colab", "modal"),
            ("", "colab", "modal", "colab"),
            ("", None, "colab", "colab"),
        ],
    )
    def test_precedence(self, monkeypatch, tmp_path, cli_arg, env_val, cfg_val, expected):
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps({"provider": cfg_val}), encoding="utf-8")
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        if env_val is None:
            monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)
        else:
            monkeypatch.setenv(PROVIDER_ENV_VAR, env_val)
        assert resolve_provider_name(cli_arg) == expected

    def test_save_and_load_default_provider(self, monkeypatch, tmp_path):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        saved = save_default_provider("colab")
        assert saved == cfg_path
        assert load_default_provider() == "colab"

    def test_save_unknown_provider_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        with pytest.raises(ValueError, match="Unknown provider"):
            save_default_provider("gcp")

    def test_per_provider_configs_are_isolated(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        modal_path = save_provider_config("modal", {"region": "us-east", "gpu": "L4"})
        colab_path = save_provider_config("colab", {"gpu": "T4", "high_mem": True})

        assert modal_path == tmp_path / "providers" / "modal.json"
        assert colab_path == tmp_path / "providers" / "colab.json"
        assert modal_path != colab_path
        assert load_provider_config("modal") == {"region": "us-east", "gpu": "L4"}
        assert load_provider_config("colab") == {"gpu": "T4", "high_mem": True}
        assert get_provider_config_path("modal") == modal_path

    def test_per_provider_config_unknown_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider_config_path("azure")

    def test_save_config_atomic_0600_and_mtime_cache(self, monkeypatch, tmp_path):
        import os
        import stat

        from src import providers

        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
        replaced = []
        real_replace = os.replace

        def spy(src, dst):
            replaced.append((str(src), str(dst)))
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", spy)
        path = providers.save_config({"hf_token": "hf_secret", "provider": "colab"})
        assert replaced and replaced[-1][1] == str(path)
        assert json.loads(path.read_text())["provider"] == "colab"
        assert [p.name for p in tmp_path.iterdir()] == ["config.json"]
        assert stat.S_IMODE(os.stat(cfg_path).st_mode) == 0o600

        p_path = providers.save_provider_config("colab", {"api_key": "k_secret"})
        assert stat.S_IMODE(os.stat(p_path).st_mode) == 0o600

        # Mutating the returned dict must not poison the mtime-cached state.
        first = providers.load_config()
        first["provider"] = "tampered"
        assert providers.load_config()["provider"] == "colab"

    def test_upstream_image_is_pinned_by_digest_and_refreshed_weekly(self, monkeypatch):
        from src import providers

        stored, digests = {}, iter(["sha256:aaa", "sha256:bbb"])
        monkeypatch.delenv("MODSERVE_PIN_IMAGE", raising=False)
        monkeypatch.setattr(providers, "load_config", lambda: stored)
        monkeypatch.setattr(providers, "save_config", stored.update)
        monkeypatch.setattr(providers, "_registry_digest", lambda image: next(digests, ""))
        repo = providers.UPSTREAM_CUDA_IMAGE.rsplit(":", 1)[0]
        assert providers.pinned_upstream_ref(now=1000) == f"{repo}@sha256:aaa"
        assert providers.pinned_upstream_ref(now=2000) == f"{repo}@sha256:aaa"
        assert providers.pinned_upstream_ref(now=1000 + 8 * 86400) == f"{repo}@sha256:bbb"
        assert providers.pinned_upstream_ref(now=1000 + 30 * 86400) == f"{repo}@sha256:bbb"  # registry unreachable


class TestColabProvider:
    @pytest.mark.parametrize(
        ("gpu", "high_mem", "expected"),
        [
            ("T4", False, ["colab", "new", "-s", "s1", "--gpu", "T4"]),
            ("CPU", False, ["colab", "new", "-s", "s1"]),
            ("A100", True, ["colab", "new", "-s", "s1", "--gpu", "A100", "--high-mem"]),
        ],
    )
    def test_build_new_cmd(self, gpu, high_mem, expected):
        assert ColabProvider().build_new_cmd("s1", gpu, high_mem=high_mem) == expected

    def test_normalize_gpu_maps_modal_aliases(self):
        p = ColabProvider()
        assert p.normalize_gpu("A100-80GB") == "A100"
        assert p.normalize_gpu("A10G") == "L4"

    def test_normalize_gpu_rejects_unknown(self):
        p = ColabProvider()
        with pytest.raises(ValueError, match="not supported on Colab"):
            p.normalize_gpu("H200")

    def test_build_exec_cmd(self):
        p = ColabProvider()
        assert p.build_exec_cmd("s1", "/tmp/run.py", timeout=0) == [
            "colab", "exec", "-s", "s1", "-f", "/tmp/run.py", "--timeout", "0"
        ]
        assert p.build_exec_cmd(
            "s1", "/tmp/run.py", timeout=0, env={"HF_TOKEN": "hf_x", "MODSERVE_API_KEY": "k"}
        ) == [
            "colab", "exec", "-s", "s1", "-f", "/tmp/run.py", "--timeout", "0",
            "--env", "HF_TOKEN=hf_x",
            "--env", "MODSERVE_API_KEY=k",
        ]

    def test_generate_server_script_is_valid_python(self):
        p = ColabProvider()
        cfg = cli.SessionConfig(
            sid="s1",
            model_id="Qwen/Qwen3.5-4B-GGUF",
            hf_token="hf_test",
            api_key="secret",
            timeout_secs=3600,
            gpu_tier="T4",
            suffix="",
            gguf_model="Qwen/Qwen3.5-4B-GGUF",
            gguf_filename="model.gguf",
            port=8080,
        )
        script = p.generate_server_script(cfg)
        compile(script, "<colab_script>", "exec")
        assert '"model_id": "Qwen/Qwen3.5-4B-GGUF"' in script
        assert '"gguf_filename": "model.gguf"' in script
        assert "hf_test" not in script
        assert "secret" not in script
        assert "MODSERVE_API_KEY" in script
        assert "trycloudflare" in script

    def test_deploy_and_extend_report_unsupported(self, capsys):
        p = ColabProvider()
        p.deploy()
        out = capsys.readouterr().out
        assert "not supported on Google Colab" in out
        p.extend()
        out2 = capsys.readouterr().out
        assert "not supported on Google Colab" in out2

    def test_run_rejects_keep_alive(self, monkeypatch, capsys):
        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg, keep_alive=True) == 1
        assert "not yet supported" in capsys.readouterr().out

    def test_run_stops_session_on_success(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            if cmd[0] != "colab":  # helper commands (e.g. `ps` for the session file) are not part of this contract
                return sp.CompletedProcess(cmd, 0, stdout="")
            calls.append(list(cmd))
            return sp.CompletedProcess(cmd, 0)

        class FakePopen:  # `colab exec` is streamed through Popen so the tunnel URL can be recorded
            def __init__(self, cmd, **kwargs):
                calls.append(list(cmd))
                self.stdout = iter(["[colab] public https://abc-def.trycloudflare.com\n"])

            def wait(self):
                return 0

            def terminate(self):
                pass

        monkeypatch.setattr(sp, "run", fake_run)
        monkeypatch.setattr(sp, "Popen", FakePopen)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="hf_tok", api_key="k",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 0
        assert calls[0][:4] == ["colab", "new", "-s", "s1"]
        assert calls[1][:4] == ["colab", "exec", "-s", "s1"]
        assert calls[2] == ["colab", "stop", "-s", "s1"]

    def test_run_skips_exec_when_new_fails(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd))
            return sp.CompletedProcess(cmd, 2)

        monkeypatch.setattr(sp, "run", fake_run)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 2  # no `colab exec`; the open sessions are only listed for the report
        assert [c[:2] for c in calls if c[0] == "colab"] == [["colab", "new"], ["colab", "sessions"]]

    def test_run_stops_session_on_keyboard_interrupt(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd))
            return sp.CompletedProcess(cmd, 0)

        class InterruptedPopen:
            def __init__(self, cmd, **kwargs):
                calls.append(list(cmd))

                def lines():
                    raise KeyboardInterrupt()
                    yield ""  # pragma: no cover

                self.stdout = lines()

            def wait(self):
                return 0

            def terminate(self):
                pass

        monkeypatch.setattr(sp, "run", fake_run)
        monkeypatch.setattr(sp, "Popen", InterruptedPopen)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 0
        assert calls[-1] == ["colab", "stop", "-s", "s1"]

    def test_stop_all_sessions_passes_timeout_and_warns_on_timeout(self, monkeypatch, tmp_path, capsys):
        import subprocess as sp

        p = ColabProvider()
        sessions_path = tmp_path / "sessions.json"
        sessions_path.write_text(json.dumps({"s1": {}, "s2": {}}), encoding="utf-8")
        monkeypatch.setenv("MODSERVE_COLAB_SESSIONS_PATH", str(sessions_path))
        monkeypatch.setattr("src.local_sessions.load_local_sessions", lambda: {})
        stop_calls: list[tuple[list[str], dict]] = []

        def fake_run(cmd, *args, **kwargs):
            if cmd[:2] == ["colab", "stop"]:
                stop_calls.append((list(cmd), dict(kwargs)))
                raise sp.TimeoutExpired(cmd, kwargs.get("timeout", 0))
            return sp.CompletedProcess(cmd, 0)

        monkeypatch.setattr(sp, "run", fake_run)
        p._stop_all_sessions()
        assert [c[0] for c in stop_calls] == [["colab", "stop", "-s", "s1"], ["colab", "stop", "-s", "s2"]]
        assert all(c[1].get("timeout") == 60 for c in stop_calls)
        assert "Warning: failed to stop Colab session" in capsys.readouterr().out

    def test_run_stop_session_uses_timeout_and_handles_timeout_expired(self, monkeypatch, capsys):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        monkeypatch.setattr(p, "_stop_all_sessions", lambda: None)
        stop_kwargs: list[dict] = []

        def fake_run(cmd, *args, **kwargs):
            if cmd[:2] == ["colab", "stop"]:
                stop_kwargs.append(dict(kwargs))
                raise sp.TimeoutExpired(cmd, kwargs.get("timeout", 0))
            return sp.CompletedProcess(cmd, 0)

        class FakePopen:
            def __init__(self, cmd, **kwargs):
                self.stdout = iter([])

            def wait(self):
                return 0

            def terminate(self):
                pass

        monkeypatch.setattr(sp, "run", fake_run)
        monkeypatch.setattr(sp, "Popen", FakePopen)
        cfg = cli.SessionConfig(
            sid="s-timeout", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 0
        assert len(stop_kwargs) == 1
        assert stop_kwargs[0].get("timeout") == 60
        assert "Warning: failed to stop Colab session 's-timeout'" in capsys.readouterr().out

    def test_stop_owner_uses_shorter_wait_after_sigkill(self, monkeypatch):
        import signal

        import src.providers.colab as colab_mod

        p = ColabProvider()
        kills: list[tuple[int, int]] = []
        clock = [0.0]
        sleeps: list[float] = []

        monkeypatch.setattr("src.local_sessions._alive", lambda pid, started: True)
        monkeypatch.setattr(colab_mod.os, "kill", lambda pid, sig: kills.append((pid, sig)))
        monkeypatch.setattr(colab_mod.time, "time", lambda: clock[0])

        def fake_sleep(dt):
            sleeps.append(dt)
            clock[0] += 5.0

        monkeypatch.setattr(colab_mod.time, "sleep", fake_sleep)
        p._stop_owner({"pid": 999999, "pid_started": "t0"}, wait=90.0)

        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        assert [s for _, s in kills] == [signal.SIGTERM, sigkill]
        # 90s / 5s = 18 sleeps for SIGTERM, 10s / 5s = 2 sleeps for SIGKILL (20 total, not 36)
        assert len(sleeps) == 20

    def test_colab_run_returns_nonzero_when_ipython_swallows_remote_system_exit(self, monkeypatch):
        import subprocess as sp

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        monkeypatch.setattr(sp, "run", lambda cmd, *a, **kw: sp.CompletedProcess(cmd, 0))

        class FakeIPythonExec:
            def __init__(self, cmd, **kw):
                del cmd, kw
                self.stdout = iter(["[colab] llama-server exited early with code 1\n", "SystemExit: 1\n"])

            def wait(self):
                return 0  # colab exec runs inside IPython, which catches SystemExit and returns 0

            def terminate(self):
                pass

        monkeypatch.setattr(sp, "Popen", FakeIPythonExec)
        cfg = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        assert p.run(cfg) == 1

    def test_colab_closes_every_session_before_starting_another(self, monkeypatch, tmp_path):
        import signal
        import subprocess as sp
        import threading

        from src import local_sessions as ls

        colab_sessions = tmp_path / "colab-sessions.json"
        colab_sessions.write_text(json.dumps({"ui-run-1": {}, "my-notebook": {}}))
        monkeypatch.setenv("MODSERVE_COLAB_SESSIONS_PATH", str(colab_sessions))
        owner = sp.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        reaper = threading.Thread(target=owner.wait, daemon=True)  # the TUI reaps its children the same way
        reaper.start()
        ls.save_local_session("ui-run-2", {"provider": "colab", "timeout": 3600, "pid": owner.pid, "url": ""})

        real_run = sp.run
        calls: list[list[str]] = []

        def fake_run(cmd, *a, **kw):
            if cmd and cmd[0] == "colab":
                calls.append(list(cmd))
                return sp.CompletedProcess(cmd, 0)
            return real_run(cmd, *a, **kw)

        monkeypatch.setattr(sp, "run", fake_run)
        try:
            ColabProvider()._stop_all_sessions()
            reaper.join(5)
            assert owner.returncode == -signal.SIGTERM
        finally:
            owner.kill()
        assert [c[3] for c in calls if c[1] == "stop"] == ["ui-run-1", "my-notebook"]
        assert ls.load_local_sessions() == {}

    def test_colab_releases_the_vm_when_closed_during_creation(self, monkeypatch):
        import signal
        import subprocess as sp

        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(list(cmd[:2]))
            if cmd[:2] == ["colab", "new"]:
                signal.raise_signal(signal.SIGTERM)  # the tab is closed while the VM is being allocated
            return sp.CompletedProcess(cmd, 0, "", "")

        provider = ColabProvider()
        monkeypatch.setattr(provider, "ensure_auth", lambda: True)
        monkeypatch.setattr("src.providers.colab.subprocess.run", fake_run)
        config = cli.SessionConfig(
            sid="s1", model_id="org/m", hf_token="", api_key="", timeout_secs=3600,
            gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        before = signal.getsignal(signal.SIGTERM)
        assert provider.run(config) == 143
        assert [c for c in calls if c[0] == "colab"] == [["colab", "new"], ["colab", "stop"]]
        assert signal.getsignal(signal.SIGTERM) is before


class TestModalProvider:
    def test_has_modal_credentials_and_ensure_auth(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
        assert not has_modal_credentials()

        p = ModalProvider()
        monkeypatch.setattr(p, "check_available", lambda: True)
        assert p.ensure_auth() is False

        monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
        assert has_modal_credentials() is True
        assert p.ensure_auth() is True

        monkeypatch.delenv("MODAL_TOKEN_ID")
        token_json = tmp_path / ".modal" / "token.json"
        token_json.parent.mkdir()
        token_json.write_text("{}", encoding="utf-8")
        assert has_modal_credentials() is True
        assert p.ensure_auth() is True

    def test_auth_uses_found_cli_and_login_cmd(self, monkeypatch):
        import subprocess as sp

        p = ModalProvider()
        seen: list[list[str]] = []
        monkeypatch.setattr(sp, "run", lambda cmd, **kw: seen.append(list(cmd)))

        monkeypatch.setattr(type(p.info), "find_cli", lambda self: "/opt/venv/bin/modal")
        p.auth()
        monkeypatch.setattr(type(p.info), "find_cli", lambda self: None)
        p.auth()

        assert seen == [
            ["/opt/venv/bin/modal", "token", "new"],
            ["modal", "token", "new"],
        ]


def _load_remote_ns() -> dict[str, object]:
    from src.providers.binary_cache import BINARY_CACHE_SNIPPET
    from src.providers.remote_common import REMOTE_COMMON_SNIPPET

    ns: dict[str, object] = {"CONFIG": {}, "TAG": "colab"}
    exec(compile("import os\n" + BINARY_CACHE_SNIPPET + "\n" + REMOTE_COMMON_SNIPPET, "<remote>", "exec"), ns)  # noqa: S102
    return ns


class TestRemoteCommonServe:
    def test_serve_exits_and_terminates_without_tunnel_on_health_timeout(self):
        import subprocess as sp

        ns = _load_remote_ns()

        events: list[str] = []

        class LiveProc:
            def __init__(self):
                self.alive = True
                self.wait_calls = 0

            def poll(self):
                return None if self.alive else -9

            def terminate(self):
                events.append("terminate")

            def kill(self):
                events.append("kill")
                self.alive = False

            def wait(self, timeout=None):
                events.append(f"wait:{timeout}")
                self.wait_calls += 1
                if self.wait_calls == 1:
                    raise sp.TimeoutExpired("llama-server", timeout or 0)
                return -9

        ns["_cleanup_stale_servers"] = lambda: None
        ns["_pick_port"] = lambda port: port
        ns["start_server"] = lambda cmd: LiveProc()
        ns["server_started"] = lambda proc, failed: events.append(f"server_started:{failed}")
        ns["_wait_health"] = lambda port, server=None, timeout=120, **kw: False
        ns["_start_cloudflared"] = lambda port: (_ for _ in ()).throw(AssertionError("tunnel must not open"))

        cfg = {
            "port": 18080, "ngl": 999, "ctx_size": 4096, "batch_size": 512,
            "ubatch_size": 256, "ctk": "q8_0", "ctv": "q8_0", "timeout": 10,
        }
        with pytest.raises(SystemExit) as exc:
            ns["serve"]("colab", "/usr/local/bin/llama-server", "/tmp/m.gguf", cfg, "secret")  # type: ignore[operator]
        assert exc.value.code == 1
        assert events == ["server_started:True", "terminate", "wait:5", "kill", "wait:5"]

    def test_remote_serve_switches_port_when_8080_is_occupied_and_propagates_crash_rc(self):
        import socket

        ns = _load_remote_ns()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            busy_port = occupied.getsockname()[1]

            picked = ns["_pick_port"](busy_port)  # type: ignore[operator]
            assert picked != busy_port and picked > 0

            started_cmds: list[list[str]] = []

            class DeadProc:
                returncode = 1

                def poll(self):
                    return 1

                def terminate(self):
                    pass

            ns["_cleanup_stale_servers"] = lambda: None
            ns["start_server"] = lambda cmd: (started_cmds.append(cmd), DeadProc())[1]
            ns["server_started"] = lambda proc, failed: None
            ns["_wait_health"] = lambda port, server=None, timeout=120, **kw: False

            cfg = {
                "port": busy_port, "ngl": 999, "ctx_size": 4096, "batch_size": 512,
                "ubatch_size": 256, "ctk": "q8_0", "ctv": "q8_0", "timeout": 10,
            }
            with pytest.raises(SystemExit) as exc:
                ns["serve"]("colab", "/usr/local/bin/llama-server", "/tmp/m.gguf", cfg, "secret")  # type: ignore[operator]
            assert exc.value.code == 1
            assert str(picked) in started_cmds[0]
            assert str(busy_port) not in started_cmds[0]

    def test_remote_flag_filter_drops_unsupported_newer_flags_from_older_binary(self, tmp_path):
        ns = _load_remote_ns()
        fake_bin = tmp_path / "llama-server"
        fake_bin.write_text("#!/bin/sh\necho '--ctx-size N --flash-attn'\n")
        fake_bin.chmod(0o755)

        cfg = {
            "port": 18080, "ngl": 999, "ctx_size": 8192, "batch_size": 512,
            "ubatch_size": 256, "ctk": "turbo4", "ctv": "turbo4",
            "spec_type": "ngram-mod", "timeout": 10,
        }
        cmd = ns["_build_llama_cmd"](str(fake_bin), "/tmp/m.gguf", cfg, "k")  # type: ignore[operator]
        assert "--spec-type" not in cmd
        assert "ngram-mod" not in cmd
        assert "--ctx-size" in cmd

    def test_redact_cmd_redacts_all_api_key_forms(self):
        ns = _load_remote_ns()
        redact = ns["_redact_cmd"]
        cmd = [
            "llama-server",
            "--api-key", "first",
            "--port", "8080",
            "--api-key=second",
            "--api-key", "third",
            "--api-key=fourth",
            "--api-key",
        ]
        assert redact(cmd) == [  # type: ignore[operator]
            "llama-server",
            "--api-key", "<redacted>",
            "--port", "8080",
            "--api-key=<redacted>",
            "--api-key", "<redacted>",
            "--api-key=<redacted>",
            "--api-key",
        ]

    def test_ensure_cloudflared_verifies_sha256_digest(self, monkeypatch, tmp_path):
        import hashlib
        import io
        import json as _json
        import os

        ns = _load_remote_ns()
        payload = b"#!/bin/sh\necho ok\n"
        good_sha = hashlib.sha256(payload).hexdigest()
        dest_dir = tmp_path / "bin"
        dest_dir.mkdir()
        dest = dest_dir / "cloudflared"

        ns["shutil"].which = lambda name: None
        monkeypatch.setattr(os.path, "dirname", lambda p: str(dest_dir))
        monkeypatch.setattr(os.path, "isfile", lambda p: str(p) == str(dest) and dest.exists())

        def make_opener(digest_value, body=payload):
            def opener(req, timeout=0):
                url = req.full_url if hasattr(req, "full_url") else req
                if "api.github.com" in url:
                    meta = {
                        "assets": [
                            {
                                "name": "cloudflared-linux-amd64",
                                "browser_download_url": "https://github.com/cloudflare/cloudflared/releases/download/2026.1/cloudflared-linux-amd64",
                                "digest": digest_value,
                            },
                            {
                                "name": "cloudflared-linux-arm64",
                                "browser_download_url": "https://github.com/cloudflare/cloudflared/releases/download/2026.1/cloudflared-linux-arm64",
                                "digest": digest_value,
                            },
                        ]
                    }
                    raw = _json.dumps(meta).encode()
                else:
                    raw = body
                buf = io.BytesIO(raw)
                buf.__enter__ = lambda self: self  # type: ignore[method-assign]
                buf.__exit__ = lambda self, *a: False  # type: ignore[method-assign]
                return buf
            return opener

        orig_replace = os.replace
        monkeypatch.setattr(os, "replace", lambda src, dst: orig_replace(src, str(dest)))

        # Missing/bad digest: rejected and nothing written
        ns["urllib"].request.urlopen = make_opener("")
        assert ns["_ensure_cloudflared"]() is None  # type: ignore[operator]
        assert not dest.exists()

        # Mismatched sha256: rejected and temp file cleaned up
        ns["urllib"].request.urlopen = make_opener("sha256:" + "0" * 64)
        assert ns["_ensure_cloudflared"]() is None  # type: ignore[operator]
        assert not dest.exists()
        assert list(dest_dir.iterdir()) == []

        # Valid sha256: installed and executable
        ns["urllib"].request.urlopen = make_opener("sha256:" + good_sha)
        assert ns["_ensure_cloudflared"]() is not None  # type: ignore[operator]
        assert dest.read_bytes() == payload and os.access(dest, os.X_OK)

    def test_colab_run_restores_signals_and_cleans_session_on_create_exception(self, monkeypatch):
        import signal

        p = ColabProvider()
        monkeypatch.setattr(p, "ensure_auth", lambda: True)
        monkeypatch.setattr(p, "_stop_all_sessions", lambda: None)
        removed: list[str] = []
        monkeypatch.setattr("src.local_sessions.save_local_session", lambda sid, rec: None)
        monkeypatch.setattr("src.local_sessions.remove_local_session", lambda sid: removed.append(sid))
        monkeypatch.setattr(p, "_create_session", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

        before_term = signal.getsignal(signal.SIGTERM)
        before_int = signal.getsignal(signal.SIGINT)
        cfg = cli.SessionConfig(
            sid="s-exc", model_id="org/m", hf_token="", api_key="",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        with pytest.raises(RuntimeError, match="boom"):
            p.run(cfg)
        assert removed == ["s-exc"]
        assert signal.getsignal(signal.SIGTERM) == before_term
        assert signal.getsignal(signal.SIGINT) == before_int


class TestProviderCliCommands:
    def test_providers_command_renders_comparison(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)
        monkeypatch.setattr(sys, "argv", ["modserve", "providers"])
        cli.main()
        out = capsys.readouterr().out
        assert "Modal" in out
        assert "Google Colab" in out
        assert "Default provider: (none)" in out

    def test_use_command_persists_provider(self, monkeypatch, tmp_path, capsys):
        cfg_path = tmp_path / "config.json"
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg_path))
        monkeypatch.setattr(sys, "argv", ["modserve", "use", "colab"])
        cli.main()
        assert json.loads(cfg_path.read_text(encoding="utf-8"))["provider"] == "colab"
        assert "Default provider set to 'colab'" in capsys.readouterr().out

    def test_deploy_colab_exits_nonzero(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
        monkeypatch.setattr(
            sys,
            "argv",
            ["modserve", "deploy", "--provider", "colab", "--gguf-model", "org/model"],
        )
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1


@pytest.mark.parametrize(("mod", "key_env"), [(runpod, "RUNPOD_API_KEY"), (vast, "VAST_API_KEY")])
def test_external_provider_build_serve_cmd_uses_hf_file_for_gguf_filename(monkeypatch, mod, key_env):
    monkeypatch.setenv(key_env, "provider-key")
    from src.engines import LlamaCppEngine

    seen = {}

    def capture(self, model, api_key="", **kwargs):
        seen["model"], seen["api_key"], seen["kwargs"] = model, api_key, kwargs
        return ["/app/llama-server"]

    monkeypatch.setattr(LlamaCppEngine, "serve_cmd", capture)
    mod.build_serve_cmd(_config())
    assert seen["model"] == "org/model"
    assert seen["api_key"] == ""
    assert "--hf-file" in seen["kwargs"]["extra_args"]
    assert "model-Q4_K_M.gguf" in seen["kwargs"]["extra_args"]


@pytest.mark.parametrize(("mod", "key_env"), [(runpod, "RUNPOD_API_KEY"), (vast, "VAST_API_KEY")])
def test_external_provider_custom_engine_gets_api_key_and_refuses_without_auth(monkeypatch, mod, key_env):
    monkeypatch.setenv(key_env, "provider-key")
    monkeypatch.setenv("MODSERVE_ENGINE", "custom")
    monkeypatch.setenv(
        "MODSERVE_ENGINE_CMD",
        "/usr/bin/server --model {model} --port {port} --api-key {api_key}",
    )
    cmd = mod.build_serve_cmd(_config(api_key="endpoint-secret"))
    assert cmd == ["/usr/bin/server", "--model", "org/model", "--port", "8080", "--api-key", "endpoint-secret"]
    with pytest.raises(ValueError, match="API key"):
        mod.build_serve_cmd(_config(api_key=""))
    monkeypatch.setenv("MODSERVE_ENGINE_CMD", "/usr/bin/server --model {model} --port {port}")
    with pytest.raises(ValueError, match="api_key"):
        mod.build_serve_cmd(_config(api_key="endpoint-secret"))


@pytest.mark.parametrize(
    ("provider_cls", "mod", "key_env"),
    [(RunPodProvider, runpod, "RUNPOD_API_KEY"), (VastProvider, vast, "VAST_API_KEY")],
)
def test_external_provider_run_refuses_custom_engine_without_api_key_placeholder(
    monkeypatch, capsys, provider_cls, mod, key_env,
):
    monkeypatch.setenv(key_env, "provider-key")
    monkeypatch.setenv("MODSERVE_ENGINE", "custom")
    monkeypatch.setenv("MODSERVE_ENGINE_CMD", "/usr/bin/server --model {model} --port {port}")

    def fail(*args, **kwargs):
        raise AssertionError("must not call the provider API")

    for name in ("fetch_catalog", "search_offers"):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, fail)
    code = provider_cls().run(_config(api_key="endpoint-secret"))
    assert code == 1
    out = capsys.readouterr().out
    assert "Could not build the server command" in out and "api_key" in out


def test_remote_providers_never_download_the_drafter_locally(monkeypatch):
    from src import engines
    from src.providers import external_engine_serve_cmd

    monkeypatch.setattr(engines, "_local_draft_path", lambda spec: pytest.fail("downloaded locally"))
    cmd = external_engine_serve_cmd(
        engines.LlamaCppEngine(), "o/m", "key", provider_display="RunPod", dflash_model="o/d:Draft-Q8_0.gguf",
    )
    assert cmd[cmd.index("-hfd") + 1] == "o/d:Q8_0" and "-md" not in cmd


def test_context_suffixes_are_binary_and_positive():
    from src.providers import parse_ctx_size

    assert parse_ctx_size("128k") == 131072 and parse_ctx_size("1m") == 1048576
    for bad in ("0", "-4k"):
        with pytest.raises(ValueError):
            parse_ctx_size(bad)


def test_auto_gpu_prefers_headroom_over_a_tight_fit(monkeypatch):
    from src import cli

    tiers = {"small": {"vram": 24, "rank": 1}, "big": {"vram": 48, "rank": 2}}
    monkeypatch.setattr(cli, "gpu_tiers_auto", lambda t: list(t.items()))
    monkeypatch.setattr(cli, "_fit_with_cache", lambda *a, **k: ("q8_0", 20.0))  # 98% of 24 GB usable
    assert cli.resolve_gpu_tier("", None, False, 18.0, tiers=tiers)[0] == "big"
    assert cli.resolve_gpu_tier("", None, False, 18.0, tiers={"small": tiers["small"]})[0] == "small"


@pytest.mark.parametrize("name", ["runpod", "vast"])
def test_health_check_sends_its_own_user_agent(monkeypatch, name):
    """Cloudflare in front of RunPod's proxy answers 403 (error 1010) to urllib's default User-Agent."""
    import importlib
    import urllib.request

    module = importlib.import_module(f"src.providers.{name}")
    seen = []

    def fake(request, timeout=0):
        seen.append(request.get_header("User-agent"))
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert module._health_ok("https://x.example/health", "k") is False
    assert seen == ["modserve"]

