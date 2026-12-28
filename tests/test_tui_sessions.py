"""Sessions screen: launching again after Esc keeps the earlier runs (it used to reuse a destroyed screen)."""
import asyncio
import sys

import pytest

from src.tui import app as tui


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    """Both variables: the settings file follows MODSERVE_CONFIG_PATH, not the directory."""
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))


def test_two_runs_of_the_same_model_survive_esc_and_relaunch(monkeypatch, tmp_path):
    fake_run = [sys.executable, "-c", "import time; print('starting', flush=True); time.sleep(30)"]
    monkeypatch.setattr(tui, "build_run_argv", lambda *a, **kw: list(fake_run))
    preset = {"model_id": "org/m", "gpu": "T4", "timeout": "1h"}

    async def scenario():
        app = tui.ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            async def launch():
                app._launch_in_tab("modal", dict(preset))
                await pilot.pause(0.5)
                return app._sessions_screen

            screen = await launch()
            await pilot.press("escape")
            screen = await launch()
            assert app.screen is screen
            assert len(screen._panes) == len(screen.query("TabPane")) == 2
            assert all(p._proc is not None and p._proc.poll() is None for p in screen._panes.values())

            await pilot.press("x")
            await pilot.press("x")  # the last tab closes the screen
            await pilot.pause(0.5)
            assert app.screen is not screen
            screen = await launch()
            assert app.screen is screen and len(screen.query("TabPane")) == 1
            screen.stop_all()

    asyncio.run(scenario())


def test_confirm_screen_can_switch_the_docker_image(monkeypatch, tmp_path):
    from src.providers import TURBO_CUDA_IMAGE, UPSTREAM_CUDA_IMAGE
    from src.tui.state import build_run_argv

    monkeypatch.setattr(tui.ConfirmScreen, "_start_arch_check", lambda self: None)
    preset = {"model_id": "org/m", "gpu": "L4", "timeout": "1h", "params_b": 4.0}

    async def scenario():
        app = tui.ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            app.push_screen(tui.ConfirmScreen("modal", preset, check_arch=False))
            await pilot.pause(0.3)
            seen = []
            for _ in range(3):
                await pilot.press("i")
                seen.append(preset.get("image"))
            assert UPSTREAM_CUDA_IMAGE in seen and TURBO_CUDA_IMAGE in seen
            return preset["image"]

    chosen = asyncio.run(scenario())
    argv = build_run_argv("modal", "org/m", image=chosen)
    assert argv[argv.index("--image") + 1] == chosen
    assert "--image" not in build_run_argv("colab", "org/m", image=chosen)


def test_confirm_screen_changes_the_timeout(monkeypatch, tmp_path):
    preset = {"model_id": "org/m", "gpu": "L4", "timeout": "4h", "params_b": 4.0}

    async def scenario():
        app = tui.ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            app.push_screen(tui.ConfirmScreen("modal", preset, check_arch=False))
            await pilot.pause(0.3)
            await pilot.press("shift+tab", "shift+tab", "shift+tab", "shift+tab", "right")
            assert preset["timeout"] == "8h"
            await pilot.press("left", "left")
            assert preset["timeout"] == "2h"

    asyncio.run(scenario())


def test_session_tab_alerts_once_near_the_end_and_extends(monkeypatch, tmp_path):
    monkeypatch.setattr(tui, "build_run_argv", lambda *a, **kw: [sys.executable, "-c", "import time; time.sleep(30)"])
    alerts, extended = [], []
    monkeypatch.setattr(tui, "play_alert", lambda: alerts.append(1) or True)
    monkeypatch.setattr(tui, "session_deadline", lambda sid: 0.0)
    monkeypatch.setattr(tui, "extend_session_safe", lambda sid, secs: extended.append(secs) or True)

    async def scenario():
        app = tui.ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            app._launch_in_tab("modal", {"model_id": "org/m", "gpu": "T4", "timeout": "4m"})
            await pilot.pause(0.3)
            pane = next(iter(app._sessions_screen._panes.values()))
            pane._mark_ready()
            await pilot.pause(2.3)
            assert alerts == [1]
            before = pane._deadline
            await pilot.press("e")
            await pilot.pause(0.5)
            assert extended == [1800] and pane._deadline == before + 1800
            app._sessions_screen.stop_all()

    asyncio.run(scenario())


def test_list_auto_stop_control_sets_how_long_the_server_lives(monkeypatch, tmp_path):
    async def scenario():
        app = tui.ModserveApp()
        async with app.run_test(size=(160, 45)) as pilot:
            app.active_provider = "modal"
            await pilot.press(*["shift+tab"] * 5, "right")
            assert app._auto_stop == "8h"
            assert app._with_kv({"model_id": "org/m", "timeout": "4h"})["timeout"] == "8h"
            app._auto_stop = "24h"
            assert app._with_kv({"model_id": "org/m", "timeout": "4h"})["timeout"] == "24h"
            app.active_provider = "kaggle"
            assert app._with_kv({"model_id": "org/m", "timeout": "4h"})["timeout"] == "12h"

    asyncio.run(scenario())


def test_stop_all_joins_reap_threads_and_kaggle_cancel_warns_on_failure(monkeypatch, tmp_path):
    import subprocess
    import threading
    import time

    screen = tui.SessionsScreen()
    finished = threading.Event()

    def _slow():
        time.sleep(0.15)
        finished.set()

    t = threading.Thread(target=_slow, daemon=True)
    t.start()
    screen._track_reap(t)
    screen.stop_all(wait_timeout=2.0)
    assert finished.is_set()
    assert screen._reap_threads == []

    # Finished Kaggle tab runs cancel in a daemon thread and notifies on non-zero returncode.
    pane = tui.SessionPane("kaggle", {"model_id": "org/m"}, "run-99")

    class _FakeProc:
        def poll(self):
            return 0

    pane._proc = _FakeProc()  # type: ignore[assignment]
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(pane, "_ui", lambda fn, *a, **kw: notes.append((str(a[0]), kw.get("severity", ""))))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 2, stdout="", stderr="boom: auth failed\n"),
    )
    cancel_thread = pane.stop()
    assert cancel_thread is not None
    cancel_thread.join(timeout=2.0)
    assert notes and "boom: auth failed" in notes[0][0] and notes[0][1] == "warning"


def test_login_screen_back_reaps_terminated_process(monkeypatch):
    import time

    screen = tui.LoginScreen("modal")
    events: list[str] = []

    class _DummyApp:
        def pop_screen(self):
            events.append("pop")

    class _DummyProc:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            events.append(f"wait:{timeout}")
            return 0

        def kill(self):
            events.append("kill")

    screen._proc = _DummyProc()  # type: ignore[assignment]
    monkeypatch.setattr(type(screen), "app", property(lambda self: _DummyApp()))
    screen.action_back()
    for _ in range(20):
        if any(e.startswith("wait:") for e in events):
            break
        time.sleep(0.02)
    assert "terminate" in events and "pop" in events and "wait:2" in events


def test_add_run_does_not_call_load_local_sessions_or_ps(monkeypatch, tmp_path):
    import src.local_sessions as ls

    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    ls._path().write_text('{"ui-run-1": {"pid": 999999, "pid_started": "Mon Jan 1 00:00:00 2026"}}', encoding="utf-8")
    monkeypatch.setattr(tui, "build_run_argv", lambda *a, **kw: [sys.executable, "-c", "import time; time.sleep(30)"])
    monkeypatch.setattr(ls, "load_local_sessions", lambda: (_ for _ in ()).throw(AssertionError("add_run must not call load_local_sessions")))
    monkeypatch.setattr(ls, "_pid_started", lambda pid: (_ for _ in ()).throw(AssertionError("add_run must not call ps")))

    async def scenario():
        app = tui.ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            screen = tui.SessionsScreen()
            app.install_screen(screen, "sessions")
            app.push_screen(screen)
            await pilot.pause(0.1)
            tab_id = screen.add_run("modal", {"model_id": "org/m", "gpu": "T4", "timeout": "1h"})
            assert tab_id == "run-2"
            await pilot.pause(0.2)
            screen.stop_all()

    asyncio.run(scenario())
