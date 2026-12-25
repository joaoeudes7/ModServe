from __future__ import annotations

import re
import subprocess
import sys
import threading
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.suggester import SuggestFromList
from textual.widgets import Footer, Header, Input, Log, Static

from src.providers import PROVIDERS

from .state import (
    build_run_argv,
    estimate_preset_cost,
    fetch_trending_gguf_presets,
    get_active_provider_name,
    get_all_provider_statuses,
    get_config_path,
    get_hf_token,
    get_presets,
    get_provider_status,
    load_provider_config,
    parse_slash_command,
    redact_argv,
    save_global_settings,
    save_preset,
    save_provider_config,
)

_URL_RE = re.compile(
    r"https://(?:[A-Za-z0-9-]+--llm-[A-Za-z0-9_-]+(?:-dev)?\.(?:[A-Za-z-]+\.)?modal\.(?:direct|run)|[A-Za-z0-9-]+\.trycloudflare\.com)"
)


class SettingsScreen(Screen[None]):
    """Global & per-provider settings (HF token, API keys, defaults)."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("ctrl+s", "save", "Save"),
    ]

    def __init__(self, active_provider: str) -> None:
        super().__init__()
        self.active_provider = active_provider

    def compose(self) -> ComposeResult:
        modal_cfg = load_provider_config("modal")
        colab_cfg = load_provider_config("colab")
        yield Header(show_clock=False)
        yield Vertical(
            Static("[bold]SETTINGS & PROVIDERS[/]   [dim]Ctrl+S save  |  Esc back[/]"),
            Static(f"\n[bold]GLOBAL[/] ({get_config_path()})"),
            Input(value=self.active_provider, placeholder="modal | colab", id="default-provider"),
            Input(value=get_hf_token(), placeholder="HF token (hf_...)", password=True, id="hf-token"),
            Static(f"\n[bold]MODAL[/] ({get_provider_status('modal').badge})"),
            Input(value=str(modal_cfg.get("api_key", "")), placeholder="Modal server API key", password=True, id="modal-key"),
            Horizontal(
                Input(value=str(modal_cfg.get("default_gpu", "T4")), placeholder="GPU", id="modal-gpu"),
                Input(value=str(modal_cfg.get("default_timeout", "4h")), placeholder="Timeout", id="modal-timeout"),
            ),
            Static(f"\n[bold]COLAB[/] ({get_provider_status('colab').badge})"),
            Input(value=str(colab_cfg.get("api_key", "")), placeholder="Colab server API key", password=True, id="colab-key"),
            Horizontal(
                Input(value=str(colab_cfg.get("default_gpu", "T4")), placeholder="GPU", id="colab-gpu"),
                Input(value=str(colab_cfg.get("default_timeout", "4h")), placeholder="Timeout", id="colab-timeout"),
            ),
        )
        yield Footer()

    def action_save(self) -> None:
        default_provider = self.query_one("#default-provider", Input).value.strip().lower()
        hf_token = self.query_one("#hf-token", Input).value.strip()
        if default_provider and default_provider not in PROVIDERS:
            self.notify(f"Unknown provider: {default_provider}", severity="error")
            return
        save_global_settings(default_provider or self.active_provider, hf_token)
        modal_cfg = load_provider_config("modal")
        modal_cfg.update({
            "api_key": self.query_one("#modal-key", Input).value.strip(),
            "default_gpu": self.query_one("#modal-gpu", Input).value.strip() or "T4",
            "default_timeout": self.query_one("#modal-timeout", Input).value.strip() or "4h",
        })
        save_provider_config("modal", modal_cfg)
        colab_cfg = load_provider_config("colab")
        colab_cfg.update({
            "api_key": self.query_one("#colab-key", Input).value.strip(),
            "default_gpu": self.query_one("#colab-gpu", Input).value.strip() or "T4",
            "default_timeout": self.query_one("#colab-timeout", Input).value.strip() or "4h",
        })
        save_provider_config("colab", colab_cfg)
        self.app.active_provider = default_provider or self.active_provider  # type: ignore[attr-defined]
        self.notify("Settings saved.")
        self.app.pop_screen()


class PickerScreen(Screen[None]):
    """Model / GPU / timeout picker with live cost estimate."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("ctrl+p", "save_preset", "Save Preset"),
    ]

    def __init__(self, provider_name: str, preset: dict[str, Any]) -> None:
        super().__init__()
        self.provider_name = provider_name
        self.preset = preset

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Vertical(
            Static(f"[bold]RUN / MODEL PICKER[/]   provider: [bold]{self.provider_name}[/]"),
            Input(value=str(self.preset.get("model_id", "")), placeholder="HF model repo", id="model-id"),
            Input(value=str(self.preset.get("gguf_filename", "")), placeholder="GGUF filename (optional)", id="gguf-file"),
            Horizontal(
                Input(value=str(self.preset.get("gpu", "T4")), placeholder="GPU tier", id="gpu"),
                Input(value=str(self.preset.get("timeout", "4h")), placeholder="Timeout", id="timeout"),
                Input(value=str(self.preset.get("cache", "turbo4")), placeholder="KV cache", id="cache"),
            ),
            Static("", id="estimate"),
            Static("[dim]Enter launch  |  Ctrl+P save preset  |  Esc back[/]"),
        )
        yield Footer()

    def on_mount(self) -> None:
        self._update_estimate()

    def on_input_changed(self, event: Input.Changed) -> None:
        del event
        self._update_estimate()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        del event
        self._launch()

    def _current(self) -> dict[str, str]:
        return {
            "model_id": self.query_one("#model-id", Input).value.strip(),
            "gguf_filename": self.query_one("#gguf-file", Input).value.strip(),
            "gpu": self.query_one("#gpu", Input).value.strip() or "T4",
            "timeout": self.query_one("#timeout", Input).value.strip() or "4h",
            "cache": self.query_one("#cache", Input).value.strip() or "turbo4",
        }

    def _update_estimate(self) -> None:
        cur = self._current()
        cost = estimate_preset_cost(self.provider_name, cur["gpu"], cur["timeout"])
        info = PROVIDERS[self.provider_name].info
        self.query_one("#estimate", Static).update(
            f"\n  Estimate: {cost}  |  deploy: {'yes' if info.supports_deploy else 'no'}  |  extend: {'yes' if info.supports_extend else 'no'}\n"
        )

    def action_save_preset(self) -> None:
        cur = self._current()
        if not cur["model_id"]:
            self.notify("Model repo is required.", severity="error")
            return
        save_preset(cur)
        self.notify(f"Saved preset: {cur['model_id']}")

    def _launch(self) -> None:
        cur = self._current()
        if not cur["model_id"]:
            self.notify("Model repo is required.", severity="error")
            return
        self.app.push_screen(SessionScreen(self.provider_name, cur))


class CommandOutputScreen(Screen[None]):
    """Read-only output screen for quick slash commands (/ps, /usage)."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, title: str, argv: list[str]) -> None:
        super().__init__()
        self._title = title
        self._argv = argv

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Vertical(
            Static(f"[bold]{self._title}[/]   [dim]Esc back[/]"),
            Log(id="cmd-log", highlight=False),
        )
        yield Footer()

    def on_mount(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            result = subprocess.run(
                self._argv,
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = (result.stdout or "") + (result.stderr or "")
            if not output.strip():
                output = f"(no output, exit code {result.returncode})"
            self.app.call_from_thread(self._write, output)
        except Exception as exc:
            self.app.call_from_thread(self._write, f"[error: {exc}]")

    def _write(self, text: str) -> None:
        log = self.query_one("#cmd-log", Log)
        for line in text.splitlines():
            log.write_line(line)


class SessionScreen(Screen[None]):
    """Live session output viewer streaming the CLI subprocess."""

    BINDINGS = [
        Binding("escape", "stop_and_back", "Stop & Back"),
        Binding("x", "stop_session", "Stop"),
    ]

    def __init__(self, provider_name: str, preset: dict[str, Any]) -> None:
        super().__init__()
        self.provider_name = provider_name
        self.preset = preset
        self._proc: subprocess.Popen[str] | None = None
        self._url: str = ""

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Vertical(
            Static(
                f"[bold]SESSION[/]  provider: {self.provider_name}  model: {self.preset.get('model_id')}  gpu: {self.preset.get('gpu', 'T4')}",
                id="session-head",
            ),
            Static("  Status: starting...", id="session-url"),
            Log(id="session-log", highlight=False),
        )
        yield Footer()

    def on_mount(self) -> None:
        prov_cfg = load_provider_config(self.provider_name)
        argv = build_run_argv(
            self.provider_name,
            str(self.preset.get("model_id", "")),
            gpu=str(self.preset.get("gpu", "T4")),
            timeout=str(self.preset.get("timeout", "4h")),
            cache=str(self.preset.get("cache", "turbo4")),
            gguf_filename=str(self.preset.get("gguf_filename", "")),
            api_key=str(prov_cfg.get("api_key", "")),
            hf_token=get_hf_token(),
        )
        if argv[0] == "modserve":
            argv = [sys.executable, "-m", "src.cli", *argv[1:]]
        log = self.query_one("#session-log", Log)
        log.write_line(f"$ {' '.join(redact_argv(argv))}")
        threading.Thread(target=self._run_proc, args=(argv,), daemon=True).start()

    def _run_proc(self, argv: list[str]) -> None:
        try:
            self._proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                self.app.call_from_thread(self._append_line, line.rstrip("\n"))
            rc = self._proc.wait()
            self.app.call_from_thread(self._append_line, f"[exit code {rc}]")
        except Exception as exc:
            self.app.call_from_thread(self._append_line, f"[error: {exc}]")

    def _append_line(self, line: str) -> None:
        self.query_one("#session-log", Log).write_line(line)
        match = _URL_RE.search(line)
        if match and not self._url:
            self._url = match.group(0)
            self.query_one("#session-url", Static).update(
                f"  URL: [bold green]{self._url}[/]  (API: {self._url}/v1/chat/completions)"
            )

    def action_stop_session(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self.notify("Stopping session...")

    def on_unmount(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def action_stop_and_back(self) -> None:
        self.action_stop_session()
        self.app.pop_screen()


class ModserveApp(App[None]):
    """Fast, keyboard-first launcher TUI for modserve."""

    TITLE = "modserve ui"
    AUTO_FOCUS = None
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("enter", "launch_preset", "Launch"),
        Binding("p", "toggle_provider", "Provider"),
        Binding("m", "open_picker", "Model"),
        Binding("s", "open_settings", "Settings"),
        Binding("c", "connect_missing", "Connect"),
        Binding("t", "load_trending", "Trending"),
        Binding("r", "refresh_status", "Re-check"),
        Binding("/", "focus_command", "Command"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.active_provider = get_active_provider_name()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Vertical(
            Static("", id="badges"),
            Static("", id="presets"),
            Static("", id="providers"),
            Static("", id="footer-info"),
            Input(
                placeholder="/run  /provider colab  /trending  /settings  /ps  /usage  /quit",
                suggester=SuggestFromList(
                    [
                        "/run",
                        "/provider modal",
                        "/provider colab",
                        "/trending",
                        "/settings",
                        "/model",
                        "/ps",
                        "/usage",
                        "/connect",
                        "/quit",
                    ],
                    case_sensitive=False,
                ),
                id="cmd-input",
            ),
        )
        yield Footer()

    def on_mount(self) -> None:
        self._render_view()
        self.set_focus(None)
        if not any(s.ready for s in get_all_provider_statuses()):
            self.push_screen(SettingsScreen(self.active_provider))

    def on_screen_resume(self) -> None:
        self._render_view()
        self.set_focus(None)

    def _render_view(self) -> None:
        statuses = get_all_provider_statuses()
        badge_line = "  ".join(s.badge.replace("[", r"\[") for s in statuses)
        self.query_one("#badges", Static).update(
            f"{badge_line}    active: [bold]{self.active_provider}[/]"
        )

        preset_lines = ["[bold]PRESETS[/] [dim](Enter to launch)[/]"]
        for idx, preset in enumerate(get_presets()):
            marker = ">" if idx == 0 else " "
            gpu = str(preset.get("gpu", "T4"))
            timeout = str(preset.get("timeout", "4h"))
            cache = str(preset.get("cache", "turbo4"))
            cost = estimate_preset_cost(self.active_provider, gpu, timeout)
            preset_lines.append(
                f"  {marker} {preset['model_id']} | {gpu} | {timeout} | {cache} | {cost}"
            )
        self.query_one("#presets", Static).update("\n".join(preset_lines))

        provider_lines = ["\n[bold]PROVIDERS[/]"]
        for s in statuses:
            state = r"[green]\[OK][/]" if s.ready else r"[yellow]\[SETUP][/]"
            extra = (
                f"config: {s.config_path}"
                if s.ready
                else rf"install: {s.install_hint} (press \[c] or \[r] Re-check)"
            )
            provider_lines.append(f"  {state} {s.name:6s}  {extra}")
        self.query_one("#providers", Static).update("\n".join(provider_lines))

        self.query_one("#footer-info", Static).update(
            f"\n  Config: {get_config_path()}\n"
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "cmd-input":
            return
        cmd, arg = parse_slash_command(event.value)
        event.input.value = ""
        if cmd in ("quit", "exit", "q"):
            self.exit()
        elif cmd in ("settings", "config", "s"):
            self.action_open_settings()
        elif cmd in ("run", "launch"):
            self.action_launch_preset()
        elif cmd in ("model", "picker", "m"):
            self.action_open_picker()
        elif cmd == "provider" and arg in PROVIDERS:
            self.active_provider = arg
            self._render_view()
            if not get_provider_status(arg).ready:
                self.action_connect_missing()
        elif cmd == "ps":
            self.push_screen(
                CommandOutputScreen(
                    f"SESSIONS ({self.active_provider})",
                    [sys.executable, "-m", "src.cli", "ps", "--provider", self.active_provider],
                )
            )
        elif cmd == "usage":
            self.push_screen(
                CommandOutputScreen(
                    f"USAGE ({self.active_provider})",
                    [sys.executable, "-m", "src.cli", "usage", "--provider", self.active_provider],
                )
            )
        elif cmd == "connect":
            self.action_connect_missing()
        elif cmd == "trending":
            self.action_load_trending()
        elif cmd:
            self.notify(f"Unknown command: /{cmd}", severity="warning")

    def action_focus_command(self) -> None:
        self.query_one("#cmd-input", Input).focus()

    def action_launch_preset(self) -> None:
        preset = get_presets()[0]
        self.push_screen(SessionScreen(self.active_provider, preset))

    def action_open_picker(self) -> None:
        self.push_screen(PickerScreen(self.active_provider, get_presets()[0]))

    def action_open_settings(self) -> None:
        self.push_screen(SettingsScreen(self.active_provider))

    def action_toggle_provider(self) -> None:
        names = [s.name for s in get_all_provider_statuses()]
        if not names:
            return
        idx = names.index(self.active_provider) if self.active_provider in names else 0
        next_name = names[(idx + 1) % len(names)]
        self.active_provider = next_name
        self._render_view()
        if not get_provider_status(next_name).ready:
            self.action_connect_missing()

    def action_refresh_status(self) -> None:
        self._render_view()

    def action_load_trending(self) -> None:
        self.notify("Fetching trending HF GGUF models (<=60B)...")

        def _worker() -> None:
            presets = fetch_trending_gguf_presets(max_params_b=60.0, limit=5)
            if not presets:
                self.call_from_thread(self.notify, "No trending GGUF models found (offline?).", severity="warning")
                return
            existing = {p.get("model_id") for p in get_presets()}
            added = 0
            for p in presets:
                if p["model_id"] not in existing:
                    save_preset(p)
                    existing.add(p["model_id"])
                    added += 1
            self.call_from_thread(self._render_view)
            self.call_from_thread(self.notify, f"Added {added} trending preset(s) (<=60B).")

        threading.Thread(target=_worker, daemon=True).start()

    def action_connect_missing(self) -> None:
        for s in get_all_provider_statuses():
            if not s.ready:
                hint = s.install_hint if not s.cli_found else f"modserve auth --provider {s.name}"
                self.notify(f"{s.name}: {hint}", title="Connect provider")
                return
        self.notify("All providers are ready.", title="Providers")
