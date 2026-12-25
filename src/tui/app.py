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
from textual.widgets import Footer, Header, Input, Log, OptionList, Static
from textual.widgets.option_list import Option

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
    remove_preset,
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


_LOAD_MORE_ID = "__load_more__"


class ModserveApp(App[None]):
    """Fast, keyboard-first launcher TUI for modserve."""

    TITLE = "modserve ui"
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("j", "move_down", "Down", show=False),
        Binding("k", "move_up", "Up", show=False),
        Binding("enter", "launch_preset", "Launch"),
        Binding("f", "favorite_selected", "Favorite"),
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
        self._trending: list[dict[str, Any]] = []
        self._trending_limit = 5
        self._search_query = ""
        self._visible_models: list[dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Vertical(
            Static("", id="badges"),
            Static("[bold]FAVORITES & TRENDING (<=60B)[/] [dim](j/k move, Enter launch, f favorite)[/]", id="models-header"),
            OptionList(id="model-list"),
            Static("", id="providers"),
            Static("", id="footer-info"),
            Input(
                placeholder="/search <q>  /run  /provider colab  /trending  /settings  /ps  /usage  /quit",
                suggester=SuggestFromList(
                    [
                        "/search ",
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
        self.query_one("#model-list", OptionList).focus()
        if not any(s.ready for s in get_all_provider_statuses()):
            self.push_screen(SettingsScreen(self.active_provider))
        self.action_load_trending(silent=True)

    def on_screen_resume(self) -> None:
        self._render_view()
        self.query_one("#model-list", OptionList).focus()

    def _render_view(self) -> None:
        statuses = get_all_provider_statuses()
        badge_line = "  ".join(s.badge.replace("[", r"\[") for s in statuses)
        self.query_one("#badges", Static).update(
            f"{badge_line}    active: [bold]{self.active_provider}[/]"
        )

        favorites = get_presets()
        fav_ids = {str(p.get("model_id", "")) for p in favorites}
        self._visible_models = []
        option_list = self.query_one("#model-list", OptionList)
        prev_idx = option_list.highlighted or 0
        option_list.clear_options()

        for p in favorites:
            gpu = str(p.get("gpu", "T4"))
            timeout = str(p.get("timeout", "4h"))
            cache = str(p.get("cache", "turbo4"))
            cost = estimate_preset_cost(self.active_provider, gpu, timeout)
            self._visible_models.append(p)
            option_list.add_option(
                Option(f"★ {p['model_id']} | {gpu} | {timeout} | {cache} | {cost}")
            )

        for p in self._trending:
            mid = str(p.get("model_id", ""))
            if mid in fav_ids:
                continue
            gpu = str(p.get("gpu", "T4"))
            timeout = str(p.get("timeout", "4h"))
            cache = str(p.get("cache", "turbo4"))
            cost = estimate_preset_cost(self.active_provider, gpu, timeout)
            self._visible_models.append(p)
            option_list.add_option(
                Option(f"  {mid} | {gpu} | {timeout} | {cache} | {cost}")
            )

        option_list.add_option(Option("  Load more...", id=_LOAD_MORE_ID))
        if self._visible_models:
            option_list.highlighted = min(prev_idx, len(self._visible_models) - 1)

        header = "[bold]FAVORITES & TRENDING (<=60B)[/]"
        if self._search_query:
            header += f"  [dim]search: {self._search_query!r}[/]"
        self.query_one("#models-header", Static).update(
            f"{header} [dim](j/k move, Enter launch, f favorite)[/]"
        )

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

    def _selected_preset(self) -> dict[str, Any]:
        option_list = self.query_one("#model-list", OptionList)
        idx = option_list.highlighted
        if idx is not None and 0 <= idx < len(self._visible_models):
            return self._visible_models[idx]
        return get_presets()[0]

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_id == _LOAD_MORE_ID:
            self._trending_limit += 5
            self.action_load_trending()
            return
        self.action_launch_preset()

    def action_move_down(self) -> None:
        ol = self.query_one("#model-list", OptionList)
        ol.action_cursor_down()

    def action_move_up(self) -> None:
        ol = self.query_one("#model-list", OptionList)
        ol.action_cursor_up()

    def action_favorite_selected(self) -> None:
        preset = self._selected_preset()
        mid = str(preset.get("model_id", ""))
        existing = {str(p.get("model_id", "")) for p in get_presets()}
        if mid in existing:
            remove_preset(mid)
            self._render_view()
            self.notify(f"Removed from favorites: {mid}")
            return
        save_preset(preset)
        self._render_view()
        self.notify(f"Added to favorites: {mid}")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "cmd-input":
            return
        cmd, arg = parse_slash_command(event.value)
        event.input.value = ""
        self.query_one("#model-list", OptionList).focus()
        if cmd in ("quit", "exit", "q"):
            self.exit()
        elif cmd in ("settings", "config", "s"):
            self.action_open_settings()
        elif cmd in ("run", "launch"):
            self.action_launch_preset()
        elif cmd in ("model", "picker", "m"):
            self.action_open_picker()
        elif cmd == "search":
            self._search_query = arg
            self._trending_limit = 5
            self.action_load_trending()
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
            self._search_query = ""
            self.action_load_trending()
        elif cmd:
            self.notify(f"Unknown command: /{cmd}", severity="warning")

    def action_focus_command(self) -> None:
        self.query_one("#cmd-input", Input).focus()

    def action_launch_preset(self) -> None:
        option_list = self.query_one("#model-list", OptionList)
        idx = option_list.highlighted
        if idx is not None and idx == len(self._visible_models):
            self._trending_limit += 5
            self.action_load_trending()
            return
        self.push_screen(SessionScreen(self.active_provider, self._selected_preset()))

    def action_open_picker(self) -> None:
        self.push_screen(PickerScreen(self.active_provider, self._selected_preset()))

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

    def action_load_trending(self, silent: bool = False) -> None:
        if not silent:
            label = f"searching '{self._search_query}'" if self._search_query else "trending"
            self.notify(f"Fetching HF GGUF {label} (<=60B)...")
        limit = self._trending_limit
        query = self._search_query

        def _worker() -> None:
            presets = fetch_trending_gguf_presets(
                max_params_b=60.0,
                limit=limit,
                search=query,
            )
            if not presets:
                if not silent:
                    self.call_from_thread(
                        self.notify,
                        "No GGUF models found (offline or no match).",
                        severity="warning",
                    )
                return
            self._trending = presets
            self.call_from_thread(self._render_view)
            if not silent:
                self.call_from_thread(self.notify, f"Loaded {len(presets)} model(s) (<=60B).")

        threading.Thread(target=_worker, daemon=True).start()

    def action_connect_missing(self) -> None:
        for s in get_all_provider_statuses():
            if not s.ready:
                hint = s.install_hint if not s.cli_found else f"modserve auth --provider {s.name}"
                self.notify(f"{s.name}: {hint}", title="Connect provider")
                return
        self.notify("All providers are ready.", title="Providers")
