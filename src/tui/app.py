from __future__ import annotations

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Footer, Header, Static

from .state import (
    estimate_preset_cost,
    get_active_provider_name,
    get_all_provider_statuses,
    get_config_path,
    get_presets,
)


class ModserveApp(App[None]):
    """Fast, keyboard-first launcher TUI for modserve."""

    TITLE = "modserve ui"
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("p", "toggle_provider", "Provider"),
        Binding("c", "connect_missing", "Connect"),
        Binding("r", "refresh_status", "Re-check"),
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
        )
        yield Footer()

    def on_mount(self) -> None:
        self._render_view()

    def _render_view(self) -> None:
        statuses = get_all_provider_statuses()
        badge_line = "  ".join(s.badge for s in statuses)
        self.query_one("#badges", Static).update(
            f"{badge_line}    active: [bold]{self.active_provider}[/]"
        )

        preset_lines = ["[bold]PRESETS[/]"]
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
            state = "[green]OK[/]" if s.ready else "[yellow]SETUP[/]"
            extra = (
                f"config: {s.config_path}"
                if s.ready
                else f"install: {s.install_hint} (press [c] or [r] Re-check)"
            )
            provider_lines.append(f"  [{state}] {s.name:6s}  {extra}")
        self.query_one("#providers", Static).update("\n".join(provider_lines))

        self.query_one("#footer-info", Static).update(
            f"\n  Config: {get_config_path()}"
        )

    def action_toggle_provider(self) -> None:
        names = [s.name for s in get_all_provider_statuses()]
        if not names:
            return
        idx = names.index(self.active_provider) if self.active_provider in names else 0
        self.active_provider = names[(idx + 1) % len(names)]
        self._render_view()

    def action_refresh_status(self) -> None:
        self._render_view()

    def action_connect_missing(self) -> None:
        for s in get_all_provider_statuses():
            if not s.ready:
                hint = s.install_hint if not s.cli_found else f"modserve auth --provider {s.name}"
                self.notify(f"{s.name}: {hint}", title="Connect provider")
                return
        self.notify("All providers are ready.", title="Providers")
