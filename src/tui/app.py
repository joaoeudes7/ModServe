from __future__ import annotations

import math
import re
import shlex
import subprocess
import webbrowser
import sys
import threading
import time
from typing import Any

from rich.color import Color, blend_rgb
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Footer, Input, Log, OptionList, Select, Static, TabbedContent, TabPane
from textual.widgets.option_list import Option

from src.providers import (
    AUTO_DOCKER_IMAGE,
    DOCKER_IMAGE_PRESETS,
    DEFAULT_CTX_LABEL,
    DEFAULT_DOCKER_IMAGE,
    PROVIDERS,
    coerce_cache_type,
    engine_for_image,
    get_default_ctx_size,
    get_docker_image,
    get_extra_args,
    parse_ctx_size,
    resolve_docker_image,
)

from .state import (
    MIN_RESULTS,
    effective_machine,
    machine_label,
    cost_benefit,
    fit_life,
    machine_choices,
    build_run_argv,
    estimate_preset_cost,
    fetch_provider_balance,
    fetch_trending_gguf_presets,
    get_active_provider_name,
    get_active_engine,
    get_all_provider_statuses,
    get_config_path,
    get_hf_token,
    get_max_age_days,
    get_max_params_b,
    get_page_size,
    get_presets,
    get_provider_status,
    load_provider_config,
    parse_slash_command,
    redact_argv,
    remove_preset,
    save_fetch_settings,
    save_global_settings,
    save_preset,
    save_provider_config,
)

_URL_RE = re.compile(
    r"https://(?:[A-Za-z0-9-]+--llm-[A-Za-z0-9_-]+(?:-dev)?\.(?:[A-Za-z-]+\.)?modal\.(?:direct|run)|[A-Za-z0-9-]+\.trycloudflare\.com)"
)


_CUSTOM_IMAGE = "__custom__"


def _bar(crumb: str) -> Static:
    """Single breadcrumb bar shared by every screen (replaces Header + title rows)."""
    return Static(f"[bold #3fa36a]◆ modserve[/]  [dim]›[/]  {crumb}", classes="topbar")


_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_BRAND = "◆ modserve"


def _shimmer(text: str, frame: int, base: str = "#3fa36a", hi: str = "#d6ffe6") -> str:
    """Rich markup with a bright highlight sweeping across `text` (the "working" shimmer)."""
    span = len(text) + 8
    head = frame % span - 4
    out = []
    for i, ch in enumerate(text):
        dist = abs(i - head)
        color = hi if dist == 0 else "#8fe0b0" if dist == 1 else "#5cc088" if dist == 2 else base
        out.append(f"[{color}]{ch}[/]")
    return "[bold]" + "".join(out) + "[/]"



def _breath(step: int, period: int = 16) -> float:
    """0..1..0 smooth cycle (cosine), `period` steps long."""
    return (1 - math.cos(2 * math.pi * (step % period) / period)) / 2


def _fade_star(step: int, base: str = "#2f7d53", hi: str = "#d6ffe6") -> str:
    """The auto-pick star: fades slowly between dim and bright green (nothing else moves)."""
    color = blend_rgb(Color.parse(base).get_truecolor(), Color.parse(hi).get_truecolor(), _breath(step)).hex
    return f"[bold {color}]★[/]"


_IMAGE_COL = 28  # width of the IMAGE column (shown when docker_image is "auto")
_PROVIDER_CHOICES = " | ".join(PROVIDERS)


def _gpu_timeout_fields(name: str, cfg: dict[str, Any]) -> tuple[Static, Horizontal]:
    """Shared "Default GPU / Timeout" row for a provider's settings section."""
    return (
        Static("Default GPU / Timeout", classes="field-label"),
        Horizontal(
            Input(value=str(cfg.get("default_gpu", "T4")), placeholder="GPU (e.g. T4, L4)", id=f"{name}-gpu"),
            Input(value=str(cfg.get("default_timeout", "4h")), placeholder="Timeout (e.g. 4h)", id=f"{name}-timeout"),
            classes="row-2",
        ),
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
        self._engine = get_active_engine()
        self._image = get_docker_image()
        self._image_choice = self._choice_for(self._image)

    @staticmethod
    def _choice_for(image: str) -> str:
        return image if image in {i for _, i in DOCKER_IMAGE_PRESETS} else _CUSTOM_IMAGE

    @staticmethod
    def _image_options() -> list[tuple[str, str]]:
        return [*DOCKER_IMAGE_PRESETS, ("Custom image…", _CUSTOM_IMAGE)]

    def compose(self) -> ComposeResult:
        modal_cfg = load_provider_config("modal")
        colab_cfg = load_provider_config("colab")
        kaggle_cfg = load_provider_config("kaggle")
        modal_badge = get_provider_status("modal").badge.replace("[", r"\[")
        colab_badge = get_provider_status("colab").badge.replace("[", r"\[")
        kaggle_badge = get_provider_status("kaggle").badge.replace("[", r"\[")
        yield _bar("[bold]Settings[/]")
        yield VerticalScroll(
            Static(f"[bold]GLOBAL[/]  [dim]{get_config_path()}[/]", classes="section-title"),
            Static(f"Default provider ({_PROVIDER_CHOICES})", classes="field-label"),
            Input(value=self.active_provider, placeholder=_PROVIDER_CHOICES, id="default-provider"),
            Static("Max model size for HF trending/search (B params)", classes="field-label"),
            Input(value=f"{get_max_params_b():g}", placeholder="e.g. 14, 32, 60, 120", id="max-params-b"),
            Static("Trending: models per fetch / max age (days)", classes="field-label"),
            Horizontal(
                Input(value=str(get_page_size()), placeholder="e.g. 5, 10", id="page-size"),
                Input(value=str(get_max_age_days()), placeholder="e.g. 30, 60, 180", id="max-age"),
                classes="row-2",
            ),
            Static("Context size / extra server args (appended to the engine command)", classes="field-label"),
            Horizontal(
                Input(value=get_default_ctx_size(), placeholder="ctx, e.g. 64k, 128k, 220k", id="ctx-size"),
                Input(value=get_extra_args(), placeholder="e.g. --jinja --rope-scaling yarn", id="extra-args"),
                classes="row-2",
            ),
            Static("Docker image  [dim](selects the engine; auto matches by model)[/]", classes="field-label"),
            Select(
                self._image_options(),
                value=self._image_choice,
                allow_blank=False,
                id="docker-select",
            ),
            Input(
                value=self._image
                if self._image_choice == _CUSTOM_IMAGE and self._image != DEFAULT_DOCKER_IMAGE
                else "",
                placeholder="custom image, e.g. myrepo/llama:server-cuda12",
                id="docker-custom",
            ),
            Static(
                "[dim]Custom image only — optional start command for non-llama.cpp servers. "
                "Placeholders: {model} {port} {ctx_size} {api_key}; listen on {port} (0.0.0.0)[/]",
                id="engine-hint",
            ),
            Input(
                value=getattr(self._engine, "cmd", ""),
                placeholder="start cmd, e.g. vllm serve {model} --port {port}",
                id="engine-cmd",
            ),
            Input(
                value=self._engine.health_path if self._engine.name == "custom" else "",
                placeholder="health path (default /health)",
                id="engine-health",
            ),
            Static(f"[bold]MODAL[/]  {modal_badge}", classes="section-title"),
            *_gpu_timeout_fields("modal", modal_cfg),
            Static(f"[bold]COLAB[/]  {colab_badge}", classes="section-title"),
            *_gpu_timeout_fields("colab", colab_cfg),
            Static(f"[bold]KAGGLE[/]  {kaggle_badge}", classes="section-title"),
            *_gpu_timeout_fields("kaggle", kaggle_cfg),
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self._sync_custom_fields(self._image_choice == _CUSTOM_IMAGE)

    def _sync_custom_fields(self, is_custom: bool) -> None:
        for widget_id in ("#docker-custom", "#engine-hint", "#engine-cmd", "#engine-health"):
            self.query_one(widget_id).display = is_custom

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "docker-select":
            return
        is_custom = event.value == _CUSTOM_IMAGE
        self._sync_custom_fields(is_custom)
        if is_custom:
            self.query_one("#docker-custom", Input).focus()

    def action_save(self) -> None:
        default_provider = self.query_one("#default-provider", Input).value.strip().lower()
        raw_max = self.query_one("#max-params-b", Input).value.strip().lower().rstrip("b")
        try:
            max_params_b = float(raw_max) if raw_max else 60.0
            if max_params_b <= 0:
                raise ValueError
        except ValueError:
            self.notify("Max model size must be a positive number (e.g. 32 or 60).", severity="error")
            return
        if default_provider and default_provider not in PROVIDERS:
            self.notify(f"Unknown provider: {default_provider}", severity="error")
            return
        try:
            page_size = int(self.query_one("#page-size", Input).value.strip() or 5)
            max_age = int(self.query_one("#max-age", Input).value.strip() or 60)
            if page_size < 1 or max_age < 1:
                raise ValueError
        except ValueError:
            self.notify("Models per fetch and max age must be positive integers.", severity="error")
            return
        ctx_text = self.query_one("#ctx-size", Input).value.strip() or DEFAULT_CTX_LABEL
        try:
            if parse_ctx_size(ctx_text) < 512:
                raise ValueError
        except ValueError:
            self.notify("Context size must look like 65536 or 128k.", severity="error")
            return
        extra_args = self.query_one("#extra-args", Input).value.strip()
        try:
            shlex.split(extra_args)
        except ValueError:
            self.notify("Extra args have unbalanced quotes.", severity="error")
            return
        choice = self.query_one("#docker-select", Select).value
        image = (
            self.query_one("#docker-custom", Input).value.strip()
            if choice == _CUSTOM_IMAGE
            else str(choice)
        )
        if not image:
            self.notify("Docker image is empty.", severity="error")
            return
        # The engine follows the image; a custom image with a start command runs as the custom engine.
        is_custom_image = choice == _CUSTOM_IMAGE
        engine_cmd = self.query_one("#engine-cmd", Input).value.strip() if is_custom_image else ""
        engine_health = self.query_one("#engine-health", Input).value.strip() if is_custom_image else ""
        engine_name = "custom" if engine_cmd else engine_for_image(image)
        if engine_cmd and "{model}" not in engine_cmd:
            self.notify("Custom start command must contain {model} (and listen on {port}).", severity="error")
            return
        save_global_settings(
            default_provider or self.active_provider,
            docker_image=image,
            engine=engine_name,
            engine_cmd=engine_cmd,
            engine_health=engine_health,
            ctx_size=ctx_text,
            extra_args=extra_args,
            max_params_b=max_params_b,
            page_size=page_size,
            max_age_days=max_age,
        )
        self.app._page_size = page_size  # type: ignore[attr-defined]
        self.app._max_age_days = max_age  # type: ignore[attr-defined]
        self.app._max_params_b = max_params_b  # type: ignore[attr-defined]
        for name in ("modal", "colab", "kaggle"):
            cfg = load_provider_config(name)
            cfg.update({
                "default_gpu": self.query_one(f"#{name}-gpu", Input).value.strip() or "T4",
                "default_timeout": self.query_one(f"#{name}-timeout", Input).value.strip() or "4h",
            })
            save_provider_config(name, cfg)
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
        yield _bar(f"[bold]Model picker[/]  [dim]·[/]  {self.provider_name}")
        yield Vertical(
            Static("Hugging Face model repo", classes="field-label"),
            Input(value=str(self.preset.get("model_id", "")), placeholder="e.g. Qwen/Qwen3.5-4B-GGUF", id="model-id"),
            Static("GGUF filename (optional)", classes="field-label", id="gguf-label"),
            Input(value=str(self.preset.get("gguf_filename", "")), placeholder="auto-selected if empty", id="gguf-file"),
            Static(
                "GPU tier / Timeout / KV cache" if get_active_engine().kv_cache_types else "GPU tier / Timeout",
                classes="field-label",
            ),
            Horizontal(
                Input(value=str(self.preset.get("gpu", "T4")), placeholder="GPU tier", id="gpu"),
                Input(value=str(self.preset.get("timeout", "4h")), placeholder="Timeout", id="timeout"),
                Input(value=str(self.preset.get("cache", "turbo4")), placeholder="KV cache", id="cache"),
                classes="row-3",
            ),
            Static("", id="estimate"),
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#cache", Input).display = bool(get_active_engine().kv_cache_types)
        uses_gguf = get_active_engine().model_format == "gguf"
        self.query_one("#gguf-label", Static).display = uses_gguf
        self.query_one("#gguf-file", Input).display = uses_gguf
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
        self.app.pop_screen()
        self.app._launch_in_tab(self.provider_name, cur)  # type: ignore[attr-defined]


class CommandOutputScreen(Screen[None]):
    """Read-only output screen for quick slash commands (/ps, /usage)."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, title: str, argv: list[str]) -> None:
        super().__init__()
        self._title = title
        self._argv = argv

    def compose(self) -> ComposeResult:
        yield _bar(f"[bold]{self._title}[/]")
        yield Vertical(Log(id="cmd-log", highlight=False))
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


_ANY_URL_RE = re.compile(r"https?://[^\s\"'<>]+")


class LoginScreen(Screen[None]):
    """SDK/OAuth login: runs the provider CLI login, surfaces the auth link."""

    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("i", "install", "Install CLI"),
        Binding("l", "login", "(Re)login"),
        Binding("o", "open_url", "Open link"),
        Binding("k", "api_key", "Server key"),
    ]

    def __init__(self, provider_name: str) -> None:
        super().__init__()
        self.provider_name = provider_name
        self._url = ""
        self._proc: subprocess.Popen[str] | None = None
        self._after_install = False

    def compose(self) -> ComposeResult:
        yield _bar(f"[bold]Connect[/]  [dim]›[/]  {self.provider_name}")
        yield Vertical(
            Static("", id="login-status"),
            Static("", id="login-url"),
            Log(id="login-log", highlight=False),
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self._refresh_status()
        st = get_provider_status(self.provider_name)
        if not st.cli_found:
            self.notify(f"{self.provider_name} CLI not found — press i to install.", severity="warning")
        elif not st.ready:
            self.action_login()

    def _refresh_status(self, note: str = "") -> None:
        st = get_provider_status(self.provider_name)
        if st.ready:
            head = f"[#3fa36a]● connected[/]  via {self.provider_name} SDK login"
        elif not st.cli_found:
            head = f"[#d4574c]✗ CLI missing[/]  press [bold]i[/] to run: {st.install_hint}"
        else:
            head = "[#d4a72c]○ login required[/]  — a browser link will appear below"
        keys = "[dim]i install CLI · l re-login · o open link · k server API key (optional) · Esc back[/]"
        self.query_one("#login-status", Static).update(f"{head}  {note}\n  {keys}")

    def action_install(self) -> None:
        info = PROVIDERS[self.provider_name].info
        if info.find_cli():
            self.notify("CLI already installed.")
            return
        argv = info.install_cmd
        if not argv or (self._proc is not None and self._proc.poll() is None):
            return
        self.query_one("#login-log", Log).write_line(f"$ {' '.join(argv)}")
        self._after_install = True
        threading.Thread(target=self._run, args=(argv,), daemon=True).start()

    def action_login(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not get_provider_status(self.provider_name).cli_found:
            self.notify("CLI not installed — press i to install.", severity="error")
            return
        argv = list(PROVIDERS[self.provider_name].info.login_cmd)
        argv[0] = PROVIDERS[self.provider_name].info.find_cli() or argv[0]
        self.query_one("#login-log", Log).write_line(f"$ {' '.join(argv)}")
        self.query_one("#login-url", Static).update("  [#d4a72c]⠋ waiting for login link…[/]")
        threading.Thread(target=self._run, args=(argv,), daemon=True).start()

    def _run(self, argv: list[str]) -> None:
        try:
            self._proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                self.app.call_from_thread(self._line, line.rstrip("\n"))
            rc = self._proc.wait()
        except Exception as exc:
            self.app.call_from_thread(self._line, f"[error: {exc}]")
            rc = -1
        self.app.call_from_thread(self._done, rc)

    def _line(self, line: str) -> None:
        self.query_one("#login-log", Log).write_line(line)
        m = _ANY_URL_RE.search(line)
        if m and not self._url and "update" not in line.lower():
            self._url = m.group(0).rstrip(".,)")
            self.query_one("#login-url", Static).update(
                f"  [bold]Open this link to sign in:[/]\n  [underline #3fa36a]{self._url}[/]  [dim](press o)[/]"
            )

    def _done(self, rc: int) -> None:
        self._url = ""
        invalidate = getattr(PROVIDERS[self.provider_name], "invalidate", None)
        if invalidate:
            invalidate()
        if self._after_install:
            self._after_install = False
            self._refresh_status()
            if rc == 0 and get_provider_status(self.provider_name).cli_found:
                self.notify("CLI installed.")
                self.action_login()
            else:
                self.query_one("#login-url", Static).update(f"  [#d4574c]✗ install failed (exit {rc})[/]  [dim]press i to retry[/]")
            return
        if rc == 0:
            self.query_one("#login-url", Static).update("  [#3fa36a]✓ login complete[/]")
            self.app.refresh_balances()  # type: ignore[attr-defined]
            self.app._render_view()  # type: ignore[attr-defined]
        else:
            self.query_one("#login-url", Static).update(f"  [#d4574c]✗ login failed (exit {rc})[/]  [dim]press l to retry[/]")
        self._refresh_status()

    def action_open_url(self) -> None:
        if self._url:
            webbrowser.open(self._url)
        else:
            self.notify("No login link yet.", severity="warning")

    def action_api_key(self) -> None:
        self.app.push_screen(ApiKeyScreen(self.provider_name))

    def action_back(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self.app.pop_screen()


class ApiKeyScreen(Screen[None]):
    """Enter the API key for one provider (opencode-style connect step 2)."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, provider_name: str) -> None:
        super().__init__()
        self.provider_name = provider_name

    def compose(self) -> ComposeResult:
        st = get_provider_status(self.provider_name)
        cfg = load_provider_config(self.provider_name)
        hint = "" if st.ready else rf"\n  [#d4a72c]○ not ready:[/] {st.install_hint}\n"
        has_key = "[#3fa36a]key saved[/] — leave empty to keep, enter new to replace" if cfg.get("api_key") else "no key saved yet"
        yield _bar(f"[bold]Connect[/]  [dim]›[/]  {self.provider_name}")
        yield Vertical(
            Static(f"[bold]Server API key for {self.provider_name}[/]  [dim](optional — protects your deployed endpoint, not your login)[/]"),
            Static(f"  [dim]{has_key}[/]{hint}"),
            Input(placeholder="Bearer key", password=True, id="api-key"),
            Static("  [dim]Enter save · Esc back · stored in the local config file[/]"),
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#api-key", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        key = event.value.strip()
        if key:
            cfg = load_provider_config(self.provider_name)
            cfg["api_key"] = key
            save_provider_config(self.provider_name, cfg)
        self.notify(f"{self.provider_name} connected." if key else f"{self.provider_name}: key unchanged.")
        self.app.pop_screen()


_HF_OPTION_ID = "huggingface"


def _divider(title: str) -> Option:
    """Non-selectable section header for an OptionList."""
    return Option(f"[dim]── {title} {'─' * max(2, 40 - len(title))}[/]", disabled=True)


class HfTokenScreen(Screen[None]):
    """Hugging Face access token (gated models, higher rate limits)."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        has_token = "[#3fa36a]token saved[/] — leave empty to keep, enter new to replace" if get_hf_token() else "no token saved yet"
        yield _bar("[bold]Connect[/]  [dim]›[/]  Hugging Face")
        yield Vertical(
            Static("[bold]Hugging Face token[/]  [dim](optional — gated models and higher rate limits)[/]"),
            Static(f"  [dim]{has_token}[/]"),
            Input(placeholder="hf_...", password=True, id="hf-token-input"),
            Static("  [dim]Enter save · Esc back · create one at huggingface.co/settings/tokens[/]"),
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#hf-token-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        token = event.value.strip()
        if token:
            save_global_settings(self.app.active_provider, token)  # type: ignore[attr-defined]
        self.notify("Hugging Face token saved." if token else "Hugging Face: token unchanged.")
        self.app.pop_screen()


class ConnectScreen(Screen[None]):
    """Providers and Hugging Face in one list; Enter signs in / sets the token."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield _bar("[bold]Connect a provider[/]")
        yield Vertical(
            Static("[dim]Select an entry · Enter to sign in (provider) or set a token (Hugging Face)[/]"),
            OptionList(id="provider-list"),
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_list()
        self.query_one("#provider-list", OptionList).focus()

    def on_screen_resume(self) -> None:
        self.refresh_list()

    def refresh_list(self) -> None:
        ol = self.query_one("#provider-list", OptionList)
        ol.clear_options()
        ol.add_option(_divider("PROVIDERS"))
        for st in get_all_provider_statuses():
            dot = "[#3fa36a]●[/]" if st.ready else "[#d4a72c]○[/]"
            has_key = bool(load_provider_config(st.name).get("api_key"))
            bal = fmt_balance(self.app._balances.get(st.name, {}))  # type: ignore[attr-defined]
            if st.ready:
                tail = "connected" + (f"  {bal}" if bal else "") + ("  [dim]· server key set[/]" if has_key else "")
            else:
                tail = f"login required · {st.install_hint}" if not st.cli_found else "login required"
            active = "  [bold #3fa36a]default[/]" if st.name == self.app.active_provider else ""  # type: ignore[attr-defined]
            ol.add_option(Option(f"{dot} {st.name:<8s} [dim]{tail}[/]{active}", id=st.name))
        has_hf = bool(get_hf_token())
        hf_dot = "[#3fa36a]●[/]" if has_hf else "[#d4a72c]○[/]"
        hf_tail = "token set" if has_hf else "no token · optional (gated models, rate limits)"
        ol.add_option(_divider("HUGGING FACE"))
        ol.add_option(Option(f"{hf_dot} {'hf':<8s} [dim]{hf_tail}[/]", id=_HF_OPTION_ID))
        if not ol.highlighted:  # skip the leading divider
            ol.highlighted = 1

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if event.option_id == _HF_OPTION_ID:
            self.app.push_screen(HfTokenScreen())
        elif event.option_id:
            self.app.push_screen(LoginScreen(str(event.option_id)))


class ConfirmScreen(ModalScreen[bool]):
    """Confirm before spawning a (billable) run."""

    BINDINGS = [
        Binding("y", "confirm(True)", "Yes"),
        Binding("enter", "confirm(True)", "Launch"),
        Binding("n", "confirm(False)", "No"),
        Binding("escape", "confirm(False)", "Cancel"),
    ]
    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; background: #000000 60%; }
    #confirm-box {
        width: 64; height: auto; padding: 1 2;
        border: round #2e7d4f; background: #111513;
    }
    """

    def __init__(self, provider: str, preset: dict[str, Any]) -> None:
        super().__init__()
        self.provider = provider
        self.preset = preset

    def compose(self) -> ComposeResult:
        p = self.preset
        gpu, timeout = str(p.get("gpu", "T4")), str(p.get("timeout", "4h"))
        cost = estimate_preset_cost(self.provider, gpu, timeout)
        engine = get_active_engine()
        image = resolve_docker_image(str(p.get("model_id", "")), "", str(p.get("gguf_filename", "")), engine.name) or engine.default_image
        cache = str(p.get("cache", "turbo4"))
        warn = ""
        if engine.kv_cache_types and coerce_cache_type(cache, image) != cache:
            warn = (
                f"\n  [#d4a72c]⚠ cache {cache} isn't supported by {image};"
                f" it will run with {coerce_cache_type(cache, image)}.[/]\n"
            )
        yield Vertical(
            Static("[bold #3fa36a]Launch this model?[/]\n"),
            Static(
                f"  [bold]{p.get('model_id')}[/]\n"
                f"  provider [bold]{self.provider}[/]  ·  {gpu}  ·  {timeout}"
                + (f"  ·  cache {p.get('cache', 'turbo4')}" if get_active_engine().kv_cache_types else "")
                + "\n"
                f"  estimate {cost}\n"
            ),
            Static(f"  [dim]engine {engine.name} · image {image}[/]{warn}"),
            Static("  [bold #3fa36a]y/Enter[/] launch   [bold #d4574c]n/Esc[/] cancel"),
            id="confirm-box",
        )

    def action_confirm(self, value: bool) -> None:
        self.dismiss(value)


class HelpScreen(Screen[None]):
    """Keyboard cheat sheet."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("question_mark", "app.pop_screen", "Back", show=False),
    ]

    def compose(self) -> ComposeResult:
        yield _bar("[bold]Keyboard[/]")
        yield Vertical(
            Static(
                "\n".join(
                    [
                        "  [bold #3fa36a]↑/↓ j/k[/]   move          [bold #3fa36a]Enter[/]  launch in new tab",
                        "  [bold #3fa36a]f[/]         favorite      [bold #3fa36a]m[/]      edit model/GPU",
                        "  [bold #3fa36a]p / ⇧Tab[/]  provider      [bold #3fa36a]t[/]      trending",
                        "  [bold #3fa36a]a[/]         active runs   [bold #3fa36a]s[/]      settings",
                        "  [bold #3fa36a]c[/]         connect       [bold #3fa36a]r[/]      re-check",
                        "  [bold #3fa36a]/[/]         command bar   [bold #3fa36a]?[/]      this help",
                        "  [bold #3fa36a]x[/]         stop tab      [bold #3fa36a]Ctrl+Q[/] quit",
                        "",
                        "  [dim]Commands: /search <q> /run /provider <name> /trending /ps /usage /settings /help /quit[/]",
                    ]
                )
            ),
            classes="panel",
        )
        yield Footer()


class SessionPane(Vertical):
    """Single independent run instance inside a tab."""

    def __init__(self, provider_name: str, preset: dict[str, Any], tab_id: str) -> None:
        super().__init__()
        self.provider_name = provider_name
        self.preset = preset
        self.tab_id = tab_id
        self._proc: subprocess.Popen[str] | None = None
        self._url: str = ""
        self._started = time.monotonic()
        self._rc: int | None = None

    def compose(self) -> ComposeResult:
        yield Static(
            f"[bold]{self.preset.get('model_id')}[/]  [dim]·[/]  {self.preset.get('gpu', 'T4')}  [dim]·[/]  {self.preset.get('timeout', '4h')}",
            classes="section-title",
        )
        yield Static("  Status: starting...", id=f"url-{self.tab_id}")
        yield Log(id=f"log-{self.tab_id}", highlight=False, classes="session-log")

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
            with_cache=bool(get_active_engine().kv_cache_types),
        )
        if argv[0] == "modserve":
            argv = [sys.executable, "-m", "src.cli", *argv[1:]]
        log = self.query_one(f"#log-{self.tab_id}", Log)
        log.write_line(f"$ {' '.join(redact_argv(argv))}")
        threading.Thread(target=self._run_proc, args=(argv,), daemon=True).start()
        self.set_interval(1.0, self._tick)

    def _tick(self) -> None:
        if self._url or self._rc is not None:
            return
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 10) % 10]
        secs = int(time.monotonic() - self._started)
        self.query_one(f"#url-{self.tab_id}", Static).update(
            f"  [#d4a72c]{spin}[/] starting… {secs // 60}m{secs % 60:02d}s"
        )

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
            self.app.call_from_thread(self._finished, rc)
        except Exception as exc:
            self.app.call_from_thread(self._append_line, f"[error: {exc}]")
            self.app.call_from_thread(self._finished, -1)

    def _finished(self, rc: int) -> None:
        self._rc = rc
        self._append_line(f"[exit code {rc}]")
        color = "#3fa36a" if rc == 0 else "#d4574c"
        self.query_one(f"#url-{self.tab_id}", Static).update(
            f"  [{color}]■ exited ({rc})[/]  " + (f"[dim]{self._url}[/]" if self._url else "")
        )

    def _append_line(self, line: str) -> None:
        self.query_one(f"#log-{self.tab_id}", Log).write_line(line)
        match = _URL_RE.search(line)
        if match and not self._url:
            self._url = match.group(0)
            self.query_one(f"#url-{self.tab_id}", Static).update(
                f"  [#3fa36a]●[/] running  [bold #3fa36a]{self._url}[/]  (API: {self._url}/v1/chat/completions)"
            )

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class SessionsScreen(Screen[None]):
    """Multi-tab viewer holding multiple concurrent run instances."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Launcher"),
        Binding("x", "stop_active_tab", "Stop Tab"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._counter = 0
        self._panes: dict[str, SessionPane] = {}

    def compose(self) -> ComposeResult:
        yield _bar("[bold]Active runs[/]  [dim]·  Esc keeps them running[/]")
        yield TabbedContent(id="run-tabs")
        yield Footer()

    def add_run(self, provider_name: str, preset: dict[str, Any]) -> str:
        self._counter += 1
        tab_id = f"run-{self._counter}"
        short_model = str(preset.get("model_id", "model")).split("/")[-1][:18]
        title = f"{provider_name}:{short_model}"
        pane = SessionPane(provider_name, preset, tab_id)
        self._panes[tab_id] = pane
        tabs = self.query_one("#run-tabs", TabbedContent)
        tabs.add_pane(TabPane(title, pane, id=tab_id))
        tabs.active = tab_id
        return tab_id

    def action_stop_active_tab(self) -> None:
        tabs = self.query_one("#run-tabs", TabbedContent)
        active = tabs.active
        if not active or active not in self._panes:
            return
        pane = self._panes.pop(active)
        pane.stop()
        tabs.remove_pane(active)
        self.notify(f"Stopped {pane.provider_name} session.")
        if not self._panes:
            self.app.pop_screen()

    def stop_all(self) -> None:
        for pane in list(self._panes.values()):
            pane.stop()
        self._panes.clear()


COMMANDS: list[tuple[str, str]] = [
    ("/search ", "search Hugging Face models"),
    ("/run", "launch the highlighted model"),
    *((f"/provider {name}", f"switch to {p.info.display_name}") for name, p in PROVIDERS.items()),
    ("/connect", "connect a provider / set API key"),
    ("/trending", "reset to trending models"),
    ("/size ", "max model size in B params"),
    ("/limit ", "models per fetch"),
    ("/days ", "max model age in days"),
    ("/model", "edit model / GPU / timeout"),
    ("/settings", "open settings"),
    ("/ps", "list running sessions"),
    ("/usage", "show usage"),
    ("/help", "keyboard help"),
    ("/quit", "exit"),
]


def fmt_balance(info: dict[str, str]) -> str:
    """Colour-coded: spent (amber ↗) vs remaining balance (green ◉); missing parts are hidden."""
    parts = []
    if info.get("spent"):
        parts.append(f"[#d4a72c]↗ spent {info['spent']}[/]")
    if info.get("balance"):
        parts.append(f"[#3fa36a]◉ balance {info['balance']}[/]")
    return "  ".join(parts)


class CmdInput(Input):
    """Command bar; Tab/↑/↓ drive the suggestion popup."""

    async def on_key(self, event: Any) -> None:
        pop = self.app.query_one("#cmd-suggest", OptionList)
        if not pop.display:
            return
        if event.key == "tab":
            event.prevent_default()
            event.stop()
            self.app.accept_suggestion()  # type: ignore[attr-defined]
        elif event.key == "enter":
            event.prevent_default()
            event.stop()
            self.app.accept_suggestion()  # type: ignore[attr-defined]
            if not self.value.endswith(" "):  # no argument needed -> run it
                await self.action_submit()
        elif event.key in ("down", "up"):
            event.prevent_default()
            event.stop()
            pop.action_cursor_down() if event.key == "down" else pop.action_cursor_up()
        elif event.key == "escape":
            event.prevent_default()
            event.stop()
            pop.display = False
            self.app.query_one("#model-list", OptionList).focus()


_LOAD_MORE_ID = "__load_more__"


class ModserveApp(App[None]):
    """Fast, keyboard-first launcher TUI for modserve."""

    TITLE = "modserve ui"
    CSS = """
    Screen {
        layout: vertical;
        background: #0d0f0e;
        color: #d8e2dc;
    }
    #topbar, .topbar {
        height: 1;
        padding: 0 2;
        background: #151917;
        dock: top;
        color: #d8e2dc;
    }
    #main {
        height: 1fr;
        padding: 1 2 0 2;
    }
    #models-header {
        height: 1;
        margin-bottom: 1;
        color: #7c8c82;
    }
    #search {
        height: 3;
        margin-bottom: 0;
        border: round #243029;
        background: #151917;
    }
    #search:focus { border: round #2e7d4f; }
    #cols {
        height: 1;
        padding: 0 3;
        color: #5d6d63;
    }
    #model-list {
        height: 1fr;
        border: round #243029;
        background: #111513;
        padding: 0 1;
        transition: background 150ms, color 150ms;
    }
    #model-list:focus {
        border: round #2e7d4f;
    }
    #model-list > .option-list--option-highlighted {
        background: #1c3326;
        color: #e6f4ec;
    }
    #providers {
        height: auto;
        margin-top: 1;
        color: #8fa396;
    }
    #cmd-suggest {
        dock: bottom;
        display: none;
        height: auto;
        max-height: 10;
        margin: 0 2 4 2;
        border: round #2e7d4f;
        background: #151917;
    }
    #cmd-suggest > .option-list--option-highlighted {
        background: #1c3326;
        color: #e6f4ec;
    }
    #cmd-input {
        dock: bottom;
        margin: 0 2 1 2;
        border: round #243029;
        background: #151917;
        color: #d8e2dc;
        transition: background 150ms, color 150ms;
    }
    #cmd-input:focus {
        border: round #2e7d4f;
    }
    #session-log, #cmd-log, #login-log, .session-log {
        height: 1fr;
        border: round #243029;
        background: #111513;
        padding: 0 1;
    }
    .panel {
        height: auto;
        padding: 1 2;
        background: #0d0f0e;
    }
    .section-title {
        margin-top: 1;
        margin-bottom: 0;
        color: #3fa36a;
    }
    .field-label {
        height: 1;
        color: #7c8c82;
        margin-top: 1;
    }
    .row-2, .row-3 {
        height: auto;
    }
    .row-2 > Input, .row-3 > Input {
        width: 1fr;
        margin-right: 1;
    }
    """
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("j", "move_down", "Down", show=False),
        Binding("k", "move_up", "Up", show=False),
        Binding("enter", "launch_preset", "Launch"),
        Binding("f", "favorite_selected", "Favorite"),
        Binding("p", "toggle_provider", "Provider"),
        Binding("shift+tab", "toggle_provider", "Switch Provider"),
        Binding("m", "open_picker", "Model"),
        Binding("a", "open_sessions", "Runs"),
        Binding("s", "open_settings", "Settings"),
        Binding("c", "connect_missing", "Connect"),
        Binding("t", "load_trending", "Trending"),
        Binding("r", "refresh_status", "Re-check"),
        Binding("/", "focus_command", "Command"),
        Binding("ctrl+f", "focus_search", "Search"),
        Binding("left", "machine_prev", "Machine ◀", show=False),
        Binding("right", "machine_next", "Machine ▶"),
        Binding("question_mark", "open_help", "Help"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.active_provider = get_active_provider_name()
        self._trending: list[dict[str, Any]] = []
        self._engine = get_active_engine()
        self._balances: dict[str, dict[str, str]] = {}
        self._page_size = get_page_size()
        self._max_age_days = get_max_age_days()
        self._trending_limit = self._load_step()
        self._max_params_b = get_max_params_b()
        self._search_query = ""
        self._visible_models: list[dict[str, Any]] = []
        self._machine: str | None = None  # None: each row keeps its own preset machine
        # animation state (see _paint_fx): frame counter + cached strings painted every tick
        self._fx = 0
        self._fx_fade = False
        self._fx_ready = False
        self._fx_running = 0
        self._fx_topbar_tail = ""
        self._fx_header = ""
        self._row_markers: list[str] = []
        self._loading_trending = False
        self._sessions_screen: SessionsScreen | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar")
        yield Vertical(
            Static("", id="models-header"),
            Input(placeholder="🔍 search Hugging Face models (Enter to search, empty to reset)", id="search"),
            Static("", id="cols"),
            OptionList(id="model-list"),
            Static("", id="providers"),
            id="main",
        )
        yield OptionList(id="cmd-suggest")
        yield CmdInput(
            placeholder="❯ type / for commands  (Tab completes)",
            select_on_focus=False,
            id="cmd-input",
        )
        yield Footer()

    def on_mount(self) -> None:
        self._render_view()
        self.set_interval(0.12, self._fx_tick)
        self.query_one("#model-list", OptionList).focus()
        if not any(s.ready for s in get_all_provider_statuses()):
            self.push_screen(ConnectScreen())
        self.action_load_trending(silent=True)
        self.refresh_balances()

    def _load_step(self) -> int:
        """Models per fetch / per "Load more": never fewer than MIN_RESULTS."""
        return max(self._page_size, MIN_RESULTS)

    def refresh_balances(self) -> None:
        def _worker() -> None:
            for st in get_all_provider_statuses():
                if st.ready:
                    self._balances[st.name] = fetch_provider_balance(st.name)
            self.call_from_thread(self._render_view)

        threading.Thread(target=_worker, daemon=True).start()

    def on_screen_resume(self) -> None:
        self._render_view()
        self.query_one("#model-list", OptionList).focus()

    def _model_row(self, preset: dict[str, Any]) -> str:
        gpu = self._machine or effective_machine(self.active_provider, preset, parse_ctx_size(get_default_ctx_size()))
        timeout = str(preset.get("timeout", "4h"))
        cache = str(preset.get("cache", "turbo4")) if self._engine.kv_cache_types else "—"
        cost = estimate_preset_cost(self.active_provider, gpu, timeout)
        _, life = fit_life(
            self.active_provider, gpu, preset.get("params_b"),
            parse_ctx_size(get_default_ctx_size()), str(preset.get("cache", "turbo4")),
        )
        mid = str(preset.get("model_id", ""))
        image = ""
        if self._auto_image():
            resolved = resolve_docker_image(mid, "", str(preset.get("gguf_filename", "")), self._engine.name)
            image = f"{resolved.rsplit('/', 1)[-1]:<{_IMAGE_COL}.{_IMAGE_COL}s}  "
        _, value = cost_benefit(
            self.active_provider, gpu, preset.get("params_b"),
            parse_ctx_size(get_default_ctx_size()), str(preset.get("cache", "turbo4")),
        )
        return f"{mid:<46.46s}  {self._gpu_cell(gpu)}  {life}  {value}  {timeout:<4s}  {cache:<6s}  {image}{cost}"

    def _gpu_cell(self, gpu: str) -> str:
        """Always `< A100 40G >`; the automatic pick adds a star that slowly fades: `< A100 40G ★ >`."""
        label = machine_label(self.active_provider, gpu)
        if self._machine:
            return f"< {label} >".ljust(15)
        return f"< {label} {_fade_star(self._fx // 2)} >" + " " * max(0, 15 - len(label) - 6)

    def _auto_image(self) -> bool:
        """The IMAGE column only shows when the image is chosen per model (auto)."""
        return self._engine.name == "llamacpp" and get_docker_image().lower() == AUTO_DOCKER_IMAGE

    def _render_view(self) -> None:
        statuses = get_all_provider_statuses()
        running = len(self._sessions_screen._panes) if self._sessions_screen else 0
        active_ready = any(s.ready and s.name == self.active_provider for s in statuses)
        sep = "  [dim]│[/]  "
        self._engine = get_active_engine()
        self._fx_ready = active_ready
        self._fx_running = running
        parts = [
            f"{{dot}} [bold]{self.active_provider}[/]",
            f"[dim]{self._engine.name}[/]",
            f"machine [bold]{machine_label(self.active_provider, self._machine) if self._machine else '★ auto'}[/] [dim]◀ ▶[/]",
        ]
        balance = fmt_balance(self._balances.get(self.active_provider, {}))
        if balance:
            parts.append(balance)
        parts += [f"runs: {running}", "[dim]? help[/]"]
        self._fx_topbar_tail = sep.join(parts)
        self.query_one("#cols", Static).update(
            f"{'MODEL':<46.46s}  {'GPU':<15s}  {'FIT (GB)':<13s}  {'VALUE':<12s}  {'TTL':<4s}  {'CACHE' if self._engine.kv_cache_types else '':<6s}  "
            + (f"{'IMAGE':<{_IMAGE_COL}s}  " if self._auto_image() else "")
            + "EST."
        )

        saved = get_presets()
        fav_ids = {str(p.get("model_id", "")) for p in saved}
        searching = bool(self._search_query)
        favorites = [] if searching else saved  # the favorites section only shows without a search term
        self._visible_models = []
        option_list = self.query_one("#model-list", OptionList)
        prev_idx = option_list.highlighted or 0
        option_list.clear_options()

        trending = self._trending if searching else [p for p in self._trending if str(p.get("model_id", "")) not in fav_ids]
        self._row_markers = []
        for marker, presets in (("★", favorites), (" ", trending)):
            for p in presets:
                self._visible_models.append(p)
                # in search results a saved favorite keeps its star, so `f` still reads correctly
                row_marker = "★" if searching and str(p.get("model_id", "")) in fav_ids else marker
                self._row_markers.append(row_marker)
                option_list.add_option(Option(f"{row_marker} {self._model_row(p)}"))

        option_list.add_option(Option("  Load more...", id=_LOAD_MORE_ID))
        if self._visible_models:
            option_list.highlighted = min(prev_idx, len(self._visible_models) - 1)
        if self._fx_fade:  # fresh data: fade the list in instead of snapping
            self._fx_fade = False
            option_list.styles.opacity = 0.0
            option_list.styles.animate("opacity", 1.0, duration=0.35, easing="out_cubic")

        title = "SEARCH RESULTS" if searching else "FAVORITES & TRENDING"
        header = f"[bold]{title} (<={int(self._max_params_b)}B · {self._max_age_days}d)[/]"
        if not self._loading_trending and self._search_query:
            header += f"  [dim]search: {self._search_query!r}[/]"
        self._fx_header = header
        self._paint_fx()

        provider_lines = [
            rf"  [#d4a72c]○[/] {st.name}: install {st.install_hint} (\[c] connect · \[r] re-check)"
            for st in statuses
            if not st.ready
        ]
        self.query_one("#providers", Static).update("\n".join(provider_lines))

    def _fx_tick(self) -> None:
        self._fx += 1
        self._paint_fx()
        if self._fx % 2 == 0 and len(self.screen_stack) == 1:
            self._animate_rows()

    def _animate_rows(self) -> None:
        """Fade the auto-pick star; only the rows are repainted (no list rebuild)."""
        if self._machine is not None:
            return
        option_list = self.query_one("#model-list", OptionList)
        count = min(len(self._visible_models), len(self._row_markers), option_list.option_count)
        for i in range(count):
            row = f"{self._row_markers[i]} {self._model_row(self._visible_models[i])}"
            option_list.replace_option_prompt_at_index(i, row)

    def _paint_fx(self) -> None:
        """Animated bits: brand shimmer while busy, breathing status dot, spinner while fetching."""
        busy = self._loading_trending or self._fx_running > 0
        brand = _shimmer(_BRAND, self._fx) if busy else f"[bold #3fa36a]{_BRAND}[/]"
        if self._fx_ready:
            dot = "[#3fa36a]●[/]" if (self._fx // 6) % 2 == 0 else "[#2a6e48]●[/]"  # slow breathing
        else:
            dot = "[#d4a72c]○[/]"
        tail = self._fx_topbar_tail.replace("{dot}", dot)
        self.query_one("#topbar", Static).update(f"{brand}  [dim]│[/]  {tail}")
        header = self._fx_header
        if self._loading_trending:
            spin = _SPINNER[self._fx % len(_SPINNER)]
            header += f"  [#d4a72c]{spin} fetching…[/]"
        self.query_one("#models-header", Static).update(header)

    def _selected_preset(self) -> dict[str, Any]:
        option_list = self.query_one("#model-list", OptionList)
        idx = option_list.highlighted
        if idx is not None and 0 <= idx < len(self._visible_models):
            preset = self._visible_models[idx]
        else:
            preset = get_presets()[0]
        gpu = self._machine or effective_machine(self.active_provider, preset, parse_ctx_size(get_default_ctx_size()))
        return {**preset, "gpu": gpu}

    def _cycle_machine(self, step: int) -> None:
        """◀ ▶ walk the active provider's machines; the first stop is "per-model" (each row's own)."""
        if len(self.screen_stack) > 1:
            return
        stops: list[str | None] = [None, *machine_choices(self.active_provider)]
        current = stops.index(self._machine) if self._machine in stops else 0
        self._machine = stops[(current + step) % len(stops)]
        self._render_view()

    def action_machine_next(self) -> None:
        self._cycle_machine(1)

    def action_machine_prev(self) -> None:
        self._cycle_machine(-1)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "model-list":
            return
        if event.option_id == _LOAD_MORE_ID:
            self._trending_limit += self._load_step()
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
        if event.input.id == "search":
            event.stop()
            self._search_query = event.value.strip()
            self._trending_limit = self._load_step()
            self.query_one("#model-list", OptionList).focus()
            self.action_load_trending()
            return
        if event.input.id != "cmd-input":
            return
        event.stop()
        cmd, arg = parse_slash_command(event.value)
        event.input.value = ""
        self.query_one("#cmd-suggest", OptionList).display = False
        if not cmd:
            return
        self.query_one("#model-list", OptionList).focus()
        if cmd in ("quit", "exit", "q"):
            self.exit()
        elif cmd in ("settings", "config", "s"):
            self.action_open_settings()
        elif cmd in ("help", "?"):
            self.action_open_help()
        elif cmd in ("run", "launch"):
            self.action_launch_preset()
        elif cmd in ("model", "picker", "m"):
            self.action_open_picker()
        elif cmd == "search":
            self._search_query = arg
            self._trending_limit = self._load_step()
            self.query_one("#search", Input).value = arg
            self.action_load_trending()
        elif cmd in ("size", "limit", "days"):
            self._set_fetch(cmd, arg)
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
            self.query_one("#search", Input).value = ""
            self.action_load_trending()
        elif cmd:
            self.notify(f"Unknown command: /{cmd}", severity="warning")

    def on_key(self, event: Any) -> None:
        if len(self.screen_stack) != 1:
            return
        if event.key == "shift+tab":
            event.prevent_default()
            event.stop()
            self.action_toggle_provider()
            return
        if (
            event.key == "escape"
            and self.focused is not None
            and self.focused.id in ("cmd-input", "search")
        ):
            event.prevent_default()
            self.query_one("#model-list", OptionList).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "cmd-input":
            return
        pop = self.query_one("#cmd-suggest", OptionList)
        val = event.value.lower()
        matches = [(c, d) for c, d in COMMANDS if val.startswith("/") and c.startswith(val) and c != val]
        pop.clear_options()
        for c, d in matches:
            pop.add_option(Option(f"[bold #3fa36a]{c.strip():<18s}[/] [dim]{d}[/]", id=c))
        pop.display = bool(matches)
        if matches:
            pop.highlighted = 0

    def accept_suggestion(self) -> None:
        pop = self.query_one("#cmd-suggest", OptionList)
        idx = pop.highlighted
        if idx is None:
            return
        cmd = pop.get_option_at_index(idx).id or ""
        inp = self.query_one("#cmd-input", Input)
        inp.value = cmd
        inp.cursor_position = len(cmd)

    _MAIN_ONLY = frozenset({
        "move_down", "move_up", "launch_preset", "favorite_selected", "toggle_provider",
        "open_picker", "open_sessions", "open_settings", "connect_missing", "load_trending",
        "refresh_status", "focus_command", "focus_search", "open_help",
    })

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Launcher shortcuts must not leak into other screens (e.g. Enter on the login screen)."""
        if action in self._MAIN_ONLY and len(self.screen_stack) > 1:
            return False
        return True

    def action_focus_search(self) -> None:
        self.query_one("#search", Input).focus()

    def _set_fetch(self, key: str, arg: str) -> None:
        try:
            val = float(arg.rstrip("bBdD"))
            if val <= 0:
                raise ValueError
        except ValueError:
            self.notify(f"/{key} needs a positive number, e.g. /{key} 14", severity="error")
            return
        if key == "size":
            self._max_params_b = val
            save_fetch_settings(max_params_b=val)
        elif key == "limit":
            self._page_size = int(val)
            save_fetch_settings(page_size=self._page_size)
        else:
            self._max_age_days = int(val)
            save_fetch_settings(max_age_days=self._max_age_days)
        self._trending_limit = self._load_step()
        self.action_load_trending()

    def action_focus_command(self) -> None:
        inp = self.query_one("#cmd-input", Input)
        inp.focus()
        if not inp.value:
            inp.value = "/"
            inp.cursor_position = 1

    def _launch_in_tab(self, provider_name: str, preset: dict[str, Any]) -> None:
        if self._sessions_screen is None:
            self._sessions_screen = SessionsScreen()
        screen = self._sessions_screen
        if screen not in self.screen_stack:
            self.push_screen(screen)
        self.call_after_refresh(screen.add_run, provider_name, preset)

    def action_open_sessions(self) -> None:
        if self._sessions_screen is None or not self._sessions_screen._panes:
            self.notify("No active runs yet. Press Enter on a model to start.")
            return
        self.push_screen(self._sessions_screen)

    def action_launch_preset(self) -> None:
        option_list = self.query_one("#model-list", OptionList)
        idx = option_list.highlighted
        if idx is not None and idx == len(self._visible_models):
            self._trending_limit += self._load_step()
            self.action_load_trending()
            return
        preset = self._selected_preset()
        provider = self.active_provider

        def _done(ok: bool | None) -> None:
            if ok:
                self._launch_in_tab(provider, preset)

        self.push_screen(ConfirmScreen(provider, preset), _done)

    def on_unmount(self) -> None:
        if self._sessions_screen is not None:
            self._sessions_screen.stop_all()

    def action_open_picker(self) -> None:
        self.push_screen(PickerScreen(self.active_provider, self._selected_preset()))

    def action_open_help(self) -> None:
        if len(self.screen_stack) == 1:
            self.push_screen(HelpScreen())

    def action_open_settings(self) -> None:
        self.push_screen(SettingsScreen(self.active_provider))

    def action_toggle_provider(self) -> None:
        if len(self.screen_stack) > 1:
            return
        names = [s.name for s in get_all_provider_statuses()]
        if not names:
            return
        idx = names.index(self.active_provider) if self.active_provider in names else 0
        next_name = names[(idx + 1) % len(names)]
        self._machine = None  # machines differ per provider
        self.active_provider = next_name
        self._render_view()
        if not get_provider_status(next_name).ready:
            self.action_connect_missing()

    def action_refresh_status(self) -> None:
        self._render_view()
        self.refresh_balances()

    def action_load_trending(self, silent: bool = False) -> None:
        self._loading_trending = True
        self._render_view()
        max_b = self._max_params_b
        fmt = self._engine.model_format
        if not silent:
            label = f"searching '{self._search_query}'" if self._search_query else "trending"
            self.notify(f"Fetching HF {fmt.upper() or 'text-generation'} {label} (<={int(max_b)}B)...")
        limit = self._trending_limit
        max_age = self._max_age_days
        query = self._search_query

        def _worker() -> None:
            presets = fetch_trending_gguf_presets(
                max_params_b=max_b,
                limit=limit,
                search=query,
                max_age_days=max_age,
                model_format=fmt,
            )
            self._loading_trending = False
            if not presets:
                self.call_from_thread(self._render_view)
                if not silent:
                    self.call_from_thread(
                        self.notify,
                        f"No {fmt.upper() or 'text-generation'} models found (offline or no match).",
                        severity="warning",
                    )
                return
            self._trending = presets
            self._fx_fade = True
            self.call_from_thread(self._render_view)
            if not silent:
                self.call_from_thread(self.notify, f"Loaded {len(presets)} model(s) (<={int(max_b)}B).")

        threading.Thread(target=_worker, daemon=True).start()

    def action_connect_missing(self) -> None:
        if len(self.screen_stack) == 1:
            self.push_screen(ConnectScreen())
