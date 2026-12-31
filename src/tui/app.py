from __future__ import annotations

import signal
import contextlib
import asyncio
from rich.markup import escape as rich_escape

import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import webbrowser
import sys
import threading
import time
from pathlib import Path
from typing import Any

from rich.color import Color, blend_rgb
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Checkbox, Footer, Input, Log, OptionList, Select, SelectionList, Static, TabbedContent, TabPane
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

from .splash import SplashScreen

from src.cli import LOW_TIME_WARN_SECONDS, extend_session_safe, parse_duration, play_alert, session_deadline
from src.providers import (
    AUTO_DOCKER_IMAGE,
    DOCKER_IMAGE_PRESETS,
    image_choices,
    DEFAULT_CTX_LABEL,
    DEFAULT_DOCKER_IMAGE,
    GPU_FALLBACK_ENV_VAR,
    PROVIDERS,
    apply_provider_snapshot,
    coerce_cache_type,
    configured_gpu_fallback,
    engine_for_image,
    fallback_gpu_candidates,
    format_gpu_fallback,
    get_default_ctx_size,
    get_docker_image,
    get_extra_args,
    gpu_fallback_choices,
    parse_ctx_size,
    parse_gpu_fallback,
    provider_selection_tiers,
    refresh_catalog_snapshot,
    resolve_docker_image,
    resolve_gpu_fallback_setting,
)
from src.providers.updates import CliUpdate, check_cli_updates
from src.providers import KV_PROFILE_ORDER, KV_PROFILES, UPSTREAM_CUDA_IMAGE, kv_cache_types_for_image, profile_cache
from src.sizing import USABLE_VRAM_FRACTION, tier_cost, tier_price, vram_load

from .state import (
    AGE_STEPS,
    API_ONLY_AGENT,
    DOWNLOADS_STEPS,
    LIKES_STEPS,
    MIN_RESULTS,
    build_agent_dialog_options,
    DEFAULT_PRESET_CACHE,
    DEFAULT_PRESET_TIMEOUT,
    breakdown_on,
    cached_repo_files,
    clamp_timeout,
    default_ctx_size,
    file_cache_arg,
    FIT_COMFORT,
    auto_context,
    CTX_STEPS,
    ctx_choices,
    effective_ctx,
    fmt_count,
    fmt_ctx,
    model_ctx_limit,
    need_on,
    preset_image,
    repo_dims,
    repo_files_state,
    set_repo_files_state,
    step_ctx,
    step_timeout,
    update_preset_hints,
    weights_gb,
    fetch_repo_hints,
    effective_machine,
    file_options,
    load_repo_files,
    machine_options,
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
    get_last_launch,
    get_max_age_days,
    get_max_params_b,
    get_min_downloads,
    get_min_likes,
    get_page_size,
    get_presets,
    saved_presets,
    get_provider_status,
    load_provider_config,
    normalize_base_url,
    parse_slash_command,
    get_bin_repo,
    get_ui_pref,
    modal_cached_models,
    save_bin_repo,
    set_ui_pref,
    parse_context_arg,
    parse_count_arg,
    save_default_ctx,
    record_last_agent,
    redact_argv,
    remove_preset,
    resolve_last_launch,
    save_fetch_settings,
    save_global_settings,
    save_last_launch,
    save_preset,
    save_provider_config,
    server_sort_for_order,
    step_filter_value,
)

_URL_RE = re.compile(
    r"https://(?:[A-Za-z0-9-]+--llm-[A-Za-z0-9_-]+(?:-dev)?\.(?:[A-Za-z-]+\.)?modal\.(?:direct|run)"
    r"|[A-Za-z0-9-]+\.trycloudflare\.com|[A-Za-z0-9-]+-\d+\.proxy\.runpod\.net)"
)


_CUSTOM_IMAGE = "__custom__"


_MARK = "◆"  # the logo's diamond: the model
_MARK_FRAMES = ("◇", "◈", "◆", "◈")  # the model filling up; all one cell wide


def _bar(crumb: str) -> Static:
    """Single breadcrumb bar shared by every screen (replaces Header + title rows)."""
    return Static(f"[bold #3fa36a]{_MARK} modserve[/]  [dim]›[/]  {crumb}", classes="topbar")


_VERBS = ("Provisioning", "Brewing", "Forging", "Conjuring", "Crunching", "Warming up")
_VERB_TICKS = 40  # ticks of 0.1s before the next verb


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


def _spin_glyph(frame: int) -> str:
    return f"[#3fa36a]{_MARK_FRAMES[frame // 3 % len(_MARK_FRAMES)]}[/]"


def _loading(verb: str, frame: int, detail: str = "") -> str:
    """One loading line: the animated mark, a shimmering verb and an optional plain detail."""
    return f"{_spin_glyph(frame)} {_shimmer(verb, frame)}" + (f" {detail}" if detail else "")



class _Spinner:
    """Repaints a loading line on a timer owned by `owner`; `paint` receives the frame number."""

    def __init__(self, owner: Any, paint: Any) -> None:
        self._owner, self._paint = owner, paint
        self._timer: Any = None
        self._frame = 0

    @property
    def running(self) -> bool:
        return self._timer is not None

    def start(self) -> None:
        self.stop()
        self._tick()
        self._timer = self._owner.set_interval(0.12, self._tick)

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        self._frame += 1
        self._paint(self._frame)


def _fmt_clock(secs: int) -> str:
    """`3h59m` above an hour, `4m05s` below."""
    if secs >= 3600:
        return f"{secs // 3600}h{secs % 3600 // 60:02d}m"
    return f"{secs // 60}m{secs % 60:02d}s"


def _breath(step: int, period: int = 16) -> float:
    """0..1..0 smooth cycle (cosine), `period` steps long."""
    return (1 - math.cos(2 * math.pi * (step % period) / period)) / 2


def _fade_star(step: int, base: str = "#2f7d53", hi: str = "#d6ffe6") -> str:
    """The auto-pick star: fades slowly between dim and bright green (nothing else moves)."""
    color = blend_rgb(Color.parse(base).get_truecolor(), Color.parse(hi).get_truecolor(), _breath(step)).hex
    return f"[bold {color}]★[/]"


_IMAGE_COL = 28  # width of the IMAGE column (shown when docker_image is "auto")
_PROVIDER_CHOICES = " | ".join(PROVIDERS)
_STAR_TOKEN = "\x00STAR\x00"  # placeholder in cached row templates for _animate_rows()


def _fallback_gpu(name: str) -> str:
    """Modal's T4 where the provider has it; marketplaces without it stay on automatic."""
    return "T4" if "T4" in PROVIDERS[name].info.gpu_tiers else ""


def _gpu_timeout_fields(name: str, cfg: dict[str, Any]) -> tuple[Static, Horizontal]:
    """Shared "Default GPU / Timeout" row for a provider's settings section."""
    return (
        Static("Default GPU / Timeout", classes="field-label"),
        Horizontal(
            Input(value=str(cfg.get("default_gpu", _fallback_gpu(name))), placeholder="GPU (e.g. T4, L4)", id=f"{name}-gpu"),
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
        self._fallback_providers = [name for name in PROVIDERS if PROVIDERS[name].info.supports_gpu_fallback]
        self._fallback_modes: dict[str, str] = {}
        self._fallback_orders: dict[str, list[str]] = {}
        self._fallback_invalid: dict[str, tuple[str, ...]] = {}
        for name in self._fallback_providers:
            mode, saved_gpus, invalid = parse_gpu_fallback(configured_gpu_fallback(name), name)
            self._fallback_modes[name] = mode
            self._fallback_orders[name] = list(saved_gpus)
            self._fallback_invalid[name] = invalid
        # Backwards-compatible attributes for the Colab fallback widgets.
        self._colab_fb_mode = self._fallback_modes.get("colab", "auto")
        self._colab_fallback_order = list(self._fallback_orders.get("colab", []))
        self._colab_fb_invalid = self._fallback_invalid.get("colab", ())

    @staticmethod
    def _choice_for(image: str) -> str:
        return image if image in {i for _, i in DOCKER_IMAGE_PRESETS} else _CUSTOM_IMAGE

    @staticmethod
    def _image_options() -> list[tuple[str, str]]:
        return [*DOCKER_IMAGE_PRESETS, ("Custom image…", _CUSTOM_IMAGE)]

    def compose(self) -> ComposeResult:
        provider_sections: list[Any] = []
        for name in PROVIDERS:
            cfg = load_provider_config(name)
            badge = get_provider_status(name).badge.replace("[", r"\[")
            provider_sections.append(Static(f"[bold]{name.upper()}[/]  {badge}", classes="section-title"))
            provider_sections.extend(_gpu_timeout_fields(name, cfg))
            if PROVIDERS[name].info.supports_gpu_fallback:
                info = PROVIDERS[name].info
                mode = self._fallback_modes[name]
                order = self._fallback_orders[name]
                env_fb = os.environ.get(GPU_FALLBACK_ENV_VAR, "").strip()
                fb_notes: list[str] = []
                if env_fb:
                    fb_notes.append(f"[#d4a72c]⚠ {GPU_FALLBACK_ENV_VAR}={rich_escape(env_fb)} overrides this saved setting[/]")
                if self._fallback_invalid[name]:
                    fb_notes.append(
                        f"[#d4a72c]⚠ Unknown GPU(s) in config ignored: {rich_escape(', '.join(self._fallback_invalid[name]))}[/]"
                    )
                tiers = info.gpu_tiers
                choices = gpu_fallback_choices(name)
                selections = [
                    Selection(
                        f"{machine_label(name, gpu)}  ({tiers[gpu].get('cu_per_hour', 0):g} CU/h)"
                        if info.cost_unit == "cu"
                        else f"{machine_label(name, gpu)}  ({tier_price(tiers[gpu])})",
                        gpu,
                        gpu in order,
                    )
                    for gpu in choices
                ]
                provider_sections.extend([
                    Static(
                        "GPU fallback when out of capacity"
                        + (f"  {'  '.join(fb_notes)}" if fb_notes else ""),
                        classes="field-label",
                    ),
                    Select(
                        [
                            ("Auto (every other GPU that fits, cheapest first)", "auto"),
                            ("None (disable fallback)", "none"),
                            ("Custom (pick GPUs in order below)", "custom"),
                        ],
                        value=mode,
                        allow_blank=False,
                        id=f"{name}-fallback-mode",
                    ),
                    Static(
                        "[dim]Space/Enter toggles; the order you select is the order tried.[/]",
                        id=f"{name}-fallback-hint",
                    ),
                    SelectionList(*selections, id=f"{name}-fallback-select"),
                    Static("", id=f"{name}-fallback-order"),
                ])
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
            Static("Trending: min likes / min downloads (0 or any = no filter)", classes="field-label"),
            Horizontal(
                Input(value=str(get_min_likes()), placeholder="e.g. 0, 10, 100", id="min-likes"),
                Input(value=str(get_min_downloads()), placeholder="e.g. 0, 1k, 10k", id="min-downloads"),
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
            *provider_sections,
            classes="panel",
        )
        yield Footer()

    def on_mount(self) -> None:
        self._sync_custom_fields(self._image_choice == _CUSTOM_IMAGE)
        for name in self._fallback_providers:
            self._sync_fallback_fields(name, self._fallback_modes[name] == "custom")
            self._update_fallback_order_label(name)

    def _sync_custom_fields(self, is_custom: bool) -> None:
        for widget_id in ("#docker-custom", "#engine-hint", "#engine-cmd", "#engine-health"):
            self.query_one(widget_id).display = is_custom

    def _sync_fallback_fields(self, name: str, is_custom: bool) -> None:
        for suffix in ("hint", "select", "order"):
            widget_id = f"#{name}-fallback-{suffix}"
            if self.query(widget_id):
                self.query_one(widget_id).display = is_custom

    def _update_fallback_order_label(self, name: str) -> None:
        widget_id = f"#{name}-fallback-order"
        if not self.query(widget_id):
            return
        order = self._fallback_orders.get(name, [])
        if order:
            labels = " → ".join(machine_label(name, g) for g in order)
            text = f"  [dim]Order:[/] {labels}"
        else:
            text = "  [#d4a72c]Order: none selected[/]"
        self.query_one(widget_id, Static).update(text)

    def _sync_fallback_alias(self, name: str) -> None:
        if name == "colab":
            self._colab_fb_mode = self._fallback_modes["colab"]
            self._colab_fallback_order = self._fallback_orders["colab"]
            self._colab_fb_invalid = self._fallback_invalid["colab"]

    def on_selection_list_selected_changed(self, event: SelectionList.SelectedChanged) -> None:
        widget_id = event.selection_list.id or ""
        if not widget_id.endswith("-fallback-select"):
            return
        name = widget_id.removesuffix("-fallback-select")
        if name not in self._fallback_orders:
            return
        current = set(event.selection_list.selected)
        order = [g for g in self._fallback_orders[name] if g in current]
        for g in event.selection_list.selected:
            if g not in order:
                order.append(g)
        self._fallback_orders[name] = order
        self._sync_fallback_alias(name)
        self._update_fallback_order_label(name)

    def on_select_changed(self, event: Select.Changed) -> None:
        widget_id = event.select.id or ""
        if widget_id.endswith("-fallback-mode"):
            name = widget_id.removesuffix("-fallback-mode")
            if name in self._fallback_modes:
                self._fallback_modes[name] = str(event.value)
                self._sync_fallback_alias(name)
                self._sync_fallback_fields(name, self._fallback_modes[name] == "custom")
            return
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
        min_likes = parse_count_arg(self.query_one("#min-likes", Input).value or "0")
        min_downloads = parse_count_arg(self.query_one("#min-downloads", Input).value or "0")
        if min_likes is None or min_downloads is None:
            self.notify("Min likes/downloads must be non-negative counts (e.g. 0, any, 100, 10k).", severity="error")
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
        fallback_values: dict[str, str] = {}
        for name in self._fallback_providers:
            mode_widget = f"#{name}-fallback-mode"
            fb_mode = (
                str(self.query_one(mode_widget, Select).value)
                if self.query(mode_widget)
                else self._fallback_modes.get(name, "auto")
            )
            if fb_mode == "custom":
                order = self._fallback_orders.get(name, [])
                _m, valid_gpus, invalid_gpus = parse_gpu_fallback(format_gpu_fallback("custom", order), name)
                label = name.capitalize()
                if invalid_gpus:
                    self.notify(f"Unknown {label} fallback GPU(s): {', '.join(invalid_gpus)}.", severity="error")
                    return
                if not valid_gpus:
                    self.notify(f"Select at least one GPU for custom {label} fallback, or choose None.", severity="error")
                    return
                fallback_values[name] = format_gpu_fallback("custom", valid_gpus)
            elif fb_mode in ("auto", "none"):
                fallback_values[name] = fb_mode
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
            min_likes=min_likes,
            min_downloads=min_downloads,
            gpu_fallback=fallback_values.get("colab"),
        )
        prev_page = self.app._page_size  # type: ignore[attr-defined]
        prev_age = self.app._max_age_days  # type: ignore[attr-defined]
        prev_likes = self.app._min_likes  # type: ignore[attr-defined]
        prev_downloads = self.app._min_downloads  # type: ignore[attr-defined]
        prev_max_b = self.app._max_params_b  # type: ignore[attr-defined]
        fetch_changed = (
            page_size != prev_page
            or max_age != prev_age
            or min_likes != prev_likes
            or min_downloads != prev_downloads
            or max_params_b != prev_max_b
        )
        self.app._page_size = page_size  # type: ignore[attr-defined]
        self.app._max_age_days = max_age  # type: ignore[attr-defined]
        self.app._min_likes = min_likes  # type: ignore[attr-defined]
        self.app._min_downloads = min_downloads  # type: ignore[attr-defined]
        self.app._max_params_b = max_params_b  # type: ignore[attr-defined]
        if page_size != prev_page:
            self.app._trending_limit = self.app._load_step()  # type: ignore[attr-defined]
        for name in PROVIDERS:
            cfg = load_provider_config(name)
            cfg.update({
                "default_gpu": self.query_one(f"#{name}-gpu", Input).value.strip() or _fallback_gpu(name),
                "default_timeout": self.query_one(f"#{name}-timeout", Input).value.strip() or "4h",
            })
            if name in fallback_values:
                cfg["gpu_fallback"] = fallback_values[name]
            save_provider_config(name, cfg)
        self.app._set_active_provider(default_provider or self.active_provider)  # type: ignore[attr-defined]
        self.notify("Settings saved.")
        self.app.pop_screen()
        if fetch_changed:
            self.app.action_load_trending(silent=True)  # type: ignore[attr-defined]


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
                Input(value=str(self.preset.get("cache", DEFAULT_PRESET_CACHE)), placeholder="KV cache (auto)", id="cache"),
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
            "cache": self.query_one("#cache", Input).value.strip() or DEFAULT_PRESET_CACHE,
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
        tiers = PROVIDERS[self.provider_name].info.gpu_tiers
        gpu = cur["gpu"]
        if gpu not in tiers:
            valid = ", ".join(tiers)
            self.notify(f"Unknown GPU '{gpu}' for {self.provider_name}. Options: {valid}", severity="error")
            return
        try:
            parse_duration(cur["timeout"])
        except ValueError:
            self.notify(f"Invalid timeout '{cur['timeout']}' (use e.g. 30m, 2h, 4h).", severity="error")
            return
        if cur["model_id"] != str(self.preset.get("model_id", "")).strip():
            final: dict[str, Any] = dict(cur)
            if self.preset.get("provider"):
                final["provider"] = self.preset["provider"]
        else:
            final = {**self.preset, **cur}
        app = self.app

        def _done(ok: bool | None) -> None:
            if ok:
                app._launch_in_tab(str(final.get("provider") or self.provider_name), final)  # type: ignore[attr-defined]

        app.pop_screen()
        app.push_screen(ConfirmScreen(self.provider_name, final), _done)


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
            self._ui(self._write, output)
        except Exception as exc:
            self._ui(self._write, f"[error: {exc}]")

    def _ui(self, fn: Any, *args: Any) -> None:
        try:
            self.app.call_from_thread(fn, *args)
        except Exception:
            pass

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
        Binding("u", "update", "Update CLI"),
    ]

    def __init__(self, provider_name: str) -> None:
        super().__init__()
        self.provider_name = provider_name
        self._url = ""
        self._proc: subprocess.Popen[str] | None = None
        self._after_install = False
        self._after_update = False
        self._spinner = _Spinner(self, self._paint_waiting)
        self._waiting = ("", "")  # verb and detail of the line being animated

    def _start_spin(self, verb: str, detail: str) -> None:
        self._waiting = (verb, detail)
        self._spinner.start()

    def _paint_waiting(self, frame: int) -> None:
        verb, detail = self._waiting
        self.query_one("#login-url", Static).update("  " + _loading(verb, frame, detail))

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
        if not st.needs_cli:
            if not st.authenticated:
                self.notify("API key required — press k to set it.", severity="warning")
        elif not st.cli_found:
            self.notify(f"{self.provider_name} CLI not found — press i to install.", severity="warning")
        elif not st.ready:
            self.action_login()

    def _refresh_status(self, note: str = "") -> None:
        st = get_provider_status(self.provider_name)
        if st.ready:
            head = f"[#3fa36a]● connected[/]  via {self.provider_name} SDK login"
        elif not st.needs_cli:
            head = "[#d4a72c]○ API key required[/]  press [bold]k[/] to set it"
        elif not st.cli_found:
            head = f"[#d4574c]✗ CLI missing[/]  press [bold]i[/] to run: {st.install_hint}"
        else:
            head = "[#d4a72c]○ login required[/]  — a browser link will appear below"
        update = self.app._cli_updates.get(self.provider_name)  # type: ignore[attr-defined]
        if update:
            note += f"\n  [#d4a72c]⬆ {update.current} → {update.latest}[/]  press [bold]u[/] to run: {update.command}"
        keys = "[dim]u update CLI · i install CLI · l re-login · o open link · k server API key (optional) · Esc back[/]"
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
        self._start_spin("Installing…", f"[dim]{self.provider_name} CLI[/]")
        threading.Thread(target=self._run, args=(argv,), daemon=True).start()

    def action_update(self) -> None:
        update = self.app._cli_updates.get(self.provider_name)  # type: ignore[attr-defined]
        if not update:
            self.notify("No CLI update available.")
            return
        if self._proc is not None and self._proc.poll() is None:
            return
        self.query_one("#login-log", Log).write_line(f"$ {update.command}")
        self._after_update = True
        self._start_spin("Updating…", f"[dim]{self.provider_name} CLI[/]")
        threading.Thread(target=self._run, args=(list(update.argv),), daemon=True).start()

    def action_login(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not PROVIDERS[self.provider_name].info.requires_cli:
            self.action_api_key()
            return
        if not get_provider_status(self.provider_name).cli_found:
            self.notify("CLI not installed — press i to install.", severity="error")
            return
        argv = list(PROVIDERS[self.provider_name].info.login_cmd)
        argv[0] = PROVIDERS[self.provider_name].info.find_cli() or argv[0]
        self.query_one("#login-log", Log).write_line(f"$ {' '.join(argv)}")
        self._start_spin("Connecting…", "[dim]waiting for the login link[/]")
        threading.Thread(target=self._run, args=(argv,), daemon=True).start()

    def _run(self, argv: list[str]) -> None:
        try:
            self._proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                self._ui(self._line, line.rstrip("\n"))
            rc = self._proc.wait()
        except Exception as exc:
            self._ui(self._line, f"[error: {exc}]")
            rc = -1
        self._ui(self._done, rc)

    def _ui(self, fn: Any, *args: Any) -> None:
        try:
            self.app.call_from_thread(fn, *args)
        except Exception:
            pass

    def _line(self, line: str) -> None:
        self.query_one("#login-log", Log).write_line(line)
        m = _ANY_URL_RE.search(line)
        if m and not self._url and "update" not in line.lower():
            self._url = m.group(0).rstrip(".,)")
            self._spinner.stop()
            self.query_one("#login-url", Static).update(
                f"  [bold]Open this link to sign in:[/]\n  [underline #3fa36a]{self._url}[/]  [dim](press o)[/]"
            )

    def _done(self, rc: int) -> None:
        self._spinner.stop()
        self._url = ""
        invalidate = getattr(PROVIDERS[self.provider_name], "invalidate", None)
        if invalidate:
            invalidate()
        if self._after_update:
            self._after_update = False
            if rc == 0:
                self.app._cli_updates.pop(self.provider_name, None)  # type: ignore[attr-defined]
                self.query_one("#login-url", Static).update("  [#3fa36a]✓ CLI updated[/]")
            else:
                self.query_one("#login-url", Static).update(f"  [#d4574c]✗ update failed (exit {rc})[/]  [dim]press u to retry[/]")
            self._refresh_status()
            return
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
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

            def _reap() -> None:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=2)

            threading.Thread(target=_reap, daemon=True).start()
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
        account_key = PROVIDERS[self.provider_name].info.account_key_in_config
        hint = "" if st.ready else rf"\n  [#d4a72c]○ not ready:[/] {st.install_hint}\n"
        has_key = "[#3fa36a]key saved[/] — leave empty to keep, enter new to replace" if cfg.get("api_key") else "no key saved yet"
        title = (
            f"[bold]{self.provider_name} API key[/]  [dim](required for API calls; stored 0600 in local config)[/]"
            if account_key
            else f"[bold]Server API key for {self.provider_name}[/]  [dim](optional — protects your deployed endpoint, not your login)[/]"
        )
        yield _bar(f"[bold]Connect[/]  [dim]›[/]  {self.provider_name}")
        yield Vertical(
            Static(title),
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
        if key:
            self.app.refresh_balances()  # type: ignore[attr-defined]
            self.app._render_view()  # type: ignore[attr-defined]
            if isinstance(self.app.screen, LoginScreen):
                self.app.screen._refresh_status()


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
            elif not st.needs_cli:
                tail = "API key required · press Enter"
            else:
                tail = f"login required · {st.install_hint}" if not st.cli_found else "login required"
            update = self.app._cli_updates.get(st.name)  # type: ignore[attr-defined]
            if update:
                tail += f"  [#d4a72c]⬆ {update.latest}: {update.command}[/]"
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
            name = str(event.option_id)
            provider = PROVIDERS.get(name)
            if provider is not None and provider.info.account_key_in_config:
                self.app.push_screen(ApiKeyScreen(name))
            else:
                self.app.push_screen(LoginScreen(name))


_FIELD_NAMES = ("GPU", "KV", "CTX", "PROVIDER")  # the Confirm's controls
_TOP_FIELDS = (*_FIELD_NAMES, "ORDER", "AUTO-STOP")  # top bar: run and sort controls
_FILTER_FIELDS = ("DFLASH", "AGE", "LIKES", "DOWNLOADS")  # filter bar: listing filters on one line
_MAIN_FIELDS = (*_TOP_FIELDS, *_FILTER_FIELDS)
_TOP_FIELD_COUNT = len(_TOP_FIELDS)
_SHORT_NAMES = ("GPU", "KV", "CTX", "PROV", "ORD", "STOP", "DFL", "AGE", "LIKES", "DL")
_FILTER_SHORT_NAMES = _SHORT_NAMES[_TOP_FIELD_COUNT:]
_ORDERS = ("trending", "size_asc", "size_desc", "cost", "quants", "likes", "downloads")
_ORDER_LABELS = {
    "trending": "trending",
    "size_asc": "size ↑",
    "size_desc": "size ↓",
    "cost": "cost ↑",
    "quants": "quants ↓",
    "likes": "likes ↓",
    "downloads": "downloads ↓",
}
_ORDER_SHORT = {
    "trending": "trend",
    "size_asc": "size↑",
    "size_desc": "size↓",
    "cost": "cost",
    "quants": "quants",
    "likes": "likes↓",
    "downloads": "dl↓",
}


_CONFIRM_TITLE = "[bold #3fa36a]Launch this model?[/]"
_CONFIRM_FIELDS = (*_FIELD_NAMES, "AUTO-STOP", "IMAGE")
# Emoji that are two cells wide by default (no variation selector), so columns stay aligned in any terminal.
_ICONS = {"GPU": "🟢", "KV": "🧠", "CTX": "📏", "PROVIDER": "🌐", "IMAGE": "🐳", "AUTO-STOP": "⏳"}


def _field_cells(
    values: tuple[str, ...], active: int, short: bool = False, widths: tuple[int, ...] = (), icons: bool = False,
    tight: bool = False, names: tuple[str, ...] = (),
) -> str:
    """Independent controls; only the active one wears the `◀ value ▶` arrows (Shift+Tab moves them).
    With `widths` every control keeps its column whatever its value or whether it is the active one."""
    cells = []
    if not names:
        names = (_SHORT_NAMES if short else _MAIN_FIELDS)[: len(values)]
    if icons:
        names = tuple(f"{_ICONS[name]} {name}" for name in names)
    for i, (name, value) in enumerate(zip(names, values, strict=True)):
        if widths:
            text = value.ljust(widths[i])
            cells.append(
                f"[bold]{name}[/] [#3fa36a]◀[/] [reverse bold] {text} [/] [#3fa36a]▶[/]" if i == active
                else f"[dim]{name}[/]    {text}   "
            )
            continue
        if i == active:
            body = f"[reverse bold]{value}[/]" if short else f"[reverse bold] {value} [/]"
            cells.append(f"[bold]{name}[/][#3fa36a]◀[/]{body}[#3fa36a]▶[/]" if short else f"[bold]{name}[/] [#3fa36a]◀[/] {body} [#3fa36a]▶[/]")
        else:
            cells.append(f"[dim]{name}[/] {value}")
    gap = "    "
    if tight:
        gap = " "
    elif short or widths:
        gap = "  "
    return gap.join(cells)


def _copy_text(app: Any, text: str) -> None:
    """Clipboard copy that works in terminals without OSC 52 (macOS Terminal.app, most multiplexers): the native
    tool first (in a thread: a hung `pbcopy` must never freeze the UI), then Textual's OSC 52 sequence."""
    import shutil as _shutil

    def native() -> None:
        for tool in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            if _shutil.which(tool[0]):
                try:
                    subprocess.run(tool, input=text, text=True, check=True, timeout=3)
                    return
                except Exception:
                    continue

    threading.Thread(target=native, daemon=True).start()
    try:
        app.copy_to_clipboard(text)
    except Exception:
        pass


def _step_machine(provider: str, current: str, step: int) -> str:
    """Next/previous machine of `provider` (smallest first, wraps), starting from `current`."""
    choices = machine_choices(provider)
    if not choices:
        return current
    idx = choices.index(current) if current in choices else (-1 if step > 0 else 0)
    return choices[(idx + step) % len(choices)]


def _gpu_cell_text(provider: str, gpu: str) -> str:
    """The picker's only control: `GPU ◀ A100 40G ▶` (arrows appear where something is editable)."""
    return f"[bold]GPU[/] [#3fa36a]◀[/] [reverse bold] {machine_label(provider, gpu)} [/] [#3fa36a]▶[/]"


class FilePickerScreen(ModalScreen[dict]):
    """Pick the GGUF file (quant) of a model, and optionally its DFlash-2 drafter. Fit is judged on the chosen machine."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("left", "gpu_prev", "GPU ◀", show=False),
        Binding("right", "gpu_next", "GPU ▶", show=False),
        Binding("enter", "choose", "Select", show=False, priority=True),
    ]
    DEFAULT_CSS = """
    FilePickerScreen { align: center middle; background: #000000 60%; }
    #file-box {
        width: 92%; max-width: 100; height: auto; max-height: 92%; padding: 1 2;
        border: round #2e7d4f; background: #111513;
    }
    #file-list { height: auto; max-height: 16; }
    #file-note { color: #8fa396; }
    """

    def __init__(self, provider: str, preset: dict[str, Any]) -> None:
        super().__init__()
        self.provider = provider
        self.preset = preset
        self._drafter: Any = None
        self._files: Any = None
        self._spinner = _Spinner(self, self._paint_fetching)

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(self._title(), id="file-title"),
            Static("  [dim]loading file list…[/]", id="file-note"),
            OptionList(id="file-list"),
            Checkbox("", value=True, id="dflash-box"),
            Static("\n  [dim]↑↓ file · Tab drafter (Space toggles) · Enter select · Esc cancel[/]"),
            id="file-box",
        )

    def _title(self) -> str:
        gpu = str(self.preset.get("gpu", ""))
        return (
            f"[bold #3fa36a]Choose file[/]  [dim]·[/]  {self.preset.get('model_id', '')}\n"
            f"  {_gpu_cell_text(self.provider, gpu)}  [dim]◀ ▶ GPU · ctx {fmt_ctx(effective_ctx(self.preset))}[/]"
        )

    def _change_gpu(self, step: int) -> None:
        self.preset["gpu"] = _step_machine(self.provider, str(self.preset.get("gpu", "")), step)
        self.query_one("#file-title", Static).update(self._title())
        if self._files is not None:
            self._fill()

    def action_gpu_next(self) -> None:
        self._change_gpu(1)

    def action_gpu_prev(self) -> None:
        self._change_gpu(-1)

    def on_mount(self) -> None:
        self.query_one("#dflash-box", Checkbox).display = False
        self.query_one("#file-list", OptionList).display = False
        repo = str(self.preset.get("model_id", ""))
        files = cached_repo_files(repo)
        if files is not None:
            self._populate(files)
        else:
            self._spinner.start()
            self.run_worker(lambda: self._fetch(repo), thread=True, exclusive=True, group="file-list")

    def _paint_fetching(self, frame: int) -> None:
        self.query_one("#file-note", Static).update(
            "  " + _loading("Fetching…", frame, "[dim]file list and sizes from Hugging Face[/]")
        )

    def on_unmount(self) -> None:
        self._spinner.stop()

    def _fetch(self, repo: str) -> None:
        files = load_repo_files(repo, get_hf_token() or None)
        try:
            self.app.call_from_thread(self._populate, files)
        except Exception:  # screen/app already closed
            pass

    def _populate(self, files: Any) -> None:
        self._spinner.stop()
        if files is None or not files.models:
            self.notify("Could not list the files of this repo; using the automatic choice.", severity="warning")
            self.dismiss({})
            return
        self._files = files
        drafters = [d for d in files.drafters if "dflash" in d.filename.lower()]
        if drafters:
            from src.gguf_files import default_drafter_index

            self._drafter = drafters[default_drafter_index(drafters)]
            box = self.query_one("#dflash-box", Checkbox)
            box.label = f"DFlash-2 drafter {self._drafter.quant} · {self._drafter.size_gb:.1f} GB — text only (no vision), mainline llama.cpp"
            box.display = True
        self._fill(first=True)  # after the drafter is known: it is on by default and changes image, cache and size
        self.query_one("#file-list", OptionList).focus()

    def _fill(self, first: bool = False) -> None:
        files = self._files
        gpu = str(self.preset.get("gpu", ""))
        ctx = effective_ctx(self.preset)
        dflash_on = self._drafter is not None and self.query_one("#dflash-box", Checkbox).value
        view = {**self.preset, "dflash_file": self._drafter.filename} if dflash_on else self.preset  # DFlash => mainline image
        allowed = kv_cache_types_for_image(preset_image(view, get_active_engine().name, self.provider))
        extra_gb = float(self._drafter.size_gb or 0) if dflash_on else 0.0
        cache_arg = file_cache_arg(self.preset, allowed, bool(get_active_engine().kv_cache_types))  # same type Confirm/CLI use
        options = file_options(files, self.provider, gpu, ctx, cache_arg, allowed, extra_gb)
        from src.sizing import cache_ladder

        first_cache = cache_ladder(allowed)[0]
        quant_counts: dict[str, int] = {}
        for o in options:
            quant_counts[o.quant] = quant_counts.get(o.quant, 0) + 1
        ol = self.query_one("#file-list", OptionList)
        previous = ol.get_option_at_index(ol.highlighted).id if (not first and ol.highlighted is not None and ol.option_count) else None
        ol.clear_options()
        tags = {"fits": "[#3fa36a]fits[/]", "tight": "[#d4a72c]tight[/]", "too_big": "[#d4574c]too big[/]", "unknown": "[dim]size ?[/]"}
        highlight = 0
        for i, o in enumerate(options):
            name = rich_escape(o.quant or o.filename)
            extra = f" [dim]{rich_escape(self._short(files, o.filename))}[/]" if quant_counts.get(o.quant, 0) > 1 else ""
            star = "[#3fa36a]★[/]" if o.recommended else " "
            size = f"{o.size_gb:>6.1f} GB" if o.size_gb else "   size ?"
            kv = f" [dim]{o.cache}[/]" if o.cache and o.cache != first_cache and o.status in ("fits", "tight") else ""
            ol.add_option(Option(f"{star} {name:<14.14s} {size}  {tags[o.status]}{kv}{' ' * max(0, 8 - len(o.status))}{extra}", id=o.filename))
            if previous is not None and o.filename == previous:
                highlight = i  # keep the user's file when only the GPU changed
            elif previous is None and o.recommended:
                highlight = i
        ol.highlighted = highlight
        ol.display = True
        note = f"  {len(options)} files"
        if any(o.recommended for o in options):
            note += "  [dim]· ★ best quality that fits comfortably[/]"
        elif options and not any(o.status in ("fits", "tight") for o in options):
            note += f"  [#d4574c]· none fits {machine_label(self.provider, gpu)}: change GPU (◀ ▶)[/]"
        if effective_ctx(self.preset) > 65536:
            note += "\n  [dim]fit judged at ctx 64k; Confirm lowers a larger default to fit[/]"
        if files.has_mmproj:
            note += "\n  [dim]vision is off with a chosen file (no mmproj)[/]"
        if files.dims is None and not files.ctx_len:
            note += "\n  [#d4a72c]⚠ no text-model metadata in this repo: it may not be an LLM[/]"
        self.query_one("#file-note", Static).update(note)

    @staticmethod
    def _short(files: Any, filename: str) -> str:
        for c in files.models:
            if c.filename == filename:
                return c.short[:30]
        return ""

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "dflash-box" and self._files is not None:
            event.stop()
            self._fill()  # the drafter changes the image (no TurboQuant) and adds its size

    def action_choose(self) -> None:
        """Enter while the DFlash checkbox has focus: select the highlighted file (the list handles Enter itself)."""
        ol = self.query_one("#file-list", OptionList)
        if ol.display and ol.highlighted is not None and ol.option_count:
            self._select(str(ol.get_option_at_index(ol.highlighted).id))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self._select(str(event.option_id))

    def _select(self, filename: str) -> None:
        chosen = next((c for c in (self._files.models if self._files else []) if c.filename == filename), None)
        result: dict[str, Any] = {"gguf_filename": filename, "gpu": str(self.preset.get("gpu", ""))}
        if chosen is not None and chosen.size_gb:
            result["file_gb"] = chosen.size_gb  # exact size: the confirmation judges fit on it, not on a parameter estimate
        if self._drafter is not None and self.query_one("#dflash-box", Checkbox).value:
            result["dflash_file"] = self._drafter.filename
            if self._drafter.size_gb:
                result["dflash_gb"] = self._drafter.size_gb
        self.dismiss(result)

    def action_cancel(self) -> None:
        self.dismiss(None)  # type: ignore[arg-type]


class ConfirmScreen(ModalScreen[bool]):
    """Confirm before spawning a (billable) run."""

    BINDINGS = [
        Binding("y", "confirm(True)", "Yes"),
        Binding("enter", "confirm(True)", "Launch"),
        Binding("n", "confirm(False)", "No"),
        Binding("escape", "confirm(False)", "Cancel"),
        Binding("left", "field_prev_value", "◀", show=False),
        Binding("right", "field_next_value", "▶", show=False),
        Binding("shift+tab,tab,ctrl+tab", "field_next", "Next control", show=False, priority=True),
        Binding("ctrl+shift+tab", "field_prev", "Previous control", show=False, priority=True),
        Binding("up", "ctx_up", "Context ▲", show=False),
        Binding("down", "ctx_down", "Context ▼", show=False),
        Binding("c", "cycle_profile", "KV profile", show=False),
        Binding("C", "cycle_cache", "KV type", show=False),
        Binding("i", "cycle_image", "Image", show=False),
    ]
    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; background: #000000 60%; }
    #confirm-box {
        width: 92%; max-width: 120; height: auto; padding: 1 2;
        border: round #2e7d4f; background: #111513;
    }
    #confirm-image { min-height: 5; }  /* room for the warnings: the box must not jump while values change */
    """

    def __init__(self, provider: str, preset: dict[str, Any], check_arch: bool = True) -> None:
        super().__init__()
        self.provider = provider
        self.preset = preset
        self._check_arch = check_arch
        self._image_text = ""
        self._arch_note = ""
        self._arch_blocked = False
        self._blocking = False  # red state: launching needs a second, deliberate confirmation
        self._vram_blocked = False  # ...and only a real VRAM overflow needs `--force` for the CLI
        self._armed = False
        self._field = 0  # which control ◀ ▶ edit: GPU | KV | CTX | PROVIDER (Shift+Tab moves)
        self._arch_seq = 0
        self._checking = _Spinner(self, self._paint_checking)
        self._ctx_auto = not preset.get("ctx_size")  # the user has not chosen a context: it may be lowered to fit
        self._base_ctx = effective_ctx(preset)
        self._lowered_from = 0
        self._fit_context()

    def _image(self) -> str:
        return preset_image(self.preset, get_active_engine().name, self.provider)

    def _need(self, ctx: int, gpu: str | None = None) -> tuple[float | None, str]:
        engine = get_active_engine()
        return need_on(self.preset, self.provider, gpu or str(self.preset.get("gpu", "")), ctx, engine.name, bool(engine.kv_cache_types))

    def _load(self, ctx: int) -> float | None:
        tier = PROVIDERS[self.provider].info.gpu_tiers.get(str(self.preset.get("gpu", "")))
        need, _ = self._need(ctx)
        return vram_load(need, tier["vram"]) if tier and need is not None else None

    def _fits(self, ctx: int) -> bool:
        load = self._load(ctx)
        return load is None or load <= 1.0

    def _fit_context(self) -> None:
        """While the user has not picked a context, use the same automatic one as the list (see `auto_context`)."""
        if not self._ctx_auto:
            return
        self.preset.pop("ctx_size", None)
        engine = get_active_engine()
        chosen = auto_context(self.preset, self.provider, str(self.preset.get("gpu", "")), self._base_ctx, engine.name, bool(engine.kv_cache_types))
        limit = model_ctx_limit(self.preset)
        base = min(self._base_ctx, limit) if limit else self._base_ctx
        self._lowered_from = base if chosen < base else 0
        if chosen != self._base_ctx or self._lowered_from:
            self.preset["ctx_size"] = chosen

    _PROFILE_ORDER = KV_PROFILE_ORDER

    def _cache_options(self) -> list[str]:
        """"auto" plus every KV cache type the image/runner supports (TurboQuant ones only where available)."""
        return ["auto", *kv_cache_types_for_image(self._image())]

    def _cache_text(self, cache: str, image: str) -> str:
        """One line: what the KV choice resolves to on this image."""
        if not get_active_engine().kv_cache_types:
            return "  [dim]KV cache: managed by the engine[/]"
        requested = str(self.preset.get("cache") or DEFAULT_PRESET_CACHE)
        profile = str(self.preset.get("kv_profile") or "")
        if requested in ("auto", "") and profile in KV_PROFILES:
            return f"  KV [bold]{KV_PROFILES[profile][0]}[/] → {cache}"
        if requested in ("auto", ""):
            note = "" if cache == coerce_cache_type("auto", image) else "  [dim](lowered to fit)[/]"
            return f"  KV auto → {cache}{note}"
        runs = "" if cache == requested else f"  [#d4a72c]this image has no {requested}: runs {cache}[/]"
        return f"  KV [bold]{requested}[/] [dim]exact type[/]{runs}"

    def _after_kv_change(self) -> None:
        self._fit_context()  # a milder/harsher cache changes which context still fits
        self._refresh()

    def action_cycle_profile(self) -> None:
        """c: auto -> quality -> balanced -> low memory -> max compression -> auto. The profile resolves against the image."""
        self._change_profile(1)

    def action_cycle_cache(self) -> None:
        """C (shift+c): pick an exact KV cache type of the image instead of a profile."""
        if not get_active_engine().kv_cache_types:
            return
        options = self._cache_options()
        current = str(self.preset.get("cache") or "auto")
        nxt = options[(options.index(current) + 1) % len(options)] if current in options else options[0]
        self.preset["cache"] = nxt
        self.preset.pop("kv_profile", None)
        self._after_kv_change()

    def _ctx_line(self, ctx: int) -> str:
        """Context slider: one notch per step up to the model's limit; notches that do not fit the machine are red."""
        limit = model_ctx_limit(self.preset)
        choices = ctx_choices(self.preset)
        marks: list[str] = []
        biggest_fit = biggest_comfort = 0
        for c in choices:
            load = self._load(c)
            fits = load is None or load <= 1.0
            comfy = load is None or load <= FIT_COMFORT
            if fits:
                biggest_fit = c
            if comfy:
                biggest_comfort = c
            if c == ctx:
                marks.append("[bold #3fa36a]●[/]" if comfy else "[bold #d4a72c]●[/]" if fits else "[bold #d4574c]●[/]")
            else:
                marks.append("[#4d5f54]┼[/]" if comfy else "[#a08430]┼[/]" if fits else "[#7a3a35]×[/]")
        track = "[#2e4a38]──[/]".join(marks)
        head = " "
        if limit is None:
            head += " [dim]model limit unknown[/]"
        else:
            head += f" [dim]model limit {fmt_ctx(limit)}[/]" + ("  [#d4a72c]at the limit[/]" if ctx >= limit else "")
        if self._lowered_from and self._ctx_auto:
            head += f"  [#d4a72c]lowered from {fmt_ctx(self._lowered_from)} to fit[/]"
        if biggest_fit == 0:
            fit_note = "[#d4574c]no context fits this machine[/]"
        elif biggest_comfort >= choices[-1]:
            fit_note = "[dim]fits comfortably at every size[/]"
        elif biggest_comfort:
            fit_note = f"[dim]comfortable up to[/] [bold]{fmt_ctx(biggest_comfort)}[/][dim], tight up to {fmt_ctx(biggest_fit)}[/]"
        else:
            fit_note = f"[#d4a72c]tight only: up to {fmt_ctx(biggest_fit)}[/]" + (
                f"[dim] · {fmt_ctx(ctx)} has the lowest load[/]" if self._ctx_auto and ctx < biggest_fit else ""
            )
        return f"{head}\n  [dim]{fmt_ctx(choices[0])}[/] {track} [dim]{fmt_ctx(choices[-1])}[/]   {fit_note}"

    def _refresh(self) -> None:
        summary, image_text = self._texts()
        self.query_one("#confirm-main", Static).update(summary)
        self.query_one("#confirm-image", Static).update(image_text + (f"\n{self._arch_note}" if self._arch_note else ""))
        self._armed = False
        self._paint_hint()

    def _paint_hint(self) -> None:
        keys = "[dim]shift+tab[/] field  [dim]◀▶[/] value  [dim]↑↓[/] context  [dim]c[/] KV  [dim]C[/] exact KV  [dim]i[/] image"
        if self._blocking and self._armed:
            hint = (
                f"  [bold #d4574c]y/Enter again[/] launch anyway at ctx {fmt_ctx(effective_ctx(self.preset))} (forced: likely out of memory)"
                f"   [bold #3fa36a]n/Esc[/] cancel\n  {keys}"
            )
        elif self._blocking:
            hint = f"  [bold #d4574c]y/Enter[/] launch anyway (asks again)   [bold #3fa36a]n/Esc[/] cancel\n  {keys}"
        else:
            hint = f"  [bold #3fa36a]y/Enter[/] launch   [bold #d4574c]n/Esc[/] cancel\n  {keys}"
        self.query_one("#confirm-hint", Static).update(hint)

    def _control_line(self, gpu: str, cache: str, ctx: int) -> str:
        """GPU / KV / CTX / PROVIDER as separate controls; the active one shows its ◀ ▶ arrows."""
        profile = str(self.preset.get("kv_profile") or "")
        requested = str(self.preset.get("cache") or "auto")
        kv = KV_PROFILES[profile][0] if profile in KV_PROFILES and requested == "auto" else requested
        values = (machine_label(self.provider, gpu), kv, fmt_ctx(ctx), self.provider)
        widths = (9, 15, 4, 6) if self.app.size.width >= 115 else (0, 0, 0, 0)
        return "  " + _field_cells(values, self._field, widths=widths, icons=True) + "\n" + self._image_line()

    def _field_usable(self, name: str) -> bool:
        info = PROVIDERS[self.provider].info
        return not ((name == "IMAGE" and not info.uses_docker_image) or (name == "AUTO-STOP" and not info.enforces_timeout))

    def _second_row_cell(self, name: str, value: str, width: int) -> str:
        if _CONFIRM_FIELDS[self._field] == name:
            return f"[bold]{_ICONS[name]} {name}[/] [#3fa36a]◀[/] [reverse bold] {value.ljust(width)} [/] [#3fa36a]▶[/]"
        return f"[dim]{_ICONS[name]} {name}[/]    {value.ljust(width)}   "

    def _timeout_cell(self) -> str:
        if not self._field_usable("AUTO-STOP"):
            return f"[dim]{_ICONS['AUTO-STOP']} AUTO-STOP    set by {self.provider}[/]"
        return self._second_row_cell("AUTO-STOP", str(self.preset.get("timeout") or DEFAULT_PRESET_TIMEOUT), 3)

    def _image_line(self) -> str:
        """Timeout and image share the second row (Colab/Kaggle have no image: llama.cpp runs on the VM)."""
        lead = f"  {self._timeout_cell()}  "
        if not self._field_usable("IMAGE"):
            return f"{lead}[dim]{_ICONS['IMAGE']} IMAGE    none[/]"
        current = str(self.preset.get("image") or "")
        name = next((short for short, image in self._image_options() if image == current), "custom")
        return lead + self._second_row_cell("IMAGE", name, 9)

    def _image_options(self) -> list[tuple[str, str]]:
        return image_choices(get_active_engine().name, bool(self.preset.get("dflash_file")))

    def action_cycle_image(self) -> None:
        self._change_image(1)

    def _change_image(self, step: int) -> None:
        if not PROVIDERS[self.provider].info.uses_docker_image:
            self.notify("Colab and Kaggle do not use a Docker image.", severity="warning")
            return
        images = [image for _, image in self._image_options()]
        if len(images) < 3:  # DFlash-2: automatic and mainline are the same thing
            self.notify("DFlash-2 only runs on the mainline image.", severity="warning")
            return
        current = str(self.preset.get("image") or "")
        chosen = images[(images.index(current) + step) % len(images)] if current in images else ""
        if chosen:
            self.preset["image"] = chosen
        else:
            self.preset.pop("image", None)
        self._fit_context()  # another image means other KV types
        self._start_arch_check()  # ...and other architectures
        self._refresh()

    def action_field_next(self) -> None:
        self._step_field(1)

    def action_field_prev(self) -> None:
        self._step_field(-1)

    def _step_field(self, step: int) -> None:
        self._field = (self._field + step) % len(_CONFIRM_FIELDS)
        while not self._field_usable(_CONFIRM_FIELDS[self._field]):
            self._field = (self._field + step) % len(_CONFIRM_FIELDS)
        self._refresh()

    def action_field_next_value(self) -> None:
        self._change_field(1)

    def action_field_prev_value(self) -> None:
        self._change_field(-1)

    def _change_field(self, step: int) -> None:
        field = _CONFIRM_FIELDS[self._field]
        if field == "AUTO-STOP":
            self.preset["timeout"] = step_timeout(str(self.preset.get("timeout") or DEFAULT_PRESET_TIMEOUT), step, self.provider)
            self._refresh()
        elif field == "IMAGE":
            self._change_image(step)
        elif field == "GPU":
            self._change_gpu(step)
        elif field == "KV":
            self._change_profile(step)
        elif field == "CTX":
            self._change_ctx(step)
        else:
            self._change_provider(step)

    def _change_provider(self, step: int) -> None:
        """Move the run to another connected provider: machine, cache types and context are re-evaluated for it."""
        names = [st.name for st in get_all_provider_statuses() if st.ready]
        if self.provider not in names:
            names.append(self.provider)
        if len(names) < 2:
            self.notify("Only one provider is connected (press c on the list to connect another).", severity="warning")
            return
        new = names[(names.index(self.provider) + step) % len(names)]
        allowed = provider_selection_tiers(new, only_available=False)
        if not allowed:
            self.notify(f"No {PROVIDERS[new].info.display_name} GPU fits the max hourly price.", severity="warning")
            return
        engine = get_active_engine()
        self.provider = new
        self.preset["provider"] = new
        ctx = effective_ctx(self.preset)
        self.preset["gpu"] = effective_machine(
            new, self.preset, ctx, need_fn=lambda g: need_on(self.preset, new, g, ctx, engine.name, bool(engine.kv_cache_types))[0],
        )
        if self.preset["gpu"] not in allowed:  # no machine fits: take the provider's largest allowed
            choices = machine_choices(new)
            self.preset["gpu"] = choices[-1] if choices else self.preset["gpu"]
        self._fit_context()
        self._start_arch_check()  # the image (and what it can load) changed with the provider
        self._refresh()

    def _profile_order(self) -> tuple[str, ...]:
        """Profiles worth offering on this image: one that resolves to the same cache type as an earlier one is
        dropped (on mainline/Colab/Kaggle `max compression` and `low memory` are both q4_0)."""
        allowed = kv_cache_types_for_image(self._image())
        seen: set[str] = set()
        order = ["auto"]
        for name in self._PROFILE_ORDER[1:]:
            cache = profile_cache(name, allowed)
            if cache not in seen:
                seen.add(cache)
                order.append(name)
        return tuple(order)

    def _change_profile(self, step: int) -> None:
        if not get_active_engine().kv_cache_types:
            return
        current = str(self.preset.get("kv_profile") or "auto") if str(self.preset.get("cache") or "auto") == "auto" else "auto"
        order = self._profile_order()
        if current not in order:  # a profile hidden on this image (provider switch): treat it as its twin
            current = next((n for n in order if profile_cache(n, kv_cache_types_for_image(self._image())) == profile_cache(current, kv_cache_types_for_image(self._image()))), "auto") if current in KV_PROFILES else "auto"
        nxt = order[(order.index(current) + step) % len(order)] if current in order else "auto"
        self.preset["cache"] = "auto"
        if nxt == "auto":
            self.preset.pop("kv_profile", None)
        else:
            self.preset["kv_profile"] = nxt
        self._after_kv_change()

    def _change_ctx(self, step: int) -> None:
        self._ctx_auto = False
        self._lowered_from = 0
        self.preset["ctx_size"] = step_ctx(self.preset, step)
        self._refresh()

    def action_ctx_up(self) -> None:
        self._change_ctx(1)

    def action_ctx_down(self) -> None:
        self._change_ctx(-1)

    def _texts(self) -> tuple[str, str]:
        """(summary, image/warnings) for the preset's current machine; re-run when the GPU or context changes."""
        p = self.preset
        gpu, timeout = str(p.get("gpu", "T4")), str(p.get("timeout", "4h"))
        cost = estimate_preset_cost(self.provider, gpu, timeout, model_size_gb=weights_gb(p))
        engine = get_active_engine()
        image = self._image()
        ctx = effective_ctx(p)
        need, cache = self._need(ctx)
        fit_cache = cache if cache != "—" else DEFAULT_PRESET_CACHE
        warn = ""
        allowed = provider_selection_tiers(self.provider, only_available=False)
        if gpu in PROVIDERS[self.provider].info.gpu_tiers and gpu not in allowed:
            problem_fn = getattr(PROVIDERS[self.provider], "price_problem", None)
            problem = problem_fn(gpu) if callable(problem_fn) else ""
            price_msg = problem or f"{gpu} is above the max hourly price."
            warn += f"\n  [#d4574c]✗ {price_msg}[/]"
        requested = str(p.get("cache") or DEFAULT_PRESET_CACHE)
        if engine.kv_cache_types and requested not in ("auto", "") and coerce_cache_type(requested, image) != requested:
            warn += (
                f"\n  [#d4a72c]⚠ cache {requested} isn't supported by this image; it will run with {coerce_cache_type(requested, image)}.[/]"
            )
        load, bar = fit_life(self.provider, gpu, p.get("params_b"), ctx, fit_cache, need)
        _, value = cost_benefit(self.provider, gpu, p.get("params_b"), ctx, fit_cache, need)
        fit_line = f"  fit {bar} {f'({load * 100:.0f}%) ' if load is not None else ''}{value.rstrip()}\n"
        bd = breakdown_on(p, self.provider, gpu, ctx, engine.name, bool(engine.kv_cache_types))
        if bd is not None:  # the parts behind the fit verdict, so nothing on this screen is a black box
            approx = "≈ " if "estimate" in bd.source else ""
            kv_note = "" if bd.kv_exact else " · KV is a flat guess until the model's header is read"
            fit_line += f"  [dim]memory {approx}{bd.describe(fmt_ctx)}[/]\n  [dim]from {bd.source}{kv_note}[/]"
        self._blocking = self._arch_blocked
        self._vram_blocked = False
        if load is not None and FIT_COMFORT < load <= 1.0:
            usable = PROVIDERS[self.provider].info.gpu_tiers.get(gpu, {}).get("vram", 0) * USABLE_VRAM_FRACTION
            pct = ">99%" if load >= 0.995 else f"{load * 100:.0f}%"
            base_pct = ((bd.weights_gb + bd.drafter_gb + bd.overhead_gb) / usable) if bd is not None else 0.0  # before any KV
            hint = (
                f"weights alone take {base_pct * 100:.0f}%: smaller quant or bigger GPU (▶)"
                if bd is not None and base_pct > FIT_COMFORT else
                "lower the context (↓) or use a bigger GPU (▶)"
            )
            warn += f"\n  [#d4a72c]⚠ Tight ({pct} of usable VRAM), may run out of memory: {hint}.[/]"
        if load is not None and load > 1.0:
            self._blocking = True
            self._vram_blocked = True
            better = next((o for o in machine_options(self.provider, p.get("params_b"), ctx, fit_cache, need) if o.recommended), None)
            smaller = [c for c in reversed(ctx_choices(p)) if c < ctx and self._fits(c)]
            options = [f"{better.label} (◀▶)"] if better else []
            if smaller:
                options.append(f"context {fmt_ctx(smaller[0])} (↓)")
            hint = "try " + " or ".join(options) if options else "no machine of this provider fits it"
            warn += f"\n  [#d4574c]✗ {machine_label(self.provider, gpu)} does not have enough VRAM: {hint}.[/]"
        files = []
        if p.get("gguf_filename"):
            size = f" {p['file_gb']:.1f} GB" if p.get("file_gb") else ""
            files.append(f"{rich_escape(p['gguf_filename'].rsplit('/', 1)[-1])}{size}")
        if p.get("dflash_file"):
            size = f" {p['dflash_gb']:.1f} GB" if p.get("dflash_gb") else ""
            files.append(f"+ DFlash-2 drafter{size} (text only)")
        summary = (
            f"  [bold]{rich_escape(str(p.get('model_id')))}[/]\n"
            f"  [dim]{'  '.join(files)}[/]\n\n"
            + self._control_line(gpu, cache, ctx) + "\n\n"
            + self._ctx_line(ctx) + "\n\n"
            + self._cache_text(cache, image) + "\n"
            + fit_line + "\n"
            + f"  [dim]cost {cost} · {timeout}[/]"
            + self._colab_fallback_line(gpu, ctx)
        )
        if not PROVIDERS[self.provider].info.uses_docker_image:
            runner = "llama.cpp (VM)" + (" mainline" if p.get("dflash_file") else "")
            self._image_text = f"\n  [dim]{engine.name} · {runner}[/]{warn}"
        else:
            self._image_text = f"\n  [dim]{engine.name} · {image.rsplit('/', 1)[-1]}[/]{warn}"
        return summary, self._image_text

    def _colab_fallback_line(self, gpu: str, ctx: int) -> str:
        """Describe what the provider will actually try on no-capacity errors (reusing core fallback resolution)."""
        provider = self.provider
        if not PROVIDERS[provider].info.supports_gpu_fallback:
            return ""
        source, mode, gpus, invalid = resolve_gpu_fallback_setting("", provider)
        notes = []
        if source == "env":
            env_val = rich_escape(os.environ.get(GPU_FALLBACK_ENV_VAR, ""))
            notes.append(f"overridden by {GPU_FALLBACK_ENV_VAR}={env_val}")
        if invalid:
            notes.append(f"ignored: {rich_escape(', '.join(invalid))}")
        suffix = f" ({'; '.join(notes)})" if notes else ""
        primary = machine_label(provider, gpu)
        if mode == "none":
            return f"\n  [dim]no capacity → fallback disabled (retries {primary} only){suffix}[/]"
        engine = get_active_engine()
        tiers = provider_selection_tiers(provider, only_available=True)

        def _fits(candidate: str) -> bool:
            if candidate not in tiers:
                return False
            cand_need, _ = need_on(self.preset, provider, candidate, ctx, engine.name, bool(engine.kv_cache_types))
            return cand_need is None or vram_load(cand_need, tiers[candidate]["vram"]) <= 1.0

        candidates = fallback_gpu_candidates(provider, gpu, mode=mode, gpus=gpus, fits_fn=_fits)
        if not candidates:
            return f"\n  [dim]no capacity → no other fitting fallback GPU (retries {primary} only){suffix}[/]"
        names = " → ".join(machine_label(provider, g) for g in candidates)
        return f"\n  [dim]no capacity → tries {names} (price may differ){suffix}[/]"

    def compose(self) -> ComposeResult:
        summary, image_text = self._texts()
        yield Vertical(
            Static(_CONFIRM_TITLE + "\n", id="confirm-title"),
            Static(summary, id="confirm-main"),
            Static(image_text, id="confirm-image"),
            Static("", id="confirm-hint"),
            id="confirm-box",
        )

    def _change_gpu(self, step: int) -> None:
        self.preset["gpu"] = _step_machine(self.provider, str(self.preset.get("gpu", "")), step)
        self._fit_context()  # a bigger machine may take a bigger context again
        self._refresh()

    def on_mount(self) -> None:
        self._paint_hint()
        self._start_arch_check()

    def _start_arch_check(self) -> None:
        """(Re)check the architecture against the image of the CURRENT provider; a stale answer is dropped."""
        self._arch_note, self._arch_blocked = "", False
        if self._check_arch and get_active_engine().name == "llamacpp":
            provider = self.provider
            self._arch_seq += 1
            seq = self._arch_seq
            if not self._checking.running:
                self._checking.start()

            def _check() -> None:
                try:
                    self._arch_worker(provider)
                finally:
                    try:
                        self.app.call_from_thread(self._checked, seq)
                    except Exception:  # screen/app already closed
                        pass

            self.run_worker(_check, thread=True, exclusive=True, group="arch-check")
        else:
            self._checked(self._arch_seq)

    def _paint_checking(self, frame: int) -> None:
        self.query_one("#confirm-title", Static).update(
            f"{_CONFIRM_TITLE}   " + _loading("Checking…", frame, "[dim]model architecture[/]") + "\n"
        )

    def _checked(self, seq: int) -> None:
        """Stop the spinner, unless a newer check replaced this one."""
        if seq != self._arch_seq or not self._checking.running:
            return
        self._checking.stop()
        self.query_one("#confirm-title", Static).update(_CONFIRM_TITLE + "\n")

    def _arch_worker(self, provider: str) -> None:
        """Know before paying: can this image's llama.cpp load the model? (fail-open, runs off the UI thread)"""
        from src.compat import check_image_arch, new_arch_warning
        from src.providers import fork_for_arch

        external = not PROVIDERS[provider].info.uses_docker_image
        image = UPSTREAM_CUDA_IMAGE if external else self._image()
        verdict = check_image_arch(image, str(self.preset.get("model_id", "")), get_hf_token() or None)
        # Colab/Kaggle compile the dedicated fork for some architectures (e.g. Dory 2.0): not "unsupported" there.
        unsupported = verdict.status == "unsupported" and not (external and fork_for_arch(verdict.arch))
        if unsupported or new_arch_warning(verdict.arch):
            try:
                self.app.call_from_thread(self._show_arch, verdict, provider, unsupported)
            except Exception:  # screen/app already closed
                pass

    def _show_arch(self, verdict: Any, provider: str = "", unsupported: bool = True) -> None:
        from src.compat import new_arch_warning

        if provider and provider != self.provider:
            return  # the user moved to another provider meanwhile: this answer is about a different image
        text = ""
        picked = bool(self.preset.get("image"))  # an explicit image is never swapped behind the user's back
        if unsupported and verdict.alternative and not picked:
            alt_cache = coerce_cache_type(str(self.preset.get("cache") or DEFAULT_PRESET_CACHE), verdict.alternative)
            text = (
                f"  [#d4a72c]⚠ '{verdict.arch}' isn't supported by the default image; the run will use "
                f"{verdict.alternative} (cache {alt_cache}, no TurboQuant).[/]"
            )
        elif unsupported:
            fix = " Change IMAGE (i)." if picked and verdict.alternative else ""
            text = f"  [#d4574c]✗ {verdict.message}{fix}[/]"
            self._arch_blocked = True  # no image can load it: launching needs a deliberate second confirmation
        if new_arch_warning(verdict.arch):  # short form: the CLI log has the full explanation
            text += ("\n" if text else "") + f"  [#d4a72c]⚠ New architecture '{verdict.arch}': support may be recent, try a short timeout.[/]"
        self._arch_note = text
        self._refresh()

    def action_confirm(self, value: bool) -> None:
        if value and self._blocking and not self._armed:
            self._armed = True
            self._paint_hint()
            return
        if value and self._blocking and self._vram_blocked:
            self.preset["force"] = True  # deliberate second confirmation: the CLI's own fit check must not stop it
        self.dismiss(value)


_COPY_LINK = "__copy_link__"
_DWELL_SECONDS = 0.5  # pause on a model this long and its file sizes are fetched (one request, then cached)


class LaunchAgentDialog(ModalScreen[str | None]):
    """Choose a detected agent CLI (from src.agents) or 'só API'."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
    ]
    DEFAULT_CSS = """
    LaunchAgentDialog { align: center middle; background: #000000 60%; }
    #agent-box {
        width: 56; height: auto; padding: 1 2;
        border: round #2e7d4f; background: #111513;
    }
    """

    def __init__(self, project_dir: str | None = None, which: Any = shutil.which, url: str = "") -> None:
        super().__init__()
        self._url = url
        self._project_dir = project_dir or os.getcwd()
        self._which = which
        self._options: list[tuple[str, str]] = []
        self._default_idx = 0

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static("[bold #3fa36a]Session ready[/]"),
            Static(f"  [bold]{self._url}[/]\n" if self._url else ""),
            OptionList(id="agent-list"),
            Static("\n  [dim]Enter select · Esc cancel[/]", id="agent-hint"),
            id="agent-box",
        )

    def on_mount(self) -> None:
        self._options, self._default_idx = build_agent_dialog_options(
            which=self._which,
            project_dir=self._project_dir,
        )
        ol = self.query_one("#agent-list", OptionList)
        if self._url:
            ol.add_option(Option("Copy link", id=_COPY_LINK))
            self._default_idx += 1
        for label, value in self._options:
            if value == API_ONLY_AGENT:
                label = "Close (API only)"
            ol.add_option(Option(label, id=value))
        if self._options:
            ol.highlighted = self._default_idx
        ol.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        choice = str(event.option_id) if event.option_id is not None else API_ONLY_AGENT
        if choice == _COPY_LINK:
            self._copy_link()
            return
        self.dismiss(choice)

    def _copy_link(self) -> None:
        _copy_text(self.app, self._url)  # native tool + OSC 52: OSC 52 alone "succeeds" silently on many terminals
        self.query_one("#agent-hint", Static).update("\n  [#3fa36a]✓ link copied[/]  [dim]Enter select · Esc cancel[/]")

    def action_cancel(self) -> None:
        self.dismiss(None)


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
                        "  [bold #3fa36a]l[/]         relaunch last [bold #3fa36a]p[/]      provider",
                        "  [bold #3fa36a]t[/]         trending      [bold #3fa36a]a[/]      active runs",
                        "  [bold #3fa36a]s[/]         settings      [bold #3fa36a]c[/]      connect",
                        "  [bold #3fa36a]r[/]         re-check      [bold #3fa36a]/[/]      command bar",
                        "  [bold #3fa36a]?[/]         this help     [bold #3fa36a]x[/]      stop tab",
                        "  [bold #3fa36a]⇧Tab[/]      next control  [bold #3fa36a]◀ ▶[/]    edit it: GPU · KV · CTX · PROVIDER · ORDER · AUTO-STOP",
                        "                        [dim]filters: DFLASH · AGE · LIKES · DOWNLOADS[/]",
                        "  [bold #3fa36a]Ctrl+Q[/]    quit",
                        "",
                        "  [dim]Commands: /search <q> /days /likes /downloads /run /provider <name> /context_size <128> /trending /ps /usage /settings /help /quit[/]",
                        "  [dim]Confirm: ⇧Tab/Tab control · ◀ ▶ change · ↑ ↓ context · c KV profile · C exact KV type · y twice if red[/]",
                        "  [dim]Select text with the mouse: it is copied automatically.[/]",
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
        self.session_id = f"ui-{tab_id}"
        self._proc: subprocess.Popen[str] | None = None
        self._url: str = ""
        self._started = time.monotonic()
        self._rc: int | None = None
        self._frame = 0
        self._last_line = ""
        self._ready = False  # the server answered /v1/models (a URL alone only means the tunnel/app exists)
        self._timer: Any = None
        self.title_text = ""  # tab title without the state mark
        self._deadline = 0.0  # when the session ends (0 = unknown or not limited)
        self._clock: Any = None
        self._clock_ticks = 0
        self._warned = False
        self.api_key = ""
        self._stop_requested = False
        self._reap_thread: threading.Thread | None = None

    def compose(self) -> ComposeResult:
        yield Static(
            f"[bold]{self.preset.get('model_id')}[/]  [dim]·[/]  {self.preset.get('gpu', 'T4')}  [dim]·[/]  {self.preset.get('timeout', '4h')}",
            classes="section-title",
        )
        yield Static("  Status: starting...", id=f"url-{self.tab_id}")
        yield Log(id=f"log-{self.tab_id}", highlight=False, classes="session-log")

    def on_mount(self) -> None:
        prov_cfg = load_provider_config(self.provider_name)
        info = PROVIDERS[self.provider_name].info
        argv = build_run_argv(
            self.provider_name,
            str(self.preset.get("model_id", "")),
            gpu=str(self.preset.get("gpu", "T4")),
            timeout=str(self.preset.get("timeout", "4h")),
            cache=self._run_cache(),
            gguf_filename=str(self.preset.get("gguf_filename", "")),
            api_key="",  # secrets travel in the environment, not in argv (visible in `ps`)
            hf_token="",
            with_cache=bool(get_active_engine().kv_cache_types),
            dflash_file=str(self.preset.get("dflash_file", "")),
            force=bool(self.preset.get("force")),
            kv_profile=str(self.preset.get("kv_profile") or ""),
            ctx_size=str(effective_ctx(self.preset)) if (self.preset.get("ctx_size") or model_ctx_limit(self.preset)) else "",
            session=self.session_id,
            image=str(self.preset.get("image") or ""),
        )
        if argv[0] == "modserve":
            argv = [sys.executable, "-m", "src.cli", *argv[1:]]
        log = self.query_one(f"#log-{self.tab_id}", Log)
        log.write_line(f"$ {' '.join(redact_argv(argv))}")
        # An endpoint is public: always protect it. Use the saved key, else a fresh random one.
        # Provider config `api_key` is the provider's own credential for API-only providers (RunPod): never reuse it.
        saved_server_key = "" if info.account_key_in_config else str(prov_cfg.get("api_key", ""))
        self.api_key = saved_server_key or secrets.token_urlsafe(24)
        env = {**os.environ, "MODSERVE_API_KEY": self.api_key, "PYTHONUNBUFFERED": "1",
               "MODSERVE_CANCEL_ON_EXIT": "1"}  # a tab owns its run: stopping it must release the GPU
        if get_hf_token():
            env["HF_TOKEN"] = get_hf_token()
        threading.Thread(target=self._run_proc, args=(argv, env), daemon=True).start()
        self._timer = self.set_interval(0.1, self._tick)

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _run_cache(self) -> str:
        """The cache type to pass: what the Confirm resolved (so the CLI cannot pick a different one when it lacks the
        file size), unless a KV profile is set (the CLI resolves that one against the image it ends up using)."""
        requested = str(self.preset.get("cache", DEFAULT_PRESET_CACHE))
        if requested not in ("auto", "") or self.preset.get("kv_profile") or not get_active_engine().kv_cache_types:
            if requested not in ("auto", "") and not PROVIDERS[self.provider_name].info.uses_docker_image:
                return coerce_cache_type(requested, "")  # what the Confirm screen announced, not a fork build
            return requested
        ctx = effective_ctx(self.preset)
        _, cache = need_on(self.preset, self.provider_name, str(self.preset.get("gpu", "")), ctx, get_active_engine().name, True)
        return cache if cache and cache != "—" else requested

    def _tick(self) -> None:
        if self._ready or self._rc is not None:
            self._stop_timer()  # nothing left to animate
            return
        self._frame += 1
        self._mark_tab(_spin_glyph(self._frame), animating=self._frame > 1)  # first frame resizes the tab
        verb = _VERBS[(self._frame // _VERB_TICKS) % len(_VERBS)]
        secs = int(time.monotonic() - self._started)
        last = self._last_line[:90]
        if self._url and self._url in last:
            last = ""  # the log line is the URL we already show
        phase = "link up, model loading" if self._url else "starting"
        link = f"  [bold]{self._url}[/]" if self._url else ""
        self.query_one(f"#url-{self.tab_id}", Static).update(
            "  " + _loading(f"{verb}…", self._frame, f"[dim]({secs // 60}m{secs % 60:02d}s · {phase})[/]{link}")
            + (f"  [dim]{rich_escape(last)}[/]" if last else "")
        )

    def _mark_tab(self, mark: str, animating: bool = False) -> None:
        """State at a glance in the tab title, without opening the tab."""
        try:
            if animating and self.screen is not self.app.screen:
                return  # repainting a hidden screen every tick keeps the app from ever going idle
            tab = self.screen.query_one("#run-tabs", TabbedContent).get_tab(self.tab_id)
            if animating:  # same width: repaint only, `label =` would restart the underline animation every tick
                tab.update(f"{mark} {self.title_text}")
            else:
                tab.label = f"{mark} {self.title_text}"
        except Exception:  # tab not mounted yet, or already removed
            pass

    def _run_proc(self, argv: list[str], env: dict[str, str] | None = None) -> None:
        try:
            self._proc = subprocess.Popen(
                argv,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if self._stop_requested:  # the tab was closed while the process was starting
                self._proc.terminate()
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                self._ui(self._append_line, line.rstrip("\n"))
            rc = self._proc.wait()
            self._ui(self._finished, rc)
        except Exception as exc:
            self._ui(self._append_line, f"[error: {exc}]")
            self._ui(self._finished, -1)

    def _ui(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        """Run `fn` on the UI thread; a closed app (user quit mid-run) is not an error."""
        if fn is None:
            return
        try:
            self.app.call_from_thread(fn, *args, **kwargs)
        except Exception:
            pass

    def _finished(self, rc: int) -> None:
        self._rc = rc
        self._stop_timer()
        self._stop_clock()
        reason = rich_escape(self._last_line[:100]) if self._last_line else ""  # before the exit line overwrites it
        self._append_line(f"[exit code {rc}]")
        self._mark_tab("[#d4a72c]■[/]" if self._ready else "[#d4574c]✗[/]")
        if not self._ready:  # it never served: say so (an exit code 0 is not a success here)
            self.query_one(f"#url-{self.tab_id}", Static).update(
                f"  [#d4574c]✗ failed before the server was ready[/] [dim](exit {rc})[/]  [dim]{reason}[/]"
            )
            return
        self.query_one(f"#url-{self.tab_id}", Static).update(
            f"  [#d4a72c]■ stopped[/] [dim](exit {rc})[/]  " + (f"[dim]{self._url}[/]" if self._url else "")
        )

    def _append_line(self, line: str) -> None:
        if line.strip():
            self._last_line = line.strip()
        self.query_one(f"#log-{self.tab_id}", Log).write_line(line)
        match = _URL_RE.search(line)
        if match and not self._url:
            self._url = match.group(0)
            self.query_one(f"#url-{self.tab_id}", Static).update(
                f"  [#d4a72c]◌[/] link up, waiting for the model to load…  [bold]{self._url}[/]"
            )
            threading.Thread(target=self._probe_ready, daemon=True).start()

    def _probe_ready(self) -> None:
        """Poll /v1/models until the server answers (with the endpoint key), then flip the status to running."""
        import urllib.error
        import urllib.request

        url = normalize_base_url(self._url) + "/models"
        for _ in range(160):  # ~30 min (8 s request timeout + 3 s pause per round)
            if self._rc is not None:
                return
            try:
                from src.providers import USER_AGENT

                req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=8) as resp:  # noqa: S310 (the user's own endpoint)
                    if resp.status == 200:
                        self._ui(self._mark_ready)
                        return
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):  # reachable and protected: that is a live server too
                    self._ui(self._mark_ready)
                    return
            except Exception:
                pass
            time.sleep(3)

    def _mark_ready(self) -> None:
        self._ready = True
        self._stop_timer()
        self._mark_tab("[#3fa36a]●[/]")
        if PROVIDERS[self.provider_name].info.enforces_timeout:
            try:
                self._deadline = time.time() + parse_duration(str(self.preset.get("timeout") or DEFAULT_PRESET_TIMEOUT))
            except ValueError:
                self._deadline = 0.0
            self._clock = self.set_interval(1.0, self._countdown)
            self._sync_deadline()
        self._paint_running()

    def _paint_running(self) -> None:
        left = ""
        if self._deadline:
            secs = max(0, int(self._deadline - time.time()))
            clock = _fmt_clock(secs)
            colour = "#d4a72c" if secs <= LOW_TIME_WARN_SECONDS else "#3fa36a"
            hint = "  [dim]e: +30m[/]" if PROVIDERS[self.provider_name].info.supports_extend else ""
            left = f"  [{colour}]⏳ {clock} left[/]{hint}"
        self.query_one(f"#url-{self.tab_id}", Static).update(
            f"  [#3fa36a]●[/] running{left}  [bold #3fa36a]{self._url}[/]  [dim](API: {normalize_base_url(self._url)})[/]"
        )

    def _countdown(self) -> None:
        remaining = self._deadline - time.time()
        if remaining > LOW_TIME_WARN_SECONDS:
            self._warned = False  # extended: warn again next time
        elif remaining > 0 and not self._warned:
            self._warned = True
            self._alert(remaining)
        self._clock_ticks += 1
        if self._clock_ticks % 30 == 0:
            self._sync_deadline()  # `modserve extend` from a terminal counts too
        if self.screen is self.app.screen:
            self._paint_running()

    def _alert(self, remaining: float) -> None:
        if not play_alert():
            self.app.bell()
        extend = "  Press e or type /extend to add time." if PROVIDERS[self.provider_name].info.supports_extend else ""
        self.app.notify(
            f"{self.title_text} ends in {max(1, round(remaining / 60))} min.{extend}", severity="warning", timeout=30,
        )

    def _sync_deadline(self) -> None:
        if self.provider_name != "modal":
            return

        def _read() -> None:
            deadline = session_deadline(self.session_id)
            if deadline:
                self._ui(setattr, self, "_deadline", deadline)

        threading.Thread(target=_read, daemon=True).start()

    def extend(self, seconds: int) -> None:
        if not PROVIDERS[self.provider_name].info.supports_extend:
            self.app.notify(f"{self.provider_name} sessions cannot be extended.", severity="warning")
            return
        if self._rc is not None:
            self.app.notify("That session has already stopped.", severity="warning")
            return

        def _extend() -> None:
            if extend_session_safe(self.session_id, seconds):
                self._ui(self._extended, seconds)
            else:
                self._ui(self.app.notify, "Could not extend: the session is not registered yet, or Modal is unreachable.")

        threading.Thread(target=_extend, daemon=True).start()

    def _extended(self, seconds: int) -> None:
        if self._deadline:
            self._deadline += seconds
            self._paint_running()
        self.app.notify(f"{self.title_text}: +{seconds // 60} min.")

    def _stop_clock(self) -> None:
        if self._clock is not None:
            self._clock.stop()
            self._clock = None

    def stop(self) -> threading.Thread | None:
        self._stop_timer()
        self._stop_clock()
        self._stop_requested = True
        proc = self._proc
        if proc is not None and self.provider_name == "kaggle" and proc.poll() == 0:
            # The command already returned but its kernel keeps running (a live one cancels itself on SIGTERM).
            # Capture app.notify here on the UI thread: Textual's active_app ContextVar is unset in worker threads.
            try:
                notify = self.app.notify
            except Exception:
                notify = None

            def _cancel_kaggle() -> None:
                try:
                    res = subprocess.run(
                        [sys.executable, "-m", "src.cli", "cancel", "--provider", "kaggle", "--session", self.session_id],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        start_new_session=True,
                    )
                    if res.returncode != 0:
                        lines = (res.stderr or res.stdout or "").strip().splitlines()
                        detail = lines[-1][:160] if lines else f"exit code {res.returncode}"
                        self._ui(
                            notify,
                            f"Failed to cancel Kaggle session {self.session_id}: {detail}",
                            severity="warning",
                        )
                except Exception as exc:
                    self._ui(
                        notify,
                        f"Failed to cancel Kaggle session {self.session_id}: {exc}",
                        severity="warning",
                    )

            thread = threading.Thread(target=_cancel_kaggle, daemon=True)
            thread.start()
            self._reap_thread = thread
            return thread
        if proc is None or proc.poll() is not None:
            return None
        proc.terminate()

        def _reap() -> None:  # stopping the remote session takes a while: never block the UI on it
            try:
                proc.wait(timeout=180)  # Colab finishes `colab new` before it can stop the VM
            except subprocess.TimeoutExpired:
                proc.kill()

        thread = threading.Thread(target=_reap, daemon=True)
        thread.start()
        self._reap_thread = thread
        return thread


class SessionsScreen(Screen[None]):
    """Multi-tab viewer holding multiple concurrent run instances."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Launcher"),
        Binding("a", "launch_agent", "Agent"),
        Binding("x", "stop_active_tab", "Stop Tab"),
        Binding("e", "extend", "Extend +30m"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._counter = 0
        self._panes: dict[str, SessionPane] = {}
        self._reap_threads: list[threading.Thread] = []

    def compose(self) -> ComposeResult:
        yield _bar("[bold]Active runs[/]  [dim]·  Esc keeps them running[/]")
        yield TabbedContent(id="run-tabs")
        yield Footer()

    @staticmethod
    def provider_name_for_agent(pane: Any) -> str:
        return pane.provider_name if pane is not None else get_active_provider_name()

    def action_launch_agent(self) -> None:
        tabs = self.query_one("#run-tabs", TabbedContent)
        active = tabs.active
        pane = self._panes.get(active) if active else None
        project_dir = os.getcwd()
        if pane is None or not pane._url:
            self.notify("Session not started yet: no link available.", severity="warning")
            return
        if not pane._ready:
            self.notify("The link is up but the model is still loading; try again when the status shows ● running.", severity="warning")
            return
        url = normalize_base_url(pane._url)

        def _done(selected: str | None) -> None:
            if selected is None:
                return
            record_last_agent(project_dir, selected)
            if selected == API_ONLY_AGENT:
                return
            from src.agents import AGENT_PRESETS, Endpoint, build_launch_spec, launch_agent, status_line_command

            preset = AGENT_PRESETS.get(selected)
            if preset is None:
                self.notify(f"Unknown agent preset: {selected}", severity="error")
                return
            if shutil.which(preset.binary) is None:
                self.notify(
                    f"{preset.binary} not found. Install: {preset.install_hint}",
                    severity="warning",
                )
                return
            base_url = url
            model_id = str(pane.preset.get("model_id", "")) if pane else ""
            api_key = pane.api_key if pane else ""
            endpoint = Endpoint(
                base_url=base_url,
                api_key=api_key,
                model_id=model_id,
                ctx_size=effective_ctx(pane.preset) if pane else default_ctx_size(),
            )
            spec = build_launch_spec(selected, endpoint, Path(project_dir))
            from src.cli import DEFAULT_SESSION_ID, _record_session_agent

            sid = pane.session_id if pane else DEFAULT_SESSION_ID
            threading.Thread(target=_record_session_agent, args=(sid, selected), daemon=True).start()
            with self.app.suspend():
                launch_agent(
                    spec,
                    use_tmux=True,
                    status_line_cmd=status_line_command(sid),
                )

        self.app.push_screen(LaunchAgentDialog(project_dir=project_dir, url=url), _done)

    def add_run(self, provider_name: str, preset: dict[str, Any]) -> str:
        from src.local_sessions import _read

        taken = _read()  # skip `ps` liveness probe on UI thread; stale ids only bump the counter
        self._counter += 1
        while f"ui-run-{self._counter}" in taken:
            self._counter += 1
        tab_id = f"run-{self._counter}"
        short_model = str(preset.get("model_id", "model")).split("/")[-1][:18]
        title = f"{provider_name}:{short_model}"
        pane = SessionPane(provider_name, preset, tab_id)
        pane.title_text = title
        self._panes[tab_id] = pane
        tabs = self.query_one("#run-tabs", TabbedContent)
        tabs.add_pane(TabPane(title, pane, id=tab_id))
        tabs.active = tab_id
        return tab_id

    def action_extend(self, seconds: int = 1800) -> None:
        pane = self._panes.get(self.query_one("#run-tabs", TabbedContent).active)
        if pane is None:
            self.app.notify("No session to extend.", severity="warning")
            return
        pane.extend(seconds)

    def _track_reap(self, thread: threading.Thread | None) -> None:
        self._reap_threads = [t for t in self._reap_threads if t.is_alive()]
        if thread is not None:
            self._reap_threads.append(thread)

    def action_stop_active_tab(self) -> None:
        tabs = self.query_one("#run-tabs", TabbedContent)
        active = tabs.active
        if not active or active not in self._panes:
            return
        pane = self._panes.pop(active)
        self._track_reap(pane.stop())
        tabs.remove_pane(active)
        self.notify(f"Stopped {pane.provider_name} session.")
        if not self._panes:
            self.app.pop_screen()

    def stop_all(self, wait_timeout: float = 15.0) -> None:
        for pane in list(self._panes.values()):
            self._track_reap(pane.stop())
        self._panes.clear()
        if wait_timeout <= 0:
            return
        deadline = time.monotonic() + wait_timeout
        alive: list[threading.Thread] = []
        for thread in self._reap_threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if thread.is_alive():
                    alive.append(thread)
                continue
            thread.join(timeout=remaining)
            if thread.is_alive():
                alive.append(thread)
        self._reap_threads = alive


COMMANDS: list[tuple[str, str]] = [
    ("/search ", "search Hugging Face models"),
    ("/run", "launch the highlighted model"),
    *((f"/provider {name}", f"switch to {p.info.display_name}") for name, p in PROVIDERS.items()),
    ("/connect", "connect a provider / set API key"),
    ("/trending", "reset to trending models"),
    ("/size ", "max model size in B params"),
    ("/limit ", "models per fetch"),
    ("/days ", "max model age in days"),
    ("/likes ", "min model likes (0 or any)"),
    ("/downloads ", "min model downloads, e.g. 1k, 10k (0 or any)"),
    ("/context_size ", "default context size, e.g. 128 = 128k (or reset)"),
    ("/bin_repo ", "private HF repo that caches compiled llama-server (Colab/Kaggle); `off` clears"),
    ("/model", "edit model / GPU / timeout"),
    ("/settings", "open settings"),
    ("/ps", "list running sessions"),
    ("/extend ", "add time to the active session tab, e.g. 1h (default 30m)"),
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
        margin-bottom: 0;
        color: #7c8c82;
    }
    #filterbar {
        height: 1;
        margin-bottom: 0;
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
    #detail {
        height: 2;
        padding: 0 3;
        color: #8fa396;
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
    #colab-fallback-select {
        height: auto;
        max-height: 8;
        border: round #243029;
        background: #151917;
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
        Binding("l", "relaunch_last", "Last"),
        Binding("f", "favorite_selected", "Favorite"),
        Binding("p", "toggle_provider", "Provider"),
        Binding("shift+tab", "next_field", "Next control", priority=True),
        Binding("m", "open_picker", "Model"),
        Binding("a", "open_sessions", "Runs"),
        Binding("s", "open_settings", "Settings"),
        Binding("c", "connect_missing", "Connect"),
        Binding("t", "load_trending", "Trending"),
        Binding("r", "refresh_status", "Re-check"),
        Binding("/", "focus_command", "Command"),
        Binding("ctrl+f", "focus_search", "Search", key_display="^f/^s"),
        Binding("ctrl+s", "focus_search", "Search", show=False),
        Binding("left", "machine_prev", "◀", show=False),
        Binding("right", "machine_next", "▶"),
        Binding("question_mark", "open_help", "Help"),
    ]

    def __init__(self, splash: bool = False) -> None:
        super().__init__()
        self._splash = splash
        self._connect_pending = False
        self.active_provider = get_active_provider_name()
        self._trending: list[dict[str, Any]] = []
        self._engine = get_active_engine()
        self._balances: dict[str, dict[str, str]] = {}
        self._page_size = get_page_size()
        self._max_age_days = get_max_age_days()
        self._cli_updates: dict[str, CliUpdate] = {}
        self._min_likes = get_min_likes()
        self._min_downloads = get_min_downloads()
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
        self._row_templates: list[str] = []
        self._loading_trending = False
        self._trending_seq = 0
        self._statuses: list[Any] | None = None
        self._sessions_screen: SessionsScreen | None = None
        self._dwell_timer: Any = None
        self._row_gpu: dict[str, str] = {}
        self._field = 0  # GPU | KV | CTX | PROVIDER: the control ◀ ▶ edit (Shift+Tab moves)
        saved_order, saved_kv = str(get_ui_pref("ui_order")), str(get_ui_pref("ui_kv_profile"))
        self._kv_profile = saved_kv if saved_kv in ("auto", *KV_PROFILES) else "auto"
        self._auto_stop = str(get_ui_pref("ui_auto_stop") or "")  # "" = each model's own (4h unless saved)
        self._order = saved_order if saved_order in _ORDERS else "trending"  # ORDER control: how the list is sorted
        self._dflash_only = bool(get_ui_pref("ui_dflash_only"))  # DFLASH control: only models that ship a DFlash-2 drafter
        self._cached_models: set[str] = set()  # repos already in the Modal hf-cache volume
        self._load_note = ""
        self._has_more = True
        self._gpu_w = 15
        self._row_layout: tuple[int, bool, bool, bool] | None = None
        self._files_inflight = False
        self._pending_repo = ""

    def on_text_selected(self, event: Any) -> None:
        """Select with the mouse and it is copied: no extra key. Works in logs, tabs and modals alike."""
        try:
            text = self.screen.get_selected_text()
        except Exception:
            return
        if not text or not text.strip():
            return
        _copy_text(self, text)
        event.stop()
        self.notify(f"Copied {len(text)} characters", timeout=2)

    def query_one(self, selector: Any, expect_type: Any = None) -> Any:
        """The launcher widgets live on the base screen: background updates (trending, file sizes) that land while a
        modal/other screen is on top must still find them, not crash with NoMatches. A selector that exists on
        neither screen still raises the original error (a typo is not hidden)."""
        try:
            return super().query_one(selector) if expect_type is None else super().query_one(selector, expect_type)
        except NoMatches as original:
            if len(self.screen_stack) <= 1:
                raise
            base = self.screen_stack[0]
            try:
                return base.query_one(selector) if expect_type is None else base.query_one(selector, expect_type)
            except NoMatches:
                raise original from None

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar")
        yield Vertical(
            Static("", id="models-header"),
            Static("", id="filterbar"),
            Input(placeholder="🔍 search Hugging Face models (Enter to search, empty to reset)", id="search"),
            Static("", id="cols"),
            OptionList(id="model-list"),
            Static("", id="detail"),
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

    def _exit_on_signals(self) -> None:
        """`kill` or a closed terminal must leave through `on_unmount`, which stops the billed sessions."""
        loop = asyncio.get_running_loop()
        for name in ("SIGTERM", "SIGHUP"):
            with contextlib.suppress(AttributeError, NotImplementedError, RuntimeError, ValueError):
                loop.add_signal_handler(getattr(signal, name), self.exit)

    def on_mount(self) -> None:
        self._exit_on_signals()
        self._render_view()
        self.query_one("#model-list", OptionList).focus()
        if self._splash:  # on top while everything below loads
            self.push_screen(SplashScreen(), lambda _: self._after_splash())
        self.set_interval(0.12, self._fx_tick)
        self.action_load_trending(silent=True)
        self.refresh_balances(prompt_connect=True)
        self._enrich_favorites()
        self.run_worker(self._load_arch_sets, thread=True, exclusive=True, group="arch-sets")
        self.run_worker(self._load_cached_models, thread=True, exclusive=True, group="modal-cache")
        self.run_worker(self._check_cli_updates, thread=True, exclusive=True, group="cli-updates")

    def _after_splash(self) -> None:
        self._render_view()
        if self._connect_pending:
            self.action_connect_missing()

    def _check_cli_updates(self) -> None:
        self._ui(self._apply_cli_updates, check_cli_updates())

    def _apply_cli_updates(self, updates: dict[str, CliUpdate]) -> None:
        self._cli_updates = updates
        for update in updates.values():
            self.notify(
                f"{update.provider} CLI {update.current} → {update.latest}. Run: {update.command}\n(or press c, pick it, then u)",
                title="CLI update available",
                severity="warning",
                timeout=10,
            )
        if isinstance(self.screen, ConnectScreen):
            self.screen.refresh_list()

    def _load_step(self) -> int:
        """Models per fetch / per "Load more": never fewer than MIN_RESULTS."""
        return max(self._page_size, MIN_RESULTS)

    def _set_active_provider(self, name: str) -> None:
        if name != self.active_provider:
            self._machine = None  # machines differ per provider
            self._row_gpu.clear()
        self.active_provider = name

    def _refresh_statuses(self, prompt_connect: bool = False, check_provider: str = "") -> None:
        def _worker() -> None:
            statuses = get_all_provider_statuses()
            self._ui(self._apply_statuses, statuses, prompt_connect, check_provider)

        self.run_worker(_worker, thread=True, exclusive=True, group="statuses")

    def _apply_statuses(
        self,
        statuses: list[Any],
        prompt_connect: bool = False,
        check_provider: str = "",
    ) -> None:
        self._statuses = statuses
        self._render_view()
        if prompt_connect and not any(s.ready for s in statuses):
            self.action_connect_missing()
        elif check_provider and any(s.name == check_provider and not s.ready for s in statuses):
            self.action_connect_missing()

    def _apply_balances(self, balances: dict[str, dict[str, str]]) -> None:
        self._balances.update(balances)
        self._render_view()

    def _apply_refreshed_catalog(self, name: str, clone: Any) -> None:
        provider = PROVIDERS.get(name)
        if provider is None or clone is None:
            return
        apply_provider_snapshot(provider, clone)
        self._render_view()

    def _check_provider_ready(self, name: str) -> None:
        if self._statuses is None:
            self._refresh_statuses(check_provider=name)
            return
        if any(s.name == name and not s.ready for s in self._statuses):
            self.action_connect_missing()

    def refresh_balances(self, prompt_connect: bool = False, check_provider: str = "") -> None:
        def _worker() -> None:
            statuses = get_all_provider_statuses()
            self._ui(self._apply_statuses, statuses, prompt_connect, check_provider)
            balances: dict[str, dict[str, str]] = {}
            for st in statuses:
                if st.ready:
                    provider = PROVIDERS.get(st.name)
                    refresh = getattr(provider, "refresh_catalog", None)
                    if callable(refresh):
                        try:
                            clone = refresh_catalog_snapshot(provider)
                        except Exception:
                            clone = None
                        if clone is not None:
                            self._ui(self._apply_refreshed_catalog, st.name, clone)
                    balances[st.name] = fetch_provider_balance(st.name)
            self._ui(self._apply_balances, balances)

        self.run_worker(_worker, thread=True, exclusive=True, group="balances")

    def on_screen_resume(self) -> None:
        self._render_view()
        self.query_one("#model-list", OptionList).focus()

    @staticmethod
    def _confirmed(preset: dict[str, Any]) -> bool:
        """True once the model's real dimensions (GGUF header, read when its repo was opened) are known.
        Before that the KV cache term is a flat constant, so the row is an estimate and says so."""
        return repo_dims(preset) is not None

    def _external(self) -> bool:
        return not PROVIDERS[self.active_provider].info.uses_docker_image

    def _kv_types(self) -> bool:
        return bool(self._engine.kv_cache_types)

    def _need_fn(self, preset: dict[str, Any]) -> Any:
        ctx = effective_ctx(preset)
        return lambda gpu: need_on(preset, self.active_provider, gpu, ctx, self._engine.name, self._kv_types())[0]

    def _machine_for(self, preset: dict[str, Any]) -> str:
        """The machine a row runs on: the user's ◀ ▶ choice, else the cheapest that fits (same rule as the CLI)."""
        if self._machine:
            return self._machine
        return effective_machine(self.active_provider, preset, effective_ctx(preset), need_fn=self._need_fn(preset))

    def _layout(self) -> tuple[int, bool, bool, bool]:
        """(MODEL width, show TTL/CACHE/IMAGE, long EST text, show VALUE) for the list's real width: nothing is cut off."""
        try:
            lst = self.query_one("#model-list", OptionList)
            width = lst.size.width - 6 if lst.size.width else self.size.width - 12  # inner width: border, padding, scrollbar
        except NoMatches:
            width = self.size.width - 12
        width = max(56, width)
        self._gpu_w = 15
        est_full = width >= 150
        est = 24 if est_full else 9
        base = 2 + (2 + 15) + (2 + 13) + 2 + est  # marker, GPU, FIT, EST
        value = 2 + 12
        extras = 4 + 6 + 2 * 2 + ((_IMAGE_COL + 2) if self._auto_image() else 0)
        if width - base - value - extras >= 28:
            self._row_layout = min(46, width - base - value - extras), True, est_full, True
            return self._row_layout
        if width - base - value >= 22:
            self._row_layout = min(46, width - base - value), False, est_full, True
            return self._row_layout
        self._gpu_w = 11  # very narrow: VALUE moves to the badge and the GPU cell loses its brackets
        base -= 4
        self._row_layout = max(14, min(46, width - base)), False, est_full, False
        return self._row_layout

    def on_resize(self, event: Any) -> None:
        if len(self.screen_stack) == 1 and self.is_mounted:
            try:
                self._render_view()
            except NoMatches:  # a resize can arrive before the launcher widgets are composed
                pass

    def _arrange(self, presets: list[dict[str, Any]], sort: bool = True) -> list[dict[str, Any]]:
        """The DFLASH filter and the ORDER sort. Both use what the listing already tells us (file names, parameter
        count): no request is made."""
        rows = [p for p in presets if p.get("dflash")] if self._dflash_only else list(presets)
        if not sort or self._order == "trending":
            return rows
        if self._order == "quants":
            return sorted(rows, key=lambda p: -(int(p.get("n_files") or 0)))
        if self._order in ("likes", "downloads"):
            key = self._order
            return sorted(rows, key=lambda p: (p.get(key) is None, -(int(p.get(key) or 0))))
        if self._order in ("size_asc", "size_desc"):
            known = [p for p in rows if p.get("params_b") is not None]
            unknown = [p for p in rows if p.get("params_b") is None]
            known.sort(key=lambda p: float(p["params_b"]), reverse=self._order == "size_desc")
            return known + unknown

        def cost(p: dict[str, Any]) -> float:
            tiers = PROVIDERS[self.active_provider].info.gpu_tiers
            tier = tiers.get(self._machine_for(self._with_kv(p)), {})
            return tier_cost(tier) if tier else float("inf")

        return sorted(rows, key=cost)

    def _with_kv(self, preset: dict[str, Any]) -> dict[str, Any]:
        """The list-wide KV profile and auto-stop (◀ ▶ on those controls) applied to a model's preset."""
        if self._auto_stop:
            preset = {**preset, "timeout": clamp_timeout(self._auto_stop, self.active_provider)}
        if self._kv_profile in KV_PROFILES and not preset.get("kv_profile"):
            return {**preset, "cache": "auto", "kv_profile": self._kv_profile}
        return preset

    def _model_row(self, preset: dict[str, Any], star: str | None = None) -> str:
        preset = self._with_kv(preset)
        model_w, extras, est_full, show_value = self._row_layout or self._layout()  # computed once per render
        ctx = effective_ctx(preset)
        gpu = self._machine_for(preset)
        lowered = 0
        if self._confirmed(preset) and not preset.get("ctx_size"):
            fit_ctx = auto_context(preset, self.active_provider, gpu, ctx, self._engine.name, self._kv_types(), True)
            if fit_ctx < ctx:  # same context the Confirm will land on: judge (and show) the row there
                lowered, ctx = fit_ctx, fit_ctx
        need, cache = need_on(preset, self.active_provider, gpu, ctx, self._engine.name, self._kv_types(), True)
        mid = str(preset.get("model_id", ""))
        self._row_gpu[mid] = gpu
        timeout = str(preset.get("timeout", "4h"))
        cost = estimate_preset_cost(self.active_provider, gpu, timeout, model_size_gb=weights_gb(preset))
        fit_cache = cache if cache != "—" else DEFAULT_PRESET_CACHE
        _, life = fit_life(self.active_provider, gpu, preset.get("params_b"), ctx, fit_cache, need)
        image = ""
        if self._auto_image():
            resolved = resolve_docker_image(mid, "", str(preset.get("gguf_filename", "")), self._engine.name)
            image = f"{resolved.rsplit('/', 1)[-1]:<{_IMAGE_COL}.{_IMAGE_COL}s}  "
        label, value = cost_benefit(self.active_provider, gpu, preset.get("params_b"), ctx, fit_cache, need)
        if label == "nofit":
            value = "[#d4574c]✗ no fit     [/]"  # nothing at this size runs here (or anywhere, when auto picked the largest)
        cell = self._gpu_cell(gpu, star=star)
        if not self._confirmed(preset):
            plain = f"~{machine_label(self.active_provider, gpu)}"  # a guess: no fit claimed yet
            cell = f"[dim]{plain[: max(self._gpu_w, 1)]}[/]" + " " * max(0, self._gpu_w - len(plain))
            value = "[dim]≈ estimate  [/]"
        if mid in self._cached_models:
            mid = f"{mid[: max(1, model_w - 2)]} ●" if len(mid) > model_w - 2 else f"{mid} ●"  # weights already on the Modal volume
        mark = self._arch_mark(preset)
        if label != "nofit" and mark:  # precedence: no fit > architecture > value
            value = mark
        elif label != "nofit" and lowered:
            value = f"[#d4a72c]◐ ctx {fmt_ctx(lowered):<6s}[/]"  # fits only with a smaller context (Confirm lands there)
        tail = f"{timeout:<4s}  {cache:<6s}  {image}" if extras else ""
        if not est_full:
            cost = cost.split(" (")[0]  # "$2.69/h ($10.76 max)" -> "$2.69/h" on narrow screens
        value_cell = f"{value}  " if show_value else ""
        if not show_value:  # VALUE is hidden on narrow lists: keep the blockers visible as a one-cell badge
            badge = "⊘" if "no image" in mark else "✗" if label == "nofit" else "⚠" if mark else "◐" if lowered else " "
            mid = f"{badge} {mid}"
        return f"{mid:<{model_w}.{model_w}s}  {cell}  {life}  {value_cell}{tail}{cost}"

    def _arch_mark(self, preset: dict[str, Any]) -> str:
        """VALUE-column warning when the image's llama.cpp can't load this architecture (sets fetched in the background)."""
        arch = str(preset.get("arch") or "")
        if not arch or self._engine.name != "llamacpp":
            return ""
        from src.compat import check_image_arch, peek_supported_archs

        run_image = preset_image(preset, self._engine.name, self.active_provider) or UPSTREAM_CUDA_IMAGE
        verdict = check_image_arch(run_image, str(preset.get("model_id", "")), arch_of=lambda m, t: arch, archs_for=peek_supported_archs)
        if verdict.status == "unsupported":  # even the image the run switches to cannot load it
            return "[#d4574c]⊘ no image   [/]"
        if not self._external():
            default_image = resolve_docker_image(str(preset.get("model_id", "")), "", str(preset.get("gguf_filename", "")), self._engine.name)
            if default_image and run_image != default_image:  # the run switches to an image that supports the arch
                return "[#d4a72c]⚠ alt image [/]"
        return ""

    def _gpu_cell(self, gpu: str, star: str | None = None) -> str:
        """The row's machine as plain text (the arrows live only on the active control in the top bar); the
        automatic pick adds a slowly fading star."""
        label = machine_label(self.active_provider, gpu)
        glyph = _fade_star(self._fx // 2) if star is None else star
        text = label + ("" if self._machine else f" {glyph}")
        return text + " " * max(0, self._gpu_w - len(label) - (0 if self._machine else 2))

    def _auto_image(self) -> bool:
        """The IMAGE column only shows when the image is chosen per model (auto)."""
        return self._engine.name == "llamacpp" and get_docker_image().lower() == AUTO_DOCKER_IMAGE

    def _render_view(self) -> None:
        if not self.screen_stack or not self.screen_stack[0].query("#topbar"):
            return  # not composed yet, or already torn down (a background update landed at startup/shutdown)
        statuses = self._statuses or []
        running = len(self._sessions_screen._panes) if self._sessions_screen else 0
        active_ready = any(s.ready and s.name == self.active_provider for s in statuses)
        sep = "  [dim]│[/]  " if self.size.width >= 135 else " "
        self._engine = get_active_engine()
        self._fx_ready = active_ready
        self._fx_running = running
        kv_label = KV_PROFILES[self._kv_profile][0] if self._kv_profile in KV_PROFILES else "auto"
        short = self.size.width < 155  # the full names need this much room
        tight = self.size.width < 80
        parts = [
            "{dot}",
            _field_cells(
                (
                    machine_label(self.active_provider, self._machine) if self._machine else "★ auto",
                    kv_label,
                    fmt_ctx(default_ctx_size()),
                    self.active_provider,
                    (_ORDER_SHORT if short else _ORDER_LABELS)[self._order],
                    clamp_timeout(self._auto_stop or DEFAULT_PRESET_TIMEOUT, self.active_provider) if PROVIDERS[self.active_provider].info.enforces_timeout else "n/a",
                ),
                self._field,
                short=short,
                tight=tight,
                names=_SHORT_NAMES[:_TOP_FIELD_COUNT] if short else _TOP_FIELDS,
            ),
        ]
        if self.size.width >= 135:  # on narrow terminals the controls come first; the rest moves to the footer
            balance = fmt_balance(self._balances.get(self.active_provider, {}))
            if balance:
                parts.append(balance)
            parts += [f"runs: {running}", "[dim]? help[/]"]
        elif running:
            parts.append(f"runs: {running}")
        self._fx_topbar_tail = sep.join(parts)
        filter_cells = _field_cells(
            (
                "on⚡" if self._dflash_only else "off",
                f"{self._max_age_days}d",
                fmt_count(self._min_likes, "any"),
                fmt_count(self._min_downloads, "any"),
            ),
            self._field - _TOP_FIELD_COUNT,
            short=short,
            tight=tight,
            names=_FILTER_SHORT_NAMES if short else _FILTER_FIELDS,
        )
        self.query_one("#filterbar", Static).update(
            f"[dim]FILTERS[/]  {filter_cells}" if self.size.width >= 60 else filter_cells
        )
        model_w, extras, _, show_value = self._layout()
        self.query_one("#cols", Static).update(
            f"{'MODEL':<{model_w}.{model_w}s}  {'GPU':<{self._gpu_w}s}  {'FIT (GB)':<13s}  " + (f"{'VALUE':<12s}  " if show_value else "")
            + (f"{'TTL':<4s}  {'CACHE' if self._engine.kv_cache_types else '':<6s}  " if extras else "")
            + (f"{'IMAGE':<{_IMAGE_COL}s}  " if self._auto_image() and extras else "")
            + "EST."
        )

        saved = saved_presets()
        fav_ids = {str(p.get("model_id", "")) for p in saved}
        searching = bool(self._search_query)
        favorites = [] if searching else self._arrange(saved, sort=False)  # favorites keep their order; the filter applies
        self._visible_models = []
        option_list = self.query_one("#model-list", OptionList)
        prev_idx = option_list.highlighted or 0
        option_list.clear_options()

        trending = self._arrange(self._trending if searching else [p for p in self._trending if str(p.get("model_id", "")) not in fav_ids])
        self._row_markers = []
        self._row_templates = []
        star = _fade_star(self._fx // 2)
        for marker, presets in (("★", favorites), (" ", trending)):
            for p in presets:
                self._visible_models.append(p)
                # in search results a saved favorite keeps its star, so `f` still reads correctly
                row_marker = "★" if searching and str(p.get("model_id", "")) in fav_ids else marker
                self._row_markers.append(row_marker)
                template = f"{row_marker} {self._model_row(p, star=_STAR_TOKEN)}"
                self._row_templates.append(template)
                option_list.add_option(Option(template.replace(_STAR_TOKEN, star)))

        if self._visible_models and not self._load_note and self._has_more:
            option_list.add_option(Option("  Load more...", id=_LOAD_MORE_ID))
        if self._visible_models:
            option_list.highlighted = min(prev_idx, len(self._visible_models) - 1)
        if self._fx_fade:  # fresh data: fade the list in instead of snapping
            self._fx_fade = False
            option_list.styles.opacity = 0.0
            option_list.styles.animate("opacity", 1.0, duration=0.35, easing="out_cubic")

        title = "SEARCH RESULTS" if searching else "FAVORITES & TRENDING"
        limits = [f"<={int(self._max_params_b)}B", f"{self._max_age_days}d"]
        if self._min_likes > 0:
            limits.append(f"♥>={fmt_count(self._min_likes)}")
        if self._min_downloads > 0:
            limits.append(f"↓>={fmt_count(self._min_downloads)}")
        header = f"[bold]{title} ({' · '.join(limits)})[/]"
        if not self._loading_trending and self._search_query:
            header += f"  [dim]search: {self._search_query!r}[/]"
        if self._load_note and not self._loading_trending:
            header += f"  [#d4a72c]⚠ {self._load_note}[/]"
        if self._dflash_only:
            header += "  [#d4a72c]⚡ only models with a DFlash-2 drafter[/]" + ("" if self._visible_models else " [dim](none in this list: ◀ ▶ on DFLASH shows all)[/]")
        if self._order != "trending":
            header += f"  [dim]order: {_ORDER_LABELS[self._order]}[/]"
        self._fx_header = header
        self._paint_fx()
        self._update_detail()

        provider_lines = [
            rf"  [#d4a72c]○[/] {st.name}: install {st.install_hint} (\[c] connect · \[r] re-check)"
            for st in statuses
            if not st.ready
        ]
        self.query_one("#providers", Static).update("\n".join(provider_lines))

    def _fx_tick(self) -> None:
        if len(self.screen_stack) > 1 or not self.screen_stack or not self.screen_stack[0].query("#topbar"):
            return  # hidden behind another screen, or launcher not composed yet / already torn down
        self._fx += 1
        self._paint_fx()
        current = self._highlighted_preset()
        if current is not None and repo_files_state(str(current.get("model_id", ""))) == "fetching":
            self._update_detail()  # animate the fetching spinner
        if self._fx % 2 == 0:
            self._animate_rows()

    def _animate_rows(self) -> None:
        """Fade the auto-pick star using cached row templates (no recomputation or list rebuild)."""
        if self._machine is not None:
            return
        option_list = self.query_one("#model-list", OptionList)
        star = _fade_star(self._fx // 2)
        count = min(len(self._row_templates), option_list.option_count)
        for i in range(count):
            template = self._row_templates[i]
            if _STAR_TOKEN in template:
                option_list.replace_option_prompt_at_index(i, template.replace(_STAR_TOKEN, star))

    def _paint_fx(self) -> None:
        """Animated bits: brand mark and shimmer while busy, breathing status dot, spinner while fetching."""
        busy = self._loading_trending or self._fx_running > 0
        brand = f"{_spin_glyph(self._fx)} {_shimmer('modserve', self._fx)}" if busy else f"[bold #3fa36a]{_MARK} modserve[/]"
        if self._fx_ready:
            dot = "[#3fa36a]●[/]" if (self._fx // 6) % 2 == 0 else "[#2a6e48]●[/]"  # slow breathing
        else:
            dot = "[#d4a72c]○[/]"
        tail = self._fx_topbar_tail.replace("{dot}", dot)
        self.query_one("#topbar", Static).update(f"{brand}  [dim]│[/]  {tail}")
        header = self._fx_header
        if self._loading_trending:
            header += "  " + _loading("Fetching…", self._fx)
        self.query_one("#models-header", Static).update(header)

    def _selected_preset(self) -> dict[str, Any]:
        option_list = self.query_one("#model-list", OptionList)
        idx = option_list.highlighted
        if idx is not None and 0 <= idx < len(self._visible_models):
            preset = self._visible_models[idx]
        else:
            preset = get_presets()[0]
        preset = self._with_kv(preset)
        return {**preset, "gpu": self._machine_for(preset)}

    def _cycle_machine(self, step: int) -> None:
        """◀ ▶ walk the active provider's machines; the first stop is "per-model" (each row's own)."""
        if len(self.screen_stack) > 1:
            return
        if len(machine_choices(self.active_provider)) < 2:
            return  # one machine only (e.g. Kaggle): nothing to cycle
        stops: list[str | None] = [None, *machine_choices(self.active_provider)]
        current = stops.index(self._machine) if self._machine in stops else 0
        self._machine = stops[(current + step) % len(stops)]
        self._render_view()

    def action_machine_next(self) -> None:
        self._change_field(1)

    def action_machine_prev(self) -> None:
        self._change_field(-1)

    def action_next_field(self) -> None:
        if len(self.screen_stack) > 1:
            return
        self._field = (self._field + 1) % len(_MAIN_FIELDS)
        self._render_view()

    def _change_field(self, step: int) -> None:
        """◀ ▶ on the active control. These apply to the whole list (and are what the Confirm starts from)."""
        if len(self.screen_stack) > 1:
            return
        field = _MAIN_FIELDS[self._field]
        if field == "GPU":
            self._cycle_machine(step)
        elif field == "KV":
            order = KV_PROFILE_ORDER
            self._kv_profile = order[(order.index(self._kv_profile) + step) % len(order)] if self._kv_profile in order else "auto"
            set_ui_pref("ui_kv_profile", self._kv_profile)
            self._render_view()
        elif field == "CTX":
            current = default_ctx_size()
            steps = sorted({*CTX_STEPS, current})
            idx = steps.index(current)
            new = steps[max(0, min(len(steps) - 1, idx + step))]
            save_default_ctx(new)
            self._render_view()
        elif field == "ORDER":
            prev_sort = server_sort_for_order(self._order)
            self._order = _ORDERS[(_ORDERS.index(self._order) + step) % len(_ORDERS)]
            set_ui_pref("ui_order", self._order)
            self._render_view()
            if server_sort_for_order(self._order) != prev_sort:
                self._trending_limit = self._load_step()
                self.action_load_trending()
        elif field == "AUTO-STOP":
            if not PROVIDERS[self.active_provider].info.enforces_timeout:
                self.notify(f"{self.active_provider} ends sessions by its own limits.", severity="warning")
                return
            self._auto_stop = step_timeout(self._auto_stop or DEFAULT_PRESET_TIMEOUT, step, self.active_provider)
            set_ui_pref("ui_auto_stop", self._auto_stop)
            self._render_view()
        elif field == "AGE":
            new = step_filter_value(self._max_age_days, AGE_STEPS, step)
            if new != self._max_age_days:
                self._set_max_age(new)
        elif field == "LIKES":
            new = step_filter_value(self._min_likes, LIKES_STEPS, step)
            if new != self._min_likes:
                self._set_min_likes(new)
        elif field == "DOWNLOADS":
            new = step_filter_value(self._min_downloads, DOWNLOADS_STEPS, step)
            if new != self._min_downloads:
                self._set_min_downloads(new)
        elif field == "DFLASH":
            self._dflash_only = not self._dflash_only  # a switch: either arrow flips it
            set_ui_pref("ui_dflash_only", self._dflash_only)
            self._render_view()
            self._trending_limit = self._load_step()
            self.action_load_trending()
        else:
            self.action_toggle_provider(step)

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
        idx = self.query_one("#model-list", OptionList).highlighted
        if idx is None or not 0 <= idx < len(self._visible_models):
            return
        # the stored entry, not `_selected_preset()`: that one carries the list-wide KV profile and a machine that
        # were only the state of the list at this moment
        preset = {k: v for k, v in self._visible_models[idx].items() if k not in ("kv_profile", "force", "ctx_size")}
        mid = str(preset.get("model_id", ""))
        existing = {str(p.get("model_id", "")) for p in saved_presets()}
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
        elif cmd in ("size", "limit", "days", "likes", "downloads"):
            self._set_fetch(cmd, arg)
        elif cmd in ("context_size", "context", "ctx"):
            self._set_context(arg)
        elif cmd in ("bin_repo", "binrepo"):
            self._set_bin_repo(arg)
        elif cmd == "provider":
            if arg.lower() in PROVIDERS:
                self._set_active_provider(arg.lower())
                self._render_view()
                self._check_provider_ready(arg.lower())
            else:
                choices = ", ".join(PROVIDERS)
                self.notify(
                    f"Usage: /provider <name>  (valid: {choices})"
                    if not arg
                    else f"Unknown provider: {arg!r}  (valid: {choices})",
                    severity="warning",
                )
        elif cmd == "extend":
            try:
                seconds = parse_duration(arg) if arg else 1800
            except ValueError:
                self.notify("Use a duration like 30m or 1h.", severity="error")
                return
            screen = self._sessions_screen
            if screen is None or not screen._panes:
                self.notify("No session to extend.", severity="warning")
                return
            screen.action_extend(seconds)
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
        if event.key == "shift+tab":  # moves between the GPU / KV / CTX / PROVIDER controls
            event.prevent_default()
            event.stop()
            self.action_next_field()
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
        "move_down", "move_up", "launch_preset", "relaunch_last", "favorite_selected", "toggle_provider",
        "open_picker", "open_sessions", "open_settings", "connect_missing", "load_trending",
        "refresh_status", "focus_command", "focus_search", "open_help", "next_field",
    })

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Launcher shortcuts must not leak into other screens (e.g. Enter on the login screen)."""
        if action in self._MAIN_ONLY and len(self.screen_stack) > 1:
            return False
        return True

    def action_focus_search(self) -> None:
        self.query_one("#search", Input).focus()

    def _set_bin_repo(self, arg: str) -> None:
        """`/bin_repo user/modserve-bin`: Colab/Kaggle runs publish and reuse their compiled llama-server there."""
        value = "" if arg.strip().lower() in ("off", "none", "reset", "-") else arg.strip()
        if not arg.strip():
            current = get_bin_repo()
            self.notify(f"Binary cache repo: {current or 'not set'}  (usage: /bin_repo user/repo | off)")
            return
        if not save_bin_repo(value):
            self.notify("Usage: /bin_repo user/repo   (a private Hugging Face repo you own; `off` to clear)", severity="error")
            return
        self.notify(f"Binary cache repo: {value or 'cleared'}. Needs an HF token with write access; the repo is created private.", timeout=7)

    def _set_context(self, arg: str) -> None:
        """`/context_size 128` -> every run defaults to 128k; fit is recomputed (a model's own limit still caps it)."""
        parsed = parse_context_arg(arg)
        if parsed is None:
            self.notify("Usage: /context_size 128   (128k; also 64, 32k, 1m, 131072 or `reset`)", severity="error")
            return
        save_default_ctx(None if parsed == "reset" else int(parsed))
        self._row_gpu.clear()
        self._render_view()
        label = fmt_ctx(default_ctx_size())
        self.notify(
            f"Default context: {label}. Fit is recalculated for it; a model with a smaller limit is capped, "
            "and the Confirm lowers it further if a machine cannot hold it.",
            timeout=7,
        )

    def _set_fetch(self, key: str, arg: str) -> None:
        if key in ("likes", "downloads"):
            parsed = parse_count_arg(arg)
            if parsed is None:
                example = "100" if key == "likes" else "10k"
                self.notify(f"/{key} needs a non-negative count, e.g. /{key} {example} (or any)", severity="error")
                return
            if key == "likes":
                self._set_min_likes(parsed)
            else:
                self._set_min_downloads(parsed)
            return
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
            self._set_max_age(int(val))
            return
        self._trending_limit = self._load_step()
        self.action_load_trending()

    def _set_max_age(self, days: int) -> None:
        self._max_age_days = days
        save_fetch_settings(max_age_days=days)
        self._trending_limit = self._load_step()
        self.action_load_trending()

    def _set_min_likes(self, count: int) -> None:
        self._min_likes = count
        save_fetch_settings(min_likes=count)
        self._trending_limit = self._load_step()
        self.action_load_trending()

    def _set_min_downloads(self, count: int) -> None:
        self._min_downloads = count
        save_fetch_settings(min_downloads=count)
        self._trending_limit = self._load_step()
        self.action_load_trending()

    def action_focus_command(self) -> None:
        inp = self.query_one("#cmd-input", Input)
        inp.focus()
        if not inp.value:
            inp.value = "/"
            inp.cursor_position = 1

    def _launch_in_tab(self, provider_name: str, preset: dict[str, Any]) -> None:
        save_last_launch(provider_name, preset)
        if self._sessions_screen is None:
            self._sessions_screen = SessionsScreen()
            # installed: Esc only hides it. An uninstalled screen is destroyed when popped, with its running tabs.
            self.install_screen(self._sessions_screen, "sessions")
        screen = self._sessions_screen
        if screen not in self.screen_stack:
            self.push_screen(screen)
        self.call_after_refresh(screen.add_run, provider_name, preset)

    def action_open_sessions(self) -> None:
        if self._sessions_screen is None or not self._sessions_screen._panes:
            self.notify("No active runs yet. Press Enter on a model to start.")
            return
        self.push_screen(self._sessions_screen)

    def _load_cached_models(self) -> None:
        """Which repos the Modal volume already holds (one `volume ls`); a hint for the list, never required."""
        if self.active_provider != "modal":
            return
        cached = modal_cached_models()
        if cached:
            self._cached_models = cached
            self._ui(self._render_view)

    def _load_arch_sets(self) -> None:
        """Fetch each image's supported architectures once (3-4 small requests) so rows can flag incompatible models."""
        from src.compat import fetch_supported_archs
        from src.providers import IMAGE_PRESETS

        urls = sorted({p.arch_source for p in IMAGE_PRESETS if p.arch_source})
        loaded = [fetch_supported_archs(u) is not None for u in urls]  # every URL: `any()` would stop at the first
        if any(loaded):
            try:
                self._ui(self._render_view)
            except Exception:  # app already closed
                pass

    def _enrich_favorites(self) -> None:
        """Saved favorites predate the listing hints: fetch them once (one request each), then persist."""
        missing = [str(p["model_id"]) for p in saved_presets() if not p.get("quants")]
        if missing and not getattr(self, "_enriching", False):
            self._enriching = True
            self.run_worker(lambda: self._enrich_worker(missing), thread=True, exclusive=True, group="favorite-hints")

    def _enrich_worker(self, repos: list[str]) -> None:
        changed = False
        try:
            for repo in repos:
                hints = fetch_repo_hints(repo, get_hf_token() or None)
                if hints:
                    changed |= update_preset_hints(repo, hints)
        finally:
            self._enriching = False
            if changed:
                try:
                    self._ui(self._render_view)
                except Exception:  # app already closed
                    pass

    def _ui(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        """Run `fn` on the UI thread from a worker; an app that already closed is not an error."""
        if not self.is_running:
            return
        try:
            self.call_from_thread(fn, *args, **kwargs)
        except Exception:
            pass

    def _highlighted_preset(self) -> dict[str, Any] | None:
        idx = self.query_one("#model-list", OptionList).highlighted
        if idx is not None and 0 <= idx < len(self._visible_models):
            return self._visible_models[idx]
        return None

    def _detail_text(self, preset: dict[str, Any]) -> str:
        preset = self._with_kv(preset)
        bits: list[str] = []
        if preset.get("arch"):
            bits.append(rich_escape(str(preset["arch"])))
        if preset.get("params_b") is not None:
            bits.append(f"{preset['params_b']:g}B")
        if preset.get("ctx_len"):
            bits.append(f"ctx {fmt_ctx(int(preset['ctx_len']))}")
        if preset.get("n_files"):
            bits.append(f"{preset['n_files']} quant" + ("s" if preset["n_files"] != 1 else ""))
        if preset.get("likes") is not None:
            bits.append(f"♥ {fmt_count(int(preset['likes']))}")
        if preset.get("downloads") is not None:
            bits.append(f"↓ {fmt_count(int(preset['downloads']))}")
        if preset.get("dflash"):
            bits.append("⚡ DFlash-2")
        if str(preset.get("model_id", "")) in self._cached_models:
            bits.append("[#3fa36a]● cached on Modal: no download on a cold start[/]")
        if not self._external():
            run_image = preset_image(preset, self._engine.name, self.active_provider)
            default_image = resolve_docker_image(str(preset.get("model_id", "")), "", str(preset.get("gguf_filename", "")), self._engine.name)
            if run_image and default_image and run_image != default_image:
                bits.append("[#d4a72c]runs on upstream llama.cpp (no TurboQuant)[/]")  # arch needs a newer image than the default
        line1 = " · ".join(bits) if bits else "[dim]no GGUF metadata[/]"
        files = cached_repo_files(str(preset.get("model_id", "")))
        if files is not None and files.models:
            ctx = effective_ctx(preset)
            gpu = self._machine_for(preset)
            allowed = kv_cache_types_for_image(preset_image(preset, self._engine.name, self.active_provider))
            opts = file_options(files, self.active_provider, gpu, ctx, file_cache_arg(preset, allowed, self._kv_types()), allowed)
            lo, hi = min(o.size_gb for o in opts), max(o.size_gb for o in opts)
            best = next((o for o in opts if o.recommended), None)
            where = machine_label(self.active_provider, gpu)
            from src.gguf_files import default_model_index

            default = files.models[default_model_index(files.models)]
            default_opt = next((o for o in opts if o.filename == default.filename), None)
            note = ""
            if best and default_opt is not None and default_opt.status == "too_big" and best.filename != default.filename:
                note = f"[#d4a72c]default {default.quant} too big[/] · "  # the row sizes the default quant; this explains it
            line2 = (
                f"{lo:.1f}–{hi:.1f} GB · {note}[#3fa36a]★ {best.quant} {best.size_gb:.1f} GB fits {where}[/]"
                if best else f"{lo:.1f}–{hi:.1f} GB · [#d4574c]no quant fits {where}[/]"
            )
        else:
            state = repo_files_state(str(preset.get("model_id", "")))
            if state == "fetching":
                line2 = f"{_spin_glyph(self._fx)} fetching file sizes from Hugging Face… [dim]auto GPU re-evaluates when they arrive[/]"
            elif state == "failed":
                line2 = "[#d4574c]✗ could not load file sizes[/] [dim](Enter opens the picker and retries)[/]"
            else:
                line2 = f"[dim]◌ waiting: pause {_DWELL_SECONDS:g}s on this row to load file sizes, or press Enter[/]"
        return f"{line1}\n{line2}"

    def _update_detail(self) -> None:
        preset = self._highlighted_preset()
        self.query_one("#detail", Static).update(self._detail_text(preset) if preset else "")

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id != "model-list":
            return
        self._update_detail()
        if self._dwell_timer is not None:
            self._dwell_timer.stop()
            self._dwell_timer = None
        preset = self._highlighted_preset()
        repo = str(preset.get("model_id", "")) if preset else ""
        if repo and cached_repo_files(repo) is None:
            if repo_files_state(repo) != "fetching":
                set_repo_files_state(repo, "waiting")
            self._update_detail()
            self._dwell_timer = self.set_timer(_DWELL_SECONDS, lambda: self._prefetch_files(repo))

    def _prefetch_files(self, repo: str) -> None:
        if cached_repo_files(repo) is not None:
            return
        if self._files_inflight:
            self._pending_repo = repo  # remembered: loaded as soon as the running request ends (if still highlighted)
            return
        self._files_inflight = True
        set_repo_files_state(repo, "fetching")
        self._update_detail()
        self.run_worker(lambda: self._prefetch_worker(repo), thread=True, exclusive=True, group="repo-files")

    def _prefetch_worker(self, repo: str) -> None:
        files = None
        try:
            files = load_repo_files(repo, get_hf_token() or None)
        finally:
            set_repo_files_state(repo, "idle" if files is not None else "failed")
            try:
                self.call_from_thread(self._after_files, repo)
            except Exception:  # app already closed
                self._files_inflight = False

    def _after_files(self, repo: str) -> None:
        """File data arrived: refresh the detail panel and re-evaluate that row's automatic machine."""
        self._files_inflight = False
        pending, self._pending_repo = self._pending_repo, ""
        current = self._highlighted_preset()
        if pending and pending != repo and current is not None and str(current.get("model_id", "")) == pending:
            self.call_after_refresh(self._prefetch_files, pending)  # the user rested on another row meanwhile
        self._update_detail()
        option_list = self.query_one("#model-list", OptionList)
        for i, preset in enumerate(self._visible_models):
            if str(preset.get("model_id", "")) == repo and i < option_list.option_count and i < len(self._row_markers):
                before = self._row_gpu.get(repo)
                template = f"{self._row_markers[i]} {self._model_row(preset, star=_STAR_TOKEN)}"
                if i < len(self._row_templates):
                    self._row_templates[i] = template
                option_list.replace_option_prompt_at_index(i, template.replace(_STAR_TOKEN, _fade_star(self._fx // 2)))
                after = self._row_gpu.get(repo)
                if before and after and before != after and not self._machine:
                    short = repo.rsplit("/", 1)[-1]
                    self.notify(
                        f"{short}: exact sizes loaded, auto machine {machine_label(self.active_provider, before)} → "
                        f"{machine_label(self.active_provider, after)}",
                        timeout=6,
                    )

    def action_launch_preset(self) -> None:
        option_list = self.query_one("#model-list", OptionList)
        idx = option_list.highlighted
        if idx is not None and idx == len(self._visible_models) and self._has_more:
            self._trending_limit += self._load_step()
            self.action_load_trending()
            return
        if not self._visible_models:
            self.notify("No model selected: nothing to launch (offline? try /trending or a search).", severity="warning")
            return
        preset = self._selected_preset()
        provider = self.active_provider

        def _confirm(final: dict[str, Any]) -> None:
            self._open_confirm(provider, final)

        def _picked(result: dict[str, Any] | None) -> None:
            if result is None:  # Esc: back to the list
                return
            final = {**preset, **result}
            if self._machine is None and result.get("gpu") == preset.get("gpu"):
                # Automatic machine and the user did not change it: re-evaluate on the exact file chosen
                # (cheapest machine that fits, same rule as the list and the CLI).
                ctx = effective_ctx(final)
                final["gpu"] = effective_machine(
                    provider, final, ctx,
                    need_fn=lambda g: need_on(final, provider, g, ctx, self._engine.name, self._kv_types())[0],
                )
            _confirm(final)

        # One quant and no drafter: nothing to choose. Unknown (no hints) or several files: ask.
        if preset.get("gguf_filename") or (preset.get("n_files") == 1 and not preset.get("dflash")) or not self._engine.model_format == "gguf":
            _confirm(preset)
        else:
            self.push_screen(FilePickerScreen(provider, dict(preset)), _picked)  # a copy: the picker edits gpu in place

    def on_unmount(self) -> None:
        if self._sessions_screen is not None:
            self._sessions_screen.stop_all()

    def _open_confirm(self, provider: str, preset: dict[str, Any]) -> None:
        def _done(ok: bool | None) -> None:
            if ok:
                self._launch_in_tab(str(preset.get("provider") or provider), preset)

        self.push_screen(ConfirmScreen(provider, preset), _done)

    def action_relaunch_last(self) -> None:
        saved = get_last_launch()
        if not saved:
            self.notify("No previous launch saved yet.", severity="warning")
            return
        statuses = self._statuses if self._statuses is not None else get_all_provider_statuses()
        provider, preset, notes = resolve_last_launch(saved, self.active_provider, statuses)
        for note in notes:
            self.notify(note, severity="warning")
        self._open_confirm(provider, preset)

    def action_open_picker(self) -> None:
        if not self._visible_models:
            return  # nothing selected: do not open the editor on the built-in placeholder
        self.push_screen(PickerScreen(self.active_provider, self._selected_preset()))

    def action_open_help(self) -> None:
        if len(self.screen_stack) == 1:
            self.push_screen(HelpScreen())

    def action_open_settings(self) -> None:
        self.push_screen(SettingsScreen(self.active_provider))

    def action_toggle_provider(self, step: int = 1) -> None:
        if len(self.screen_stack) > 1:
            return
        names = [s.name for s in self._statuses] if self._statuses else list(PROVIDERS)
        if not names:
            return
        idx = names.index(self.active_provider) if self.active_provider in names else 0
        next_name = names[(idx + step) % len(names)]
        self._set_active_provider(next_name)
        self._render_view()
        self._check_provider_ready(next_name)

    def action_refresh_status(self) -> None:
        self._render_view()
        self.refresh_balances()

    def action_load_trending(self, silent: bool = False) -> None:
        self._trending_seq += 1
        seq = self._trending_seq
        self._loading_trending = True
        self._render_view()
        max_b = self._max_params_b
        fmt = self._engine.model_format
        if not silent:
            label = f"searching '{self._search_query}'" if self._search_query else "trending"
            self.notify(f"Fetching HF {fmt.upper() or 'text-generation'} {label} (<={int(max_b)}B)...")
        limit = self._trending_limit
        max_age = self._max_age_days
        min_likes = self._min_likes
        min_downloads = self._min_downloads
        sort = server_sort_for_order(self._order)
        dflash_only = self._dflash_only
        query = self._search_query

        def _worker() -> None:
            presets = fetch_trending_gguf_presets(
                max_params_b=max_b,
                limit=limit,
                search=query,
                max_age_days=max_age,
                model_format=fmt,
                min_likes=min_likes,
                min_downloads=min_downloads,
                sort=sort,
                dflash_only=dflash_only,
            )
            self._ui(self._apply_trending, seq, presets, max_b, fmt, query, silent)

        self.run_worker(_worker, thread=True, exclusive=True, group="trending")

    def _apply_trending(
        self,
        seq: int,
        presets: list[dict[str, Any]],
        max_b: float,
        fmt: str,
        query: str,
        silent: bool,
    ) -> None:
        if seq != self._trending_seq:
            return
        self._loading_trending = False
        if not presets:
            self._trending = []  # a search with no hits must not leave the previous results on screen
            self._has_more = False
            self._load_note = "offline or no match" if query or not silent else "offline or no results"
            self._render_view()
            if not silent:
                self.notify(
                    f"No {fmt.upper() or 'text-generation'} models found (offline or no match).",
                    severity="warning",
                )
            return
        self._trending = presets
        self._has_more = bool(getattr(presets, "has_more", len(presets) >= self._trending_limit))
        self._load_note = ""
        self._fx_fade = True
        self._render_view()
        if not silent:
            self.notify(f"Loaded {len(presets)} model(s) (<={int(max_b)}B).")

    def action_connect_missing(self) -> None:
        if isinstance(self.screen, SplashScreen):
            self._connect_pending = True  # ask once the splash is gone
        elif len(self.screen_stack) == 1:
            self.push_screen(ConnectScreen())
