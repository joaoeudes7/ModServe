"""Opening animation: the logo's M is a trampoline that sends the diamond (the model) to a GPU chip.

Drawn in braille (2x4 dots per cell, roughly square), so motion is sub-cell and lines stay thin.
"""

from __future__ import annotations

import math
import time
from typing import Any

from rich.color import Color, blend_rgb
from textual.app import ComposeResult
from textual.screen import ModalScreen
from textual.widgets import Static

_GREEN, _MINT, _DIM, _BG = "#3fa36a", "#d6ffe6", "#3a4a41", "#0d0f0e"
_SCALE = 1.5  # dots per unit of the geometry below
_COLS, _ROWS = 27, 18
_CX = 17.5  # horizontal centre, in dots
_REST, _TOP = 31.0, 8.0  # diamond centre resting in the M / inside the chip
_RADIUS = 7.8  # dots from the centre to the tip of the sharp diamond


def _drop(u: float) -> float:
    """The opening fall, from below the chip: the model has not been through it yet."""
    return 19 + (_REST - 19) * u * u


def _fall(u: float) -> float:
    """Constant gravity from the chip down to the M."""
    return _TOP + (_REST - _TOP) * u * u


def _rise(u: float) -> float:
    """The same parabola backwards: fast at launch, still at the apex."""
    return _fall(1 - u)


def _dip(depth: float) -> Any:
    return lambda u: _REST + depth * math.sin(math.pi * u)


def _hop(height: float) -> Any:
    return lambda u: _REST - height * 4 * u * (1 - u)


def _settle(u: float) -> float:
    return _REST + 2.2 * math.exp(-4 * u) * math.sin(3 * math.pi * u)


def _hold(y: float) -> Any:
    return lambda u: y


# (name, seconds, diamond height over the phase's own 0..1 clock)
_PHASES = (
    ("drop", 0.32, _drop),
    ("dip", 0.22, _dip(8.0)),
    ("rise", 0.55, _rise),
    ("work", 0.60, _hold(_TOP)),
    ("fall", 0.45, _fall),
    ("dip", 0.20, _dip(6.0)),
    ("hop", 0.34, _hop(6.0)),
    ("dip", 0.14, _dip(3.5)),
    ("settle", 0.35, _settle),
    ("name", 1.6, _hold(_REST)),  # fades in, then holds so it can be read
)
DURATION = sum(seconds for _, seconds, _ in _PHASES)
# Quarter turns made in each phase: none before the GPU; the circle it becomes there spins until it settles.
_TURNS = (0, 0, 0, 1, 4, 2, 3, 1, 2, 0)


def motion(t: float) -> tuple[str, float, float]:
    """(phase, phase progress 0..1, diamond height) at `t` seconds."""
    for name, seconds, height in _PHASES:
        if t < seconds:
            u = max(t, 0.0) / seconds
            return name, u, height(u)
        t -= seconds
    return "name", 1.0, _REST


def angle(t: float) -> float:
    """How far the square has rolled, in radians, at `t` seconds."""
    quarters = 0.0
    for (_, seconds, _), turns in zip(_PHASES, _TURNS):
        quarters += turns * min(max(t / seconds, 0.0), 1.0)
        t -= seconds
    return quarters * math.pi / 2


def _smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _roundness(t: float) -> float:
    """0 (square) to 1 (circle): the chip rounds it, and it squares up again as it settles."""
    rounded = 0.0
    for name, seconds, _ in _PHASES:
        if name == "work":
            rounded = _smooth(t / (seconds * 0.7))
        elif name == "settle":
            return rounded * (1 - _smooth(t / seconds))
        t -= seconds
    return rounded


def membrane(t: float) -> float:
    """How far the middle of the M is from rest (+ down). Under load it follows the diamond; on release it snaps
    up past rest, which is the push, and rings down. The legs never move."""
    clock, push, since = t, 0.0, 0.0
    for name, seconds, height in _PHASES:
        if clock < seconds:
            if name == "dip":
                return height(max(clock, 0.0) / seconds) - _REST
            break
        clock -= seconds
        if name == "dip":
            push, since = height(0.5) - _REST, clock
        else:
            since = clock
    return -0.8 * push * math.exp(-9 * since) * math.sin(22 * since)


def _mix(a: str, b: str, amount: float) -> str:
    return blend_rgb(Color.parse(a).get_truecolor(), Color.parse(b).get_truecolor(), amount).hex


def frame(t: float) -> str:
    """Rich markup of the animation at `t` seconds."""
    phase, u, y = motion(t)
    dots: dict[tuple[int, int], tuple[int, str]] = {}

    def dot(x: float, py: float, color: str) -> None:
        px, qy = round(x), round(py)
        if 0 <= px < _COLS * 2 and 0 <= qy < _ROWS * 4:
            key = (px // 2, qy // 4)
            bit = ((0x01, 0x02, 0x04, 0x40), (0x08, 0x10, 0x20, 0x80))[px % 2][qy % 4]
            dots[key] = (dots.get(key, (0, ""))[0] | bit, color)

    def line(x0: float, y0: float, x1: float, y1: float, color: str) -> None:
        x0, y0, x1, y1 = x0 * _SCALE, y0 * _SCALE, x1 * _SCALE, y1 * _SCALE
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) * 2 + 1
        for i in range(steps + 1):
            dot(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps, color)

    # The chip: a thin square with pins, glowing while it works.
    glow = math.sin(math.pi * u) if phase == "work" else 0.0
    chip = _mix(_DIM, _MINT, glow)
    for x0, y0, x1, y1 in ((12, 2, 23, 2), (12, 14, 23, 14), (11, 3, 11, 13), (24, 3, 24, 13)):
        line(x0, y0, x1, y1, chip)
    for offset in (14, 17.5, 21):
        line(offset, 0, offset, 1, chip)
        line(offset, 15, offset, 16, chip)
    for offset in (5, 8, 11):
        line(8, offset, 10, offset, chip)
        line(25, offset, 27, offset, chip)

    # The M: its V is the membrane, pushed down by whatever the diamond sinks below rest.
    vertex = 39 + membrane(t)
    for x in (4, 31):
        line(x, 30, x, 46, _GREEN)
    line(4, 30, _CX, vertex, _GREEN)
    line(_CX, vertex, 31, 30, _GREEN)

    # The diamond: stretches with speed, flattens on contact.
    speed = abs(motion(t + 0.02)[2] - motion(t - 0.02)[2]) / 0.04
    stretch = min(speed / 120, 1.0) * 0.3
    if phase == "dip":
        stretch = -0.35 * math.sin(math.pi * u)
    # A superellipse: a square when the power is high, a circle at 2. Rotating it makes it roll.
    roundness = _roundness(t)
    power = 2 + 10 * (1 - roundness) ** 2
    half = _RADIUS * (0.72 + 0.12 * roundness)
    turn = math.pi / 4 + angle(t)
    cos, sin = math.cos(turn), math.sin(turn)
    reach = int(_RADIUS * 1.4) + 1
    cx, cy = _CX * _SCALE, y * _SCALE
    # A hole that orbits with the turn: without it a spinning circle (or square) looks still.
    spin = (angle(t + 0.04) - angle(t - 0.04)) / 0.08
    hole = half * 0.3 if spin > 1 and roundness > 0.5 else 0.0
    hx, hy = half * 0.5 * math.cos(angle(t)), half * 0.5 * math.sin(angle(t))
    for py in range(int(cy) - reach, int(cy) + reach + 1):
        for px in range(int(cx) - reach, int(cx) + reach + 1):
            sx, sy = (px - cx) / (1 - stretch), (py - cy) / (1 + stretch)
            a, b = sx * cos + sy * sin, sy * cos - sx * sin
            if abs(a / half) ** power + abs(b / half) ** power <= 1.1 and math.hypot(sx - hx, sy - hy) > hole:
                dot(px, py, _MINT)

    rows = []
    for row in range(_ROWS):
        cells = []
        for col in range(_COLS):
            bits, color = dots.get((col, row), (0, ""))
            cells.append(f"[{color}]{chr(0x2800 + bits)}[/]" if bits else " ")
        rows.append("".join(cells))
    fade = min(u * 5, 1.0) if phase == "name" else 0.0
    name = f"[{_mix(_BG, _GREEN, fade)}]{'modserve'.center(_COLS)}[/]" if fade else " " * _COLS
    return "\n".join(rows) + f"\n\n{name}"


class SplashScreen(ModalScreen[None]):
    """Short opening animation; any key or click skips it."""

    CSS = f"""
    SplashScreen {{ align: center middle; background: {_BG}; }}
    #splash-art {{ width: {_COLS}; height: auto; }}
    """

    def compose(self) -> ComposeResult:
        yield Static(frame(0), id="splash-art")

    def on_mount(self) -> None:
        self._start = time.monotonic()
        self._timer = self.set_interval(1 / 30, self._tick)

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._start
        if elapsed >= DURATION:
            self._close()
            return
        self.query_one("#splash-art", Static).update(frame(elapsed))

    def _close(self) -> None:
        self._timer.stop()
        if self.is_current:
            self.dismiss()

    def on_key(self, event: Any) -> None:
        event.stop()
        self._close()

    def on_click(self) -> None:
        self._close()
