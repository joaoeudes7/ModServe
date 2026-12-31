import asyncio
import math

import pytest
from rich.text import Text

from src.tui import splash
from src.tui.app import ConnectScreen, ModserveApp


def test_diamond_bounces_to_the_chip_and_comes_to_rest():
    heights = [splash.motion(i / 30)[2] for i in range(int(splash.DURATION * 30) + 1)]
    assert min(heights) == splash._TOP and heights[0] > splash._TOP
    assert max(heights) > splash._REST  # the M gives way on impact
    assert heights[-1] == splash._REST


def test_the_middle_of_the_m_pushes_past_rest():
    bends = [splash.membrane(i / 60) for i in range(int(splash.DURATION * 60))]
    assert max(bends) > 7 and min(bends) < -2


def test_every_frame_fits_the_canvas():
    for i in range(int(splash.DURATION * 30) + 1):
        lines = Text.from_markup(splash.frame(i / 30)).plain.split("\n")
        assert len(lines) == 20 and all(len(line) <= 27 for line in lines)


def test_the_chip_rounds_the_square_which_spins_and_squares_up_at_the_end():
    before_chip, after_chip = 0.8, 2.3
    assert splash._roundness(before_chip) == 0 and splash.angle(before_chip) == 0
    assert splash._roundness(after_chip) == 1
    assert splash._roundness(splash.DURATION) == 0
    quarters = splash.angle(splash.DURATION) / (math.pi / 2)
    assert quarters == pytest.approx(round(quarters))  # lands as the logo's diamond
    assert splash.angle(splash.DURATION) > splash.angle(after_chip) > 0


def test_launcher_loads_underneath_and_asks_to_connect_afterwards(monkeypatch):
    for name in ("action_load_trending", "refresh_balances", "_enrich_favorites", "_load_arch_sets",
                 "_load_cached_models", "_check_cli_updates"):
        monkeypatch.setattr(ModserveApp, name, lambda self, **kwargs: None)

    async def run() -> None:
        app = ModserveApp(splash=True)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert isinstance(app.screen, splash.SplashScreen)
            app.query_one("#model-list")  # loaders reach the launcher behind the splash
            app._render_view()
            app.action_connect_missing()
            await pilot.press("x")
            await pilot.pause()
            assert isinstance(app.screen, ConnectScreen)

    asyncio.run(run())
