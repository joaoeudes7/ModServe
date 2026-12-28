import asyncio

import pytest

pytest.importorskip("textual")

from textual.app import App  # noqa: E402
from textual.widgets import Static  # noqa: E402

from src.tui.app import ConfirmScreen  # noqa: E402
from src.tui.state import machine_options  # noqa: E402

PRESET = {"model_id": "org/model-27B-GGUF", "params_b": 27.0, "gpu": "A100", "timeout": "4h", "cache": "q8_0"}


class _Host(App):
    def __init__(self, screen):
        super().__init__()
        self._screen = screen
        self.result = "unset"

    def on_mount(self) -> None:
        self.push_screen(self._screen, lambda r: setattr(self, "result", r))


def test_machine_options_flag_cheapest_fitting_machine():
    opts = machine_options("modal", 27.0, 32768, "q8_0")
    assert [o.name for o in opts if o.recommended] == ["A100"]
    assert next(o for o in opts if o.name == "T4").status == "too_big"
    assert machine_options("modal", None, 32768, "q8_0")[0].status == "unknown"


@pytest.mark.parametrize(
    ("extra", "warns", "expect_in", "expect_out"),
    [
        ({"gpu": "T4"}, True, [], []),
        ({"gpu": "A100"}, False, [], []),
        ({"gpu": "L4"}, True, [], []),
        (
            {"gpu": "L4", "file_gb": 10.0, "dflash_gb": 2.96, "gguf_filename": "dir/m-IQ2_XXS.gguf", "ctx_size": 32768},
            False,
            ["m-IQ2_XXS.gguf"],
            ["dir/"],
        ),
    ],
)
def test_confirm_vram_warning_and_file_based_fit(extra, warns, expect_in, expect_out):
    async def run():
        app = _Host(ConfirmScreen("modal", {**PRESET, **extra}, check_arch=False))
        async with app.run_test():
            return " ".join(str(w.render()) for w in app.screen.query(Static))

    texts = asyncio.run(run())
    assert ("does not have enough VRAM" in texts) is warns
    assert all(s in texts for s in expect_in)
    assert all(s not in texts for s in expect_out)


def _repo_files():
    from src.gguf_files import group_repo_files

    return group_repo_files([
        ("m-Q8_0.gguf", 28_800_000_000),
        ("m-Q4_K_M.gguf", 16_600_000_000),
        ("m-IQ2_XS.gguf", 7_600_000_000),
        ("m-BF16.gguf", 54_000_000_000),
        ("dflash-m-Q4_0.gguf", 1_570_000_000),
        ("dflash-m-Q8_0.gguf", 2_960_000_000),
    ])


@pytest.mark.parametrize(
    ("gpu", "cache", "keys", "uncheck_dflash", "expected_gpu", "expected_dflash"),
    [
        ("A100", "auto", ["enter"], False, None, "dflash-m-Q4_0.gguf"),
        ("A100", "auto", ["enter"], True, None, None),
        ("A100", "q8_0", ["right", "enter"], False, "A100-80GB", "dflash-m-Q4_0.gguf"),
        ("A100", "q8_0", ["escape"], False, "CANCEL", None),
    ],
)
def test_file_picker_selection_gpu_dflash_and_escape(monkeypatch, gpu, cache, keys, uncheck_dflash, expected_gpu, expected_dflash):
    from src.tui import state
    from src.tui.app import FilePickerScreen

    monkeypatch.setitem(state._REPO_FILES, "org/model-27B-GGUF", _repo_files())

    async def run():
        app = _Host(FilePickerScreen("modal", {**PRESET, "gpu": gpu, "cache": cache}))
        async with app.run_test() as pilot:
            await pilot.pause()
            if uncheck_dflash:
                await pilot.click("#dflash-box")
                await pilot.pause()
            for key in keys:
                await pilot.press(key)
                await pilot.pause()
        return app.result

    result = asyncio.run(run())
    if expected_gpu == "CANCEL":
        assert result is None
    else:
        assert result["gguf_filename"] == "m-Q4_K_M.gguf"  # best quality that fits comfortably; preserved across GPU change
        if expected_gpu is not None:
            assert result["gpu"] == expected_gpu
        if expected_dflash is None:
            assert "dflash_file" not in result
        else:
            assert result["dflash_file"] == expected_dflash


def test_cache_auto_resolves_per_image(turbo_default):
    from src.providers import DEFAULT_DOCKER_IMAGE, UPSTREAM_CUDA_IMAGE
    from src.tui.state import resolve_preset_cache

    assert resolve_preset_cache({"model_id": "o/x", "cache": "auto"}) == "turbo4"  # default image has TurboQuant
    assert resolve_preset_cache({"model_id": "o/x", "cache": "auto", "dflash_file": "d.gguf"}) == "q8_0"  # mainline: none
    assert resolve_preset_cache({"model_id": "o/x", "cache": "auto"}, kv_types=False) == "—"
    del DEFAULT_DOCKER_IMAGE, UPSTREAM_CUDA_IMAGE


def test_confirm_changes_gpu_with_arrow_keys():
    async def run():
        preset = {**PRESET, "gpu": "T4"}
        app = _Host(ConfirmScreen("modal", preset, check_arch=False))
        async with app.run_test() as pilot:
            await pilot.press("right")  # T4 -> L4
            await pilot.pause()
            main = str(app.screen.query_one("#confirm-main", Static).render())
            first = preset["gpu"]
            await pilot.press("left", "left")  # L4 -> T4 -> wraps to the largest machine
            await pilot.pause()
            await pilot.press("enter")
        return first, preset["gpu"], main, app.result

    first, last, main, result = asyncio.run(run())
    assert first == "L4" and "L4 24G" in main
    assert last == "H100" and result is True


def test_confirm_context_slider_cap_adjust_and_fit():
    async def run(preset, press_key):
        app = _Host(ConfirmScreen("modal", preset, check_arch=False))
        async with app.run_test() as pilot:
            shown = [str(app.screen.query_one("#confirm-main", Static).render())]
            if press_key:
                await pilot.press(press_key)
                await pilot.pause()
                shown.append(str(app.screen.query_one("#confirm-main", Static).render()))
                if press_key == "up" and preset.get("ctx_len") == 32768:
                    await pilot.press("down")
                    await pilot.pause()
                    shown.append(str(app.screen.query_one("#confirm-main", Static).render()))
        return shown, preset

    shown, preset = asyncio.run(run({**PRESET, "ctx_len": 32768}, "up"))
    assert "32k" in shown[0] and "model limit 32k" in shown[0] and "at the limit" in shown[0]
    assert "32k" in shown[1] and preset["ctx_size"] == 16384
    assert "16k" in shown[2]
    unknown, _ = asyncio.run(run({**PRESET}, None))
    assert "model limit unknown" in unknown[0]

    a100, p_a100 = asyncio.run(run({**PRESET, "gpu": "A100", "ctx_len": 262144, "ctx_size": 32768, "quants": ["Q4_K_M"], "file_gb": 16.6}, "up"))
    assert "●" in a100[0] and "model limit 256k" in a100[0]
    assert p_a100["ctx_size"] == 65536 and "64k" in a100[1]
    l4, _ = asyncio.run(run({**PRESET, "gpu": "L4", "ctx_len": 262144, "ctx_size": 32768, "quants": ["Q4_K_M"], "file_gb": 16.6}, "up"))
    assert "×" in l4[0] and ("tight only" in l4[0] or "comfortable up to" in l4[0])


def test_context_limit_comes_from_model_data(monkeypatch):
    from src.gguf_files import RepoGgufs
    from src.tui import state

    assert state.model_ctx_limit({"model_id": "o/x", "ctx_len": 131072}) == 131072
    monkeypatch.setitem(state._REPO_FILES, "o/y", RepoGgufs(ctx_len=65536))
    assert state.model_ctx_limit({"model_id": "o/y"}) == 65536  # learned when the repo was opened
    assert state.effective_ctx({"model_id": "o/y", "ctx_size": 500000}) == 65536
    assert state.effective_ctx({"model_id": "o/z", "ctx_size": 8192}) == 8192


def test_detail_panel_status_and_auto_machine_reevaluates_after_files(monkeypatch, tmp_path):
    from src.tui import state
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    preset = {"model_id": "org/model-27B-GGUF", "params_b": 27.0, "gpu": "A100", "timeout": "4h", "cache": "auto",
              "n_files": 4, "quants": ["IQ2_XS", "Q4_K_M", "Q8_0", "BF16"]}

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            app._trending = [preset]
            app._render_view()
            await pilot.pause()
            waiting = app._detail_text(preset)
            row_before = app._model_row(preset)
            state.set_repo_files_state(preset["model_id"], "fetching")
            fetching = app._detail_text(preset)
            state.set_repo_files_state(preset["model_id"], "failed")
            failed = app._detail_text(preset)
            state.set_repo_files_state(preset["model_id"], "idle")
            # files arrive: the default quant (Q4_K_M, 16.6 GB) is much smaller than "27B x 0.75"
            from dataclasses import replace

            from src.gguf_meta import ModelDims

            dims = ModelDims(arch="x", n_layer=64, kv_head_sum=64 * 4.0, head_dim_sum=512)
            state._REPO_FILES[preset["model_id"]] = replace(_repo_files(), dims=dims)
            app._after_files(preset["model_id"])
            row_after = app._model_row(preset)
            ready = app._detail_text(preset)
            exact_ctx = app._detail_text({"model_id": "o/m-4B-GGUF", "ctx_len": 131072})
            rounded_ctx = app._detail_text({"model_id": "o/m-4B-GGUF", "ctx_len": 220000})
        return waiting, fetching, failed, ready, row_before, row_after, exact_ctx, rounded_ctx

    try:
        waiting, fetching, failed, ready, before, after, exact_ctx, rounded_ctx = asyncio.run(run())
    finally:
        state._REPO_FILES.pop(preset["model_id"], None)
        state._REPO_STATE.pop(preset["model_id"], None)
    assert "waiting" in waiting and "fetching" in fetching and "could not load" in failed
    assert "★ Q4_K_M" in ready
    assert "≈ estimate" in before and "≈ estimate" not in after  # the header arrived: the row became data
    assert "ctx 128k" in exact_ctx and "ctx 220k" in rounded_ctx


def test_unconfirmed_rows_read_as_estimates_and_firm_up_with_hints(monkeypatch, tmp_path):
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr("src.tui.app.ModserveApp._enrich_favorites", lambda self: None)
    base = {"model_id": "nvidia/m-4B-GGUF", "params_b": 4.0, "gpu": "T4", "timeout": "4h", "cache": "auto"}

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            from src.gguf_files import RepoGgufs
            from src.gguf_meta import ModelDims
            from src.tui import state

            known = {**base, "quants": ["BF16"], "n_files": 1}
            guess_row = app._model_row(base)  # parameters only
            hinted_only = app._model_row(known)  # quant names but no header yet: still an estimate
            dims = ModelDims(arch="x", n_layer=32, kv_head_sum=32 * 8.0, head_dim_sum=256)
            state._REPO_FILES[base["model_id"]] = RepoGgufs(dims=dims)
            try:
                return guess_row, app._model_row(known), hinted_only
            finally:
                state._REPO_FILES.pop(base["model_id"], None)

    guess, confirmed, hinted_only = asyncio.run(run())
    assert "≈ estimate" in guess and "~T4" in guess  # parameter-only guess is marked, not shown as a fit
    assert "≈ estimate" in hinted_only  # quant names alone still leave the KV cache term a flat guess
    assert "≈ estimate" not in confirmed and "~T4" not in confirmed  # real model dimensions: now it is data


def test_arch_check_is_unknown_until_every_image_set_is_loaded():
    from src.compat import check_image_arch
    from src.providers import TURBO_CUDA_IMAGE, IMAGE_PRESETS

    turbo = next(p for p in IMAGE_PRESETS if p.image == TURBO_CUDA_IMAGE)
    only_turbo = lambda url: frozenset({"llama"}) if url == turbo.arch_source else None  # noqa: E731
    verdict = check_image_arch(TURBO_CUDA_IMAGE, "o/x", arch_of=lambda m, t: "newarch", archs_for=only_turbo)
    assert verdict.status == "unknown"  # upstream's set is not loaded: must not claim "no image supports it"


def test_layout_fits_terminal_widths(monkeypatch, tmp_path):
    from rich.text import Text
    from textual.widgets import OptionList

    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    preset = {"model_id": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "params_b": 30.0, "gpu": "A100", "timeout": "4h", "cache": "auto"}

    async def run(width):
        app = ModserveApp()
        async with app.run_test(size=(width, 30)) as pilot:
            await pilot.pause(0.2)
            plain_bar = Text.from_markup(app._fx_topbar_tail.replace("{dot}", "●")).plain
            filter_bar = Text.from_markup(str(app.query_one("#filterbar", Static).render())).plain
            row = Text.from_markup("★ " + app._model_row(preset)).plain
            inner = app.query_one("#model-list", OptionList).size.width - 4  # option padding + scrollbar gutter
            return plain_bar, filter_bar, len(row), inner

    for width in (70, 80, 100, 120, 160):
        plain_bar, filter_bar, row_len, inner = asyncio.run(run(width))
        assert len(filter_bar) <= width - 2, (width, len(filter_bar), filter_bar)
        assert all(k in filter_bar for k in ("DFL" if width < 155 else "DFLASH", "AGE", "LIKES")), (width, filter_bar)
        assert ("DL" if width < 155 else "DOWNLOADS") in filter_bar
        if width <= 120:
            assert len(plain_bar) <= width - 2, (width, len(plain_bar), plain_bar)  # nothing is clipped
            assert all(k in plain_bar for k in ("GPU", "KV", "CTX", "PROV", "ORD", "STOP")), (width, plain_bar)
        else:
            assert "help" in plain_bar  # wide terminals keep the extras
        if width >= 80:
            assert row_len <= inner, (width, row_len, inner)


def test_double_confirm_sets_force_only_for_vram_overflow():
    from types import SimpleNamespace

    from src.tui.state import build_run_argv

    assert "--force" in build_run_argv("modal", "o/m-GGUF", force=True)
    assert "--force" not in build_run_argv("modal", "o/m-GGUF")

    async def run(preset, arch_block=False):
        app = _Host(ConfirmScreen("modal", preset, check_arch=False))
        async with app.run_test() as pilot:
            if arch_block:
                app.screen._show_arch(SimpleNamespace(status="unsupported", arch="x", alternative="", message="no image"), "modal")
            await pilot.press("y")
            first = (app.result, preset.get("force"))
            await pilot.press("y")
        return first, app.result, preset.get("force")

    first, result, force = asyncio.run(run({**PRESET, "gpu": "T4"}))  # real overflow: arms on first y, forces on second
    assert first == ("unset", None) and result is True and force is True
    fits = {**PRESET, "gpu": "A100", "ctx_len": 262144, "file_gb": 16.6, "cache": "auto"}
    _, result, force = asyncio.run(run(fits, arch_block=True))  # fits in VRAM, arch blocked: confirm twice, no --force
    assert result is True and force is None


def test_picker_reevaluates_when_the_dflash_checkbox_is_toggled(monkeypatch, turbo_default):
    from src.tui import state
    from src.tui.app import FilePickerScreen

    monkeypatch.setitem(state._REPO_FILES, "org/model-27B-GGUF", _repo_files())

    async def run():
        app = _Host(FilePickerScreen("modal", {**PRESET, "gpu": "L4"}))
        async with app.run_test() as pilot:
            from textual.widgets import OptionList

            for _ in range(40):  # wait until the list is populated
                await pilot.pause(0.05)
                if isinstance(app.screen, FilePickerScreen) and app.screen.query_one("#file-list", OptionList).option_count:
                    break
            ol = app.screen.query_one("#file-list", OptionList)
            with_dflash = [str(ol.get_option_at_index(i).prompt) for i in range(ol.option_count)]
            await pilot.press("tab", "space")  # drafter off: TurboQuant is allowed again
            await pilot.pause(0.2)
            without = [str(ol.get_option_at_index(i).prompt) for i in range(ol.option_count)]
        return with_dflash, without

    with_dflash, without = asyncio.run(run())
    assert with_dflash != without  # toggling the drafter changes image/cache and size, so the rows change


def test_auto_context_lowers_only_when_needed_and_matches_confirm():
    from src.gguf_meta import ModelDims
    from src.tui import state
    from src.tui.app import ConfirmScreen

    dims = ModelDims(arch="x", n_layer=64, kv_head_sum=64 * 4.0, head_dim_sum=512, ctx_len=262144)
    preset = {"model_id": "o/m-27B-GGUF", "params_b": 27.0, "cache": "auto", "gpu": "L4", "ctx_len": 262144, "file_gb": 16.6}
    state._REPO_FILES["o/m-27B-GGUF"] = __import__("src.gguf_files", fromlist=["RepoGgufs"]).RepoGgufs(dims=dims)
    try:
        ctx = state.auto_context(preset, "modal", "L4", 220000)
        assert ctx < 220000  # 16.6 GB of weights on a 24 GB card cannot hold a 220k KV cache
        assert state.auto_context(preset, "modal", "H100", 220000) == 220000  # roomy machine: untouched

        async def run():
            app = _Host(ConfirmScreen("modal", dict(preset), check_arch=False))
            async with app.run_test() as pilot:
                for _ in range(40):  # wait for the modal to be the active screen (slow machine)
                    await pilot.pause(0.05)
                    if isinstance(app.screen, ConfirmScreen):
                        break
                return app.screen.preset.get("ctx_size")

        assert asyncio.run(run()) == ctx  # the Confirm lands on exactly the context the list's marker announced
    finally:
        state._REPO_FILES.pop("o/m-27B-GGUF", None)


def test_list_sizes_a_model_for_the_image_it_will_really_run_on(monkeypatch, turbo_default):
    from src import compat
    from src.providers import TURBO_CUDA_IMAGE, IMAGE_PRESETS, UPSTREAM_CUDA_IMAGE
    from src.tui.state import preset_image

    turbo = next(p for p in IMAGE_PRESETS if p.image == TURBO_CUDA_IMAGE)
    upstream = next(p for p in IMAGE_PRESETS if p.image == UPSTREAM_CUDA_IMAGE and not p.match)
    monkeypatch.setitem(compat._ARCHS, turbo.arch_source, frozenset({"llama"}))
    monkeypatch.setitem(compat._ARCHS, upstream.arch_source, frozenset({"llama", "newarch"}))
    assert preset_image({"model_id": "o/x", "arch": "newarch"}) == UPSTREAM_CUDA_IMAGE  # same switch the CLI makes
    assert preset_image({"model_id": "o/x", "arch": "llama"}) == TURBO_CUDA_IMAGE
    assert preset_image({"model_id": "o/x", "arch": "newarch"}, provider_name="colab") == ""  # notebook: no image


def test_context_size_command_parsing_and_fit(monkeypatch, tmp_path):
    from src.tui import state
    from src.tui.app import ModserveApp

    p = state.parse_context_arg
    assert p("128") == 131072 and p("128k") == 131072 and p("1m") == 1048576 and p("131072") == 131072
    assert p("100") == 102400 and p("32") == 32768 and p("220000") == 220000  # odd sizes keep their value
    assert p("reset") == "reset" and p("nonsense") is None and p("0") is None
    assert p("1000000m") is None and p("17m") is None and p("16m") == 16 * 1024 * 1024

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    preset = {"model_id": "o/m-27B-GGUF", "params_b": 27.0, "gpu": "A100", "timeout": "4h", "cache": "auto"}

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.2)
            before = state.effective_ctx(preset)
            app._set_context("32")
            after = state.effective_ctx(preset)
            small_need = state.need_on(preset, "modal", "A100", after)[0]
            big_need = state.need_on(preset, "modal", "A100", before)[0]
            app._set_context("reset")
            return before, after, small_need, big_need, state.effective_ctx(preset)

    before, after, small_need, big_need, reset = asyncio.run(run())
    assert after == 32768 and reset == before
    assert small_need < big_need  # the chosen context is what the fit is computed with


def test_confirm_lets_the_user_choose_the_kv_cache_and_the_fit_follows():
    from src.tui.state import build_run_argv

    async def run():
        preset = {**PRESET, "gpu": "A100", "ctx_len": 262144, "file_gb": 16.6, "cache": "auto"}
        app = _Host(ConfirmScreen("modal", preset, check_arch=False))
        seen = []
        async with app.run_test() as pilot:
            seen.append((preset.get("cache"), str(app.screen.query_one("#confirm-main", Static).render())))
            for _ in range(8):  # walk the whole exact-type cycle (shift+c) and back to auto
                await pilot.press("C")
                await pilot.pause()
                seen.append((preset.get("cache"), str(app.screen.query_one("#confirm-main", Static).render())))
        return seen

    seen = asyncio.run(run())
    caches = [c for c, _ in seen]
    assert caches[0] == "auto" and "f16" in caches and caches[-1] in ("auto", caches[1])  # cycles through the image's types
    by = {c: text for c, text in seen}
    assert "exact type" in by["f16"] and "KV f16" in by["f16"]
    assert by["f16"] != by["auto"]  # the fit line changed with the cache type
    assert "--cache-type-k" in build_run_argv("modal", "o/m-GGUF", cache="f16") and "f16" in build_run_argv("modal", "o/m-GGUF", cache="f16")


def test_cli_honours_an_explicit_cache_type_when_judging_fit():
    import src.cli as cli

    dims = None
    auto_cache, _ = cli._fit_with_cache(27.0, "A100", 16.6, 131072, image=__import__("src.providers", fromlist=["x"]).TURBO_CUDA_IMAGE, dims=dims)
    cache, need = cli._fit_with_cache(27.0, "A100", 16.6, 131072, image=None, dims=dims, cache_request="f16")
    assert cache == "f16"  # not overwritten by the ladder
    assert auto_cache in ("turbo4", "turbo3", "turbo2", "q8_0")


def test_kv_profiles_resolve_against_the_image_and_reach_the_cli(turbo_default):
    import argparse

    import src.cli as cli
    from src.providers import KV_PROFILES, kv_cache_types_for_image, profile_cache
    from src.providers import TURBO_CUDA_IMAGE, UPSTREAM_CUDA_IMAGE
    from src.tui.state import build_run_argv, ladder_cache

    turbo, mainline = kv_cache_types_for_image(TURBO_CUDA_IMAGE), kv_cache_types_for_image(UPSTREAM_CUDA_IMAGE)
    assert [profile_cache(p, turbo) for p in ("quality", "balanced", "low", "min")] == ["f16", "turbo4", "turbo3", "turbo2"]
    assert [profile_cache(p, mainline) for p in ("quality", "balanced", "low", "min")] == ["f16", "q8_0", "q4_0", "q4_0"]
    assert "low" in KV_PROFILES and kv_cache_types_for_image("") == mainline  # notebook runners have no turbo

    preset = {"model_id": "o/m-GGUF", "params_b": 4.0, "cache": "auto", "kv_profile": "low"}
    assert ladder_cache(preset, "modal", "A100", 32768) == "turbo3"  # TurboQuant default image
    assert ladder_cache(preset, "colab", "A100", 32768) == "q4_0"  # same profile, notebook runner
    assert "--kv-profile" in build_run_argv("modal", "o/m-GGUF", kv_profile="low")
    assert "--kv-profile" not in build_run_argv("modal", "o/m-GGUF", kv_profile="auto")

    args = argparse.Namespace(kv_profile="low", cache_type_k="auto", cache_type_v="auto")
    cli._apply_kv_profile(args, "")  # notebook runner
    assert (args.cache_type_k, args.cache_type_v) == ("q4_0", "q4_0")
    args = argparse.Namespace(kv_profile="low", cache_type_k="auto", cache_type_v="auto")
    cli._apply_kv_profile(args, TURBO_CUDA_IMAGE)
    assert args.cache_type_k == "turbo3"


def test_confirm_c_cycles_profiles_and_dedups_per_image(turbo_default):
    async def cycle(provider, steps):
        preset = {**PRESET, "gpu": "A100", "ctx_len": 262144, "file_gb": 16.6, "cache": "auto"}
        app = _Host(ConfirmScreen(provider, preset, check_arch=False))
        seen = []
        async with app.run_test() as pilot:
            for _ in range(steps):
                await pilot.press("c")
                await pilot.pause()
                seen.append((preset.get("kv_profile"), str(app.screen.query_one("#confirm-main", Static).render())))
        return seen

    turbo = asyncio.run(cycle("modal", 5))
    notebook = asyncio.run(cycle("colab", 6))
    assert [p for p, _ in turbo] == ["quality", "balanced", "low", "min", None]  # TurboQuant: turbo3 vs turbo2 differ
    assert [p for p, _ in notebook][:4] == ["quality", "balanced", "low", None]  # mainline: `min` also resolves to q4_0
    low = dict(turbo)["low"]
    assert "KV low memory" in low and "turbo3" in low  # label and the type it means on this image


def test_fit_breakdown_is_pure_and_adds_up():
    from src.gguf_meta import ModelDims
    from src.sizing import FitBreakdown, fit_breakdown

    dims = ModelDims(arch="x", n_layer=40, kv_head_sum=320.0, head_dim_sum=256)
    a = fit_breakdown(16.6, 131072, "q8_0", 40, dims, drafter_gb=1.6, source="selected file")
    b = fit_breakdown(16.6, 131072, "q8_0", 40, dims, drafter_gb=1.6, source="selected file")
    assert a == b and isinstance(a, FitBreakdown)  # same inputs, same answer: no hidden state
    assert abs(a.total_gb - (16.6 + 1.6 + a.kv_gb + 2.0)) < 1e-9
    assert a.usable_gb == 40 * 0.85 and abs(a.load - a.total_gb / 34) < 1e-9
    assert fit_breakdown(2, 4096, "f16", 40).verdict == "fits" and fit_breakdown(40, 4096, "f16", 40).verdict == "too_big"
    assert "weights 16.6 + drafter 1.6 + KV" in a.describe() and "usable" in a.describe()
    small = fit_breakdown(16.6, 32768, "q8_0", 40, dims)
    assert small.kv_gb < a.kv_gb  # the context is an input of the result, not decoration
    assert fit_breakdown(16.6, 131072, "q4_0", 40, dims).kv_gb < a.kv_gb  # so is the KV cache type


def test_need_on_is_exactly_the_breakdown_total_and_confirm_shows_the_parts():
    from src.tui import state

    preset = {**PRESET, "gpu": "A100", "file_gb": 16.6, "cache": "auto", "ctx_len": 131072}
    need, cache = state.need_on(preset, "modal", "A100", 65536)
    bd = state.breakdown_on(preset, "modal", "A100", 65536)
    assert need == bd.total_gb and bd.cache == cache and bd.source == "selected file"

    async def run():
        app = _Host(ConfirmScreen("modal", dict(preset), check_arch=False))
        async with app.run_test():
            return str(app.screen.query_one("#confirm-main", Static).render())

    text = asyncio.run(run())
    assert "memory weights 16.6" in text and "buffers 2.0" in text and "selected file" in text


def test_confirm_multi_field_control_gpu_kv_ctx_provider(monkeypatch):
    from types import SimpleNamespace

    import src.tui.app as tui

    monkeypatch.setattr(tui, "get_all_provider_statuses", lambda: [SimpleNamespace(name="modal", ready=True), SimpleNamespace(name="colab", ready=True)])

    async def run():
        preset = {**PRESET, "gpu": "A100", "ctx_len": 262144, "file_gb": 16.6, "cache": "auto"}
        app = _Host(ConfirmScreen("modal", preset, check_arch=False))
        log = []
        async with app.run_test() as pilot:
            def text():
                return str(app.screen.query_one("#confirm-main", Static).render())

            log.append(("start", text()))
            await pilot.press("right")  # active field = GPU: A100 -> next machine
            log.append(("gpu", preset["gpu"]))
            await pilot.press("ctrl+tab")  # -> KV
            await pilot.press("right", "right", "right")  # quality, balanced, low memory
            log.append(("kv", (preset.get("kv_profile"), text())))
            await pilot.press("tab")  # -> CTX
            await pilot.press("left")
            log.append(("ctx", preset.get("ctx_size")))
            await pilot.press("tab")  # -> PROVIDER
            await pilot.press("right")
            log.append(("provider", (preset.get("provider"), text())))
            await pilot.press("shift+tab")  # -> AUTO-STOP (Colab also ends at the timeout)
            log.append(("auto_stop", text()))
            await pilot.press("shift+tab")  # Shift+Tab wraps to GPU; arrows follow it
            log.append(("field", text()))
        return log, preset

    log, preset = asyncio.run(run())
    d = dict(log)
    assert "GPU" in d["start"] and "KV" in d["start"] and "CTX" in d["start"] and "PROVIDER" in d["start"]
    assert d["gpu"] == "A100-80GB"  # ▶ on the GPU field moves to the next machine
    assert d["kv"][0] == "low" and "low memory" in d["kv"][1]
    assert d["ctx"] is not None and d["ctx"] < 262144  # ◀ on the CTX field lowers the context one step
    assert d["provider"][0] == "colab" and "PROVIDER" in d["provider"][1] and "colab" in d["provider"][1]
    assert preset["provider"] == "colab"  # the run moves to the other provider
    assert "◀" in d["provider"][1] and d["provider"][1].count("◀") == 1  # arrows only on the active control
    assert "set by colab" not in d["auto_stop"] and d["auto_stop"].count("◀") == 1
    assert d["field"].count("◀") == 1 and "GPU ◀" in d["field"]  # Shift+Tab moved the arrows to GPU


def test_main_list_controls_cycle_and_arrows_follow_shift_tab(monkeypatch, tmp_path):
    from src.tui.app import _MAIN_FIELDS, ModserveApp
    from src.providers import get_default_ctx_size, parse_ctx_size

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.2)
            machines = []
            for key in ("right", "right", "left", "left"):
                await pilot.press(key)
                await pilot.pause()
                machines.append(app._machine)
            seen = {"machines": machines, "gpu": app._fx_topbar_tail}
            await pilot.press("shift+tab")  # KV control
            await pilot.press("right")
            seen["kv"] = (app._kv_profile, app._fx_topbar_tail)
            await pilot.press("shift+tab")  # CTX control
            before = parse_ctx_size(get_default_ctx_size())
            await pilot.press("left")
            seen["ctx"] = (before, parse_ctx_size(get_default_ctx_size()), app._fx_topbar_tail)
            await pilot.press(*(["shift+tab"] * (len(_MAIN_FIELDS) - 2)))  # from CTX (2) through filters, wraps to GPU (0)
            seen["wrap"] = app._field
        return seen

    seen = asyncio.run(run())
    machines = seen["machines"]
    assert machines[0] is not None and machines[1] != machines[0]
    assert machines[2] == machines[0] and machines[3] is None  # ◀ walks back to "auto"
    for key in ("gpu", "kv"):
        tail = seen[key] if key == "gpu" else seen[key][1]
        assert tail.count("◀") == 1 and tail.count("▶") == 1  # arrows only on the active control
        assert "GPU" in tail and "KV" in tail and "CTX" in tail and "PROVIDER" in tail  # four separate controls
    assert "GPU[/] [#3fa36a]◀" in seen["gpu"] and "KV[/] [#3fa36a]◀" in seen["kv"][1]
    assert seen["kv"][0] == "quality"
    assert seen["ctx"][1] < seen["ctx"][0] and "CTX[/] [#3fa36a]◀" in seen["ctx"][2]  # ◀ lowered the default context
    assert seen["wrap"] == 0


def test_arch_note_does_not_outlive_a_provider_switch(monkeypatch):
    from types import SimpleNamespace

    import src.tui.app as tui

    monkeypatch.setattr(tui, "get_all_provider_statuses", lambda: [SimpleNamespace(name="modal", ready=True), SimpleNamespace(name="colab", ready=True)])
    verdict = SimpleNamespace(status="unsupported", arch="dory2", alternative="", message="no image loads dory2")

    async def run():
        preset = {**PRESET, "gpu": "A100", "ctx_len": 262144, "file_gb": 16.6, "cache": "auto"}
        app = _Host(ConfirmScreen("modal", preset, check_arch=False))
        async with app.run_test() as pilot:
            screen = app.screen
            screen._show_arch(verdict, "modal")  # the answer for the first provider arrives
            blocked_before = screen._arch_blocked
            await pilot.press("shift+tab", "shift+tab", "shift+tab")  # -> PROVIDER
            await pilot.press("right")  # modal -> colab
            note_after = screen._arch_note
            blocked_after = screen._arch_blocked
            screen._show_arch(verdict, "modal")  # a late answer for the OLD provider must be ignored
            return blocked_before, note_after, blocked_after, screen._arch_note

    before, note, blocked, late = asyncio.run(run())
    assert before is True
    assert note == "" and blocked is False  # switching provider clears the old verdict
    assert late == ""  # and a straggling answer about the previous image is dropped


def test_selecting_text_copies_it_automatically(monkeypatch, tmp_path):
    from src.tui import app as tui_app

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(tui_app.ModserveApp, "action_load_trending", lambda self, silent=False: None)
    copied: list[str] = []
    monkeypatch.setattr(tui_app, "_copy_text", lambda app, text: copied.append(text))

    async def run():
        app = tui_app.ModserveApp()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause(0.2)
            monkeypatch.setattr(type(app.screen), "get_selected_text", lambda self: "ColabRequestError: Failed to issue request")
            app.post_message  # noqa: B018  (the screen posts TextSelected when the mouse button is released)
            from textual import events

            app.on_text_selected(events.TextSelected())
            monkeypatch.setattr(type(app.screen), "get_selected_text", lambda self: "   ")
            app.on_text_selected(events.TextSelected())  # whitespace only: nothing to copy
            monkeypatch.setattr(type(app.screen), "get_selected_text", lambda self: None)
            app.on_text_selected(events.TextSelected())  # empty selection

    asyncio.run(run())
    assert copied == ["ColabRequestError: Failed to issue request"]


def test_order_by_and_dflash_filter_use_only_what_the_listing_already_has(monkeypatch, tmp_path):
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    base = {"timeout": "4h", "cache": "auto", "gpu": "A100"}
    models = [
        {**base, "model_id": "o/big-70B-GGUF", "params_b": 70.0, "n_files": 3, "dflash": False},
        {**base, "model_id": "o/mid-30B-GGUF", "params_b": 30.0, "n_files": 20, "dflash": True},
        {**base, "model_id": "o/small-4B-GGUF", "params_b": 4.0, "n_files": 8, "dflash": True},
        {**base, "model_id": "o/unknown-GGUF", "params_b": None, "n_files": 1, "dflash": False},
    ]

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.2)
            app._trending = models
            app._render_view()
            ids = lambda: [m["model_id"].split("/")[1] for m in app._visible_models]  # noqa: E731
            out = {"trending": ids()}
            await pilot.press("shift+tab", "shift+tab", "shift+tab", "shift+tab")  # ORDER control
            await pilot.press("right")
            out["size_asc"] = ids()  # unknown sizes go last
            await pilot.press("right")
            out["size_desc"] = ids()
            await pilot.press("right", "right")
            out["quants"] = ids()
            await pilot.press("shift+tab", "shift+tab", "right")  # AUTO-STOP -> DFLASH control: the switch is on
            out["dflash"] = ids()
            out["header"] = app._fx_header
            await pilot.press("right")  # and off again
            out["off"] = ids()
        return out

    out = asyncio.run(run())
    assert out["trending"] == ["big-70B-GGUF", "mid-30B-GGUF", "small-4B-GGUF", "unknown-GGUF"]
    assert out["size_asc"] == ["small-4B-GGUF", "mid-30B-GGUF", "big-70B-GGUF", "unknown-GGUF"]
    assert out["size_desc"] == ["big-70B-GGUF", "mid-30B-GGUF", "small-4B-GGUF", "unknown-GGUF"]
    assert out["quants"][0] == "mid-30B-GGUF"  # most quants first
    assert set(out["dflash"]) == {"mid-30B-GGUF", "small-4B-GGUF"} and "DFlash-2" in out["header"]
    assert len(out["off"]) == 4


def test_shift_tab_reaches_the_confirm_when_hosted_in_the_real_app(monkeypatch, tmp_path):
    """The list binds Shift+Tab (priority) to its own controls; it must not swallow the key while a modal is open."""
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.2)
            preset = {**PRESET, "gpu": "A100", "ctx_len": 262144, "file_gb": 16.6, "cache": "auto"}
            screen = ConfirmScreen("modal", preset, check_arch=False)
            app.push_screen(screen)
            for _ in range(40):
                await pilot.pause(0.05)
                if app.screen is screen:
                    break
            list_field_before = app._field
            await pilot.press("shift+tab")
            first = screen._field
            await pilot.press("shift+tab")
            second = screen._field
            await pilot.press("tab")
            third = screen._field
            return first, second, third, list_field_before, app._field

    first, second, third, before, after = asyncio.run(run())
    assert (first, second, third) == (1, 2, 3)  # Shift+Tab and Tab both advance the modal's active control
    assert before == after  # and the list behind it did not move


def test_animate_rows_uses_cached_templates_and_fx_tick_skips_hidden(monkeypatch, tmp_path):
    from textual.widgets import OptionList

    from src.gguf_meta import ModelDims
    from src.tui import state
    from src.tui.app import ModserveApp, _fade_star

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    preset = {"model_id": "org/anim-4B-GGUF", "params_b": 4.0, "gpu": "T4", "timeout": "4h", "cache": "auto"}
    dims = ModelDims(arch="x", n_layer=32, kv_head_sum=256.0, head_dim_sum=256)
    monkeypatch.setitem(state._REPO_FILES, preset["model_id"], __import__("src.gguf_files", fromlist=["RepoGgufs"]).RepoGgufs(dims=dims))

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.2)
            app._trending = [preset]
            app._render_view()
            await pilot.pause()

            calls = 0
            orig_model_row = app._model_row

            def counting_model_row(p, star=None):
                nonlocal calls
                calls += 1
                return orig_model_row(p, star=star)

            monkeypatch.setattr(app, "_model_row", counting_model_row)
            app._fx = 4
            app._animate_rows()
            ol = app.query_one("#model-list", OptionList)
            animated_prompt = str(ol.get_option_at_index(0).prompt)
            expected_prompt = f"{app._row_markers[0]} {orig_model_row(preset, star=_fade_star(app._fx // 2))}"

            fx_before = app._fx
            from textual.screen import Screen

            app.push_screen(Screen())
            await pilot.pause()
            app._fx_tick()
            return calls, animated_prompt, expected_prompt, fx_before, app._fx

    calls, animated, expected, fx_before, fx_after = asyncio.run(run())
    assert calls == 0
    assert animated == expected
    assert fx_after == fx_before


def test_provider_slash_command_gives_valid_provider_feedback(monkeypatch, tmp_path):
    from textual.widgets import Input

    from src.providers import PROVIDERS
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    notes: list[str] = []

    async def run():
        app = ModserveApp()
        monkeypatch.setattr(app, "notify", lambda msg, **kw: notes.append(str(msg)))
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause(0.1)
            inp = app.query_one("#cmd-input", Input)
            for cmd in ("/provider", "/provider bogus"):
                inp.value = cmd
                app.on_input_submitted(Input.Submitted(inp, cmd))
                await pilot.pause()

    asyncio.run(run())
    expected_list = ", ".join(PROVIDERS)
    assert len(notes) == 2
    assert "Unknown command" not in notes[0] and expected_list in notes[0]
    assert "Unknown provider" in notes[1] and expected_list in notes[1]


def test_file_picker_stops_spinner_on_populate_and_unmount(monkeypatch):
    import threading

    from src.tui import app as tui_app
    from src.tui.app import FilePickerScreen

    started = threading.Event()
    release = threading.Event()

    def slow_fetch(repo, token=None):
        started.set()
        release.wait(timeout=2.0)
        return _repo_files()

    monkeypatch.setattr(tui_app, "cached_repo_files", lambda repo: None)
    monkeypatch.setattr(tui_app, "load_repo_files", slow_fetch)

    async def run_unmount_before_fetch():
        app = _Host(FilePickerScreen("modal", PRESET))
        async with app.run_test() as pilot:
            screen = app.screen
            for _ in range(40):
                if started.is_set():
                    break
                await pilot.pause(0.02)
            assert screen._spinner.running is True
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert screen._spinner.running is False
        release.set()

    asyncio.run(run_unmount_before_fetch())

    release.clear()
    started.clear()
    monkeypatch.setattr(tui_app, "load_repo_files", lambda repo, token=None: _repo_files())

    async def run_populate_stops_spinner():
        app = _Host(FilePickerScreen("modal", PRESET))
        async with app.run_test() as pilot:
            screen = app.screen
            for _ in range(20):
                if screen._files is not None:
                    break
                await pilot.pause(0.05)
            assert screen._files is not None
            assert screen._spinner.running is False

    asyncio.run(run_populate_stops_spinner())


def test_provider_switch_resets_machine_and_row_gpu(monkeypatch, tmp_path):
    from textual.widgets import Input

    from src.tui.app import ModserveApp, SettingsScreen

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)

    # A provider whose CLI is missing here would open the login screen, which swallows the toggle.
    monkeypatch.setattr("src.tui.app.ModserveApp._check_provider_ready", lambda self, name: None)

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause(0.1)
            # /provider <name>
            app.active_provider = "modal"
            app._machine = "A100"
            app._row_gpu["org/m"] = "A100"
            inp = app.query_one("#cmd-input", Input)
            inp.value = "/provider kaggle"
            app.on_input_submitted(Input.Submitted(inp, "/provider kaggle"))
            await pilot.pause()
            after_cmd = (app.active_provider, app._machine, dict(app._row_gpu))

            # action_toggle_provider
            app._machine = "T4"
            app._row_gpu["org/m"] = "T4"
            app.action_toggle_provider()
            await pilot.pause()
            after_toggle = (app.active_provider, app._machine, dict(app._row_gpu))

            # SettingsScreen save
            app.active_provider = "modal"
            app._machine = "H100"
            app._row_gpu["org/m"] = "H100"
            app.push_screen(SettingsScreen("modal"))
            await pilot.pause(0.1)
            app.screen.query_one("#default-provider", Input).value = "colab"
            app.screen.action_save()
            await pilot.pause(0.1)
            after_settings = (app.active_provider, app._machine, dict(app._row_gpu))
        return after_cmd, after_toggle, after_settings

    after_cmd, after_toggle, after_settings = asyncio.run(run())
    assert after_cmd == ("kaggle", None, {})
    assert after_toggle[0] != "kaggle" and after_toggle[1] is None and after_toggle[2] == {}
    assert after_settings == ("colab", None, {})


def test_picker_launch_drops_stale_metadata_when_model_id_changes(monkeypatch):
    from textual.widgets import Input

    from src.tui.app import ConfirmScreen, PickerScreen

    old_preset = {
        "model_id": "org/old-70B-GGUF",
        "params_b": 70.0,
        "arch": "llama",
        "ctx_len": 131072,
        "file_gb": 42.0,
        "dflash": True,
        "dflash_file": "dflash-old.gguf",
        "n_files": 5,
        "gguf_filename": "old.gguf",
        "gpu": "A100",
        "timeout": "4h",
        "cache": "q8_0",
        "provider": "modal",
    }

    async def run():
        app = _Host(PickerScreen("modal", old_preset))
        async with app.run_test() as pilot:
            await pilot.pause()
            app.screen.query_one("#model-id", Input).value = "org/new-4B-GGUF"
            app.screen.query_one("#gguf-file", Input).value = ""
            app.screen._launch()
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            return dict(app.screen.preset)

    final = asyncio.run(run())
    assert final["model_id"] == "org/new-4B-GGUF"
    assert final["provider"] == "modal"
    for stale in ("params_b", "arch", "ctx_len", "file_gb", "dflash", "dflash_file", "n_files"):
        assert stale not in final


def test_action_load_trending_ignores_stale_worker_result(monkeypatch, tmp_path):
    from src.tui import app as tui_app
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    calls: list[str] = []

    def fake_fetch(**kwargs):
        q = kwargs.get("search", "")
        calls.append(q)
        return [{"model_id": f"org/{q or 'default'}"}]

    monkeypatch.setattr(tui_app, "fetch_trending_gguf_presets", fake_fetch)

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause(0.15)
            # Simulate an older fetch completing after a newer one
            app._trending_seq = 5
            app._apply_trending(4, [{"model_id": "org/stale"}], 60.0, "gguf", "old", True)
            assert app._trending != [{"model_id": "org/stale"}]
            app._apply_trending(5, [{"model_id": "org/fresh"}], 60.0, "gguf", "new", True)
            assert app._trending == [{"model_id": "org/fresh"}]
            assert app._loading_trending is False

    asyncio.run(run())


def test_render_view_does_not_call_get_all_provider_statuses(monkeypatch, tmp_path):
    from src.tui import app as tui_app
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr("src.tui.app.ModserveApp.refresh_balances", lambda self, **kw: None)

    def boom():
        raise AssertionError("render must not probe provider statuses synchronously")

    monkeypatch.setattr(tui_app, "get_all_provider_statuses", boom)

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause(0.1)
            app._render_view()

    asyncio.run(run())


def test_conftest_stubs_balance_and_modal_cache_on_tui_app():
    from src.tui import app as tui_app

    assert tui_app.fetch_provider_balance("modal") == {}
    assert tui_app.modal_cached_models() == set()


def test_listing_filter_controls_step_persist_and_refetch(monkeypatch, tmp_path) -> None:
    from textual.widgets import Input

    from src.tui.app import _MAIN_FIELDS, ModserveApp
    from src.tui.state import get_max_age_days, get_min_downloads, get_min_likes, save_fetch_settings

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))

    async def _run() -> None:
        save_fetch_settings(max_age_days=90)
        app = ModserveApp()
        async with app.run_test(size=(180, 40)) as pilot:
            await pilot.pause()
            # AGE control
            app._field = _MAIN_FIELDS.index("AGE")
            seq = app._trending_seq
            await pilot.press("right")
            assert (app._max_age_days, get_max_age_days()) == (180, 180)
            assert app._trending_seq == seq + 1
            await pilot.press("left", "left")
            assert app._max_age_days == 60
            # LIKES control (only one ◀ marker across both bars)
            await pilot.press("shift+tab")
            assert app._field == _MAIN_FIELDS.index("LIKES")
            app._render_view()
            assert app._fx_topbar_tail.count("◀") == 0
            assert str(app.query_one("#filterbar", Static).render()).count("◀") == 1
            seq = app._trending_seq
            await pilot.press("right", "right")
            assert (app._min_likes, get_min_likes()) == (50, 50)
            assert app._trending_seq == seq + 2
            # DOWNLOADS control
            await pilot.press("shift+tab")
            assert app._field == _MAIN_FIELDS.index("DOWNLOADS")
            await pilot.press("right", "right")
            assert (app._min_downloads, get_min_downloads()) == (10_000, 10_000)
            assert "♥>=50" in app._fx_header and "↓>=10k" in app._fx_header
            # slash commands accept counts and "any"
            inp = app.query_one("#cmd-input", Input)
            inp.value = "/likes 25"
            app.on_input_submitted(Input.Submitted(inp, "/likes 25"))
            await pilot.pause()
            assert (app._min_likes, get_min_likes()) == (25, 25)
            inp.value = "/downloads 1.5k"
            app.on_input_submitted(Input.Submitted(inp, "/downloads 1.5k"))
            await pilot.pause()
            assert (app._min_downloads, get_min_downloads()) == (1500, 1500)
            inp.value = "/likes any"
            app.on_input_submitted(Input.Submitted(inp, "/likes any"))
            await pilot.pause()
            assert (app._min_likes, get_min_likes()) == (0, 0)
            # detail line displays likes and downloads
            detail = app._detail_text({"model_id": "o/m-4B-GGUF", "params_b": 4.0, "likes": 1200, "downloads": 45000})
            assert "♥ 1.2k" in detail and "↓ 45k" in detail

    asyncio.run(_run())


def test_relaunch_last_shortcut_opens_prefilled_confirm(monkeypatch, tmp_path) -> None:
    from src.providers import TURBO_CUDA_IMAGE
    from src.tui import app as tui_app
    from src.tui.app import ConfirmScreen, LoginScreen, ModserveApp
    from src.tui.state import ProviderStatus, get_last_launch, save_last_launch

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(ModserveApp, "action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr(ModserveApp, "refresh_balances", lambda self, **kw: None)
    notices: list[str] = []
    ready_modal = ProviderStatus("modal", "Modal", True, True, "", "")
    ready_colab = ProviderStatus("colab", "Google Colab", True, True, "", "")
    monkeypatch.setattr(tui_app, "get_all_provider_statuses", lambda: [ready_modal, ready_colab])

    async def _run() -> None:
        app = ModserveApp()
        orig_notify = app.notify
        app.notify = lambda msg, **kw: (notices.append(str(msg)), orig_notify(msg, **kw))  # type: ignore[method-assign]
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            app._statuses = [ready_modal, ready_colab]
            # no previous launch yet -> notifies and stays on main list
            await pilot.press("l")
            await pilot.pause()
            assert isinstance(app.screen, type(app.screen_stack[0]))
            assert any("No previous launch" in n for n in notices)

            # persist a full launch (with secrets + force that must NOT be stored)
            save_last_launch(
                "modal",
                {
                    "model_id": "org/qwen-8B-GGUF",
                    "gguf_filename": "qwen-Q4_K_M.gguf",
                    "file_gb": 5.0,
                    "dflash_file": "dflash.gguf",
                    "dflash_gb": 1.2,
                    "gpu": "L4",
                    "timeout": "8h",
                    "cache": "q8_0",
                    "ctx_size": 65536,
                    "image": TURBO_CUDA_IMAGE,
                    "params_b": 8.0,
                    "api_key": "secret-key",
                    "hf_token": "hf_secret",
                    "force": True,
                },
            )
            saved = get_last_launch()
            assert saved is not None
            assert "api_key" not in saved and "hf_token" not in saved and "force" not in saved

            # l opens ConfirmScreen prefilled; cancelling launches nothing
            await pilot.press("l")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            p = app.screen.preset
            assert app.screen.provider == "modal"
            assert p["model_id"] == "org/qwen-8B-GGUF"
            assert p["gguf_filename"] == "qwen-Q4_K_M.gguf"
            assert p["dflash_file"] == "dflash.gguf"
            assert p["gpu"] == "L4" and p["timeout"] == "8h"
            assert p["cache"] == "q8_0" and p["ctx_size"] == 65536
            assert p["image"] == TURBO_CUDA_IMAGE
            await pilot.press("escape")
            await pilot.pause()
            assert app._sessions_screen is None

            # l does not leak into LoginScreen (which binds l for login)
            assert app.check_action("relaunch_last", ()) is True
            app.push_screen(LoginScreen("modal"))
            await pilot.pause()
            assert app.check_action("relaunch_last", ()) is False

    asyncio.run(_run())


def test_order_likes_downloads_refetches_and_hides_load_more_when_exhausted(monkeypatch, tmp_path) -> None:
    from textual.widgets import OptionList

    from src.tui import app as tui_app
    from src.tui.app import _LOAD_MORE_ID, _MAIN_FIELDS, ModserveApp
    from src.tui.state import PresetPage, get_ui_pref

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    seen_sorts: list[str] = []

    def fake_fetch(**kwargs):
        seen_sorts.append(str(kwargs.get("sort")))
        return PresetPage([{"model_id": f"org/m-{kwargs.get('sort')}-8B-GGUF", "params_b": 8.0, "likes": 100, "downloads": 5000}], has_more=False)

    monkeypatch.setattr(tui_app, "fetch_trending_gguf_presets", fake_fetch)

    async def _run() -> None:
        app = ModserveApp()
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.15)
            # exhausted page hides Load more...
            ol = app.query_one("#model-list", OptionList)
            ids = [ol.get_option_at_index(i).id for i in range(ol.option_count)]
            assert _LOAD_MORE_ID not in ids
            # page with has_more=True shows Load more...
            app._apply_trending(app._trending_seq, PresetPage([{"model_id": "org/a-8B-GGUF", "params_b": 8.0}], has_more=True), 60.0, "gguf", "", True)
            ol = app.query_one("#model-list", OptionList)
            ids = [ol.get_option_at_index(i).id for i in range(ol.option_count)]
            assert _LOAD_MORE_ID in ids

            # ORDER: left from trending -> downloads -> likes (persisted and refetched server-side)
            seen_sorts.clear()
            app._field = _MAIN_FIELDS.index("ORDER")
            await pilot.press("left")
            await pilot.pause(0.15)
            assert app._order == "downloads" and get_ui_pref("ui_order") == "downloads"
            assert seen_sorts == ["downloads"]
            await pilot.press("left")
            await pilot.pause(0.15)
            assert app._order == "likes" and get_ui_pref("ui_order") == "likes"
            assert seen_sorts == ["downloads", "likes"]
            # client-only order change (quants) does NOT refetch
            await pilot.press("left")
            await pilot.pause(0.15)
            assert app._order == "quants"
            assert seen_sorts == ["downloads", "likes", "trending_score"]

    asyncio.run(_run())


def test_colab_fallback_settings_order_and_confirm_text(monkeypatch, tmp_path) -> None:
    import json

    from textual.widgets import Select, SelectionList

    from src.tui.app import ConfirmScreen, ModserveApp, SettingsScreen

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.delenv("MODSERVE_GPU_FALLBACK", raising=False)
    monkeypatch.setattr(ModserveApp, "action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr(ModserveApp, "refresh_balances", lambda self, **kw: None)

    async def _run() -> None:
        app = ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.push_screen(SettingsScreen("colab"))
            await pilot.pause(0.1)
            mode = app.screen.query_one("#colab-fallback-mode", Select)
            sel = app.screen.query_one("#colab-fallback-select", SelectionList)
            # CPU is never offered
            assert all(opt.value != "CPU" for opt in sel.options)
            # Custom mode preserves selection order: H100 then L4
            mode.value = "custom"
            await pilot.pause()
            sel.select("H100")
            await pilot.pause()
            sel.select("L4")
            await pilot.pause()
            assert app.screen._colab_fallback_order == ["H100", "L4"]
            app.screen.action_save()
            await pilot.pause()
            assert json.loads((tmp_path / "config.json").read_text())["gpu_fallback"] == "H100,L4"

            # ConfirmScreen shows the exact ordered fallback GPUs
            confirm = ConfirmScreen("colab", {"model_id": "o/m-8B-GGUF", "params_b": 8.0, "gpu": "A100", "timeout": "4h"}, check_arch=False)
            app.push_screen(confirm)
            await pilot.pause()
            text = str(confirm.query_one("#confirm-main", Static).render())
            assert "H100 80G → L4 24G" in text

            # Env override disables fallback and is explicitly noted
            monkeypatch.setenv("MODSERVE_GPU_FALLBACK", "none")
            confirm._refresh()
            text_none = str(confirm.query_one("#confirm-main", Static).render())
            assert "fallback disabled" in text_none and "MODSERVE_GPU_FALLBACK=none" in text_none

    asyncio.run(_run())


def test_gpu_fallback_settings_saved_per_provider(monkeypatch, tmp_path) -> None:
    import json

    from textual.widgets import Select, SelectionList

    from src.providers import load_provider_config, resolve_gpu_fallback_setting
    from src.tui.app import ModserveApp, SettingsScreen

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.delenv("MODSERVE_GPU_FALLBACK", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"gpu_fallback": "L4,T4"}))
    monkeypatch.setattr(ModserveApp, "action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr(ModserveApp, "refresh_balances", lambda self, **kw: None)

    async def _run() -> None:
        app = ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.push_screen(SettingsScreen("runpod"))
            await pilot.pause(0.1)
            colab_mode = app.screen.query_one("#colab-fallback-mode", Select)
            runpod_mode = app.screen.query_one("#runpod-fallback-mode", Select)
            # The legacy global key belongs to Colab, not RunPod.
            assert colab_mode.value == "custom"
            assert app.screen._fallback_orders["colab"] == ["L4", "T4"]
            assert runpod_mode.value == "auto"

            runpod_mode.value = "custom"
            await pilot.pause()
            runpod_sel = app.screen.query_one("#runpod-fallback-select", SelectionList)
            runpod_sel.select("RTX 4090")
            await pilot.pause()
            runpod_sel.select("H100")
            await pilot.pause()
            app.screen.action_save()
            await pilot.pause()

            assert load_provider_config("runpod")["gpu_fallback"] == "RTX 4090,H100"
            assert load_provider_config("colab")["gpu_fallback"] == "L4,T4"
            assert json.loads((tmp_path / "config.json").read_text())["gpu_fallback"] == "L4,T4"
            assert resolve_gpu_fallback_setting("", "runpod") == ("config", "custom", ("RTX 4090", "H100"), ())
            assert resolve_gpu_fallback_setting("", "colab") == ("config", "custom", ("L4", "T4"), ())

            app.push_screen(SettingsScreen("colab"))
            await pilot.pause(0.1)
            assert app.screen._fallback_orders["runpod"] == ["RTX 4090", "H100"]
            assert app.screen._fallback_orders["colab"] == ["L4", "T4"]

    asyncio.run(_run())


def test_outdated_cli_is_marked_on_connect_and_updated_only_on_keypress(monkeypatch) -> None:
    from src.providers.updates import CliUpdate
    from src.tui import app as tui_app

    update = CliUpdate("colab", "0.8.0", "0.8.1", ("uv", "tool", "upgrade", "google-colab-cli"))
    ran: list[list[str]] = []
    monkeypatch.setattr(tui_app, "check_cli_updates", lambda: {"colab": update})
    monkeypatch.setattr(tui_app.LoginScreen, "_run", lambda self, argv: ran.append(argv))

    async def _run() -> None:
        app = tui_app.ModserveApp()
        async with app.run_test(size=(180, 40)) as pilot:
            await app.workers.wait_for_complete()
            assert app._cli_updates == {"colab": update}
            app.push_screen(tui_app.ConnectScreen())
            await pilot.pause()
            options = app.screen.query_one("#provider-list", tui_app.OptionList)
            assert "0.8.1" in str(options.get_option("colab").prompt)
            screen = tui_app.LoginScreen("colab")
            monkeypatch.setattr(screen, "action_login", lambda: None)
            app.push_screen(screen)
            await pilot.pause()
            assert ran == []
            await pilot.press("u")
            await pilot.pause()
            assert ran == [list(update.argv)]
            screen._done(0)
            assert app._cli_updates == {}

    asyncio.run(_run())


def test_saving_settings_keeps_exact_min_likes_and_downloads(monkeypatch, tmp_path):
    from src.tui.app import ModserveApp, SettingsScreen
    from src.tui.state import get_min_downloads, get_min_likes, save_fetch_settings

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    save_fetch_settings(min_likes=1250, min_downloads=10_480)

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(120, 30)) as pilot:
            app.push_screen(SettingsScreen("modal"))
            await pilot.pause(0.1)
            app.screen.action_save()
            await pilot.pause(0.1)

    asyncio.run(run())
    assert (get_min_likes(), get_min_downloads()) == (1250, 10_480)


def test_api_key_screen_refreshes_statuses_and_balances_after_save(monkeypatch, tmp_path) -> None:
    from textual.widgets import Input

    from src.providers import load_provider_config
    from src.tui.app import ApiKeyScreen, ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    calls: list[str] = []
    monkeypatch.setattr(ModserveApp, "action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr(ModserveApp, "refresh_balances", lambda self, **kw: calls.append("refresh"))

    async def _run() -> None:
        app = ModserveApp()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause(0.05)
            calls.clear()
            app.push_screen(ApiKeyScreen("runpod"))
            await pilot.pause()
            inp = app.screen.query_one("#api-key", Input)
            inp.value = "rp-key"
            await pilot.press("enter")
            await pilot.pause(0.1)
            calls.append("after")

    asyncio.run(_run())
    assert load_provider_config("runpod")["api_key"] == "rp-key"
    assert calls[0] == "refresh" and "after" in calls


def test_confirm_provider_switch_respects_max_price_ceiling(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    import src.tui.app as tui
    from src.providers import PROVIDERS

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(tui, "get_all_provider_statuses", lambda: [
        SimpleNamespace(name="modal", ready=True), SimpleNamespace(name="runpod", ready=True),
    ])
    provider = PROVIDERS["runpod"]
    saved = {k: dict(v) for k, v in provider.info.gpu_tiers.items()}
    try:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update({
            "RTX 4090": {"vram": 24, "rank": 4, "cost_per_hour": 0.90, "available": True},
            "RTX 5090": {"vram": 32, "rank": 5, "cost_per_hour": 0.50, "available": True},
            "A100-80GB": {"vram": 80, "rank": 5, "cost_per_hour": 2.50, "available": True},
        })
        preset = {"model_id": "org/m-8B-GGUF", "params_b": 8.0, "gpu": "A100", "timeout": "4h", "cache": "q8_0"}

        async def _run() -> dict:
            app = _Host(tui.ConfirmScreen("modal", preset, check_arch=False))
            async with app.run_test() as pilot:
                await pilot.pause()
                app.screen._change_provider(1)
                await pilot.pause()
                return dict(preset)

        final = asyncio.run(_run())
        assert final["provider"] == "runpod" and final["gpu"] == "RTX 5090"
    finally:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update(saved)


def test_confirm_keeps_price_warning_when_cache_warning_present(monkeypatch, tmp_path) -> None:
    import src.tui.app as tui
    from src.providers import PROVIDERS

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    provider = PROVIDERS["runpod"]
    saved = {k: dict(v) for k, v in provider.info.gpu_tiers.items()}
    try:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update({
            "RTX 4090": {"vram": 24, "rank": 4, "cost_per_hour": 0.90, "available": True},
        })
        preset = {
            "model_id": "org/m-1B-GGUF", "params_b": 1.0, "gpu": "RTX 4090",
            "timeout": "4h", "cache": "turbo4",
        }

        async def _run() -> str:
            app = _Host(tui.ConfirmScreen("runpod", preset, check_arch=False))
            async with app.run_test() as pilot:
                await pilot.pause()
                return str(app.screen.query_one("#confirm-image", Static).render())

        text = asyncio.run(_run())
        assert "above the max hourly price" in text
        assert "isn't supported by this image" in text
    finally:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update(saved)
