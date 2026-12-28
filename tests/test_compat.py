from src.compat import ImageVerdict, check_image_arch, pick_gguf_files
from src.providers import TURBO_CUDA_IMAGE

UPSTREAM = "ghcr.io/ggml-org/llama.cpp:server-cuda"


def _archs(table):
    return lambda url: table.get(url)


def test_pick_single_quant_file():
    files = ["README.md", "m-Q4_K_M.gguf", "m-Q8_0.gguf", "mmproj-m-f16.gguf"]
    assert pick_gguf_files(files) == ["m-Q4_K_M.gguf"]
    assert pick_gguf_files(files, "Q8_0") == ["m-Q8_0.gguf"]


def test_pick_shards_complete_and_incomplete():
    shards = ["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf"]
    assert pick_gguf_files(shards) == shards
    assert pick_gguf_files(shards[:1]) == []


def test_pick_ambiguous_returns_empty():
    assert pick_gguf_files(["a-Q4_K_M.gguf", "b-Q4_K_M.gguf"]) == []
    assert pick_gguf_files(["a-Q5.gguf", "b-Q6.gguf"]) == []


def test_check_unknown_when_no_arch_or_custom_image():
    v = check_image_arch(TURBO_CUDA_IMAGE, "x/y", arch_of=lambda m, t: None, archs_for=_archs({}))
    assert v.status == "unknown"
    called = []
    custom = check_image_arch("my/own:image", "o/r", arch_of=lambda m, t: called.append(m), archs_for=lambda u: None)
    assert custom.status == "unknown" and not called


def test_check_ok_and_unsupported_with_alternative():
    from src.providers import IMAGE_PRESETS

    turbo = next(p for p in IMAGE_PRESETS if p.image == TURBO_CUDA_IMAGE)
    upstream = next(p for p in IMAGE_PRESETS if p.image == UPSTREAM)
    table = {turbo.arch_source: frozenset({"llama"}), upstream.arch_source: frozenset({"llama", "muse-glimmer"})}
    ok = check_image_arch(TURBO_CUDA_IMAGE, "x/y", arch_of=lambda m, t: "llama", archs_for=_archs(table))
    assert ok.status == "ok"
    bad = check_image_arch(TURBO_CUDA_IMAGE, "x/y", arch_of=lambda m, t: "muse-glimmer", archs_for=_archs(table))
    assert isinstance(bad, ImageVerdict) and bad.status == "unsupported" and bad.alternative == UPSTREAM


def test_check_unsupported_everywhere_has_no_alternative():
    from src.providers import IMAGE_PRESETS

    table = {p.arch_source: frozenset({"llama"}) for p in IMAGE_PRESETS if p.arch_source}
    v = check_image_arch(TURBO_CUDA_IMAGE, "x/y", arch_of=lambda m, t: "nope", archs_for=_archs(table))
    assert v.status == "unsupported" and v.alternative == ""


def test_a_failed_arch_fetch_is_retried_not_remembered(monkeypatch):
    from src import compat

    compat._ARCHS.pop("https://x/arch", None)
    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b'{ LLM_ARCH_LLAMA,  "llama" }'

    def fake_urlopen(url, timeout=0):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("offline")
        return Resp()

    monkeypatch.setattr(compat.urllib.request, "urlopen", fake_urlopen)
    try:
        assert compat.fetch_supported_archs("https://x/arch") is None  # offline once
        assert compat.fetch_supported_archs("https://x/arch") == frozenset({"llama"})  # and fine the next time
    finally:
        compat._ARCHS.pop("https://x/arch", None)


def test_only_new_or_uncommon_architectures_get_a_warning():
    from src.compat import new_arch_warning

    assert "muse-glimmer" in new_arch_warning("muse-glimmer")
    assert new_arch_warning("llama") == new_arch_warning("qwen35") == new_arch_warning("") == ""


def test_confirm_screen_shows_the_new_architecture_note_without_blocking(monkeypatch):
    from src.tui import app as tui

    screen = tui.ConfirmScreen.__new__(tui.ConfirmScreen)
    screen.provider, screen._arch_blocked, screen.preset = "modal", False, {}
    monkeypatch.setattr(screen, "_refresh", lambda: None, raising=False)
    screen._show_arch(ImageVerdict("ok", "muse-glimmer"), "modal", False)
    assert "muse-glimmer" in screen._arch_note and not screen._arch_blocked
