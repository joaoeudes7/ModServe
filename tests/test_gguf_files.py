from src.gguf_files import classify, default_drafter_index, default_model_index, dflash_run_options, group_repo_files, quant_of


def test_quant_of_handles_unsloth_folders_and_ud_prefix():
    assert quant_of("UD-Q4_K_XL/m-UD-Q4_K_XL-00001-of-00003.gguf") == "UD-Q4_K_XL"
    assert quant_of("m-Q4_K_M.gguf") == "Q4_K_M"
    assert quant_of("BF16/m-BF16-00001-of-00002.gguf") == "BF16"
    assert quant_of("m-MXFP4.gguf") == "MXFP4"
    assert quant_of("m-MXFP4_MOE.gguf") == "MXFP4_MOE"
    assert quant_of("m-TQ1_0.gguf") == "TQ1_0"
    assert quant_of("m-TQ2_0.gguf") == "TQ2_0"
    assert quant_of("m-Uncensored-LoRA.gguf") == ""


def test_classify_extras():
    assert classify("mmproj-m-BF16.gguf") == "mmproj"
    assert classify("m-Uncensored-LoRA.gguf") == "lora"
    assert classify("m-LoRA.gguf") == "lora"
    assert classify("imatrix_unsloth.gguf") == "imatrix"
    assert classify("MTP/mtp-m-Q4_K_M.gguf") == "draft"
    assert classify("mtp-m-Q4.gguf") == "draft"
    assert classify("MTP/dflash-m.gguf") == "draft"
    assert classify("dflash-m-Q4_0.gguf") == "draft"
    # Whole-token matching must not misclassify ordinary model names.
    for name in ("m-Q4_K_M.gguf", "RWKV-Eagle-7B-Q4_K_M.gguf", "Flora-3B-Q4_K_M.gguf", "Gemma-Drafty-9B-Q4_K_M.gguf"):
        assert classify(name) == "model"


def test_group_one_folder_per_quant_with_shards():
    files = [
        ("UD-Q4_K_XL/m-00001-of-00002.gguf", 10_000_000_000),
        ("UD-Q4_K_XL/m-00002-of-00002.gguf", 8_000_000_000),
        ("UD-IQ2_M/m-00001-of-00001.gguf", 7_000_000_000),
        ("mmproj-m-BF16.gguf", 1_000_000_000),
        ("MTP/dflash-m-Q4_0.gguf", 1_500_000_000),
        ("m-LoRA.gguf", 100_000_000),
    ]
    r = group_repo_files(files)
    assert [c.quant for c in r.models] == ["UD-IQ2_M", "UD-Q4_K_XL"]
    assert r.models[1].size_gb == 18.0 and r.models[1].filename.endswith("00001-of-00002.gguf")
    assert [c.quant for c in r.drafters] == ["Q4_0"]
    assert r.has_mmproj and r.skipped == 1


def test_defaults_prefer_q4_k_m_and_small_drafter():
    r = group_repo_files([("m-Q8_0.gguf", 3e10), ("m-Q4_K_M.gguf", 1.5e10), ("m-IQ2_XS.gguf", 7e9),
                          ("dflash-m-Q8_0.gguf", 3e9), ("dflash-m-Q4_0.gguf", 1.5e9)])
    assert r.models[default_model_index(r.models)].quant == "Q4_K_M"
    assert r.drafters[default_drafter_index(r.drafters)].quant == "Q4_0"


def test_dflash_run_options():
    o = dflash_run_options("o/r", "dflash-x-Q4_0.gguf")
    assert o["dflash_model"] == "o/r:dflash-x-Q4_0.gguf" and o["spec_type"] == "draft-dflash2"
    assert "--no-mmproj" in str(o["extra_args"])


def test_shard_total_and_download_scope_to_requested_set(monkeypatch):
    import sys
    import types

    from src.gguf_files import download_gguf, gguf_total_size

    sizes = {
        "m-00001-of-00002.gguf": 10_000_000_000,
        "m-00002-of-00002.gguf": 10_000_000_000,
        "m-Q8-00001-of-00002.gguf": 25_000_000_000,
        "m-Q8-00002-of-00002.gguf": 25_000_000_000,
    }
    downloaded: list[str] = []

    class Api:
        def __init__(self, token=None):
            pass

        def model_info(self, repo, files_metadata=False, timeout=None):
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=n, size=s) for n, s in sizes.items()])

    fake = types.SimpleNamespace(
        HfApi=Api,
        list_repo_files=lambda repo, token=None: list(sizes),
        hf_hub_download=lambda repo, filename, token=None: downloaded.append(filename) or f"/cache/{filename}",
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert gguf_total_size("o/r", "m-00001-of-00002.gguf") == 20_000_000_000  # not 70 GB
    path = download_gguf("o/r", "m-00001-of-00002.gguf", "tok")
    assert path == "/cache/m-00001-of-00002.gguf"
    assert downloaded == ["m-00002-of-00002.gguf", "m-00001-of-00002.gguf"]  # other quant untouched; target last


def test_quant_bits_are_derived_for_names_missing_from_the_table():
    import pytest

    from src.tui.state import bits_per_weight, hint_quant

    assert bits_per_weight("Q8_K_XL") > 8 and bits_per_weight("UD-Q6_K_XL") > 6.5
    assert bits_per_weight("Q5_K_SOMETHING") == pytest.approx(5.6) and bits_per_weight("weird") >= 8.5  # unknown = pessimistic
    assert hint_quant(["Q8_K_XL", "BF16"]) == "Q8_K_XL"


def test_file_cache_arg_is_the_single_rule_for_list_picker_and_confirm():
    from src.providers import TURBO_KV_TYPES
    from src.tui.state import file_cache_arg

    assert file_cache_arg({"cache": "auto"}, TURBO_KV_TYPES) == "auto"  # walks the ladder per file
    assert file_cache_arg({"cache": "auto", "kv_profile": "quality"}, TURBO_KV_TYPES) == "f16"
    assert file_cache_arg({"cache": "q8_0", "kv_profile": "quality"}, TURBO_KV_TYPES) == "q8_0"  # explicit wins
    assert file_cache_arg({"cache": "auto", "kv_profile": "balanced"}, TURBO_KV_TYPES) == "turbo4"
    assert file_cache_arg({"cache": "auto"}, ("q8_0", "q4_0", "f16"), kv_types=False) == "f16"


def test_one_odd_repo_does_not_hide_the_rest_of_the_listing(monkeypatch):
    from datetime import datetime, timezone

    import huggingface_hub

    from src.tui import state

    now = datetime.now(timezone.utc)

    class M:
        def __init__(self, mid, gguf):
            self.id, self.last_modified, self.gguf, self.siblings = mid, now, gguf, []

    class Api:
        def __init__(self, token=None):
            pass

        def list_models(self, **kw):
            return [M("o/bad-4B-GGUF", {"total": "n/a"}), M("o/good-4B-GGUF", {"total": 4_000_000_000})]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    ids = [p["model_id"] for p in state.fetch_trending_gguf_presets(max_params_b=60, limit=5)]
    assert ids == ["o/bad-4B-GGUF", "o/good-4B-GGUF"]


def test_concurrent_repo_file_loads_share_one_request():
    import threading
    import time
    from types import SimpleNamespace

    from src.tui import state

    repo = "org/concurrent-gguf"
    state._REPO_FILES.pop(repo, None)
    calls: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def fetch(r, token=None):
        calls.append(r)
        started.set()
        release.wait(2)
        return SimpleNamespace(models=[], drafters=[], dims=None, ctx_len=0)

    results: list[object] = []
    first = threading.Thread(target=lambda: results.append(state.load_repo_files(repo, fetch=fetch)))
    first.start()
    assert started.wait(2)
    second = threading.Thread(target=lambda: results.append(state.load_repo_files(repo, fetch=fetch)))
    second.start()
    time.sleep(0.05)  # let the second caller join the request in flight
    release.set()
    for t in (first, second):
        t.join(2)
    try:
        assert calls == [repo]  # one model_info request, not one per caller
        assert len(results) == 2 and all(r is not None for r in results)
    finally:
        state._REPO_FILES.pop(repo, None)


def test_resolve_quant_file_finds_the_file_behind_a_tag(monkeypatch):
    from types import SimpleNamespace

    from src import gguf_files

    siblings = [SimpleNamespace(rfilename=f"m-{q}.gguf", size=2_000_000_000) for q in ("Q4_K_M", "Q8_0")]
    api = SimpleNamespace(model_info=lambda *_a, **_k: SimpleNamespace(siblings=siblings))
    monkeypatch.setattr("huggingface_hub.HfApi", lambda **_k: api)
    assert gguf_files.resolve_quant_file("a/b", "q4_k_m") == "m-Q4_K_M.gguf"
    assert gguf_files.resolve_quant_file("a/b", "Q2") == ""
