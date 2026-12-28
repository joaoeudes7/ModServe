import hashlib
import io
import os
import shlex
import shutil
import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from src.providers.binary_cache import BINARY_CACHE_SNIPPET


def _load(config=None):
    ns = {"os": os, "shlex": shlex, "shutil": shutil, "subprocess": subprocess, "CONFIG": config or {}, "TAG": "test"}
    exec(compile(BINARY_CACHE_SNIPPET, "snippet", "exec"), ns)  # noqa: S102 (our own remote-side code)
    return ns


def _tar(tmp_path, members):
    path = tmp_path / "cache.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_cache_name_depends_on_fork_gpu_and_cuda(monkeypatch):
    ns = _load({"ctk": "turbo4"})

    def fake_run(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(stdout="8.9\n", returncode=0)
        return SimpleNamespace(stdout="Cuda compilation tools, release 12.4, V12.4.131\n", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/nvcc")
    assert ns["bc_key"]() == ("turbo", "89", "12.4", "llama-server-turbo-sm89-cuda12.4.tar.gz")
    assert _load({"ctk": "q8_0"})["bc_key"]()[0] == "upstream"
    dory = _load({"fork": "dory"})
    dory["_SOURCE_SHAS"]["dory"] = "abc1234567"
    assert dory["bc_key"]()[3].startswith("llama-server-dory-abc1234567-sm")


def test_only_the_exact_binary_is_unpacked(tmp_path):
    ns = _load()
    target = str(tmp_path / "bin" / "llama-server")
    os.makedirs(os.path.dirname(target))
    good = _tar(tmp_path, [("llama-server", b"#!/bin/sh\n")])
    ns["_bc_extract"](str(good), target)
    assert os.access(target, os.X_OK)
    for members in ([("evil", b"x")], [("llama-server", b"x"), ("../../etc/x", b"y")], [("/abs/llama-server", b"x")]):
        with pytest.raises(RuntimeError):
            ns["_bc_extract"](str(_tar(tmp_path, members)), target)


def test_prebuilt_release_is_rejected_on_a_checksum_mismatch(tmp_path, monkeypatch):
    ns = _load({"ctk": "q8_0"})
    data = _tar(tmp_path, [("llama-server", b"#!/bin/sh\n")]).read_bytes()

    class Resp:
        def __init__(self, body):
            self.body = io.BytesIO(body)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return self.body.read(n)

    def serve(good_sha):
        def opener(url, timeout=0):
            if url.endswith(".sha256"):
                return Resp((hashlib.sha256(data).hexdigest() if good_sha else "0" * 64).encode() + b"  file\n")
            return Resp(data)
        return opener

    monkeypatch.setitem(ns, "bc_key", lambda: ("upstream", "89", "12.4", "x.tar.gz"))
    monkeypatch.setenv("MODSERVE_RELEASE_URL", "https://example.invalid/releases")  # a release you host: opt-in
    target = str(tmp_path / "llama-server")
    ns["urllib"].request.urlopen = serve(False)
    with pytest.raises(RuntimeError, match="sha256"):
        ns["_bc_fetch_release"](target)
    assert not os.path.exists(target)
    ns["urllib"].request.urlopen = serve(True)
    assert ns["_bc_fetch_release"](target) == "prebuilt release" and os.path.isfile(target)


def test_no_release_is_tried_unless_one_is_configured(monkeypatch, tmp_path):
    ns = _load({"ctk": "q8_0"})
    monkeypatch.delenv("MODSERVE_RELEASE_URL", raising=False)
    monkeypatch.setitem(ns, "bc_key", lambda: ("upstream", "89", "12.4", "x.tar.gz"))
    ns["urllib"].request.urlopen = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used without opt-in"))
    assert ns["_bc_fetch_release"](str(tmp_path / "llama-server")) is None


def test_nothing_configured_means_build_it(monkeypatch, tmp_path):
    ns = _load({"ctk": "q8_0"})
    monkeypatch.setitem(ns, "bc_key", lambda: ("upstream", "89", "12.4", "n.tar.gz"))
    monkeypatch.setitem(ns, "_bc_fetch_release", lambda target: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.delenv("MODSERVE_BIN_REPO", raising=False)
    assert ns["fetch_cached_binary"](str(tmp_path / "llama-server")) is None  # every source failed: caller compiles


def test_publish_binary_sends_the_token_inside_the_script_not_in_argv(monkeypatch):
    from src.providers import colab

    seen = {}

    def fake_run(cmd, *a, **k):
        seen["cmd"] = list(cmd)
        path = cmd[cmd.index("-f") + 1]
        seen["script"] = open(path, encoding="utf-8").read()
        seen["mode"] = os.stat(path).st_mode & 0o777
        return SimpleNamespace(returncode=0)

    provider = colab.ColabProvider()
    monkeypatch.setattr(provider, "ensure_auth", lambda: True)
    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    assert provider.publish_binary("current", "me/modserve-bin", "hf_SECRET", "turbo") == 0
    assert "hf_SECRET" not in " ".join(seen["cmd"])  # `ps` shows argv: the token must not be there
    assert "hf_SECRET" in seen["script"] and seen["mode"] == 0o600
    compile(seen["script"], "script", "exec")
    assert "'bin_repo': 'me/modserve-bin'" in seen["script"] and "turbo4" in seen["script"] and "publish_cached_binary('/usr/local/bin/llama-server')" in seen["script"]
    assert not os.path.exists(seen["cmd"][seen["cmd"].index("-f") + 1])  # and the file is gone afterwards


def test_bin_repo_setting_is_validated_and_persisted(monkeypatch, tmp_path):
    from src.tui import state

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    assert state.get_bin_repo() == ""
    assert not state.save_bin_repo("not a repo") and not state.save_bin_repo("a/b/c") and not state.save_bin_repo("../etc")
    assert state.save_bin_repo("joaoeudes7/modserve-bin") and state.get_bin_repo() == "joaoeudes7/modserve-bin"
    assert state.save_bin_repo("") and state.get_bin_repo() == ""


def test_list_controls_are_remembered_between_runs(monkeypatch, tmp_path):
    from src.tui import state

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    state.set_ui_pref("ui_order", "cost")
    state.set_ui_pref("ui_dflash_only", True)
    assert state.get_ui_pref("ui_order") == "cost" and state.get_ui_pref("ui_dflash_only") is True
    state.set_ui_pref("ui_order", "trending")  # the default is stored as "nothing"
    assert "ui_order" not in state.load_config()


def test_models_already_on_the_modal_volume_are_marked(monkeypatch, tmp_path):
    import asyncio

    from rich.text import Text

    import src.tui.app as tui

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(tui.ModserveApp, "action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr(tui, "modal_cached_models", lambda: {"o/cached-4B-GGUF"})

    async def run():
        app = tui.ModserveApp()
        async with app.run_test(size=(150, 40)) as pilot:
            await pilot.pause(0.5)
            app._cached_models = {"o/cached-4B-GGUF"}
            base = {"params_b": 4.0, "gpu": "T4", "timeout": "4h", "cache": "auto"}
            return (Text.from_markup(app._model_row({**base, "model_id": "o/cached-4B-GGUF"})).plain,
                    Text.from_markup(app._model_row({**base, "model_id": "o/other-4B-GGUF"})).plain,
                    Text.from_markup(app._detail_text({**base, "model_id": "o/cached-4B-GGUF"})).plain)

    cached, other, detail = asyncio.run(run())
    assert "●" in cached.split("  ")[0] and "●" not in other.split("  ")[0]
    assert "cached on Modal" in detail


def test_modal_volume_listing_is_parsed(monkeypatch):
    import sys
    from types import ModuleType

    from src.tui.state import modal_cached_models

    fake = ModuleType("modal")
    entry = lambda p: SimpleNamespace(path=p)  # noqa: E731
    fake.Volume = SimpleNamespace(from_name=lambda n: SimpleNamespace(listdir=lambda path: [
        entry("hub/models--unsloth--Qwen3.8-27B-GGUF"), entry("hub/.locks"), entry("hub/LFM2.5-2.6B-Q8_0.gguf"), entry("hub/models--org--a--b")]))
    monkeypatch.setitem(sys.modules, "modal", fake)
    assert modal_cached_models() == {"unsloth/Qwen3.8-27B-GGUF", "org/a--b"}


# --- official ggml-org release (upstream fork): no build ----------------------------------------------------------

def _official_ns(monkeypatch, tmp_path, *, driver=575, ctk="q8_0", extra=None):
    ns = _load({"ctk": ctk, **(extra or {})})
    monkeypatch.setitem(ns, "bc_key", lambda: ("turbo" if "turbo" in ctk else "upstream", "75", "12.4", "x.tar.gz"))
    monkeypatch.setitem(ns, "_bc_driver_major", lambda: driver)
    return ns


def _release(tag="b100"):
    def asset(name):
        return {"name": name, "browser_download_url": f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}",
                "digest": "sha256:" + "0" * 64}
    return {"tag_name": tag, "assets": [asset(f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"),
                                        asset(f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz")]}


def test_official_release_is_skipped_for_turbo_old_driver_and_cpu(monkeypatch, tmp_path):
    target = str(tmp_path / "llama-server")
    for kwargs in ({"ctk": "turbo4"}, {"driver": 550}):
        ns = _official_ns(monkeypatch, tmp_path, **kwargs)
        monkeypatch.setitem(ns, "_bc_pick_official", lambda: (_ for _ in ()).throw(AssertionError("must not look up")))
        assert ns["fetch_official_release"](target) is None
    ns = _official_ns(monkeypatch, tmp_path)
    monkeypatch.setitem(ns, "bc_key", lambda: ("upstream", "", "none", "x"))
    assert ns["fetch_official_release"](target) is None


def test_pick_official_takes_newest_release_with_both_assets_and_honours_the_pin(monkeypatch, tmp_path):
    ns = _official_ns(monkeypatch, tmp_path)
    no_cuda = {"tag_name": "b101", "assets": []}
    monkeypatch.setitem(ns, "_bc_get_json", lambda url: [no_cuda, _release("b100")])
    assert ns["_bc_pick_official"]()[0] == "b100"
    seen = []
    pinned = _official_ns(monkeypatch, tmp_path, extra={"llama_build": "b90"})
    monkeypatch.setitem(pinned, "_bc_get_json", lambda url: seen.append(url) or _release("b90"))
    assert pinned["_bc_pick_official"]()[0] == "b90" and seen[0].endswith("/tags/b90")
    bad = _official_ns(monkeypatch, tmp_path, extra={"llama_build": "../x"})
    with pytest.raises(RuntimeError):
        bad["_bc_pick_official"]()


def test_download_requires_a_matching_sha256_from_the_official_repo(monkeypatch, tmp_path):
    ns = _official_ns(monkeypatch, tmp_path)
    data = b"payload"

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda *a, **k: Resp(data))
    url = "https://github.com/ggml-org/llama.cpp/releases/download/b1/a.tar.gz"
    good = {"name": "a", "browser_download_url": url, "digest": "sha256:" + hashlib.sha256(data).hexdigest()}
    ns["_bc_download_asset"](good, str(tmp_path / "ok"))
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        ns["_bc_download_asset"]({**good, "digest": "sha256:" + "1" * 64}, str(tmp_path / "bad"))
    with pytest.raises(RuntimeError, match="checkable"):
        ns["_bc_download_asset"]({**good, "browser_download_url": "https://evil.example/a.tar.gz"}, str(tmp_path / "x"))
    with pytest.raises(RuntimeError, match="checkable"):
        ns["_bc_download_asset"]({**good, "digest": ""}, str(tmp_path / "y"))


def test_unpack_flat_drops_the_top_folder_and_rejects_escapes(tmp_path):
    ns = _load()
    ok = tmp_path / "ok.tar.gz"
    with tarfile.open(ok, "w:gz") as tar:
        for name, data in (("llama-b1/llama-server", b"bin"), ("llama-b1/libggml.so.1", b"lib")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("llama-b1/libggml.so")
        link.type, link.linkname = tarfile.SYMTYPE, "libggml.so.1"
        tar.addfile(link)
    ns["_bc_unpack_flat"](str(ok), str(tmp_path / "out"))
    assert (tmp_path / "out" / "llama-server").read_bytes() == b"bin"
    assert (tmp_path / "out" / "libggml.so").is_symlink()
    for name, kind in (("llama-b1/../evil", None), ("llama-b1/ln", "abs")):
        bad = tmp_path / "bad.tar.gz"
        with tarfile.open(bad, "w:gz") as tar:
            info = tarfile.TarInfo(name)
            if kind:
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(info)
        with pytest.raises(RuntimeError):
            ns["_bc_unpack_flat"](str(bad), str(tmp_path / "out2"))


def test_official_release_end_to_end_writes_a_wrapper_and_falls_back_on_failure(monkeypatch, tmp_path):
    ns = _official_ns(monkeypatch, tmp_path)
    target = str(tmp_path / "bin" / "llama-server")
    os.makedirs(os.path.dirname(target))
    monkeypatch.setitem(ns, "_bc_pick_official", lambda: ("b100", {"name": "m.tgz"}, {"name": "c.tgz"}))
    monkeypatch.setitem(ns, "_bc_download_asset", lambda asset, dest: open(dest, "wb").close())

    def unpack(path, dest):
        os.makedirs(dest, exist_ok=True)
        open(os.path.join(dest, "llama-server"), "w").write("#!/bin/sh\necho 'CUDA0: Tesla T4'\nexit 0\n")

    monkeypatch.setitem(ns, "_bc_unpack_flat", unpack)
    assert ns["fetch_official_release"](target) == target
    text = open(target).read()
    assert "LD_LIBRARY_PATH" in text and "llama-official/llama-server" in text and os.access(target, os.X_OK)

    os.remove(target)
    monkeypatch.setitem(ns, "_bc_unpack_flat", lambda p, d: (_ for _ in ()).throw(RuntimeError("boom")))
    assert ns["fetch_official_release"](target) is None and not os.path.exists(target)  # caller builds


def test_resolve_prebuilt_prefers_official_then_cache(monkeypatch, tmp_path):
    ns = _load()
    monkeypatch.setitem(ns, "fetch_official_release", lambda t: None)
    monkeypatch.setitem(ns, "fetch_cached_binary", lambda t: "cached")
    assert ns["resolve_prebuilt"]("t") == "cached"
    monkeypatch.setitem(ns, "fetch_official_release", lambda t: "official")
    assert ns["resolve_prebuilt"]("t") == "official"


def test_server_output_is_replayed_when_llama_server_dies_early(capsys, tmp_path):
    ns = _load()
    script = tmp_path / "srv.sh"
    script.write_text("#!/bin/sh\necho 'loading model'\necho 'error: unknown model architecture' >&2\nexit 1\n")
    os.chmod(script, 0o755)
    proc = ns["start_server"]([str(script)])
    proc.wait(timeout=10)
    ns["server_started"](proc, True)
    out = capsys.readouterr().out
    assert "unknown model architecture" in out and "last server output" in out


def test_official_release_requires_a_visible_cuda_device(monkeypatch, tmp_path):
    ns = _official_ns(monkeypatch, tmp_path)
    target = str(tmp_path / "bin" / "llama-server")
    os.makedirs(os.path.dirname(target))
    monkeypatch.setitem(ns, "_bc_pick_official", lambda: ("b100", {"name": "m.tgz"}, {"name": "c.tgz"}))
    monkeypatch.setitem(ns, "_bc_download_asset", lambda asset, dest: open(dest, "wb").close())

    def unpack(path, dest):
        os.makedirs(dest, exist_ok=True)
        open(os.path.join(dest, "llama-server"), "w").write("#!/bin/sh\necho 'no devices'\nexit 0\n")

    monkeypatch.setitem(ns, "_bc_unpack_flat", unpack)
    assert ns["fetch_official_release"](target) is None  # loads but cannot see the GPU: build/cache instead


def test_dory_models_build_nvidias_fork_and_never_use_the_official_release(monkeypatch):
    from src.providers import fork_for_arch

    assert fork_for_arch("dory2") == "dory" and fork_for_arch("llama") == "" and fork_for_arch("") == ""
    ns = _load({"ctk": "q8_0", "fork": "dory"})
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no gpu tools")))
    fork, _cap, _cuda, name = ns["bc_key"]()
    assert fork == "dory" and name.startswith("llama-server-dory-")
    assert ns["_FORKS"]["dory"][0].endswith("shan18/llama.cpp.git") and ns["_FORKS"]["dory"][1] == "nemotron-academia"
    assert ns["fetch_official_release"]("/tmp/x") is None  # the official build has no Dory 2


def test_fork_for_model_is_fail_open(monkeypatch):
    from src.providers.binary_cache import fork_for_model

    monkeypatch.setattr("src.compat.model_architecture", lambda m, t=None: "dory2")
    assert fork_for_model("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF") == "dory"
    monkeypatch.setattr("src.compat.model_architecture", lambda m, t=None: (_ for _ in ()).throw(OSError("offline")))
    assert fork_for_model("x/y") == ""


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("cpu_only", None),
        ("cuda", "/usr/bin/llama-server"),
        ("list_fails", None),
        ("no_nvidia", "/usr/bin/llama-server"),
    ],
)
def test_reusable_binary_verifies_cuda_for_system_llama_server(monkeypatch, tmp_path, mode, expected):
    ns = _load({"ctk": "q8_0"})
    candidate = str(tmp_path / "missing-llama-server")
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/llama-server" if name == "llama-server" else None)

    def fake_run(cmd, **kw):
        if mode == "no_nvidia":
            raise FileNotFoundError("nvidia-smi")
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if mode == "list_fails":
            raise OSError("boom")
        out = "CUDA0: Tesla T4\n" if mode == "cuda" else "Available devices:\n  CPU\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert ns["reusable_binary"](candidate) == expected


def test_reusable_binary_rejects_mismatched_fork_stamp(tmp_path):
    ns = _load({"ctk": "q8_0"})
    candidate = tmp_path / "llama-server"
    candidate.write_text("#!/bin/sh\nexit 0\n")
    candidate.chmod(0o755)
    ns["stamp_binary_fork"](str(candidate), "upstream")

    assert ns["reusable_binary"](str(candidate)) == str(candidate)
    ns["CONFIG"] = {"ctk": "turbo4"}
    assert ns["reusable_binary"](str(candidate)) is None
    ns["CONFIG"] = {"fork": "dory", "ctk": "q8_0"}
    assert ns["reusable_binary"](str(candidate)) is None


def test_favorites_store_the_listing_entry_not_the_lists_current_kv_profile(monkeypatch, tmp_path):
    import asyncio

    from src.tui import state
    from src.tui.app import ModserveApp

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr("src.tui.app.ModserveApp.action_load_trending", lambda self, silent=False: None)
    entry = {"model_id": "o/m-4B-GGUF", "params_b": 4.0, "gpu": "T4", "timeout": "4h", "cache": "auto"}

    async def run():
        app = ModserveApp()
        async with app.run_test(size=(150, 40)) as pilot:
            await pilot.pause(0.2)
            app._trending = [entry]
            app._render_view()
            await pilot.press("shift+tab", "right")  # KV control -> quality
            await pilot.press("f")
            return app._kv_profile

    assert asyncio.run(run()) == "quality"
    saved = next(p for p in state.saved_presets() if p["model_id"] == "o/m-4B-GGUF")
    assert "kv_profile" not in saved and "force" not in saved  # the list's profile is not frozen into the favorite


def test_publish_cached_binary_rejects_non_elf(monkeypatch, tmp_path, capsys):
    ns = _load({"ctk": "q8_0", "bin_repo": "me/bin"})
    called = []
    monkeypatch.setitem(ns, "bc_key", lambda: called.append("bc_key") or ("upstream", "75", "12.4", "x.tar.gz"))

    wrapper = tmp_path / "llama-server"
    wrapper.write_text("#!/bin/sh\nexec real \"$@\"\n", encoding="utf-8")
    ns["publish_cached_binary"](str(wrapper))
    assert called == []
    assert "not an ELF binary" in capsys.readouterr().out

    elf = tmp_path / "llama-server-elf"
    elf.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 16)
    monkeypatch.delenv("MODSERVE_BIN_REPO", raising=False)
    monkeypatch.setitem(ns, "_bc_repo", lambda: "")
    monkeypatch.setattr(tarfile, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not pack without repo")))
    ns["publish_cached_binary"](str(elf))
    assert called == []


def test_make_image_script_parses_sha_validates_and_extracts_single_file(tmp_path):
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "make-image.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker_log = tmp_path / "docker.log"
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {docker_log}\n", encoding="utf-8")
    fake_docker.chmod(0o755)

    def run_case(fname, members):
        work_in = tmp_path / ("case-" + fname.replace("/", "_"))
        work_in.mkdir(exist_ok=True)
        tar_path = work_in / fname
        with tarfile.open(tar_path, "w:gz") as tar:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        fake_py = fake_bin / "py.sh"
        fake_py.write_text(
            f"""#!/usr/bin/env python3
import os, sys
if len(sys.argv) >= 5 and sys.argv[1] == "-I" and sys.argv[2] == "-":
    # Fetch step passes (repo, file, out); extract step passes (tarball, dest_dir)
    if len(sys.argv) == 6:
        print({str(tar_path)!r})
        sys.exit(0)
os.execv({os.sys.executable!r}, [{os.sys.executable!r}, *sys.argv[1:]])
""",
            encoding="utf-8",
        )
        fake_py.chmod(0o755)
        env = dict(os.environ, PYTHON=str(fake_py), PATH=f"{fake_bin}:{os.environ['PATH']}")
        docker_log.unlink(missing_ok=True)
        res = subprocess.run(
            ["bash", str(script), "--repo", "me/bin", "--file", fname, "--tag", "img:test"],
            env=env, capture_output=True, text=True,
        )
        return res, docker_log.read_text(encoding="utf-8") if docker_log.exists() else ""

    res, logged = run_case("llama-server-turbo-0123456789-sm89-cuda12.8.tar.gz", [("llama-server", b"bin")])
    assert res.returncode == 0, res.stderr
    assert "LLAMA_FORK=turbo" in logged and "LLAMA_SM=89" in logged and "LLAMA_CUDA=12.8" in logged
    assert "BASE=nvidia/cuda:12.8.1-runtime-ubuntu22.04" in logged
    assert not (script.parent / "build").exists()

    res_bad_name, _ = run_case("unexpected.tar.gz", [("llama-server", b"bin")])
    assert res_bad_name.returncode != 0 and "unrecognized cache tarball name" in res_bad_name.stderr

    res_extra, _ = run_case(
        "llama-server-upstream-sm75-cuda12.4.tar.gz",
        [("llama-server", b"bin"), ("extra", b"evil")],
    )
    assert res_extra.returncode != 0 and "unexpected cache contents" in res_extra.stderr
