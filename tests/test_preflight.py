"""Checks before allocation, and what happens when Google has no GPU."""
import subprocess

from huggingface_hub import errors

from src import cli, preflight
from src.providers import colab


def test_missing_file_and_inaccessible_repo_are_reported(monkeypatch):
    class Api:
        def __init__(self, token=None):
            pass

        def auth_check(self, repo):
            if repo == "org/gated":
                raise errors.GatedRepoError("no", response=_Response())

        def list_repo_files(self, repo):
            return ["model.gguf"]

    class _Response:
        status_code, headers, request = 403, {}, None

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    assert preflight.model_problems("org/m", "model.gguf", "org/m:draft.gguf") == ["org/m has no file named draft.gguf."]
    assert "gated" in preflight.model_problems("org/gated")[0]
    assert preflight.model_problems("org/m", "Q4_K_M") == []


def _run(monkeypatch, config, results):
    provider, tried = colab.ColabProvider(), []

    def fake_run(cmd, *args, **kwargs):
        if cmd[:2] == ["colab", "new"]:
            tried.append(cmd[-1])
            code, err = results(cmd[-1], len(tried))
            return subprocess.CompletedProcess(cmd, code, None, err)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(provider, "ensure_auth", lambda: True)
    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    monkeypatch.setattr(colab, "_run_streaming", lambda cmd, on_line: 0)
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    return provider.run(config), tried


def _config(**extra):
    return cli.SessionConfig(
        sid="s1", model_id="org/m", hf_token="", api_key="", timeout_secs=3600,
        gpu_tier="A100", suffix="", gguf_model="org/m", gguf_filename="", **extra,
    )


BUSY = (1, "Traceback...\nColabRequestError: Failed to issue request POST https://x?y=1: Service Unavailable")


def test_capacity_errors_are_retried_then_succeed(monkeypatch, capsys):
    code, tried = _run(monkeypatch, _config(capacity_wait=600), lambda gpu, n: BUSY if n < 3 else (0, ""))
    assert code == 0 and tried == ["A100", "A100", "A100"]
    out = capsys.readouterr().out
    assert "Traceback" not in out and "POST https://x: Service Unavailable" in out


def test_fallback_gpu_only_on_capacity_errors(monkeypatch):
    code, tried = _run(monkeypatch, _config(fallback_gpus=("L4",)), lambda gpu, n: BUSY if gpu == "A100" else (0, ""))
    assert code == 0 and tried == ["A100", "L4"]
    code, tried = _run(monkeypatch, _config(fallback_gpus=("L4",)), lambda gpu, n: (1, "AuthError: nope"))
    assert code == 1 and tried == ["A100"]


def test_all_gpus_are_retried_in_rounds(monkeypatch):
    code, tried = _run(monkeypatch, _config(capacity_wait=600, fallback_gpus=("L4",)), lambda gpu, n: BUSY if n < 4 else (0, ""))
    assert code == 0 and tried == ["A100", "L4", "A100", "L4"]


def test_default_fallback_is_every_other_gpu_that_fits(monkeypatch):
    import argparse

    monkeypatch.delenv("MODSERVE_GPU_FALLBACK", raising=False)
    monkeypatch.setattr("src.providers.load_config", lambda: {})
    monkeypatch.setattr(cli, "check_gpu_fit", lambda params, gpu, *a: (gpu != "T4", ""))
    provider = colab.ColabProvider()
    info = {"params_b": 4.0}
    config = cli.dataclasses.replace(_config(), ctx_size=32768)
    found = cli._fallback_gpus(argparse.Namespace(fallback_gpu="", force=False), provider, config, info)
    assert found and "A100" not in found and "T4" not in found
    assert cli._fallback_gpus(argparse.Namespace(fallback_gpu="none", force=False), provider, config, info) == ()


def test_gpu_fallback_core_parsing_and_precedence(monkeypatch):
    from src.providers import (
        fallback_gpu_candidates,
        format_gpu_fallback,
        gpu_fallback_choices,
        parse_gpu_fallback,
        resolve_gpu_fallback_setting,
    )

    choices = gpu_fallback_choices("colab")
    assert "CPU" not in choices and "T4" in choices and "L4" in choices
    assert parse_gpu_fallback("L4, BOGUS, CPU, t4, L4", "colab") == ("custom", ("L4", "T4"), ("BOGUS", "CPU"))
    assert format_gpu_fallback("custom", ("L4", "T4", "L4")) == "L4,T4"
    assert fallback_gpu_candidates("colab", "L4", mode="custom", gpus=("L4", "A100", "T4")) == ("A100", "T4")
    assert fallback_gpu_candidates("colab", "L4", mode="none", gpus=("A100",)) == ()

    monkeypatch.setattr("src.providers.load_config", lambda: {"gpu_fallback": "A100"})
    monkeypatch.delenv("MODSERVE_GPU_FALLBACK", raising=False)
    assert resolve_gpu_fallback_setting("", "colab") == ("config", "custom", ("A100",), ())
    monkeypatch.setenv("MODSERVE_GPU_FALLBACK", "none")
    assert resolve_gpu_fallback_setting("", "colab") == ("env", "none", (), ())
    assert resolve_gpu_fallback_setting("L4,T4", "colab") == ("cli", "custom", ("L4", "T4"), ())


def test_colab_balance_handles_commas(monkeypatch):
    import importlib.util
    from pathlib import Path

    # Load an unpatched copy because conftest._no_arch_lookup_in_cli stubs src.preflight.colab_balance.
    spec = importlib.util.spec_from_file_location("preflight_real", Path(__file__).resolve().parent.parent / "src" / "preflight.py")
    real_preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real_preflight)
    seen = []
    monkeypatch.setattr(type(colab.COLAB_INFO), "find_cli", lambda self: "/opt/bin/colab")
    monkeypatch.setattr(
        real_preflight.subprocess, "run",
        lambda cmd, **kw: seen.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0, "Balance: 1,234.50 CUs\n", ""),
    )
    assert real_preflight.colab_balance() == 1234.50
    assert seen == [["/opt/bin/colab", "usage"]]
    assert real_preflight.parse_colab_balance("Current balance: 391.78 compute units") == 391.78
    assert real_preflight.parse_colab_balance("nothing") is None

    monkeypatch.setattr(type(colab.COLAB_INFO), "find_cli", lambda self: None)
    assert real_preflight.colab_balance() is None


def _load_measure_vram():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "measure_vram.py"
    spec = importlib.util.spec_from_file_location("measure_vram_mod", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_measure_script_plans_only_unless_run_is_given(monkeypatch, capsys):
    import sys

    mod = _load_measure_vram()
    monkeypatch.setattr(mod, "_plan", lambda args: ("o/r", "f.gguf", 2.5, None))
    monkeypatch.setattr(mod, "_measure_remote", lambda *a, **k: (_ for _ in ()).throw(AssertionError("billable call started")))
    monkeypatch.setattr(sys, "argv", ["measure_vram.py", "--model", "o/r:f.gguf"])
    mod.main()
    assert "nothing was billed" in capsys.readouterr().out


def test_measure_vram_guards_zero_used_mib(monkeypatch, capsys):
    import sys

    mod = _load_measure_vram()
    monkeypatch.setattr(mod, "_plan", lambda args: ("o/m", "m.gguf", 2.0, None))
    monkeypatch.setattr(mod, "estimate_vram_from_file_size", lambda *a, **k: 4.0)
    monkeypatch.setattr(
        mod, "_measure_remote",
        lambda *a, **k: [{"ctx": 4096, "cache": "f16", "used_mib": 0, "ok": True}],
    )
    monkeypatch.setattr(sys, "argv", ["measure_vram.py", "--model", "o/m:m.gguf", "--ctxs", "4096", "--caches", "f16", "--run"])
    mod.main()
    out = capsys.readouterr().out
    assert "n/a" in out
