import pytest

import src.cli as cli
from src.cli import (
    DEFAULT_SESSION_ID,
    GPU_CLASS_MAP,
    GPU_TIERS,
    make_api_url,
    make_api_url_from_base,
    make_base_url,
    build_session_config,
    check_gpu_fit,
    extract_modal_dev_base_url,
    extract_modal_run_id,
    fmt,
    gpu_url_name,
    make_url,
    normalize_gpu_tier,
    parse_duration,
    recommend_gpu,
    resolve_model_selection,
    resolve_session_id,
)


class TestParseDuration:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("30s", 30),
            ("5m", 300),
            ("2h", 7200),
            ("1d", 86400),
            ("3600", 3600),
            ("  1h  ", 3600),
            ("1H", 3600),
        ],
    )
    def test_valid_durations(self, raw, expected):
        assert parse_duration(raw) == expected

    @pytest.mark.parametrize("value", ["0", "0s", "-1h"])
    def test_rejects_non_positive_duration(self, value):
        with pytest.raises(ValueError):
            parse_duration(value)


class TestFmt:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0, "00:00:00"), (3661, "01:01:01"), (59, "00:00:59"), (7200, "02:00:00")],
    )
    def test_fmt(self, seconds, expected):
        assert fmt(seconds) == expected


class TestRecoverableServerErrors:
    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("GPU out of memory (OOM)", True),
            ("Server process killed (OOM or segfault)", True),
            ("Modal runtime crashed", False),
        ],
    )
    def test_recoverable_server_errors(self, label, expected):
        assert cli.is_recoverable_server_error(label) is expected

    def test_specific_startup_error_beats_the_generic_runner_terminated(self):
        log = [
            "E llama_model_load: error loading model: unknown model architecture: 'dflash'",
            "ERROR: engine server exited with code 1 during startup.",
            "Runner terminated (SIGTERM), exit code: 143.",
        ]
        label, _line = cli.extract_errors(log)[0]
        assert label == "Server failed to start" and not cli.is_recoverable_server_error(label)
        assert cli.extract_errors(["Runner terminated (SIGTERM), exit code: 143."])[0][0].startswith("Server process killed")


class TestGpuUrlName:
    @pytest.mark.parametrize(
        ("gpu", "expected"),
        [("T4", "t4"), ("A100-80GB", "a100_80gb"), ("Unknown-GPU", "unknown_gpu")],
    )
    def test_gpu_url_name(self, gpu, expected):
        assert gpu_url_name(gpu) == expected


class TestMakeUrl:
    @pytest.mark.parametrize(
        ("actual", "expected"),
        [
            (make_base_url("ws", "T4"), "https://ws--llm-t4.us-east.modal.direct"),
            (make_url("ws", "T4", "sess1"), "https://ws--llm-t4.us-east.modal.direct?s=sess1"),
            (make_url("ws", "T4", "current"), "https://ws--llm-t4.us-east.modal.direct"),
            (make_url("myws", "A100", "s2", suffix="prod"), "https://myws--llm-prod-a100.us-east.modal.direct?s=s2"),
            (make_api_url("ws", "T4", "current"), "https://ws--llm-t4.us-east.modal.direct/v1/chat/completions"),
            (make_api_url("ws", "T4", "blue"), "https://ws--llm-t4.us-east.modal.direct/v1/chat/completions?s=blue"),
            (cli.make_dev_url("ws", "T4", "blue"), "https://ws--llm-blue-t4-dev.us-east.modal.direct"),
            (make_api_url("ws", "T4", "blue", dev=True), "https://ws--llm-blue-t4-dev.us-east.modal.direct/v1/chat/completions"),
            (cli.make_dev_url("ws", "L4", "blue", "prod"), "https://ws--llm-prod-blue-l4-dev.us-east.modal.direct"),
            (
                make_api_url_from_base("https://joaoeudes7--llm-l4-dev.us-east.modal.direct", "current"),
                "https://joaoeudes7--llm-l4-dev.us-east.modal.direct/v1/chat/completions",
            ),
        ],
    )
    def test_url_builders(self, actual, expected):
        assert actual == expected

    def test_dev_process_uses_session_specific_app(self):
        env = cli.build_modal_serve_dev_env("prod", "blue", "L4")
        assert env["MODSERVE_SUFFIX"] == "prod-blue"

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            (
                "flash service endpoint for Hello => https://joaoeudes7--llm-l4-dev.us-east.modal.direct",
                "https://joaoeudes7--llm-l4-dev.us-east.modal.direct",
            ),
            (
                "Created Web Function URL for l4.web => https://joaoeudes7--llm-l4-web-dev.modal.run",
                "https://joaoeudes7--llm-l4-web-dev.modal.run",
            ),
        ],
    )
    def test_extract_modal_dev_base_url(self, line, expected):
        assert extract_modal_dev_base_url(["some log line", line]) == expected

    def test_extract_modal_run_id(self):
        lines = [
            "some log line",
            "✓ Initialized. View run at https://modal.com/apps/joaoeudes7/main/ap-je8Hkzk407Qp0ffDNtYZZq",
        ]
        assert extract_modal_run_id(lines) == "ap-je8Hkzk407Qp0ffDNtYZZq"


class TestRecommendGpu:
    @pytest.mark.parametrize(
        ("params_b", "expected"),
        [(None, "T4"), (0.5, "T4"), (1.0, "T4"), (7.0, "T4"), (70.0, "A100-80GB"), (100.0, "H100")],
    )
    def test_recommend_gpu(self, params_b, expected):
        assert recommend_gpu(params_b) == expected


class TestCheckGpuFit:
    @pytest.mark.parametrize(
        ("params_b", "gpu", "expected_ok", "msg_sub", "sugg_sub"),
        [
            (None, "T4", True, "", ""),
            (1.0, "Unknown", True, "", ""),
            (1.0, "T4", True, "", ""),
            (30.0, "T4", False, "T4", "Suggested"),
        ],
    )
    def test_check_gpu_fit(self, params_b, gpu, expected_ok, msg_sub, sugg_sub):
        ok, msg, suggestion = check_gpu_fit(params_b, gpu)
        assert ok is expected_ok
        assert (msg_sub in msg) if msg_sub else msg == ""
        assert (sugg_sub in suggestion) if sugg_sub else suggestion == ""

    def test_fit_checks_honour_the_requested_cache_type_for_both_params_and_files(self):
        # 10B at 131k on a T4 (16 GB): f16 KV does not fit; turbo2 does. Both estimate paths must agree.
        assert check_gpu_fit(10.0, "T4", ctx_size=131072, cache_type="turbo2")[0]
        assert not check_gpu_fit(10.0, "T4", ctx_size=131072, cache_type="f16")[0]
        assert check_gpu_fit(10.0, "T4", file_size_gb=10.0, ctx_size=131072, cache_type="turbo2")[0]
        assert not check_gpu_fit(10.0, "T4", file_size_gb=10.0, ctx_size=131072, cache_type="f16")[0]

    def test_fit_breakdown_load_handles_zero_usable_vram(self):
        from src.sizing import FitBreakdown

        zero_total = FitBreakdown(weights_gb=0.0, drafter_gb=0.0, kv_gb=0.0, overhead_gb=0.0, cache="q8_0", ctx=4096, vram_gb=0.0)
        nonzero_total = FitBreakdown(weights_gb=1.0, drafter_gb=0.0, kv_gb=0.0, overhead_gb=0.0, cache="q8_0", ctx=4096, vram_gb=0.0)
        assert zero_total.load == 0.0
        assert nonzero_total.load == float("inf")

    def test_resolve_gpu_tier_checks_fit_on_modal_auto_mode(self):
        with pytest.raises(SystemExit):
            cli.resolve_gpu_tier("", None, force=False, file_size_gb=500.0, ctx_size=16384, tiers=None)
        gpu, _ = cli.resolve_gpu_tier("", None, force=True, file_size_gb=500.0, ctx_size=16384, tiers=None)
        assert gpu == "H100"


class TestGpuTiers:
    def test_gpu_tiers_structure_order_and_class_map(self):
        assert len(GPU_TIERS) == 7
        for _name, info in GPU_TIERS.items():
            assert "vram" in info and "cost_per_hour" in info and "rank" in info
        assert [info["rank"] for info in GPU_TIERS.values()] == [0, 1, 2, 3, 4, 5, 6]
        assert len(GPU_CLASS_MAP) == 7 and set(GPU_CLASS_MAP.keys()) == set(GPU_TIERS.keys())


class TestCliHelpers:
    def test_resolve_session_id_uses_default(self):
        assert resolve_session_id("") == DEFAULT_SESSION_ID

    def test_normalize_gpu_tier_upcases(self):
        assert normalize_gpu_tier("l4") == "L4"

    def test_normalize_gpu_tier_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown GPU: BAD-GPU"):
            normalize_gpu_tier("bad-gpu")

    @pytest.mark.parametrize(
        ("raw", "expected_repo", "expected_file"),
        [
            ("org/model:path/to/file.gguf", "org/model", "path/to/file.gguf"),
            (
                "unsloth/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q2_K_XL.gguf",
                "unsloth/GLM-4.7-Flash-GGUF",
                "GLM-4.7-Flash-UD-Q2_K_XL.gguf",
            ),
            ("org/model", "org/model", ""),
        ],
    )
    def test_resolve_model_selection(self, raw, expected_repo, expected_file):
        selection = resolve_model_selection(type("Args", (), {"gguf_model": raw})())
        assert selection.model_name == expected_repo
        assert selection.gguf_model == expected_repo
        assert selection.gguf_filename == expected_file

    def test_repo_without_a_file_gets_the_main_model_not_the_drafter(self, monkeypatch):
        from src.gguf_files import GgufChoice, RepoGgufs

        monkeypatch.setattr(
            "src.gguf_files.list_repo_ggufs",
            lambda repo, token=None: RepoGgufs(models=[GgufChoice("m-packed.gguf", "", 5.2)], drafters=[GgufChoice("m-draft.gguf", "", 0.2)]),
        )
        out = cli._with_default_file(cli.ModelSelection("o/m", "o/m", ""), "")
        assert out.gguf_filename == "m-packed.gguf"
        keep = cli.ModelSelection("o/m", "o/m", "x.gguf")  # an explicit file is never replaced
        assert cli._with_default_file(keep, "") is keep

    def test_build_session_config_preserves_payload_shape(self, turbo_default):
        args = type(
            "Args",
            (),
            {
                "session": "",
                "hf_token": "hf-token",
                "api_key": "api-key",
                "suffix": "prod",
                "ctx_size": 65536,
                "cache_type_k": "turbo4",
                "cache_type_v": "turbo4",
            },
        )()
        selection = type(
            "Selection",
            (),
            {
                "model_name": "org/model",
                "gguf_model": "org/model",
                "gguf_filename": "file.gguf",
            },
        )()

        config = build_session_config(args, selection, timeout_secs=7200, gpu_tier="L4", port=8080)

        assert config.sid == DEFAULT_SESSION_ID
        assert config.to_session_payload() == {
            "model_id": "org/model",
            "hf_token": "hf-token",
            "api_key": "api-key",
            "timeout": 7200,
            "gpu": "L4",
            "suffix": "prod",
            "gguf_model": "org/model",
            "gguf_filename": "file.gguf",
            "port": 8080,
            "ctx_size": 65536,
            "ctk": "turbo4",
            "ctv": "turbo4",
            "batch_size": 8192,
            "ubatch_size": 2048,
            "dflash_model": "",
            "spec_type": "ngram-mod",
            "spec_draft_n_max": 7,
            "ngl": 999,
            "max_containers": 1,
            "sift": True,
            "cancelled": False,
        }

    def test_build_session_config_default_cache_types(self, turbo_default):
        args = type(
            "Args",
            (),
            {
                "session": "",
                "hf_token": "",
                "api_key": "",
                "suffix": "",
                "ctx_size": 220000,
                "cache_type_k": "auto",
                "cache_type_v": "auto",
            },
        )()
        selection = type(
            "Selection",
            (),
            {
                "model_name": "org/model",
                "gguf_model": "org/model",
                "gguf_filename": "",
            },
        )()

        config = build_session_config(args, selection, timeout_secs=3600, gpu_tier="T4", port=8080)
        payload = config.to_session_payload()

        assert payload["ctk"] == "auto" or payload["ctk"] in ("turbo4", "turbo3", "turbo2", "q8_0", "q4_0", "f16")
        assert payload["ctv"] == payload["ctk"]


class TestMainDispatch:
    def test_run_command_dispatches_with_defaults(self, monkeypatch):
        called = {}

        def fake_run(args):
            called["args"] = args

        monkeypatch.setattr(cli, "cmd_run", fake_run)
        monkeypatch.setattr("sys.argv", ["modserve", "run", "--gguf-model", "org/model"])

        cli.main()

        args = called["args"]
        assert args.command == "run"
        assert args.gguf_model == "org/model"
        assert args.timeout == "4h"
        assert args.yes is False
        assert args.cache_type_k == "auto"
        assert args.cache_type_v == "auto"
        assert args.sift is True

    def test_run_command_accepts_all_args(self, monkeypatch):
        called = {}

        def fake_run(args):
            called["args"] = args

        monkeypatch.setattr(cli, "cmd_run", fake_run)
        monkeypatch.setattr(
            "sys.argv",
            [
                "modserve",
                "run",
                "--gguf-model",
                "org/model:file.gguf",
                "--keep-alive",
                "--yes",
                "--cache-type-k",
                "turbo3",
                "--cache-type-v",
                "turbo2",
                "--ctx-size",
                "32768",
                "--gpu",
                "A100",
            ],
        )

        cli.main()

        args = called["args"]
        assert args.gguf_model == "org/model:file.gguf"
        assert args.keep_alive is True
        assert args.yes is True
        assert args.cache_type_k == "turbo3"
        assert args.cache_type_v == "turbo2"
        assert args.ctx_size == 32768
        assert args.gpu == "A100"

    def test_cancel_command_dispatches_with_explicit_session(self, monkeypatch):
        called = {}

        def fake_cancel(args):
            called["args"] = args

        monkeypatch.setattr(cli, "cmd_cancel", fake_cancel)
        monkeypatch.setattr("sys.argv", ["modserve", "cancel", "--session", "blue"])

        cli.main()

        args = called["args"]
        assert args.command == "cancel"
        assert args.session == "blue"

    def test_requires_subcommand(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["modserve"])

        with pytest.raises(SystemExit) as exc_info:
            cli.main()

        assert exc_info.value.code == 2

    @pytest.mark.parametrize("subcommand,handler", [("run", "cmd_run"), ("deploy", "cmd_deploy")])
    def test_no_sift_flag(self, monkeypatch, subcommand, handler):
        called = {}

        def fake_handler(args):
            called["args"] = args

        monkeypatch.setattr(cli, handler, fake_handler)
        monkeypatch.setattr("sys.argv", ["modserve", subcommand, "--gguf-model", "org/model", "--no-sift"])

        cli.main()

        assert called["args"].sift is False


def test_cmd_up_reuse_keeps_explicit_modserve_base_url(monkeypatch, tmp_path, capsys):
    import argparse

    monkeypatch.setenv("MODSERVE_BASE_URL", "https://explicit.example/v1")
    monkeypatch.delenv("MODSERVE_CTX_SIZE", raising=False)
    monkeypatch.setattr(
        cli,
        "_find_reusable_session",
        lambda **kw: (_ for _ in ()).throw(AssertionError("must not override explicit MODSERVE_BASE_URL")),
    )
    monkeypatch.setattr(
        cli,
        "cmd_run",
        lambda args: (_ for _ in ()).throw(AssertionError("must not start a new session")),
    )
    args = argparse.Namespace(
        project_dir=str(tmp_path), provider="modal", model="org/m", gpu="T4",
        timeout="1h", agent="none", session="s1", reuse=True, yes=True,
    )
    cli.cmd_up(args)
    assert "https://explicit.example/v1" in capsys.readouterr().out


def test_env_ctx_size_accepts_k_suffix_and_exits_friendly(monkeypatch):
    monkeypatch.setenv("MODSERVE_CTX_SIZE", "32k")
    assert cli._env_ctx_size() == 32000

    monkeypatch.setenv("MODSERVE_CTX_SIZE", "65536")
    assert cli._env_ctx_size() == 65536

    for bad in ("garbage", "0", "-8k"):
        monkeypatch.setenv("MODSERVE_CTX_SIZE", bad)
        with pytest.raises(SystemExit) as exc:
            cli._env_ctx_size()
        assert "MODSERVE_CTX_SIZE" in str(exc.value)


def test_context_arg_rejects_non_finite_numbers():
    from src.tui.state import parse_context_arg

    for bad in ("inf", "infk", "nan", "1e400", "-inf"):
        assert parse_context_arg(bad) is None


def test_up_uses_keep_alive_false_and_reads_local_session_for_external_provider(monkeypatch, tmp_path, capsys):
    import argparse

    from src import local_sessions as ls

    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    monkeypatch.delenv("MODSERVE_BASE_URL", raising=False)
    monkeypatch.delenv("MODSERVE_API_KEY", raising=False)
    seen: dict[str, object] = {}

    def fake_run(run_args):
        seen["keep_alive"] = run_args.keep_alive
        ls.save_local_session(run_args.session, {
            "provider": "kaggle", "model_id": "org/m", "gpu": "T4",
            "timeout": 3600, "ctx_size": 8192, "api_key": "k", "url": "https://abc.trycloudflare.com",
        })

    monkeypatch.setattr(cli, "cmd_run", fake_run)
    args = argparse.Namespace(
        project_dir=str(tmp_path), provider="kaggle", model="org/m", gpu="T4",
        timeout="1h", agent="none", session="k1", reuse=False, yes=True,
        keep=False, stop=False, no_wrap=False,
    )
    cli.cmd_up(args)
    assert seen["keep_alive"] is False
    assert "https://abc.trycloudflare.com" in capsys.readouterr().out


def test_cmd_up_respects_modserve_provider_and_sets_new_run_args(monkeypatch, tmp_path):
    import argparse

    monkeypatch.setenv("MODSERVE_PROVIDER", "kaggle")
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local.json"))
    monkeypatch.delenv("MODSERVE_BASE_URL", raising=False)
    monkeypatch.delenv("MODSERVE_API_KEY", raising=False)
    captured: dict[str, object] = {}

    monkeypatch.setattr(cli, "cmd_run", lambda run_args: captured.__setitem__("args", run_args))
    monkeypatch.setattr(cli, "get_running_session", lambda sid: None)
    args = argparse.Namespace(
        project_dir=str(tmp_path), provider="", model="org/m", gpu="T4",
        timeout="1h", agent="none", session="s1", reuse=False, yes=True,
        keep=False, stop=False, no_wrap=False,
    )
    cli.cmd_up(args)
    run_args = captured["args"]
    assert run_args.provider == "kaggle"
    assert run_args.kv_profile == "auto"
    assert run_args.capacity_wait == "3m"
    assert run_args.fallback_gpu == ""


def test_cli_help_and_machine_docs_cover_marketplace_providers(monkeypatch, capsys):
    import pathlib
    import sys

    import pytest

    import src.cli as cli

    monkeypatch.setattr(sys, "argv", ["modserve", "--help"])
    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == 0
    out = capsys.readouterr().out
    assert "RunPod" in out and "Vast.ai" in out
    monkeypatch.setattr(sys, "argv", ["modserve", "run", "--help"])
    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == 0
    run_help = capsys.readouterr().out
    assert "RTX 4090" in run_help
    assert "Colab/Vast.ai/RunPod" in run_help  # --capacity-wait claim stays accurate after RunPod support

    root = pathlib.Path(cli.__file__).resolve().parent.parent
    machines = (root / "docs" / "MACHINES.md").read_text(encoding="utf-8")
    catalog = next(line for line in machines.splitlines() if "MACHINE_SPECS:" in line)
    for name in ("RTX 4060 Ti", "RTX 3090", "RTX 4090", "RTX 5090", "A30", "RTX A6000", "A40", "L40S"):
        assert name in catalog
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "(`run` only, Colab/Vast.ai/RunPod)" in readme
