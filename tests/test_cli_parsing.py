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
    def test_seconds(self):
        assert parse_duration("30s") == 30

    def test_minutes(self):
        assert parse_duration("5m") == 300

    def test_hours(self):
        assert parse_duration("2h") == 7200

    def test_days(self):
        assert parse_duration("1d") == 86400

    def test_plain_int(self):
        assert parse_duration("3600") == 3600

    def test_strip(self):
        assert parse_duration("  1h  ") == 3600

    def test_case_insensitive(self):
        assert parse_duration("1H") == 3600

    @pytest.mark.parametrize("value", ["0", "0s", "-1h"])
    def test_rejects_non_positive_duration(self, value):
        with pytest.raises(ValueError):
            parse_duration(value)


class TestFmt:
    def test_zero(self):
        assert fmt(0) == "00:00:00"

    def test_hms(self):
        assert fmt(3661) == "01:01:01"

    def test_seconds_only(self):
        assert fmt(59) == "00:00:59"

    def test_hours_only(self):
        assert fmt(7200) == "02:00:00"


class TestRecoverableServerErrors:
    def test_oom_waits_for_replacement_container(self):
        assert cli.is_recoverable_server_error("GPU out of memory (OOM)") is True

    def test_runner_kill_waits_for_replacement_container(self):
        assert cli.is_recoverable_server_error("Server process killed (OOM or segfault)") is True

    def test_other_runtime_error_remains_fatal(self):
        assert cli.is_recoverable_server_error("Modal runtime crashed") is False


class TestGpuUrlName:
    def test_known_gpu(self):
        assert gpu_url_name("T4") == "t4"

    def test_known_gpu_with_hyphen(self):
        assert gpu_url_name("A100-80GB") == "a100_80gb"

    def test_unknown_gpu(self):
        assert gpu_url_name("Unknown-GPU") == "unknown_gpu"


class TestMakeUrl:
    def test_base_url(self):
        assert make_base_url("ws", "T4") == "https://ws--llm-t4.us-east.modal.direct"

    def test_default(self):
        assert make_url("ws", "T4", "sess1") == "https://ws--llm-t4.us-east.modal.direct?s=sess1"

    def test_default_session_omits_query(self):
        assert make_url("ws", "T4", "current") == "https://ws--llm-t4.us-east.modal.direct"

    def test_suffix(self):
        assert make_url("myws", "A100", "s2", suffix="prod") == "https://myws--llm-prod-a100.us-east.modal.direct?s=s2"

    def test_api_url_default_session(self):
        assert make_api_url("ws", "T4", "current") == "https://ws--llm-t4.us-east.modal.direct/v1/chat/completions"

    def test_api_url_named_session(self):
        assert make_api_url("ws", "T4", "blue") == "https://ws--llm-t4.us-east.modal.direct/v1/chat/completions?s=blue"

    def test_dev_url_omits_session_query(self):
        assert cli.make_dev_url("ws", "T4", "blue") == "https://ws--llm-blue-t4-dev.us-east.modal.direct"

    def test_dev_api_url(self):
        assert make_api_url("ws", "T4", "blue", dev=True) == "https://ws--llm-blue-t4-dev.us-east.modal.direct/v1/chat/completions"

    def test_dev_url_combines_suffix_and_session(self):
        assert cli.make_dev_url("ws", "L4", "blue", "prod") == "https://ws--llm-prod-blue-l4-dev.us-east.modal.direct"

    def test_dev_process_uses_session_specific_app(self):
        env = cli.build_modal_serve_dev_env("prod", "blue", "L4")
        assert env["MODSERVE_SUFFIX"] == "prod-blue"

    def test_extract_modal_dev_base_url(self):
        lines = [
            "some log line",
            "flash service endpoint for Hello => https://joaoeudes7--llm-l4-dev.us-east.modal.direct",
        ]
        assert extract_modal_dev_base_url(lines) == "https://joaoeudes7--llm-l4-dev.us-east.modal.direct"

    def test_extract_modal_dev_base_url_modal_run(self):
        lines = [
            "some log line",
            "Created Web Function URL for l4.web => https://joaoeudes7--llm-l4-web-dev.modal.run",
        ]
        assert extract_modal_dev_base_url(lines) == "https://joaoeudes7--llm-l4-web-dev.modal.run"

    def test_make_api_url_from_real_base(self):
        assert make_api_url_from_base("https://joaoeudes7--llm-l4-dev.us-east.modal.direct", "current") == "https://joaoeudes7--llm-l4-dev.us-east.modal.direct/v1/chat/completions"

    def test_extract_modal_run_id(self):
        lines = [
            "some log line",
            "✓ Initialized. View run at https://modal.com/apps/joaoeudes7/main/ap-je8Hkzk407Qp0ffDNtYZZq",
        ]
        assert extract_modal_run_id(lines) == "ap-je8Hkzk407Qp0ffDNtYZZq"


class TestRecommendGpu:
    def test_none_params(self):
        assert recommend_gpu(None) == "T4"

    def test_tiny_model(self):
        assert recommend_gpu(0.5) == "T4"

    def test_small_model(self):
        assert recommend_gpu(1.0) == "T4"

    def test_medium_model(self):
        assert recommend_gpu(7.0) == "T4"

    def test_large_model(self):
        assert recommend_gpu(70.0) == "A100-80GB"

    def test_huge_model(self):
        assert recommend_gpu(100.0) == "H100"


class TestCheckGpuFit:
    def test_none_params(self):
        ok, msg, suggestion = check_gpu_fit(None, "T4")
        assert ok is True
        assert msg == ""
        assert suggestion == ""

    def test_unknown_gpu(self):
        ok, msg, suggestion = check_gpu_fit(1.0, "Unknown")
        assert ok is True
        assert msg == ""
        assert suggestion == ""

    def test_fits(self):
        ok, msg, suggestion = check_gpu_fit(1.0, "T4")
        assert ok is True
        assert msg == ""
        assert suggestion == ""

    def test_does_not_fit(self):
        ok, msg, suggestion = check_gpu_fit(30.0, "T4")
        assert ok is False
        assert "T4" in msg
        assert "Suggested" in suggestion


class TestGpuTiers:
    def test_gpu_tiers_structure(self):
        assert len(GPU_TIERS) == 7
        for _name, info in GPU_TIERS.items():
            assert "vram" in info
            assert "cost_per_hour" in info
            assert "rank" in info

    def test_gpu_tiers_ordered(self):
        ranks = [info["rank"] for info in GPU_TIERS.values()]
        assert ranks == [0, 1, 2, 3, 4, 5, 6]

    def test_gpu_class_map(self):
        assert len(GPU_CLASS_MAP) == 7
        assert set(GPU_CLASS_MAP.keys()) == set(GPU_TIERS.keys())


class TestCliHelpers:
    def test_resolve_session_id_uses_default(self):
        assert resolve_session_id("") == DEFAULT_SESSION_ID

    def test_normalize_gpu_tier_upcases(self):
        assert normalize_gpu_tier("l4") == "L4"

    def test_normalize_gpu_tier_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown GPU: BAD-GPU"):
            normalize_gpu_tier("bad-gpu")

    def test_resolve_model_selection_with_filename(self):
        args = type("Args", (), {"gguf_model": "org/model:path/to/file.gguf"})()

        selection = resolve_model_selection(args)

        assert selection.model_name == "org/model"
        assert selection.gguf_model == "org/model"
        assert selection.gguf_filename == "path/to/file.gguf"

    def test_resolve_model_selection_with_slash_filename(self):
        args = type("Args", (), {"gguf_model": "unsloth/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q2_K_XL.gguf"})()

        selection = resolve_model_selection(args)

        assert selection.model_name == "unsloth/GLM-4.7-Flash-GGUF"
        assert selection.gguf_model == "unsloth/GLM-4.7-Flash-GGUF"
        assert selection.gguf_filename == "GLM-4.7-Flash-UD-Q2_K_XL.gguf"

    def test_resolve_model_selection_without_filename(self):
        args = type("Args", (), {"gguf_model": "org/model"})()

        selection = resolve_model_selection(args)

        assert selection.model_name == "org/model"
        assert selection.gguf_model == "org/model"
        assert selection.gguf_filename == ""

    def test_build_session_config_preserves_payload_shape(self):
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

    def test_build_session_config_default_cache_types(self):
        args = type(
            "Args",
            (),
            {
                "session": "",
                "hf_token": "",
                "api_key": "",
                "suffix": "",
                "ctx_size": 220000,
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
                "gguf_filename": "",
            },
        )()

        config = build_session_config(args, selection, timeout_secs=3600, gpu_tier="T4", port=8080)
        payload = config.to_session_payload()

        assert payload["ctk"] == "turbo4"
        assert payload["ctv"] == "turbo4"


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
        assert args.cache_type_k == "turbo4"
        assert args.cache_type_v == "turbo4"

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

    def test_run_command_sift_enabled_by_default(self, monkeypatch):
        called = {}

        def fake_run(args):
            called["args"] = args

        monkeypatch.setattr(cli, "cmd_run", fake_run)
        monkeypatch.setattr("sys.argv", ["modserve", "run", "--gguf-model", "org/model"])

        cli.main()

        assert called["args"].sift is True

    def test_run_command_no_headroom_flag(self, monkeypatch):
        called = {}

        def fake_run(args):
            called["args"] = args

        monkeypatch.setattr(cli, "cmd_run", fake_run)
        monkeypatch.setattr("sys.argv", ["modserve", "run", "--gguf-model", "org/model", "--no-sift"])

        cli.main()

        assert called["args"].sift is False

    def test_deploy_command_no_headroom_flag(self, monkeypatch):
        called = {}

        def fake_deploy(args):
            called["args"] = args

        monkeypatch.setattr(cli, "cmd_deploy", fake_deploy)
        monkeypatch.setattr("sys.argv", ["modserve", "deploy", "--gguf-model", "org/model", "--no-sift"])

        cli.main()

        assert called["args"].sift is False
