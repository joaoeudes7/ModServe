import sys

import pytest

import src.cli as cli
from src.cli import SessionConfig, check_modal, ensure_auth, estimate_model_params, request_session_stop


class TestCheckModal:
    @pytest.mark.parametrize("exists", [True, False])
    def test_check_modal(self, mock_shutil_which, exists):
        mock_shutil_which(cmd_exists=exists)
        assert check_modal() is exists


class TestEnsureAuth:
    @pytest.mark.parametrize(
        ("cmd_exists", "token_json", "token_toml", "env_token", "expected"),
        [
            (True, True, False, False, True),
            (True, False, True, False, True),
            (True, False, False, True, True),
            (True, False, False, False, False),
            (False, False, False, False, False),
        ],
    )
    def test_ensure_auth(self, mock_shutil_which, mock_token_file, cmd_exists, token_json, token_toml, env_token, expected):
        mock_shutil_which(cmd_exists=cmd_exists)
        if cmd_exists:
            mock_token_file(token_json=token_json, token_toml=token_toml, env_token=env_token)
        assert ensure_auth() is expected


class TestEstimateModelParams:
    @pytest.mark.parametrize(
        ("overrides", "expected_type", "expect_ok"),
        [
            (None, "llama", True),
            ({"model_type": "qwen2_moe"}, "qwen2_moe", True),
            ({"hidden_size": 0}, None, False),
        ],
    )
    def test_estimate_variants(self, mock_hf_download, overrides, expected_type, expect_ok):
        mock_hf_download(overrides=overrides)
        result = estimate_model_params("test/model")
        if expect_ok:
            assert isinstance(result["params_b"], float) and result["params_b"] > 0
            assert result["model_type"] == expected_type
            assert result.get("error") is None
        else:
            assert result["params_b"] is None
            assert "error" in result

    def test_estimate_reports_the_file_size_before_the_slow_header_read(self, monkeypatch, tmp_path):
        import json

        import huggingface_hub

        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100, "num_attention_heads": 4}))
        events: list[object] = []
        monkeypatch.setattr("src.gguf_files.gguf_total_size", lambda *a, **k: 2_000_000_000)

        def slow_dims(*a, **k):
            events.append("dims-start")
            return None

        monkeypatch.setattr("src.gguf_meta.fetch_gguf_dims", slow_dims)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(cfg))
        out = estimate_model_params("o/r", "", "m.gguf", progress=lambda partial: events.append(dict(partial)))
        first_size = next(i for i, e in enumerate(events) if isinstance(e, dict) and "file_size_gb" in e)
        assert first_size < events.index("dims-start")  # a timeout no longer loses the size to the header read
        assert out["file_size_gb"] == 2.0 and out["params_b"] is not None

    def test_estimate_model_params_catches_hf_entry_not_found_without_crashing_thread(self, monkeypatch):
        from huggingface_hub.errors import EntryNotFoundError

        monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **kw: (_ for _ in ()).throw(EntryNotFoundError("no config.json")))
        monkeypatch.setattr("src.gguf_files.gguf_total_size", lambda *a, **kw: 5_200_000_000)
        monkeypatch.setattr("src.gguf_meta.fetch_gguf_dims", lambda *a, **kw: None)

        res = estimate_model_params("shurenberg23/Neutrino-2-GGUF", gguf_filename="neutrino-2-packed.gguf")
        assert res["file_size_gb"] == 5.2
        assert "no config.json" in res["error"]


class TestWorkspaceHelpers:
    def test_get_workspace_from_modal_profile(self, stub_modal_module):
        stub_modal_module.config._profile.active_workspace = "team-space"
        assert cli.get_workspace() == "team-space"

    def test_get_workspace_falls_back_when_modal_fails(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "modal", object())
        assert cli.get_workspace() == "ws"

    @pytest.mark.parametrize(
        ("hf_token", "hub_token", "expected"),
        [
            ("hf-token", "hub-token", "hf-token"),
            (None, "hub-token", "hub-token"),
            (None, None, "cfg-token"),
        ],
    )
    def test_get_default_hf_token_precedence(self, monkeypatch, tmp_path, hf_token, hub_token, expected):
        cfg = tmp_path / "config.json"
        cfg.write_text('{"hf_token": "cfg-token"}')
        monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(cfg))
        if hf_token is None:
            monkeypatch.delenv("HF_TOKEN", raising=False)
        else:
            monkeypatch.setenv("HF_TOKEN", hf_token)
        if hub_token is None:
            monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        else:
            monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", hub_token)
        assert cli.get_default_hf_token() == expected


class TestSmallCliFlows:
    @pytest.mark.parametrize(
        ("sessions", "sid", "expected_text"),
        [
            ({"blue": {"model_id": "org/model"}}, "blue", "cancelled"),
            ({}, "missing", "not found"),
        ],
    )
    def test_cmd_cancel(self, monkeypatch, capsys, sessions, sid, expected_text):
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)
        cli.cmd_cancel(type("Args", (), {"session": sid, "provider": "modal"})())
        if sid in sessions:
            assert sessions[sid]["cancelled"] is True
        assert expected_text in capsys.readouterr().out

    def test_cmd_open_uses_session_metadata_and_handles_missing(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        monkeypatch.setattr(cli, "get_sessions", lambda: {"blue": {"gpu": "L4", "suffix": "prod"}})
        monkeypatch.setattr(cli, "get_workspace", lambda: "team-space")
        opened = {}
        fake_webbrowser = type("FakeWebbrowser", (), {"open": lambda self, url: opened.setdefault("url", url)})()
        monkeypatch.setitem(sys.modules, "webbrowser", fake_webbrowser)

        cli.cmd_open(type("Args", (), {"session": "blue", "provider": "modal"})())
        assert opened["url"] == "https://team-space--llm-prod-l4.us-east.modal.direct?s=blue"
        assert "Opened:" in capsys.readouterr().out

        opened.clear()
        monkeypatch.setattr(cli, "get_sessions", lambda: {})
        cli.cmd_open(type("Args", (), {"session": "missing", "provider": "modal"})())
        assert opened == {}
        assert "not found" in capsys.readouterr().out

    def test_extend_session_safe_and_adds_to_current_deadline(self, monkeypatch):
        import time

        deadline = time.time() + 3 * 3600
        sessions = {"a": {"expires_at": deadline}, "blue": {"model_id": "org/model", "timeout": 3600}}
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)

        assert cli.extend_session("a", 1800) is True
        assert sessions["a"]["extended_until"] == pytest.approx(deadline + 1800)
        assert cli.extend_session("missing", 1800) is False
        assert cli.extend_session_safe("blue", 1800) is True
        assert sessions["blue"]["extended_until"] > 0

        monkeypatch.setattr(cli, "get_sessions", lambda: (_ for _ in ()).throw(RuntimeError("modal unreachable")))
        assert cli.extend_session_safe("blue", 1800) is False

    def test_cancel_modal_session_stops_deployed_app_and_keeps_state_on_failure(self, monkeypatch):
        import subprocess as sp

        sessions = {"a": {"deployed_app": "llm-a"}, "s1": {"deployed_app": "llm-s1", "cancelled": False}}
        ran: list[list[str]] = []
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)
        monkeypatch.setattr("src.providers.ProviderInfo.find_cli", lambda self: "/custom/modal" if self.name == "modal" else None)

        monkeypatch.setattr(sp, "run", lambda cmd, **kw: ran.append(list(cmd)) or sp.CompletedProcess(cmd, 0))
        cli.cancel_modal_session("a")
        assert ran == [["/custom/modal", "app", "stop", "llm-a", "--yes"]]
        cli.delete_session_unless_cancelled("a")
        assert "a" in sessions

        ran.clear()
        monkeypatch.setattr(sp, "run", lambda cmd, **kw: ran.append(list(cmd)) or sp.CompletedProcess(cmd, 1, "", "boom"))
        with pytest.raises(SystemExit):
            cli.cancel_modal_session("s1")
        assert ran == [["/custom/modal", "app", "stop", "llm-s1", "--yes"]]
        assert sessions["s1"]["cancelled"] is False

    @pytest.mark.parametrize(
        ("remaining", "elapsed", "expected"),
        [
            (240, 3360, "[bold yellow]00:04:00[/]"),
            (600, 3000, "[bold]00:10:00[/]"),
        ],
    )
    def test_dashboard_remaining_formatting(self, remaining, elapsed, expected):
        state = cli.DashboardState(start=0.0, hourly_cost=0.5, last_render=0.0)
        panel = cli.build_dashboard_table(
            "http://u", "org/model", "T4", remaining=remaining, elapsed=elapsed, state=state, ignore_sleep=False
        )
        labels = panel.renderable.columns[0]._cells
        values = panel.renderable.columns[1]._cells
        assert values[labels.index("Remaining")] == expected

    def test_print_keep_alive_details_quotes_shell_metacharacters(self, capsys):
        cfg = SessionConfig(
            sid="s1", model_id="org/m'$(id)", hf_token="", api_key="k'$(echo x)",
            timeout_secs=3600, gpu_tier="T4", suffix="", gguf_model="org/m", gguf_filename="",
        )
        cli.print_keep_alive_details(cfg, "https://example.modal.direct", {"cost_per_hour": 0.5}, "1h")
        out = capsys.readouterr().out
        assert "Authorization: Bearer" in out
        assert "-d '" in out
        assert cli.build_curl_command("https://example.modal.direct/v1/chat/completions", cfg.model_id, cfg.api_key) in out

    @pytest.mark.parametrize("recoverable", [False, True])
    def test_headless_dashboard_echoes_and_handles_sigterm_or_recovery(self, monkeypatch, capsys, recoverable):
        import io
        import signal
        import time

        url = "https://ws--llm-a-t4-dev.us-east.modal.direct"
        stopped = []
        monkeypatch.setattr(cli, "request_session_stop", stopped.append)
        monkeypatch.setattr(cli, "keyboard_extend_listener", lambda *a: pytest.fail("must not read the tty when piped"))
        monkeypatch.setattr(cli, "sync_remote_remaining_seconds", lambda *a: None)
        monkeypatch.setattr(cli, "get_sessions", dict)
        monkeypatch.setattr(cli, "_send_warmup_request", lambda *a: None)
        monkeypatch.setattr(cli, "RENDER_INTERVAL", 0.01)
        if recoverable:
            monkeypatch.setattr(cli, "LOG_PARSE_INTERVAL", 0.0)
            monkeypatch.setattr("sys.stdout.isatty", lambda: False, raising=False)
            monkeypatch.setattr("rich.live.Live", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Live used in headless")))
        handlers = {}
        monkeypatch.setattr(cli.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))

        text = f"endpoint => {url}\n" + ("CUDA error: out of memory\n" if recoverable else "")

        class Proc:
            stdout = io.StringIO(text)
            signals: list[int] = []

            def poll(self):
                return None

            def send_signal(self, sig):
                if recoverable:
                    raise ProcessLookupError("already gone")
                self.signals.append(sig)

            def wait(self, timeout=None):
                return 0

        proc = Proc()
        real_sleep, ticks = time.sleep, []

        def sleep(seconds):
            real_sleep(seconds)
            ticks.append(1)
            if len(ticks) == 3:
                handlers[signal.SIGTERM](signal.SIGTERM, None)

        monkeypatch.setattr(cli.time, "sleep", sleep)
        with pytest.raises(SystemExit):
            cli.live_dashboard("a", 3600, proc, "", "", "org/m", "T4", ignore_sleep=True)
        out = capsys.readouterr().out
        assert url in out
        if recoverable:
            assert out.count("Waiting for replacement container") == 1
            assert f"URL:  {url}" in out
        else:
            assert stopped == ["a"] and proc.signals == [signal.SIGINT]

    def test_estimate_invalid_json(self, monkeypatch, tmp_path):
        import huggingface_hub
        invalid_path = tmp_path / "config.json"
        invalid_path.write_text("not valid json")
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(invalid_path))
        result = estimate_model_params("test/model")
        assert result["params_b"] is None
        assert "error" in result

    def test_estimate_uses_huggingface_cache(self, monkeypatch, tmp_path):
        import huggingface_hub

        config_path = tmp_path / "config.json"
        config_path.write_text('{"hidden_size": 8, "num_hidden_layers": 2, "vocab_size": 16, "num_attention_heads": 2}')
        captured = {}

        def fake_download(*args, **kwargs):
            captured.update(kwargs)
            return str(config_path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

        estimate_model_params("test/model")

        assert "force_download" not in captured

    def test_request_session_stop_marks_session_cancelled(self, monkeypatch):
        sessions = {"blue": {"model_id": "org/model"}}
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)

        request_session_stop("blue")

        assert sessions["blue"]["cancelled"] is True

    def test_request_session_stop_ignores_missing_session(self, monkeypatch):
        sessions = {}
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)

        request_session_stop("missing")

        assert sessions == {}

    def test_start_modal_serve_targets_selected_web_function(self, monkeypatch):
        captured = {}

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return object()

        monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(
            cli,
            "build_modal_serve_dev_env",
            lambda suffix, sid, gpu_tier: {
                "MODSERVE_SUFFIX": suffix,
                "MODSERVE_SESSION": sid,
                "MODSERVE_TARGET_CLASS": gpu_tier.lower(),
            } if suffix else {
                "MODSERVE_SESSION": sid,
                "MODSERVE_TARGET_CLASS": gpu_tier.lower(),
            },
        )
        monkeypatch.setattr(
            cli,
            "build_modal_runtime_env",
            lambda config: {
                "MODSERVE_MODEL_ID": config.model_id,
                "MODSERVE_HF_TOKEN": config.hf_token,
                "MODSERVE_API_KEY": config.api_key,
                "MODSERVE_TIMEOUT": str(config.timeout_secs),
                "MODSERVE_GGUF_FILENAME": config.gguf_filename,
                "MODSERVE_CTX_SIZE": str(config.ctx_size),
                "MODSERVE_CTK": config.ctk,
                "MODSERVE_CTV": config.ctv,
            },
        )

        config = SessionConfig(
            sid="blue",
            model_id="org/model",
            hf_token="",
            api_key="",
            timeout_secs=3600,
            gpu_tier="T4",
            suffix="prod",
            gguf_model="org/model",
            gguf_filename="file.gguf",
        )

        cli.start_modal_serve_process(config)

        assert captured["cmd"] == [
            "modal",
            "serve",
            f"{cli.MODAL_ROOT}",
        ]
        captured["kwargs"]["env"].pop("COLUMNS", None)  # only set when stdout is not a terminal
        assert captured["kwargs"]["env"] == {
            "MODSERVE_SUFFIX": "prod",
            "MODSERVE_SESSION": "blue",
            "MODSERVE_TARGET_CLASS": "t4",
            "MODSERVE_MODEL_ID": "org/model",
            "MODSERVE_HF_TOKEN": "",
            "MODSERVE_API_KEY": "",
            "MODSERVE_TIMEOUT": "3600",
            "MODSERVE_GGUF_FILENAME": "file.gguf",
            "MODSERVE_CTX_SIZE": str(cli.DEFAULT_CTX_SIZE),
            "MODSERVE_CTK": "q8_0",
            "MODSERVE_CTV": "q8_0",
        }

    def test_build_modal_deploy_env_without_session_uses_basic_env(self, monkeypatch):
        monkeypatch.setattr(cli, "get_session_record", lambda sid: {})

        env = cli.build_modal_deploy_env("prod")

        assert env["MODSERVE_SUFFIX"] == "prod"
        assert "MODSERVE_TARGET_CLASS" not in env
        assert "MODSERVE_MODEL_ID" not in env

    def test_build_modal_deploy_env_with_session_uses_resolved_runtime(self, monkeypatch):
        monkeypatch.setattr(
            cli,
            "get_session_record",
            lambda sid: {
                "model_id": "org/model",
                "hf_token": "hf-token",
                "api_key": "api-key",
                "timeout": 1800,
                "gpu": "L4",
                "suffix": "old",
                "gguf_model": "org/model",
                "gguf_filename": "weights.gguf",
            },
        )

        env = cli.build_modal_deploy_env("prod")

        assert env["MODSERVE_SUFFIX"] == "prod"
        assert env["MODSERVE_SESSION"] == "current"
        assert env["MODSERVE_TARGET_CLASS"] == "l4"
        assert env["MODSERVE_MODEL_ID"] == "org/model"
        assert env["MODSERVE_HF_TOKEN"] == "hf-token"
        assert env["MODSERVE_API_KEY"] == "api-key"
        assert env["MODSERVE_TIMEOUT"] == "1800"
        assert env["MODSERVE_GGUF_FILENAME"] == "weights.gguf"

    def test_dflash_image_selection_and_prepare_modal_run(self, monkeypatch):
        import argparse
        import os

        from src.providers import TURBO_CUDA_IMAGE, UPSTREAM_CUDA_IMAGE

        monkeypatch.setenv("MODSERVE_IMAGE", "")
        monkeypatch.delenv("MODSERVE_IMAGE", raising=False)
        cli._ensure_dflash_image(argparse.Namespace(dflash_model="o/m:d.gguf", image=""))
        assert os.environ["MODSERVE_IMAGE"] == UPSTREAM_CUDA_IMAGE
        monkeypatch.setenv("MODSERVE_IMAGE", "my/own:image")
        cli._ensure_dflash_image(argparse.Namespace(dflash_model="o/m:d.gguf", image=""))
        assert os.environ["MODSERVE_IMAGE"] == "my/own:image"  # explicit choice respected
        monkeypatch.delenv("MODSERVE_IMAGE", raising=False)
        cli._ensure_dflash_image(argparse.Namespace(dflash_model="", image=""))
        assert "MODSERVE_IMAGE" not in os.environ

        # DFlash switches to upstream even when config has the turbo image.
        monkeypatch.setattr("src.providers.load_config", lambda: {"docker_image": TURBO_CUDA_IMAGE})
        monkeypatch.setattr(cli, "_with_default_file", lambda sel, tok: sel)
        monkeypatch.setattr(cli, "_ensure_arch_compatible", lambda image, *a, **kw: image)
        monkeypatch.setattr(cli, "print_model_estimate", lambda *a, **kw: {"params_b": 4.0, "file_size_gb": 3.0})
        monkeypatch.setattr(cli, "resolve_gpu_tier", lambda *a, **kw: ("T4", "q8_0"))
        args = argparse.Namespace(
            gguf_model="org/model:m.gguf", image="", gpu="T4", cpu=False, timeout="1h",
            hf_token="", dflash_model="org/model:draft.gguf", ctx_size=8192, force=False,
            cache_type_k="auto", cache_type_v="auto", kv_profile="auto",
        )
        cli._prepare_modal_run(args)
        assert os.environ.get("MODSERVE_IMAGE") == UPSTREAM_CUDA_IMAGE

    def test_prepare_modal_run_preserves_cache_type_v_and_runs_preflight_first(self, monkeypatch):
        import argparse

        for name in ("MODSERVE_PIN_IMAGE", "MODSERVE_PROVIDER", "MODAL_CONFIG_PATH", "MODSERVE_CONFIG_PATH", "MODSERVE_CONFIG_DIR"):
            assert name in cli._ALLOWED_ENV_VARS

        order: list[str] = []
        monkeypatch.setenv("MODSERVE_IMAGE", "")
        monkeypatch.delenv("MODSERVE_IMAGE", raising=False)
        monkeypatch.setattr(cli, "_with_default_file", lambda sel, tok: sel)
        monkeypatch.setattr(cli, "_apply_docker_image", lambda *a, **kw: None)
        monkeypatch.setattr(cli, "_ensure_dflash_image", lambda *a, **kw: None)
        monkeypatch.setattr(cli, "_preflight", lambda *a, **kw: order.append("preflight"))
        monkeypatch.setattr(cli, "print_model_estimate", lambda *a, **kw: order.append("estimate") or {"params_b": 4.0, "file_size_gb": 3.0})
        monkeypatch.setattr(cli, "resolve_gpu_tier", lambda *a, **kw: ("T4", "q8_0"))
        args = argparse.Namespace(
            gguf_model="org/m:m.gguf", image="", gpu="T4", cpu=False, timeout="1h",
            hf_token="", dflash_model="", ctx_size=8192, force=False,
            cache_type_k="q8_0", cache_type_v="q4_0", kv_profile="auto",
        )
        cli._prepare_modal_run(args)
        assert order == ["preflight", "estimate"]
        assert args.cache_type_k == "q8_0" and args.cache_type_v == "q4_0"

    def test_notebook_dflash_run_never_builds_the_turboquant_fork(self, monkeypatch):
        import argparse

        from src.providers import PROVIDERS

        for var in ("MODSERVE_IMAGE", "MODSERVE_ENGINE", "MODSERVE_ENGINE_CMD", "MODSERVE_ENGINE_HEALTH"):
            monkeypatch.setenv(var, "")
            monkeypatch.delenv(var, raising=False)
        provider = PROVIDERS["colab"]
        ran = []
        monkeypatch.setattr(provider, "ensure_auth", lambda: True)
        monkeypatch.setattr(provider, "run", lambda config, keep_alive=False: ran.append(config) or 0)
        monkeypatch.setattr(cli, "print_model_estimate", lambda *a, **k: {"params_b": 30.0, "file_size_gb": 11.4, "dims": None})
        args = argparse.Namespace(
            provider="colab", gguf_model="org/m:m-IQ2_M.gguf", hf_token="", cpu=False, gpu="A100", timeout="1h",
            cache_type_k="turbo4", cache_type_v="turbo4", dflash_model="org/m:dflash.gguf", spec_type="draft-dflash2",
            spec_draft_n_max=15, extra_args="", ctx_size=131072, force=False, port=8080, session="s", api_key="",
            suffix="", yes=True, keep_alive=False,
        )
        cli.cmd_run(args)
        assert (ran[0].ctk, ran[0].ctv) == ("q8_0", "q8_0")
