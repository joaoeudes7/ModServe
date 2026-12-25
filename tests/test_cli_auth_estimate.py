import sys

import src.cli as cli
from src.cli import SessionConfig, check_modal, ensure_auth, estimate_model_params, request_session_stop


class TestCheckModal:
    def test_check_modal_found(self, mock_shutil_which):
        mock_shutil_which(cmd_exists=True)
        assert check_modal() is True

    def test_check_modal_not_found(self, mock_shutil_which):
        mock_shutil_which(cmd_exists=False)
        assert check_modal() is False


class TestEnsureAuth:
    def test_ensure_auth_with_token_json(self, mock_shutil_which, mock_token_file):
        mock_shutil_which(cmd_exists=True)
        mock_token_file(token_json=True)
        assert ensure_auth() is True

    def test_ensure_auth_with_token_toml(self, mock_shutil_which, mock_token_file):
        mock_shutil_which(cmd_exists=True)
        mock_token_file(token_json=False, token_toml=True)
        assert ensure_auth() is True

    def test_ensure_auth_with_env_var(self, mock_shutil_which, mock_token_file):
        mock_shutil_which(cmd_exists=True)
        mock_token_file(token_json=False, env_token=True)
        assert ensure_auth() is True

    def test_ensure_auth_not_authenticated(self, mock_shutil_which, mock_token_file):
        mock_shutil_which(cmd_exists=True)
        mock_token_file(token_json=False, env_token=False)
        assert ensure_auth() is False

    def test_ensure_auth_no_modal_cli(self, mock_shutil_which):
        mock_shutil_which(cmd_exists=False)
        assert ensure_auth() is False


class TestEstimateModelParams:
    def test_estimate_success(self, mock_hf_download):
        mock_hf_download()
        result = estimate_model_params("test/model")
        assert isinstance(result["params_b"], float) and result["params_b"] > 0
        assert result["model_type"] == "llama"
        assert result.get("error") is None

    def test_estimate_moe_model(self, mock_hf_download):
        mock_hf_download(overrides={"model_type": "qwen2_moe"})
        result = estimate_model_params("test/model")
        assert result["model_type"] == "qwen2_moe"

    def test_estimate_missing_fields(self, mock_hf_download):
        mock_hf_download(overrides={"hidden_size": 0})
        result = estimate_model_params("test/model")
        assert result["params_b"] is None
        assert "error" in result


class TestWorkspaceHelpers:
    def test_get_workspace_from_modal_profile(self, stub_modal_module):
        stub_modal_module.config._profile.active_workspace = "team-space"
        assert cli.get_workspace() == "team-space"

    def test_get_workspace_falls_back_when_modal_fails(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "modal", object())
        assert cli.get_workspace() == "ws"

    def test_get_default_hf_token_prefers_hf_token(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf-token")
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hub-token")
        assert cli.get_default_hf_token() == "hf-token"

    def test_get_default_hf_token_falls_back_to_hub_token(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hub-token")
        assert cli.get_default_hf_token() == "hub-token"


class TestSmallCliFlows:
    def test_cmd_cancel_marks_session_cancelled(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        sessions = {"blue": {"model_id": "org/model"}}
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)

        cli.cmd_cancel(type("Args", (), {"session": "blue", "provider": "modal"})())

        assert sessions["blue"]["cancelled"] is True
        assert "cancelled" in capsys.readouterr().out

    def test_cmd_cancel_reports_missing_session(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        monkeypatch.setattr(cli, "get_sessions", lambda: {})

        cli.cmd_cancel(type("Args", (), {"session": "missing", "provider": "modal"})())

        assert "not found" in capsys.readouterr().out

    def test_cmd_open_uses_session_metadata_in_url(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        monkeypatch.setattr(cli, "get_sessions", lambda: {"blue": {"gpu": "L4", "suffix": "prod"}})
        monkeypatch.setattr(cli, "get_workspace", lambda: "team-space")

        opened = {}
        fake_webbrowser = type("FakeWebbrowser", (), {"open": lambda self, url: opened.setdefault("url", url)})()
        monkeypatch.setitem(sys.modules, "webbrowser", fake_webbrowser)

        cli.cmd_open(type("Args", (), {"session": "blue", "provider": "modal"})())

        assert opened["url"] == "https://team-space--llm-prod-l4.us-east.modal.direct?s=blue"
        assert "Opened:" in capsys.readouterr().out

    def test_cmd_open_reports_missing_session(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "ensure_auth", lambda: True)
        monkeypatch.setattr(cli, "get_sessions", lambda: {})

        opened = {}
        fake_webbrowser = type("FakeWebbrowser", (), {"open": lambda self, url: opened.setdefault("url", url)})()
        monkeypatch.setitem(sys.modules, "webbrowser", fake_webbrowser)

        cli.cmd_open(type("Args", (), {"session": "missing", "provider": "modal"})())

        assert opened == {}
        assert "not found" in capsys.readouterr().out

    def test_extend_session_safe_sets_extended_until(self, monkeypatch):
        sessions = {"blue": {"model_id": "org/model", "timeout": 3600}}
        monkeypatch.setattr(cli, "get_sessions", lambda: sessions)

        ok = cli.extend_session_safe("blue", 1800)

        assert ok is True
        assert sessions["blue"]["extended_until"] > 0

    def test_extend_session_safe_reports_failure(self, monkeypatch):
        def boom():
            raise RuntimeError("modal unreachable")

        monkeypatch.setattr(cli, "get_sessions", boom)

        assert cli.extend_session_safe("blue", 1800) is False

    def test_dashboard_remaining_warns_under_five_minutes(self):
        state = cli.DashboardState(start=0.0, hourly_cost=0.5, last_render=0.0)
        panel = cli.build_dashboard_table(
            "http://u", "org/model", "T4", remaining=240, elapsed=3360, state=state, ignore_sleep=False
        )
        labels = panel.renderable.columns[0]._cells
        values = panel.renderable.columns[1]._cells
        assert values[labels.index("Remaining")] == "[bold yellow]00:04:00[/]"

    def test_dashboard_remaining_plain_above_five_minutes(self):
        state = cli.DashboardState(start=0.0, hourly_cost=0.5, last_render=0.0)
        panel = cli.build_dashboard_table(
            "http://u", "org/model", "T4", remaining=600, elapsed=3000, state=state, ignore_sleep=False
        )
        labels = panel.renderable.columns[0]._cells
        values = panel.renderable.columns[1]._cells
        assert values[labels.index("Remaining")] == "[bold]00:10:00[/]"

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
            "MODSERVE_CTK": "turbo4",
            "MODSERVE_CTV": "turbo4",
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
