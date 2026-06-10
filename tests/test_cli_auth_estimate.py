import pytest

from src.cli import check_modal, ensure_auth, estimate_model_params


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

    def test_estimate_invalid_json(self, monkeypatch, tmp_path):
        import huggingface_hub
        invalid_path = tmp_path / "config.json"
        invalid_path.write_text("not valid json")
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(invalid_path))
        result = estimate_model_params("test/model")
        assert result["params_b"] is None
        assert "error" in result
