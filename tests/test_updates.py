import subprocess

import pytest

from src.providers import PROVIDERS, updates


def _setup(monkeypatch, tmp_path, versions, latest):
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(updates.UPDATE_CHECK_ENV_VAR, raising=False)
    for name, provider in PROVIDERS.items():
        monkeypatch.setattr(type(provider.info), "find_cli", lambda self: f"/opt/{self.cli_name}")
    calls: list[str] = []

    def fake_run(argv, **kwargs):
        name = argv[0].rsplit("/", 1)[1]
        return subprocess.CompletedProcess(argv, 0, f"Version: {versions[name]}\n", "")

    monkeypatch.setattr(updates.subprocess, "run", fake_run)
    monkeypatch.setattr(updates, "_fetch_latest", lambda package: calls.append(package) or latest.get(package, ""))
    return calls


def test_only_outdated_clis_are_reported_and_pypi_is_asked_once(monkeypatch, tmp_path):
    calls = _setup(
        monkeypatch, tmp_path,
        {"modal": "1.5.0", "colab": "0.8.0", "kaggle": "2.2.6"},
        {"modal": "1.5.0", "google-colab-cli": "0.8.1", "kaggle": "2.2.10"},
    )
    found = updates.check_cli_updates()
    assert set(found) == {"colab", "kaggle"}
    assert (found["colab"].current, found["colab"].latest) == ("0.8.0", "0.8.1")
    assert "--upgrade google-colab-cli" in found["colab"].command
    assert updates.check_cli_updates().keys() == found.keys()
    assert len(calls) == 3  # the second check came from the cache


def test_offline_or_disabled_means_no_notice(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, {"modal": "1.0", "colab": "0.1", "kaggle": "1.0"}, {})
    assert updates.check_cli_updates() == {}
    monkeypatch.setenv(updates.UPDATE_CHECK_ENV_VAR, "0")
    calls.clear()
    assert updates.check_cli_updates() == {} and calls == []


def test_uv_tool_install_is_upgraded_with_uv(monkeypatch):
    monkeypatch.setattr(updates.os.path, "realpath", lambda p: "/home/u/.local/share/uv/tools/google-colab-cli/bin/colab")
    info = PROVIDERS["colab"].info
    assert updates.update_argv(info, "/x/colab") == ("uv", "tool", "upgrade", "google-colab-cli")


@pytest.mark.parametrize("shebang", ["/usr/bin/env python3", "/opt/venv/bin/python -E"])
def test_shebang_with_arguments_is_split_into_argv(tmp_path, shebang):
    cli = tmp_path / "colab"
    cli.write_text(f"#!{shebang}\n")
    argv = updates.update_argv(PROVIDERS["colab"].info, str(cli))
    assert argv == (*shebang.split(), "-m", "pip", "install", "--upgrade", "google-colab-cli")
