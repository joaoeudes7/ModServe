import argparse
import time


def test_status_line_command_runs_for_a_live_session(monkeypatch, capsys):
    """Regression: `tier_price()` was called with the wrong arguments and crashed every live session."""
    import src.cli as cli

    now = time.time()
    record = {"model_id": "org/m-GGUF", "gpu": "A100", "provider": "modal", "timeout": 14400, "started_at": now - 3600, "ctx_size": 32768, "agent": "opencode"}
    monkeypatch.setattr(cli, "get_sessions", lambda: {"current": record})
    cli.cmd_status_line(argparse.Namespace(sid="current", tmux=False))
    out = capsys.readouterr().out
    assert "org/m-GGUF" in out and "3h00m/4h" in out and "~$2.19" in out and "ctx 32k" in out and "opencode" in out


def test_status_line_expired_and_colab_units(monkeypatch, capsys):
    import src.cli as cli

    now = time.time()
    expired = {"model_id": "m", "gpu": "T4", "provider": "modal", "timeout": 3600, "started_at": now - 7200}
    colab = {"model_id": "m", "gpu": "T4", "provider": "colab", "timeout": 14400, "started_at": now - 3600}
    monkeypatch.setattr(cli, "get_sessions", lambda: {"a": expired, "b": colab})
    cli.cmd_status_line(argparse.Namespace(sid="a", tmux=False))
    assert "expired" in capsys.readouterr().out
    cli.cmd_status_line(argparse.Namespace(sid="b", tmux=False))
    assert "CUs" in capsys.readouterr().out  # Colab bills compute units, not dollars


def test_status_line_uses_session_rate_and_unknown_instead_of_infinity(monkeypatch, capsys):
    import src.cli as cli
    from src.providers import PROVIDERS

    now = time.time()
    base = {"model_id": "org/m-GGUF", "gpu": "RTX 4090", "provider": "runpod", "timeout": 3600,
            "started_at": now - 3600, "ctx_size": 8192}
    provider = PROVIDERS["runpod"]
    saved = {k: dict(v) for k, v in provider.info.gpu_tiers.items()}
    try:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers["RTX 4090"] = {"vram": 24, "rank": 4, "available": True}
        monkeypatch.setattr(cli, "get_sessions", lambda: {
            "live": {**base, "hourly_cost": 0.44},
            "unknown": dict(base),
        })
        cli.cmd_status_line(argparse.Namespace(sid="live", tmux=False))
        live = capsys.readouterr().out
        assert "~$0.44" in live and "inf" not in live
        cli.cmd_status_line(argparse.Namespace(sid="unknown", tmux=False))
        unknown = capsys.readouterr().out
        assert "cost unknown" in unknown and "inf" not in unknown
    finally:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update(saved)


def test_store_session_persists_real_hourly_rate(monkeypatch):
    import src.cli as cli

    sessions: dict = {}
    monkeypatch.setattr(cli, "get_sessions", lambda: sessions)
    config = cli.SessionConfig(
        sid="s1", model_id="org/m", hf_token="", api_key="", timeout_secs=3600,
        gpu_tier="A100", suffix="", gguf_model="", gguf_filename="",
    )
    cli.store_session(config, provider="modal")
    assert sessions["s1"]["hourly_cost"] == 2.19


def test_launch_reads_the_session_record(monkeypatch):
    import src.cli as cli

    monkeypatch.delenv("MODSERVE_BASE_URL", raising=False)
    monkeypatch.setattr(cli, "get_sessions", lambda: {"current": {"api_key": "k", "model_id": "m", "ctx_size": 8192, "gpu": "A100"}})
    monkeypatch.setattr(cli, "session_url_from_record", lambda sid, rec: "https://x.modal.run/v1")
    assert cli._session_endpoint("current") == ("https://x.modal.run/v1", "k", "m", 8192)
    monkeypatch.setattr(cli, "get_sessions", lambda: {})
    assert cli._session_endpoint("missing") is None  # unknown session id: no crash


def test_extended_session_not_expired_and_reused(monkeypatch):
    import src.cli as cli

    now = time.time()
    ext = {"model_id": "m", "gpu": "T4", "provider": "modal", "timeout": 3600, "started_at": now - 7200, "extended_until": now + 1800}
    exp = {"model_id": "m", "gpu": "T4", "provider": "modal", "timeout": 3600, "started_at": now - 7200, "expires_at": now + 1200}
    stale = {"model_id": "m", "gpu": "T4", "provider": "modal", "timeout": 3600, "started_at": now - 7200}

    assert cli._session_deadline(ext) == ext["extended_until"]
    assert cli._session_deadline(exp) == exp["expires_at"]
    assert cli._session_deadline(stale) == stale["started_at"] + stale["timeout"]

    monkeypatch.setattr(cli, "get_sessions", lambda: {"ext": ext, "exp": exp})
    assert cli._find_reusable_session("m", "T4")[0] == "ext"
    monkeypatch.setattr(cli, "get_sessions", lambda: {"exp": exp})
    assert cli._find_reusable_session("m", "T4")[0] == "exp"


def test_status_line_extended_session_shows_remaining(monkeypatch, capsys):
    import src.cli as cli

    now = time.time()
    ext = {"model_id": "m", "gpu": "T4", "provider": "modal", "timeout": 3600, "started_at": now - 7200, "extended_until": now + 1800}
    monkeypatch.setattr(cli, "get_sessions", lambda: {"ext": ext})
    cli.cmd_status_line(argparse.Namespace(sid="ext", tmux=False))
    out = capsys.readouterr().out
    assert "expired" not in out
    assert "30m/" in out


def test_status_line_respects_earlier_expires_at(monkeypatch, capsys):
    import src.cli as cli

    now = time.time()
    ended = {"model_id": "m", "gpu": "T4", "provider": "modal", "timeout": 3600, "started_at": now - 100, "expires_at": now - 10}
    monkeypatch.setattr(cli, "get_sessions", lambda: {"ended": ended})
    cli.cmd_status_line(argparse.Namespace(sid="ended", tmux=False))
    assert "expired" in capsys.readouterr().out
    assert cli._find_reusable_session("m", "T4") is None


def test_reuse_skips_expired_and_endpointless_and_respects_provider(monkeypatch):
    import src.cli as cli

    now = time.time()
    monkeypatch.setattr(cli, "get_sessions", lambda: {
        "old": {"model_id": "o/m", "gpu": "T4", "started_at": now - 7200, "timeout": 3600},
        "live": {"model_id": "o/m", "gpu": "T4", "started_at": now - 60, "timeout": 3600},
    })
    assert cli._find_reusable_session("o/m:Q4_K_M.gguf", "t4")[0] == "live"

    monkeypatch.setattr("src.local_sessions.load_local_sessions", lambda: {
        "colab-pending": {"provider": "colab", "model_id": "o/m", "gpu": "T4", "started_at": now, "timeout": 3600, "url": ""},
        "colab-ready": {"provider": "colab", "model_id": "o/m", "gpu": "T4", "started_at": now, "timeout": 3600, "url": "https://x.trycloudflare.com"},
    })
    monkeypatch.setattr(cli, "get_sessions", lambda: {})
    assert cli._find_reusable_session("o/m", "T4", provider="colab")[0] == "colab-ready"
    assert cli._find_reusable_session("o/m", "T4", provider="modal") is None
