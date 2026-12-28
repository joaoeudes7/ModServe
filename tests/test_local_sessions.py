import os
import time

from src import local_sessions as ls


def test_local_sessions_roundtrip_expiry_and_dead_pid(monkeypatch, tmp_path):
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    ls.save_local_session("a", {"provider": "colab", "timeout": 3600, "pid": os.getpid(), "url": "", "model_id": "m"})
    ls.update_local_session("a", url="https://x.trycloudflare.com")
    assert ls.load_local_sessions()["a"]["url"] == "https://x.trycloudflare.com"
    assert (tmp_path / "local-sessions.json").stat().st_mode & 0o777 == 0o600  # it holds the endpoint key

    ls.save_local_session("old", {"timeout": 60, "started_at": time.time() - 3600})
    ls.save_local_session("dead", {"timeout": 3600, "pid": 2**22 + 12345})  # no such process
    ls.save_local_session("bound", {"pid": os.getpid(), "timeout": 60, "started_at": time.time() - 3600})
    live = ls.load_local_sessions()
    assert "old" not in live and "dead" not in live and "a" in live and "bound" in live  # process-bound outlives nominal timeout

    ls.remove_local_session("a")
    ls.remove_local_session("bound")
    assert ls.load_local_sessions() == {}


def test_cli_sees_notebook_sessions(monkeypatch, tmp_path):
    import src.cli as cli

    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    monkeypatch.setattr(cli, "get_sessions", lambda: {})
    ls.save_local_session("current", {"provider": "colab", "model_id": "org/m", "gpu": "T4", "timeout": 3600, "pid": os.getpid(),
                                      "url": "https://abc.trycloudflare.com", "api_key": "k", "ctx_size": 8192})
    assert cli._session_endpoint("current") == ("https://abc.trycloudflare.com", "k", "org/m", 8192)
    sid, rec = cli._find_reusable_session("org/m", "t4")
    assert sid == "current" and rec["provider"] == "colab"


def _concurrent_worker(path: str, tag: str) -> None:
    os.environ["MODSERVE_LOCAL_SESSIONS_PATH"] = path
    for i in range(25):
        ls.save_local_session(f"{tag}{i}", {"timeout": 3600, "model_id": "m"})


def test_concurrent_writers_do_not_lose_records_and_expired_keys_are_not_kept(monkeypatch, tmp_path):
    import multiprocessing as mp

    path = tmp_path / "local-sessions.json"
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(path))

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_concurrent_worker, args=(str(path), t)) for t in ("a", "b")]
    [p.start() for p in procs]
    [p.join(60) for p in procs]
    assert len(ls.load_local_sessions()) == 50  # two processes, nothing lost

    ls.save_local_session("old", {"timeout": 60, "started_at": time.time() - 3600, "api_key": "KEY-OLD"})
    ls.save_local_session("new", {"timeout": 3600})
    assert "KEY-OLD" not in path.read_text()  # an expired entry (and its key) is pruned on the next write


def test_corrupt_file_is_kept_as_backup_not_overwritten(monkeypatch, tmp_path):
    path = tmp_path / "local-sessions.json"
    path.write_text("{not json")
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(path))
    assert ls.load_local_sessions() == {}
    assert path.with_suffix(".bak").read_text() == "{not json"


def test_notebook_session_without_a_tunnel_has_no_endpoint(monkeypatch):
    import src.cli as cli

    assert cli.session_url_from_record("c1", {"provider": "colab", "gpu": "T4", "url": ""}) == ""
    assert cli.session_url_from_record("c1", {"pid": 123, "gpu": "T4"}) == ""
    assert cli.session_url_from_record("c1", {"provider": "colab", "url": "https://x.trycloudflare.com"}) == "https://x.trycloudflare.com"


def test_corrupt_session_duration_does_not_crash_listing_or_saving(monkeypatch, tmp_path):
    import json

    path = tmp_path / "local-sessions.json"
    path.write_text(json.dumps({"bad": {"timeout": "4h"}, "ok": {"timeout": 3600}}))
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(path))
    assert list(ls.load_local_sessions()) == ["ok"]
    ls.save_local_session("new", {"timeout": 3600})  # writing drops the corrupt entry instead of raising
    assert set(ls.load_local_sessions()) == {"ok", "new"}


def test_record_session_agent_updates_local_session(monkeypatch, tmp_path):
    import src.cli as cli

    path = tmp_path / "local-sessions.json"
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(path))
    ls.save_local_session("colab-1", {
        "provider": "colab", "model_id": "org/m", "gpu": "T4", "timeout": 3600, "url": "https://x.trycloudflare.com",
    })
    monkeypatch.setattr(cli, "get_sessions", lambda: (_ for _ in ()).throw(AssertionError("should not touch Modal Dict")))
    cli._record_session_agent("colab-1", "opencode")
    assert ls.load_local_sessions()["colab-1"]["agent"] == "opencode"


def test_marketplace_local_session_persists_catalog_rate(monkeypatch, tmp_path):
    from src.providers import PROVIDERS

    path = tmp_path / "local-sessions.json"
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(path))
    provider = PROVIDERS["runpod"]
    saved = {k: dict(v) for k, v in provider.info.gpu_tiers.items()}
    try:
        provider.info.gpu_tiers["RTX 4090"] = {"vram": 24, "rank": 4, "cost_per_hour": 0.44, "available": True}
        ls.save_local_session("rp", {"provider": "runpod", "gpu": "RTX 4090", "timeout": 3600, "pid": os.getpid()})
        assert ls.load_local_sessions()["rp"]["hourly_cost"] == 0.44
        ls.save_local_session("real", {"provider": "runpod", "gpu": "RTX 4090", "timeout": 3600,
                                       "pid": os.getpid(), "hourly_cost": 0.61})
        assert ls.load_local_sessions()["real"]["hourly_cost"] == 0.61  # provider-reported rate wins
    finally:
        provider.info.gpu_tiers.clear()
        provider.info.gpu_tiers.update(saved)
