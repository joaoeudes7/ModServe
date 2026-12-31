"""Vast.ai provider tests. All HTTP is mocked: never calls the real API or creates anything billable."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from types import SimpleNamespace

import pytest

from src import local_sessions
from src.providers import PROVIDERS, CostEstimate, format_cost_estimate
from src.providers import vast
from src.providers.vast import (
    OfferRequirements,
    VastError,
    VastProvider,
    estimate_offer_cost,
    select_offers,
)
from conftest import (
    FakeResponse as _Response,
    FakeTextResponse as _TextResponse,
    FakeTransport as _Transport,
    make_http_error as _http_error,
    make_session_config as _config,
)


def _offer(**overrides):
    base = {
        "id": 1001, "machine_id": 55,
        "gpu_name": "RTX 4090", "gpu_ram": 24576,  # REST API gpu_ram is MB
        "num_gpus": 1, "rentable": True, "verified": True, "verification": "verified",
        "reliability": 0.99, "cuda_max_good": 12.8, "disk_space": 200.0,
        "direct_port_count": 4, "dph_total": 0.40,
        "inet_down": 1000.0, "inet_down_cost": 0.01, "geolocation": "US",
        "search": {"gpuCostPerHour": 0.35, "diskHour": 0.05, "totalHour": 0.40},
    }
    base.update(overrides)
    return base


def _use_key(monkeypatch, value: str = "vast-secret-key"):
    monkeypatch.setenv("VAST_API_KEY", value)
    return value


def test_request_auth_header_and_error_does_not_leak_key(monkeypatch):
    key = _use_key(monkeypatch, "very-secret-vast-key")
    transport = _Transport({
        ("POST", "/api/v0/bundles"): lambda req: _Response({"offers": []}),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    assert vast.search_offers(key, {"limit": 1}) == []
    assert transport.calls[0][0] == "POST"
    assert transport.calls[0][1] == "https://console.vast.ai/api/v0/bundles/"
    assert transport.calls[0][2]["authorization"] == f"Bearer {key}"

    def fail(req):
        return _http_error(req, 401, "auth_error", "Invalid user key")

    monkeypatch.setattr(vast, "_open_api", _Transport({("POST", "/api/v0/bundles"): fail}))
    with pytest.raises(VastError) as caught:
        vast.search_offers(key, {})
    assert caught.value.status == 401
    assert "Invalid user key" in str(caught.value)
    assert key not in str(caught.value)


def test_api_paths_use_documented_trailing_slashes(monkeypatch):
    key = _use_key(monkeypatch)
    transport = _Transport({
        ("POST", "/api/v0/bundles/"): lambda req: _Response({"offers": []}),
        ("PUT", "/api/v0/asks/123/"): lambda req: _Response({"success": True, "new_contract": 9}),
        ("PUT", "/api/v0/instances/request_logs/9/"): lambda req: _Response({"result_url": ""}),
        ("GET", "/api/v0/instances/9/"): lambda req: _Response({"instances": {"id": 9}}),
        ("GET", "/api/v1/instances/"): lambda req: _Response({"instances": [], "next_token": None}),
        ("DELETE", "/api/v0/instances/9/"): lambda req: _Response({"success": True}),
        ("GET", "/api/v0/users/current/"): lambda req: _Response({"balance": 1.0}),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    vast.search_offers(key, {"limit": 1})
    vast.rent_instance(key, 123, {"image": "i"})
    vast.request_logs(key, 9)
    vast.show_instance(key, 9)
    vast.list_instances(key)
    vast.destroy_instance(key, 9)
    vast.fetch_user(key)
    paths = [(method, urllib.parse.urlsplit(url).path) for method, url, _ in transport.calls]
    assert paths == [
        ("POST", "/api/v0/bundles/"),
        ("PUT", "/api/v0/asks/123/"),
        ("PUT", "/api/v0/instances/request_logs/9/"),
        ("GET", "/api/v0/instances/9/"),
        ("GET", "/api/v1/instances/"),
        ("DELETE", "/api/v0/instances/9/"),
        ("GET", "/api/v0/users/current/"),
    ]


def test_api_redirects_are_refused_with_clear_error(monkeypatch):
    key = _use_key(monkeypatch)
    assert any(isinstance(h, vast._NoRedirectHandler) for h in vast._OPENER.handlers)
    for code in (301, 302, 303, 307, 308):
        request = urllib.request.Request("https://console.vast.ai/api/v0/bundles/")
        with pytest.raises(urllib.error.HTTPError):
            vast._NoRedirectHandler().redirect_request(
                request, None, code, "moved", {}, "https://elsewhere.example/",
            )
    transport = _Transport({
        ("POST", "/api/v0/bundles/"): lambda req: _http_error(req, 307, "err", "redirected"),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    with pytest.raises(VastError) as caught:
        vast.search_offers(key, {"limit": 1})
    assert caught.value.status == 307
    assert "redirect" in str(caught.value).lower()
    assert key not in str(caught.value)


def test_select_offers_applies_usable_vram_headroom():
    offer = _offer(gpu_ram=24576)  # 24 GB VRAM, 20.4 GB usable
    too_big = OfferRequirements(required_vram_gb=21.0, model_size_gb=20.0, disk_gb=50)
    assert select_offers([offer], too_big) == []
    fits = OfferRequirements(required_vram_gb=20.0, model_size_gb=20.0, disk_gb=50)
    assert [o["id"] for o in select_offers([offer], fits)] == [1001]


def test_select_offers_filters_units_reliability_cuda_disk_port_price():
    req = OfferRequirements(
        required_vram_gb=20.0, model_size_gb=20.0, timeout_secs=3600, disk_gb=50,
        min_cuda="12.1",
    )
    offers = [
        _offer(id=1),  # good 24GB card
        _offer(id=2, verified=False, verification="unverified"),
        _offer(id=3, rentable=False),
        _offer(id=4, num_gpus=2),
        _offer(id=5, reliability=0.90),
        _offer(id=6, gpu_name="RTX 4060 Ti", gpu_ram=16384),  # 16GB < 20 required
        _offer(id=7, gpu_name="RTX 3080", gpu_ram=10240),  # not in the LLM list
        _offer(id=8, cuda_max_good=12.0),  # image needs >=12.1
        _offer(id=9, disk_space=40.0),
        _offer(id=10, direct_port_count=0),
        _offer(id=11, gpu_ram=16384),  # 16GB < required
        _offer(id=12, gpu_name="RTX 5090", gpu_ram=32768, cuda_max_good=12.1),  # Blackwell needs 12.8
        _offer(id=13, gpu_name="RTX 5090", gpu_ram=32768, cuda_max_good=12.8, dph_total=1.30,
               search={"gpuCostPerHour": 1.2, "diskHour": 0.10, "totalHour": 1.30}),  # over 32-48 cap
        _offer(id=14, gpu_ram=10240),  # 10GB offer
        _offer(id=15, gpu_name="A100 SXM4", gpu_ram=81920, dph_total=2.50),  # A100-80GB tier, under 3.00
        _offer(id=16, gpu_name="A100 PCIE", gpu_ram=40960, dph_total=1.10),  # A100 40GB tier, under 1.20
        _offer(id=17, gpu_name="A100X", gpu_ram=81920),  # not one of the listed GPUs
        _offer(id=18, gpu_name="H100 NVL", gpu_ram=94208),  # not the 80GB H100 tier
    ]
    ranked = select_offers(offers, req)
    ids = [o["id"] for o in ranked]
    assert ids == [1, 16, 15]
    for rejected in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18):
        assert rejected not in ids

    only_4090 = OfferRequirements(required_vram_gb=20.0, model_size_gb=20.0, gpu="RTX 4090")
    assert all(o["gpu_name"] == "RTX 4090" for o in select_offers(offers, only_4090))

    # default max price buckets: 24GB $0.60, 32-48 $1.20, 80 $3.00, overridable
    assert vast.default_max_price_for(24) == 0.60
    assert vast.default_max_price_for(32) == 1.20
    assert vast.default_max_price_for(48) == 1.20
    assert vast.default_max_price_for(80) == 3.00
    expensive = [_offer(id=20, dph_total=0.65, search={"gpuCostPerHour": 0.6, "diskHour": 0.05, "totalHour": 0.65})]
    assert select_offers(expensive, req) == []
    override = OfferRequirements(required_vram_gb=20.0, model_size_gb=20.0, max_price=0.80)
    assert [o["id"] for o in select_offers(expensive, override)] == [20]


def test_select_offers_ranks_by_session_cost_including_download_time_and_bandwidth():
    slow_paid = _offer(id=1, dph_total=0.40, inet_down=100.0, inet_down_cost=0.02,
                       search={"gpuCostPerHour": 0.35, "diskHour": 0.05, "totalHour": 0.40})
    fast_free = _offer(id=2, dph_total=0.42, inet_down=1000.0, inet_down_cost=0.0,
                       search={"gpuCostPerHour": 0.37, "diskHour": 0.05, "totalHour": 0.42})
    req = OfferRequirements(required_vram_gb=20.0, model_size_gb=20.0, timeout_secs=3600, disk_gb=50)
    ranked = select_offers([slow_paid, fast_free], req)
    assert [o["id"] for o in ranked] == [2, 1]

    # 20 GB at 100 Mb/s = 1600 s; transfer 20 GB * $0.02 = $0.40
    est_slow = estimate_offer_cost(slow_paid, timeout_secs=3600, model_size_gb=20.0, disk_gb=50)
    assert est_slow.gpu_per_hour == pytest.approx(0.35)
    assert est_slow.storage_per_hour == pytest.approx(0.05)
    assert est_slow.hourly_total == pytest.approx(0.40)  # dph_total includes storage: not 0.35+0.05 extra
    assert est_slow.transfer_one_off == pytest.approx(0.40)
    assert est_slow.total_session == pytest.approx(0.40 * (3600 + 1600) / 3600 + 0.40)
    est_fast = estimate_offer_cost(fast_free, timeout_secs=3600, model_size_gb=20.0, disk_gb=50)
    assert est_fast.total_session == pytest.approx(0.42 * (3600 + 160) / 3600)
    assert est_fast.total_session < est_slow.total_session


def test_estimate_offer_cost_unknown_parts_are_not_zero():
    no_breakdown = _offer(search={})
    est = estimate_offer_cost(no_breakdown, timeout_secs=3600, model_size_gb=20.0, disk_gb=50)
    assert est.gpu_per_hour is None and est.storage_per_hour is None
    assert est.hourly_total == pytest.approx(0.40)
    assert est.total_session is not None
    no_size = estimate_offer_cost(_offer(), timeout_secs=3600, model_size_gb=None, disk_gb=50)
    assert no_size.transfer_one_off is None and no_size.total_session is None
    no_cost = _offer(inet_down_cost=None)  # inet_down_cost None -> unknown transfer
    assert estimate_offer_cost(no_cost, timeout_secs=3600, model_size_gb=20.0).transfer_one_off is None
    no_rate = _offer(inet_down=0.0)
    assert estimate_offer_cost(no_rate, timeout_secs=3600, model_size_gb=20.0).total_session is None


def test_catalog_refresh_prices_storage_and_price_limits(monkeypatch, tmp_path):
    key = _use_key(monkeypatch)
    provider = VastProvider()
    offers = [
        _offer(id=1, gpu_name="RTX 4090", gpu_ram=24576, dph_total=0.44,
               search={"gpuCostPerHour": 0.40, "diskHour": 0.04}),
        _offer(id=2, gpu_name="RTX 4090", gpu_ram=24576, dph_total=0.50,
               search={"gpuCostPerHour": 0.45, "diskHour": 0.05}),
        _offer(id=3, gpu_name="A100 SXM4", gpu_ram=81920, dph_total=2.50),
        _offer(id=4, gpu_name="L40S", gpu_ram=49152, dph_total=1.60),
        _offer(id=5, gpu_name="H100 PCIE", gpu_ram=81920, dph_total=3.50),
    ]
    transport = _Transport({("POST", "/api/v0/bundles"): lambda req: _Response({"offers": offers})})
    monkeypatch.setattr(vast, "_open_api", transport)
    refreshed = provider.refresh_catalog()
    assert len(refreshed) == len(offers)
    assert transport.calls[0][2]["authorization"] == f"Bearer {key}"
    tiers = provider.info.gpu_tiers
    assert tiers["RTX 4090"]["cost_per_hour"] == pytest.approx(0.44)
    assert tiers["RTX 4090"]["live"] is True
    assert tiers["A100-80GB"]["cost_per_hour"] == pytest.approx(2.50)
    assert provider.max_price_limit(24) == pytest.approx(0.60)
    allowed = provider.selection_tiers("")
    assert "RTX 4090" in allowed and "H100" not in allowed  # 80GB H100 over $3.00 default
    assert provider.price_problem("H100", "") != ""
    assert "H100" in provider.selection_tiers("4.00")
    est = provider.estimate_cost("RTX 4090", 3600, model_size_gb=20.0)
    assert est.gpu_per_hour == pytest.approx(0.40)
    assert est.storage_per_hour == pytest.approx(0.04)
    assert est.hourly_total == pytest.approx(0.44)
    assert est.total_session is not None

    fresh = VastProvider()
    unknown = fresh.estimate_cost("RTX 4090", 3600, model_size_gb=20.0)
    assert unknown.hourly_total is None and unknown.total_session is None

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    from src.providers import save_provider_config

    save_provider_config("vast", {"max_price": "0.50"})
    capped = provider.selection_tiers("")
    assert "RTX 4090" in capped and "A100-80GB" not in capped
    assert provider.max_price_limit(24) == pytest.approx(0.50)
    assert provider.max_price_limit(24, "0.25") == pytest.approx(0.25)
    with pytest.raises(ValueError):
        provider.max_price_limit(24, "bad")


def test_search_payload_uses_allocated_storage_and_units():
    req = OfferRequirements(required_vram_gb=20.0, model_size_gb=20.0, disk_gb=60)
    payload = vast.build_search_payload(req)
    assert payload["allocated_storage"] == 60
    assert payload["disk_space"] == {"gte": 60}
    assert payload["gpu_ram"] == {"gte": 24095}  # 20GB / 0.85 usable, REST gpu_ram is MB
    assert payload["verified"] == {"eq": True} and payload["rentable"] == {"eq": True}
    assert payload["num_gpus"] == {"eq": 1}
    assert payload["reliability"] == {"gte": 0.98}
    assert payload["direct_port_count"] == {"gte": 1}
    assert payload["order"] == [["dph_total", "asc"]]
    names = payload["gpu_name"]["in"]
    assert "RTX 4090" in names and "H100 PCIE" in names and "H100 SXM" in names and "A100 PCIE" in names
    filtered = vast.build_search_payload(OfferRequirements(required_vram_gb=20.0, gpu="RTX 4090"))
    assert filtered["gpu_name"]["in"] == ["RTX 4090"]


def test_instance_request_and_onstart_security(monkeypatch):
    _use_key(monkeypatch)
    config = _config(api_key="endpoint-secret", hf_token="hf-secret", timeout_secs=7200)
    monkeypatch.setattr(vast, "build_serve_cmd", lambda c: ["/app/llama-server", "-hf", "org/model", "--port", "8080"])
    cmd = vast.build_serve_cmd(config)
    assert "endpoint-secret" not in " ".join(cmd)
    onstart = vast.build_onstart(cmd, port=8080, timeout_secs=7200)
    assert len(onstart) <= 4048
    assert "sleep 7320" in onstart and "CONTAINER_API_KEY" in onstart and "CONTAINER_ID" in onstart
    assert "cloudflared" in onstart and "MODSERVE_TUNNEL" in onstart and "127.0.0.1:8080" in onstart
    assert "/releases/download/2026.12.2/$CF" in onstart and "latest/download" not in onstart
    assert vast.CLOUDFLARED_SHA256["cloudflared-linux-amd64"] in onstart
    assert vast.CLOUDFLARED_SHA256["cloudflared-linux-arm64"] in onstart
    assert "sha256sum -c -" in onstart
    assert 'while [ "$n" -lt 5 ]' in onstart and "--connect-timeout 10 --max-time 30" in onstart
    assert "SP=$!" in onstart and 'kill -0 "$SP"' in onstart and "kill -TERM 1" in onstart
    assert "endpoint-secret" not in onstart
    payload = vast.build_instance_request(
        config, image="ghcr.io/ggml-org/llama.cpp:server-cuda", onstart=onstart,
        label="modserve-s1-rtx-4090-abc123", disk_gb=60, port=8080,
    )
    assert payload["image"] == "ghcr.io/ggml-org/llama.cpp:server-cuda"
    assert payload["disk"] == 60 and payload["runtype"] == "ssh"
    assert payload["label"] == "modserve-s1-rtx-4090-abc123"
    assert payload["cancel_unavail"] is True and payload["target_state"] == "running"
    assert payload["onstart"] == onstart
    assert payload["env"]["LLAMA_API_KEY"] == "endpoint-secret"
    assert payload["env"]["HF_TOKEN"] == "hf-secret"
    assert payload["env"]["-p 8080:8080"] == "1"
    assert "endpoint-secret" not in payload["onstart"] and "endpoint-secret" not in payload["label"]
    with pytest.raises(ValueError, match="API key"):
        vast.build_instance_request(_config(api_key=""), image="i", onstart=onstart, label="n")





def test_tunnel_url_from_logs(monkeypatch):
    key = _use_key(monkeypatch)
    transport = _Transport({
        ("PUT", "/api/v0/instances/request_logs/777"): lambda req: _Response({
            "success": True, "result_url": "https://s3.example/instance_logs/abc.log",
        }),
        ("GET", "https://s3.example/instance_logs/abc.log"): lambda req: _TextResponse(
            "loading\nMODSERVE_TUNNEL=https://fast-blue-cat.trycloudflare.com\nready\n"
        ),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    assert vast._tunnel_url_from_logs(key, 777) == "https://fast-blue-cat.trycloudflare.com"
    # S3 fetch did not send the Vast API key
    assert "authorization" not in transport.calls[1][2]


def _run_setup(monkeypatch, tmp_path=None, *, offers=None, wait_fn=None, rent_fn=None):
    key = _use_key(monkeypatch)
    provider = VastProvider()
    monkeypatch.setattr(vast, "build_serve_cmd", lambda c: ["/app/llama-server", "--port", "8080"])
    monkeypatch.setattr(vast, "_instance_label", lambda sid, tier: "modserve-s1-rtx-4090-abc123")
    created: list[tuple[str, dict]] = []
    destroyed: list[str] = []

    ofertas = offers if offers is not None else [_offer()]

    def default_rent(k, offer_id, payload):
        return {"success": True, "new_contract": 700 + len(created), "instance_api_key": "ik"}

    def record_rent(k, offer_id, payload):
        created.append((str(offer_id), payload))
        return (rent_fn or default_rent)(k, offer_id, payload)

    def default_destroy(k, instance_id):
        destroyed.append(str(instance_id))
        return True

    monkeypatch.setattr(vast, "search_offers", lambda k, payload: ofertas)
    monkeypatch.setattr(vast, "rent_instance", record_rent)
    monkeypatch.setattr(vast, "destroy_instance", default_destroy)
    monkeypatch.setattr(vast, "show_instance", lambda k, iid: {"id": iid, "actual_status": "running"})
    if wait_fn is not None:
        monkeypatch.setattr(vast, "_wait_for_ready", wait_fn)
    else:
        monkeypatch.setattr(vast, "_wait_for_ready", lambda *a, **k: (True, "https://x.trycloudflare.com", "running"))
    return provider, key, created, destroyed


def test_run_creates_instance_persists_and_destroys_on_success(monkeypatch, tmp_path, capsys):
    provider, key, created, destroyed = _run_setup(monkeypatch, tmp_path)
    saved: list[tuple[str, dict]] = []
    original_save = local_sessions.save_local_session
    monkeypatch.setattr(
        local_sessions,
        "save_local_session",
        lambda sid, rec: (saved.append((sid, dict(rec))), original_save(sid, rec)),
    )

    code = provider.run(_config(timeout_secs=0))
    assert code == 0
    assert created and created[0][0] == "1001"
    assert created[0][1]["env"]["LLAMA_API_KEY"] == "endpoint-secret"
    assert created[0][1]["env"]["-p 8080:8080"] == "1"
    assert saved and saved[0][1]["instance_id"] == "701"
    assert saved[0][1]["api_key"] == "endpoint-secret"  # launch --session reads it back from the 0600 record
    assert saved[0][1]["hourly_cost"] == pytest.approx(0.40)  # the rented offer's all-in rate
    assert destroyed == ["701"]
    out = capsys.readouterr().out
    assert "https://x.trycloudflare.com" in out
    assert "endpoint-secret" not in out and key not in out
    assert local_sessions.load_local_sessions() == {}


def test_run_confirms_offer_and_yes_skips(monkeypatch, tmp_path, capsys):
    provider, _key, created, _destroyed = _run_setup(monkeypatch, tmp_path)
    prompts: list[str] = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return "n"

    monkeypatch.setattr("builtins.input", fake_input)
    code = provider.run(_config(timeout_secs=0, yes=False))
    assert code == 0
    assert created == []
    out = capsys.readouterr().out
    assert "RTX 4090" in out and "0.40" in out and "US" in out
    assert prompts and "Confirm rent?" in prompts[0]
    assert "Cancelled" in out

    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("must not prompt")))
    code = provider.run(_config(timeout_secs=0, yes=True))
    assert code == 0 and len(created) == 1


def test_run_tries_next_offer_when_offer_vanishes(monkeypatch, tmp_path, capsys):
    offers = [_offer(id=1001, machine_id=55), _offer(id=1002, machine_id=66, dph_total=0.45)]
    calls = []

    def rent(k, offer_id, payload):
        calls.append(str(offer_id))
        if str(offer_id) == "1001":
            raise VastError("Vast.ai API 410: no_such_ask Instance type 1001 is no longer available.", status=410)
        return {"success": True, "new_contract": 901}

    provider, _key, _created, destroyed = _run_setup(monkeypatch, tmp_path, offers=offers, rent_fn=rent)
    code = provider.run(_config(timeout_secs=0))
    assert code == 0
    assert calls == ["1001", "1002"]
    assert destroyed == ["901"]
    assert "vanished" in capsys.readouterr().out


def test_run_health_timeout_destroys_skips_machine_and_tries_next(monkeypatch, tmp_path, capsys):
    offers = [_offer(id=1001, machine_id=55), _offer(id=1002, machine_id=66), _offer(id=1003, machine_id=55)]
    calls: list[str] = []

    def rent(k, offer_id, payload):
        calls.append(str(offer_id))
        return {"success": True, "new_contract": 800 + len(calls)}

    results = iter([(False, "", "timeout"), (True, "https://ok.trycloudflare.com", "running")])
    provider, _key, _created, destroyed = _run_setup(
        monkeypatch, tmp_path, offers=offers, rent_fn=rent,
        wait_fn=lambda *a, **k: next(results),
    )
    code = provider.run(_config(timeout_secs=0))
    assert code == 0
    assert calls == ["1001", "1002"]  # machine 55 skipped after health timeout
    assert destroyed == ["801", "802"]
    assert "timed out" in capsys.readouterr().out


def test_run_health_failures_are_bounded(monkeypatch, tmp_path):
    offers = [_offer(id=1000 + i, machine_id=50 + i) for i in range(10)]
    calls: list[str] = []

    def rent(k, offer_id, payload):
        calls.append(str(offer_id))
        return {"success": True, "new_contract": 800 + len(calls)}

    provider, _key, _created, destroyed = _run_setup(
        monkeypatch, tmp_path, offers=offers, rent_fn=rent,
        wait_fn=lambda *a, **k: (False, "", "timeout"),
    )
    code = provider.run(_config(timeout_secs=0))
    assert code == 1
    assert len(calls) == vast.MAX_RENT_ATTEMPTS
    assert len(destroyed) == vast.MAX_RENT_ATTEMPTS


def test_run_destroys_on_wait_error_and_restores_handlers(monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path, wait_fn=boom)
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    with pytest.raises(RuntimeError, match="boom"):
        provider.run(_config(timeout_secs=10))
    assert created and destroyed == ["701"]
    assert {s: signal.getsignal(s) for s in before} == before


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_run_destroys_on_signals(monkeypatch, tmp_path, sig):
    def raise_signal(*args, **kwargs):
        os.kill(os.getpid(), sig)
        return True, "https://x.trycloudflare.com", "running"

    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path, wait_fn=raise_signal)
    code = provider.run(_config(timeout_secs=10))
    assert code == (0 if sig == signal.SIGINT else 143)
    assert created and destroyed == ["701"]


def test_second_signal_during_cleanup_does_not_abort_destroy(monkeypatch, tmp_path):
    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path)
    real_signal = vast.signal.signal
    sent = [False]

    def spy(sig, handler):
        result = real_signal(sig, handler)
        if handler == vast.signal.SIG_IGN and not sent[0]:
            sent[0] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    monkeypatch.setattr(vast.signal, "signal", spy)
    code = provider.run(_config(timeout_secs=0))
    assert sent[0] is True
    assert code == 0
    assert created and destroyed == ["701"]


def test_run_signal_during_create_destroys_after_create(monkeypatch, tmp_path):
    def rent_then_signal(k, offer_id, payload):
        os.kill(os.getpid(), signal.SIGTERM)
        return {"success": True, "new_contract": 902}

    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path, rent_fn=rent_then_signal)
    code = provider.run(_config(timeout_secs=10))
    assert code == 143
    assert len(created) == 1
    assert destroyed == ["902"]


def test_lost_create_response_looks_up_instance_by_label(monkeypatch, tmp_path):
    _use_key(monkeypatch)
    key = "vast-secret-key"
    transport = _Transport({
        ("PUT", "/api/v0/asks/1001"): lambda req: urllib.error.URLError("response lost"),
        ("GET", "/api/v1/instances"): lambda req: _Response({
            "instances": [{"id": 888, "label": "modserve-s1-rtx-4090-abc123"}], "next_token": None,
        }),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    data = vast._create_instance_with_recovery(key, 1001, {"image": "i"}, "modserve-s1-rtx-4090-abc123")
    assert data["new_contract"] == 888
    assert [c[0] for c in transport.calls][:2] == ["PUT", "GET"]


def test_ps_cancel_open_usage_and_unsupported_commands(monkeypatch, tmp_path, capsys):
    key = _use_key(monkeypatch)
    transport = _Transport({
        ("GET", "/api/v1/instances"): lambda req: _Response({
            "instances": [{
                "id": 311, "label": "modserve-s2-rtx-4090-y", "actual_status": "running",
                "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.44, "geolocation": "US",
            }],
            "next_token": None,
        }),
        ("GET", "/api/v0/users/current/"): lambda req: _Response({"id": 1, "email": "x@y", "balance": 42.18}),
        ("DELETE", "/api/v0/instances/311/"): lambda req: _Response({"success": True}),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    provider = VastProvider()
    provider.ps()
    out = capsys.readouterr().out
    assert "311" in out and "running" in out and "RTX 4090" in out and "0.44" in out

    provider.usage()
    out = capsys.readouterr().out
    assert "$42.18" in out
    assert provider.balance() == {"balance": "$42.18"}

    local_sessions.save_local_session("current", {
        "provider": "vast", "instance_id": "311", "url": "https://x.trycloudflare.com",
    })
    provider.open("current")
    assert opened == ["https://x.trycloudflare.com"]
    capsys.readouterr()
    provider.cancel("current")
    assert transport.calls[-1][0] == "DELETE"
    assert transport.calls[-1][1] == "https://console.vast.ai/api/v0/instances/311/"
    assert "current" not in local_sessions.load_local_sessions()
    assert "destroyed" in capsys.readouterr().out
    assert key == "vast-secret-key"

    provider.deploy()
    provider.extend()
    out = capsys.readouterr().out
    assert "not supported on Vast.ai" in out


def _instance_transport(instances):
    return _Transport({
        ("GET", "/api/v1/instances/"): lambda req: _Response({"instances": instances, "next_token": None}),
        ("DELETE", "/api/v0/instances/"): lambda req: _Response({"success": True}),
    })


def test_cancel_matches_exact_session_pattern_not_prefix(monkeypatch, tmp_path, capsys):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    instances = [
        {"id": 11, "label": "modserve-dev-2-RTX-4090-abc123"},
        {"id": 12, "label": "modserve-dev-RTX-4090-def456"},
    ]
    transport = _instance_transport(instances)
    monkeypatch.setattr(vast, "_open_api", transport)
    VastProvider().cancel("dev")
    deletes = [c[1] for c in transport.calls if c[0] == "DELETE"]
    assert deletes == ["https://console.vast.ai/api/v0/instances/12/"]

    transport2 = _instance_transport([instances[0]])
    monkeypatch.setattr(vast, "_open_api", transport2)
    VastProvider().cancel("dev")
    out = capsys.readouterr().out
    assert "not found" in out
    assert not any(c[0] == "DELETE" for c in transport2.calls)


def test_cancel_handles_sanitised_and_truncated_sids(monkeypatch):
    _use_key(monkeypatch)
    long_sid = "a" * 50
    other_long_sid = "a" * 40 + "b" * 10
    long_label = vast._instance_label(long_sid, "RTX 4090")
    other_label = vast._instance_label(other_long_sid, "RTX 4090")
    assert long_label != other_label
    assert len(vast._safe_sid(long_sid)) <= 40
    instances = [
        {"id": 21, "label": "modserve-dev-1-RTX-4090-abc123"},
        {"id": 22, "label": long_label},
        {"id": 23, "label": other_label},
    ]
    transport = _instance_transport(instances)
    monkeypatch.setattr(vast, "_open_api", transport)
    provider = VastProvider()
    provider.cancel("dev/1")
    provider.cancel(long_sid)
    deletes = [c[1] for c in transport.calls if c[0] == "DELETE"]
    assert deletes == [
        "https://console.vast.ai/api/v0/instances/21/",
        "https://console.vast.ai/api/v0/instances/22/",
    ]
    # Same 40-character prefix must not select the other session's instance.
    transport2 = _instance_transport([{"id": 23, "label": other_label}])
    monkeypatch.setattr(vast, "_open_api", transport2)
    provider.cancel(long_sid)
    assert not any(c[0] == "DELETE" for c in transport2.calls)


def test_cancel_and_open_refuse_ambiguous_sid(monkeypatch, capsys):
    _use_key(monkeypatch)
    instances = [
        {"id": 31, "label": "modserve-dev-1-RTX-4090-abc123"},
        {"id": 32, "label": "modserve-dev-1-H100-def456"},
    ]
    transport = _instance_transport(instances)
    monkeypatch.setattr(vast, "_open_api", transport)
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    provider = VastProvider()
    provider.cancel("dev/1")
    provider.open("dev/1")
    assert not any(c[0] == "DELETE" for c in transport.calls)
    assert opened == []
    out = capsys.readouterr().out
    assert out.count("Multiple Vast.ai instances match") == 2


def test_cancel_and_open_do_not_report_not_found_when_listing_fails(monkeypatch, capsys):
    _use_key(monkeypatch)
    transport = _Transport({
        ("GET", "/api/v1/instances/"): lambda req: _http_error(req, 500, "server_error", "listing broke"),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    provider = VastProvider()
    provider.cancel("someone")
    provider.open("someone")
    out = capsys.readouterr().out
    assert "not found" not in out
    assert out.count("listing broke") == 2


def test_vast_provider_registered_and_tui_integration(monkeypatch, tmp_path):
    from src.tui import state

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    st = state.get_provider_status("vast")
    assert st.cli_found is True and st.needs_cli is False and st.ready is False

    monkeypatch.setenv("VAST_API_KEY", "vast-key")
    st = state.get_provider_status("vast")
    assert st.ready is True and st.badge == "[vast: OK]"
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    from src.providers import save_provider_config

    save_provider_config("vast", {"api_key": "cfg-key"})
    assert state.get_provider_status("vast").ready is True

    argv = state.build_run_argv("vast", "org/model", image="me/custom:latest")
    assert "--image" in argv and argv[argv.index("--image") + 1] == "me/custom:latest"
    assert state.preset_image({"model_id": "org/model"}, provider_name="vast") != ""

    provider = PROVIDERS["vast"]
    assert isinstance(provider, VastProvider)
    assert provider.info.uses_docker_image is True
    assert provider.info.external_runner is True
    assert provider.info.requires_cli is False
    assert provider.info.supports_deploy is False and provider.info.supports_extend is False
    assert provider.info.requires_endpoint_api_key is True
    assert provider.info.account_key_in_config is True
    assert provider.normalize_gpu("rtx 4090") == "RTX 4090"
    assert provider.normalize_gpu("A100 80GB") == "A100-80GB"
    assert provider.normalize_gpu("H100 80GB") == "H100"
    with pytest.raises(ValueError, match="not supported on Vast.ai"):
        provider.normalize_gpu("T4")


def test_cost_estimate_interface_preserves_existing_displays_and_marks_unknown():
    from src.providers import default_cost_estimate, provider_cost_estimate

    class _Info:
        def __init__(self, cost_unit, tiers):
            self.cost_unit = cost_unit
            self.gpu_tiers = tiers
            self.external_runner = False

    class _Prov:
        def __init__(self, cost_unit, tiers, quota=None):
            self.info = _Info(cost_unit, tiers)
            self._quota = quota

        def cached_quota(self):
            return self._quota

    modal = _Prov("usd", {"T4": {"cost_per_hour": 0.59}})
    assert format_cost_estimate(provider_cost_estimate(modal, "T4", 3600)) == "$0.59/h ($0.59 max)"
    ext = _Prov("usd", {"RTX 4090": {"cost_per_hour": 0.44}})
    ext.info.external_runner = True
    ext_text = format_cost_estimate(provider_cost_estimate(ext, "RTX 4090", 3600))
    assert ext_text == "$0.44/h (total unknown)"  # storage unknown, not assumed zero
    colab = _Prov("cu", {"T4": {"cu_per_hour": 1.5}})
    assert format_cost_estimate(provider_cost_estimate(colab, "T4", 7200)) == "~1.5 CU/h (~3.0 CU est.)"
    kaggle = _Prov("free", {"T4": {}}, quota={"remaining": 12.5})
    assert format_cost_estimate(provider_cost_estimate(kaggle, "T4", 7200)) == "free · up to 2h of 12.5h GPU left"

    # Unknown is None, never zero; renderer says unknown instead of $0.
    unknown = _Prov("usd", {"T4": {}})
    est = default_cost_estimate(unknown, "T4", 3600)
    assert est.gpu_per_hour is None and est.total_session is None
    assert "unknown" in format_cost_estimate(est)
    combined = format_cost_estimate(CostEstimate(unit="usd", hourly_total=0.42, storage_per_hour=0.05,
                                                gpu_per_hour=0.37, transfer_one_off=0.2, total_session=0.62))
    assert "$0.37/h GPU + $0.05/h storage +$0.20 transfer ($0.62 max)" == combined


def test_vast_estimate_cost_and_tui_format_uses_live_offer(monkeypatch):
    _use_key(monkeypatch)
    provider = VastProvider()
    offers = [_offer(id=1, dph_total=0.44, inet_down_cost=0.01,
                     search={"gpuCostPerHour": 0.40, "diskHour": 0.04, "totalHour": 0.44})]
    monkeypatch.setattr(vast, "_open_api", _Transport({
        ("POST", "/api/v0/bundles"): lambda req: _Response({"offers": offers}),
    }))
    provider.refresh_catalog()
    est = provider.estimate_cost("RTX 4090", 3600, model_size_gb=20.0)
    text = format_cost_estimate(est)
    assert "$0.40/h GPU" in text and "$0.04/h storage" in text
    assert "transfer" in text and "max)" in text
    assert est.total_session == pytest.approx(0.44 * (3600 + 20 * 8000 / 1000) / 3600 + 20 * 0.01)

    from src.tui import state

    monkeypatch.setitem(state.PROVIDERS, "vast", provider)
    rendered = state.estimate_preset_cost("vast", "RTX 4090", "1h", model_size_gb=20.0)
    assert rendered == text


def test_estimate_marks_total_excluding_upload_bandwidth():
    paid = _offer(inet_up_cost=0.02)
    paid_est = estimate_offer_cost(paid, timeout_secs=3600, model_size_gb=20.0)
    assert paid_est.total_session is not None
    assert paid_est.excludes_upload is True
    text = format_cost_estimate(paid_est)
    assert "excluding upload bandwidth" in text
    assert f"(${paid_est.total_session:.2f} max)" in text  # total stays exact; label says upload excluded

    free = _offer(inet_up_cost=0.0)
    free_est = estimate_offer_cost(free, timeout_secs=3600, model_size_gb=20.0)
    assert free_est.excludes_upload is False
    assert "excluding upload" not in format_cost_estimate(free_est)

    unknown = estimate_offer_cost(_offer(), timeout_secs=3600, model_size_gb=20.0)
    assert unknown.excludes_upload is True


def test_catalog_prices_only_use_offers_run_would_accept(monkeypatch, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    offers = [
        _offer(id=1, gpu_name="RTX 4090", dph_total=0.20, verified=False, verification="unverified"),
        _offer(id=2, gpu_name="RTX 4090", dph_total=0.25, rentable=False),
        _offer(id=3, gpu_name="RTX 4090", dph_total=0.28, reliability=0.50),
        _offer(id=4, gpu_name="RTX 4090", dph_total=0.30, direct_port_count=0),
        _offer(id=5, gpu_name="RTX 4090", dph_total=0.32, cuda_max_good=12.0),
        _offer(id=6, gpu_name="RTX 4090", dph_total=0.35, disk_space=10.0),
        _offer(id=7, gpu_name="RTX 4090", dph_total=0.44),
    ]
    monkeypatch.setattr(vast, "_open_api", _Transport({
        ("POST", "/api/v0/bundles"): lambda req: _Response({"offers": offers}),
    }))
    provider = VastProvider()
    provider.refresh_catalog()
    assert provider.info.gpu_tiers["RTX 4090"]["cost_per_hour"] == pytest.approx(0.44)


def test_non_finite_and_unknown_prices_never_pass_ceiling(monkeypatch):
    from src.providers import configured_max_price, default_cost_estimate, price_problem_for, selection_tiers_for
    from src.sizing import tier_cost, tier_price

    _use_key(monkeypatch)
    for raw in ("nan", "inf", "-inf", "1e400", "0", "-1"):
        with pytest.raises(ValueError, match="Invalid max price"):
            configured_max_price("vast", raw)
    with pytest.raises(ValueError):
        VastProvider().max_price_limit(24, "nan")
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            select_offers([_offer()], OfferRequirements(required_vram_gb=20.0, max_price=bad))

    tiers = {
        "RTX 4090": {"vram": 24, "cost_per_hour": 0.40, "available": True},
        "Unknown": {"vram": 24, "available": True},
        "Nan": {"vram": 24, "cost_per_hour": float("nan"), "available": True},
        "Inf": {"vram": 24, "cost_per_hour": float("inf"), "available": True},
    }
    allowed = selection_tiers_for(tiers, "vast", "")
    assert set(allowed) == {"RTX 4090"}
    for name in ("Unknown", "Nan", "Inf"):
        assert price_problem_for(name, tiers, "vast") != ""

    for bad_offer in (
        _offer(id=99, dph_total=float("nan")),
        _offer(id=98, dph_total=float("nan"), search={}),
        _offer(id=97, dph_total=-0.10),
    ):
        assert select_offers(
            [bad_offer],
            OfferRequirements(required_vram_gb=20.0, model_size_gb=20.0),
        ) == []
    assert tier_cost({"cost_per_hour": float("nan")}) == float("inf")
    assert tier_price({"cost_per_hour": float("inf")}) == "price unknown"
    provider = SimpleNamespace(info=SimpleNamespace(cost_unit="usd", gpu_tiers={"T4": {"cost_per_hour": float("nan")}}, external_runner=False))
    assert default_cost_estimate(provider, "T4", 3600).gpu_per_hour is None


def test_health_failure_destroy_failure_keeps_tracking_and_retries(monkeypatch, tmp_path, capsys):
    calls: list[str] = []

    def rent(k, offer_id, payload):
        calls.append(str(offer_id))
        return {"success": True, "new_contract": 701}

    provider, _key, _created, _destroyed = _run_setup(
        monkeypatch, tmp_path,
        offers=[_offer(id=1001, machine_id=55), _offer(id=1002, machine_id=66)],
        rent_fn=rent, wait_fn=lambda *a, **k: (False, "", "timeout"),
    )
    attempts: list[str] = []

    def failing_destroy(k, instance_id):
        attempts.append(str(instance_id))
        raise VastError("destroy failed", status=503)

    monkeypatch.setattr(vast, "destroy_instance", failing_destroy)
    monkeypatch.setattr(vast.time, "sleep", lambda seconds: None)
    code = provider.run(_config(timeout_secs=0))
    assert code == 1
    assert calls == ["1001"]  # never rents another instance while the first is untracked
    assert len(attempts) >= 6 and set(attempts) == {"701"}  # immediate retries + finally retry, same instance
    out = capsys.readouterr().out
    assert "701" in out and "cancel --provider vast --session 701" in out


def test_ambiguous_create_recovers_by_label_for_invalid_json_and_missing_id(monkeypatch, tmp_path):
    _use_key(monkeypatch)
    label = "modserve-s1-rtx-4090-abc123"
    for put_route in (
        lambda req: _TextResponse("not json", status=200),
        lambda req: _Response({"success": True}),  # 200 without new_contract
    ):
        transport = _Transport({
            ("PUT", "/api/v0/asks/1001"): put_route,
            ("GET", "/api/v1/instances"): lambda req: _Response({
                "instances": [{"id": 888, "label": label}], "next_token": None,
            }),
        })
        monkeypatch.setattr(vast, "_open_api", transport)
        data = vast._create_instance_with_recovery("vast-secret-key", 1001, {"image": "i"}, label)
        assert data["new_contract"] == 888


def test_ambiguous_create_slow_listing_recovers_and_unresolved_reports_label(monkeypatch):
    _use_key(monkeypatch)
    label = "modserve-s1-rtx-4090-slow"
    list_calls = {"n": 0}

    def slow_listing(req):
        list_calls["n"] += 1
        if list_calls["n"] == 1:
            return _http_error(req, 500, "server_error", "temporary")
        return _Response({"instances": [{"id": 777, "label": label}], "next_token": None})

    transport = _Transport({
        ("PUT", "/api/v0/asks/1001"): lambda req: _Response({"success": True}),
        ("GET", "/api/v1/instances"): slow_listing,
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    monkeypatch.setattr(vast.time, "sleep", lambda seconds: None)
    data = vast._create_instance_with_recovery("vast-secret-key", 1001, {"image": "i"}, label)
    assert data["new_contract"] == 777
    assert list_calls["n"] == 2

    monkeypatch.setattr(vast, "CREATE_RECOVERY_SECONDS", 0)
    transport = _Transport({
        ("PUT", "/api/v0/asks/1001"): lambda req: _Response({"success": True}),
        ("GET", "/api/v1/instances"): lambda req: _Response({"instances": [], "next_token": None}),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    with pytest.raises(VastError) as caught:
        vast._create_instance_with_recovery("vast-secret-key", 1001, {"image": "i"}, label)
    message = str(caught.value)
    assert label in message
    assert "modserve cancel --provider vast --session" in message


def test_ambiguous_create_slow_listing_past_deadline_still_recovers(monkeypatch):
    _use_key(monkeypatch)
    label = "modserve-s1-rtx-4090-slow"
    clock = [0.0]

    def slow_clock():
        clock[0] += 30.0
        return clock[0]

    calls = {"n": 0}

    def listing(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Response({"instances": [], "next_token": None})
        return _Response({"instances": [{"id": 778, "label": label}], "next_token": None})

    transport = _Transport({
        ("PUT", "/api/v0/asks/1001"): lambda req: _Response({"success": True}),
        ("GET", "/api/v1/instances"): listing,
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    monkeypatch.setattr(vast.time, "time", slow_clock)
    monkeypatch.setattr(vast.time, "sleep", lambda seconds: None)
    data = vast._create_instance_with_recovery("vast-secret-key", 1001, {"image": "i"}, label)
    assert data["new_contract"] == 778 and calls["n"] == 2


def test_run_uses_and_destroys_recovered_ambiguous_create(monkeypatch, tmp_path):
    provider, _key, created, destroyed = _run_setup(
        monkeypatch, tmp_path, rent_fn=lambda k, offer_id, payload: {"success": True},
    )
    monkeypatch.setattr(vast, "_find_instance_by_label", lambda k, label: {"id": 901})
    code = provider.run(_config(timeout_secs=0))
    assert code == 0
    assert created and destroyed == ["901"]


def test_run_aborts_before_rent_on_signal_during_search(monkeypatch, tmp_path):
    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path)

    def search_then_signal(k, payload):
        os.kill(os.getpid(), signal.SIGTERM)
        return [_offer()]

    monkeypatch.setattr(vast, "search_offers", search_then_signal)
    code = provider.run(_config(timeout_secs=10))
    assert code == 143
    assert created == [] and destroyed == []


def test_run_aborts_before_rent_on_signal_during_confirmation(monkeypatch, tmp_path):
    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path)

    def input_then_signal(prompt=""):
        os.kill(os.getpid(), signal.SIGTERM)
        return "y"

    monkeypatch.setattr("builtins.input", input_then_signal)
    code = provider.run(_config(timeout_secs=10, yes=False))
    assert code == 143
    assert created == [] and destroyed == []


def test_run_detects_dead_llama_server_by_polling_health(monkeypatch, tmp_path, capsys):
    provider, _key, _created, destroyed = _run_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(vast, "SESSION_HEALTH_POLL_SECONDS", 0)
    monkeypatch.setattr(vast, "SESSION_POLL_SECONDS", 0)
    checks = []
    monkeypatch.setattr(vast, "_health_ok", lambda url, key: (checks.append(1), False)[1])
    code = provider.run(_config(timeout_secs=1))
    assert code == 1
    assert destroyed == ["701"]
    assert len(checks) == vast.SESSION_HEALTH_FAILURE_LIMIT == 3
    assert "llama-server" in capsys.readouterr().out


def test_single_health_failure_does_not_destroy_ready_session(monkeypatch, tmp_path):
    provider, _key, _created, destroyed = _run_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(vast, "SESSION_HEALTH_POLL_SECONDS", 0)
    monkeypatch.setattr(vast, "SESSION_POLL_SECONDS", 0)
    clock = [0.0]

    def fake_time():
        clock[0] += 0.01
        return clock[0]

    monkeypatch.setattr(vast.time, "time", fake_time)
    monkeypatch.setattr(vast.time, "sleep", lambda seconds: None)
    results = iter([False, True])
    seen = []

    def health(url, key):
        ok = next(results, True)
        seen.append(ok)
        return ok

    monkeypatch.setattr(vast, "_health_ok", health)
    code = provider.run(_config(timeout_secs=1))
    assert code == 0
    assert destroyed == ["701"]
    assert seen[:2] == [False, True] and seen.count(False) == 1


@pytest.mark.parametrize("provider_name", ["vast", "runpod"])
def test_cli_external_run_prints_generated_key_and_passes_capacity_wait(monkeypatch, tmp_path, capsys, provider_name):
    import src.cli as cli

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("MODSERVE_IMAGE", raising=False)
    ran: list[object] = []

    class StubProvider:
        def __init__(self):
            self.info = SimpleNamespace(
                name=provider_name,
                display_name=provider_name.title(),
                external_runner=True,
                uses_docker_image=True,
                cost_unit="usd",
                cheapest_gpu=True,
                requires_endpoint_api_key=True,
                account_key_in_config=True,
                confirm_in_run=True,
                supports_gpu_fallback=provider_name == "runpod",
                gpu_tiers={"RTX 4090": {"vram": 24, "rank": 4, "cost_per_hour": 0.40, "available": True}},
            )

        def ensure_auth(self):
            return True

        def normalize_gpu(self, gpu):
            return gpu

        def refresh_catalog(self):
            return []

        def price_problem(self, gpu, max_price=""):
            return ""

        def selection_tiers(self, max_price="", *, only_available=True):
            return dict(self.info.gpu_tiers)

        def run(self, config, keep_alive=False):
            ran.append(config)
            return 0

    stub = StubProvider()
    monkeypatch.setattr(cli, "_resolve_provider", lambda args: stub)
    monkeypatch.setitem(PROVIDERS, provider_name, stub)
    monkeypatch.setattr(cli, "_with_default_file", lambda sel, tok: sel)
    monkeypatch.setattr(cli, "_apply_docker_image", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_preflight", lambda *a: None)
    monkeypatch.setattr(cli, "print_model_estimate", lambda *a, **k: {"params_b": 4.0, "file_size_gb": 3.0, "dims": None})
    monkeypatch.setattr(cli, "_warn_new_arch", lambda *a: None)
    monkeypatch.setattr(cli, "_apply_kv_profile", lambda *a: None)
    monkeypatch.setattr(cli, "resolve_gpu_tier", lambda *a, **k: ("RTX 4090", "q8_0"))
    monkeypatch.setattr(cli, "_print_fit_breakdown", lambda *a: None)
    monkeypatch.setattr(cli, "_fallback_gpus", lambda *a, **k: ())
    args = SimpleNamespace(
        provider=provider_name, gguf_model="org/model", hf_token="", gpu="", cpu=False,
        timeout="1h", image="", engine="", engine_cmd="", dflash_model="", ctx_size=8192,
        force=False, cache_type_k="q8_0", cache_type_v="q8_0", kv_profile="auto",
        batch_size=8192, ubatch_size=2048, spec_type="ngram-mod", spec_draft_n_max=7,
        extra_args="", port=8080, session="s1", suffix="", api_key="", yes=True,
        keep_alive=False, max_price="", capacity_wait="2m", fallback_gpu="", ignore_sleep=False,
        sift=True,
    )
    cli.cmd_run(args)
    out = capsys.readouterr().out
    match = re.search(r"Generated an API key for this endpoint: (\S+)", out)
    assert match and len(match.group(1)) >= 20
    assert len(ran) == 1
    assert ran[0].api_key == match.group(1)
    assert ran[0].capacity_wait == 120


def test_cmd_up_prints_generated_endpoint_key(monkeypatch, tmp_path, capsys):
    import argparse

    import src.cli as cli

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("MODSERVE_BASE_URL", raising=False)
    monkeypatch.delenv("MODSERVE_API_KEY", raising=False)
    monkeypatch.setattr(cli, "cmd_run", lambda run_args: None)
    monkeypatch.setattr(cli, "get_running_session", lambda sid: None)
    args = argparse.Namespace(
        project_dir=str(tmp_path), provider="vast", model="org/m", gpu="RTX 4090",
        timeout="1h", agent="none", session="s1", reuse=False, yes=True,
        keep=False, stop=False, no_wrap=False,
    )
    cli.cmd_up(args)
    out = capsys.readouterr().out
    match = re.search(r"Generated an API key for this endpoint: (\S+)", out)
    assert match and len(match.group(1)) >= 20


def test_tui_fallback_controls_follow_provider_capability(monkeypatch, tmp_path):
    import asyncio

    from src.tui.app import ModserveApp, SettingsScreen

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(ModserveApp, "action_load_trending", lambda self, silent=False: None)
    monkeypatch.setattr(ModserveApp, "refresh_balances", lambda self, **kw: None)

    async def _run():
        app = ModserveApp()
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            app.push_screen(SettingsScreen("colab"))
            await pilot.pause(0.1)
            # Colab keeps its existing controls; RunPod gets them because it has the capability.
            assert len(app.screen.query("#colab-fallback-mode")) == 1
            assert len(app.screen.query("#runpod-fallback-mode")) == 1
            assert len(app.screen.query("#vast-fallback-mode")) == 0

    asyncio.run(_run())


def test_catalog_refresh_keeps_16gb_gpu(monkeypatch):
    _use_key(monkeypatch)
    provider = VastProvider()
    offer = _offer(
        id=1, gpu_name="RTX 4060 Ti", gpu_ram=16384, dph_total=0.25,
        search={"gpuCostPerHour": 0.20, "diskHour": 0.05, "totalHour": 0.25},
    )
    offers = [offer]
    transport = _Transport({
        ("POST", "/api/v0/bundles"): lambda req: _Response({"offers": offers}),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    provider.refresh_catalog()
    assert provider.info.gpu_tiers["RTX 4060 Ti"]["cost_per_hour"] == pytest.approx(0.25)


def test_run_unknown_model_size_accepts_requested_tier(monkeypatch, tmp_path):
    provider, _key, created, destroyed = _run_setup(monkeypatch, tmp_path)
    code = provider.run(_config(required_vram_gb=0.0, file_size_gb=None, gpu_tier="RTX 4090", timeout_secs=0))
    assert code == 0
    assert created and destroyed == ["701"]


def test_destroy_instance_treats_success_false_as_failure(monkeypatch, tmp_path):
    key = _use_key(monkeypatch, "vast-secret-key")
    transport = _Transport({
        ("DELETE", "/api/v0/instances/9/"): lambda req: _Response({
            "success": False, "error": "not_authorized", "msg": "cannot destroy",
        }),
    })
    monkeypatch.setattr(vast, "_open_api", transport)
    with pytest.raises(VastError) as caught:
        vast.destroy_instance(key, 9)
    assert caught.value.status == 200
    assert "cannot destroy" in str(caught.value)
    assert key not in str(caught.value)

    local_sessions.save_local_session("s1", {"provider": "vast", "instance_id": "9"})
    VastProvider().cancel("s1")
    assert local_sessions.load_local_sessions()["s1"]["instance_id"] == "9"


def test_estimate_cost_honours_requested_disk_gb(monkeypatch, tmp_path):
    _use_key(monkeypatch)
    provider = VastProvider()
    offer = _offer(
        id=1, dph_total=0.44,
        search={"gpuCostPerHour": 0.40, "diskHour": 0.04, "totalHour": 0.44},
    )
    offers = [offer]
    transport = _Transport({("POST", "/api/v0/bundles"): lambda req: _Response({"offers": offers})})
    monkeypatch.setattr(vast, "_open_api", transport)
    provider.refresh_catalog()
    same = provider.estimate_cost("RTX 4090", 3600, model_size_gb=0.0)
    assert same.storage_per_hour == pytest.approx(0.04)
    assert same.hourly_total == pytest.approx(0.44)
    bigger = provider.estimate_cost("RTX 4090", 3600, disk_gb=100, model_size_gb=0.0)
    assert bigger.gpu_per_hour == pytest.approx(0.40)
    assert bigger.storage_per_hour == pytest.approx(0.08)
    assert bigger.hourly_total == pytest.approx(0.48)
    assert bigger.total_session == pytest.approx(0.48)
    smaller = provider.estimate_cost("RTX 4090", 3600, disk_gb=25, model_size_gb=0.0)
    assert smaller.storage_per_hour == pytest.approx(0.02)
    assert smaller.hourly_total == pytest.approx(0.42)
    priced_with_rate = _offer(
        storage_cost=0.15, dph_total=0.44,
        search={"gpuCostPerHour": 0.40, "diskHour": 0.04, "totalHour": 0.44},
    )
    from_rate = estimate_offer_cost(priced_with_rate, timeout_secs=3600, disk_gb=73, model_size_gb=0.0)
    expected_storage = 0.15 * 73 / 720
    assert from_rate.storage_per_hour == pytest.approx(expected_storage)
    assert from_rate.hourly_total == pytest.approx(0.44 - 0.04 + expected_storage)


def test_final_destroy_failure_returns_nonzero_and_keeps_local_record(monkeypatch, tmp_path, capsys):
    provider, _key, _created, _destroyed = _run_setup(monkeypatch, tmp_path)
    attempts: list[str] = []

    def fail(k, instance_id):
        attempts.append(str(instance_id))
        raise VastError("destroy failed", status=503)

    monkeypatch.setattr(vast, "destroy_instance", fail)
    monkeypatch.setattr(vast.time, "sleep", lambda seconds: None)
    code = provider.run(_config(timeout_secs=0))
    assert code == 1
    assert attempts == ["701", "701", "701"]
    assert local_sessions.load_local_sessions()["s1"]["instance_id"] == "701"
    out = capsys.readouterr().out
    assert "may still be running" in out


def test_onstart_marker_and_errors_reach_container_log(monkeypatch, tmp_path):
    _use_key(monkeypatch)
    onstart = vast.build_onstart(["llama-server", "--port", "8080"], port=8080, timeout_secs=3600)
    assert "/proc/1/fd/1" in onstart
    bindir = tmp_path / "bin"
    bindir.mkdir()

    def stub(name: str, body: str) -> None:
        path = bindir / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)

    stub("curl", """out=""
prev=""
for a in "$@"; do
  if [ "$prev" = "-o" ]; then out="$a"; fi
  prev="$a"
done
if [ -n "$out" ]; then
  cat > "$out" <<'CLOUDFLARED'
#!/bin/sh
echo "INF tunnel https://fast-blue-cat.trycloudflare.com"
CLOUDFLARED
  exit 0
fi
exit 0
""")
    stub("llama-server", """echo "loading model"
echo "error: CUDA out of memory using $LLAMA_API_KEY, $HF_TOKEN, $CONTAINER_API_KEY and $SHORT_API_KEY"
exit 1
""")
    stub("sha256sum", "cat >/dev/null\nexit 0\n")
    stub("sleep", "exec /bin/sleep 0.01\n")
    script_path = tmp_path / "onstart.sh"
    script_path.write_text(onstart)
    container_log = tmp_path / "container.log"
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env.get('PATH', '')}"
    env["TMPDIR"] = str(tmp_path)
    env["MODSERVE_LOG"] = str(container_log)
    env["LLAMA_API_KEY"] = "endpoint-secret"
    env["HF_TOKEN"] = "hf-secret-token"
    env["CONTAINER_API_KEY"] = "container-secret"
    env["SHORT_API_KEY"] = "zq9"
    result = subprocess.run(
        ["/bin/sh", str(script_path)], env=env, cwd=tmp_path,
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    text = container_log.read_text()
    assert "MODSERVE_TUNNEL=https://fast-blue-cat.trycloudflare.com" in text
    assert "CUDA out of memory" in text
    assert "***" in text
    combined = text + result.stdout + result.stderr
    for secret in ("endpoint-secret", "hf-secret-token", "container-secret", "zq9"):
        assert secret not in combined
    assert "MODSERVE_TUNNEL=https://fast-blue-cat.trycloudflare.com" in result.stdout


def test_live_api_shapes(monkeypatch):
    """Quirks seen on the real API: 16380 MB "16 GB" cards, modded 48 GB 4090s, null instances, credit-only funds."""
    req = OfferRequirements(required_vram_gb=0.0, model_size_gb=None)
    assert select_offers([_offer(gpu_name="RTX 4060 Ti", gpu_ram=16380)], req)
    assert vast.offer_gpu_tier(_offer(gpu_name="RTX 4090", gpu_ram=49140)) == ""
    assert vast._spendable({"balance": 0, "credit": 7.26}) == pytest.approx(7.26)
    monkeypatch.setattr(vast, "_request", lambda *a, **k: {"instances": None})
    with pytest.raises(vast.VastError) as gone:
        vast.show_instance("k", 1)
    assert gone.value.status == 404


def test_request_logs_waits_for_the_uploaded_file(monkeypatch):
    """Vast uploads the log a few seconds after the request: an early 404 is not an empty log."""
    reads = []

    def read(req):
        reads.append(1)
        if len(reads) < 3:
            raise _http_error(req, 404, "not_found", "not uploaded yet")
        return _TextResponse("MODSERVE_LOG")

    monkeypatch.setattr(vast, "_open_api", _Transport({
        ("PUT", "/api/v0/instances/request_logs/9/"): lambda req: _Response({"result_url": "https://logs.example/9.log"}),
        ("GET", "https://logs.example/9.log"): read,
    }))
    monkeypatch.setattr(vast.time, "sleep", lambda _s: None)
    assert vast.request_logs("k", 9) == "MODSERVE_LOG"
    assert len(reads) == 3


def test_empty_tunnel_marker_fails_fast(monkeypatch, capsys):
    """Cloudflare rate-limited the quick tunnel: stop paying for the instance instead of waiting for the timeout."""
    monkeypatch.setattr(vast, "request_logs", lambda _k, _i: "boot\nMODSERVE_TUNNEL=\n")
    monkeypatch.setattr(vast, "show_instance", lambda _k, _i: {"actual_status": "running"})
    ok, url, status = vast._wait_for_ready("k", 1, vast.time.time() + 60, "/health", "key")
    assert (ok, url, status) == (False, "", "no tunnel")
    assert "starting the server" not in capsys.readouterr().out  # no stage is announced for a dead tunnel


def test_print_log_tail_hides_keys_and_noise(monkeypatch, capsys):
    monkeypatch.setattr(vast, "request_logs", lambda *_a, **_k: "Get:1 apt\nerror: boom acct-key ep-key\n")
    vast._print_log_tail("acct-key", 1, "ep-key")
    out = capsys.readouterr().out
    assert "error: boom *** ***" in out
    assert "Get:1" not in out
