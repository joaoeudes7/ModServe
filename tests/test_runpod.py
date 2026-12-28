"""RunPod provider tests. All HTTP is mocked: never calls the real API or creates a billable Pod."""
from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import urllib.error
import webbrowser

import pytest

from src import local_sessions
from src.providers import (
    PROVIDERS,
    TURBO_CUDA_NEWER_IMAGE,
    format_cost_estimate,
    load_provider_config,
    runpod,
    save_provider_config,
)
from src.providers.runpod import RunPodError, RunPodProvider
from conftest import (
    FakeResponse as _Response,
    FakeTransport as _Transport,
    make_session_config as _config,
)


def _http_error(request, code: int, detail: str, headers=None):
    body = json.dumps({"title": "Error", "status": code, "detail": detail}).encode()
    return urllib.error.HTTPError(request.full_url, code, "err", headers or {}, io.BytesIO(body))


def _gpu(gpu_id: str, memory: int, secure=0.44, community=None, availability: str = "HIGH", price=None):
    if price is None:
        price = {"secure": secure, "community": secure if community is None else community}
    return {"id": gpu_id, "memory": memory, "price": price, "availability": availability}


def _catalog_gpus():
    return [
        _gpu("NVIDIA GeForce RTX 3090", 24, 0.60, 0.40),
        _gpu("NVIDIA GeForce RTX 4090", 24, 0.44, 0.31),
        _gpu("NVIDIA GeForce RTX 5090", 32, 1.20, 1.00),
        _gpu("NVIDIA RTX A6000", 48, 1.20, 1.00),
        _gpu("NVIDIA A40", 48, 1.10, 0.90),
        _gpu("NVIDIA L40S", 48, 1.40, 1.20),
        _gpu("NVIDIA A100 80GB PCIe", 80, 2.50, 2.20),
        _gpu("NVIDIA H100 PCIe", 80, 3.50, 3.20),
    ]


@pytest.fixture(autouse=True)
def _isolate_runpod_state(monkeypatch, tmp_path):
    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    for var in (
        "RUNPOD_API_KEY", "MODSERVE_API_KEY", "MODSERVE_ENGINE",
        "MODSERVE_ENGINE_CMD", "MODSERVE_ENGINE_HEALTH", "MODSERVE_IMAGE",
        "MODSERVE_PROVIDER", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    saved = {k: dict(v) for k, v in runpod.RUNPOD_INFO.gpu_tiers.items()}
    runpod._repo_needs_token.cache_clear()
    yield
    runpod.RUNPOD_INFO.gpu_tiers.clear()
    runpod.RUNPOD_INFO.gpu_tiers.update(saved)


def _use_key(monkeypatch, value: str = "rp-secret-key"):
    monkeypatch.setenv("RUNPOD_API_KEY", value)
    return value


def test_request_auth_header_and_error_does_not_leak_key(monkeypatch):
    key = _use_key(monkeypatch, "very-secret-key")
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response(
            {"pods": [], "pagination": {"hasNextPage": False, "nextCursor": None}}
        )
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    assert runpod.list_pods(key) == []
    assert transport.calls[0][0] == "GET"
    assert transport.calls[0][1] == "https://api.runpod.io/v2/pods?limit=1000"
    assert transport.calls[0][2]["authorization"] == f"Bearer {key}"

    def fail(req):
        return _http_error(req, 401, "invalid key")

    monkeypatch.setattr(runpod.urllib.request, "urlopen", _Transport({("GET", "/v2/pods"): fail}))
    with pytest.raises(RunPodError) as caught:
        runpod.list_pods(key)
    assert caught.value.status == 401
    assert "invalid key" in str(caught.value)
    assert key not in str(caught.value)


def test_request_429_honors_retry_after_and_retries(monkeypatch):
    key = _use_key(monkeypatch)
    sleeps = []
    monkeypatch.setattr(runpod.time, "sleep", lambda seconds: sleeps.append(seconds))
    attempts = []

    def route(req):
        attempts.append(req)
        if len(attempts) == 1:
            return _http_error(req, 429, "rate limit exceeded", {"Retry-After": "2"})
        return _Response({"pods": [], "pagination": {"hasNextPage": False, "nextCursor": None}})

    transport = _Transport({("GET", "/v2/pods"): route})
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    assert runpod.list_pods(key) == []
    assert len(attempts) == 2
    assert sleeps == [2.0]


def test_request_429_gives_up_after_retry_cap(monkeypatch):
    key = _use_key(monkeypatch)
    sleeps = []
    monkeypatch.setattr(runpod.time, "sleep", lambda seconds: sleeps.append(seconds))
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _http_error(req, 429, "slow down"),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    with pytest.raises(RunPodError) as caught:
        runpod.list_pods(key)
    assert caught.value.status == 429
    assert len(transport.calls) == runpod.RATE_LIMIT_RETRIES + 1
    assert sleeps == [float(2 ** i) for i in range(runpod.RATE_LIMIT_RETRIES)]


def test_request_429_non_finite_retry_after_falls_back_to_backoff(monkeypatch):
    key = _use_key(monkeypatch)
    sleeps = []
    monkeypatch.setattr(runpod.time, "sleep", lambda seconds: sleeps.append(seconds))
    attempts = []

    def route(req):
        attempts.append(req)
        if len(attempts) == 1:
            return _http_error(req, 429, "rate limit exceeded", {"Retry-After": "inf"})
        return _Response({"pods": [], "pagination": {"hasNextPage": False, "nextCursor": None}})

    transport = _Transport({("GET", "/v2/pods"): route})
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    assert runpod.list_pods(key) == []
    assert len(attempts) == 2
    assert sleeps == [1.0]


def test_signal_during_create_429_retry_aborts_without_creating_pod(monkeypatch):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch, patch_create=False)
    posts = []
    slept = []

    def post(req):
        posts.append(req)
        return _http_error(req, 429, "slow down", {"Retry-After": "10"})

    transport = _Transport({("POST", "/v2/pods"): post})
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)

    def sleep_with_signal(seconds):
        slept.append(seconds)
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(runpod.time, "sleep", sleep_with_signal)
    code = provider.run(_config(timeout_secs=10))
    assert code == 143
    assert len(posts) == 1 and slept == [10.0]
    assert not created and not deleted


def test_create_error_scrubs_endpoint_key_and_hf_token(monkeypatch):
    key = _use_key(monkeypatch, "rp-secret-key")
    monkeypatch.setattr(runpod, "_hf_token_needed", lambda c: True)

    def fail(req):
        return _http_error(req, 400, "bad env endpoint-secret hf-secret rp-secret-key")

    monkeypatch.setattr(runpod.urllib.request, "urlopen", _Transport({("POST", "/v2/pods"): fail}))
    payload = {
        "name": "n",
        "env": {"LLAMA_API_KEY": "endpoint-secret", "HF_TOKEN": "hf-secret"},
    }
    with pytest.raises(RunPodError) as caught:
        runpod.create_pod(key, payload, idempotency_key="n")
    message = str(caught.value)
    assert "endpoint-secret" not in message
    assert "hf-secret" not in message
    assert key not in message
    assert "***" in message


def test_catalog_refresh_prices_capacity_and_max_price_rules(monkeypatch, tmp_path):
    key = _use_key(monkeypatch)
    provider = RunPodProvider()
    gpus = [
        {"id": "NVIDIA GeForce RTX 4090", "memory": 24, "price": {"secure": 0.44, "community": 0.31}, "availability": "HIGH"},
        {"id": "NVIDIA RTX A6000", "memory": 48, "price": {"secure": 1.20, "community": 1.0}, "availability": "MEDIUM"},
        {"id": "NVIDIA A40", "memory": 48, "price": {"secure": 1.10, "community": 0.9}, "availability": "NONE"},
        {"id": "NVIDIA L40S", "memory": 48, "price": {"secure": 1.60, "community": 1.4}, "availability": "LOW"},
        {"id": "NVIDIA H100 PCIe", "memory": 80, "price": {"secure": 3.50, "community": 3.2}, "availability": "HIGH"},
        {"id": "NVIDIA H100 80GB HBM3", "memory": 80, "price": {"secure": 3.00, "community": 2.8}, "availability": "NONE"},
        {"id": "NVIDIA GeForce RTX 5090", "memory": 32, "price": {}, "availability": "HIGH"},
    ]
    transport = _Transport({("GET", "/v2/catalog/gpus"): lambda req: _Response({"gpus": gpus})})
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    refreshed = provider.refresh_catalog()
    assert len(refreshed) == len(gpus)
    assert transport.calls[0][1].startswith("https://api.runpod.io/v2/catalog/gpus?")
    assert "include=AVAILABILITY" in transport.calls[0][1] and "product=POD" in transport.calls[0][1]
    assert transport.calls[0][2]["authorization"] == f"Bearer {key}"

    tiers = provider.info.gpu_tiers
    assert tiers["RTX 4090"]["cost_per_hour"] == pytest.approx(0.44)
    assert tiers["RTX 4090"]["vram"] == 24 and tiers["RTX 4090"]["available"] is True
    assert "RTX 5090" not in tiers  # unknown price is dropped, never zero
    assert tiers["A40"]["available"] is False
    # defaults by GPU VRAM: <=24 $0.80, 32-48 $1.50, 80 $4.00
    assert runpod.default_max_price(24) == 0.80
    assert runpod.default_max_price(32) == 1.50
    assert runpod.default_max_price(48) == 1.50
    assert runpod.default_max_price(80) == 4.00
    assert provider.max_price_limit(24) == pytest.approx(0.80)
    assert provider.max_price_limit(48) == pytest.approx(1.50)
    assert provider.max_price_limit(80) == pytest.approx(4.00)
    allowed = provider.selection_tiers("")
    assert set(allowed) == {"RTX 4090", "RTX A6000", "H100"}
    assert "L40S" not in allowed  # 48GB tier over $1.50 default
    assert "A40" not in allowed  # unavailable
    price_ok = provider.selection_tiers("", only_available=False)
    assert price_ok["A40"]["cost_per_hour"] == 1.10
    assert "L40S" not in price_ok  # over the 48GB default even when unavailable GPUs are kept
    assert provider.price_problem("L40S", "") != ""
    assert provider.price_problem("H100", "") == ""
    assert "L40S" in provider.selection_tiers("2.00")
    assert "A40" not in provider.selection_tiers("2.00")
    assert "L40S" in provider.selection_tiers("2.00", only_available=False)
    assert "A40" in provider.selection_tiers("2.00", only_available=False)
    for bad in ("not-a-price", "-1", "nan", "inf", "-inf", "Infinity"):
        with pytest.raises(ValueError, match="Invalid max price"):
            provider.max_price_limit(24, bad)

    save_provider_config("runpod", {"max_price": "0.50"})
    capped = provider.selection_tiers("")
    assert "RTX 4090" in capped and "RTX A6000" not in capped and "H100" not in capped
    assert provider.max_price_limit(24) == pytest.approx(0.50)
    assert provider.max_price_limit(24, "0.25") == pytest.approx(0.25)
    save_provider_config("runpod", {"max_price": "nan"})
    with pytest.raises(ValueError, match="Invalid max price"):
        provider.max_price_limit(24)
    with pytest.raises(ValueError, match="Invalid max price"):
        provider.selection_tiers("")


def test_catalog_uses_community_price_when_secure_missing(monkeypatch):
    _use_key(monkeypatch)
    provider = RunPodProvider()
    gpus = [
        {"id": "NVIDIA GeForce RTX 4090", "memory": 24, "price": {"community": 0.31}, "availability": "HIGH"},
    ]
    monkeypatch.setattr(runpod, "fetch_catalog", lambda key: gpus)
    provider.refresh_catalog()
    assert provider.info.gpu_tiers["RTX 4090"]["cost_per_hour"] == pytest.approx(0.31)


def test_catalog_refresh_drops_unsupported_gpu_missing_from_catalog(monkeypatch):
    _use_key(monkeypatch)
    provider = RunPodProvider()
    gpus = [_gpu("NVIDIA GeForce RTX 4090", 24, 0.44, 0.31)]
    monkeypatch.setattr(runpod.urllib.request, "urlopen", _Transport({("GET", "/v2/catalog/gpus"): lambda req: _Response({"gpus": gpus})}))
    provider.refresh_catalog()
    assert set(provider.info.gpu_tiers) == {"RTX 4090"}


def test_catalog_refresh_drops_gpu_with_invalid_price_and_errors_when_none_priced(monkeypatch):
    _use_key(monkeypatch)
    provider = RunPodProvider()
    gpus = [
        _gpu("NVIDIA GeForce RTX 4090", 24, 0.44),
        _gpu("NVIDIA GeForce RTX 5090", 32, 0.0),
        _gpu("NVIDIA H100 PCIe", 80, "nan"),
    ]
    monkeypatch.setattr(runpod, "fetch_catalog", lambda key: gpus)
    provider.refresh_catalog()
    assert set(provider.info.gpu_tiers) == {"RTX 4090"}
    monkeypatch.setattr(runpod, "fetch_catalog", lambda key: gpus[1:])
    with pytest.raises(RunPodError, match="no supported GPUs with a price"):
        provider.refresh_catalog()


def test_unknown_price_blocks_selection_and_price_problem():
    provider = RunPodProvider()
    assert provider.selection_tiers("") == {}
    assert "unknown" in provider.price_problem("RTX 4090", "").lower()
    provider.info.gpu_tiers["RTX 4090"] = runpod.machine_tier("RTX 4090", available=True)
    assert provider.selection_tiers("100") == {}
    assert "unknown" in provider.price_problem("RTX 4090", "100").lower()
    provider.info.gpu_tiers["RTX 4090"]["cost_per_hour"] = 0.0
    assert provider.selection_tiers("100") == {}
    assert "unknown" in provider.price_problem("RTX 4090", "100").lower()
    assert provider.price_problem("T4", "100") != ""


def test_hf_token_needed_checks_gated_repo_without_token(monkeypatch):
    class _Info:
        def __init__(self, gated):
            self.gated = gated

    class _FakeHfApi:
        def __init__(self, token=None):
            assert token is False

        def model_info(self, repo, timeout=10):
            return _Info("manual" if repo.startswith("gated/") else False)

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    runpod._repo_needs_token.cache_clear()
    assert runpod._hf_token_needed(_config(model_id="gated/model", gguf_model="gated/model")) is True
    assert runpod._hf_token_needed(_config(model_id="public/model", gguf_model="public/model")) is False
    assert runpod._hf_token_needed(_config(model_id="/local/model", gguf_model="/local/model")) is False


def test_pod_request_security_and_fields(monkeypatch, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setattr(runpod, "_hf_token_needed", lambda c: True)
    config = _config(api_key="endpoint-secret", hf_token="hf-secret", timeout_secs=7200)
    cmd = runpod.build_serve_cmd(config)
    assert "endpoint-secret" not in " ".join(cmd)
    assert "--api-key" not in cmd
    stop_at = runpod.datetime.now(runpod.timezone.utc) + runpod.timedelta(seconds=60)
    payload = runpod.build_pod_request(
        config, image="ghcr.io/ggml-org/llama.cpp:server-cuda", serve_cmd=cmd,
        gpu_id="NVIDIA GeForce RTX 4090", pod_name="modserve-s1-RTX-4090-abc123",
        stop_at=stop_at, disk_gb=60,
    )
    assert payload["name"] == "modserve-s1-RTX-4090-abc123"
    assert payload["image"] == "ghcr.io/ggml-org/llama.cpp:server-cuda"
    assert payload["ports"] == ["8080/http"] and payload["disk"] == 60
    assert payload["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "12.1"}
    assert payload["env"]["LLAMA_API_KEY"] == "endpoint-secret"
    assert payload["env"]["HF_TOKEN"] == "hf-secret"
    assert payload["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert payload["stopAt"].endswith("Z")
    assert payload["entrypoint"][:2] == ["/bin/sh", "-c"]
    assert "endpoint-secret" not in json.dumps(payload["cmd"])
    assert "endpoint-secret" not in json.dumps(payload["entrypoint"])
    assert "hf-secret" not in json.dumps(payload["cmd"])
    assert payload["cmd"] == cmd
    assert "LLAMA_API_KEY" in payload["env"]

    # newer TurboQuant image needs CUDA 12.8 from the core helper
    newer = runpod.build_pod_request(
        config, image=TURBO_CUDA_NEWER_IMAGE, serve_cmd=cmd,
        gpu_id="NVIDIA GeForce RTX 4090", pod_name="modserve-s1-RTX-4090-abc124",
        stop_at=stop_at, disk_gb=60,
    )
    assert newer["gpu"]["minCudaVersion"] == "12.8"

    with pytest.raises(ValueError, match="API key"):
        runpod.build_pod_request(
            _config(api_key=""), image="i", serve_cmd=cmd, gpu_id="g",
            pod_name="n", stop_at=stop_at,
        )


def _install_watchdog_stubs(tmp_path, sleep_body: str):
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    log = tmp_path / "stub.log"
    stubs = {
        "sleep": "#!/bin/sh\n" + sleep_body,
        "runpodctl": (
            '#!/bin/sh\n'
            'printf "runpodctl %s\\n" "$*" >> "$STUB_LOG"\n'
            'exit 1\n'
        ),
        "timeout": (
            '#!/bin/sh\n'
            'shift\n'
            'exec "$@"\n'
        ),
        "curl": (
            '#!/bin/sh\n'
            'printf "curl %s\\n" "$*" >> "$STUB_LOG"\n'
            'exit 1\n'
        ),
    }
    for name, body in stubs.items():
        path = stub_bin / name
        path.write_text(body)
        path.chmod(0o755)
    return stub_bin, log


def _wait_for_path(path, timeout: float = 5.0) -> None:
    import time

    deadline = time.time() + timeout
    while not path.exists() and time.time() < deadline:
        time.sleep(0.02)
    assert path.exists()


def test_watchdog_script_deletes_then_kills_server_child(tmp_path):
    marker = tmp_path / "server-started"
    stub_bin, log = _install_watchdog_stubs(
        tmp_path,
        (
            'printf "sleep %s\\n" "$*" >> "$STUB_LOG"\n'
            'waited=0\n'
            'while [ ! -e "$WAIT_FOR_FILE" ] && [ "$waited" -lt 100 ]; do\n'
            '  /bin/sleep 0.05\n'
            '  waited=$((waited + 1))\n'
            'done\n'
        ),
    )
    env = {
        **os.environ,
        "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
        "RUNPOD_POD_ID": "pod-abc",
        "RUNPOD_API_KEY": "rp-secret",
        "STUB_LOG": str(log),
        "WAIT_FOR_FILE": str(marker),
    }
    server_code = (
        "import pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1]).write_text('started')\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.run(
        [
            "/bin/sh", "-c", runpod.watchdog_script(7200), "sh",
            sys.executable, "-c", server_code, str(marker),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert marker.read_text() == "started"
    assert proc.returncode != 0
    logged = log.read_text()
    assert "sleep 7200" in logged
    assert "runpodctl pod delete pod-abc" in logged
    assert "https://api.runpod.io/v2/pods/pod-abc" in logged
    assert "Bearer rp-secret" in logged
    assert "--connect-timeout 5" in logged and "--max-time 15" in logged


def test_watchdog_signal_forwards_to_server_child(tmp_path):
    import time

    marker = tmp_path / "server-started"
    term = tmp_path / "server-got-term"
    stop_file = tmp_path / "stop-sleep"
    stub_bin, _log = _install_watchdog_stubs(
        tmp_path,
        'while [ ! -e "$STOP_FILE" ]; do /bin/sleep 0.05; done\n',
    )
    env = {
        **os.environ,
        "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
        "RUNPOD_POD_ID": "pod-abc",
        "RUNPOD_API_KEY": "rp-secret",
        "STUB_LOG": str(tmp_path / "stub.log"),
        "STOP_FILE": str(stop_file),
    }
    server_code = (
        "import pathlib, signal, sys, time\n"
        "def on_term(*_):\n"
        "    pathlib.Path(sys.argv[2]).write_text('term')\n"
        "    sys.exit(143)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "pathlib.Path(sys.argv[1]).write_text('started')\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [
            "/bin/sh", "-c", runpod.watchdog_script(7200), "sh",
            sys.executable, "-c", server_code, str(marker), str(term),
        ],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        _wait_for_path(marker)
        time.sleep(0.2)  # let the wrapper install its signal traps
        proc.terminate()
        proc.wait(timeout=5)
        _wait_for_path(term)
        assert proc.returncode == 143
    finally:
        stop_file.write_text("stop")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def test_pod_request_omits_hf_token_when_not_needed(monkeypatch):
    _use_key(monkeypatch)
    monkeypatch.setattr(runpod, "_hf_token_needed", lambda c: False)
    config = _config(api_key="endpoint-secret", hf_token="hf-secret")
    payload = runpod.build_pod_request(
        config, image="i", serve_cmd=["/app/llama-server"], gpu_id="g", pod_name="n",
        stop_at=runpod.datetime.now(runpod.timezone.utc),
    )
    assert "HF_TOKEN" not in payload["env"]
    assert payload["env"]["LLAMA_API_KEY"] == "endpoint-secret"





def test_lost_create_response_looks_up_pod_by_name(monkeypatch):
    _use_key(monkeypatch)
    monkeypatch.setattr(runpod.time, "sleep", lambda s: None)
    name = "modserve-s1-RTX-4090-abc123"
    transport = _Transport({
        ("POST", "/v2/pods"): lambda req: urllib.error.URLError("response lost"),
        ("GET", "/v2/pods"): lambda req: _Response({
            "pods": [{"id": "pod-99", "name": name, "cost": 0.44}],
            "pagination": {"hasNextPage": False, "nextCursor": None},
        }),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    pod = runpod._create_pod_with_recovery("rp-secret-key", {"name": name}, name)
    assert pod["id"] == "pod-99"
    assert [c[0] for c in transport.calls][:2] == ["POST", "GET"]
    assert transport.calls[0][2].get("idempotency-key") == name


def test_lost_create_retries_with_same_idempotency_key(monkeypatch):
    _use_key(monkeypatch)
    monkeypatch.setattr(runpod.time, "sleep", lambda s: None)
    name = "modserve-s1-RTX-4090-abc123"
    posts = []

    def post(req):
        posts.append(req)
        if len(posts) == 1:
            return urllib.error.URLError("response lost")
        return _Response({"id": "pod-77", "name": name, "cost": 0.44}, status=201)

    transport = _Transport({
        ("POST", "/v2/pods"): post,
        ("GET", "/v2/pods"): lambda req: _Response({
            "pods": [], "pagination": {"hasNextPage": False, "nextCursor": None},
        }),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    pod = runpod._create_pod_with_recovery("rp-secret-key", {"name": name}, name)
    assert pod["id"] == "pod-77"
    assert [c[0] for c in transport.calls] == ["POST", "GET", "POST"]
    post_calls = [c for c in transport.calls if c[0] == "POST"]
    assert len(post_calls) == 2
    assert all(c[2].get("idempotency-key") == name for c in post_calls)


def test_lost_create_not_found_raises_with_check_instruction(monkeypatch):
    _use_key(monkeypatch)
    monkeypatch.setattr(runpod.time, "sleep", lambda s: None)
    now = [0.0]

    def tick():
        now[0] += 3.0
        return now[0]

    monkeypatch.setattr(runpod.time, "time", tick)
    transport = _Transport({
        ("POST", "/v2/pods"): lambda req: urllib.error.URLError("response lost"),
        ("GET", "/v2/pods"): lambda req: _Response({"pods": [], "pagination": {"hasNextPage": False, "nextCursor": None}}),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    with pytest.raises(RunPodError) as caught:
        runpod._create_pod_with_recovery("rp-secret-key", {"name": "n"}, "n")
    message = str(caught.value)
    assert "modserve ps" in message and "check" in message.lower()
    assert "modserve cancel --provider runpod --session n" in message
    assert sum(1 for c in transport.calls if c[0] == "POST") == runpod.CREATE_ATTEMPTS


def test_run_recovers_lost_create_response_via_lookup(monkeypatch, capsys):
    provider, _key, _created, deleted = _run_pod_setup(monkeypatch, patch_create=False)
    name = "modserve-s1-RTX-4090-abc123"
    monkeypatch.setattr(runpod, "_pod_name", lambda sid, tier: name)
    transport = _Transport({
        ("POST", "/v2/pods"): lambda req: urllib.error.URLError("response lost"),
        ("GET", "/v2/pods"): lambda req: _Response({
            "pods": [{"id": "pod-9", "name": name, "cost": 0.44}],
            "pagination": {"hasNextPage": False, "nextCursor": None},
        }),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    code = provider.run(_config(timeout_secs=1))
    assert code == 0
    assert deleted == ["pod-9"]
    posts = [c for c in transport.calls if c[0] == "POST"]
    assert len(posts) == 1 and posts[0][2].get("idempotency-key") == name


def _run_pod_setup(
    monkeypatch,
    *,
    health=(True, "RUNNING"),
    health_fn=None,
    create=None,
    delete=None,
    cost=0.44,
    gpus=None,
    serve_cmd=True,
    patch_create=True,
):
    key = _use_key(monkeypatch)
    provider = RunPodProvider()
    catalog = _catalog_gpus() if gpus is None else gpus
    monkeypatch.setattr(runpod, "fetch_catalog", lambda k: catalog)
    provider.refresh_catalog()
    if serve_cmd:
        monkeypatch.setattr(runpod, "build_serve_cmd", lambda c: ["/app/llama-server"])
    created: list[dict] = []
    deleted: list[str] = []

    def default_create(k, payload, idempotency_key=""):
        created.append(payload)
        pod = {"id": "pod-1", "name": payload.get("name"), "status": "PROVISIONING"}
        if cost is not None:
            pod["cost"] = cost
        return pod

    def default_delete(k, pod_id):
        deleted.append(pod_id)
        return True

    if patch_create:
        monkeypatch.setattr(runpod, "create_pod", create or default_create)
    monkeypatch.setattr(runpod, "delete_pod", delete or default_delete)
    if health_fn is not None:
        monkeypatch.setattr(runpod, "_wait_for_health", health_fn)
    else:
        monkeypatch.setattr(runpod, "_wait_for_health", lambda *a, **k: health)
    return provider, key, created, deleted


def test_run_creates_pod_persists_id_and_deletes_on_success(monkeypatch, capsys):
    provider, key, created, deleted = _run_pod_setup(monkeypatch, cost=0.61)
    saved: list[tuple[str, dict]] = []
    original_save = local_sessions.save_local_session
    monkeypatch.setattr(
        local_sessions,
        "save_local_session",
        lambda sid, rec: (saved.append((sid, dict(rec))), original_save(sid, rec)),
    )

    code = provider.run(_config(timeout_secs=1))
    assert code == 0
    assert created and created[0]["env"]["LLAMA_API_KEY"] == "endpoint-secret"
    assert created[0]["gpu"]["id"] == "NVIDIA GeForce RTX 4090"
    assert created[0]["gpu"]["minCudaVersion"] == "12.1"
    assert saved and saved[0][1]["pod_id"] == "pod-1"
    assert saved[0][1]["hourly_cost"] == pytest.approx(0.61)  # actual Pod rate, not catalog 0.44
    assert deleted == ["pod-1"]
    out = capsys.readouterr().out
    assert "https://pod-1-8080.proxy.runpod.net" in out
    assert "endpoint-secret" not in out and key not in out
    assert local_sessions.load_local_sessions() == {}


def test_run_returns_nonzero_when_pod_delete_fails(monkeypatch, capsys):
    def fail_delete(k, pod_id):
        raise RunPodError("delete failed", status=503)

    provider, _key, created, _deleted = _run_pod_setup(monkeypatch, delete=fail_delete)
    now = [1000.0]
    monkeypatch.setattr(runpod.time, "time", lambda: now[0])
    monkeypatch.setattr(runpod.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    code = provider.run(_config(timeout_secs=1))
    assert code == 1
    assert created
    out = capsys.readouterr().out
    assert "may still be running" in out and "modserve cancel --provider runpod --session pod-1" in out
    assert local_sessions.load_local_sessions()["s1"]["pod_id"] == "pod-1"


def test_run_deletes_pod_on_health_timeout(monkeypatch):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch, health=(False, "timeout"))
    assert provider.run(_config(timeout_secs=10)) == 1
    assert created and deleted == ["pod-1"]


def test_run_deletes_pod_on_wait_error_and_signal_handlers_restored(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    provider, _key, created, deleted = _run_pod_setup(monkeypatch, health_fn=boom)
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    with pytest.raises(RuntimeError, match="boom"):
        provider.run(_config(timeout_secs=10))
    assert created and deleted == ["pod-1"]
    assert {s: signal.getsignal(s) for s in before} == before


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_run_deletes_pod_on_signals(monkeypatch, sig):
    def raise_signal(*args, **kwargs):
        os.kill(os.getpid(), sig)
        return True, "RUNNING"

    provider, _key, created, deleted = _run_pod_setup(monkeypatch, health_fn=raise_signal)
    code = provider.run(_config(timeout_secs=10))
    assert code == (0 if sig == signal.SIGINT else 143)
    assert created and deleted == ["pod-1"]


def test_run_signal_during_create_deletes_after_create(monkeypatch):
    def create_then_signal(k, payload, idempotency_key=""):
        os.kill(os.getpid(), signal.SIGTERM)
        return {"id": "pod-2", "name": payload.get("name"), "cost": 0.44}

    provider, _key, created, deleted = _run_pod_setup(monkeypatch, create=create_then_signal, health_fn=lambda *a, **k: (True, "RUNNING"))
    code = provider.run(_config(timeout_secs=10))
    assert code == 143
    assert deleted == ["pod-2"]


def test_signal_during_lost_create_recovery_prints_pod_name_and_cancel(monkeypatch, capsys):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch, patch_create=False)
    name = "modserve-s1-RTX-4090-abc123"
    monkeypatch.setattr(runpod, "_pod_name", lambda sid, tier: name)
    now = [0.0]

    def tick():
        now[0] += 3.0
        return now[0]

    monkeypatch.setattr(runpod.time, "time", tick)
    monkeypatch.setattr(runpod.time, "sleep", lambda s: None)
    signaled = [False]

    def post(req):
        if not signaled[0]:
            signaled[0] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return urllib.error.URLError("response lost")

    transport = _Transport({
        ("POST", "/v2/pods"): post,
        ("GET", "/v2/pods"): lambda req: _Response({
            "pods": [], "pagination": {"hasNextPage": False, "nextCursor": None},
        }),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    code = provider.run(_config(timeout_secs=10))
    assert code == 143
    out = capsys.readouterr().out
    assert name in out
    assert f"modserve cancel --provider runpod --session {name}" in out
    assert not created and not deleted


def test_signal_before_create_request_aborts_without_creating_pod(monkeypatch):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)

    def signal_during_payload(config, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return {"name": kwargs["pod_name"]}

    monkeypatch.setattr(runpod, "build_pod_request", signal_during_payload)
    code = provider.run(_config(timeout_secs=10))
    assert code == 143
    assert not created and not deleted


def test_second_signal_during_cleanup_does_not_abort_deletion(monkeypatch):
    provider, _key, _created, deleted = _run_pod_setup(monkeypatch)
    real_signal = runpod.signal.signal
    sent = [False]

    def spy(sig, handler):
        result = real_signal(sig, handler)
        if handler == runpod.signal.SIG_IGN and not sent[0]:
            sent[0] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    monkeypatch.setattr(runpod.signal, "signal", spy)
    code = provider.run(_config(timeout_secs=1))
    assert sent[0] is True
    assert code == 0
    assert deleted == ["pod-1"]


def test_run_falls_back_to_next_fitting_tier_on_no_capacity(monkeypatch):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)
    calls = []

    def flaky_create(k, payload, idempotency_key=""):
        calls.append(payload)
        if len(calls) == 1:
            raise RunPodError("no capacity", status=400)
        created.append(payload)
        return {"id": "pod-2", "name": payload["name"], "cost": 1.20}

    monkeypatch.setattr(runpod, "create_pod", flaky_create)
    code = provider.run(_config(timeout_secs=1, gpu_tier="RTX 4090", fallback_gpus=("RTX 5090",)))
    assert code == 0
    assert [p["gpu"]["id"] for p in calls] == ["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090"]
    assert deleted == ["pod-2"]


def test_run_sets_stop_at_well_after_watchdog_timeout(monkeypatch):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)
    now = [1000.0]
    monkeypatch.setattr(runpod.time, "time", lambda: now[0])
    monkeypatch.setattr(runpod.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    before = runpod.datetime.now(runpod.timezone.utc)
    assert provider.run(_config(timeout_secs=1)) == 0
    after = runpod.datetime.now(runpod.timezone.utc)
    stop_at = runpod.datetime.strptime(created[0]["stopAt"], "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=runpod.timezone.utc
    )
    assert stop_at >= before + runpod.timedelta(seconds=runpod.STOP_AT_MARGIN_SECONDS)
    assert stop_at <= after + runpod.timedelta(seconds=1 + runpod.STOP_AT_MARGIN_SECONDS)
    assert deleted == ["pod-1"]


def test_run_retries_candidate_tiers_until_capacity_wait_elapses(monkeypatch, capsys):
    provider, _key, _created, deleted = _run_pod_setup(monkeypatch)
    now = [1000.0]
    sleeps = []
    monkeypatch.setattr(runpod.time, "time", lambda: now[0])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(runpod.time, "sleep", fake_sleep)
    calls = []

    def flaky_create(k, payload, idempotency_key=""):
        calls.append(payload["gpu"]["id"])
        if len(calls) < 5:
            raise RunPodError("no capacity", status=400)
        return {"id": "pod-2", "name": payload["name"], "cost": 0.44}

    monkeypatch.setattr(runpod, "create_pod", flaky_create)
    code = provider.run(_config(
        timeout_secs=1, capacity_wait=25,
        gpu_tier="RTX 4090", fallback_gpus=("RTX 5090",),
    ))
    assert code == 0
    assert calls == [
        "NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090",
        "NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090",
        "NVIDIA GeForce RTX 4090",
    ]
    assert sleeps == [runpod.CAPACITY_POLL_SECONDS, runpod.CAPACITY_POLL_SECONDS, 1.0]
    assert deleted == ["pod-2"]
    assert "No RunPod capacity right now" in capsys.readouterr().out


def test_run_stops_capacity_retries_when_wait_elapses(monkeypatch, capsys):
    provider, _key, _created, deleted = _run_pod_setup(monkeypatch)
    now = [1000.0]
    sleeps = []
    monkeypatch.setattr(runpod.time, "time", lambda: now[0])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(runpod.time, "sleep", fake_sleep)
    calls = []

    def no_capacity(k, payload, idempotency_key=""):
        calls.append(payload["gpu"]["id"])
        raise RunPodError("no capacity", status=400)

    monkeypatch.setattr(runpod, "create_pod", no_capacity)
    code = provider.run(_config(
        timeout_secs=1, capacity_wait=15,
        gpu_tier="RTX 4090", fallback_gpus=("RTX 5090",),
    ))
    assert code == 1
    assert len(calls) == 4
    assert sleeps == [10.0, 5.0]
    assert not deleted
    assert "no capacity" in capsys.readouterr().out


def test_signal_during_capacity_wait_stops_retrying(monkeypatch):
    provider, _key, _created, deleted = _run_pod_setup(monkeypatch)
    calls = []
    slept = []

    def no_capacity(k, payload, idempotency_key=""):
        calls.append(payload["gpu"]["id"])
        raise RunPodError("no capacity", status=400)

    def sleep_with_signal(seconds):
        slept.append(seconds)
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(runpod, "create_pod", no_capacity)
    monkeypatch.setattr(runpod.time, "sleep", sleep_with_signal)
    code = provider.run(_config(
        timeout_secs=1, capacity_wait=600,
        gpu_tier="RTX 4090", fallback_gpus=("RTX 5090",),
    ))
    assert code == 143
    assert len(calls) == 2
    assert slept and slept[0] <= runpod.CAPACITY_POLL_SECONDS
    assert not deleted


def test_run_requires_endpoint_key_and_no_keep_alive(monkeypatch):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)
    assert provider.run(_config(api_key="")) == 1
    assert not created and not deleted
    assert provider.run(_config(), keep_alive=True) == 1
    assert not created


def test_run_enforces_max_price_and_unknown_price_before_creating(monkeypatch, capsys):
    gpus = [_gpu("NVIDIA GeForce RTX 4090", 24, 0.90)]
    provider, _key, created, deleted = _run_pod_setup(monkeypatch, gpus=gpus)
    code = provider.run(_config(timeout_secs=1))
    assert code == 1
    assert not created and not deleted
    out = capsys.readouterr().out
    assert "above the max hourly price" in out and "0.90" in out and "0.80" in out

    # An explicit --max-price raises the ceiling (and actual Pod cost 0.44 stays under it).
    code = provider.run(_config(timeout_secs=1, max_price="0.95"))
    assert code == 0
    assert created and deleted == ["pod-1"]


def test_run_rejects_nan_and_inf_max_price(monkeypatch, capsys):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)
    for bad in ("nan", "inf", "-inf"):
        assert provider.run(_config(timeout_secs=1, max_price=bad)) == 1
    assert not created and not deleted
    assert "Invalid max price" in capsys.readouterr().out


def test_run_blocks_when_price_unknown(monkeypatch, capsys):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)
    provider.info.gpu_tiers.clear()
    provider.info.gpu_tiers["RTX 4090"] = runpod.machine_tier("RTX 4090", available=True)
    provider._catalog_loaded_at = runpod.time.time()
    code = provider.run(_config(timeout_secs=1))
    assert code == 1
    assert not created and not deleted
    assert "unknown" in capsys.readouterr().out.lower()


def test_run_deletes_created_pod_when_actual_cost_exceeds_ceiling(monkeypatch, capsys):
    provider, _key, created, deleted = _run_pod_setup(
        monkeypatch, cost=0.95,
        health_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("health must not be polled")),
    )
    code = provider.run(_config(timeout_secs=1))
    assert code == 1
    assert created and deleted == ["pod-1"]
    out = capsys.readouterr().out
    assert "above the max hourly price" in out and "deleted" in out
    assert local_sessions.load_local_sessions() == {}


def test_run_deletes_created_pod_when_actual_cost_unknown(monkeypatch, capsys):
    provider, _key, created, deleted = _run_pod_setup(monkeypatch, cost=None)
    code = provider.run(_config(timeout_secs=1))
    assert code == 1
    assert created and deleted == ["pod-1"]
    assert "unknown hourly cost" in capsys.readouterr().out


def test_run_warns_and_sends_hf_token_to_pod_env(monkeypatch, capsys):
    monkeypatch.setattr(runpod, "_hf_token_needed", lambda c: True)
    provider, _key, created, deleted = _run_pod_setup(monkeypatch)
    code = provider.run(_config(timeout_secs=1, hf_token="hf-secret"))
    assert code == 0
    assert created[0]["env"]["HF_TOKEN"] == "hf-secret"
    assert deleted == ["pod-1"]
    out = capsys.readouterr().out
    assert "HF_TOKEN" in out and "Pod env" in out
    assert "hf-secret" not in out


def test_run_scrubs_hf_token_and_endpoint_key_from_errors(monkeypatch, capsys):
    monkeypatch.setattr(runpod, "_hf_token_needed", lambda c: True)
    provider, key, _created, _deleted = _run_pod_setup(monkeypatch)

    def fail_create(k, payload, idempotency_key=""):
        raise RunPodError(f"RunPod API 500: env HF_TOKEN=hf-secret endpoint=endpoint-secret key={key}", status=400)

    monkeypatch.setattr(runpod, "create_pod", fail_create)
    code = provider.run(_config(timeout_secs=1, hf_token="hf-secret"))
    assert code == 1
    out = capsys.readouterr().out
    assert "hf-secret" not in out and "endpoint-secret" not in out and key not in out
    assert "***" in out


def test_ps_uses_api_listing_and_cancel_deletes(monkeypatch, capsys, tmp_path):
    key = _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response({
            "pods": [
                {"id": "pod-a", "name": "modserve-current-RTX-4090-abc123", "status": "RUNNING",
                 "gpu": {"id": "NVIDIA GeForce RTX 4090"}, "cost": 0.44},
            ],
            "pagination": {"hasNextPage": False, "nextCursor": None},
        }),
        ("DELETE", "/v2/pods/pod-a"): lambda req: _Response(None, status=204),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    provider = RunPodProvider()
    provider.ps()
    out = capsys.readouterr().out
    assert "pod-a" in out and "RUNNING" in out and "NVIDIA GeForce RTX 4090" in out

    local_sessions.save_local_session("current", {"provider": "runpod", "pod_id": "pod-a", "url": "https://pod-a-8080.proxy.runpod.net"})
    provider.cancel("current")
    assert transport.calls[-1][0] == "DELETE"
    assert transport.calls[-1][1] == "https://api.runpod.io/v2/pods/pod-a"
    assert "pod-a" not in local_sessions.load_local_sessions()
    assert "deleted" in capsys.readouterr().out
    assert key == "rp-secret-key"


def test_cancel_matches_exact_session_pattern_not_other_prefix_session(monkeypatch, capsys, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    pods = [
        {"id": "pod-dev2", "name": "modserve-dev-2-RTX-4090-abc123", "status": "RUNNING"},
        {"id": "pod-dev", "name": "modserve-dev-RTX-4090-def456", "status": "RUNNING"},
    ]
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response({"pods": pods, "pagination": {"hasNextPage": False, "nextCursor": None}}),
        ("DELETE", "/v2/pods/"): lambda req: _Response(None, status=204),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    provider = RunPodProvider()
    provider.cancel("dev")
    deletes = [c[1] for c in transport.calls if c[0] == "DELETE"]
    assert deletes == ["https://api.runpod.io/v2/pods/pod-dev"]

    transport.calls.clear()
    provider.cancel("nope")
    out = capsys.readouterr().out
    assert not any(c[0] == "DELETE" for c in transport.calls)
    assert "not found" in out


def test_cancel_does_not_match_dev2_when_only_dev2_exists(monkeypatch, capsys, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    pods = [{"id": "pod-dev2", "name": "modserve-dev-2-RTX-4090-abc123", "status": "RUNNING"}]
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response({"pods": pods, "pagination": {"hasNextPage": False, "nextCursor": None}}),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    RunPodProvider().cancel("dev")
    assert not any(c[0] == "DELETE" for c in transport.calls)
    assert "not found" in capsys.readouterr().out


def test_cancel_handles_sanitised_and_truncated_sids(monkeypatch, capsys, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    long_sid = "a" * 50
    pods = [
        {"id": "pod-san", "name": "modserve-dev-1-RTX-4090-abc123", "status": "RUNNING"},
        {"id": "pod-long", "name": f"modserve-{'a' * 40}-RTX-4090-def456", "status": "RUNNING"},
    ]
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response({"pods": pods, "pagination": {"hasNextPage": False, "nextCursor": None}}),
        ("DELETE", "/v2/pods/"): lambda req: _Response(None, status=204),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    provider = RunPodProvider()
    provider.cancel("dev/1")
    provider.cancel(long_sid)
    deletes = [c[1] for c in transport.calls if c[0] == "DELETE"]
    assert deletes == [
        "https://api.runpod.io/v2/pods/pod-san",
        "https://api.runpod.io/v2/pods/pod-long",
    ]


def test_cancel_and_open_refuse_ambiguous_sid(monkeypatch, capsys, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    pods = [
        {"id": "pod-a", "name": "modserve-dev-1-RTX-4090-abc123", "status": "RUNNING"},
        {"id": "pod-b", "name": "modserve-dev-1-H100-def456", "status": "RUNNING"},
    ]
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response({"pods": pods, "pagination": {"hasNextPage": False, "nextCursor": None}}),
        ("DELETE", "/v2/pods/"): lambda req: _Response(None, status=204),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    provider = RunPodProvider()
    provider.cancel("dev/1")
    provider.open("dev/1")
    assert not any(c[0] == "DELETE" for c in transport.calls)
    assert opened == []
    out = capsys.readouterr().out
    assert out.count("Multiple RunPod Pods match") == 2


def test_open_usage_and_unsupported_commands(monkeypatch, capsys, tmp_path):
    _use_key(monkeypatch)
    monkeypatch.setenv("MODSERVE_LOCAL_SESSIONS_PATH", str(tmp_path / "local-sessions.json"))
    transport = _Transport({
        ("GET", "/v2/pods"): lambda req: _Response({
            "pods": [{"id": "pod-b", "name": "modserve-s2-RTX-4090-abc123", "status": "RUNNING"}],
            "pagination": {"hasNextPage": False, "nextCursor": None},
        }),
        ("GET", "/v2/billing/balance"): lambda req: _Response({"balanceAmount": 42.18, "billingMode": "PREPAID"}),
        ("GET", "/v2/catalog/gpus"): lambda req: _Response({"gpus": []}),
    })
    monkeypatch.setattr(runpod.urllib.request, "urlopen", transport)
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    provider = RunPodProvider()
    provider.open("s2")
    assert opened == ["https://pod-b-8080.proxy.runpod.net"]
    capsys.readouterr()
    provider.usage()
    out = capsys.readouterr().out
    assert "$42.18" in out and "PREPAID" in out
    provider.deploy()
    provider.extend()
    out = capsys.readouterr().out
    assert "not supported on RunPod" in out


def test_estimate_cost_uses_live_catalog_and_requested_disk(monkeypatch):
    _use_key(monkeypatch)
    provider = RunPodProvider()
    monkeypatch.setattr(runpod, "fetch_catalog", lambda key: _catalog_gpus())
    provider.refresh_catalog()
    est = provider.estimate_cost("RTX 4090", 3600, disk_gb=60)
    storage_60 = 60 * 0.10 / 730
    assert est.gpu_per_hour == pytest.approx(0.44)
    assert est.storage_per_hour == pytest.approx(storage_60)
    assert est.hourly_total == pytest.approx(0.44 + storage_60)
    assert est.total_session == pytest.approx(0.44 + storage_60)
    assert est.unit == "usd" and est.duration_hours == pytest.approx(1.0)
    text = format_cost_estimate(est)
    assert "$0.44/h GPU" in text and "storage" in text and "max)" in text

    est2 = provider.estimate_cost("RTX 4090", 7200, disk_gb=120)
    storage_120 = 120 * 0.10 / 730
    assert est2.storage_per_hour == pytest.approx(storage_120)
    assert est2.total_session == pytest.approx((0.44 + storage_120) * 2)

    save_provider_config("runpod", {"disk_gb": 80})
    est3 = provider.estimate_cost("RTX 4090", 3600)
    assert est3.storage_per_hour == pytest.approx(80 * 0.10 / 730)

    fresh = RunPodProvider()
    fresh.info.gpu_tiers.clear()
    unknown = fresh.estimate_cost("RTX 4090", 3600, disk_gb=50)
    assert unknown.gpu_per_hour is None
    assert unknown.hourly_total is None and unknown.total_session is None
    assert unknown.storage_per_hour == pytest.approx(50 * 0.10 / 730)
    assert "unknown" in format_cost_estimate(unknown)


def test_auth_uses_getpass_and_saves_key(monkeypatch):
    monkeypatch.setattr(runpod.getpass, "getpass", lambda prompt="": "rp-from-getpass")
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("must not use input")))
    RunPodProvider().auth()
    assert load_provider_config("runpod")["api_key"] == "rp-from-getpass"


def test_tui_phase0_status_and_image_for_runpod(monkeypatch, tmp_path):
    from src.tui import state

    monkeypatch.setenv("MODSERVE_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setenv("MODSERVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    st = state.get_provider_status("runpod")
    assert st.cli_found is True and st.needs_cli is False and st.ready is False

    monkeypatch.setenv("RUNPOD_API_KEY", "rp-key")
    st = state.get_provider_status("runpod")
    assert st.ready is True and st.badge == "[runpod: OK]"
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    save_provider_config("runpod", {"api_key": "cfg-key"})
    assert state.get_provider_status("runpod").ready is True

    argv = state.build_run_argv("runpod", "org/model", image="me/custom:latest")
    assert "--image" in argv and argv[argv.index("--image") + 1] == "me/custom:latest"
    assert "--image" not in state.build_run_argv("colab", "org/model", image="me/custom:latest")
    assert "--image" not in state.build_run_argv("kaggle", "org/model", image="me/custom:latest")
    assert state.preset_image({"model_id": "org/model"}, provider_name="runpod") != ""
    assert state.preset_image({"model_id": "org/model"}, provider_name="colab") == ""
    assert state.preset_image({"model_id": "org/model"}, provider_name="kaggle") == ""


def test_runpod_provider_registered_without_cli():
    provider = PROVIDERS["runpod"]
    assert isinstance(provider, RunPodProvider)
    assert provider.info.uses_docker_image is True
    assert provider.info.external_runner is True
    assert provider.info.requires_cli is False
    assert provider.info.supports_deploy is False and provider.info.supports_extend is False
    assert provider.info.requires_endpoint_api_key is True
    assert provider.info.account_key_in_config is True
    assert provider.normalize_gpu("rtx 4090") == "RTX 4090"
    assert provider.normalize_gpu("A100 80GB") == "A100-80GB"
    with pytest.raises(ValueError, match="not supported on RunPod"):
        provider.normalize_gpu("T4")
    with pytest.raises(ValueError, match="not supported on RunPod"):
        provider.normalize_gpu("A100")


@pytest.mark.parametrize(("vram", "limit"), [(16, 0.80), (24, 0.80), (32, 1.50), (48, 1.50), (80, 4.00)])
def test_default_max_price_by_vram_band(vram, limit):
    assert runpod.default_max_price(vram) == limit


def test_gpu_tiers_are_all_at_least_16gb_and_static_price_is_unknown():
    assert runpod.RUNPOD_GPU_TIERS
    assert set(runpod.RUNPOD_GPU_TIERS) == set(runpod.GPU_IDS)
    for name, tier in runpod.RUNPOD_GPU_TIERS.items():
        assert tier["vram"] >= 16, name
        assert "cost_per_hour" not in tier or tier["cost_per_hour"] is None, name


def test_default_pick_is_the_cheapest_fitting_tier(monkeypatch):
    _use_key(monkeypatch)
    provider = RunPodProvider()
    gpus = [
        _gpu("NVIDIA GeForce RTX 3090", 24, 0.70),
        _gpu("NVIDIA GeForce RTX 4090", 24, 0.34),
        _gpu("NVIDIA RTX A6000", 48, 1.00),
    ]
    monkeypatch.setattr(
        runpod.urllib.request, "urlopen",
        _Transport({("GET", "/v2/catalog/gpus"): lambda req: _Response({"gpus": gpus})}),
    )
    provider.refresh_catalog()
    assert provider.info.cheapest_gpu is True
    from src.cli import resolve_gpu_tier

    chosen, _cache = resolve_gpu_tier(
        "", 7.0, False, file_size_gb=3.0, ctx_size=8192,
        tiers=provider.selection_tiers(""), image="",
        cheapest=provider.info.cheapest_gpu,
    )
    assert chosen == "RTX 4090"
