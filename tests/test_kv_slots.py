"""Tests for KV slot persistence (KVSlotStore) and its TTL/extension logic."""

import importlib
import os
import sys
import time
import types

import pytest


class _FakeDict:
    """In-memory stand-in for modal.Dict."""

    def __init__(self):
        self._data: dict[str, object] = {}

    @classmethod
    def from_name(cls, name, create_if_missing=True):
        del name, create_if_missing
        if not hasattr(cls, "_instance"):
            cls._instance = cls()
        return cls._instance

    def get(self, key, default=None):
        return self._data.get(key, default)

    def __setitem__(self, key, value):
        self._data[key] = value

    def __contains__(self, key):
        return key in self._data

    def __delitem__(self, key):
        del self._data[key]

    def keys(self):
        return self._data.keys()

    def clear(self):
        self._data.clear()


class _FakeImage:
    @classmethod
    def from_registry(cls, *args, **kwargs):
        return cls()

    def add_local_dir(self, *args, **kwargs):
        return self

    def entrypoint(self, *args, **kwargs):
        return self

    def env(self, *args, **kwargs):
        return self

    def apt_install(self, *args, **kwargs):
        return self

    def run_commands(self, *args, **kwargs):
        return self

    def pip_install(self, *args, **kwargs):
        return self


class _FakeVolume:
    def __init__(self):
        self.commits = 0

    @classmethod
    def from_name(cls, name, create_if_missing=True):
        del name, create_if_missing
        return cls()

    def commit(self):
        self.commits += 1


class _FakeApp:
    def __init__(self, name):
        del name

    def cls(self, *args, **kwargs):
        del args, kwargs

        def deco(cls):
            return cls

        return deco

    def function(self, *args, **kwargs):
        del args, kwargs

        def deco(fn):
            return fn

        return deco

    def enter(self, *args, **kwargs):
        del args, kwargs

        def deco(fn):
            return fn

        return deco

    def exit(self, *args, **kwargs):
        del args, kwargs

        def deco(fn):
            return fn

        return deco


def _noop_deco_factory(*args, **kwargs):
    del args, kwargs

    def deco(fn):
        return fn

    return deco


@pytest.fixture()
def kv_app(monkeypatch, tmp_path):
    """Import src.app under a unique module name with a fake modal."""
    fake_modal = types.SimpleNamespace(
        App=_FakeApp,
        Dict=_FakeDict,
        Volume=_FakeVolume,
        Image=_FakeImage,
            enter=_noop_deco_factory,
            exit=_noop_deco_factory,
            asgi_app=_noop_deco_factory,
            concurrent=_noop_deco_factory,
            config=types.SimpleNamespace(_profile=types.SimpleNamespace(active_workspace="test-ws")),
        exception=types.SimpleNamespace(ApiError=RuntimeError),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    # Isolate the module cache so each test gets a fresh app module.
    name = f"src_app_test_{abs(hash(tmp_path))}"
    # Make src importable as a package member path.
    monkeypatch.syspath_prepend(str(tmp_path.parent.parent))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop(name, None)
    mod = importlib.import_module("src.app")
    mod = sys.modules["src.app"]
    monkeypatch.setattr(mod, "_KV_SLOT_PATH", str(tmp_path))
    monkeypatch.setattr(mod, "_KV_SLOT_TTL_SECONDS", 3600)
    # Clean shared Dict between tests.
    mod.sessions.clear()
    return mod


def _install_fake_starlette(monkeypatch):
    class _FakeRoute:
        def __init__(self, path, endpoint, methods=None):
            self.path = path
            self.endpoint = endpoint
            self.methods = methods

    class _FakeStarlette:
        def __init__(self, routes):
            self.routes = routes

    class _FakeResponse:
        def __init__(self, content, status_code=200, headers=None):
            self.content = content
            self.status_code = status_code
            self.headers = headers or {}

    monkeypatch.setitem(sys.modules, "starlette", types.ModuleType("starlette"))
    monkeypatch.setitem(sys.modules, "starlette.applications", types.SimpleNamespace(Starlette=_FakeStarlette))
    monkeypatch.setitem(sys.modules, "starlette.requests", types.SimpleNamespace(Request=object))
    monkeypatch.setitem(
        sys.modules,
        "starlette.responses",
        types.SimpleNamespace(JSONResponse=_FakeResponse, StreamingResponse=_FakeResponse),
    )
    monkeypatch.setitem(sys.modules, "starlette.routing", types.SimpleNamespace(Route=_FakeRoute))


def _touch(path: str, mtime: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("slot-data")
    os.utime(path, (mtime, mtime))


def test_resolve_model_keeps_llamacpp_quant_selector(kv_app):
    assert kv_app._resolve_model("ggml-org/Qwen3.8-27B-GGUF", "Q4_K_M") == (
        "ggml-org/Qwen3.8-27B-GGUF:Q4_K_M"
    )


def test_resolve_model_downloads_explicit_gguf_file(kv_app, monkeypatch):
    downloads = []
    fake_hub = types.SimpleNamespace(
        hf_hub_download=lambda repo, filename, token: downloads.append((repo, filename, token)) or "/cache/model.gguf"
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    assert kv_app._resolve_model("org/model", "weights/model.gguf", "secret") == "/cache/model.gguf"
    assert downloads == [("org/model", "weights/model.gguf", "secret")]


@pytest.mark.parametrize(
    ("model", "session", "expected_name"),
    [
        ("org/Model-1", "sessA", "org_Model-1@sessA.bin"),
        ("../evil/../model", "sess;x", "evil_.._model@sess_x.bin"),
    ],
)
def test_slot_path_namespacing_and_sanitization(kv_app, tmp_path, model, session, expected_name):
    store = kv_app.KVSlotStore(str(tmp_path), model, session, ttl_seconds=3600)
    assert store.slot_path == os.path.join(str(tmp_path), expected_name)


@pytest.mark.parametrize(
    ("age_s", "record", "expected"),
    [
        (60, None, True),
        (7200, {}, False),
        (7200, {"extended_until": "future"}, True),
    ],
)
def test_is_fresh_respects_ttl_and_extension(kv_app, tmp_path, age_s, record, expected):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    now = time.time()
    _touch(store.slot_path, now - age_s)
    if record is not None:
        kv_app.sessions["sessA"] = {"extended_until": now + 3600} if record.get("extended_until") else dict(record)
    assert store.is_fresh(now) is expected


def test_cleanup_stale_removes_unprotected_and_cancelled_only(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    fresh = os.path.join(store.base_dir, store.prefix + "fresh.bin")
    stale = os.path.join(store.base_dir, store.prefix + "stale.bin")
    extended = os.path.join(store.base_dir, store.prefix + "extended.bin")
    cancelled = os.path.join(store.base_dir, store.prefix + "cancelled.bin")
    now = time.time()
    _touch(fresh, now - 60)
    _touch(stale, now - 7200)
    _touch(extended, now - 7200)
    _touch(cancelled, now - 7200)
    kv_app.sessions["extended"] = {"extended_until": now + 3600}
    kv_app.sessions["cancelled"] = {"extended_until": now + 3600, "cancelled": True}

    store.cleanup_stale(now)

    assert os.path.exists(fresh)
    assert not os.path.exists(stale)
    assert os.path.exists(extended)  # protected by extension
    assert not os.path.exists(cancelled)


def test_save_creates_slot_commits_and_skips_when_locked(kv_app, tmp_path, monkeypatch):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600, volume=kv_app.kv_vol)
    posted = {}

    def fake_post(slot_path, action):
        posted["path"] = slot_path
        posted["action"] = action
        _touch(slot_path, time.time())

    monkeypatch.setattr(kv_app, "_slot_api_post", fake_post)
    assert store.save() is True
    assert posted["action"] == "save"
    assert os.path.exists(store.slot_path)
    assert kv_app.kv_vol.commits >= 1

    assert store._lock.acquire(blocking=False)
    try:
        assert store.save(blocking=False) is False  # concurrent turn skips instead of piling up
    finally:
        store._lock.release()


@pytest.mark.parametrize("api_key", ["", "secret-slot-key"])
def test_slot_api_posts_action_bare_filename_and_bearer_token(kv_app, monkeypatch, api_key):
    import json

    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b""

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data)
        captured["headers"] = dict(request.header_items())
        return Response()

    monkeypatch.setattr(kv_app, "_SLOT_API_KEY", api_key)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    kv_app._slot_api_post("/kv-cache/org_m@s1.bin", "save")

    assert captured["url"] == "http://127.0.0.1:9090/slots/0?action=save"
    assert captured["timeout"] == 120
    assert captured["body"]["filename"] == "org_m@s1.bin"
    if api_key:
        assert captured["headers"].get("Authorization") == f"Bearer {api_key}"
    else:
        assert "Authorization" not in captured["headers"]


def test_restore_returns_false_when_no_fresh_slot(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    assert store.restore() is False


def test_restore_posts_to_slots_endpoint(kv_app, tmp_path, monkeypatch):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    _touch(store.slot_path, time.time() - 60)
    posted = {}

    def fake_post(slot_path, action):
        posted["path"] = slot_path
        posted["action"] = action

    monkeypatch.setattr(kv_app, "_slot_api_post", fake_post)
    assert store.restore() is True
    assert posted["action"] == "restore"
    assert posted["path"] == store.slot_path


def test_restore_swallows_api_error(kv_app, tmp_path, monkeypatch):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    _touch(store.slot_path, time.time() - 60)

    def boom(slot_path, action):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(kv_app, "_slot_api_post", boom)
    assert store.restore() is False  # fails gracefully, container starts cold


def test_serve_cmd_slot_save_path(kv_app, monkeypatch):
    monkeypatch.setattr(kv_app, "_KV_SLOT_PATH", "/kv-cache")
    engine = kv_app.ENGINES["llamacpp"]
    cmd = engine.serve_cmd("/tmp/model.gguf", slot_save_path="/kv-cache")
    assert cmd[cmd.index("--slot-save-path") + 1] == "/kv-cache"
    assert "--slot-save-path" not in engine.serve_cmd("/tmp/model.gguf")


def test_container_env_forwards_the_session(kv_app, monkeypatch):
    monkeypatch.setenv("MODSERVE_SESSION", "ui-run-1")
    monkeypatch.setenv("MODSERVE_SUFFIX", "ui-run-1")
    monkeypatch.setenv("MODSERVE_API_KEY", "secret")
    env = kv_app._container_env()
    assert env == {"MODSERVE_SESSION": "ui-run-1", "MODSERVE_SUFFIX": "ui-run-1"}
    assert kv_app._fn_defaults("T4")["env"] == env


def test_container_refuses_unknown_or_cancelled_session(kv_app, monkeypatch):
    monkeypatch.setenv("MODSERVE_SESSION", "s1")
    monkeypatch.delenv("MODSERVE_MODEL_ID", raising=False)
    assert "not found" in kv_app._session_refusal()
    kv_app.sessions["s1"] = {"cancelled": True}
    assert "cancelled" in kv_app._session_refusal()
    kv_app.sessions["s1"] = {"model_id": "org/m"}
    assert kv_app._session_refusal() == ""


def test_kv_slot_saves_only_after_an_idle_pause(kv_app, tmp_path, monkeypatch):
    posted = []
    monkeypatch.setattr(kv_app, "_main_slot", lambda: 2)
    monkeypatch.setattr(kv_app, "_slot_api_post", lambda path, action, slot=0: posted.append((action, slot)))
    store = kv_app.KVSlotStore(str(tmp_path), "org/m", "s1")
    store.chat_started()
    store.chat_started()
    store.chat_finished(now=100.0)
    assert store.save_if_idle(now=1000.0) is False  # another request is still running
    store.chat_finished(now=100.0)
    assert store.save_if_idle(now=110.0) is False
    assert store.save_if_idle(now=200.0) is True
    assert store.save_if_idle(now=300.0) is False  # nothing new
    assert posted == [("save", 2)]


def test_proxy_strips_framing_and_encoding_headers(kv_app, monkeypatch):
    import asyncio

    _install_fake_starlette(monkeypatch)
    monkeypatch.setenv("MODSERVE_SIFT", "0")

    class _FakeUpstreamResp:
        status_code = 200
        headers = {
            "Content-Type": "application/json",
            "Transfer-Encoding": "chunked",
            "Content-Length": "42",
            "Content-Encoding": "gzip",
            "X-Custom": "keep",
        }

        async def aiter_bytes(self):
            yield b"{}"

        async def aclose(self):
            return None

    class _FakeClient:
        def build_request(self, *args, **kwargs):
            return (args, kwargs)

        async def send(self, req, stream=True):
            return _FakeUpstreamResp()

    class _FakeRequest:
        method = "GET"
        url = types.SimpleNamespace(path="/v1/models")
        headers = {}
        query_params = {}

        async def body(self):
            return b""

    server = kv_app._S()
    server._server_ready = True
    server._sift_ready = True
    server._client = _FakeClient()
    proxy_fn = next(r.endpoint for r in server.web().routes if r.path == "/{path:path}")

    resp = asyncio.run(proxy_fn(_FakeRequest()))
    lower_keys = {k.lower() for k in resp.headers}
    assert {"transfer-encoding", "content-length", "content-encoding"}.isdisjoint(lower_keys)
    assert resp.headers["Content-Type"] == "application/json"
    assert resp.headers["X-Custom"] == "keep"


def test_watch_server_kills_container_when_proc_exits(kv_app, monkeypatch):
    class _DeadProc:
        returncode = 137

        def poll(self):
            return self.returncode

    killed = []
    threads = []

    class _InlineThread:
        def __init__(self, target, daemon=True):
            self.target = target
            threads.append(self)

        def start(self):
            self.target()

    monkeypatch.setattr(kv_app, "_SERVER_PROC", _DeadProc())
    monkeypatch.setattr(kv_app, "_kill_all", lambda: killed.append(True))
    monkeypatch.setattr(kv_app.time, "sleep", lambda _: None)
    monkeypatch.setattr(kv_app.threading, "Thread", _InlineThread)

    server = kv_app._S()
    server._server_ready = True
    server._watch_server()

    assert server._server_ready is False
    assert killed == [True] and len(threads) == 1


def test_get_session_dict_retries_and_is_reused(kv_app, monkeypatch):
    calls = []

    class _FlakyDict:
        def get(self, key, default=None):
            calls.append(key)
            if len(calls) < 3:
                raise RuntimeError("transient")
            return {"engine": "custom", "engine_cmd": "srv {model}", "ctx_size": 12345}

    monkeypatch.setattr(kv_app, "sessions", _FlakyDict())
    monkeypatch.setattr(kv_app.time, "sleep", lambda _: None)
    monkeypatch.setenv("MODSERVE_SESSION", "s-retry")
    monkeypatch.delenv("MODSERVE_ENGINE", raising=False)
    monkeypatch.delenv("MODSERVE_CTX_SIZE", raising=False)

    assert kv_app._get_session_dict("s-retry")["ctx_size"] == 12345
    assert len(calls) == 3

    calls.clear()
    assert kv_app._runtime_engine().name == "custom"
    assert len(calls) == 3

    calls.clear()
    assert kv_app._config()["ctx"] == 12345
    assert len(calls) == 3


def test_check_expiry_rereads_before_writing(kv_app, monkeypatch):
    captured = {}

    class _Stop(Exception):
        pass

    class _RacingDict:
        def __init__(self):
            self.reads = 0
            self.data = {"model_id": "org/m"}

        def get(self, key, default=None):
            self.reads += 1
            if self.reads == 2:
                self.data["extended_until"] = time.time() + 9999
                self.data["cli_note"] = "keep"
            return dict(self.data)

        def __setitem__(self, key, value):
            self.data = value

    class _FakeThread:
        def __init__(self, target, daemon=True):
            captured["target"] = target

        def start(self):
            return None

    class _FakePopen:
        def __init__(self, cmd):
            captured["cmd"] = cmd

    racing = _RacingDict()
    monkeypatch.setattr(kv_app, "sessions", racing)
    monkeypatch.setattr(kv_app, "_config", lambda: {
        "hf": "", "key": "short", "timeout": 100, "gguf": "", "ctx": 4096,
        "ctk": "turbo4", "ctv": "turbo4", "model": "/m.gguf", "sift": False,
        "batch": 512, "ubatch": 128, "ngl": 99, "dflash": "", "spec_type": "ngram-mod",
        "extra_args": "", "spec_draft_n_max": 7,
    })
    monkeypatch.setattr(kv_app, "_resolve_model", lambda *a: "/m.gguf")
    monkeypatch.setattr(kv_app, "_runtime_engine", lambda: kv_app.ENGINES["llamacpp"])
    monkeypatch.setattr(kv_app.threading, "Thread", _FakeThread)
    monkeypatch.setattr(kv_app.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(kv_app.time, "sleep", lambda _: (_ for _ in ()).throw(_Stop()))

    kv_app._serve()
    with pytest.raises(_Stop):
        captured["target"]()

    assert racing.reads == 2
    assert racing.data["cli_note"] == "keep"
    assert racing.data["remaining_seconds"] > 9000


def test_serve_log_redacts_short_key_only_at_api_key_flag(kv_app, monkeypatch, capsys):
    class _FakeThread:
        def __init__(self, target, daemon=True):
            pass

        def start(self):
            pass

    monkeypatch.setattr(kv_app, "_config", lambda: {
        "hf": "", "key": "model", "timeout": 100, "gguf": "", "ctx": 4096,
        "ctk": "turbo4", "ctv": "turbo4", "model": "/model/weights.gguf", "sift": False,
        "batch": 512, "ubatch": 128, "ngl": 99, "dflash": "", "spec_type": "ngram-mod",
        "extra_args": "", "spec_draft_n_max": 7,
    })
    monkeypatch.setattr(kv_app, "_resolve_model", lambda *a: "/model/weights.gguf")
    monkeypatch.setattr(kv_app, "_runtime_engine", lambda: kv_app.ENGINES["llamacpp"])
    monkeypatch.setattr(kv_app.threading, "Thread", _FakeThread)
    monkeypatch.setattr(kv_app.subprocess, "Popen", lambda cmd: None)

    kv_app._serve()
    out = capsys.readouterr().out
    assert "/model/weights.gguf" in out
    assert "'--api-key', '<redacted>'" in out


def test_save_when_idle_survives_unexpected_exception(kv_app, monkeypatch):
    attempts = []

    class _Stop(BaseException):
        pass

    class _FlakyStore:
        def save_if_idle(self):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("boom")
            raise _Stop()

    monkeypatch.setattr(kv_app.time, "sleep", lambda _: None)
    server = kv_app._S()
    server._slot_store = _FlakyStore()
    with pytest.raises(_Stop):
        server._save_when_idle()
    assert len(attempts) == 2
