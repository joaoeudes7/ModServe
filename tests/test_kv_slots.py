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


def test_slot_namespaced_by_model_and_session(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    assert store.model_dir == os.path.join(str(tmp_path), "org_Model-1")
    assert store.slot_path.endswith(os.path.join("org_Model-1", "sessA.bin"))
    assert ".." not in store.slot_path  # no path traversal via sanitized names


def test_slot_sanitizes_unsafe_names(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "../evil/../model", "sess;x", ttl_seconds=3600)
    assert store.model_dir == os.path.join(str(tmp_path), "evil_.._model")
    assert store.slot_path.endswith("sess_x.bin")


def test_is_fresh_within_ttl(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    _touch(store.slot_path, time.time() - 60)
    assert store.is_fresh(time.time()) is True


def test_is_fresh_expired_without_extension(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    _touch(store.slot_path, time.time() - 7200)
    kv_app.sessions["sessA"] = {}
    assert store.is_fresh(time.time()) is False


def test_is_fresh_expired_but_session_extended(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    _touch(store.slot_path, time.time() - 7200)  # older than TTL
    kv_app.sessions["sessA"] = {"extended_until": time.time() + 3600}
    assert store.is_fresh(time.time()) is True


def test_cleanup_stale_removes_only_old_unprotected(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    fresh = os.path.join(store.model_dir, "fresh.bin")
    stale = os.path.join(store.model_dir, "stale.bin")
    extended = os.path.join(store.model_dir, "extended.bin")
    _touch(fresh, time.time() - 60)
    _touch(stale, time.time() - 7200)
    _touch(extended, time.time() - 7200)
    kv_app.sessions["extended"] = {"extended_until": time.time() + 3600}

    store.cleanup_stale(time.time())

    assert os.path.exists(fresh)
    assert not os.path.exists(stale)
    assert os.path.exists(extended)  # protected by extension


def test_cleanup_stale_removes_cancelled_session(kv_app, tmp_path):
    store = kv_app.KVSlotStore(str(tmp_path), "org/Model-1", "sessA", ttl_seconds=3600)
    cancelled = os.path.join(store.model_dir, "cancelled.bin")
    _touch(cancelled, time.time() - 7200)
    kv_app.sessions["cancelled"] = {"extended_until": time.time() + 3600, "cancelled": True}

    store.cleanup_stale(time.time())

    assert not os.path.exists(cancelled)


def test_save_creates_slot_and_commits(kv_app, tmp_path, monkeypatch):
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


def test_slot_api_posts_action_as_query(kv_app, monkeypatch):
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
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    kv_app._slot_api_post("/kv-cache/session.bin", "save")

    assert captured == {
        "url": "http://127.0.0.1:9090/slots/0?action=save",
        "timeout": 10,
    }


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


def test_serve_cmd_includes_slot_save_path(kv_app, monkeypatch):
    monkeypatch.setattr(kv_app, "_KV_SLOT_PATH", "/kv-cache")
    engine = kv_app.ENGINES["llamacpp"]
    cmd = engine.serve_cmd("/tmp/model.gguf", slot_save_path="/kv-cache")
    assert "--slot-save-path" in cmd
    assert cmd[cmd.index("--slot-save-path") + 1] == "/kv-cache"


def test_serve_cmd_omits_slot_flag_when_empty(kv_app):
    engine = kv_app.ENGINES["llamacpp"]
    cmd = engine.serve_cmd("/tmp/model.gguf")
    assert "--slot-save-path" not in cmd
