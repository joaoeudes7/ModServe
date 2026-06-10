"""End-to-end test: deploy to Modal, validate OpenAI-compatible endpoint."""

import json
import os
import shutil
import subprocess
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

GPU = os.environ.get("E2E_GPU", "T4")
CONTAINER_TIMEOUT = int(os.environ.get("E2E_CONTAINER_TIMEOUT", "600"))
API_TIMEOUT = int(os.environ.get("E2E_API_TIMEOUT", "60"))
DEPLOY_TIMEOUT = int(os.environ.get("E2E_DEPLOY_TIMEOUT", "300"))

ENGINE_CONFIG = {
    "engine": "llamacpp",
    "model": "unsloth/Qwen3.5-4B-GGUF",
    "gguf_file": "Qwen3.5-4B-Q4_K_M.gguf",
    "gguf_model": "unsloth/Qwen3.5-4B-GGUF",
}


def _check_auth() -> None:
    if not shutil.which("modal"):
        pytest.skip("modal CLI not installed")
    token_json = os.path.expanduser("~/.modal/token.json")
    token_toml = os.path.expanduser("~/.modal.toml")
    if not os.path.exists(token_json) and not os.path.exists(token_toml) and not os.environ.get("MODAL_TOKEN_ID"):
        pytest.skip("modal not authenticated")


def _wait_endpoint(url: str, timeout: int) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = urlopen(Request(url), timeout=max(30, timeout // 3))
            if resp.status in (200, 401, 422):
                return
        except HTTPError as exc:
            if exc.code in (401, 422):
                return
            time.sleep(10)
        except (URLError, OSError):
            time.sleep(10)
    pytest.fail(f"Endpoint {url} not ready after {timeout}s")


@pytest.mark.e2e
class TestEndToEnd:

    @pytest.fixture(scope="class")
    def deployment(self):
        _check_auth()

        import modal as m

        cfg = ENGINE_CONFIG
        unique_id = uuid.uuid4().hex[:8]
        sess_id = f"e2e-{unique_id}"
        suffix = f"e2e-{unique_id}"
        target_cls = GPU.lower().replace("-", "_")
        app_name = f"llm-{suffix}"

        sessions = m.Dict.from_name("llm-sessions", create_if_missing=True)
        sessions[sess_id] = {
            "model_id": cfg["model"],
            "gpu": GPU,
            "gguf_model": cfg["gguf_model"],
            "gguf_filename": cfg["gguf_file"],
            "timeout": 3600,
            "hf_token": "",
            "api_key": "",
            "suffix": suffix,
            "port": 80,
            "ctx_size": 2048,
        }

        env = os.environ.copy()
        env.update({
            "MODERVE_SUFFIX": suffix,
            "MODSERVE_TARGET_CLASS": target_cls,
            "MODSERVE_SESSION": sess_id,
        })
        result = subprocess.run(
            ["modal", "deploy", "app.py"],
            env=env, capture_output=True, text=True,
            timeout=DEPLOY_TIMEOUT,
        )
        assert result.returncode == 0, (
            f"Deploy failed (code {result.returncode}):\n{result.stderr}"
        )

        ws = m.config._profile.active_workspace or "ws"
        base_url = f"https://{ws}--{app_name}-{target_cls}.us-east.modal.direct"
        api_url = f"{base_url}/v1/chat/completions?s={sess_id}"

        yield {
            "base": base_url,
            "api": api_url,
            "session": sess_id,
            "model": cfg["model"],
            "engine": cfg["engine"],
            "app": app_name,
        }

        subprocess.run(
            ["modal", "app", "stop", app_name],
            capture_output=True, timeout=30,
        )
        try:
            del sessions[sess_id]
        except KeyError:
            pass

    def test_chat_completion(self, deployment):
        models_url = f"{deployment['base']}/v1/models?s={deployment['session']}"
        _wait_endpoint(models_url, CONTAINER_TIMEOUT)

        body = json.dumps({
            "messages": [{"role": "user", "content": "Say 'OK'"}],
            "max_tokens": 10,
        }).encode()
        req = Request(
            deployment["api"],
            data=body,
            headers={"Content-Type": "application/json"},
        )
        resp = urlopen(req, timeout=API_TIMEOUT)
        assert resp.status == 200
        data = json.loads(resp.read())
        assert len(data["choices"]) > 0
        assert data["choices"][0]["message"]["content"].strip()

    def test_models_endpoint(self, deployment):
        models_url = f"{deployment['base']}/v1/models?s={deployment['session']}"
        _wait_endpoint(models_url, CONTAINER_TIMEOUT)

        resp = urlopen(Request(models_url), timeout=API_TIMEOUT)
        data = json.loads(resp.read())
        assert len(data.get("data", [])) > 0

    def test_logs_show_startup(self, deployment):
        result = subprocess.run(
            ["modal", "app", "logs", deployment["app"]],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0
        assert "Starting server command" in result.stdout
        assert "llama-server" in result.stdout

    def test_print_url(self, deployment):
        engine = deployment["engine"]
        print()
        print("=" * 65)
        print(f"  ✓  {engine} endpoint ready!")
        print(f"  URL:    {deployment['base']}")
        print(f"  Model:  {deployment['model']}")
        print(f"  GPU:    {GPU}")
        print()
        print(f"  curl {deployment['base']}/v1/chat/completions \\")
        print(f"    -H 'Content-Type: application/json' \\")
        print(f"    -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}'")
        print("=" * 65)
