"""Remote-side code shared by the Colab and Kaggle bootstraps: reuse a compiled `llama-server` instead of building
it (10-20 min) on every fresh VM.

Where a binary can come from, in order (all optional, all fail-open to "build it"):
  0. Upstream fork only: the official ggml-org Ubuntu CUDA 12.8 release (sha256 from the GitHub API), if the driver
     is R570+; it is verified by running `llama-server --version` before it is used.
  1. A prebuilt release you host yourself (`MODSERVE_RELEASE_URL` / `release_url` config): sha256-checked. Off by
     default: ModServe publishes no prebuilt binaries.
  2. The user's own *private* Hugging Face repo (`bin_repo` config / `MODSERVE_BIN_REPO`), owner-checked.
After a local build the result is published to 2 (when configured) so the next VM does not rebuild.

The text below is spliced into the generated scripts, which define `CONFIG` (dict) and `TAG` ("colab"/"kaggle").
"""

def fork_for_model(model_id: str) -> str:
    """"dory" when only NVIDIA's Dory branch can load the model (arch from the Hub, fail-open), else ""."""
    import os

    from src.compat import model_architecture
    from src.providers import fork_for_arch

    try:
        return fork_for_arch(model_architecture(model_id, os.environ.get("HF_TOKEN") or None) or "")
    except Exception:
        return ""


BINARY_CACHE_SNIPPET = r'''
import collections
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
import urllib.request

_FORKS = {
    "turbo": ("https://github.com/TheTom/llama-cpp-turboquant.git", "feature/turboquant-kv-cache"),
    "upstream": ("https://github.com/ggml-org/llama.cpp.git", "master"),
    # NVIDIA's model card builds Dory 2.0 from this branch (ggml-org/llama.cpp#32766 is not merged yet)
    "dory": ("https://github.com/shan18/llama.cpp.git", "nemotron-academia"),
}


def _bc_log(msg):
    print("[" + TAG + "] " + msg, flush=True)


def _bc_run(cmd, **kw):
    _bc_log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


_SOURCE_SHAS = {}


def _bc_source_sha(fork):
    """Head of a fork's branch, so a cached build expires when the fork moves. Not for upstream: its master
    moves all day (every VM would rebuild) and its usual source is the official release anyway."""
    if fork == "upstream":
        return ""
    if fork not in _SOURCE_SHAS:
        sha = ""
        try:
            out = subprocess.run(["git", "ls-remote", _FORKS[fork][0], _FORKS[fork][1]],
                                 capture_output=True, text=True, check=True, timeout=30).stdout.split()
            if out and re.match(r"^[0-9a-f]{40}$", out[0]):
                sha = out[0][:10]
        except Exception:
            pass
        _SOURCE_SHAS[fork] = sha
    return _SOURCE_SHAS[fork]


def bc_key():
    """(fork, compute capability, CUDA version, cache file name) of THIS machine and config."""
    fork = str(CONFIG.get("fork") or "")
    if fork not in _FORKS:
        fork = "turbo" if "turbo" in str(CONFIG.get("ctk", "")) else "upstream"
    cap = ""
    try:
        cap = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0].replace(".", "")
    except Exception:
        pass
    cuda = "none"
    try:
        nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else "nvcc")
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
        cuda = out.split("release ")[1].split(",")[0].strip()
    except Exception:
        pass
    sha = _bc_source_sha(fork)
    source = fork + ("-" + sha if sha else "")
    return fork, cap, cuda, "llama-server-%s-sm%s-cuda%s.tar.gz" % (source, cap or "cpu", cuda)


def _bc_repo():
    return (os.environ.get("MODSERVE_BIN_REPO") or str(CONFIG.get("bin_repo") or "")).strip()


def _bc_is_owned(api, repo):
    if "/" not in repo:
        return False
    who = api.whoami()
    return repo.split("/")[0] in [who.get("name", "")] + [o.get("name", "") for o in who.get("orgs", [])]


def _bc_extract(path, target):
    """Unpack `path` only if it holds exactly the binary (no other members, no paths): never trust a tarball blindly."""
    dest_dir = os.path.dirname(target)
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(path, "r:gz") as tar:
        members = tar.getmembers()
        if [m.name for m in members] != [os.path.basename(target)] or not members[0].isfile():
            raise RuntimeError("unexpected cache contents")
        tar.extractall(dest_dir, members=members, filter="data")
    os.chmod(target, 0o755)


def _bc_fetch_release(target):
    base = (os.environ.get("MODSERVE_RELEASE_URL") or str(CONFIG.get("release_url") or "")).rstrip("/")
    fork, _cap, cuda, _name = bc_key()
    if not base or cuda == "none":
        return None  # no release configured: nothing to try
    if not base.startswith("https://"):
        raise RuntimeError("release URL must use https://")
    name = "llama-server-%s-cuda%s.tar.gz" % (fork, cuda.split(".")[0])
    import tempfile
    with urllib.request.urlopen(base + "/" + name + ".sha256", timeout=20) as resp:
        want = resp.read(256).decode().split()[0].lower()
    if len(want) != 64 or not all(c in "0123456789abcdef" for c in want):
        raise RuntimeError("invalid sha256 digest for the prebuilt release")
    h = hashlib.sha256()
    fd, dest = tempfile.mkstemp(prefix="llama-server-", suffix=".tar.gz")
    try:
        with urllib.request.urlopen(base + "/" + name, timeout=60) as resp, os.fdopen(fd, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != want:
            raise RuntimeError("sha256 mismatch for the prebuilt release")
        _bc_extract(dest, target)
    finally:
        if os.path.exists(dest):
            os.unlink(dest)
    return "prebuilt release"


def _bc_fetch_hf(target):
    repo = _bc_repo()
    if not repo:
        return None
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN") or None
    if not _bc_is_owned(HfApi(token=token), repo):  # the cache is an executable: only a repo owned by this token's user/orgs
        _bc_log("not using %s: it is not owned by the HF token's user or orgs" % repo)
        return None
    path = hf_hub_download(repo, filename=bc_key()[3], repo_type="model", token=token)
    _bc_extract(path, target)
    return "Hugging Face " + repo


def fetch_cached_binary(target):
    for label, fn in (("release", _bc_fetch_release), ("HF", _bc_fetch_hf)):
        try:
            source = fn(target)
        except Exception as exc:
            _bc_log("no cached binary from %s (%s)" % (label, type(exc).__name__))
            continue
        if source:
            stamp_binary_fork(target)
            _bc_log("using cached llama-server from " + source)
            return target
    return None


_OFFICIAL_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
_OFFICIAL_PREFIX = "https://github.com/ggml-org/llama.cpp/releases/download/"
_OFFICIAL_MIN_DRIVER = 570  # the official CUDA 12.8 build needs R570 or newer


def _bc_driver_major():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        return int(out.split(".")[0])
    except Exception:
        return 0


def _bc_get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "modserve", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


def _bc_pick_official():
    """(tag, llama asset, cudart asset) of the newest ggml-org release that ships the Ubuntu CUDA 12.8 build."""
    pin = str(CONFIG.get("llama_build") or "").strip()
    if pin and not re.match(r"^[A-Za-z0-9._-]+$", pin):
        raise RuntimeError("invalid llama_build")
    releases = [_bc_get_json(_OFFICIAL_API + "/tags/" + pin)] if pin else _bc_get_json(_OFFICIAL_API + "?per_page=8")
    for rel in releases:
        tag = str(rel.get("tag_name", ""))
        if not re.match(r"^[A-Za-z0-9._-]+$", tag):
            continue
        assets = {a.get("name"): a for a in rel.get("assets", [])}
        main = "llama-%s-bin-ubuntu-cuda-12.8-x64.tar.gz" % tag
        rt = "cudart-llama-%s-bin-ubuntu-cuda-12.8-x64.tar.gz" % tag
        if main in assets and rt in assets:
            return tag, assets[main], assets[rt]
    return None


def _bc_download_asset(asset, dest):
    url = str(asset.get("browser_download_url", ""))
    digest = str(asset.get("digest", ""))
    if not url.startswith(_OFFICIAL_PREFIX) or not digest.startswith("sha256:"):
        raise RuntimeError("release asset without a checkable sha256")
    h = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "modserve"}), timeout=60) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != digest.split(":", 1)[1].lower():
        raise RuntimeError("sha256 mismatch for " + str(asset.get("name")))


def _bc_unpack_flat(path, dest):
    """Extract a tarball whose single top folder is dropped; only files and relative symlinks inside it."""
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")[1:]
            if not parts or not parts[0]:
                continue  # the top folder itself
            if any(p in ("", "..") for p in parts) or m.name.startswith("/"):
                raise RuntimeError("unsafe path in release tarball")
            if m.issym():
                if m.linkname.startswith("/") or ".." in m.linkname.split("/"):
                    raise RuntimeError("unsafe symlink in release tarball")
            elif not m.isfile():
                continue
            m.name = "/".join(parts)
            try:
                tar.extract(m, dest, filter="data")
            except TypeError:  # Python without extraction filters (< 3.10.12): the checks above already ran
                tar.extract(m, dest)


def fetch_official_release(target):
    """Upstream fork only: the official ggml-org Ubuntu CUDA release instead of a 10-15 min build.

    Dynamic libraries live next to the binary, so `target` becomes a tiny wrapper that sets LD_LIBRARY_PATH.
    Any problem returns None and the caller carries on with the cache / the build.
    """
    fork, cap, _cuda, _name = bc_key()
    if fork != "upstream" or not cap:
        return None
    major = _bc_driver_major()
    if major < _OFFICIAL_MIN_DRIVER:
        _bc_log("official release needs an NVIDIA driver >= R%d (this VM has R%d): not using it" % (_OFFICIAL_MIN_DRIVER, major))
        return None
    try:
        picked = _bc_pick_official()
        if not picked:
            return None
        tag, main, rt = picked
        folder = os.path.join(os.path.dirname(target), "llama-official")
        shutil.rmtree(folder, ignore_errors=True)
        import tempfile
        for asset in (main, rt):
            fd, archive = tempfile.mkstemp(prefix="llama-official-", suffix=".tar.gz")
            os.close(fd)
            try:
                _bc_download_asset(asset, archive)
                _bc_unpack_flat(archive, folder)
            finally:
                if os.path.exists(archive):
                    os.remove(archive)
        binary = folder + "/llama-server"
        os.chmod(binary, 0o755)
        env = dict(os.environ, LD_LIBRARY_PATH=folder + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))
        subprocess.run([binary, "--version"], env=env, check=True, capture_output=True, timeout=90)  # glibc / libs really load here
        devices = subprocess.run([binary, "--list-devices"], env=env, capture_output=True, text=True, timeout=90)
        if "cuda" not in (devices.stdout + devices.stderr).lower():
            raise RuntimeError("the official build does not see the CUDA device")
        with open(target, "w") as fh:
            fh.write("#!/bin/sh\nexport LD_LIBRARY_PATH=%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\nexec %s \"$@\"\n"
                     % (shlex.quote(folder), shlex.quote(binary)))
        os.chmod(target, 0o755)
        stamp_binary_fork(target)
        _bc_log("using the official llama.cpp release " + tag + " (no build)")
        return target
    except Exception as exc:
        _bc_log("official release not usable (%s: %s); falling back" % (type(exc).__name__, str(exc)[:120]))
        return None


def start_server(cmd):
    """Launch llama-server keeping its output: shown while it starts, and its tail is replayed if it dies early."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    proc.tail = collections.deque(maxlen=60)
    proc.verbose = True

    def pump():
        for line in proc.stdout:
            line = line.rstrip()
            proc.tail.append(line)
            if proc.verbose:
                print("[server] " + line, flush=True)

    proc.pump = threading.Thread(target=pump, daemon=True)
    proc.pump.start()
    return proc


def server_started(proc, failed):
    """Stop echoing once the server is up; on failure make sure the last lines were shown."""
    proc.verbose = False
    if failed:
        proc.pump.join(3)
        _bc_log("last server output:")
        for line in list(proc.tail)[-25:]:
            print("[server] " + line, flush=True)


def stamp_binary_fork(target, fork=None):
    """Record which fork produced `target` so a reused VM never runs an `upstream` binary for a `turbo`/`dory` model."""
    try:
        with open(target + ".fork", "w") as fh:
            fh.write((fork or bc_key()[0]) + "\n")
    except OSError:
        pass


def reusable_binary(candidate):
    """Return an already-installed `llama-server` only when it matches the fork this run needs."""
    wanted = bc_key()[0]
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        stamped = ""
        try:
            with open(candidate + ".fork") as fh:
                stamped = fh.read().strip()
        except OSError:
            stamped = "upstream"  # unstamped pre-installed binary is assumed upstream
        if stamped == wanted:
            return candidate
        _bc_log("existing %s is for fork '%s', need '%s': replacing it" % (candidate, stamped or "?", wanted))
        return None
    if wanted == "upstream":
        existing = shutil.which("llama-server")
        if existing:
            has_cuda = False
            try:
                has_cuda = subprocess.run(["nvidia-smi"], capture_output=True, timeout=10).returncode == 0
            except Exception:
                has_cuda = False
            if has_cuda:
                try:
                    devices = subprocess.run([existing, "--list-devices"], capture_output=True, text=True, timeout=30)
                except Exception:
                    return None
                if devices.returncode != 0 or "cuda" not in ((devices.stdout or "") + (devices.stderr or "")).lower():
                    _bc_log("system %s does not report CUDA devices; not reusing it" % existing)
                    return None
            return existing
    return None


def resolve_prebuilt(target):
    """A ready llama-server without compiling: official release (upstream), then the own cache; None = build it."""
    return fetch_official_release(target) or fetch_cached_binary(target)


def publish_cached_binary(target):
    repo = _bc_repo()
    if not repo:
        return
    try:
        with open(target, "rb") as fh:
            magic = fh.read(4)
    except OSError as exc:
        _bc_log("build cache not published: could not read %s (%s)" % (target, type(exc).__name__))
        return
    if magic != b"\x7fELF":
        _bc_log("build cache not published: %s is not an ELF binary" % target)
        return
    import tempfile
    name = bc_key()[3]
    fd, archive = tempfile.mkstemp(prefix="llama-cache-", suffix=".tar.gz")
    os.close(fd)
    try:
        try:
            with tarfile.open(archive, "w:gz") as tar:  # python's tarfile: exactly one member, no extended attributes
                tar.add(target, arcname=os.path.basename(target), filter=lambda ti: (setattr(ti, "uid", 0), setattr(ti, "gid", 0), ti)[2])
        except Exception as exc:
            _bc_log("could not pack the build cache (%s)" % type(exc).__name__)
            return
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ.get("HF_TOKEN") or None)
            if not _bc_is_owned(api, repo):
                _bc_log("build cache not published: %s is not owned by the HF token's user or orgs" % repo)
                return
            api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
            if not api.repo_info(repo, repo_type="model").private:  # exist_ok does not make an existing public repo private
                _bc_log("build cache not published: %s is public" % repo)
                return
            api.upload_file(path_or_fileobj=archive, path_in_repo=name, repo_id=repo, repo_type="model")
            _bc_log("published build cache: %s/%s" % (repo, name))
        except Exception as exc:
            _bc_log("could not publish build cache (%s): %s" % (type(exc).__name__, exc))
    finally:
        if os.path.exists(archive):
            os.unlink(archive)
'''
