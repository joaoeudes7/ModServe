# Kaggle provider (`kaggle`)

Status: implemented. Code: `src/providers/kaggle.py`, tests: `tests/test_kaggle.py`.
Shared concepts (machines, fit, value, quota): [MACHINES.md](MACHINES.md). Startup comparison with
the other providers: [PROVIDER_STARTUP.md](PROVIDER_STARTUP.md).

## 1. Scope

- Free weekly GPU quota (`kaggle quota`: 30 GPU h/week) through the official `kaggle` CLI (≥ 2.x).
- Registered in `PROVIDERS`, so `--provider kaggle`, `modserve use kaggle`, the TUI switcher,
  Connect screen and Settings pick it up with no special cases (`ProviderInfo.external_runner`).
- Not supported (CLI has no API): `deploy`, `extend`, persistent volumes, `--keep-alive`.
- Kaggle runs its own container: no custom Docker images. For forks (ik_llama, TurboQuant …) use Modal.

## 2. Provider metadata

```python
KAGGLE_INFO = ProviderInfo(
    name="kaggle", cost_unit="free", external_runner=True,
    login_cmd=("kaggle", "auth", "login"), pip_package="kaggle",
    supports_deploy=False, supports_extend=False, supports_persistent_volumes=False, ...)
KAGGLE_GPU_TIERS = {"CPU": machine_tier("CPU", vram=30, cu_per_hour=0.0),
                    "T4":  machine_tier("T4", count=2, cu_per_hour=0.0)}   # NvidiaTeslaT4 == "GPU T4 x2"
KAGGLE_ACCELERATOR = "NvidiaTeslaT4"        # `kaggle kernels push --accelerator`
```

`TpuV5E8` exists on Kaggle but llama.cpp cannot use TPUs, so it is not offered. `P100` is retired
(the CLI warns and substitutes), so it is not offered either.

## 3. Execution flow

```
run ─► ensure_auth ─► quota check ─► stage {kernel-metadata.json, server.py}
    ─► kaggle kernels push -p DIR [--accelerator NvidiaTeslaT4] -t TIMEOUT_SECS
    ─► kaggle kernels logs -f USER/modserve-SID   (until "Public URL: https://…", ≤ 10 min)
    ─► prints  URL: / API:   (same shape as Modal and Colab)
```

`kernel-metadata.json`: `kernel_type: script`, `is_private: true`, `enable_internet: true`,
`enable_gpu` per machine, `machine_shape: NvidiaTeslaT4` for GPU.

`server.py` (template with a `__CONFIG_JSON__` placeholder, config fields = `SessionConfig`):

1. `pip install huggingface-hub hf-xet`; secrets from `kaggle_secrets` (`HF_TOKEN`, `MODSERVE_API_KEY`), env fallback.
2. `llama-server`: `PATH`, else clone + `cmake` build with CUDA (`-DCMAKE_CUDA_ARCHITECTURES=75`, ~10 min first run).
3. Download the GGUF (or `-hf <repo>`), start `llama-server` on `127.0.0.1` with the session flags
   plus `extra_args` (Settings → "extra server args").
4. `cloudflared` quick tunnel (stdout drained in a thread) → prints `[kaggle] Public URL: …`.
5. Runs until `timeout` or the server exits; terminates both processes.

## 4. Authentication

```python
KaggleProvider._has_credentials() = legacy (KAGGLE_USERNAME+KAGGLE_KEY | ~/.kaggle/kaggle.json)
                                  or token (KAGGLE_API_TOKEN | ~/.kaggle/access_token)
                                  or `kaggle config view` exits 0            # OAuth cache, 30 s cache
```

TUI Connect → Kaggle runs `kaggle auth login` (browser OAuth). The provider `api_key` in
`providers/kaggle.json` is the **server** key (protects the tunnel), never a Kaggle credential.
Username (for the kernel id) comes from the legacy sources, else the `username` line of `kaggle config view`.

## 5. Command mapping

| modserve | Kaggle CLI |
|---|---|
| `auth` | `kaggle auth login` |
| `run` | push + logs (above) |
| `ps` | `kaggle kernels list --mine -s modserve-` |
| `cancel SID` | `kaggle kernels delete USER/modserve-SID -y` (only `modserve-*`) |
| `open SID` | opens `https://www.kaggle.com/code/USER/modserve-SID` |
| `usage` | `kaggle quota` (used / left / reset) |
| `deploy`, `extend` | message: not supported |

## 6. Errors

| Case | Behaviour |
|---|---|
| CLI missing | message with install command; TUI Connect → `i` installs it |
| Quota 0, or `--timeout` > hours left | `run` refuses and suggests a shorter `--timeout` |
| Does not fit the 2×T4 (≈ 27 GB usable) | auto-select error "no machine fits"; `--force` bypasses |
| Queued / instant failure | check phone verification (required for GPU + internet) and the quota |
| Secrets | kernels are always private; `--api-key` is redacted in logs |

## 7. Tests (`tests/test_kaggle.py`, no network)

metadata + push command, script compiles, credential sources, token / OAuth auth, quota parsing
and the over-quota refusal, public-URL parsing, `cancel` deletes only `modserve-*`, machine
catalog (2×T4 = 32 GB), registry entry.
