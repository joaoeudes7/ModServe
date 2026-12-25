# Provider Startup Models

Comparison of how `modserve` starts and exposes a Hugging Face GGUF model across current and planned compute providers.

```mermaid
flowchart LR
    M["Modal<br/>(Custom Container + ASGI)"] --> MOut["Scale-to-zero HTTPS<br/>*.modal.direct"]
    C["Google Colab<br/>(Interactive VM + colab exec)"] --> COut["cloudflared HTTPS<br/>or ssh --proxy-mode"]
    K["Kaggle<br/>(Async Script + kernels push)"] --> KOut["cloudflared HTTPS<br/>(log/output URL)"]
    R["RunPod (planned)<br/>(Custom Docker / Serverless)"] --> ROut["Managed HTTPS<br/>or Pod SSH"]
```

---

## Side-by-Side Comparison

| Provider | Execution Model | Custom Docker? | How `modserve` Starts It | Auth Method | Endpoint Exposure | Persistent Cache | Supports `deploy` / `extend` |
|---|---|---|---|---|---|---|---|
| **Modal** (`modal`) | Serverless container (`@app.cls` + ASGI proxy) | **Yes** (`vito974/llama-cpp-turboquant:server-cuda12`) | `modal serve app.py` (dev) / `modal deploy app.py` (persistent) | `modserve auth --provider modal` (`~/.modal.toml` / `MODAL_TOKEN_ID`) | Built-in HTTPS (`*.modal.direct`) | Yes (`hf-cache`, `kv-cache` Volumes) | Yes / Yes |
| **Google Colab** (`colab`) | Interactive VM attached to a kernel | **No** (managed Linux VM) | `colab new -s <sid> --gpu <GPU>` → `colab exec -s <sid> -f server.py --env ...` | Google OAuth2 / ADC via `google-colab-cli` | `cloudflared` quick tunnel (or `colab ssh --proxy-mode`) | No (ephemeral; optional TTY `drivemount`) | No / No |
| **Kaggle** (`kaggle`) | Async managed container (`gcr.io/kaggle-gpu-images/python`) | **No** (managed image only) | Stage `kernel-metadata.json` + `server.py` → `kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4 -t <secs>` | `kaggle auth login` (OAuth), `KAGGLE_API_TOKEN`, or legacy `kaggle.json` | `cloudflared` quick tunnel (URL read from `kaggle kernels logs -f`) | No (ephemeral) | No / No |
| **RunPod** *(planned)* | Custom Docker Pod or Serverless Worker | **Yes** | `runpodctl template create --serverless` → `runpodctl serverless create --template-id <id> --gpu-id <GPU>` (or REST `POST /v2/serverless`) | RunPod API key | Managed Serverless HTTPS or Pod proxy | Yes (Network Volumes) | Yes / Optional |
| **Vast.ai** *(planned)* | Marketplace Docker instance | **Yes** | `vastai search offers` → `vastai create instance <OFFER_ID> --image <IMG> --disk <GB> --ssh --direct` | Vast API key (`vastai set api-key`) | Direct SSH / mapped port / tunnel | Instance disk (host-dependent) | No / Optional |

---

## When to Pick Each Startup Model

- **Need a real OpenAI-compatible API with scale-to-zero, Volumes, and persistent URLs?** → **Modal** (`modal deploy`) or **RunPod Serverless**.
- **Need fast interactive GPU experiments from your terminal using free/CU quota?** → **Google Colab** (`colab new` + `colab exec`).
- **Need predictable free weekly GPU quota (`T4 x2`, 30h/week) without keeping a browser tab open?** → **Kaggle** (`kaggle kernels push --accelerator NvidiaTeslaT4`).
- **Need lowest raw $/hour for long-running custom Docker workloads?** → **Vast.ai**.

---

## Related Docs
- [MAP.md](../MAP.md) — project overview and architecture
- [docs/TUI_SDD.md](TUI_SDD.md) — Textual TUI design
- [docs/MACHINES.md](MACHINES.md) — machine catalog, fit, value and free quota
- [docs/ENGINES.md](ENGINES.md) — images, engines and auto-select
- [docs/KAGGLE_SDD.md](KAGGLE_SDD.md) — Kaggle provider design document
