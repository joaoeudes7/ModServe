# Docker Images

Pasta dedicada aos `Dockerfile`s e artefatos de build das imagens de referência usadas pelo `modserve` (incluindo os presets exibidos no TUI).

## Estrutura sugerida

Cada imagem deve ficar em sua própria subpasta contendo pelo menos um `Dockerfile` (e scripts/patches auxiliares, se houver):

```text
docker/
├── README.md
├── strata-turboquant/
│   └── Dockerfile
└── polystrata-turboquant/
    └── Dockerfile
```

## Convenções

- Nomeie as subpastas em kebab-case (`<runtime>-<variante>`, ex.: `strata-turboquant`, `polystrata-turboquant`).
- Documente em cada imagem:
  - Arquitetura/GPU alvo (ex.: `CUDA 12`, `sm_80`/`sm_89`).
  - Tipos de KV cache suportados (ex.: `turbo`, `f16`, `q8_0`, `q4_0`).
  - Tag de referência no registry (Docker Hub / GHCR).

## Uso no TUI

Depois de construir e publicar uma imagem, adicione-a em `DOCKER_IMAGE_PRESETS` no arquivo [src/providers/__init__.py](../src/providers/__init__.py) para que ela apareça como opção selecionável no TUI:

```python
DOCKER_IMAGE_PRESETS: list[tuple[str, str]] = [
    ("TurboQuant CUDA 12 (default, turbo KV)", DEFAULT_DOCKER_IMAGE),
    ("llama.cpp upstream CUDA (q8_0/f16 KV)", "ghcr.io/ggml-org/llama.cpp:server-cuda"),
    # ("Strata TurboQuant CUDA 12", "<registry>/strata-turboquant:server-cuda12"),
    # ("PolyStrata TurboQuant CUDA 12", "<registry>/polystrata-turboquant:server-cuda12"),
]
```

Também é possível informar qualquer imagem diretamente pela opção **Custom…** no TUI ou via chave `docker_image` em `~/.config/modserve/config.json`.

## Boas práticas adotadas

- **Multi-stage build:** compila em `nvidia/cuda:<versão>-devel` e copia apenas o binário `llama-server` e `.so`s para `nvidia/cuda:<versão>-runtime`.
- **Branch explícita do TurboQuant:** sempre usar `feature/turboquant-kv-cache` (a branch `master` upstream não inclui os kernels `turbo2`/`turbo3`/`turbo4`).
- **Arquiteturas CUDA explícitas:** definir `CUDA_ARCHITECTURES` (ex.: `"75;80;86;89;90"`) em vez de `"native"` para builds reprodutíveis em CI/cloud.
- **Verificação pós-build opcional (`EXPECT_TURBO`):** com `EXPECT_TURBO=1` (padrão), o build valida `llama-server --help | grep -qi turbo`. Para imagens sem TurboQuant, passe `--build-arg EXPECT_TURBO=0`.
- **Healthcheck:** o runtime inclui `HEALTHCHECK` em `/health` na porta `8080`.

## Build e verificação

```bash
docker build \
  -t <registry>/strata-turboquant:server-cuda12 \
  -f docker/strata-turboquant/Dockerfile \
  docker/strata-turboquant

# Confirmar suporte a KV turbo
docker run --rm <registry>/strata-turboquant:server-cuda12 --help 2>&1 | grep -i turbo
```
