# PolyStrata + TurboQuant (llama-server CUDA 12)
# Sobrescreva LLAMA_CPP_REPO / LLAMA_CPP_REF / CUDA_ARCHITECTURES conforme necessário.
ARG CUDA_VERSION=12.4.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS build

ARG LLAMA_CPP_REPO=https://github.com/TheTom/llama-cpp-turboquant.git
ARG LLAMA_CPP_REF=feature/turboquant-kv-cache
ARG CUDA_ARCHITECTURES="75;80;86;89;90"
ARG BUILD_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        git \
        libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch "${LLAMA_CPP_REF}" "${LLAMA_CPP_REPO}" llama.cpp

WORKDIR /src/llama.cpp
RUN cmake -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DLLAMA_CURL=ON \
    && cmake --build build --config Release --target llama-server -j "${BUILD_JOBS}"

ARG EXPECT_TURBO=1

# Verificação pós-build opcional: quando EXPECT_TURBO=1, garante suporte a KV turbo
RUN if [ "${EXPECT_TURBO}" = "1" ]; then \
        ./build/bin/llama-server --help 2>&1 | grep -qi "turbo"; \
    fi

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libcurl4 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=build /src/llama.cpp/build/bin/*.so* /usr/local/lib/
RUN ldconfig

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["llama-server"]
