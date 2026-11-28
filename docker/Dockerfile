FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates git ffmpeg libgl1 libglib2.0-0t64 libgomp1 libnuma1 \
       libopenblas0 pkg-config cmake ninja-build gcc-12 g++-12 libc6-dev \
    && ln -s /usr/bin/gcc-12 /usr/local/bin/gcc \
    && ln -s /usr/bin/g++-12 /usr/local/bin/g++ \
    && find /var/lib/apt/lists -type f -delete

ARG AE_CONDA_PREFIX=/opt/conda
ARG AE_PROJECT_PATH=/opt/react
ARG AE_LEGACY_PROJECT_PATH
ENV PATH=${AE_CONDA_PREFIX}/bin:/usr/local/cuda-13.0/bin:${PATH} \
    HOME=/root \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

WORKDIR ${AE_PROJECT_PATH}
COPY toolkits/ /usr/local/
COPY conda/ ${AE_CONDA_PREFIX}/
COPY vgg/ /root/.cache/torch/hub/checkpoints/
COPY project/ ./

RUN ln -s /usr/local/cuda-12.1 /usr/local/cuda \
    && if [[ -n "$AE_LEGACY_PROJECT_PATH" ]]; then \
        mkdir -p "$(dirname "$AE_LEGACY_PROJECT_PATH")" \
        && ln -s "$AE_PROJECT_PATH" "$AE_LEGACY_PROJECT_PATH"; \
    fi \
    && python tools/validate_artifact.py \
    && ./reproduce_all.sh --dry-run > /tmp/ae-dry-run.log \
    && rm -rf runs /tmp/ae-dry-run.log

CMD ["./reproduce_all.sh"]
