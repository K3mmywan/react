#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
docker_command=(docker)
if [[ "${AE_DOCKER_SUDO:-0}" == 1 ]]; then
    docker_command=(sudo docker)
fi
mkdir -p runs
if [[ -z "${ARTIFACT_DATA_ROOT:-}" ]]; then
    mkdir -p datasets/data
fi
dataset_root=$(realpath -e "${ARTIFACT_DATA_ROOT:-datasets/data}")
project=/home/chenjingtao/hpca_react_ae

exec "${docker_command[@]}" run --rm --platform linux/amd64 \
    --gpus "device=${AE_GPU:-0}" --shm-size 8g \
    --mount "type=bind,source=$PWD/runs,target=$project/runs" \
    --mount "type=bind,source=$dataset_root,target=$project/datasets/data" \
    "${AE_IMAGE:-react-hpca-ae:latest}" "$@"
