#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -f ../.env.local ]]; then
    set -a
    source ../.env.local
    set +a
fi
AE_CONDA_ROOT=$(realpath -e "${AE_CONDA_ROOT:-$HOME/miniconda3}")
AE_CONDA_PREFIX=$AE_CONDA_ROOT
if [[ "${AE_RELOCATE:-0}" == 1 ]]; then
    AE_CONDA_PREFIX=/opt/conda
    AE_PROJECT_PATH=/opt/react
    AE_LEGACY_PROJECT_PATH=
fi
export AE_CONDA_ROOT AE_CONDA_PREFIX
docker_command=(docker)
if [[ "${AE_DOCKER_SUDO:-0}" == 1 ]]; then
    docker_command=(sudo docker)
    sudo -v
fi

context=$(mktemp -d "$PWD/.context.XXXXXXXX")
trap 'rm -rf -- "$context"' EXIT
./stage.sh "$context"

"${docker_command[@]}" build --platform linux/amd64 --progress=plain -f Dockerfile \
    --build-arg "AE_CONDA_PREFIX=$AE_CONDA_PREFIX" \
    --build-arg "AE_PROJECT_PATH=${AE_PROJECT_PATH:-/opt/react}" \
    --build-arg "AE_LEGACY_PROJECT_PATH=${AE_LEGACY_PROJECT_PATH:-}" \
    -t "${AE_IMAGE:-react-hpca-ae:latest}" "$context"
