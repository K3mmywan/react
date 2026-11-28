#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
docker_command=(docker)
if [[ "${AE_DOCKER_SUDO:-0}" == 1 ]]; then
    docker_command=(sudo docker)
    sudo -v
fi

context=$(mktemp -d "$PWD/.context.XXXXXXXX")
trap 'rm -rf -- "$context"' EXIT
./stage.sh "$context"

"${docker_command[@]}" build --platform linux/amd64 --progress=plain -f Dockerfile \
    -t "${AE_IMAGE:-react-hpca-ae:latest}" "$context"
