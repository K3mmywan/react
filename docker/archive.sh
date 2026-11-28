#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
docker_command=(docker)
if [[ "${AE_DOCKER_SUDO:-0}" == 1 ]]; then
    docker_command=(sudo docker)
    sudo -v
fi
compress=(gzip -1)
if command -v pigz >/dev/null; then
    compress=(pigz -1 -p "${AE_COMPRESSION_THREADS:-8}")
fi
archive=react-hpca-ae.tar.gz
partial=$(mktemp "./$archive.part.XXXXXXXX")
trap 'rm -f -- "$partial"' EXIT
"${docker_command[@]}" image save "${AE_IMAGE:-react-hpca-ae:latest}" | "${compress[@]}" > "$partial"
chmod 644 "$partial"
mv "$partial" "$archive"
sha256sum "$archive" > "$archive.sha256"
