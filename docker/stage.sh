#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
context=${1:?Usage: stage.sh EMPTY_BUILD_CONTEXT}
mkdir -p "$context"
context=$(realpath "$context")
if [[ -n "$(ls -A "$context")" ]]; then
    echo "Build context must be empty: $context" >&2
    exit 2
fi
conda_root=$(realpath "${AE_CONDA_ROOT:-$HOME/miniconda3}")
vendor_root=${AE_VENDOR_ROOT:-$root/third_party}
copy_tree() {
    local source
    source=$(realpath -e "$1")
    local destination=$2
    shift 2
    mkdir -p "$destination"
    local link_options=()
    if [[ "$(stat -c %d "$source")" == "$(stat -c %d "$destination")" ]]; then
        link_options+=(--link-dest="$source")
    fi
    rsync -aH "${link_options[@]}" "$@" "$source/" "$destination/"
}
filters=(--exclude=.git --exclude=__pycache__ --exclude='*.pyc' --exclude='*.log')
app="$context/project"
mkdir -p "$app" "$context/vgg" "$context/toolkits"
cp artifact.py table_iv.py table_vi.py reproduce_all.sh README.md ARTIFACT_EVALUATION.md MANIFEST.md "$app/"
mkdir -p "$app/docker"
cp docker/README.md docker/run.sh "$app/docker/"
for dir in artifactlib configs datasets environment methods ours tools; do
    copy_tree "$root/$dir" "$app/$dir" "${filters[@]}" --exclude=/data
done
mkdir -p "$app/assets/metric_weights" "$app/checkpoints" "$app/third_party"
cp assets/metric_weights/vgg_lpips_v0.1.pth "$app/assets/metric_weights/"
cp third_party/{README.md,repos.lock.json} "$app/third_party/"
copy_tree "$root/third_party/patches" "$app/third_party/patches"
cp checkpoints/{README.md,install_pretrained.py} "$app/checkpoints/"

echo "Staging the TABLE IV and TABLE VI checkpoint packages"
mapfile -t scenes < <(python3 -c 'import json; print(*(s for d in json.load(open("configs/datasets.json"))["datasets"].values() for s in d["scenes"]), sep="\n")')
test "${#scenes[@]}" -gt 0
for method in vanilla_3dgs lightgaussian rdo_gaussian compact3dgs fcgs c3dgs react_unpruned react_pruned; do
    for scene in "${scenes[@]}"; do
        copy_tree "$root/checkpoints/$method/$scene" "$app/checkpoints/$method/$scene" "${filters[@]}"
    done
done
for variant in video_only texture_bc1; do
    for scene in "${scenes[@]}"; do
        source="$root/checkpoints/ours/ablations/$variant/$scene"
        if [[ -d "$source" ]]; then
            copy_tree "$source" "$app/checkpoints/ours/ablations/$variant/$scene" "${filters[@]}"
        fi
    done
done

echo "Staging the method checkouts and compiled codecs"
for repo in gaussian-splatting LightGaussian RDO-Gaussian Compact-3DGS FCGS C3DGS REACT; do
    checkout="$root/third_party/$repo"
    if [[ ! -d "$checkout" ]]; then
        checkout="$vendor_root/$repo"
    fi
    copy_tree "$checkout" "$app/third_party/$repo" "${filters[@]}" --exclude=/codec_paths.env
done
nvtt=${AE_NVTT_ROOT:-$root/third_party/.react-build-deps/nvtt-3.2.5}
mkdir -p "$app/third_party/.react-build-deps/nvtt-3.2.5"
cp -L "$nvtt/libnvtt.so.30205" "$nvtt/LICENSE.TXT" "$app/third_party/.react-build-deps/nvtt-3.2.5/"
cp -L "${AE_VGG_WEIGHTS:-$HOME/.cache/torch/hub/checkpoints/vgg16-397923af.pth}" "$context/vgg/vgg16-397923af.pth"

echo "Staging Conda and the seven method environments"
envs=(gs lightgaussian rdo_3dgs compact3dgs fcgs c3dgs react)
if [[ "${AE_RELOCATE:-0}" == 1 ]]; then
    pack_env() {
        local source=$1 output=$2 prefix=$3
        echo "Relocating ${source##*/} to $prefix"
        # The pinned metrics stack replaces some Conda files through pip.
        local options=(--prefix "$source" --dest-prefix "$prefix"
                       --ignore-missing-files --exclude '.condarc*' --exclude '*/__pycache__/*')
        conda-pack "${options[@]}" --format no-archive --output "$output"
        if [[ ! -s "$output/conda-meta/history" || ! -x "$output/bin/python" ]]; then
            echo "Retrying incomplete directory pack as a tar archive"
            find "$output" -depth -delete
            mkdir -p "$output"
            conda-pack "${options[@]}" --format tar --output "$output.tar"
            tar -xf "$output.tar" -C "$output"
            unlink "$output.tar"
        fi
        test -s "$output/conda-meta/history"
        test -x "$output/bin/python"
    }
    pack_env "$conda_root" "$context/conda" "$AE_CONDA_PREFIX"
    mkdir -p "$context/conda/envs"
    for env in "${envs[@]}"; do
        pack_env "$conda_root/envs/$env" "$context/conda/envs/$env" "$AE_CONDA_PREFIX/envs/$env"
        # conda-pack otherwise mixes the cached Pillow build with the pinned
        # pip installation that the evaluation workers use.
        for site in "$conda_root/envs/$env"/lib/python*/site-packages; do
            [[ -L "${site%/site-packages}" || ! -d "$site/PIL" ]] && continue
            relative=${site#"$conda_root/"}
            copy_tree "$site/PIL" "$context/conda/$relative/PIL" "${filters[@]}" --delete
        done
    done
    # Replace the encoder's build-machine runpath on an independent copy.
    bc_tool="$app/third_party/REACT/gaussian-splatting/tmu_sh/nvtt_bc6h_tool"
    cp -p "$bc_tool" "$bc_tool.relocated"
    patchelf --set-rpath '$ORIGIN/../../../.react-build-deps/nvtt-3.2.5' "$bc_tool.relocated"
    mv "$bc_tool.relocated" "$bc_tool"
    # Generated build descriptions are unnecessary for the bundled codecs.
    find "$app/third_party/REACT/video_codec_build" -type d -name CMakeFiles -prune -exec sh -c 'for dir do find "$dir" -depth -delete; done' sh {} +
    find "$app/third_party/REACT/video_codec_build" -type f \
        \( -name Makefile -o -name cmake_install.cmake -o -name CMakeCache.txt \) -delete

    # Strip source-machine paths from provenance records without editing the
    # original environments or checkpoints hard-linked into the context.
    python3 - "$app" "$context/conda" "$root" "$conda_root" "$AE_CONDA_PREFIX" <<'PY'
import sys
from itertools import chain
from pathlib import Path

app, conda, source_project, source_conda, target_conda = sys.argv[1:]
app, conda = Path(app), Path(conda)
mappings = (
    (source_conda + "/", target_conda + "/"),
    (source_project + "/", "/opt/react/"),
    (str(Path.home()) + "/", "/build/"),
)
records = chain(
    (app / "checkpoints").rglob("*.json"),
    (app / "third_party").rglob("SOURCES.txt"),
    conda.glob("conda-meta/*"),
    conda.glob("envs/*/conda-meta/*"),
    conda.rglob("direct_url.json"),
)
for path in records:
    if not path.is_file() or path.is_symlink():
        continue
    original = path.read_bytes()
    cleaned = original
    for old, new in mappings:
        cleaned = cleaned.replace(old.encode(), new.encode())
    if cleaned != original:
        temporary = path.with_name(path.name + ".relocated")
        temporary.write_bytes(cleaned)
        temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
PY
else
    copy_tree "$conda_root" "$context/conda" "${filters[@]}" --exclude=/pkgs --exclude=/envs --exclude='/.condarc*'
    for env in "${envs[@]}"; do
        copy_tree "$conda_root/envs/$env" "$context/conda/envs/$env" "${filters[@]}"
    done
fi

echo "Staging the CUDA toolkits"
for version in 12.1 13.0; do
    copy_tree "/usr/local/cuda-$version" "$context/toolkits/cuda-$version" --exclude='/nsight-*' --exclude=/doc
done
