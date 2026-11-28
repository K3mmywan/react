#!/usr/bin/env bash
set -euo pipefail

artifact_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
third_party="$artifact_root/third_party"
metric_requirements="$artifact_root/environment/metric-requirements.txt"

command -v gcc >/dev/null
command -v cmake >/dev/null
command -v ninja >/dev/null
[[ "$(gcc -dumpfullversion -dumpversion)" == "12.4.0" ]] || {
  echo "GCC 12.4.0 is required" >&2; exit 2;
}
[[ "$(cmake --version | awk 'NR==1 {print $3}')" == "3.28.3" ]] || {
  echo "CMake 3.28.3 is required" >&2; exit 2;
}
[[ "$(ninja --version)" == "1.11.1" ]] || {
  echo "Ninja 1.11.1 is required" >&2; exit 2;
}

declare -A repo_for=(
  [gs]="gaussian-splatting"
  [lightgaussian]="LightGaussian"
  [rdo_3dgs]="RDO-Gaussian"
  [compact3dgs]="Compact-3DGS"
  [fcgs]="FCGS"
  [c3dgs]="C3DGS"
)

default_envs="gs lightgaussian rdo_3dgs compact3dgs fcgs c3dgs"
read -r -a baseline_envs <<< "${ARTIFACT_BASELINE_ENVS:-$default_envs}"

for env_name in "${baseline_envs[@]}"; do
  [[ -n "${repo_for[$env_name]:-}" ]] || { echo "unknown baseline environment: $env_name" >&2; exit 2; }
  repo=${repo_for[$env_name]}
  yaml="$third_party/$repo/environment.yml"
  if conda env list | awk '{print $1}' | grep -qx "$env_name"; then
    echo "reuse Conda environment $env_name"
  else
    conda env create -n "$env_name" -f "$yaml"
  fi
done

# Two upstream files constrain only the Python minor release. Resolve them to
# the exact patch releases recorded by environment/versions.json.
if [[ " ${baseline_envs[*]} " == *" lightgaussian "* ]]; then
  conda install -y -n lightgaussian python=3.9.25
fi

# C3DGS's upstream environment leaves its PyTorch release unconstrained.
# Freeze the last Python-3.8-compatible CUDA-12.1 stack used by this artifact.
if [[ " ${baseline_envs[*]} " == *" c3dgs "* ]]; then
  conda install -y -n c3dgs -c pytorch -c nvidia \
    python=3.8.20 pytorch=2.4.1 torchvision=0.19.1 pytorch-cuda=12.1
fi

for env_name in "${baseline_envs[@]}"; do
  # Exact common metric/runtime packages. lpipsPyTorch is supplied once by the
  # Artifact under methods/vendor, not by an unversioned package-index alias.
  conda run -n "$env_name" python -m pip install --no-deps -r "$metric_requirements"
done

# LightGaussian's VQ inference path uses its compressed rasterizer rather than
# the Vanilla 3DGS extension.  Build both local CUDA extensions explicitly so
# a newly-created environment does not depend on an already-installed wheel.
if [[ " ${baseline_envs[*]} " == *" lightgaussian "* ]]; then
  conda run --no-capture-output -n lightgaussian python -m pip install -v --no-build-isolation \
    "$third_party/LightGaussian/submodules/compress-diff-gaussian-rasterization"
  conda run --no-capture-output -n lightgaussian python -m pip install -v --no-build-isolation \
    "$third_party/LightGaussian/submodules/simple-knn"
  conda run --no-capture-output -n lightgaussian python -c \
    'import diff_gaussian_rasterization, simple_knn._C; print("LightGaussian CUDA extensions import OK")'
fi

python "$artifact_root/environment/fetch_metric_weights.py"

echo "Then run environment/install_react_codecs.sh for REACT."
