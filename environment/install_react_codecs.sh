#!/usr/bin/env bash
set -euo pipefail

artifact_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
react_root="$artifact_root/third_party/REACT"
gs_root="$react_root/gaussian-splatting"
vendor="$artifact_root/ours/vendor"
metric_requirements="$artifact_root/environment/metric-requirements.txt"
react_requirements="$artifact_root/environment/react-requirements.txt"

: "${VIDEO_CODEC_SDK_ROOT:?Set VIDEO_CODEC_SDK_ROOT to NVIDIA Video Codec SDK}"
: "${NVTT_ROOT:?Set NVTT_ROOT to the extracted NVIDIA Texture Tools directory}"
: "${REACT_CUDA_HOME:=${CUDA_HOME:-/usr/local/cuda-13.0}}"
export CUDA_HOME="$REACT_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
command -v ffmpeg >/dev/null
command -v nvidia-smi >/dev/null
command -v pkg-config >/dev/null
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
pkg-config --exists libavcodec libavformat libavutil
test -f "$NVTT_ROOT/include/nvtt/nvtt.h"
test -f "$VIDEO_CODEC_SDK_ROOT/Samples/CMakeLists.txt"
test -x "$CUDA_HOME/bin/nvcc"

ffmpeg_version=$(ffmpeg -version | awk 'NR==1 {print $3}')
[[ "$ffmpeg_version" == 6.1.1* ]] || {
  echo "FFmpeg 6.1.1 is required; found $ffmpeg_version" >&2; exit 2;
}
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 13\.0' || {
  echo "REACT requires CUDA toolkit 13.0 at REACT_CUDA_HOME; found $CUDA_HOME" >&2; exit 2;
}
sdk_major=$(awk '/^#define NVENCAPI_MAJOR_VERSION/{print $3}' "$VIDEO_CODEC_SDK_ROOT/Interface/nvEncodeAPI.h")
sdk_minor=$(awk '/^#define NVENCAPI_MINOR_VERSION/{print $3}' "$VIDEO_CODEC_SDK_ROOT/Interface/nvEncodeAPI.h")
[[ "$sdk_major.$sdk_minor" == "13.0" ]] || {
  echo "NVIDIA Video Codec SDK API 13.0 is required; found $sdk_major.$sdk_minor" >&2; exit 2;
}
nvtt_version=$(awk '/^#define NVTT_VERSION /{print $3; exit}' "$NVTT_ROOT/include/nvtt/nvtt.h")
[[ "$nvtt_version" == "30205" ]] || {
  echo "NVTT 3.2.5 is required; found header version $nvtt_version" >&2; exit 2;
}
if [[ -d "$NVTT_ROOT/lib" ]]; then
  nvtt_lib="$NVTT_ROOT/lib"
elif compgen -G "$NVTT_ROOT/libnvtt.so*" >/dev/null; then
  nvtt_lib="$NVTT_ROOT"
else
  echo "libnvtt.so not found under $NVTT_ROOT or $NVTT_ROOT/lib" >&2; exit 2
fi

if [[ ! -d "$gs_root/.git" ]]; then
  mkdir -p "$react_root"
  git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting "$gs_root"
fi
git -C "$gs_root" checkout --detach 54c035f7834b564019656c3e3fcc3646292f727d
git -C "$gs_root" submodule update --init --recursive

python - "$vendor" "$react_root" <<'PY'
import shutil, sys
from pathlib import Path
source, target = Path(sys.argv[1]), Path(sys.argv[2])
for path in source.rglob("*"):
    if path.is_file():
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
PY

if ! conda env list | awk '{print $1}' | grep -qx react; then
  conda create -y -n react python=3.10.20 pip=25.2
fi
conda run --no-capture-output -n react python -m pip install \
  torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu130
conda run --no-capture-output -n react python -m pip install -r "$react_requirements"
conda run --no-capture-output -n react python -m pip install --no-deps -r "$metric_requirements"
conda run --no-capture-output -n react python -m pip install -v "$gs_root/submodules/diff-gaussian-rasterization"
conda run --no-capture-output -n react python -m pip install -v "$gs_root/submodules/simple-knn"
native_loader="$react_root/cold_start_bc1_speedy/native_loader"
VIDEO_CODEC_SDK_ROOT="$VIDEO_CODEC_SDK_ROOT" \
  conda run --no-capture-output -n react python -m pip install -v --no-build-isolation "$native_loader"
conda run --no-capture-output -n react python -c \
  'import torch; import bc1_speedy_native_loader; print("bc1_speedy_native_loader import OK")'
g++ -O3 -std=c++17 "$gs_root/tmu_sh/nvtt_bc6h_tool.cpp" -I"$NVTT_ROOT/include" \
  -L"$nvtt_lib" -Wl,-rpath,"$nvtt_lib" -lnvtt -o "$gs_root/tmu_sh/nvtt_bc6h_tool"

codec_build="$react_root/video_codec_build"
cmake -S "$VIDEO_CODEC_SDK_ROOT/Samples" -B "$codec_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$codec_build" --parallel --target AppEncCuda AppDec AppDecMultiFiles

cat > "$react_root/codec_paths.env" <<EOF
export REACT_APPENC="$codec_build/AppEncode/AppEncCuda/AppEncCuda"
export REACT_APPDEC="$codec_build/AppDecode/AppDec/AppDec"
export REACT_APPDEC_MULTIFILE="$codec_build/AppDecode/AppDecMultiFiles/AppDecMultiFiles"
export REACT_BC_TOOL="$gs_root/tmu_sh/nvtt_bc6h_tool"
export REACT_CODEC_ROOT="$react_root"
export REACT_GS_ROOT="$gs_root"
EOF

echo "REACT source installed at $react_root"
echo "Codec paths written to $react_root/codec_paths.env"
echo "Before running REACT: source $react_root/codec_paths.env"
echo "Run: python artifact.py doctor --strict"
