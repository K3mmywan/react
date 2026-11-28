# RTX 3090 environment

The reference machine uses one NVIDIA GeForce RTX 3090 (24 GB). The validated
installation has NVIDIA driver 595.84, CUDA 12.1 for C3DGS/modern
extensions, CUDA 13.0 for the REACT texture/NVDEC components, and FFmpeg 6.1.1.
Exact driver patch versions are not a metric input; CUDA extensions must be
rebuilt on the evaluation machine. `environment/versions.json` is the
machine-readable version contract. The setup scripts reject mismatched
reproduction-critical codec/toolkit versions rather than silently continuing.

Run from the artifact root:

```bash
bash environment/clone_repositories.sh
bash environment/create_environments.sh
export VIDEO_CODEC_SDK_ROOT=/path/to/Video_Codec_SDK_13.0
export NVTT_ROOT=/path/to/nvtt-3.2.5
bash environment/install_react_codecs.sh
source third_party/REACT/codec_paths.env
python artifact.py doctor --strict
```

`create_environments.sh` deliberately creates one Conda environment per
method because the public baselines pin incompatible Python, PyTorch, and CUDA
versions. Reusing a single environment changes extension builds and is not a
supported reproduction path.

The dependency layers are intentionally explicit:

- every upstream repository is fixed by `third_party/repos.lock.json`;
- upstream baseline Python/Torch/CUDA versions come from that commit's
  `environment.yml`, except C3DGS's previously unconstrained PyTorch stack,
  which is fixed to PyTorch 2.4.1 / torchvision 0.19.1 / CUDA 12.1;
- `metric-requirements.txt` and `react-requirements.txt` contain exact direct-package versions;
- REACT uses Python 3.10 and PyTorch 2.10.0/torchvision 0.25.0/torchaudio
  2.10.0 from the cu130 index;
- `fetch_metric_weights.py` fetches immutable LPIPS-VGG files and validates
  their SHA-256 digests. No metric implementation is taken from the active
  method repository.

## 3DGS and baseline environments

The repository-pinned `environment.yml` file is used for Vanilla 3DGS,
LightGaussian, RDO-Gaussian, Compact-3DGS, FCGS, and
C3DGS. The script renames
environments to the stable names consumed by the Artifact adapters.

FCGS also requires the MPEG G-PCC `tmc3` executable. Follow the G-PCC
installation section of the locked `third_party/FCGS/README.md` and check
that `conda run -n fcgs tmc3 --help` can find it when evaluating FCGS.
RDO-Gaussian evaluation of `truck` and `treehill` requires AVX-512 support
in the CPU and PyTorch build.

## Video and texture codecs

REACT requires:

- NVIDIA Video Codec SDK headers and an NVDEC/NVENC-capable driver;
- the included CUDA decoder/preprocessing extension;
- NVIDIA Texture Tools Exporter command-line tools for BC1/BC7 encoding;
- FFmpeg with HEVC support for validation and software fallback;
- FFmpeg development headers (`libavcodec-dev`, `libavformat-dev`, and
  `libavutil-dev`) for the included NVDEC loader;
- the locally patched REACT rasterizer in `third_party/REACT`.

The release versions are NVIDIA Video Codec SDK API 13.0 and NVTT 3.2.5
(`NVTT_VERSION=30205`). `install_react_codecs.sh` checks those headers, CUDA
13.0, and FFmpeg 6.1.1 before compiling.

Set `NVTT_ROOT` to the extracted NVIDIA Texture Tools directory and
`VIDEO_CODEC_SDK_ROOT` to the NVIDIA Video Codec SDK before running
`environment/install_react_codecs.sh`. The script creates
`third_party/REACT`, overlays the supplied REACT source, and builds the CUDA
extension, AppEncCuda, AppDec, AppDecMultiFiles, and the BC texture tool. It
writes the resolved paths to `third_party/REACT/codec_paths.env`; source that
file before compression/evaluation. The Artifact does not redistribute the
NVIDIA SDK or Texture Tools binaries.

If the system default CUDA symlink does not match the CUDA version reported by
`conda run -n react python -c 'import torch; print(torch.version.cuda)'`, set
`REACT_CUDA_HOME` explicitly. The reference configuration uses:

```bash
export REACT_CUDA_HOME=/usr/local/cuda-13.0
```

On Ubuntu, install the native build prerequisites before running the script:

```bash
sudo apt-get install build-essential cmake ninja-build \
  libavcodec-dev libavformat-dev libavutil-dev
```

The online path uses NVDEC. Software decoding is a correctness fallback only
and must not be used for the reported CSL/FPS rows.
