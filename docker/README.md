# REACT Docker image

Clone the repository to get the launcher, then pull the prebuilt image and
start the full evaluation.

```bash
git clone https://github.com/K3mmywan/react.git
cd react
docker pull cjtkemmy/react:latest
export AE_IMAGE=cjtkemmy/react:latest
./docker/run.sh
```

Use an image built from the nine-row TABLE VI revision. You can select
a locally rebuilt image through `AE_IMAGE`.

The launcher uses Docker with the
NVIDIA Container Toolkit. It exposes GPU 0 by default, mounts the host
`runs/` directory for output, and mounts `datasets/data/` for dataset downloads.
Set `ARTIFACT_DATA_ROOT` to reuse a prepared directory containing the scene
folders, `AE_GPU` to choose a different GPU, or `AE_DOCKER_SUDO=1` when
Docker requires sudo. In that case use `sudo docker pull` as well.

```bash
ARTIFACT_DATA_ROOT=/path/to/scenes ./docker/run.sh python table_vi.py \
  --dataset mipnerf360 --variant texture_only
```

See the [artifact evaluation guide](../ARTIFACT_EVALUATION.md) for hardware
requirements and output paths.

## Build and export

On a Linux amd64 host, prepare the runtime dependencies and pretrained models
described in the [environment guide](../environment/README.md) and
[checkpoint guide](../checkpoints/README.md). The build packages the seven
prepared Conda environments, the CUDA 12.1 and 13.0 toolkits from `/usr/local/`,
the compiled codecs, the metric weights, and the model packages for the two
tables. Set `AE_CONDA_ROOT` to the Conda installation used to prepare the
environments. The build preserves that prefix inside the image.

Keep machine-specific build settings in the Git-ignored `.env.local` at the
repository root. The build script reads it as a Bash file. If prebuilt codecs
require a specific project path inside the image, set `AE_PROJECT_PATH`.
Set `AE_LEGACY_PROJECT_PATH` if the build also needs a compatibility symlink.
For a distributable image, install `conda-pack` and `patchelf` on the build
host and run `AE_RELOCATE=1 ./docker/build.sh`. This relocates Conda to
`/opt/conda` and the project to `/opt/react`.

```bash
AE_IMAGE=react-hpca-ae:latest ./docker/build.sh
AE_IMAGE=react-hpca-ae:latest ./docker/archive.sh
```

If some checkouts are stored outside the project, set `AE_VENDOR_ROOT` to
the directory containing them. The build prefers the current project's
`third_party/`. The build stages its files in a temporary context under
`docker/`. The export writes `react-hpca-ae.tar.gz` and the SHA-256 sidecar
in the project root. The evaluation datasets are supplied at runtime.
