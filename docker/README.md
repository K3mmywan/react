# REACT Docker image

From the artifact root, load the supplied image and start the full evaluation.

```bash
sha256sum -c react-hpca-ae.tar.gz.sha256
docker load -i react-hpca-ae.tar.gz
./docker/run.sh
```

The image is named `react-hpca-ae:latest`. The launcher uses Docker with the
NVIDIA Container Toolkit. It exposes GPU 0 by default, mounts the host
`runs/` directory for output, and mounts `datasets/data/` for dataset downloads.
Set `ARTIFACT_DATA_ROOT` to reuse a prepared directory containing the scene
folders, `AE_GPU` to choose a different GPU, or `AE_DOCKER_SUDO=1` when
Docker requires sudo.

```bash
ARTIFACT_DATA_ROOT=/path/to/scenes ./docker/run.sh python table_xii.py --scene bonsai --variant texture_only
```

See the [artifact evaluation guide](../ARTIFACT_EVALUATION.md) for hardware
requirements and output paths.

## Build and export

On a Linux amd64 host, prepare the runtime dependencies and pretrained models
described in the [environment guide](../environment/README.md) and
[checkpoint guide](../checkpoints/README.md). The build packages the seven
prepared Conda environments, the CUDA 12.1 and 13.0 toolkits from `/usr/local/`,
the compiled codecs, the metric weights, and the model packages for the two
tables. Use the Conda installation at `/home/chenjingtao/miniconda3` to match
the prefix embedded in the prepared environments.

```bash
./docker/build.sh
./docker/archive.sh
```

If some checkouts are stored outside the project, set `AE_VENDOR_ROOT` to
the directory containing them. The build prefers the current project's
`third_party/`. The build stages its files in a temporary context under
`docker/`. The export writes `react-hpca-ae.tar.gz` and the SHA-256 sidecar
in the project root. The evaluation datasets are supplied at runtime.
