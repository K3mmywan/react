# REACT

This repository contains the REACT implementation and evaluation code for the
HPCA 2027 artifact. REACT combines video and texture compression for 3D Gaussian
Splatting models.

Artifact evaluators can start with [Artifact Evaluation](#artifact-evaluation).

## Artifact Evaluation

The artifact reproduces **TABLE IX** (performance comparison) on Tanks &
Temples, Deep Blending, and Mip-NeRF 360, and **TABLE XII** (compression ablation)
on Mip-NeRF 360. TABLE IX uses unpruned REACT by default. Mill 19 and MatrixCity
are outside the evaluation scope because of their memory and runtime requirements.

Use a Linux x86-64 host with Docker and NVIDIA Container Toolkit. The reference
GPU is an RTX 3090 with 24 GB of memory. The RDO-Gaussian models for Truck
and Treehill also require an AVX-512-capable host CPU.

From the project root, pull the REACT image from Docker Hub and run both tables:

```bash
docker pull cjtkemmy/react:latest
AE_IMAGE=cjtkemmy/react:latest ./docker/run.sh
```

The image includes the method environments, compiled codecs, and pretrained
model packages. The launcher starts `reproduce_all.sh` inside the container,
mounts the host's `runs/` directory, and downloads missing datasets into
`datasets/data/`. Set `ARTIFACT_DATA_ROOT` to the parent of your existing scene
directories to reuse them. If Docker requires elevated privileges, use
`sudo docker pull` and run the launcher with `AE_DOCKER_SUDO=1`.

The workflow saves `table_ix.csv` (21 rows), `table_xii.csv` (27 rows), and the
top-level logs in a new directory under `runs/reproduce_all.*/`. Per-scene
measurements and logs are saved under `runs/tables/`. See the
[artifact evaluation guide](ARTIFACT_EVALUATION.md) for the measurement protocol
and the [artifact manifest](MANIFEST.md) for release contents.

## Building with Docker

Prepare the [method environments and codecs](environment/README.md) and install
the [checkpoint packages](checkpoints/README.md) before building. The
[Docker build guide](docker/README.md) describes the required local inputs and
how to point the build at external method checkouts.

```bash
./docker/build.sh
./docker/archive.sh
```

The build creates `react-hpca-ae:latest`. The export writes
`react-hpca-ae.tar.gz` and its SHA-256 checksum file in the project root.

## Customizing the Evaluation

The table drivers allow you to preview the workload and reproduce individual
rows. Run these commands after pulling the image and preparing the selected
datasets:

```bash
export AE_IMAGE=cjtkemmy/react:latest

./docker/run.sh ./reproduce_all.sh --dry-run

./docker/run.sh python table_ix.py \
  --dataset tanksandtemples --method react

./docker/run.sh python table_xii.py \
  --scene bonsai --variant texture_only
```

TABLE IX selects a row by dataset and method. Add `--scene` for a single-scene
diagnostic. TABLE XII selects a row by scene and variant. Both drivers support
`--help` and `--repeats 1` for a shorter verification run. See the
[artifact evaluation guide](ARTIFACT_EVALUATION.md) for supported selections
and [dataset setup](datasets/README.md) for the required layout. To run the
drivers directly on the host, follow the [environment setup](environment/README.md).
