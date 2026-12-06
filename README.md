# REACT

This repository contains the REACT implementation and evaluation code for the
HPCA 2027 artifact. REACT combines video and texture compression for 3D Gaussian
Splatting models.

Artifact evaluators can start with [Artifact Evaluation](#artifact-evaluation-reviewers).

## Artifact Evaluation (Reviewers)

The artifact reproduces **TABLE IV** (performance comparison) and **TABLE VI** (compression ablation) on Tanks & Temples, Deep Blending,
and Mip-NeRF 360. TABLE IV uses unpruned REACT by default. Mill 19 and MatrixCity
are outside the evaluation scope because of their memory and runtime requirements.

Use a Linux x86-64 host with Docker and NVIDIA Container Toolkit. The reference
GPU is an RTX 3090 with 24 GB of memory. The RDO-Gaussian models for Truck
and Treehill also require an AVX-512-capable host CPU.

On the host, clone the repository to get the launcher, then pull the prepared
image from Docker Hub:

```bash
git clone https://github.com/K3mmywan/react.git
cd react
docker pull cjtkemmy/react:latest
export AE_IMAGE=cjtkemmy/react:latest
```

The nine-row TABLE VI requires an image built from this revision. If your
image still produces 27 rows, use the maintainer build below and set `AE_IMAGE`
to the rebuilt image tag.

If Docker requires elevated privileges, use `sudo docker pull` and export
`AE_DOCKER_SUDO=1` in the same shell. The image includes the method environments,
compiled codecs, and pretrained model packages, so reviewers can run it directly.

After pulling the image, continue with [Running the Full Evaluation](#running-the-full-evaluation-reviewers).

## Building with Docker (Maintainers)

Prepare the [method environments and codecs](environment/README.md) and install
the [checkpoint packages](checkpoints/README.md) before building. The
[Docker build guide](docker/README.md) describes the required local inputs and
how to point the build at external method checkouts.

```bash
AE_IMAGE=react-hpca-ae:latest ./docker/build.sh
AE_IMAGE=react-hpca-ae:latest ./docker/archive.sh
```

The build creates `react-hpca-ae:latest`. The export writes
`react-hpca-ae.tar.gz` and its SHA-256 checksum file in the project root.

## Running the Full Evaluation (Reviewers)

After cloning the repository and pulling the prebuilt image as described in
[Artifact Evaluation](#artifact-evaluation-reviewers), run this command from the checkout
in the same shell:

```bash
./docker/run.sh ./reproduce_all.sh
```

The launcher runs the script inside the container with GPU access. The script
checks the runtime environment, prepares all three datasets, then runs
**TABLE IV** followed by **TABLE VI**. Missing datasets are downloaded into
`datasets/data/` on the host. To reuse a local dataset tree, set
`ARTIFACT_DATA_ROOT` to the parent of the scene directories.

The launcher keeps results on the host. The script prints the paths to
`table_iv.csv` (21 rows) and `table_vi.csv` (9 rows) in a new
`runs/reproduce_all.*/` directory alongside the setup and table logs.
TABLE VI identifies rows by `dataset` and `variant` and exports `psnr`, `storage_mb`, `memory_gb`, `csl` (s), and
`fps`, each to two decimal places.
Per-scene measurements and logs are under `runs/tables/`. See the
[artifact evaluation guide](ARTIFACT_EVALUATION.md) for the measurement protocol
and the [artifact manifest](MANIFEST.md) for release contents.

## Customizing the Evaluation (Reviewers)

The same Docker setup also lets you reproduce individual rows. If you already
ran the full evaluation, reuse the datasets it prepared and skip the
`artifact.py dataset` commands below. For a fresh checkout, each example
prepares the dataset it needs.

**TABLE IV** selects a row by dataset and method. This example evaluates REACT
on Truck and Train and reports their average:

```bash
./docker/run.sh python artifact.py dataset --dataset tanksandtemples
./docker/run.sh python table_iv.py \
  --dataset tanksandtemples --method react
```

**TABLE VI** selects a row by dataset and variant. This example evaluates
Texture-only (BC1) across all Mip-NeRF 360 scenes:

```bash
./docker/run.sh python artifact.py dataset --dataset mipnerf360
./docker/run.sh python table_vi.py \
  --dataset mipnerf360 --variant texture_only
```

Each example saves its CSV under `runs/tables/`. Add `--scene` to either driver
for a single-scene diagnostic, or use `--repeats 1` with either driver for a
shorter verification run. To preview the full evaluation plan, run
`./docker/run.sh ./reproduce_all.sh --dry-run`. See the
[artifact evaluation guide](ARTIFACT_EVALUATION.md) for supported selections
and [dataset setup](datasets/README.md) for the required layout. To run the
drivers directly on the host, follow the [environment setup](environment/README.md).
