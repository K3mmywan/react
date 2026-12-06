# Reproducing TABLE IV and TABLE VI

The artifact covers the 13 scenes in Tanks & Temples, Deep Blending, and
Mip-NeRF 360. TABLE IV has 21 rows, and TABLE VI has nine ablation rows, one per dataset and variant. The scripts select rows using the dataset and method settings
in `configs/` and the variant list in the table runner.

Mill 19 and MatrixCity are outside the artifact's reproduction scope because
reproducing their TABLE IV rows requires substantial memory and runtime.

## Full reproduction in the supplied image

On the host, clone the repository to get `docker/run.sh`, then pull the image
and select it for the launcher:

```bash
git clone https://github.com/K3mmywan/react.git
cd react
docker pull cjtkemmy/react:latest
export AE_IMAGE=cjtkemmy/react:latest
```

If Docker requires elevated privileges, use `sudo docker pull` and export
`AE_DOCKER_SUDO=1`. Run `./docker/run.sh` in the same shell to start
`./reproduce_all.sh` inside the container. The image includes Python, Conda and the method environments,
the locked third-party checkouts, the compiled REACT codecs, FCGS's `tmc3`,
and the bundled [checkpoint packages](checkpoints/README.md). Missing TABLE VI
Video-only or Texture-only (BC1) packages are encoded from the bundled Vanilla PLYs. The datasets are downloaded separately or reused
from a host directory. See the [Docker build guide](docker/README.md) to
rebuild the image.

Expose one NVIDIA GPU with the `compute,utility,video` driver capabilities.
The reference GPU is an RTX 3090 with 24 GB. The host CPU must support
AVX-512 for the supplied RDO-Gaussian Truck and Treehill models. The launcher
mounts the host project's `runs/` and defaults to host GPU 0. Use `AE_GPU` to
select another GPU. [NVIDIA Container Toolkit documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html#driver-capabilities)

The script checks the GPU and codec environment, verifies or downloads the
metric weights and three datasets, then runs the two tables sequentially.
Both tables use three fresh runtime processes per scene and method or variant.
On the first run, network access is needed for any missing weights or
datasets. With the launcher, the host dataset destination is
`datasets/data/`. To use an existing directory containing the scene folders,
run from the host:

```bash
ARTIFACT_DATA_ROOT=/path/to/scene-directories ./docker/run.sh
```

Individual `ARTIFACT_DATA_<DATASET_ID>` variables take precedence over the
shared root. The script prints the directory containing `table_iv.csv`
(21 rows), `table_vi.csv` (9 rows), `setup.log`, and both table launch logs.
Per-scene measurements are under `runs/tables/`.

Outside the image, follow the [environment](environment/README.md),
[checkpoint](checkpoints/README.md), and [dataset](datasets/README.md)
setup guides before evaluating individual rows. TABLE VI can generate a
missing variant offline from the Vanilla checkpoint.

For a single-row check in a fresh checkout, prepare the relevant dataset
before invoking the table driver. For example, the following evaluates Truck
and Train and writes a two-scene average to `runs/tables/table_iv_*/table_iv.csv`:

```bash
./docker/run.sh python artifact.py dataset --dataset tanksandtemples
./docker/run.sh python table_iv.py \
  --dataset tanksandtemples --method react
```

## TABLE IV · Performance comparison

A paper row selects a **dataset and method**. It reports
the arithmetic mean of all its scenes. Add `--scene` for a single-scene
diagnostic, or give `--scene` alone to infer the dataset.

```bash
python table_iv.py --dataset tanksandtemples --method rdo_gaussian
python table_iv.py --scene truck --method rdo_gaussian
```

| Dataset ID | Scene IDs |
| --- | --- |
| `tanksandtemples` | `truck`, `train` |
| `deepblending` | `drjohnson`, `playroom` |
| `mipnerf360` | `bicycle`, `flowers`, `garden`, `stump`, `treehill`, `room`, `counter`, `kitchen`, `bonsai` |

Method IDs are `vanilla_3dgs`, `lightgaussian`, `rdo_gaussian`,
`compact3dgs`, `fcgs`, `c3dgs`, and `react` (CSV ID `ours`).
`vanilla` is an alias of `vanilla_3dgs`. TABLE IV REACT defaults to the
unpruned `react` configuration. The same default applies to
`artifact.py train`, `evaluate`, and `run`. Use
`--configuration paper_10pct` with those commands to select the pruned variant.
RDO-Gaussian's `truck` and `treehill` require an AVX-512-capable
CPU and PyTorch build. The evaluation launcher selects that CPU path to
reconstruct the entropy tables used by those checkpoints.

## TABLE VI · Compression ablation

A paper row selects a **dataset and variant** and averages all scenes in that
dataset. The nine rows cover all three datasets and three variants. Use
`--scene` for a single-scene diagnostic.

```bash
python table_vi.py --dataset mipnerf360 --variant video_only
python table_vi.py --dataset tanksandtemples --variant texture_only
python table_vi.py --dataset deepblending --variant react
```

| Variant ID | Package |
| --- | --- |
| `video_only` | FP16 XYZ with HEVC for all SH and remaining attributes, using the offline QP 13 settings |
| `texture_only` | FP16 XYZ with BC1 textures for SH and remaining attributes |
| `react` | FP16 XYZ, BC1 for higher-order SH, and lossless HEVC for the remaining attributes |

The script reuses an installed ablation package if one is available. REACT
can use the supplied unpruned package. When a variant package is missing, the
script runs `ours/offline_compress.py` against the matching iteration-30000
Vanilla PLY. Generated packages and encoder logs are saved in the run
directory. Allow disk space for the offline raw sequences.

## Paths and output

- `--data-root` selects the parent of the scene directories. Use
  `ARTIFACT_DATA_<DATASET_ID>` in uppercase to set one root per dataset in a
  full-table run.
- `--checkpoint-root` selects an external package tree. `--vanilla-root` or
  `ARTIFACT_VANILLA_ROOT` can point to a separate small-scene Vanilla tree.
- `--dry-run` previews selection and commands. `--repeats` defaults to three
  fresh runtime processes. `--repeats 1` is useful for a shorter verification.
- Each invocation writes its own directory under `runs/tables/`, with the
  measured CSV, camera manifests, worker logs, and per-scene JSONL. Use
  `--output` to place the summary CSV elsewhere.
- The workers calculate metrics from the selected checkpoint package. Measured
  sizes and quality can differ from the paper values.

## Measurement protocol

All methods use the same test-camera split and resolution for a given scene.
Ground truth comes from the camera manifest and is resized with Pillow
BICUBIC. Quality uses the shared RGB8 PSNR/SSIM/LPIPS-VGG path. TABLE VI
exports `dataset` and `variant` followed by five metric columns: `psnr`,
`storage_mb`, `memory_gb`, `csl` (s), and `fps`. Each value is rounded to two decimal places. The full CSV orders
datasets as Tanks & Temples, Deep Blending, and Mip-NeRF 360, with Video-only,
Texture-only (BC1), and REACT within each dataset. Filters preserve this order.

Storage sums the deployment files in decimal MB. CSL runs from model I/O
through the first synchronized render. Memory is the incremental NVML peak
over that interval. FPS times complete render calls across all manifest
cameras after ten warm-up calls and excludes model decode, disk I/O, and
quality computation. Runtime metrics are medians across fresh workers.
See [configs/protocol.json](configs/protocol.json).
