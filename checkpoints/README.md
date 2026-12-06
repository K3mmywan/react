# Checkpoint layout

Unpack or link the pretrained packages under this directory, or pass the
top-level package directory via `--checkpoint-root`.

| Folder | Contents |
| --- | --- |
| `vanilla_3dgs/<scene>/point_cloud/iteration_30000/point_cloud.ply` | Small-scene Vanilla 3DGS and input PLY for TABLE VI |
| `lightgaussian/<scene>/`, `rdo_gaussian/<scene>/`, `compact3dgs/<scene>/`, `fcgs/<scene>/`, `c3dgs/<scene>/` | Small-scene TABLE IV inference packages |
| `react_unpruned/<scene>/` | Supplied REACT packages for TABLE IV and TABLE VI |
| `ours/ablations/<configuration>/<scene>/` | Locally prepared packages, using `video_only`, `texture_bc1`, or `react` |
| `react_pruned/<scene>/` | Optional pruned packages for explicit `paper_10pct` runs through `artifact.py` |

The default `react` configuration checks the locally prepared package first,
then the supplied unpruned package. Missing Video-only or BC1 ablation packages
are encoded from the matching Vanilla PLY during TABLE VI.

FCGS packages can contain `payload/bitstreams/` and `payload/checkpoint.pkl`,
or place both directly under the scene directory. C3DGS looks for
`point_cloud.npz` within the scene package.

Link a package without copying its contents.

```bash
python checkpoints/install_pretrained.py \
  --method compact3dgs --scene bicycle --source /path/to/bicycle-model
```

Use `--copy` if a physical copy is required. The table runners also accept
`vanilla/<scene>`. Explicit `paper_10pct` evaluations accept
`ours/<scene>` for locally trained pruned packages.
