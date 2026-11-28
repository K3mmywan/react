# Datasets

The artifact evaluates 13 scenes across three datasets.

| Dataset ID | Scenes |
| --- | --- |
| `tanksandtemples` | Truck, Train |
| `deepblending` | Dr Johnson, Playroom |
| `mipnerf360` | Bicycle, Flowers, Garden, Stump, Treehill, Room, Counter, Kitchen, Bonsai |

Prepare the datasets from the artifact root.

```bash
python artifact.py dataset --dataset tanksandtemples
python artifact.py dataset --dataset deepblending
python artifact.py dataset --dataset mipnerf360
```

The default destination is `datasets/data`. Each scene directory contains
`images/` and `sparse/0/`. Tanks & Temples and Deep Blending share a download
archive. The preparation script reuses extracted files when it finds the
extraction marker.

For an existing dataset tree, use
`python artifact.py dataset --dataset mipnerf360 --data-root /path/to/data --verify-only`.
Pass the same `--data-root` to the table runner when measuring scenes in that
tree. Downloads are subject to the original dataset licenses.
