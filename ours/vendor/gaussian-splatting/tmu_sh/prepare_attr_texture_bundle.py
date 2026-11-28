#!/usr/bin/env python3
"""Create a runtime bundle with attribute texture images."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData


def load_ply_fields(path: Path) -> dict[str, np.ndarray]:
    ply = PlyData.read(path)
    vertex = ply.elements[0]
    xyz = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in ("x", "y", "z")], axis=1)
    opacity_raw = np.asarray(vertex["opacity"], dtype=np.float32)[:, None]
    scaling_raw = np.stack([np.asarray(vertex[f"scale_{i}"], dtype=np.float32) for i in range(3)], axis=1)
    rotation_raw = np.stack([np.asarray(vertex[f"rot_{i}"], dtype=np.float32) for i in range(4)], axis=1)
    sh0 = np.stack([np.asarray(vertex[f"f_dc_{i}"], dtype=np.float32) for i in range(3)], axis=1)

    opacity = 1.0 / (1.0 + np.exp(-opacity_raw))
    scaling = np.exp(scaling_raw)
    rotation_norm = np.linalg.norm(rotation_raw, axis=1, keepdims=True)
    rotation = rotation_raw / np.maximum(rotation_norm, 1e-8)
    return {
        "xyz": xyz,
        "opacity": opacity.astype(np.float32, copy=False),
        "scaling": scaling.astype(np.float32, copy=False),
        "rotation": rotation.astype(np.float32, copy=False),
        "sh0": sh0,
    }


def build_attr_images(fields: dict[str, np.ndarray], order: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    scaling = fields["scaling"][order]
    rotation = fields["rotation"][order]
    opacity = fields["opacity"][order]
    point_count = scaling.shape[0]
    chunk_count = (point_count + 15) // 16
    block_cols = math.ceil(math.sqrt(chunk_count))
    block_rows = math.ceil(chunk_count / block_cols)
    width = block_cols * 4
    height = block_rows * 4

    images = np.zeros((3, height, width, 3), dtype=np.float32)
    idx = np.arange(point_count, dtype=np.int64)
    block_id = idx >> 4
    lane = idx & 15
    block_x = block_id % block_cols
    block_y = block_id // block_cols
    tex_x = block_x * 4 + (lane & 3)
    tex_y = block_y * 4 + (lane >> 2)

    images[0, tex_y, tex_x, :] = scaling
    images[1, tex_y, tex_x, :] = rotation[:, :3]
    images[2, tex_y, tex_x, 0] = rotation[:, 3]
    images[2, tex_y, tex_x, 1] = opacity[:, 0]
    images[2, tex_y, tex_x, 2] = 0.0
    return images, {
        "point_count": point_count,
        "chunk_count": chunk_count,
        "block_cols": block_cols,
        "block_rows": block_rows,
        "width": width,
        "height": height,
    }


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare mixed bundle plus attribute texture source images")
    parser.add_argument("--ply", required=True, type=Path)
    parser.add_argument("--order", required=True, type=Path)
    parser.add_argument("--out-model", required=True, type=Path)
    parser.add_argument("--out-attr-images", required=True, type=Path)
    parser.add_argument("--source-model", type=Path, default=None)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--sort-key", default="")
    parser.add_argument("--omit-sh0", action="store_true", help="Write only xyz to point_cloud_mixed.npz; SH0 is expected in the external SH texture.")
    parser.add_argument("--xyz-dtype", choices=("float16", "float32"), default="float32")
    args = parser.parse_args()

    fields = load_ply_fields(args.ply)
    order = np.load(args.order).astype(np.int64, copy=False)
    point_count = fields["xyz"].shape[0]
    if order.shape[0] != point_count:
        raise ValueError(f"order length {order.shape[0]} does not match PLY vertex count {point_count}")

    out_dir = args.out_model / "point_cloud" / f"iteration_{args.iteration}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "point_cloud_mixed.npz"
    bundle = {
        "xyz": fields["xyz"][order].astype(np.float16 if args.xyz_dtype == "float16" else np.float32, copy=False),
    }
    if not args.omit_sh0:
        bundle["sh0"] = fields["sh0"][order].astype(np.float16)
    np.savez(out_npz, **bundle)

    attr_images, layout = build_attr_images(fields, order)
    args.out_attr_images.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_attr_images, attr_images)

    metadata = {
        "source_ply": str(args.ply),
        "order": str(args.order),
        "sort_key": args.sort_key,
        "iteration": int(args.iteration),
        "point_count": int(point_count),
        "fields": {
            "xyz": f"{args.xyz_dtype} [N,3]",
            "sh0": "external DDS texture" if args.omit_sh0 else "float16 [N,3]",
            "sh1_to_15": "external DDS texture",
            "opacity_scaling_rotation": "external DDS attribute textures",
        },
        "attribute_layout": {
            "layer_0": ["scale_x", "scale_y", "scale_z"],
            "layer_1": ["rot_0", "rot_1", "rot_2"],
            "layer_2": ["rot_3", "opacity_alpha", "padding_zero"],
            **layout,
        },
        "bundle_file": str(out_npz),
        "bundle_bytes": int(out_npz.stat().st_size),
        "attr_images_file": str(args.out_attr_images),
        "attr_images_bytes": int(args.out_attr_images.stat().st_size),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if args.source_model is not None:
        copy_if_exists(args.source_model / "cfg_args", args.out_model / "cfg_args")
        copy_if_exists(args.source_model / "cameras.json", args.out_model / "cameras.json")
        copy_if_exists(args.source_model / "input.ply", args.out_model / "input.ply")

    print(f"wrote {out_npz}")
    print(f"wrote {args.out_attr_images}")
    print(f"vertices: {point_count}")
    print(f"bundle_bytes: {out_npz.stat().st_size}")


if __name__ == "__main__":
    main()
