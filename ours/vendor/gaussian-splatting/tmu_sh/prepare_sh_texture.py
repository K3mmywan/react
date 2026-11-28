#!/usr/bin/env python3
"""Prepare per-SH-coefficient texture-layout artifacts from a 3DGS PLY file.

This script does not encode BC6H yet. It exports an order file and a packed
float16/float32 texture-layout array so the layout can be inspected and reused
by a later BC6H encoder step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from plyfile import PlyData


def float32_to_ordered_uint32(values: np.ndarray) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    negative = (bits & np.uint32(0x80000000)) != 0
    return np.where(negative, ~bits, bits ^ np.uint32(0x80000000)).astype(np.uint32)


def morton_key_words(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"Morton key values must have shape [N, 3], got {values.shape}")
    if np.isnan(values).any():
        raise ValueError("Morton key values contain NaN values, which cannot be sorted")

    ordered = float32_to_ordered_uint32(values)
    words = np.zeros((values.shape[0], 3), dtype=np.uint32)
    for bit in range(31, -1, -1):
        for axis in range(3):
            out_bit = (31 - bit) * 3 + axis
            word = out_bit // 32
            shift = 31 - (out_bit % 32)
            words[:, word] |= ((ordered[:, axis] >> np.uint32(bit)) & np.uint32(1)) << np.uint32(shift)
    return words


def morton_order(values: np.ndarray) -> np.ndarray:
    words = morton_key_words(values)
    return np.lexsort((words[:, 2], words[:, 1], words[:, 0])).astype(np.int64)


def resolve_sort_key(args: argparse.Namespace) -> str:
    if args.morton:
        if args.sort_key not in ("none", "xyz"):
            raise ValueError("--morton is a compatibility alias for --sort-key xyz and cannot be combined with another sort key")
        return "xyz"
    return args.sort_key


def load_sh_from_ply(path: Path, sh_degree: int) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(path)
    vertex = ply.elements[0]
    xyz = np.stack([np.asarray(vertex[name]) for name in ("x", "y", "z")], axis=1).astype(np.float32)

    coeff_count = (sh_degree + 1) ** 2
    sh = np.zeros((xyz.shape[0], coeff_count, 3), dtype=np.float32)
    for channel in range(3):
        sh[:, 0, channel] = np.asarray(vertex[f"f_dc_{channel}"], dtype=np.float32)

    rest_names = [p.name for p in vertex.properties if p.name.startswith("f_rest_")]
    rest_names = sorted(rest_names, key=lambda name: int(name.rsplit("_", 1)[1]))
    expected_rest = 3 * (coeff_count - 1)
    if len(rest_names) != expected_rest:
        raise ValueError(f"expected {expected_rest} rest SH fields, found {len(rest_names)}")

    rest = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in rest_names], axis=1)
    sh[:, 1:, :] = rest.reshape(xyz.shape[0], 3, coeff_count - 1).transpose(0, 2, 1)
    return xyz, sh


def pack_coeff_images(sh: np.ndarray, dtype: np.dtype) -> tuple[np.ndarray, int, int, int]:
    point_count, coeff_count, channels = sh.shape
    if channels != 3:
        raise ValueError("SH array must have shape [P, M, 3]")

    block_count = math.ceil(point_count / 16)
    block_cols = math.ceil(math.sqrt(block_count))
    block_rows = math.ceil(block_count / block_cols)
    images = np.zeros((coeff_count, block_rows * 4, block_cols * 4, 3), dtype=dtype)
    for idx in range(point_count):
        block_id = idx // 16
        lane = idx % 16
        block_x = block_id % block_cols
        block_y = block_id // block_cols
        tex_x = block_x * 4 + lane % 4
        tex_y = block_y * 4 + lane // 4
        for coeff in range(coeff_count):
            images[coeff, tex_y, tex_x, :] = sh[idx, coeff].astype(dtype)
    return images, block_count, block_cols, block_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SH texture layout from 3DGS PLY")
    parser.add_argument("--ply", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sh_degree", default=3, type=int)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument(
        "--sort-key",
        choices=("none", "xyz", "sh0_rgb", "random"),
        default="none",
        help="Ordering key before packing 16 Gaussians into each 4x4 block. --morton is an alias for --sort-key xyz.",
    )
    parser.add_argument("--morton", action="store_true", help="Compatibility alias for --sort-key xyz")
    parser.add_argument("--random-seed", type=int, default=None,
                        help="Seed for --sort-key random (required for reproducible random order).")
    args = parser.parse_args()

    xyz, sh = load_sh_from_ply(args.ply, args.sh_degree)
    sort_key = resolve_sort_key(args)
    order = np.arange(xyz.shape[0], dtype=np.int64)
    if sort_key == "random":
        if args.random_seed is None:
            raise ValueError("--random-seed is required with --sort-key random")
        order = np.random.default_rng(args.random_seed).permutation(xyz.shape[0]).astype(np.int64, copy=False)
        xyz = xyz[order]
        sh = sh[order]
    elif sort_key != "none":
        if sort_key == "xyz":
            key_values = xyz
        elif sort_key == "sh0_rgb":
            key_values = sh[:, 0, :]
        else:
            raise ValueError(f"unsupported sort key {sort_key}")
        order = morton_order(key_values)
        xyz = xyz[order]
        sh = sh[order]

    dtype = np.float16 if args.dtype == "float16" else np.float32
    images, block_count, block_cols, block_rows = pack_coeff_images(sh, dtype)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "sh_coeff_images.npy", images)
    np.save(args.out / "morton_order.npy", order)
    metadata = {
        "source_ply": str(args.ply),
        "point_count": int(xyz.shape[0]),
        "coeff_count": int(sh.shape[1]),
        "image_shape": list(images.shape),
        "image_height": int(images.shape[1]),
        "image_width": int(images.shape[2]),
        "block_count": int(block_count),
        "block_cols": int(block_cols),
        "block_rows": int(block_rows),
        "gaussians_per_block": 16,
        "dtype": args.dtype,
        "sorted": sort_key != "none",
        "sort_key": sort_key,
        "morton_sorted": sort_key in {"xyz", "sh0_rgb"},
        "morton_key": "float32_lossless_96bit" if sort_key in {"xyz", "sh0_rgb"} else None,
        "morton_key_source": sort_key if sort_key in {"xyz", "sh0_rgb"} else None,
        "random_seed": int(args.random_seed) if sort_key == "random" else None,
        "permutation_sha256": hashlib.sha256(np.ascontiguousarray(order).tobytes()).hexdigest(),
        "layout": "coeff_images_16_gaussians_per_4x4_block",
        "format": "float_coeff_image_layout",
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
