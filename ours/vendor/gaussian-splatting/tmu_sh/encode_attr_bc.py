#!/usr/bin/env python3
"""Encode attribute texture images to BC1/BC7 DDS with per-layer/channel normalization."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOOL = REPO_ROOT / "gaussian-splatting" / "tmu_sh" / "nvtt_bc6h_tool"
TOOLS_DIR = REPO_ROOT / "tools"


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    lib_path = str(TOOLS_DIR)
    existing = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = lib_path if not existing else f"{lib_path}:{existing}"
    return env


def run(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def metrics_for(original: np.ndarray, decoded: np.ndarray) -> dict[str, float]:
    original_f32 = original.astype(np.float32, copy=False)
    diff = decoded.astype(np.float32, copy=False) - original_f32
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    std = float(np.std(original_f32))
    return {
        "mae": float(np.mean(abs_diff)),
        "rmse": rmse,
        "max_abs_error": float(np.max(abs_diff)),
        "relative_rmse_vs_std": rmse / std if std > 0.0 else 0.0,
        "bias": float(np.mean(diff)),
        "original_min": float(np.min(original_f32)),
        "original_max": float(np.max(original_f32)),
        "decoded_min": float(np.min(decoded)),
        "decoded_max": float(np.max(decoded)),
    }


def compute_range(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = image.reshape(-1, 3).astype(np.float32, copy=False)
    lo = flat.min(axis=0)
    hi = flat.max(axis=0)
    scale = hi - lo
    scale = np.where(scale > 1e-12, scale, 1.0).astype(np.float32)
    return lo.astype(np.float32), scale


def normalize_image(image: np.ndarray, lo: np.ndarray, scale: np.ndarray) -> np.ndarray:
    normalized = (image.astype(np.float32, copy=False) - lo.reshape(1, 1, 3)) / scale.reshape(1, 1, 3)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode attribute texture source images to BC DDS")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tool", default=DEFAULT_TOOL, type=Path)
    parser.add_argument("--format", choices=("bc1", "bc7"), required=True)
    parser.add_argument("--quality", choices=("fastest", "normal", "production", "highest"), default="normal")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    images = np.load(args.input)
    if images.ndim != 4 or images.shape[0] != 3 or images.shape[-1] != 3:
        raise ValueError(f"expected input shape [3, height, width, 3], got {images.shape}")
    if images.shape[1] % 4 != 0 or images.shape[2] % 4 != 0:
        raise ValueError(f"{args.format} requires width/height multiples of 4, got {images.shape[2]}x{images.shape[1]}")

    args.out.mkdir(parents=True, exist_ok=True)
    env = build_env()
    decoded = np.empty_like(images, dtype=np.float32)
    mins = np.empty((3, 3), dtype=np.float32)
    scales = np.empty((3, 3), dtype=np.float32)
    dds_files: list[Path] = []

    tmp_root = Path(tempfile.mkdtemp(prefix=f"attr_{args.format}_", dir="/tmp"))
    try:
        for layer in range(3):
            lo, scale = compute_range(images[layer])
            mins[layer] = lo
            scales[layer] = scale
            normalized = normalize_image(images[layer], lo, scale)
            raw_path = tmp_root / f"coeff_{layer:02d}.rgb.f32.raw"
            decoded_norm_path = tmp_root / f"coeff_{layer:02d}.norm.rgb.f32.raw"
            dds_path = args.out / f"coeff_{layer:02d}.dds"
            raw_path.write_bytes(np.ascontiguousarray(normalized).tobytes())

            run(
                [
                    str(args.tool),
                    "encode",
                    str(raw_path),
                    str(images.shape[2]),
                    str(images.shape[1]),
                    "f32",
                    args.format,
                    args.quality,
                    args.device,
                    str(dds_path),
                ],
                env,
            )
            run([str(args.tool), "decode", str(dds_path), "unsigned", str(decoded_norm_path)], env)
            decoded_norm = np.fromfile(decoded_norm_path, dtype=np.float32).reshape(images.shape[1], images.shape[2], 3)
            decoded[layer] = decoded_norm * scale.reshape(1, 1, 3) + lo.reshape(1, 1, 3)
            dds_files.append(dds_path)
            print(f"encoded attr layer {layer:02d}: {dds_path}")
    finally:
        if args.keep_temp:
            print(f"kept temporary files in {tmp_root}")
        else:
            shutil.rmtree(tmp_root)

    original_bytes = int(images.nbytes)
    dds_bytes = int(sum(path.stat().st_size for path in dds_files))
    normalization = {
        "mode": "per_coeff_channel",
        "range": "minmax",
        "start_coeff": 0,
        "coeff_count": 3,
        "mins": mins.tolist(),
        "scales": scales.tolist(),
    }
    summary = {
        "input": str(args.input),
        "output_dir": str(args.out),
        "input_shape": list(images.shape),
        "dtype": str(images.dtype),
        "format": args.format,
        "quality": args.quality,
        "device": args.device,
        "normalization": normalization,
        "original_bytes": original_bytes,
        "dds_total_bytes": dds_bytes,
        "compression_ratio_original_to_dds": original_bytes / dds_bytes if dds_bytes else None,
        "groups": {"all": metrics_for(images, decoded)},
        "per_coeff": [metrics_for(images[i], decoded[i]) for i in range(images.shape[0])],
    }
    (args.out / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n", encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "summary.txt").write_text(
        "\n".join(
            [
                f"input: {args.input}",
                f"encoded_shape: {tuple(images.shape)} dtype={images.dtype}",
                f"format: {args.format} quality={args.quality} device={args.device}",
                f"original_bytes: {original_bytes}",
                f"dds_total_bytes: {dds_bytes}",
                f"compression_ratio_original_to_dds: {summary['compression_ratio_original_to_dds']:.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
