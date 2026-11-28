#!/usr/bin/env python3
"""Encode SH coefficient images to BC1 DDS files with per-coeff/channel normalization."""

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


def compute_range(image: np.ndarray, mode: str, percentile_low: float, percentile_high: float) -> tuple[np.ndarray, np.ndarray]:
    flat = image.reshape(-1, 3).astype(np.float32, copy=False)
    if mode == "minmax":
        lo = flat.min(axis=0)
        hi = flat.max(axis=0)
    elif mode == "percentile":
        lo = np.percentile(flat, percentile_low, axis=0).astype(np.float32)
        hi = np.percentile(flat, percentile_high, axis=0).astype(np.float32)
    else:
        raise ValueError(f"unsupported range mode {mode}")
    scale = hi - lo
    scale = np.where(scale > 1e-12, scale, 1.0).astype(np.float32)
    return lo.astype(np.float32), scale


def normalize_image(image: np.ndarray, lo: np.ndarray, scale: np.ndarray) -> np.ndarray:
    normalized = (image.astype(np.float32, copy=False) - lo.reshape(1, 1, 3)) / scale.reshape(1, 1, 3)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode sh_coeff_images.npy to BC1 DDS files")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tool", default=DEFAULT_TOOL, type=Path)
    parser.add_argument("--quality", choices=("fastest", "normal", "production", "highest"), default="normal")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--start-coeff", default=1, type=int)
    parser.add_argument("--coeff-count", default=15, type=int)
    parser.add_argument("--range", choices=("minmax", "percentile"), default="minmax")
    parser.add_argument("--percentile-low", default=0.1, type=float)
    parser.add_argument("--percentile-high", default=99.9, type=float)
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    images = np.load(args.input)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected input shape [coeff, height, width, 3], got {images.shape}")
    if images.shape[1] % 4 != 0 or images.shape[2] % 4 != 0:
        raise ValueError(f"BC1 requires width and height to be multiples of 4, got {images.shape[2]}x{images.shape[1]}")
    if args.start_coeff < 0 or args.start_coeff + args.coeff_count > images.shape[0]:
        raise ValueError("--start-coeff/--coeff-count selects coefficients outside input range")

    args.out.mkdir(parents=True, exist_ok=True)
    env = build_env()
    selected = images[args.start_coeff : args.start_coeff + args.coeff_count].astype(np.float32, copy=False)
    decoded = np.empty_like(selected, dtype=np.float32)
    mins = np.empty((args.coeff_count, 3), dtype=np.float32)
    scales = np.empty((args.coeff_count, 3), dtype=np.float32)
    dds_files: list[Path] = []

    tmp_root = Path(tempfile.mkdtemp(prefix="sh_bc1_", dir="/tmp"))
    try:
        for local_coeff, coeff in enumerate(range(args.start_coeff, args.start_coeff + args.coeff_count)):
            lo, scale = compute_range(images[coeff], args.range, args.percentile_low, args.percentile_high)
            mins[local_coeff] = lo
            scales[local_coeff] = scale
            normalized = normalize_image(images[coeff], lo, scale)

            raw_path = tmp_root / f"coeff_{coeff:02d}.rgb.f32.raw"
            decoded_norm_path = tmp_root / f"coeff_{coeff:02d}.norm.rgb.f32.raw"
            dds_path = args.out / f"coeff_{coeff:02d}.dds"
            raw_path.write_bytes(np.ascontiguousarray(normalized).tobytes())

            run(
                [
                    str(args.tool),
                    "encode",
                    str(raw_path),
                    str(images.shape[2]),
                    str(images.shape[1]),
                    "f32",
                    "bc1",
                    args.quality,
                    args.device,
                    str(dds_path),
                ],
                env,
            )
            run([str(args.tool), "decode", str(dds_path), "unsigned", str(decoded_norm_path)], env)
            decoded_norm = np.fromfile(decoded_norm_path, dtype=np.float32).reshape(images.shape[1], images.shape[2], 3)
            decoded[local_coeff] = decoded_norm * scale.reshape(1, 1, 3) + lo.reshape(1, 1, 3)
            dds_files.append(dds_path)
            print(f"encoded coeff {coeff:02d}: {dds_path}")
    finally:
        if args.keep_temp:
            print(f"kept temporary files in {tmp_root}")
        else:
            shutil.rmtree(tmp_root)

    per_coeff = [metrics_for(selected[i], decoded[i]) for i in range(selected.shape[0])]
    original_bytes = int(selected.nbytes)
    dds_bytes = int(sum(path.stat().st_size for path in dds_files))
    normalization = {
        "mode": "per_coeff_channel",
        "range": args.range,
        "percentile_low": args.percentile_low if args.range == "percentile" else None,
        "percentile_high": args.percentile_high if args.range == "percentile" else None,
        "start_coeff": args.start_coeff,
        "coeff_count": args.coeff_count,
        "mins": mins.tolist(),
        "scales": scales.tolist(),
    }
    summary = {
        "input": str(args.input),
        "output_dir": str(args.out),
        "input_shape": list(images.shape),
        "shape": list(selected.shape),
        "dtype": str(images.dtype),
        "format": "bc1",
        "quality": args.quality,
        "device": args.device,
        "normalization": normalization,
        "original_bytes": original_bytes,
        "dds_total_bytes": dds_bytes,
        "compression_ratio_original_to_dds": original_bytes / dds_bytes if dds_bytes else None,
        "groups": {"all": metrics_for(selected, decoded)},
        "per_coeff": per_coeff,
    }
    (args.out / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n", encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"input: {args.input}",
        f"encoded_shape: {tuple(selected.shape)} dtype={images.dtype}",
        f"format: bc1 quality={args.quality} device={args.device}",
        f"normalization: per_coeff_channel {args.range}",
        f"original_bytes: {original_bytes}",
        f"dds_total_bytes: {dds_bytes}",
        f"compression_ratio_original_to_dds: {summary['compression_ratio_original_to_dds']:.6f}",
        (
            "all: "
            f"mae={summary['groups']['all']['mae']:.8g} "
            f"rmse={summary['groups']['all']['rmse']:.8g} "
            f"max_abs={summary['groups']['all']['max_abs_error']:.8g} "
            f"rel_rmse_std={summary['groups']['all']['relative_rmse_vs_std']:.8g}"
        ),
    ]
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
