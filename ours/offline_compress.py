#!/usr/bin/env python3
"""REACT offline compiler used by the TABLE IV and TABLE VI."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def run(command: list[object], *, cwd: Path, log: Path, env: dict[str, str]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(map(str, command)) + "\n"); handle.flush()
        subprocess.run(list(map(str, command)), cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True); parser.add_argument("--scene", required=True)
    parser.add_argument("--source-model", type=Path, required=True); parser.add_argument("--source-ply", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configuration", choices=("paper_10pct", "video_only", "texture_bc7", "texture_bc1", "react"), required=True)
    args = parser.parse_args()
    artifact_root = Path(__file__).resolve().parents[1]
    codec = Path(os.environ.get("REACT_CODEC_ROOT", artifact_root / "third_party/REACT")).resolve()
    gs = Path(os.environ.get("REACT_GS_ROOT", codec / "gaussian-splatting")).resolve()
    python = Path(sys.executable); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    ply = (args.source_ply or args.source_model / "point_cloud/iteration_30000/point_cloud.ply").resolve()
    if not ply.is_file(): raise FileNotFoundError(ply)
    env = os.environ.copy(); env["PYTHONPATH"] = os.pathsep.join((str(codec), str(gs), str(gs / "submodules/diff-gaussian-rasterization"), env.get("PYTHONPATH", "")))
    env.setdefault("REACT_PYTHON", str(python))
    env.setdefault("REACT_APPENC", str(codec / "video_codec_build/AppEncode/AppEncCuda/AppEncCuda"))
    log = output / "logs/offline.log"

    if args.configuration in {"paper_10pct", "react"}:
        sh_codec = "bc7" if args.configuration == "paper_10pct" else "bc1"
        xyz_dtype = "float32" if args.configuration == "paper_10pct" else "float16"
        run([python, "-m", "tmu_codec.cli", "prepare", "--ply", ply, "--out-model", output,
             "--source-model", args.source_model, "--sh-codec", sh_codec, "--sort-key", "xyz",
             "--xyz-dtype", xyz_dtype, "--attr-pack-mode", "compact3", "--sh0-color-transform", "rgb",
             "--quant-bits", 8, "--frame-count", 16, "--frame-width", 400, "--sh-quality", "normal", "--sh-device", "cuda"], cwd=codec, log=log, env=env)
        run([python, "-m", "tmu_codec.cli", "encode", "--model", output, "--mode", "lossless",
             "--preset", "p3", "--fps", 30, "--gop", 250, "--bf", 2], cwd=codec, log=log, env=env)
    elif args.configuration == "video_only":
        scratch = output / "_offline"; reference = scratch / "reference"
        run([python, "-m", "tmu_codec.cli", "prepare", "--ply", ply, "--out-model", reference,
             "--source-model", args.source_model, "--sh-codec", "bc1", "--sort-key", "xyz", "--xyz-dtype", "float16",
             "--attr-pack-mode", "compact3", "--sh0-color-transform", "rgb", "--quant-bits", 8,
             "--frame-count", 16, "--frame-width", 400], cwd=codec, log=log, env=env)
        order = reference / "_tmu_work/sh_prepare_xyz_fp16/morton_order.npy"
        run([python, gs / "tmu_sh/bc1_video_hybrid.py", "prepare", "--ply", ply, "--order", order,
             "--out-model", output, "--source-model", args.source_model, "--iteration", 30000,
             "--frame-count", 16, "--frame-width", 400, "--quant-bits", 8, "--xyz-dtype", "float16",
             "--attr-pack-mode", "compact3", "--sh0-color-transform", "rgb", "--opacity-domain", "logit", "--include-sh-rest"], cwd=gs, log=log, env=env)
        metadata = json.loads((output / "video/sequences_method2/metadata.json").read_text())
        encoder = Path(os.environ.get("REACT_APPENC", codec / "video_codec_build/AppEncode/AppEncCuda/AppEncCuda"))
        bits = output / "video/bitstreams"; bits.mkdir(parents=True, exist_ok=True)
        for stream in metadata["videos"]:
            run([encoder, "-i", output / "video/sequences_method2" / stream["sequence_file"], "-o", bits / stream["bitstream_file"],
                 "-s", f"{metadata['frame_width']}x{metadata['frame_height']}", "-if", "yuv444", "-codec", "hevc",
                 "-preset", "p3", "-tuninginfo", "hq", "-rc", "constqp", "-constqp", "13,13,13", "-fps", 30,
                 "-gop", 250, "-bf", 2, "-gpu", 0], cwd=gs, log=log, env=env)
    else:
        fmt = args.configuration.removeprefix("texture_"); scratch = output / "_offline/reference"
        run([python, "-m", "tmu_codec.cli", "prepare", "--ply", ply, "--out-model", scratch,
             "--source-model", args.source_model, "--sh-codec", "bc1", "--sort-key", "xyz", "--xyz-dtype", "float16",
             "--attr-pack-mode", "compact3", "--sh0-color-transform", "rgb", "--quant-bits", 8,
             "--frame-count", 16, "--frame-width", 400], cwd=codec, log=log, env=env)
        work = scratch / "_tmu_work/sh_prepare_xyz_fp16"; texture_sh = output / f"sh0_15_{fmt}"; texture_attr = output / f"attr_{fmt}"
        run([python, gs / "tmu_sh/encode_sh_bc.py", "--input", work / "sh_coeff_images.npy", "--out", texture_sh,
             "--format", fmt, "--start-coeff", 0, "--coeff-count", 16, "--quality", "normal", "--device", "cuda"], cwd=gs, log=log, env=env)
        attr_images = output / "_offline/attr_images.npy"
        run([python, gs / "tmu_sh/prepare_attr_texture_bundle.py", "--ply", ply, "--order", work / "morton_order.npy",
             "--out-model", output, "--out-attr-images", attr_images, "--source-model", args.source_model,
             "--xyz-dtype", "float16", "--omit-sh0"], cwd=gs, log=log, env=env)
        run([python, gs / "tmu_sh/encode_attr_bc.py", "--input", attr_images, "--out", texture_attr,
             "--format", fmt, "--quality", "normal", "--device", "cuda"], cwd=gs, log=log, env=env)
        point_cloud = output / "point_cloud/iteration_30000"
        xyz_path = point_cloud / "xyz_fp16.npy"
        if not xyz_path.exists():
            with np.load(point_cloud / "point_cloud_mixed.npz") as bundle:
                np.save(xyz_path, bundle["xyz"].astype(np.float16, copy=False))
    decode_backend = {"video_only": "nvdec_multifile", "paper_10pct": "nvdec_native", "react": "nvdec_native"}
    manifest = {"schema": "react.hpca.package.v1", "dataset": args.dataset, "scene": args.scene,
                "configuration": args.configuration, "source_ply": str(ply),
                "decode_backend": decode_backend.get(args.configuration, "texture_only")}
    (output / "artifact_package.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__": main()
