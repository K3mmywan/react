#!/usr/bin/env python3
"""Vanilla 3DGS and LightGaussian-VQ evaluation worker."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import zipfile
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods"))
from quality_common import evaluate_manifest  # noqa: E402
from compact_rdo_worker import manifest_cameras
from runtime_common import runtime_measure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("runtime", "quality")); parser.add_argument("--method", choices=("vanilla_3dgs", "lightgaussian"), required=True)
    parser.add_argument("--repo", type=Path, required=True); parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); sys.path.insert(0, str(args.repo))
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    manifest = json.loads(args.manifest.read_text()); views = manifest_cameras(manifest)
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False,
                     speedysplat_preprocess=False, sh_storage="global", sh_bc6h_dir="", sh_attr_dir="", sh_bc6h_presorted=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    temporary: tempfile.TemporaryDirectory | None = None

    def load():
        nonlocal temporary
        gaussian = GaussianModel(3)
        if args.method == "vanilla_3dgs":
            gaussian.load_ply(str(args.model / "point_cloud/iteration_30000/point_cloud.ply"))
        else:
            archive = next(args.model.rglob("extreme_saving.zip"))
            temporary = tempfile.TemporaryDirectory(prefix="artifact_lg_")
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(temporary.name)
            extracted = next(Path(temporary.name).rglob("extreme_saving")).parent
            gaussian.load_vq(str(extracted))
        return gaussian

    def draw(model, camera):
        return render(camera, model, pipe, background)["render"]

    if args.mode == "runtime":
        def load_and_first():
            model = load()
            with torch.no_grad():
                first = draw(model, views[0])
            return model, first
        result = runtime_measure(load_and_first, draw, views)
    else:
        result = evaluate_manifest(load(), views, manifest, draw)
    result.update({"method": args.method, "model": str(args.model), "test_views": len(views),
                   "resolution": manifest["runtime_resolution"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result))


if __name__ == "__main__":
    main()
