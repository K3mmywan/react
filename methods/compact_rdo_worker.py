#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods"))
from quality_common import evaluate_manifest  # noqa: E402
from runtime_common import runtime_measure  # noqa: E402


def install(repo: Path, method: str) -> None:
    raster = repo / "submodules/diff-gaussian-rasterization"
    builds = sorted(raster.glob("build/lib.*"))
    sys.path[:0] = [*(str(item) for item in builds), str(raster), str(repo)]


def compact_args(model: Path) -> Namespace:
    cfg = model / "cfg_args"
    if not cfg.is_file():
        cfg = model / "source_cfg_args"
    text = cfg.read_text()
    values = {}
    for key in ("max_hashmap", "rvq_size", "rvq_num"):
        match = re.search(rf"{key}=([^,\)]+)", text)
        if not match:
            raise ValueError(f"{key} absent from {cfg}")
        values[key] = int(match.group(1))
    return Namespace(**values)


def manifest_cameras(manifest: dict):
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix, getWorld2View2
    width, height = manifest["runtime_resolution"]
    output = []
    for item in manifest["cameras"]:
        rotation = np.asarray(item["R"], dtype=np.float32); translation = np.asarray(item["T"], dtype=np.float32)
        world = torch.tensor(getWorld2View2(rotation, translation)).transpose(0, 1).cuda()
        projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=item["fov_x"], fovY=item["fov_y"]).transpose(0, 1).cuda()
        camera = MiniCam(width, height, item["fov_y"], item["fov_x"], 0.01, 100.0,
                         world, (world.unsqueeze(0).bmm(projection.unsqueeze(0))).squeeze(0))
        output.append(camera)
    return output


def model_loader(method: str, model: Path):
    from scene.gaussian_model import GaussianModel
    if method == "rdo_gaussian":
        gaussian = GaussianModel(3); gaussian.decode(str(model / "bitstream"))
    else:
        gaussian = GaussianModel(compact_args(model))
        base = model / "point_cloud/iteration_30000/point_cloud"
        if not base.with_suffix(".npz").is_file():
            candidates = sorted(model.rglob("point_cloud.npz"))
            if not candidates:
                raise FileNotFoundError(f"point_cloud.npz below {model}")
            base = candidates[-1].with_suffix("")
        gaussian.load_model(str(base)); gaussian.precompute()
    return gaussian


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("runtime", "quality")); parser.add_argument("--method", choices=("rdo_gaussian", "compact3dgs"), required=True)
    parser.add_argument("--repo", type=Path, required=True); parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); install(args.repo, args.method)
    from gaussian_renderer import render
    manifest = json.loads(args.manifest.read_text()); views = manifest_cameras(manifest)
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    kwargs = ({"vq_cfg": None, "activate_vq": False, "activate_shprune": False, "activate_gsprune": False}
              if args.method == "rdo_gaussian" else {"itr": -1})

    def draw(model, camera):
        return render(camera, model, pipe, background, **kwargs)["render"]

    if args.mode == "runtime":
        def load_and_first():
            model = model_loader(args.method, args.model)
            with torch.no_grad():
                first = draw(model, views[0])
            return model, first
        result = runtime_measure(load_and_first, draw, views)
    else:
        result = evaluate_manifest(model_loader(args.method, args.model), views, manifest, draw)
    result.update({"method": args.method, "model": str(args.model), "test_views": len(views), "resolution": manifest["runtime_resolution"]})
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
