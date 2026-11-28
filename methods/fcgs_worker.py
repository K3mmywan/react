#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods"))
from quality_common import evaluate_manifest  # noqa: E402
from compact_rdo_worker import manifest_cameras
from runtime_common import runtime_measure  # noqa: E402


def fcgs(args):
    from gaussian_renderer import GaussianModel, render
    from model.FCGS_model import FCGS

    parameters = json.loads(args.parameters.read_text())["fcgs"][args.scene]
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background = torch.zeros(3, device="cuda")

    def load():
        codec = FCGS(Q=1, resolutions_list=[300, 400, 500], resolutions_list_3D=[70, 80, 90], norm_radius=parameters["nr"]).cuda()
        checkpoint = args.model / "checkpoint.pkl"
        codec.load_state_dict(torch.load(checkpoint, map_location="cuda"), strict=True)
        codec.eval()
        root = args.model / "bitstreams" / str(parameters["lambda"])
        pieces_xyz, pieces_fea = [], []
        with torch.no_grad():
            for part in range(len(os.listdir(root))):
                xyz, fea = codec.decomprss(root_path=str(root / str(part)), chunk_size_list=[2_000_000, 1_000_000, 1_000_000])
                pieces_xyz.append(xyz); pieces_fea.append(fea)
        import torch.nn as nn
        xyz = torch.cat(pieces_xyz); fea = torch.cat(pieces_fea)
        f_dc, f_rest, opacity, scaling, rotation = torch.split(fea, [3, 45, 1, 3, 4], dim=-1)
        gaussian = GaussianModel(3); gaussian._xyz = nn.Parameter(xyz); gaussian._features_dc = nn.Parameter(f_dc.view(-1, 1, 3))
        gaussian._features_rest = nn.Parameter(f_rest.view(-1, 15, 3)); gaussian._opacity = nn.Parameter(opacity.view(-1, 1))
        gaussian._scaling = nn.Parameter(scaling.view(-1, 3)); gaussian._rotation = nn.Parameter(rotation.view(-1, 4))
        gaussian.active_sh_degree = gaussian.max_sh_degree
        return gaussian

    def draw(model, view): return render(view, model, pipe=pipe, bg_color=background)["render"]
    return load, draw


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("mode", choices=("runtime", "quality"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--repo", type=Path, required=True); parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True); parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    manifest = json.loads(args.manifest.read_text())
    views = manifest_cameras(manifest)
    load, draw = fcgs(args)
    if args.mode == "runtime":
        def load_and_first():
            model = load()
            with torch.no_grad(): first = draw(model, views[0])
            return model, first
        result = runtime_measure(load_and_first, draw, views)
    else:
        model = load()
        # Release unused decoder allocations before cuDNN selects the LPIPS convolutions.
        torch.cuda.empty_cache()
        result = evaluate_manifest(model, views, manifest, draw)
    result.update({"method": "fcgs", "model": str(args.model), "test_views": len(views), "resolution": manifest["runtime_resolution"]})
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result))


if __name__ == "__main__": main()
