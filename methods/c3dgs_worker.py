#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods"))
from quality_common import evaluate_manifest  # noqa: E402
from compact_rdo_worker import manifest_cameras  # noqa: E402
from runtime_common import runtime_measure  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("runtime", "quality")); parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True); parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); sys.path.insert(0, str(args.repo))
    from gaussian_renderer import GaussianModel, render
    manifest = json.loads(args.manifest.read_text())
    views = manifest_cameras(manifest)
    package = sorted(args.model.rglob("point_cloud.npz"))[-1]
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background = torch.zeros(3, device="cuda")

    def load():
        gaussian = GaussianModel(3); gaussian.load_npz(str(package), override_quantization=True); return gaussian

    def draw(model, view):
        return render(view, model, pipe, background)["render"]

    if args.mode == "runtime":
        def load_and_first():
            model = load()
            with torch.no_grad(): first = draw(model, views[0])
            return model, first
        result = runtime_measure(load_and_first, draw, views)
    else:
        result = evaluate_manifest(load(), views, manifest, draw)
    result.update({"method": "c3dgs", "model": str(args.model), "package": str(package), "test_views": len(views),
                   "resolution": manifest["runtime_resolution"]})
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result))


if __name__ == "__main__":
    main()
