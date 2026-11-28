#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from scene.dataset_readers import sceneLoadTypeCallbacks

    if (args.source / "sparse").exists():
        callback = sceneLoadTypeCallbacks["Colmap"]
        parameters = inspect.signature(callback).parameters
        values = {"path": str(args.source), "images": args.images, "depths": "", "eval": True,
                  "train_test_exp": False, "load_point_cloud": False}
        info = callback(**{key: value for key, value in values.items() if key in parameters})
    elif (args.source / "transforms_train.json").exists():
        callback = sceneLoadTypeCallbacks["Blender"]
        parameters = inspect.signature(callback).parameters
        values = {"path": str(args.source), "white_background": False, "depths": "", "eval": True}
        info = callback(**{key: value for key, value in values.items() if key in parameters})
    else:
        raise SystemExit(f"unsupported dataset layout: {args.source}")
    rows = []
    for index, camera in enumerate(info.test_cameras):
        with Image.open(camera.image_path) as image:
            original_width, original_height = image.size
        if args.resolution in (1, 2, 4, 8):
            width, height = round(original_width / args.resolution), round(original_height / args.resolution)
        elif args.resolution == -1:
            scale = original_width / 1600 if original_width > 1600 else 1.0
            width, height = int(original_width / scale), int(original_height / scale)
        else:
            scale = original_width / args.resolution
            width, height = int(original_width / scale), int(original_height / scale)
        rows.append({
            "uid": int(camera.uid), "R": np.asarray(camera.R).tolist(), "T": np.asarray(camera.T).tolist(),
            "fov_x": float(camera.FovX), "fov_y": float(camera.FovY), "image_name": str(camera.image_name),
            "image_path": str(Path(camera.image_path).resolve()), "width": width, "height": height,
        })
    if not rows:
        raise SystemExit("test-camera split is empty")
    sizes = sorted({(row["width"], row["height"]) for row in rows})
    if len(sizes) != 1:
        raise SystemExit(f"mixed test resolutions are not supported by this table: {sizes}")
    payload = {
        "schema": "react.hpca.camera_manifest.v1", "source": str(args.source.resolve()),
        "images": args.images, "resolution_argument": args.resolution,
        "runtime_resolution": list(sizes[0]), "test_views": len(rows), "cameras": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "cameras"}))


if __name__ == "__main__":
    main()
