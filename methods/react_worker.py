#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods"))
from quality_common import evaluate_manifest  # noqa: E402
from runtime_common import runtime_measure  # noqa: E402


def parameter(value):
    if isinstance(value, np.ndarray): value = torch.from_numpy(value)
    return nn.Parameter(value.to(device="cuda", dtype=torch.float32).contiguous().requires_grad_(True))


def storage_bytes(model: Path, configuration: str) -> int:
    if configuration == "paper_10pct" and (model / "size_report.json").is_file():
        report = json.loads((model / "size_report.json").read_text())
        if "total_bytes" in report:
            return int(report["total_bytes"])
    files: set[Path] = set()
    point_clouds = sorted((model / "point_cloud").glob("iteration_*"))
    point_cloud = point_clouds[-1] if point_clouds else model / "point_cloud/iteration_30000"
    files.update(point_cloud.glob("xyz_*.npy"))
    if configuration == "paper_10pct":
        texture_dirs = [model / "sh1_15_bc7" if (model / "sh1_15_bc7").is_dir() else model / "sh1_15_bc1"]
    elif configuration == "react": texture_dirs = [model / "sh1_15_bc1"]
    elif configuration.startswith("texture_"):
        fmt = configuration.removeprefix("texture_"); texture_dirs = [model / f"sh0_15_{fmt}", model / f"attr_{fmt}"]
    else: texture_dirs = []
    for directory in texture_dirs:
        files.update(path for path in directory.rglob("*") if path.is_file() and (path.suffix == ".dds" or path.name == "normalization.json"))
    bits = model / "video/bitstreams"
    if bits.exists(): files.update(path for path in bits.iterdir() if path.suffix in {".hevc", ".h264"})
    files.update(path for path in (model / "metadata.json", model / "manifest.json", model / "artifact_package.json",
                                   model / "video/metadata.json", model / "size_report.json") if path.is_file())
    return sum(path.stat().st_size for path in files)


def compact3_minmax(metadata: dict) -> tuple[torch.Tensor, torch.Tensor]:
    order = [("sh_coeff_00", 0), ("sh_coeff_00", 1), ("sh_coeff_00", 2),
             ("scale_xyz", 0), ("scale_xyz", 1), ("scale_xyz", 2),
             ("rotation_xyz", 0), ("rotation_xyz", 1), ("rotation_xyz", 2),
             ("packed_attr", 0), ("packed_attr", 1)]
    return (
        torch.tensor([float(metadata["quantization"][name]["min"][index]) for name, index in order], dtype=torch.float32),
        torch.tensor([float(metadata["quantization"][name]["max"][index]) for name, index in order], dtype=torch.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("mode", choices=("runtime", "quality"))
    parser.add_argument("--model", type=Path, required=True); parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--codec-root", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configuration", choices=("paper_10pct", "video_only", "texture_bc7", "texture_bc1", "react"), required=True)
    args = parser.parse_args(); gs = Path(os.environ.get("REACT_GS_ROOT", args.codec_root / "gaussian-splatting"))
    sys.path[:0] = [str(gs), str(gs / "submodules/diff-gaussian-rasterization"), str(args.codec_root)]
    from gaussian_renderer import render
    from scene.cameras import Camera
    from scene.gaussian_model import GaussianModel
    from tmu_codec.config import ToolPaths
    from tmu_codec.pipeline import decode_bundle, reconstruct_bundle
    manifest = json.loads(args.manifest.read_text()); width, height = manifest["runtime_resolution"]
    views = [Camera((width, height), colmap_id=int(item["uid"]), R=np.asarray(item["R"], np.float32), T=np.asarray(item["T"], np.float32),
                    FoVx=float(item["fov_x"]), FoVy=float(item["fov_y"]), depth_params=None, image=None, invdepthmap=None,
                    image_name=str(item["image_name"]), uid=index, data_device="cuda", keep_gt_on_cpu=True,
                    is_test_dataset=True, is_test_view=True) for index, item in enumerate(manifest["cameras"])]
    if args.configuration in {"paper_10pct", "react"}:
        storage = "bc7_mixed" if args.configuration == "paper_10pct" else "bc1_mixed"
        sh_dir = args.model / "sh1_15_bc1"
        if args.configuration == "paper_10pct" and (args.model / "sh1_15_bc7").is_dir():
            sh_dir = args.model / "sh1_15_bc7"
        attr_dir = ""
    elif args.configuration == "texture_bc7": storage, sh_dir, attr_dir = "bc7_attr_full", args.model / "sh0_15_bc7", args.model / "attr_bc7"
    elif args.configuration == "texture_bc1": storage, sh_dir, attr_dir = "bc1_attr_full", args.model / "sh0_15_bc1", args.model / "attr_bc1"
    else: storage, sh_dir, attr_dir = "global", "", ""
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False,
                     speedysplat_preprocess=False, sh_storage=storage, sh_bc6h_dir=str(sh_dir), sh_attr_dir=str(attr_dir),
                     sh_bc6h_presorted=True)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    def load_native_mixed():
        native = args.codec_root / "cold_start_bc1_speedy/native_loader"
        if str(native) not in sys.path:
            sys.path.insert(0, str(native))
        import bc1_speedy_native_loader

        metadata_path = args.model / "video/sequences_method2/metadata.json"
        if not metadata_path.is_file():
            metadata_path = args.model / "video/metadata.json"
        metadata = json.loads(metadata_path.read_text())
        streams = [str(args.model / "video/bitstreams" / item["bitstream_file"]) for item in metadata["videos"]]
        mins, maxs = compact3_minmax(metadata)
        xyz_path = args.model / metadata["xyz_file"]
        if not xyz_path.is_file():
            xyz_path = args.model / "point_cloud" / f"iteration_{metadata['iteration']}" / metadata["xyz_file"]
        began = threading.Event()

        def decode():
            began.set()
            return bc1_speedy_native_loader.decode_and_dequantize_nvdec(
                streams, mins, maxs, int(metadata["gaussian_count"]), int(metadata["frame_count"]),
                int(metadata["frame_height"]), int(metadata["frame_width"]), int(metadata["gaussians_per_frame"]),
                4, 8, False, False,
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(decode); began.wait()
            xyz_host = np.load(xyz_path).astype(np.float32, copy=False)
            xyz = torch.from_numpy(xyz_host).to(device="cuda").contiguous()
            torch.cuda.current_stream().synchronize()
            tensors = future.result()
        torch.cuda.synchronize()
        gaussian = GaussianModel(3)
        gaussian._xyz = nn.Parameter(xyz.requires_grad_(True))
        gaussian._features_dc = nn.Parameter(tensors["sh0"].requires_grad_(True))
        gaussian._features_rest = nn.Parameter(torch.empty((xyz.shape[0], 0, 3), device="cuda").requires_grad_(True))
        gaussian._opacity = nn.Parameter(tensors["opacity"].requires_grad_(True))
        gaussian._scaling = nn.Parameter(tensors["scaling"].requires_grad_(True))
        gaussian._rotation = nn.Parameter(tensors["rotation"].requires_grad_(True))
        gaussian.active_sh_degree = gaussian.max_sh_degree
        return gaussian

    def load_model():
        if args.configuration in {"paper_10pct", "react"}:
            return load_native_mixed()
        gaussian = GaussianModel(3)
        if args.configuration.startswith("texture_"):
            point_cloud = sorted((args.model / "point_cloud").glob("iteration_*"))[-1]
            candidates = sorted(point_cloud.glob("xyz_*.npy"))
            if not candidates: raise FileNotFoundError(f"no xyz array under {point_cloud}")
            xyz = np.load(candidates[0]).astype(np.float32, copy=False)
            gaussian._xyz = parameter(xyz)
            gaussian._features_dc = nn.Parameter(torch.empty((0, 1, 3), device="cuda")); gaussian._features_rest = nn.Parameter(torch.empty((0, 15, 3), device="cuda"))
            gaussian._opacity = nn.Parameter(torch.empty((0, 1), device="cuda")); gaussian._scaling = nn.Parameter(torch.empty((0, 3), device="cuda")); gaussian._rotation = nn.Parameter(torch.empty((0, 4), device="cuda"))
        else:
            tools = ToolPaths(repo_root=args.codec_root, gs_root=gs, python_bin=Path(sys.executable),
                encoder_bin=Path(os.environ.get("REACT_APPENC", args.codec_root / "video_codec_build/AppEncode/AppEncCuda/AppEncCuda")),
                decoder_bin=Path(os.environ.get("REACT_APPDEC", args.codec_root / "video_codec_build/AppDecode/AppDec/AppDec")),
                multi_decoder_bin=Path(os.environ.get("REACT_APPDEC_MULTIFILE", args.codec_root / "video_codec_build/AppDecode/AppDecMultiFiles/AppDecMultiFiles")),
                ffmpeg_bin=Path(os.environ.get("REACT_FFMPEG", "ffmpeg")))
            with tempfile.TemporaryDirectory(prefix="artifact_react_") as temporary:
                work = Path(temporary)
                (work / "video").mkdir()
                for name in ("point_cloud", "video/bitstreams", "video/sequences_method2"):
                    (work / name).symlink_to((args.model / name).resolve(), target_is_directory=True)
                npz = work / "point_cloud_mixed.npz"
                decode_bundle(model=work, tools=tools, force=True, backend="nvdec_multifile")
                reconstruct_bundle(model=work, tools=tools, out=npz, force=True)
                with np.load(npz) as values:
                    gaussian._xyz = parameter(values["xyz"]); gaussian._features_dc = parameter(values["sh0"].reshape(-1, 1, 3))
                    gaussian._opacity = parameter(values["opacity"]); gaussian._scaling = parameter(values["scaling"]); gaussian._rotation = parameter(values["rotation"])
                    gaussian._features_rest = parameter(values["sh_rest"])
        gaussian.active_sh_degree = gaussian.max_sh_degree
        return gaussian

    def draw(model, camera): return render(camera, model, pipe, background)["render"]

    if args.mode == "runtime":
        def load_and_first():
            model = load_model()
            with torch.no_grad(): first = draw(model, views[0])
            return model, first
        result = runtime_measure(load_and_first, draw, views)
    else:
        result = evaluate_manifest(load_model(), views, manifest, draw)
    result.update({"method": "ours", "configuration": args.configuration, "model": str(args.model),
                   "storage_bytes": storage_bytes(args.model, args.configuration),
                   "test_views": len(views), "resolution": [width, height]})
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result))


if __name__ == "__main__": main()
