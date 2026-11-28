"""One quality path shared by every Artifact worker.

Predictions and manifest GT are compared in the same RGB8 domain. The active
method repository supplies the standard 3DGS PSNR/SSIM functions; LPIPS is
always the Artifact-vendored lpipsPyTorch VGG implementation.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, Iterable

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))


def rgb8(tensor: torch.Tensor) -> torch.Tensor:
    return tensor[:3].clamp(0, 1).mul(255).round().div(255).contiguous()


def manifest_gt(item: dict, resolution: tuple[int, int]) -> torch.Tensor:
    width, height = resolution
    with Image.open(Path(item["image_path"])) as source:
        image = source.convert("RGB")
        if image.size != (width, height):
            # Match Pillow's RGB resize default used by the original 3DGS
            # camera loader, but spell it out so upgrades cannot change it.
            resampling = getattr(Image, "Resampling", Image)
            image = image.resize((width, height), resampling.BICUBIC)
        array = np.asarray(image).copy()
    return torch.from_numpy(array).permute(2, 0, 1).cuda().float().div(255).contiguous()


def evaluate_manifest(
    model: object,
    views: Iterable[object],
    manifest: dict,
    draw: Callable[[object, object], torch.Tensor],
) -> dict[str, float]:
    from lpipsPyTorch import lpips
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    resolution = tuple(manifest["runtime_resolution"])
    values = {key: [] for key in ("psnr", "ssim", "lpips")}
    view_list = list(views)
    if len(view_list) != len(manifest["cameras"]):
        raise RuntimeError("view count does not match shared manifest")
    paired = zip(view_list, manifest["cameras"])
    with torch.inference_mode():
        for view, item in paired:
            prediction = rgb8(draw(model, view))
            gt = manifest_gt(item, resolution)
            if prediction.shape != gt.shape:
                raise RuntimeError(
                    f"render/GT shape mismatch for {item['image_name']}: "
                    f"{tuple(prediction.shape)} != {tuple(gt.shape)}"
                )
            values["psnr"].append(float(psnr(prediction, gt).mean()))
            values["ssim"].append(float(ssim(prediction, gt).mean()))
            values["lpips"].append(float(lpips(prediction, gt, net_type="vgg").mean()))
    return {key: sum(rows) / len(rows) for key, rows in values.items()}
