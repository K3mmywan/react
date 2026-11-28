#!/usr/bin/env python3
"""Fetch immutable metric weights and verify their SHA-256 digests."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/metric_weights"
TORCH_CACHE = Path.home() / ".cache/torch/hub/checkpoints"
FILES = (
    (
        "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/"
        "082bb24f84c091ea94de2867d34c4544f68e0963/lpips/weights/v0.1/vgg.pth",
        ASSETS / "vgg_lpips_v0.1.pth",
        "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    ),
    (
        "https://download.pytorch.org/models/vgg16-397923af.pth",
        TORCH_CACHE / "vgg16-397923af.pth",
        "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    ),
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    for url, destination, expected in FILES:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file() or digest(destination) != expected:
            temporary = destination.with_suffix(destination.suffix + ".part")
            with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if digest(temporary) != expected:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 mismatch for {url}")
            temporary.replace(destination)
        print(f"OK {destination} {expected}")


if __name__ == "__main__":
    main()
