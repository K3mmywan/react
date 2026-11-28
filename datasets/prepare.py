#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from artifactlib.config import dataset  # noqa: E402


MIP_URLS = (
    "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip",
    "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip",
)
TANDT_DB_URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"download {url} -> {destination}", flush=True)
    urllib.request.urlretrieve(url, partial)
    partial.replace(destination)
    return destination


def extract(archive: Path, destination: Path) -> None:
    marker = destination / f".{archive.stem}.extracted"
    if marker.exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(destination)
    marker.touch()


def prepare(name: str, destination: Path) -> None:
    if name == "mipnerf360":
        for url in MIP_URLS:
            archive = download(url, destination / "_archives" / Path(url).name)
            extract(archive, destination)
    elif name in {"tanksandtemples", "deepblending"}:
        archive = download(TANDT_DB_URL, destination / "_archives" / "tandt_db.zip")
        extract(archive, destination)


def verify(name: str, destination: Path) -> list[str]:
    spec = dataset(name)
    missing: list[str] = []
    for scene in spec["scenes"]:
        scene_root = destination / scene
        for folder in (spec["images"], "sparse/0"):
            if not (scene_root / folder).is_dir():
                missing.append(str(scene_root / folder))
    return missing


def link_nested_scenes(name: str, destination: Path) -> None:
    spec = dataset(name)
    for scene in spec["scenes"]:
        target = destination / scene
        if target.exists() or target.is_symlink():
            continue
        candidates = [path for path in destination.rglob(scene)
                      if (path / spec["images"]).is_dir() and (path / "sparse/0").is_dir()]
        if len(candidates) > 1:
            raise ValueError(f"multiple extracted copies of {scene} under {destination}: {candidates}")
        if candidates:
            target.symlink_to(candidates[0].relative_to(destination), target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    spec = dataset(args.dataset)
    destination = args.destination.expanduser().resolve()
    if not args.verify_only:
        link_nested_scenes(spec["name"], destination)
        if verify(spec["name"], destination):
            prepare(spec["name"], destination)
            link_nested_scenes(spec["name"], destination)
    missing = verify(spec["name"], destination)
    if missing:
        print("dataset verification failed; missing:", file=sys.stderr)
        print("\n".join(f"  {item}" for item in missing), file=sys.stderr)
        raise SystemExit(2)
    print(f"verified {spec['display_name']} at {destination}")


if __name__ == "__main__":
    main()
