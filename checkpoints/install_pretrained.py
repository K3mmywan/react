#!/usr/bin/env python3
"""Install or link author model packages into the canonical Artifact layout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--copy", action="store_true", help="copy instead of making a relative symlink")
    args = parser.parse_args()
    source = args.source.expanduser().resolve(); target = (args.root / args.method / args.scene).resolve()
    if not source.exists():
        raise SystemExit(f"missing source: {source}")
    if target.exists() or target.is_symlink():
        raise SystemExit(f"target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.copy:
        import shutil
        shutil.copytree(source, target) if source.is_dir() else shutil.copy2(source, target)
    else:
        target.symlink_to(os.path.relpath(source, target.parent), target_is_directory=source.is_dir())
    print(f"installed {args.method}/{args.scene}: {target} -> {source}")


if __name__ == "__main__":
    main()
