#!/usr/bin/env bash
set -euo pipefail

artifact_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
lock_file="$artifact_root/third_party/repos.lock.json"

python - "$lock_file" "$artifact_root/third_party" <<'PY'
import json, subprocess, sys
from pathlib import Path

lock = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2]); root.mkdir(parents=True, exist_ok=True)
for name, spec in lock["repositories"].items():
    path = root / name
    if not path.exists():
        subprocess.run(["git", "clone", "--recursive", spec["url"], str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "fetch", "origin", spec["commit"]], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--detach", spec["commit"]], check=True)
    # third_party checkouts are generated content. Always remove previously
    # applied tracked patches before applying the current ordered patch set;
    # otherwise a deleted/superseded patch can survive an idempotent rerun.
    subprocess.run(["git", "-C", str(path), "reset", "--hard", spec["commit"]], check=True)
    if spec.get("submodules"):
        subprocess.run(["git", "-C", str(path), "submodule", "update", "--init", "--recursive", "--force"], check=True)
    patch_root = root / "patches"
    patches = sorted((patch_root / name).glob("*.patch")) if (patch_root / name).is_dir() else []
    legacy = patch_root / f"{name}.patch"
    if legacy.is_file():
        patches.append(legacy)
    for patch in patches:
        probe = subprocess.run(["git", "-C", str(path), "apply", "--reverse", "--check", str(patch)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if probe.returncode != 0:
            subprocess.run(["git", "-C", str(path), "apply", "--check", str(patch)], check=True)
            subprocess.run(["git", "-C", str(path), "apply", str(patch)], check=True)
    nested_root = patch_root / name / "_submodules"
    if nested_root.is_dir():
        for target_dir in sorted(item for item in nested_root.iterdir() if item.is_dir()):
            target = path / target_dir.name.replace("__", "/")
            for patch in sorted(target_dir.glob("*.patch")):
                probe = subprocess.run(["git", "-C", str(target), "apply", "--reverse", "--check", str(patch)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if probe.returncode != 0:
                    subprocess.run(["git", "-C", str(target), "apply", "--check", str(patch)], check=True)
                    subprocess.run(["git", "-C", str(target), "apply", str(patch)], check=True)
PY
