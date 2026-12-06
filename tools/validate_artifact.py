#!/usr/bin/env python3
"""Dependency-free structural validation for the release bundle."""
from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SMALL_DATASETS = ("mipnerf360", "tanksandtemples", "deepblending")
METHODS = (
    "vanilla_3dgs", "lightgaussian", "rdo_gaussian",
    "compact3dgs", "fcgs", "c3dgs", "ours",
)


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main() -> int:
    errors: list[str] = []
    json_files = sorted(
        path for path in ROOT.rglob("*.json")
        if "runs" not in path.relative_to(ROOT).parts
        and not ("third_party" in path.relative_to(ROOT).parts and path.name != "repos.lock.json")
    )
    for path in json_files:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            errors.append(f"invalid JSON {path.relative_to(ROOT)}: {error}")

    for path in sorted(ROOT.rglob("*.py")):
        if any(part in path.relative_to(ROOT).parts for part in ("runs", "third_party", "vendor")):
            continue
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except Exception as error:
            errors.append(f"Python compile failed {path.relative_to(ROOT)}: {error}")

    datasets = load("configs/datasets.json")["datasets"]
    methods = load("configs/methods.json")["methods"]
    if set(datasets) != set(SMALL_DATASETS):
        errors.append(f"unexpected dataset scope: {sorted(datasets)}")
    scenes = [scene for name in SMALL_DATASETS for scene in datasets[name]["scenes"]]
    if len(scenes) != 13 or len(set(scenes)) != 13:
        errors.append(f"expected 13 unique small scenes, got {scenes}")
    for method in METHODS:
        if method not in methods or not methods[method]["small"]:
            errors.append(f"small-table method missing/disabled: {method}")
    iv_rows = {(dataset, method) for dataset in SMALL_DATASETS for method in METHODS}
    ablations = load("configs/ablations.json")
    scope = ablations["scope"]
    if len(scope) != len(SMALL_DATASETS) or set(scope) != set(SMALL_DATASETS):
        errors.append(f"unexpected TABLE VI dataset scope: {scope}")
    if not {"video_only", "texture_bc1", "react"} <= ablations["configs"].keys():
        errors.append("TABLE VI requires Video-only, Texture-only (BC1), and REACT configurations")
    vi_rows = {(name, variant) for name in scope
                for variant in ("video_only", "texture_only", "react")}
    fixed = load("configs/fcgs_c3dgs_fixed.json")
    for label, values in (("FCGS", fixed["fcgs"]), ("C3DGS", fixed["c3dgs"])):
        missing = sorted(set(scenes) - set(values))
        extra = sorted(set(values) - set(scenes))
        if missing or extra:
            errors.append(f"{label} scene coverage: missing={missing}, extra={extra}")
    rate_config = load("configs/rdo_compact_10pct.json")
    if rate_config.get("target_fraction") != 0.10:
        errors.append("RDO/Compact configurations must declare target_fraction=0.10")
    records = rate_config["records"]
    record_scenes = [record["scene"] for record in records]
    if set(record_scenes) != set(scenes):
        errors.append("RDO/Compact 10% parameter records do not cover the 13 scenes")
    forbidden = {"model_path", "source_path", "warmstart_ply", "start_checkpoint",
                 "source_state", "evidence_note", "training_origin", "parameters_source"}
    def audit_keys(value, location="config"):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in forbidden:
                    errors.append(f"non-portable field {location}.{key}")
                audit_keys(child, f"{location}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                audit_keys(child, f"{location}[{index}]")
        elif isinstance(value, str) and value.startswith("/"):
            errors.append(f"absolute path in {location}")
    audit_keys(rate_config, "rdo_compact_10pct")

    rdo_patch_root = ROOT / "third_party/patches/RDO-Gaussian"
    rdo_patches = sorted(rdo_patch_root.glob("*.patch"))
    direct_registrations = []
    for patch in rdo_patches:
        for number, line in enumerate(patch.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("+") and "add_argument" in line and "--warmstart_ply" in line:
                direct_registrations.append(f"{patch.name}:{number}")
    canonical_warmstart = rdo_patch_root / "10_warmstart.patch"
    if not canonical_warmstart.is_file() or "self.warmstart_ply" not in canonical_warmstart.read_text(encoding="utf-8"):
        errors.append("RDO warm-start ModelParams/Scene patch is missing")
    if direct_registrations:
        errors.append(f"RDO --warmstart_ply is registered twice: {direct_registrations}")

    for relative in ("environment/metric-requirements.txt",
                     "environment/react-requirements.txt"):
        requirements = (ROOT / relative).read_text(encoding="utf-8").splitlines()
        unpinned = [line for line in requirements
                    if line.strip() and not line.lstrip().startswith("#") and "==" not in line]
        if unpinned:
            errors.append(f"unpinned direct dependencies in {relative}: {unpinned}")
    metric_versions = load("environment/versions.json")["metric_packages"]
    metric_lines = (ROOT / "environment/metric-requirements.txt").read_text(encoding="utf-8")
    for package, version in metric_versions.items():
        if f"{package}=={version}" not in metric_lines:
            errors.append(f"metric dependency lock mismatch: {package}=={version}")
    weight_fetcher = (ROOT / "environment/fetch_metric_weights.py").read_text(encoding="utf-8")
    if "PerceptualSimilarity/master/" in weight_fetcher:
        errors.append("metric weights must use an immutable source revision, not master")

    if errors:
        print("Artifact validation FAILED", file=sys.stderr)
        print("\n".join(f"- {item}" for item in errors), file=sys.stderr)
        return 1
    print(f"Artifact validation OK: {len(json_files)} JSON files, {len(iv_rows)} TABLE IV rows, {len(vi_rows)} TABLE VI rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
