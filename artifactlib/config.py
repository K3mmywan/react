from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def read_json(relative: str | Path) -> dict[str, Any]:
    path = Path(relative)
    if not path.is_absolute():
        path = ROOT / path
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_dataset(name: str) -> str:
    config = read_json("configs/datasets.json")
    lowered = name.lower()
    lowered = config.get("aliases", {}).get(lowered, lowered)
    if lowered not in config["datasets"]:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(config['datasets'])}")
    return lowered


def dataset(name: str) -> dict[str, Any]:
    key = canonical_dataset(name)
    value = dict(read_json("configs/datasets.json")["datasets"][key])
    value["name"] = key
    return value


def canonical_method(name: str) -> str:
    config = read_json("configs/methods.json")
    lowered = name.lower()
    lowered = config.get("aliases", {}).get(lowered, lowered)
    if lowered not in config["methods"]:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(config['methods'])}")
    return lowered


def method(name: str) -> dict[str, Any]:
    key = canonical_method(name)
    value = dict(read_json("configs/methods.json")["methods"][key])
    value["name"] = key
    return value


def vanilla_root(override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    if os.environ.get("ARTIFACT_VANILLA_ROOT"):
        return Path(os.environ["ARTIFACT_VANILLA_ROOT"]).expanduser().resolve()
    root = ROOT / "checkpoints"
    return (root / ("vanilla_3dgs" if (root / "vanilla_3dgs").is_dir() else "vanilla")).resolve()


def dataset_root(spec: dict[str, Any], override: str | Path | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    variable = f"ARTIFACT_DATA_{spec['name'].upper()}"
    if os.environ.get(variable):
        return Path(os.environ[variable]).expanduser().resolve()
    return (ROOT / spec["default_root"]).resolve()


def scene_ply(root: Path, scene: str) -> Path:
    return root / scene / "point_cloud/iteration_30000/point_cloud.ply"


def react_model_directory(root: Path, scene: str, configuration: str) -> Path:
    if configuration == "paper_10pct":
        candidates = (root / "ours" / scene, root / "react_pruned" / scene)
    else:
        prepared = root / "ours" / "ablations" / configuration / scene
        candidates = (prepared, root / "react_unpruned" / scene) if configuration == "react" else (prepared,)
    return next((path for path in candidates if path.is_dir()), candidates[0])


def scenes(dataset_name: str, selected: list[str] | None = None) -> list[str]:
    available = dataset(dataset_name)["scenes"]
    if not selected:
        return list(available)
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"scene(s) {unknown} do not belong to {dataset_name}")
    return [name for name in available if name in selected]


def repo_root(repo: str) -> Path:
    variable = "ARTIFACT_REPO_" + repo.upper().replace("-", "_")
    if os.environ.get(variable):
        return Path(os.environ[variable]).expanduser().resolve()
    return (ROOT / "third_party" / repo).resolve()
