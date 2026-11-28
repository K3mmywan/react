#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from artifactlib.config import dataset, method, react_model_directory, repo_root  # noqa: E402
from artifactlib.results import upsert_jsonl  # noqa: E402


ENVS = {"vanilla_3dgs":"gs", "lightgaussian":"lightgaussian", "rdo_gaussian":"rdo_3dgs",
        "compact3dgs":"compact3dgs", "fcgs":"fcgs", "c3dgs":"c3dgs", "ours":"react"}
REPOS = {"vanilla_3dgs":"gaussian-splatting", "lightgaussian":"LightGaussian", "rdo_gaussian":"RDO-Gaussian",
         "compact3dgs":"Compact-3DGS", "fcgs":"FCGS", "c3dgs":"C3DGS"}


def environment_name(method: str) -> str:
    """Allow deployment-specific environment names without changing AE defaults."""
    variable = "ARTIFACT_ENV_" + method.upper().replace("-", "_")
    return os.environ.get(variable, ENVS[method])


def run(command: list[object], log: Path, env: dict[str, str] | None = None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(map(str, command)) + "\n"); handle.flush()
        subprocess.run(list(map(str, command)), stdout=handle, stderr=subprocess.STDOUT, env=env, check=True)


def tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def deployment_bytes(method: str, model: Path) -> int:
    if method == "vanilla_3dgs": return (model / "point_cloud/iteration_30000/point_cloud.ply").stat().st_size
    if method == "lightgaussian": return next(model.rglob("extreme_saving.zip")).stat().st_size
    if method == "rdo_gaussian":
        return tree_bytes(model / "bitstream") + sum((model / name).stat().st_size for name in ("cfg_args", "source_cfg_args") if (model / name).is_file())
    if method == "compact3dgs":
        package = sorted(model.rglob("point_cloud.npz"))[-1]
        return package.stat().st_size + sum((model / name).stat().st_size for name in ("cfg_args", "source_cfg_args") if (model / name).is_file())
    if method == "fcgs": return tree_bytes(model / "bitstreams") + (model / "checkpoint.pkl").stat().st_size
    if method == "c3dgs":
        package = sorted(model.rglob("point_cloud.npz"))[-1]
        return package.stat().st_size + sum((model / name).stat().st_size for name in ("cfg_args", "cfg_args_comp") if (model / name).is_file())
    return tree_bytes(model)


def worker_command(args, mode: str, output: Path, manifest: Path, model: Path, configuration: str) -> list[str]:
    env = environment_name(args.method)
    base = ["conda", "run", "--no-capture-output", "-n", env]
    if args.method == "rdo_gaussian" and args.scene in {"truck", "treehill"}:
        # These pretrained streams require the CDFs produced by PyTorch's AVX-512 path.
        base += ["env", "ATEN_CPU_CAPABILITY=avx512"]
    base += ["python"]
    if args.method in {"vanilla_3dgs", "lightgaussian"}:
        return base + [str(ROOT / "methods/simple_worker.py"), mode, "--method", args.method, "--repo", str(repo_root(REPOS[args.method])),
                       "--model", str(model), "--manifest", str(manifest), "--output", str(output)]
    if args.method in {"rdo_gaussian", "compact3dgs"}:
        return base + [str(ROOT / "methods/compact_rdo_worker.py"), mode, "--method", args.method, "--repo", str(repo_root(REPOS[args.method])),
                       "--model", str(model), "--manifest", str(manifest), "--output", str(output)]
    if args.method == "fcgs":
        return base + [str(ROOT / "methods/fcgs_worker.py"), mode, "--scene", args.scene,
                       "--repo", str(repo_root(REPOS[args.method])), "--model", str(model),
                       "--manifest", str(manifest), "--parameters", str(ROOT / "configs/fcgs_c3dgs_fixed.json"), "--output", str(output)]
    if args.method == "c3dgs":
        return base + [str(ROOT / "methods/c3dgs_worker.py"), mode, "--repo", str(repo_root("C3DGS")), "--model", str(model),
                       "--manifest", str(manifest), "--output", str(output)]
    if args.method == "ours":
        codec = Path(os.environ.get("REACT_CODEC_ROOT", ROOT / "third_party/REACT"))
        return base + [str(ROOT / "methods/react_worker.py"), mode, "--model", str(model), "--manifest", str(manifest),
                       "--codec-root", str(codec), "--configuration", configuration, "--output", str(output)]
    raise NotImplementedError(f"evaluation adapter for {args.method}")


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--dataset", required=True); parser.add_argument("--method", required=True); parser.add_argument("--scene", required=True)
    parser.add_argument("--data-root", type=Path, required=True); parser.add_argument("--vanilla-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True); parser.add_argument("--repeats", type=int, default=3); parser.add_argument("--configuration")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args()
    if args.scene not in dataset(args.dataset)["scenes"]:
        parser.error(f"{args.scene!r} is not a scene in {args.dataset}")
    source = args.data_root / args.scene
    configuration = args.configuration or method(args.method).get(
        "default_configuration", "100%" if args.method == "vanilla_3dgs" else "10%")
    result_file = args.result_file or ROOT / "runs/results" / f"{args.dataset}_{args.method}{'_' + configuration if args.configuration else ''}.jsonl"
    if args.model:
        model = args.model
    elif args.method == "vanilla_3dgs":
        model = args.vanilla_root / args.scene
    elif args.method == "ours":
        model = react_model_directory(args.output_root, args.scene, configuration)
    else:
        model = args.output_root / args.method / args.scene
    if args.method == "fcgs" and (model / "payload/bitstreams").is_dir():
        model = model / "payload"
    if not model.exists(): raise FileNotFoundError(model)
    run_root = args.run_root or ROOT / "runs/raw" / args.method / args.scene / configuration
    manifest = run_root / "manifest.json"
    manifest_env = os.environ.get("ARTIFACT_ENV_GS", ENVS["vanilla_3dgs"])
    run(["conda", "run", "--no-capture-output", "-n", manifest_env, "python", ROOT / "methods/make_manifest.py",
         "--repo", repo_root("gaussian-splatting"), "--source", source, "--images", "images", "--resolution", -1, "--output", manifest], run_root / "manifest.log")
    quality_path = run_root / "quality.json"
    run(worker_command(args, "quality", quality_path, manifest, model, configuration), run_root / "quality.log")
    runtime_rows = []
    for repeat in range(1, args.repeats + 1):
        path = run_root / f"runtime_{repeat}.json"
        run(worker_command(args, "runtime", path, manifest, model, configuration), run_root / f"runtime_{repeat}.log")
        runtime_rows.append(json.loads(path.read_text()))
    quality = json.loads(quality_path.read_text())
    storage = quality["storage_bytes"] if "storage_bytes" in quality else deployment_bytes(args.method, model)
    row = {"dataset": args.dataset, "scene": args.scene, "method": args.method, "configuration": configuration, "status": "ok",
           "psnr": quality["psnr"], "ssim": quality["ssim"], "lpips": quality["lpips"], "storage_mb": storage / 1e6,
           "memory_gb": statistics.median(item["memory_gb"] for item in runtime_rows),
           "csl_s": statistics.median(item["csl_s"] for item in runtime_rows), "fps": statistics.median(item["fps"] for item in runtime_rows),
           "notes": f"median of {args.repeats} fresh-process runtime repetitions"}
    upsert_jsonl(result_file, row); print(json.dumps(row, indent=2))


if __name__ == "__main__": main()
