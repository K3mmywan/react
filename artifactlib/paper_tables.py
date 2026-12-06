"""Select and reproduce rows from the two paper tables."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from .commands import method_command
from .config import ROOT, canonical_dataset, canonical_method, dataset, dataset_root, method as method_config, react_model_directory, read_json, scene_ply
from .results import METRICS, average_row, read_jsonl
from .runner import execute

IV_DATASETS = ("tanksandtemples", "deepblending", "mipnerf360")
VARIANTS = {"video_only": "video_only", "texture_only": "texture_bc1", "react": "react"}
VI_METRICS = ("psnr", "storage_mb", "memory_gb", "csl", "fps")


def format_csv_row(row: dict, metrics: tuple[str, ...] = METRICS) -> dict:
    return {**row, **{key: f"{float(row[key]):.2f}" for key in metrics if row.get(key) not in (None, "")}}


def normalize(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def checked_option(parser: argparse.ArgumentParser, convert, value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return convert(value.strip().lower())
    except ValueError as error:
        try:
            return convert(normalize(value))
        except ValueError:
            parser.error(str(error))


def model_directory(root: Path, scene: str, method: str,
                    configuration: str | None, vanilla: Path) -> Path:
    if method == "ours":
        return react_model_directory(root, scene, configuration or method_config("ours")["default_configuration"])
    if method == "vanilla_3dgs":
        return vanilla / scene
    return root / method / scene


def reproduce_scene(args, run_root: Path, dataset_name: str, scene: str, method: str,
                    configuration: str | None, vanilla: Path) -> dict:
    spec = dataset(dataset_name)
    data = dataset_root(spec, args.data_root)
    work = run_root / dataset_name / (configuration or method) / scene
    model = model_directory(args.checkpoint_root, scene, method, configuration, vanilla)

    if not model.is_dir() and configuration in VARIANTS.values():
        source_ply = scene_ply(vanilla, scene)
        if not args.dry_run and not source_ply.is_file():
            raise FileNotFoundError(f"Vanilla PLY required for {configuration}: {source_ply}")
        model = work / "package"
        env = os.environ.get("ARTIFACT_ENV_OURS", "react")
        prepare = ["conda", "run", "--no-capture-output", "-n", env, "python",
                   str(ROOT / "ours/offline_compress.py"), "--dataset", dataset_name, "--scene", scene,
                   "--source-model", str(vanilla / scene), "--source-ply", str(source_ply),
                   "--output", str(model), "--configuration", configuration]
        try:
            execute(prepare, cwd=ROOT, dry_run=args.dry_run)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Offline preparation failed for {scene}/{configuration}. Logs are in {model / 'logs'}") from error
    elif not args.dry_run and not model.is_dir():
        raise FileNotFoundError(f"checkpoint for {dataset_name}/{scene}/{method}: {model}")

    result = work / "result.jsonl"
    command = method_command("evaluate", dataset=dataset_name, method=method, scene=scene, data_root=data,
                             vanilla_root=vanilla, output_root=args.checkpoint_root, repeats=args.repeats,
                             configuration=configuration)
    command += ["--model", str(model), "--run-root", str(work), "--result-file", str(result)]
    try:
        execute(command, cwd=ROOT, dry_run=args.dry_run)
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Evaluation failed for {dataset_name}/{scene}/{method}. Logs are in {work}") from error
    return {} if args.dry_run else read_jsonl(result)[0]


def main(table: str) -> int:
    performance = table == "iv"
    parser = argparse.ArgumentParser(description=f"Reproduce rows of paper TABLE {table.upper()}.")
    parser.add_argument("--dataset", help="dataset ID, or infer from --scene")
    parser.add_argument("--scene", help="scene ID for a single-scene diagnostic")
    if performance:
        parser.add_argument("--method", help="method ID, such as react, vanilla, or fcgs")
    else:
        parser.add_argument("--variant", help="video_only, texture_only (BC1), or react")
    parser.add_argument("--data-root", type=Path, help="directory containing the scene folders")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--vanilla-root", type=Path, help="small-scene Vanilla checkpoint directory")
    parser.add_argument("--repeats", type=int, default=3, help="fresh-process runtime repetitions")
    parser.add_argument("--output", type=Path, help="output CSV path")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running or writing results")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    args.checkpoint_root = args.checkpoint_root.expanduser().resolve()
    vanilla = args.vanilla_root or os.environ.get("ARTIFACT_VANILLA_ROOT")
    if vanilla:
        vanilla = Path(vanilla).expanduser().resolve()
    else:
        vanilla = args.checkpoint_root / "vanilla_3dgs"
        if not vanilla.is_dir() and (args.checkpoint_root / "vanilla").is_dir():
            vanilla = args.checkpoint_root / "vanilla"
    selected_dataset = checked_option(parser, canonical_dataset, args.dataset)
    scene = normalize(args.scene) if args.scene else None

    if performance:
        selected_method = checked_option(parser, canonical_method, args.method)
        methods = read_json("configs/methods.json")["methods"]
        rows = [(name, method) for name in IV_DATASETS
                if (not selected_dataset or name == selected_dataset)
                and (not scene or scene in dataset(name)["scenes"])
                for method, spec in methods.items()
                if spec["small"] and (not selected_method or method == selected_method)]
        datasets = {name for name, _ in rows}
    else:
        variant = normalize(args.variant) if args.variant else None
        if variant and variant not in VARIANTS:
            parser.error(f"unknown variant {args.variant!r}. Choose from {', '.join(VARIANTS)}")
        rows = [(name, item) for name in read_json("configs/ablations.json")["scope"]
                if (not selected_dataset or name == selected_dataset)
                and (not scene or scene in dataset(name)["scenes"])
                for item in VARIANTS if not variant or item == variant]
        datasets = {name for name, _ in rows}
    if not rows:
        parser.error("the selection matches no paper rows")
    if args.data_root:
        if len(datasets) > 1:
            parser.error("--data-root requires selecting one dataset. Use ARTIFACT_DATA_* for multiple roots.")
        args.data_root = args.data_root.expanduser().resolve()

    label = f"table_{table}"
    work = ROOT / "runs/tables" / f"{label}_{uuid4().hex[:12]}"
    output = args.output.expanduser().resolve() if args.output else work / f"{label}.csv"
    results = []
    for first, second in rows:
        if performance:
            name, method = first, second
            spec = dataset(name)
            chosen = [scene] if scene else spec["scenes"]
            configuration = method_config(method).get("default_configuration")
            measured = [reproduce_scene(args, work, name, item, method, configuration, vanilla) for item in chosen]
            if args.dry_run:
                continue
            row = average_row(measured) if not scene else measured[0]
        else:
            name, variant = first, second
            config = VARIANTS[variant]
            chosen = [scene] if scene else dataset(name)["scenes"]
            measured = [reproduce_scene(args, work, name, item, "ours", config, vanilla)
                        for item in chosen]
            if args.dry_run:
                continue
            if any(result["status"] != "ok" for result in measured):
                raise SystemExit(f"Cannot aggregate incomplete TABLE VI row {name}/{variant}. Logs are in {work}")
            row = measured[0] if scene else average_row(measured)
            row["variant"] = variant
            row["csl"] = row["csl_s"]
        results.append(row)

    if not args.dry_run:
        metrics = METRICS if performance else VI_METRICS
        fields = (("dataset", "scene", "method", *METRICS, "status", "notes") if performance
                  else ("dataset", "variant", *VI_METRICS))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(format_csv_row(row, metrics) for row in results)
        print(f"{output} ({len(results)} rows)")
    return 0
