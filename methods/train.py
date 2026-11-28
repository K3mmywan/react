#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from artifactlib.config import dataset, method, read_json, repo_root, scene_ply  # noqa: E402


ENVIRONMENTS = {
    "vanilla_3dgs": "gs", "lightgaussian": "lightgaussian",
    "rdo_gaussian": "rdo_3dgs", "compact3dgs": "compact3dgs",
    "fcgs": "fcgs", "c3dgs": "c3dgs", "ours": "react",
}


def conda(env: str, *command: object) -> list[str]:
    return ["conda", "run", "--no-capture-output", "-n", env, *map(str, command)]


def cli_options(values: dict[str, Any], *, exclude: set[str] | None = None) -> list[str]:
    result: list[str] = []
    for key, value in values.items():
        if key in (exclude or set()) or value is None or value is False:
            continue
        option = "--" + key
        if value is True:
            result.append(option)
        elif isinstance(value, list):
            result += [option, *map(str, value)]
        else:
            result += [option, str(value)]
    return result


def rate_record(scene: str) -> dict[str, Any]:
    records = read_json("configs/rdo_compact_10pct.json")["records"]
    return next(record for record in records if record["scene"] == scene)


def commands(args: argparse.Namespace) -> tuple[Path, list[list[str]], dict[str, Any]]:
    spec = dataset(args.dataset)
    if args.scene not in spec["scenes"]:
        raise ValueError(f"{args.scene!r} is not a scene in {spec['name']}")
    source = args.data_root / args.scene
    vanilla = scene_ply(args.vanilla_root, args.scene)
    method_root = args.output_root / args.method / args.scene
    if args.method == "vanilla_3dgs":
        method_root = args.vanilla_root / args.scene
    configuration = args.configuration or method(args.method).get("default_configuration")
    if args.method == "ours" and configuration != "paper_10pct":
        method_root = args.output_root / "ours" / "ablations" / configuration / args.scene
    method_root.mkdir(parents=True, exist_ok=True)
    env = ENVIRONMENTS[args.method]
    command_list: list[list[str]] = []
    parameters: dict[str, Any] = {}

    if args.method == "vanilla_3dgs":
        repo = repo_root("gaussian-splatting")
        command_list.append(conda(env, "python", repo / "train.py", "-s", source, "-m", method_root,
                                  "--eval", "--iterations", 30000, "--save_iterations", 30000, "-r", -1))
    elif args.method == "lightgaussian":
        repo = repo_root("LightGaussian")
        parameters = read_json("configs/lightgaussian_10pct.json")
        prune = method_root / "pruned"
        command_list.append(conda(env, "python", repo / "prune_finetune.py", "-s", source, "-m", prune,
            "--eval", "--quiet", "--port", 0, "--start_pointcloud", vanilla,
            "--iterations", parameters["prune_iterations"], "--save_iterations", parameters["prune_iterations"],
            "--test_iterations", -1, "--prune_iterations", 2, "--prune_percent", parameters["prune_percent"],
            "--prune_type", parameters["prune_type"], "--prune_decay", parameters["prune_decay"],
            "--v_pow", parameters["v_pow"], "--position_lr_init", 0.000005,
            "--position_lr_max_steps", parameters["prune_iterations"]))
        pruned_ply = prune / f"point_cloud/iteration_{parameters['prune_iterations']}/point_cloud.ply"
        command_list.append(conda(env, "python", repo / "vectree/vectree.py", "--important_score_npz_path", prune,
            "--input_path", pruned_ply, "--save_path", method_root / "package",
            "--vq_ratio", parameters["vq_ratio"], "--codebook_size", parameters["codebook_size"],
            "--sh_degree", 3, "--iteration_num", parameters["vq_iterations"], "--no_save_ply", "True"))
    elif args.method == "rdo_gaussian":
        repo = repo_root("RDO-Gaussian")
        parameters = rate_record(args.scene)["rdo"]["training_parameters"]
        clean = {key: value for key, value in parameters.items() if not key.endswith("_cbdim")}
        command_list.append(conda(env, "python", repo / "train.py", "-s", source, "-m", method_root,
            "--eval", "--quiet", "--warmstart_ply", vanilla, *cli_options(clean)))
    elif args.method == "compact3dgs":
        repo = repo_root("Compact-3DGS")
        record = rate_record(args.scene)["compact"]
        parameters = {**record["training_parameters"], **record["model_export_parameters"]}
        # net_lr_step is already the repository default; its public argparse
        # declares a scalar list type and cannot parse a conventional CLI list.
        clean = {key: value for key, value in parameters.items() if key != "net_lr_step"}
        command_list.append(conda(env, "python", repo / "train.py", "-s", source, "-m", method_root,
            "-i", spec["images"], "-r", -1, "--eval", "--quiet", "--comp", "--store_npz", *cli_options(clean)))
    elif args.method == "fcgs":
        repo = repo_root("FCGS")
        parameters = read_json("configs/fcgs_c3dgs_fixed.json")["fcgs"][args.scene]
        command_list.append(conda(env, "python", repo / "encode_single_scene.py", "--lmd", parameters["lambda"],
            "--nr", parameters["nr"], "--determ", parameters["determ"], "--per_step_size", parameters["per_step_size"],
            "--ply_path_from", vanilla, "--bit_path_to", method_root / "bitstreams"))
    elif args.method == "c3dgs":
        repo = repo_root("C3DGS")
        parameters = read_json("configs/fcgs_c3dgs_fixed.json")["c3dgs"][args.scene]
        command_list.append(conda(env, "python", ROOT / "methods/seeded_c3dgs.py", "-m", args.vanilla_root / args.scene,
            "-s", source, "-i", spec["images"], "-r", -1, "--eval", "--data_device", "cuda", "--load_iteration", 30000,
            "--output_vq", method_root, *cli_options(parameters, exclude={"load_iteration", "seed", "sort_morton"})))
    elif args.method == "ours":
        ours_parameters = read_json("configs/ours_10pct.json")
        parameters = ours_parameters
        light = repo_root("LightGaussian")
        if configuration == "paper_10pct":
            source_model = method_root / "lightgaussian_pruned"
            prune_iterations = ours_parameters["small_scene"]["prune_iterations"]
            command_list.append(conda("lightgaussian", "python", light / "prune_finetune.py", "-s", source,
                "-m", source_model, "--eval", "--quiet", "--port", 0, "--start_pointcloud", vanilla,
                "--iterations", prune_iterations, "--save_iterations", prune_iterations, "--test_iterations", -1,
                "--prune_iterations", 2, "--prune_percent", ours_parameters["small_scene"]["prune_percent"],
                "--prune_type", ours_parameters["small_scene"]["prune_type"], "--prune_decay", 1,
                "--v_pow", ours_parameters["small_scene"]["v_pow"], "--position_lr_init", 0.000005,
                "--position_lr_max_steps", prune_iterations))
            source_ply = source_model / f"point_cloud/iteration_{prune_iterations}/point_cloud.ply"
        else:
            parameters = {"source": "canonical Vanilla PLY", "configuration": configuration,
                          **read_json("configs/ablations.json")["configs"][configuration]}
            source_model = args.vanilla_root / args.scene
            source_ply = vanilla
        command_list.append(conda(env, "python", ROOT / "ours/offline_compress.py", "--dataset", args.dataset,
            "--scene", args.scene, "--source-model", source_model, "--output", method_root,
            "--source-ply", source_ply, "--configuration", configuration))
    else:
        raise ValueError(args.method)
    return method_root, command_list, parameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True); parser.add_argument("--method", required=True); parser.add_argument("--scene", required=True)
    parser.add_argument("--data-root", type=Path, required=True); parser.add_argument("--vanilla-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True); parser.add_argument("--configuration")
    args = parser.parse_args()
    target, command_list, parameters = commands(args)
    record = {"schema": "react.hpca.training.v1", "dataset": args.dataset, "scene": args.scene,
              "method": args.method, "parameters": parameters, "commands": command_list}
    (target / "training_invocation.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    environment = os.environ.copy()
    if args.method == "c3dgs":
        environment["ARTIFACT_C3DGS_REPO"] = str(repo_root("C3DGS"))
        environment["PYTHONHASHSEED"] = "0"
    log = target / "train.log"
    with log.open("a", encoding="utf-8") as handle:
        for command in command_list:
            handle.write("$ " + shlex.join(map(str, command)) + "\n"); handle.flush()
            subprocess.run(list(map(str, command)), cwd=repo_root({
                "vanilla_3dgs":"gaussian-splatting", "lightgaussian":"LightGaussian",
                "rdo_gaussian":"RDO-Gaussian", "compact3dgs":"Compact-3DGS", "fcgs":"FCGS",
                "c3dgs":"C3DGS", "ours":"gaussian-splatting"}[args.method]),
                env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
    if args.method == "fcgs":
        value = parameters["lambda"]
        source = repo_root("FCGS") / "checkpoints" / f"checkpoint_{value}.pkl"
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, target / "checkpoint.pkl")


if __name__ == "__main__":
    main()
