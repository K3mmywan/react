from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .commands import method_command
from .config import ROOT, canonical_method, dataset, dataset_root, method, read_json, repo_root, scenes, vanilla_root
from .results import append_jsonl, average_row, markdown, read_jsonl, write_csv
from .runner import execute, invocation_record


def add_common(parser: argparse.ArgumentParser, *, include_method: bool = True) -> None:
    parser.add_argument("--dataset", required=True)
    if include_method:
        parser.add_argument("--method", required=True)
    parser.add_argument("--scene", action="append", help="repeat to select scenes; default is the full dataset")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--vanilla-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--dry-run", action="store_true")


def cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[tuple[str, bool, str]] = []
    versions = read_json("environment/versions.json")
    checks.append(("python>=3.10", sys.version_info >= (3, 10), sys.version.split()[0]))
    checks.append(("nvidia-smi", shutil.which("nvidia-smi") is not None, shutil.which("nvidia-smi") or "missing"))
    checks.append(("ffmpeg", shutil.which("ffmpeg") is not None, shutil.which("ffmpeg") or "missing"))
    nvcc = shutil.which("nvcc") or next((str(path) for path in (Path("/usr/local/cuda/bin/nvcc"), Path("/usr/local/cuda-12.1/bin/nvcc"), Path("/usr/local/cuda-13.0/bin/nvcc")) if path.is_file()), None)
    checks.append(("nvcc", nvcc is not None, nvcc or "missing"))
    tool_versions = (
        ("GCC", ["gcc", "-dumpfullversion", "-dumpversion"], versions["reference_platform"]["gcc"]),
        ("CMake", ["cmake", "--version"], versions["reference_platform"]["cmake"]),
        ("Ninja", ["ninja", "--version"], versions["reference_platform"]["ninja"]),
    )
    for label, command, required in tool_versions:
        if shutil.which(command[0]):
            output = subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()
            found = output.splitlines()[0].split()[-1] if output else "unknown"
            checks.append((f"locked {label}", found == required, f"required {required}, found {found}"))
        else:
            checks.append((f"locked {label}", False, f"missing {command[0]}"))
    if shutil.which("ffmpeg"):
        found = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=False).stdout.splitlines()
        found_version = found[0].split()[2] if found else "unknown"
        required = versions["reference_platform"]["ffmpeg"]
        checks.append(("locked FFmpeg", found_version.startswith(required), f"required {required}, found {found_version}"))
    for label, release in (("baseline CUDA toolkit", versions["cuda"]["baseline_system_toolkit"]),
                           ("REACT CUDA toolkit", versions["cuda"]["react_toolkit"])):
        compiler = Path(f"/usr/local/cuda-{release}/bin/nvcc")
        completed = subprocess.run([str(compiler), "--version"], capture_output=True, text=True, check=False) if compiler.is_file() else None
        detail = (completed.stdout + completed.stderr).strip() if completed else f"missing {compiler}"
        checks.append((label, bool(completed and completed.returncode == 0 and f"release {release}" in detail), detail))
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=False)
        gpu = result.stdout.strip() or result.stderr.strip()
    except FileNotFoundError:
        gpu = "unavailable"
    checks.append(("RTX 3090 reference GPU", "3090" in gpu, gpu))
    root = vanilla_root(args.vanilla_root)
    small_scenes = [scene for name in ("mipnerf360", "tanksandtemples", "deepblending")
                    for scene in dataset(name)["scenes"]]
    missing_vanilla = [scene for scene in small_scenes
                       if not (root / scene / "point_cloud/iteration_30000/point_cloud.ply").is_file()]
    checks.append(("13 canonical Vanilla PLYs", not missing_vanilla,
                   str(root) if not missing_vanilla else f"missing {', '.join(missing_vanilla)} under {root}"))
    conda = shutil.which("conda")
    checks.append(("conda", conda is not None, conda or "missing"))
    expected_envs = {"gs", "lightgaussian", "rdo_3dgs", "compact3dgs",
                     "fcgs", "c3dgs", "react"}
    installed_envs: set[str] = set()
    if conda:
        completed = subprocess.run([conda, "env", "list", "--json"], capture_output=True, text=True, check=False)
        if completed.returncode == 0:
            try:
                installed_envs = {Path(path).name for path in json.loads(completed.stdout)["envs"]}
            except (KeyError, json.JSONDecodeError):
                pass
    missing_envs = sorted(expected_envs - installed_envs)
    checks.append(("method Conda environments", not missing_envs,
                   "all present" if not missing_envs else "missing " + ", ".join(missing_envs)))
    expected_stacks = {
        "gs": ("3.7.13", "1.12.1", "0.13.1"),
        "lightgaussian": ("3.9.25", "1.12.1", "0.13.1"),
        "rdo_3dgs": ("3.7.13", "1.12.1", "0.13.1"),
        "compact3dgs": ("3.7.13", "1.12.1", "0.13.1"),
        "fcgs": ("3.7.13", "1.12.1", "0.13.1"),
        "c3dgs": ("3.8.20", "2.4.1", "0.19.1"),
        "react": (versions["react_python"]["python"], versions["react_python"]["torch"], versions["react_python"]["torchvision"]),
    }
    metric_packages = versions["metric_packages"]
    for environment, (python_version, torch_version, torchvision_version) in expected_stacks.items():
        if environment not in installed_envs:
            continue
        probe_code = """
import json, platform, torch, torchvision
try:
    from importlib.metadata import version
except ImportError:
    from importlib_metadata import version
names = ['Pillow', 'nvidia-ml-py']
packages = {}
for name in names:
    try:
        packages[name] = version(name)
    except Exception:
        packages[name] = 'missing'
print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__,
                  'torchvision': torchvision.__version__, 'packages': packages}))
"""
        probe = subprocess.run([conda, "run", "-n", environment, "python", "-c", probe_code],
                               capture_output=True, text=True, check=False)
        try:
            details = json.loads(probe.stdout.strip().splitlines()[-1]) if probe.returncode == 0 else {}
        except (IndexError, json.JSONDecodeError):
            details = {}
        stack_ok = (str(details.get("python", "")).startswith(python_version)
                    and str(details.get("torch", "")).split("+")[0] == torch_version
                    and str(details.get("torchvision", "")).split("+")[0] == torchvision_version)
        package_ok = details.get("packages") == metric_packages
        checks.append((f"{environment} locked Python/Torch stack", stack_ok,
                       json.dumps(details, sort_keys=True) if details else (probe.stderr.strip() or "probe failed")))
        checks.append((f"{environment} locked metric packages", package_ok,
                       json.dumps(details.get("packages", {}), sort_keys=True)))

    def sha256(path: Path) -> str:
        value = hashlib.sha256()
        if path.is_file():
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    value.update(block)
        return value.hexdigest()

    metric_files = {
        ROOT / "assets/metric_weights/vgg_lpips_v0.1.pth": "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
        Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    }
    bad_weights = [str(path) for path, expected in metric_files.items() if sha256(path) != expected]
    checks.append(("pinned LPIPS/VGG weights", not bad_weights,
                   "all SHA-256 digests match" if not bad_weights else "missing/mismatched " + ", ".join(bad_weights)))
    lock = read_json("third_party/repos.lock.json")["repositories"]
    missing_repos, wrong_revisions = [], []
    for name, spec in lock.items():
        checkout = repo_root(name)
        if not (checkout / ".git").exists():
            missing_repos.append(name); continue
        revision = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=False).stdout.strip()
        if revision != spec["commit"]:
            wrong_revisions.append(f"{name}:{revision or 'unknown'}")
    repo_ok = not missing_repos and not wrong_revisions
    repo_detail = "all locked commits present" if repo_ok else f"missing={missing_repos}; wrong_revision={wrong_revisions}"
    checks.append(("locked third-party checkouts", repo_ok, repo_detail))
    codec_root = Path(os.environ.get("REACT_CODEC_ROOT", ROOT / "third_party/REACT"))
    codec_paths = [
        Path(os.environ.get("REACT_APPENC", codec_root / "video_codec_build/AppEncode/AppEncCuda/AppEncCuda")),
        Path(os.environ.get("REACT_APPDEC", codec_root / "video_codec_build/AppDecode/AppDec/AppDec")),
        Path(os.environ.get("REACT_APPDEC_MULTIFILE", codec_root / "video_codec_build/AppDecode/AppDecMultiFiles/AppDecMultiFiles")),
        Path(os.environ.get("REACT_BC_TOOL", codec_root / "gaussian-splatting/tmu_sh/nvtt_bc6h_tool")),
    ]
    missing_codecs = [str(path) for path in codec_paths if not path.is_file()]
    checks.append(("REACT video/texture codec binaries", not missing_codecs,
                   "all present" if not missing_codecs else "missing " + ", ".join(missing_codecs)))
    if conda and "react" in installed_envs:
        native = subprocess.run(
            [conda, "run", "-n", "react", "python", "-c", "import torch; import bc1_speedy_native_loader"],
            capture_output=True, text=True, check=False,
        )
        native_detail = "import OK" if native.returncode == 0 else (native.stderr.strip() or native.stdout.strip())
        checks.append(("REACT NVDEC native loader", native.returncode == 0, native_detail))
    else:
        checks.append(("REACT NVDEC native loader", False, "react environment is not installed"))
    failed = False
    for name, ok, detail in checks:
        print(f"[{'OK' if ok else 'WARN'}] {name}: {detail}")
        failed |= not ok
    record = invocation_record("doctor", {"checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks]})
    print(f"record: {record}")
    return 1 if args.strict and failed else 0


def cmd_dataset(args: argparse.Namespace) -> int:
    spec = dataset(args.dataset)
    script = ROOT / "datasets" / "prepare.py"
    command = [sys.executable, str(script), "--dataset", spec["name"], "--destination", str(args.data_root or dataset_root(spec))]
    if args.verify_only:
        command.append("--verify-only")
    invocation_record("dataset", {"dataset": spec["name"], "dry_run": args.dry_run}, command)
    return execute(command, cwd=ROOT, dry_run=args.dry_run)


def run_method(args: argparse.Namespace, action: str) -> int:
    spec = dataset(args.dataset)
    method_name = canonical_method(args.method)
    method_spec = method(method_name)
    if not method_spec["small"]:
        raise SystemExit(f"{method_name} is not defined for {spec['display_name']}")
    chosen = scenes(spec["name"], args.scene)
    data = dataset_root(spec, args.data_root)
    vanilla = vanilla_root(args.vanilla_root)
    output = args.output_root.resolve()
    for scene in chosen:
        command = method_command(
            action, dataset=spec["name"], method=method_name, scene=scene, data_root=data,
            vanilla_root=vanilla, output_root=output, repeats=getattr(args, "repeats", 3),
            configuration=getattr(args, "configuration", None),
        )
        invocation_record(action, {"dataset": spec["name"], "method": method_name, "scene": scene, "dry_run": args.dry_run}, command)
        execute(command, cwd=ROOT, dry_run=args.dry_run)
    return 0


def cmd_table(args: argparse.Namespace) -> int:
    spec = dataset(args.dataset)
    method_name = canonical_method(args.method)
    suffix = f"_{args.configuration}" if args.configuration else ""
    source = args.results or (ROOT / "runs" / "results" / f"{spec['name']}_{method_name}{suffix}.jsonl")
    all_rows = read_jsonl(source)
    configuration = args.configuration or method(method_name).get("default_configuration")
    selected = [row for row in all_rows if row["dataset"] == spec["name"] and row["method"] == method_name and row["scene"] != "AVERAGE"
                and (not configuration or row["configuration"] == configuration)]
    if not selected:
        raise SystemExit(f"no results found in {source}")
    rows = selected + [average_row(selected)]
    text = markdown(rows)
    print(text)
    destination = args.output or (ROOT / "runs" / "tables" / f"{spec['name']}_{method_name}{suffix}.csv")
    write_csv(destination, rows)
    destination.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    invocation_record("table", {"dataset": spec["name"], "method": method_name, "source": str(source), "output": str(destination)})
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    spec = dataset(args.dataset)
    if spec["name"] not in read_json("configs/ablations.json")["scope"]:
        raise SystemExit(f"{spec['name']} is outside the TABLE VI ablation scope")
    for action in ("train", "evaluate"):
        run_method(args, action)
    if not args.dry_run:
        args.results = None; args.output = None
        cmd_table(args)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Evaluate supplied/prepared models, then emit scene rows and dataset mean."""
    run_method(args, "evaluate")
    if args.dry_run:
        return 0
    args.results = None; args.output = None
    return cmd_table(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="REACT HPCA Artifact Evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--strict", action="store_true")
    doctor.add_argument("--vanilla-root", type=Path)
    doctor.set_defaults(function=cmd_doctor)
    prepare = sub.add_parser("dataset")
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--data-root", type=Path)
    prepare.add_argument("--verify-only", action="store_true")
    prepare.add_argument("--dry-run", action="store_true")
    prepare.set_defaults(function=cmd_dataset)
    train = sub.add_parser("train")
    add_common(train)
    train.add_argument("--configuration")
    train.set_defaults(function=lambda args: run_method(args, "train"))
    evaluate = sub.add_parser("evaluate")
    add_common(evaluate)
    evaluate.add_argument("--repeats", type=int, default=3)
    evaluate.add_argument("--configuration")
    evaluate.set_defaults(function=lambda args: run_method(args, "evaluate"))
    run_table = sub.add_parser("run", help="evaluate a dataset/method and write its complete table row")
    add_common(run_table)
    run_table.add_argument("--repeats", type=int, default=3)
    run_table.add_argument("--configuration")
    run_table.set_defaults(function=cmd_run)
    ablation = sub.add_parser("ablation")
    add_common(ablation, include_method=False)
    ablation.add_argument("--configuration", required=True, choices=("video_only", "texture_bc1", "react"))
    ablation.add_argument("--repeats", type=int, default=3)
    ablation.set_defaults(method="ours", function=cmd_ablation)
    table = sub.add_parser("table")
    table.add_argument("--dataset", required=True)
    table.add_argument("--method", required=True)
    table.add_argument("--configuration")
    table.add_argument("--results", type=Path)
    table.add_argument("--output", type=Path)
    table.set_defaults(function=cmd_table)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        raise SystemExit(args.function(args))
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
