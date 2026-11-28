from __future__ import annotations

import sys
from pathlib import Path

from .config import ROOT


def method_command(
    action: str,
    *,
    dataset: str,
    method: str,
    scene: str,
    data_root: Path,
    vanilla_root: Path,
    output_root: Path,
    repeats: int = 3,
    configuration: str | None = None,
) -> list[str]:
    script = ROOT / "methods" / f"{action}.py"
    command = [
        sys.executable, str(script), "--dataset", dataset, "--method", method,
        "--scene", scene, "--data-root", str(data_root), "--vanilla-root", str(vanilla_root),
        "--output-root", str(output_root),
    ]
    if action == "evaluate":
        command += ["--repeats", str(repeats)]
    if configuration:
        command += ["--configuration", configuration]
    return command
