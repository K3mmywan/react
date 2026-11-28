from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import ROOT


def display(command: list[str]) -> str:
    return shlex.join(command)


def invocation_record(action: str, payload: dict[str, Any], command: list[str] | None = None) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    directory = ROOT / "runs" / "invocations"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stamp}_{os.getpid()}_{action}.json"
    record = {"schema": "react.hpca.invocation.v1", "timestamp": stamp, "action": action, **payload}
    if command:
        record["command"] = command
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def execute(command: list[str], *, cwd: Path, dry_run: bool, env: dict[str, str] | None = None) -> int:
    print(display(command), flush=True)
    if dry_run:
        return 0
    completed = subprocess.run(command, cwd=cwd, env=env, check=False)
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)
    return completed.returncode
