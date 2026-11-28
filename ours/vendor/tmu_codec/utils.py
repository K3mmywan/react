from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Iterable


def run(cmd: Iterable[str | Path], *, cwd: Path, env: dict[str, str], log_path: Path) -> None:
    cmd_s = [str(item) for item in cmd]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", errors="replace") as log:
        log.write("$ " + " ".join(cmd_s) + "\n")
        log.flush()
        subprocess.run(cmd_s, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def link_or_copy(src: Path, dst: Path, *, overwrite: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not overwrite:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_tree_files(src_root: Path, dst_root: Path, *, overwrite: bool = False) -> None:
    if not src_root.exists():
        return
    for src in src_root.rglob("*"):
        if src.is_file():
            link_or_copy(src, dst_root / src.relative_to(src_root), overwrite=overwrite)


def file_size_sum(root: Path, predicate: Callable[[Path], bool]) -> int:
    if not root.exists():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file() and predicate(path))


def byte_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0
