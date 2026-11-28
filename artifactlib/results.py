from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


METRICS = ("psnr", "ssim", "lpips", "storage_mb", "memory_gb", "csl_s", "fps")
FIELDS = ("dataset", "scene", "method", "configuration", "status", *METRICS, "notes")


def validate(row: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in ("dataset", "scene", "method", "status") if key not in row]
    if missing:
        raise ValueError(f"result row is missing {missing}")
    normalized = {key: row.get(key, "") for key in FIELDS}
    if row["status"] == "ok":
        absent = [key for key in METRICS if row.get(key) is None]
        if absent:
            raise ValueError(f"successful result is missing {absent}")
        for key in METRICS:
            value = float(row[key])
            if not math.isfinite(value):
                raise ValueError(f"{key} is not finite")
            normalized[key] = value
    return normalized


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(validate(row), sort_keys=True) + "\n")


def upsert_jsonl(path: Path, row: dict[str, Any]) -> None:
    normalized = validate(row)
    existing = read_jsonl(path)
    key = (normalized["dataset"], normalized["scene"], normalized["method"], normalized["configuration"])
    existing = [item for item in existing if (item["dataset"], item["scene"], item["method"], item["configuration"]) != key]
    existing.append(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in existing), encoding="utf-8")


def average_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in rows if row["status"] == "ok"]
    if not ok:
        first = rows[0]
        return validate({
            "dataset": first["dataset"], "scene": "AVERAGE", "method": first["method"],
            "configuration": first.get("configuration", ""), "status": "unavailable",
            "notes": "no successful scene rows",
        })
    first = ok[0]
    result: dict[str, Any] = {
        "dataset": first["dataset"], "scene": "AVERAGE", "method": first["method"],
        "configuration": first.get("configuration", ""), "status": "ok",
        "notes": f"arithmetic mean of {len(ok)} scene rows",
    }
    for metric in METRICS:
        result[metric] = mean(float(row[metric]) for row in ok)
    return validate(result)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: list[dict[str, Any]]) -> str:
    headers = ("Scene", "Method", "PSNR", "SSIM", "LPIPS", "Storage (MB)", "Memory (GB)", "CSL (s)", "FPS", "Status")
    output = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        def number(key: str, digits: int) -> str:
            value = row.get(key)
            return "—" if value in (None, "") else f"{float(value):.{digits}f}"
        output.append("| " + " | ".join((
            str(row["scene"]), str(row["method"]), number("psnr", 4), number("ssim", 4),
            number("lpips", 4), number("storage_mb", 2), number("memory_gb", 3),
            number("csl_s", 4), number("fps", 2), str(row["status"]),
        )) + " |")
    return "\n".join(output)
