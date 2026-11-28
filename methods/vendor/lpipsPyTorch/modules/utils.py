import os
from collections import OrderedDict
from pathlib import Path

import torch


def normalize_activation(value, eps=1e-10):
    norm = torch.sqrt(torch.sum(value ** 2, dim=1, keepdim=True))
    return value / (norm + eps)


def get_state_dict(net_type: str = "alex", version: str = "0.1"):
    root = Path(os.environ.get(
        "ARTIFACT_METRIC_WEIGHTS",
        Path(__file__).resolve().parents[4] / "assets/metric_weights",
    ))
    path = root / f"{net_type}_lpips_v{version}.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing pinned LPIPS weight {path}; run python environment/fetch_metric_weights.py"
        )
    old = torch.load(path, map_location=None if torch.cuda.is_available() else "cpu")
    result = OrderedDict()
    for key, value in old.items():
        result[key.replace("lin", "").replace("model.", "")] = value
    return result
