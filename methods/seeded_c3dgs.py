#!/usr/bin/env python3
"""Set deterministic seeds, then execute the repository-pinned C3DGS compressor."""
from __future__ import annotations

import os
import random
import runpy
from pathlib import Path

import numpy as np
import torch

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
repo = Path(os.environ["ARTIFACT_C3DGS_REPO"])
runpy.run_path(str(repo / "compress.py"), run_name="__main__")
