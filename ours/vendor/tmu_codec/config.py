from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


MI_B = 1024 * 1024

SCENES = [
    "bicycle",
    "bonsai",
    "counter",
    "drjohnson",
    "flowers",
    "garden",
    "kitchen",
    "playroom",
    "room",
    "stump",
    "train",
    "treehill",
    "truck",
]

STREAM_QP_ALIASES = {
    "sh_coeff_00": "sh0",
    "scale_xyz": "scale",
    "rotation_xyz": "rotation",
    "packed_attr": "packed",
    "opacity": "packed",
    "rotation_w": "rotation",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CodecConfig:
    """Stable method parameters for the TMU codec layer."""

    sh_codec: str = "bc1"
    sort_key: str = "xyz"
    random_seed: int | None = None
    xyz_dtype: str = "float16"
    attr_pack_mode: str = "compact3"
    sh0_color_transform: str = "rgb"
    opacity_domain: str = "logit"
    quant_bits: int = 8
    frame_count: int = 16
    frame_width: int | None = None
    iteration: int = 30000
    sh_quality: str = "normal"
    sh_device: str = "cuda"
    codec: str = "HEVC-YUV444"
    scale_clip_percentile: tuple[float, float] | None = None
    rotation_normalize: bool = True

    def validate(self) -> None:
        if self.sh_codec not in {"bc1", "bc6h", "bc7"}:
            raise ValueError(f"unsupported sh_codec={self.sh_codec!r}")
        if self.sort_key not in {"none", "xyz", "sh0_rgb", "random"}:
            raise ValueError(f"unsupported sort_key={self.sort_key!r}")
        if self.sort_key == "random" and self.random_seed is None:
            raise ValueError("random_seed is required when sort_key='random'")
        if self.xyz_dtype not in {"float16", "float32"}:
            raise ValueError(f"unsupported xyz_dtype={self.xyz_dtype!r}")
        if self.attr_pack_mode not in {"legacy", "compact3"}:
            raise ValueError(f"unsupported attr_pack_mode={self.attr_pack_mode!r}")
        if self.sh0_color_transform not in {"rgb", "yuv"}:
            raise ValueError(f"unsupported sh0_color_transform={self.sh0_color_transform!r}")
        if self.opacity_domain not in {"logit", "alpha"}:
            raise ValueError(f"unsupported opacity_domain={self.opacity_domain!r}")
        if self.quant_bits not in {8, 16}:
            raise ValueError(f"unsupported quant_bits={self.quant_bits!r}")

    @property
    def xyz_filename(self) -> str:
        return "xyz_fp16.npy" if self.xyz_dtype == "float16" else "xyz_fp32.npy"

    @property
    def sh_storage(self) -> str:
        return {
            "bc1": "bc1_mixed",
            "bc6h": "bc6h_mixed",
            "bc7": "bc7_mixed",
        }[self.sh_codec]

    @property
    def encode_script(self) -> str:
        return {
            "bc1": "tmu_sh/encode_sh_bc1.py",
            "bc6h": "tmu_sh/encode_sh_bc6h.py",
            "bc7": "tmu_sh/encode_sh_bc7.py",
        }[self.sh_codec]

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.scale_clip_percentile is not None:
            payload["scale_clip_percentile"] = list(self.scale_clip_percentile)
        return payload


@dataclass(frozen=True)
class VideoConfig:
    """Adjustable HEVC parameters for attribute video streams."""

    mode: str = "lossless"
    qp_sh0: int = 0
    qp_scale: int = 0
    qp_rotation: int = 0
    qp_packed: int = 0
    preset: str = "p3"
    fps: int = 30
    gop: int = 250
    bf: int = 2
    gpu: int = 0

    def validate(self) -> None:
        if self.mode not in {"lossless", "constqp"}:
            raise ValueError(f"unsupported video mode={self.mode!r}")
        for name, value in self.qp_values().items():
            if value < 0 or value > 51:
                raise ValueError(f"{name} must be in [0, 51], got {value}")

    @property
    def tuninginfo(self) -> str:
        return "lossless" if self.mode == "lossless" else "hq"

    def qp_values(self) -> dict[str, int]:
        return {
            "sh0": int(self.qp_sh0),
            "scale": int(self.qp_scale),
            "rotation": int(self.qp_rotation),
            "packed": int(self.qp_packed),
        }

    def qp_for_stream(self, video_name: str) -> int:
        key = STREAM_QP_ALIASES.get(video_name)
        if key is None:
            raise ValueError(f"unknown video stream: {video_name}")
        return self.qp_values()[key]

    def to_dict(self) -> dict:
        return asdict(self) | {"tuninginfo": self.tuninginfo}


@dataclass(frozen=True)
class ToolPaths:
    """External tool locations used by the Python pipeline."""

    repo_root: Path = field(default_factory=repo_root)
    gs_root: Path | None = None
    python_bin: Path = field(default_factory=lambda: Path(os.environ.get("REACT_PYTHON", "python")))
    encoder_bin: Path = field(default_factory=lambda: Path(os.environ.get("REACT_APPENC", "AppEncCuda")))
    decoder_bin: Path = field(default_factory=lambda: Path(os.environ.get("REACT_APPDEC", "AppDec")))
    multi_decoder_bin: Path = field(default_factory=lambda: Path(os.environ.get("REACT_APPDEC_MULTIFILE", "AppDecMultiFiles")))
    ffmpeg_bin: Path = field(default_factory=lambda: Path(os.environ.get("REACT_FFMPEG", "ffmpeg")))

    def resolved_gs_root(self) -> Path:
        return self.gs_root if self.gs_root is not None else self.repo_root / "gaussian-splatting"

    def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ if base is None else base)
        ffmpeg_lib = os.environ.get("REACT_FFMPEG_LIB", "")
        current_ld = env.get("LD_LIBRARY_PATH")
        if ffmpeg_lib:
            env["LD_LIBRARY_PATH"] = ffmpeg_lib if not current_ld else f"{ffmpeg_lib}:{current_ld}"

        gs_root = self.resolved_gs_root()
        raster_path = gs_root / "submodules" / "diff-gaussian-rasterization"
        current_py = env.get("PYTHONPATH")
        extra_paths = [str(gs_root), str(raster_path)]
        env["PYTHONPATH"] = ":".join(extra_paths) if not current_py else ":".join(extra_paths + [current_py])
        return env
