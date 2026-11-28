#!/usr/bin/env python3
"""Prepare and reconstruct a BC1+video hybrid 3DGS runtime bundle.

The bundle keeps xyz as FP32, stores SH1..15 in external BC1 DDS files, and
stores SH0/opacity/scaling/rotation as high-quality YUV444 video streams.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData


UINT8_MAX = 255
UINT16_MAX = 65535
PAD_ZERO_CHANNEL = "__pad_zero"
LEGACY_STREAMS = (
    ("sh_coeff_00", "sh", ("sh0_0", "sh0_1", "sh0_2"), 0),
    ("opacity", "opacity", ("opacity", "opacity", "opacity"), None),
    ("scale_xyz", "scale", ("scaling_0", "scaling_1", "scaling_2"), None),
    ("rotation_xyz", "rotation", ("rotation_0", "rotation_1", "rotation_2"), None),
    ("rotation_w", "rotation", ("rotation_3", "rotation_3", "rotation_3"), None),
)
COMPACT3_STREAMS = (
    ("sh_coeff_00", "sh", ("sh0_0", "sh0_1", "sh0_2"), 0),
    ("scale_xyz", "scale", ("scaling_0", "scaling_1", "scaling_2"), None),
    ("rotation_xyz", "rotation", ("rotation_0", "rotation_1", "rotation_2"), None),
    ("packed_attr", "packed_attr", ("rotation_3", "opacity", PAD_ZERO_CHANNEL), None),
)


@dataclass(frozen=True)
class Layout:
    frame_count: int
    frame_width: int
    frame_height: int
    gaussians_per_frame: int


def _select_streams(attr_pack_mode: str, include_sh_rest: bool = False) -> tuple[tuple[str, str, tuple[str, str, str], int | None], ...]:
    if attr_pack_mode == "legacy":
        streams = LEGACY_STREAMS
    if attr_pack_mode == "compact3":
        streams = COMPACT3_STREAMS
    else:
        raise ValueError(f"unsupported attr_pack_mode={attr_pack_mode!r}")
    if include_sh_rest:
        streams = streams + tuple(
            (f"sh_coeff_{coeff:02d}", "sh", tuple(f"sh{coeff}_{channel}" for channel in range(3)), coeff)
            for coeff in range(1, 16)
        )
    return streams


def _metadata_streams(metadata: dict) -> tuple[tuple[str, str, tuple[str, str, str], int | None], ...]:
    stream_groups = metadata.get("stream_groups")
    if isinstance(stream_groups, list) and stream_groups:
        parsed = []
        for item in stream_groups:
            parsed.append(
                (
                    str(item["video_name"]),
                    str(item["stream_type"]),
                    tuple(str(x) for x in item["channels"]),
                    None if item.get("coeff_index") is None else int(item["coeff_index"]),
                )
            )
        return tuple(parsed)
    return LEGACY_STREAMS


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _build_layout(count: int, frame_count: int, frame_width: int | None) -> Layout:
    gaussians_per_frame = math.ceil(count / frame_count)
    if frame_width is None:
        frame_width = _align_up(math.ceil(math.sqrt(gaussians_per_frame)), 16)
    else:
        frame_width = _align_up(frame_width, 2)
    frame_height = _align_up(math.ceil(gaussians_per_frame / frame_width), 2)
    if frame_width * frame_height < gaussians_per_frame:
        raise ValueError("internal layout error: frame is too small")
    return Layout(frame_count, frame_width, frame_height, gaussians_per_frame)


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _load_sorted_fields(ply_path: Path, order_path: Path, include_sh_rest: bool = False) -> dict[str, np.ndarray]:
    """Load only runtime attributes, without materialising the 45 SH-rest fields.

    BC1 hybrid bundles sample SH1..15 directly from DDS, so decoding all 45
    source columns here was needless and exceeded host memory for full 3DGS
    scenes.  A binary PLY memmap keeps the existing packing semantics while
    reading just the eleven video/geometry columns required at runtime.
    """
    with ply_path.open("rb") as handle:
        header = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"missing end_header in {ply_path}")
            decoded = line.decode("ascii").strip()
            header.append(decoded)
            if decoded == "end_header":
                data_offset = handle.tell()
                break
    if not header or header[0] != "ply" or "format binary_little_endian 1.0" not in header:
        # Preserve compatibility with unusual source PLYs; this slower path is
        # only used when the binary layout cannot be mapped safely.
        vertex = PlyData.read(ply_path).elements[0]
    else:
        count = next(int(line.split()[2]) for line in header if line.startswith("element vertex "))
        type_map = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
        fields = []
        in_vertex = False
        for line in header:
            if line.startswith("element "):
                in_vertex = line.startswith("element vertex ")
            elif in_vertex and line.startswith("property "):
                _, scalar_type, name = line.split()
                if scalar_type not in type_map:
                    raise ValueError(f"unsupported PLY scalar type {scalar_type}")
                fields.append((name, type_map[scalar_type]))
        vertex = np.memmap(ply_path, mode="r", offset=data_offset, shape=(count,), dtype=np.dtype(fields))
    order = np.load(order_path).astype(np.int64, copy=False)
    names = vertex.dtype.names if hasattr(vertex, "dtype") else tuple(p.name for p in vertex.properties)
    if order.shape != (len(vertex),):
        raise ValueError(f"order length {order.shape[0]} does not match PLY vertex count {len(vertex)}")
    def column(name: str) -> np.ndarray:
        return np.asarray(vertex[name][order], dtype=np.float32)
    fields = {
        "xyz": np.stack([column(name) for name in ("x", "y", "z")], axis=1),
        "opacity": column("opacity")[:, None],
        "scaling": np.stack([column(f"scale_{i}") for i in range(3)], axis=1),
        "rotation": np.stack([column(f"rot_{i}") for i in range(4)], axis=1),
        "sh0": np.stack([column(f"f_dc_{i}") for i in range(3)], axis=1),
    }
    if include_sh_rest:
        rest_names = sorted((name for name in names if name.startswith("f_rest_")), key=lambda name: int(name.rsplit("_", 1)[1]))
        if len(rest_names) != 45:
            raise ValueError(f"expected 45 f_rest fields, got {len(rest_names)}")
        fields["sh_rest"] = np.stack([column(name) for name in rest_names], axis=1).reshape(-1, 3, 15).transpose(0, 2, 1)
    return fields


def _flatten_fields(fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    flat = {
        "sh0_0": fields["sh0"][:, 0],
        "sh0_1": fields["sh0"][:, 1],
        "sh0_2": fields["sh0"][:, 2],
        "opacity": fields["opacity"][:, 0],
        "scaling_0": fields["scaling"][:, 0],
        "scaling_1": fields["scaling"][:, 1],
        "scaling_2": fields["scaling"][:, 2],
        "rotation_0": fields["rotation"][:, 0],
        "rotation_1": fields["rotation"][:, 1],
        "rotation_2": fields["rotation"][:, 2],
        "rotation_3": fields["rotation"][:, 3],
    }
    if "sh_rest" in fields:
        for coeff in range(1, 16):
            for channel in range(3):
                flat[f"sh{coeff}_{channel}"] = fields["sh_rest"][:, coeff - 1, channel]
    return flat


def _rgb_to_yuv(values: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = values
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14714119 * r - 0.28886916 * g + 0.43601035 * b
    v = 0.61497538 * r - 0.51496512 * g - 0.10001026 * b
    return y.astype(np.float32), u.astype(np.float32), v.astype(np.float32)


def _yuv_to_rgb(values: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, u, v = values
    r = y + 1.13988303 * v
    g = y - 0.394642334 * u - 0.58062185 * v
    b = y + 2.03206185 * u
    return r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-values.astype(np.float64)))).astype(np.float32)


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def _quantize(values: np.ndarray, min_value: float, max_value: float, quant_bits: int) -> np.ndarray:
    if max_value <= min_value:
        return np.zeros(values.shape, dtype=np.uint16 if quant_bits == 16 else np.uint8)
    qmax = UINT16_MAX if quant_bits == 16 else UINT8_MAX
    normalized = (values.astype(np.float64) - min_value) / (max_value - min_value)
    quantized = np.rint(np.clip(normalized, 0.0, 1.0) * qmax)
    return quantized.astype(np.uint16 if quant_bits == 16 else np.uint8)


def _dequantize(values: np.ndarray, min_value: float, max_value: float, quant_bits: int) -> np.ndarray:
    if max_value <= min_value:
        return np.full(values.shape, min_value, dtype=np.float32)
    qmax = UINT16_MAX if quant_bits == 16 else UINT8_MAX
    normalized = values.astype(np.float32) / float(qmax)
    return (min_value + normalized * (max_value - min_value)).astype(np.float32)


def _place_linear_channel(values: np.ndarray, layout: Layout) -> np.ndarray:
    frames = np.zeros((layout.frame_count, layout.frame_height, layout.frame_width), dtype=np.uint8)
    count = values.shape[0]
    for frame_idx in range(layout.frame_count):
        start = frame_idx * layout.gaussians_per_frame
        end = min(start + layout.gaussians_per_frame, count)
        if start >= end:
            continue
        flat = frames[frame_idx].reshape(-1)
        flat[: end - start] = values[start:end]
    return frames


def _extract_linear_channel(frames: np.ndarray, count: int, layout: Layout) -> np.ndarray:
    out = np.empty((count,), dtype=np.uint8)
    for frame_idx in range(layout.frame_count):
        start = frame_idx * layout.gaussians_per_frame
        end = min(start + layout.gaussians_per_frame, count)
        if start >= end:
            continue
        flat = frames[frame_idx].reshape(-1)
        out[start:end] = flat[: end - start]
    return out


def _write_yuv444(path: Path, y: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
    with path.open("wb") as fp:
        for frame_idx in range(y.shape[0]):
            fp.write(y[frame_idx].tobytes())
            fp.write(u[frame_idx].tobytes())
            fp.write(v[frame_idx].tobytes())


def _read_yuv444(path: Path, layout: Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = path.read_bytes()
    target_frame_bytes = layout.frame_width * layout.frame_height
    expected = layout.frame_count * target_frame_bytes * 3
    source_width = layout.frame_width
    source_height = layout.frame_height
    if len(payload) != expected:
        if len(payload) % (layout.frame_count * 3) != 0:
            raise ValueError(f"{path} size mismatch: expected {expected}, got {len(payload)}")
        source_frame_bytes = len(payload) // (layout.frame_count * 3)
        best: tuple[int, int, int] | None = None
        for h in range(layout.frame_height, int(math.sqrt(source_frame_bytes)) + 2):
            if source_frame_bytes % h != 0:
                continue
            for w in (source_frame_bytes // h, h):
                hh = source_frame_bytes // w
                if w < layout.frame_width or hh < layout.frame_height:
                    continue
                score = (w - layout.frame_width) + (hh - layout.frame_height)
                if best is None or score < best[0]:
                    best = (score, w, hh)
        if best is None:
            raise ValueError(f"cannot infer padded YUV444 size for {path}: {len(payload)} bytes")
        source_width = best[1]
        source_height = best[2]
    arr = np.frombuffer(payload, dtype=np.uint8)
    arr = arr.reshape(layout.frame_count, 3, source_height, source_width)
    arr = arr[:, :, : layout.frame_height, : layout.frame_width]
    return arr[:, 0].copy(), arr[:, 1].copy(), arr[:, 2].copy()


def _make_stream_meta(
    *,
    index: int,
    video_name: str,
    stream_type: str,
    channel_names: tuple[str, str, str],
    quant_bits: int,
    quant_split: str,
    coeff_index: int | None,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    sh_color_transform: str = "rgb",
) -> dict:
    base_name = f"video_{index:02d}_{video_name}" if quant_bits == 8 else f"video_{index:02d}_{video_name}_{quant_split}"
    planes = {}
    for plane, property_name, min_value, max_value in zip(("y", "u", "v"), channel_names, mins, maxs):
        planes[plane] = {
            "property_name": property_name,
            "min_value": float(min_value),
            "max_value": float(max_value),
            "qmin": 0,
            "qmax": UINT16_MAX if quant_bits == 16 else UINT8_MAX,
        }
    meta = {
        "video_index": index,
        "video_name": video_name if quant_bits == 8 else f"{video_name}_{quant_split}",
        "stream_type": stream_type,
        "storage_mode": "codec_yuv444_uint8",
        "sequence_file": f"{base_name}.raw",
        "bitstream_file": f"{base_name}.hevc",
        "decoded_file": f"{base_name}.raw",
        "stored_channels": 3,
        "quant_bits": quant_bits,
        "quant_split": quant_split,
        "quant_group_key": video_name,
        "raw_file": f"{base_name}.raw",
        "raw_pixel_format": "yuv444p",
        "planes": planes,
        "sample_layout": [
            {
                "sample_index": 0,
                "offset_x": 0,
                "offset_y": 0,
                "property_triplet": {
                    "y": channel_names[0],
                    "u": channel_names[1],
                    "v": channel_names[2],
                },
                "planes": planes,
            }
        ],
    }
    if coeff_index is not None:
        meta["coeff_index"] = int(coeff_index)
        meta["coeff_indices"] = [int(coeff_index)]
        meta["coeff_name"] = f"c{coeff_index}"
        meta["sh_color_transform"] = sh_color_transform
    return meta


def _stream_channel_values(
    flat: dict[str, np.ndarray],
    *,
    video_name: str,
    channel_names: tuple[str, str, str],
    args: argparse.Namespace,
) -> tuple[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray], dict]:
    transform_meta: dict = {}
    if video_name == "sh_coeff_00" and args.sh0_color_transform == "yuv":
        rgb = tuple(flat[f"sh0_{i}"].astype(np.float32, copy=False) for i in range(3))
        transform_meta["sh0_color_transform"] = "rgb_to_yuv"
        return ("sh0_y", "sh0_u", "sh0_v"), _rgb_to_yuv(rgb), transform_meta

    ref = next(iter(flat.values()))
    values = []
    used_alpha_opacity = False
    for name in channel_names:
        if name == PAD_ZERO_CHANNEL:
            values.append(np.zeros_like(ref, dtype=np.float32))
        elif name == "opacity" and args.opacity_domain == "alpha":
            values.append(_sigmoid(flat["opacity"]))
            used_alpha_opacity = True
        else:
            values.append(flat[name].astype(np.float32, copy=False))
    if used_alpha_opacity:
        transform_meta["opacity_domain"] = "alpha_sigmoid"
    values = tuple(values)
    if video_name == "scale_xyz" and args.scale_clip_percentile:
        lo, hi = args.scale_clip_percentile
        clipped = []
        ranges = []
        for value in values:
            min_value = float(np.percentile(value, lo))
            max_value = float(np.percentile(value, hi))
            clipped.append(np.clip(value, min_value, max_value).astype(np.float32))
            ranges.append((min_value, max_value))
        transform_meta["scale_clip_percentile"] = [float(lo), float(hi)]
        transform_meta["scale_clip_ranges"] = ranges
        return channel_names, tuple(clipped), transform_meta

    return channel_names, values, transform_meta


def prepare(args: argparse.Namespace) -> None:
    streams = _select_streams(args.attr_pack_mode, args.include_sh_rest)
    fields = _load_sorted_fields(args.ply, args.order, args.include_sh_rest)
    count = fields["xyz"].shape[0]
    layout = _build_layout(count, args.frame_count, args.frame_width)
    out_model = args.out_model
    seq_dir = out_model / "video" / "sequences_method2"
    seq_dir.mkdir(parents=True, exist_ok=True)

    pc_dir = out_model / "point_cloud" / f"iteration_{args.iteration}"
    pc_dir.mkdir(parents=True, exist_ok=True)
    xyz_dtype = np.float16 if args.xyz_dtype == "float16" else np.float32
    xyz_filename = "xyz_fp16.npy" if args.xyz_dtype == "float16" else "xyz_fp32.npy"
    xyz_path = pc_dir / xyz_filename
    np.save(xyz_path, fields["xyz"].astype(xyz_dtype, copy=False))

    flat = _flatten_fields(fields)
    videos = []
    video_index = 0
    quantization = {}
    for video_name, stream_type, channel_names, coeff_index in streams:
        stored_channel_names, channel_values_tuple, transform_meta = _stream_channel_values(
            flat,
            video_name=video_name,
            channel_names=channel_names,
            args=args,
        )
        channel_values = list(channel_values_tuple)
        mins = tuple(float(values.min()) for values in channel_values)
        maxs = tuple(float(values.max()) for values in channel_values)
        quantization[video_name] = {
            "channels": list(stored_channel_names),
            "min": list(mins),
            "max": list(maxs),
            **transform_meta,
        }
        quantized = [
            _quantize(values, min_value, max_value, args.quant_bits)
            for values, min_value, max_value in zip(channel_values, mins, maxs)
        ]
        splits = ("single",) if args.quant_bits == 8 else ("hi", "lo")
        for split in splits:
            plane_values = []
            for q in quantized:
                if args.quant_bits == 16:
                    q8 = ((q >> 8) & UINT8_MAX).astype(np.uint8) if split == "hi" else (q & UINT8_MAX).astype(np.uint8)
                else:
                    q8 = q.astype(np.uint8, copy=False)
                plane_values.append(_place_linear_channel(q8, layout))
            stream_meta = _make_stream_meta(
                index=video_index,
                video_name=video_name,
                stream_type=stream_type,
                channel_names=stored_channel_names,
                quant_bits=args.quant_bits,
                quant_split=split,
                coeff_index=coeff_index,
                mins=mins,
                maxs=maxs,
                sh_color_transform="rgb_to_yuv" if video_name == "sh_coeff_00" and args.sh0_color_transform == "yuv" else "rgb",
            )
            _write_yuv444(seq_dir / stream_meta["sequence_file"], plane_values[0], plane_values[1], plane_values[2])
            videos.append(stream_meta)
            video_index += 1

    metadata = {
        "prepare_method": "video_attributes" if args.include_sh_rest else "bc1_video_hybrid",
        "description": "xyz plus all SH/attributes in video" if args.include_sh_rest else "xyz, SH0/opacity/scaling/rotation video streams, SH1..15 external BC1 DDS",
        "source_ply": str(args.ply),
        "order": str(args.order),
        "bc1_dir": str(args.bc1_dir),
        "iteration": int(args.iteration),
        "raw_pixel_format": "yuv444p",
        "bit_depth": 8,
        "quant_bits": int(args.quant_bits),
        "xyz_dtype": args.xyz_dtype,
        "xyz_file": xyz_filename,
        "attr_pack_mode": args.attr_pack_mode,
        "sh0_color_transform": args.sh0_color_transform,
        "opacity_domain": args.opacity_domain,
        "scale_clip_percentile": list(args.scale_clip_percentile) if args.scale_clip_percentile else None,
        "rotation_normalize": bool(args.rotation_normalize),
        "frame_count": layout.frame_count,
        "frame_width": layout.frame_width,
        "frame_height": layout.frame_height,
        "gaussian_count": int(count),
        "gaussians_per_frame": layout.gaussians_per_frame,
        "stream_count": len(videos),
        "include_sh_rest": bool(args.include_sh_rest),
        "stream_groups": [
            {
                "video_name": video_name,
                "stream_type": stream_type,
                "channels": list(channel_names),
                "coeff_index": coeff_index,
            }
            for video_name, stream_type, channel_names, coeff_index in streams
        ],
        "videos": videos,
        "quantization": quantization,
        "final_size_policy": "count xyz npy, BC1 DDS/normalization, video bitstreams, metadata/manifest; exclude raw sequences and decoded temp files",
    }
    metadata_path = seq_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if args.bc1_dir is not None:
        (out_model / "sh1_15_bc1").mkdir(parents=True, exist_ok=True)
        for src in args.bc1_dir.iterdir():
            if src.is_file() and (src.suffix == ".dds" or src.name in {"normalization.json", "metrics.json", "summary.txt"}):
                shutil.copy2(src, out_model / "sh1_15_bc1" / src.name)

    if args.source_model is not None:
        _copy_if_exists(args.source_model / "cfg_args", out_model / "cfg_args")
        _copy_if_exists(args.source_model / "cameras.json", out_model / "cameras.json")
        _copy_if_exists(args.source_model / "input.ply", out_model / "input.ply")

    manifest = {
        "metadata": str(metadata_path),
        "xyz": str(xyz_path),
        "xyz_dtype": args.xyz_dtype,
        "xyz_fp32": str(xyz_path) if args.xyz_dtype == "float32" else "",
        "xyz_fp16": str(xyz_path) if args.xyz_dtype == "float16" else "",
        "bc1_dir": str(out_model / "sh1_15_bc1") if args.bc1_dir is not None else "",
        "model_npz": str(pc_dir / "point_cloud_mixed.npz"),
    }
    (out_model / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote metadata: {metadata_path}")
    print(f"wrote xyz: {xyz_path}")
    print(f"gaussians: {count}")
    print(f"video layout: {layout.frame_count} x {layout.frame_width}x{layout.frame_height}")


def _collect_decoded_videos(metadata: dict, decoded_dir: Path) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    layout = Layout(
        int(metadata["frame_count"]),
        int(metadata["frame_width"]),
        int(metadata["frame_height"]),
        int(metadata["gaussians_per_frame"]),
    )
    grouped: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for video in metadata["videos"]:
        group_key = str(video["quant_group_key"])
        split = str(video.get("quant_split", "single"))
        raw_path = decoded_dir / str(video["decoded_file"])
        grouped.setdefault(group_key, {})[split] = _read_yuv444(raw_path, layout)
    return grouped


def _decode_group(
    *,
    group: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    count: int,
    layout: Layout,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    quant_bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    channels = []
    for plane_idx in range(3):
        if quant_bits == 16:
            hi = _extract_linear_channel(group["hi"][plane_idx], count, layout).astype(np.uint16)
            lo = _extract_linear_channel(group["lo"][plane_idx], count, layout).astype(np.uint16)
            q = (hi << 8) | lo
        else:
            q = _extract_linear_channel(group["single"][plane_idx], count, layout)
        channels.append(_dequantize(q, mins[plane_idx], maxs[plane_idx], quant_bits))
    return channels[0], channels[1], channels[2]


def reconstruct(args: argparse.Namespace) -> None:
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    count = int(metadata["gaussian_count"])
    layout = Layout(
        int(metadata["frame_count"]),
        int(metadata["frame_width"]),
        int(metadata["frame_height"]),
        int(metadata["gaussians_per_frame"]),
    )
    quant_bits = int(metadata["quant_bits"])
    xyz = np.load(args.xyz).astype(np.float32, copy=False)
    if xyz.shape != (count, 3):
        raise ValueError(f"xyz shape mismatch: expected {(count, 3)}, got {xyz.shape}")

    grouped = _collect_decoded_videos(metadata, args.decoded_dir)
    decoded = {}
    for video_name, _stream_type, channel_names, _coeff_index in _metadata_streams(metadata):
        qmeta = metadata["quantization"][video_name]
        decoded_channels = _decode_group(
            group=grouped[video_name],
            count=count,
            layout=layout,
            mins=tuple(float(x) for x in qmeta["min"]),
            maxs=tuple(float(x) for x in qmeta["max"]),
            quant_bits=quant_bits,
        )
        if video_name == "sh_coeff_00" and metadata.get("sh0_color_transform") == "yuv":
            decoded_channels = _yuv_to_rgb(decoded_channels)
            channel_names = ("sh0_0", "sh0_1", "sh0_2")
        for name, values in zip(channel_names, decoded_channels):
            if name == PAD_ZERO_CHANNEL:
                continue
            if name == "opacity" and metadata.get("opacity_domain") == "alpha":
                values = _logit(values)
            decoded.setdefault(name, []).append(values)

    def merged(name: str) -> np.ndarray:
        values = decoded[name]
        if len(values) == 1:
            return values[0].astype(np.float32)
        return np.mean(np.stack(values, axis=0).astype(np.float32), axis=0)

    opacity = merged("opacity")[:, None].astype(np.float32)
    scaling = np.stack([merged(f"scaling_{i}") for i in range(3)], axis=1).astype(np.float32)
    rotation = np.stack([merged(f"rotation_{i}") for i in range(4)], axis=1).astype(np.float32)
    if metadata.get("rotation_normalize", True):
        norm = np.linalg.norm(rotation, axis=1, keepdims=True)
        rotation = rotation / np.maximum(norm, 1e-8)
    sh0 = np.stack([merged(f"sh0_{i}") for i in range(3)], axis=1).astype(np.float32)
    sh_rest = None
    if metadata.get("include_sh_rest", False):
        sh_rest = np.stack([
            np.stack([merged(f"sh{coeff}_{channel}") for channel in range(3)], axis=1)
            for coeff in range(1, 16)
        ], axis=1).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"xyz": xyz, "opacity": opacity, "scaling": scaling, "rotation": rotation, "sh0": sh0}
    if sh_rest is not None:
        payload["sh_rest"] = sh_rest
    np.savez(args.out, **payload)

    if args.reference_npz:
        ref = np.load(args.reference_npz)
        report = {}
        pairs = {
            "opacity": opacity,
            "scaling": scaling,
            "rotation": rotation,
            "sh0": sh0,
        }
        for name, values in pairs.items():
            ref_values = ref[name].astype(np.float32)
            diff = values.astype(np.float32) - ref_values
            report[name] = {
                "mae": float(np.mean(np.abs(diff))),
                "rmse": float(np.sqrt(np.mean(diff * diff))),
                "max_abs": float(np.max(np.abs(diff))),
            }
        report_path = args.out.with_suffix(".attribute_errors.json")
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote attribute errors: {report_path}")

    print(f"wrote model npz: {args.out}")
    print(f"bytes: {args.out.stat().st_size}")


def reconstruct_arrays(metadata_path: Path, decoded_dir: Path, xyz_path: Path) -> dict[str, np.ndarray]:
    """In-process reconstruction for cold-start inference; never writes an NPZ."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    count = int(metadata["gaussian_count"])
    layout = Layout(int(metadata["frame_count"]), int(metadata["frame_width"]), int(metadata["frame_height"]), int(metadata["gaussians_per_frame"]))
    xyz = np.load(xyz_path).astype(np.float32, copy=False)
    grouped, decoded = _collect_decoded_videos(metadata, decoded_dir), {}
    for video_name, _stream_type, channel_names, _coeff_index in _metadata_streams(metadata):
        qmeta = metadata["quantization"][video_name]
        values = _decode_group(group=grouped[video_name], count=count, layout=layout,
                               mins=tuple(float(x) for x in qmeta["min"]), maxs=tuple(float(x) for x in qmeta["max"]),
                               quant_bits=int(metadata["quant_bits"]))
        if video_name == "sh_coeff_00" and metadata.get("sh0_color_transform") == "yuv":
            values, channel_names = _yuv_to_rgb(values), ("sh0_0", "sh0_1", "sh0_2")
        for name, value in zip(channel_names, values):
            if name != PAD_ZERO_CHANNEL:
                decoded[name] = _logit(value) if name == "opacity" and metadata.get("opacity_domain") == "alpha" else value
    def value(name): return decoded[name].astype(np.float32, copy=False)
    rotation = np.stack([value(f"rotation_{i}") for i in range(4)], axis=1)
    if metadata.get("rotation_normalize", True):
        rotation /= np.maximum(np.linalg.norm(rotation, axis=1, keepdims=True), 1e-8)
    output = {"xyz": xyz, "opacity": value("opacity")[:, None],
              "scaling": np.stack([value(f"scaling_{i}") for i in range(3)], axis=1),
              "rotation": rotation, "sh0": np.stack([value(f"sh0_{i}") for i in range(3)], axis=1)}
    if metadata.get("include_sh_rest", False):
        output["sh_rest"] = np.stack([
            np.stack([value(f"sh{coeff}_{channel}") for channel in range(3)], axis=1)
            for coeff in range(1, 16)
        ], axis=1)
    return output


def _raw_yuv_dimensions(path: Path, layout: Layout) -> tuple[int, int]:
    """Return decoded raw-frame dimensions, including encoder padding."""
    bytes_per_frame_plane = path.stat().st_size // (layout.frame_count * 3)
    if path.stat().st_size % (layout.frame_count * 3):
        raise ValueError(f"invalid YUV444 byte count: {path}")
    if bytes_per_frame_plane == layout.frame_width * layout.frame_height:
        return layout.frame_height, layout.frame_width
    for height in range(layout.frame_height, int(math.sqrt(bytes_per_frame_plane)) + 2):
        if bytes_per_frame_plane % height:
            continue
        width = bytes_per_frame_plane // height
        if width >= layout.frame_width and height >= layout.frame_height:
            return height, width
    raise ValueError(f"cannot infer decoded YUV444 dimensions: {path}")


def reconstruct_tensors_cuda(metadata_path: Path, decoded_dir: Path, xyz_path: Path):
    """Decode compact3 YUV444 attributes directly into final CUDA tensors.

    This optional cold-start path avoids CPU dequantization and the subsequent
    upload of full FP32 attribute arrays.  It intentionally supports the
    current CLM-TMU compact3, 8-bit YUV444 runtime format only; other bundles
    retain the established NumPy reconstruction path.
    """
    import torch

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata["quant_bits"]) != 8:
        raise ValueError("CUDA reconstruction currently requires 8-bit YUV444")
    count = int(metadata["gaussian_count"])
    layout = Layout(int(metadata["frame_count"]), int(metadata["frame_width"]),
                    int(metadata["frame_height"]), int(metadata["gaussians_per_frame"]))
    streams = _metadata_streams(metadata)
    video_by_group = {str(video["quant_group_key"]): decoded_dir / str(video["decoded_file"])
                      for video in metadata["videos"]}
    if len(video_by_group) != len(streams):
        raise ValueError("CUDA reconstruction requires one compact3 stream per group")

    xyz = np.load(xyz_path, mmap_mode="r")
    if xyz.shape != (count, 3):
        raise ValueError(f"xyz shape mismatch: {xyz.shape}")
    # Copy from the read-only NPY mapping before torch wrapping.
    xyz_out = torch.from_numpy(np.array(xyz, dtype=np.float32, copy=True)).cuda()
    opacity = torch.empty((count, 1), dtype=torch.float32, device="cuda")
    scaling = torch.empty((count, 3), dtype=torch.float32, device="cuda")
    rotation = torch.empty((count, 4), dtype=torch.float32, device="cuda")
    sh0 = torch.empty((count, 3), dtype=torch.float32, device="cuda")

    for video_name, _stream_type, channel_names, _coeff_index in streams:
        raw_path = video_by_group[video_name]
        source_height, source_width = _raw_yuv_dimensions(raw_path, layout)
        raw = np.fromfile(raw_path, dtype=np.uint8).reshape(
            layout.frame_count, 3, source_height, source_width
        )
        raw_cuda = torch.from_numpy(raw).cuda(non_blocking=False)
        planes = []
        for plane_index, (min_value, max_value) in enumerate(zip(
            metadata["quantization"][video_name]["min"], metadata["quantization"][video_name]["max"]
        )):
            samples = raw_cuda[:, plane_index, :layout.frame_height, :layout.frame_width]
            samples = samples.reshape(layout.frame_count, -1)[:, :layout.gaussians_per_frame]
            samples = samples.reshape(-1)[:count].to(torch.float32)
            planes.append(samples.mul_((float(max_value) - float(min_value)) / UINT8_MAX).add_(float(min_value)))
        del raw_cuda
        if video_name == "sh_coeff_00" and metadata.get("sh0_color_transform") == "yuv":
            y, u, v = planes
            planes = [y + 1.13988303 * v, y - 0.394642334 * u - 0.58062185 * v, y + 2.03206185 * u]
            channel_names = ("sh0_0", "sh0_1", "sh0_2")
        for name, values in zip(channel_names, planes):
            if name == PAD_ZERO_CHANNEL:
                continue
            if name == "opacity":
                if metadata.get("opacity_domain") == "alpha":
                    values = torch.logit(values.clamp(1e-6, 1.0 - 1e-6))
                opacity[:, 0] = values
            elif name.startswith("scaling_"):
                scaling[:, int(name.rsplit("_", 1)[1])] = values
            elif name.startswith("rotation_"):
                rotation[:, int(name.rsplit("_", 1)[1])] = values
            elif name.startswith("sh0_"):
                sh0[:, int(name.rsplit("_", 1)[1])] = values
    if metadata.get("rotation_normalize", True):
        rotation = torch.nn.functional.normalize(rotation, dim=1)
    return {"xyz": xyz_out, "opacity": opacity, "scaling": scaling,
            "rotation": rotation, "sh0": sh0}


def _sum_files(root: Path, predicate) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and predicate(path):
            total += path.stat().st_size
    return total


def report(args: argparse.Namespace) -> None:
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    model_root = args.model
    xyz_file = str(metadata.get("xyz_file", "xyz_fp32.npy"))
    xyz_path = model_root / "point_cloud" / f"iteration_{metadata['iteration']}" / xyz_file
    bc1_dir = model_root / "sh1_15_bc1"
    bitstream_dir = model_root / "video" / "bitstreams"
    breakdown = {
        "xyz": xyz_path.stat().st_size if xyz_path.exists() else 0,
        "sh1_15_bc1": _sum_files(bc1_dir, lambda p: p.suffix == ".dds" or p.name == "normalization.json"),
        "video_bitstreams": _sum_files(bitstream_dir, lambda p: p.suffix in {".hevc", ".h264"}),
        "metadata_manifest": sum(
            p.stat().st_size
            for p in (args.metadata, model_root / "manifest.json")
            if p.exists()
        ),
    }
    total = sum(breakdown.values())
    result = {
        "breakdown_bytes": breakdown,
        "breakdown_mb": {k: v / (1024 * 1024) for k, v in breakdown.items()},
        "total_bytes": total,
        "total_mb": total / (1024 * 1024),
        "compression_ratio_vs_original_ply": args.original_bytes / total if total else None,
        "original_ply_bytes": args.original_bytes,
        "original_ply_mb": args.original_bytes / (1024 * 1024),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="BC1 DDS + video-attribute hybrid 3DGS bundle utility")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--ply", required=True, type=Path)
    p.add_argument("--order", required=True, type=Path)
    p.add_argument("--bc1-dir", type=Path, default=None)
    p.add_argument("--out-model", required=True, type=Path)
    p.add_argument("--source-model", type=Path, default=None)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--frame-count", type=int, default=16)
    p.add_argument("--frame-width", type=int, default=None)
    p.add_argument("--quant-bits", type=int, choices=(8, 16), default=8)
    p.add_argument("--xyz-dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--attr-pack-mode", choices=("legacy", "compact3"), default="legacy")
    p.add_argument("--sh0-color-transform", choices=("rgb", "yuv"), default="rgb")
    p.add_argument("--opacity-domain", choices=("logit", "alpha"), default="logit")
    p.add_argument("--scale-clip-percentile", type=float, nargs=2, default=None)
    p.add_argument("--rotation-normalize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-sh-rest", action="store_true", help="Store SH1..15 in video streams instead of external DDS.")
    p.set_defaults(func=prepare)

    r = sub.add_parser("reconstruct")
    r.add_argument("--metadata", required=True, type=Path)
    r.add_argument("--decoded-dir", required=True, type=Path)
    r.add_argument("--xyz", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--reference-npz", type=Path, default=None)
    r.set_defaults(func=reconstruct)

    q = sub.add_parser("report")
    q.add_argument("--model", required=True, type=Path)
    q.add_argument("--metadata", required=True, type=Path)
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--original-bytes", type=int, default=601_030_000)
    q.set_defaults(func=report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
