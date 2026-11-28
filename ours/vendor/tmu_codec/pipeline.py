from __future__ import annotations

import runpy
import time
import subprocess
import sys
from pathlib import Path

from .config import CodecConfig, MI_B, ToolPaths, VideoConfig
from .utils import byte_size, copy_tree_files, file_size_sum, link_or_copy, read_json, run, write_json


def point_cloud_dir(model: Path, iteration: int) -> Path:
    return model / "point_cloud" / f"iteration_{iteration}"


def sequence_dir(model: Path) -> Path:
    return model / "video" / "sequences_method2"


def bitstream_dir(model: Path) -> Path:
    return model / "video" / "bitstreams"


def decoded_dir(model: Path) -> Path:
    return model / "video" / "decoded_sequences"


def sequence_metadata_path(model: Path) -> Path:
    return sequence_dir(model) / "metadata.json"


def root_metadata_path(model: Path) -> Path:
    return model / "metadata.json"


def legacy_texture_dir(model: Path) -> Path:
    # The renderer currently expects this historical name for both BC1 and BC7.
    return model / "sh1_15_bc1"


def standard_texture_dir(model: Path) -> Path:
    return model / "textures" / "sh1_15"


def _codec_from_metadata(
    metadata: dict,
    config: CodecConfig | None,
    previous_root: dict | None = None,
    previous_manifest: dict | None = None,
) -> str:
    if config is not None:
        return config.sh_codec
    manifest_textures = {}
    if previous_manifest is not None:
        manifest_textures = previous_manifest.get("textures", {})
    return str(
        metadata.get(
            "sh_codec",
            (previous_root or {}).get(
                "sh_codec",
                manifest_textures.get("sh_codec", metadata.get("tmu_codec", {}).get("sh_codec", "bc1")),
            ),
        )
    )


def _xyz_dtype_from_metadata(metadata: dict, config: CodecConfig | None, previous_manifest: dict | None = None) -> str:
    if config is not None:
        return config.xyz_dtype
    if previous_manifest is not None:
        point_cloud = previous_manifest.get("point_cloud", {})
        if "xyz_dtype" in point_cloud:
            return str(point_cloud["xyz_dtype"])
    return str(metadata.get("xyz_dtype", "float16"))


def _xyz_filename(metadata: dict, config: CodecConfig | None) -> str:
    if config is not None:
        return config.xyz_filename
    return str(metadata.get("xyz_file", "xyz_fp16.npy"))


def sync_standard_layout(
    model: Path,
    *,
    config: CodecConfig | None = None,
    video_config: VideoConfig | None = None,
) -> dict:
    """Create the standard bundle manifest while preserving renderer compatibility."""

    metadata_path = sequence_metadata_path(model)
    metadata = read_json(metadata_path)
    previous_root = read_json(root_metadata_path(model)) if root_metadata_path(model).exists() else {}
    previous_manifest = read_json(model / "manifest.json") if (model / "manifest.json").exists() else {}
    iteration = int(metadata.get("iteration", config.iteration if config else 30000))
    sh_codec = _codec_from_metadata(metadata, config, previous_root, previous_manifest)
    xyz_dtype = _xyz_dtype_from_metadata(metadata, config, previous_manifest)
    xyz_file = _xyz_filename(metadata, config)
    xyz_path = point_cloud_dir(model, iteration) / xyz_file

    copy_tree_files(legacy_texture_dir(model), standard_texture_dir(model), overwrite=True)

    root_metadata = dict(metadata)
    root_metadata["schema"] = "tmu_codec.metadata.v1"
    root_metadata["sh_codec"] = sh_codec
    root_metadata["codec"] = metadata.get("codec", "HEVC-YUV444")
    root_metadata["standard_bundle"] = {
        "xyz": str(xyz_path.relative_to(model)),
        "textures_sh1_15": str(standard_texture_dir(model).relative_to(model)),
        "legacy_renderer_texture_dir": str(legacy_texture_dir(model).relative_to(model)),
        "bitstreams": str(bitstream_dir(model).relative_to(model)),
        "decoded_sequences": str(decoded_dir(model).relative_to(model)),
        "runtime_npz": str((point_cloud_dir(model, iteration) / "point_cloud_mixed.npz").relative_to(model)),
    }
    if config is not None:
        root_metadata["tmu_codec_config"] = config.to_dict()
    if video_config is not None:
        root_metadata["video_config"] = video_config.to_dict()
    write_json(root_metadata_path(model), root_metadata)

    manifest = {
        "schema": "tmu_codec.bundle.v1",
        "bundle_root": str(model),
        "metadata": "metadata.json",
        "legacy_metadata": str(metadata_path.relative_to(model)),
        "iteration": iteration,
        "point_cloud": {
            "xyz": str(xyz_path.relative_to(model)),
            "xyz_dtype": xyz_dtype,
            "runtime_npz": str((point_cloud_dir(model, iteration) / "point_cloud_mixed.npz").relative_to(model)),
        },
        "textures": {
            "sh1_15": str(standard_texture_dir(model).relative_to(model)),
            "legacy_renderer_dir": str(legacy_texture_dir(model).relative_to(model)),
            "sh_codec": sh_codec,
        },
        "video": {
            "codec": "HEVC-YUV444",
            "raw_sequences": str(sequence_dir(model).relative_to(model)),
            "bitstreams": str(bitstream_dir(model).relative_to(model)),
            "decoded_sequences": str(decoded_dir(model).relative_to(model)),
        },
        "renderer": {
            "sh_storage": {"bc1": "bc1_mixed", "bc6h": "bc6h_mixed", "bc7": "bc7_mixed"}.get(sh_codec, "bc1_mixed"),
            "sh_bc6h_dir": str(legacy_texture_dir(model)),
            "sh_bc6h_presorted": True,
        },
        "size_policy": (
            "count xyz npy, DDS normalization/textures, HEVC/H264 bitstreams, "
            "metadata.json and manifest.json; exclude raw sequences, decoded temp files, logs, renders, metrics"
        ),
    }
    if config is not None:
        manifest["codec_config"] = config.to_dict()
    if video_config is not None:
        manifest["video_config"] = video_config.to_dict()
    write_json(model / "manifest.json", manifest)
    return manifest


def prepare_bundle(
    *,
    ply: Path,
    out_model: Path,
    source_model: Path | None,
    config: CodecConfig,
    tools: ToolPaths,
    force: bool = False,
) -> dict:
    """Prepare ordering, SH DDS textures, raw video sequences, metadata, and manifest."""

    config.validate()
    env = tools.env()
    gs_root = tools.resolved_gs_root()
    out_model.mkdir(parents=True, exist_ok=True)
    work_root = out_model / "_tmu_work"
    sh_prepare = work_root / f"sh_prepare_{config.sort_key}_fp16"
    sh_images = sh_prepare / "sh_coeff_images.npy"
    order = sh_prepare / "morton_order.npy"

    if force or not sh_images.exists() or not order.exists():
        run(
            [
                tools.python_bin,
                "tmu_sh/prepare_sh_texture.py",
                "--ply",
                ply,
                "--out",
                sh_prepare,
                "--sort-key",
                config.sort_key,
                *(["--random-seed", str(config.random_seed)] if config.sort_key == "random" else []),
                "--dtype",
                "float16",
            ],
            cwd=gs_root,
            env=env,
            log_path=out_model / "logs" / "prepare_sh_texture.log",
        )

    sh_codec_dir = work_root / f"{config.sh_codec}_sh1_15"
    if force or not (sh_codec_dir / "normalization.json").exists():
        run(
            [
                tools.python_bin,
                config.encode_script,
                "--input",
                sh_images,
                "--out",
                sh_codec_dir,
                "--quality",
                config.sh_quality,
                "--device",
                config.sh_device,
                "--start-coeff",
                "1",
                "--coeff-count",
                "15",
            ],
            cwd=gs_root,
            env=env,
            log_path=out_model / "logs" / f"encode_sh_{config.sh_codec}.log",
        )

    metadata_path = sequence_metadata_path(out_model)
    xyz_path = point_cloud_dir(out_model, config.iteration) / config.xyz_filename
    if force or not metadata_path.exists() or not xyz_path.exists():
        cmd: list[str | Path] = [
            tools.python_bin,
            "tmu_sh/bc1_video_hybrid.py",
            "prepare",
            "--ply",
            ply,
            "--order",
            order,
            "--bc1-dir",
            sh_codec_dir,
            "--out-model",
            out_model,
            "--iteration",
            str(config.iteration),
            "--frame-count",
            str(config.frame_count),
            "--quant-bits",
            str(config.quant_bits),
            "--xyz-dtype",
            config.xyz_dtype,
            "--attr-pack-mode",
            config.attr_pack_mode,
            "--sh0-color-transform",
            config.sh0_color_transform,
            "--opacity-domain",
            config.opacity_domain,
        ]
        if source_model is not None:
            cmd.extend(["--source-model", source_model])
        if config.frame_width is not None:
            cmd.extend(["--frame-width", str(config.frame_width)])
        if config.scale_clip_percentile is not None:
            lo, hi = config.scale_clip_percentile
            cmd.extend(["--scale-clip-percentile", str(lo), str(hi)])
        cmd.append("--rotation-normalize" if config.rotation_normalize else "--no-rotation-normalize")
        run(
            cmd,
            cwd=gs_root,
            env=env,
            log_path=out_model / "logs" / "prepare_video_bundle.log",
        )

    return sync_standard_layout(out_model, config=config)


def encode_bundle(
    *,
    model: Path,
    video_config: VideoConfig,
    tools: ToolPaths,
    force: bool = False,
) -> dict:
    """Encode prepared raw YUV444 sequences into HEVC bitstreams."""

    video_config.validate()
    env = tools.env()
    gs_root = tools.resolved_gs_root()
    metadata = read_json(sequence_metadata_path(model))
    out_dir = bitstream_dir(model)
    out_dir.mkdir(parents=True, exist_ok=True)

    for video in metadata["videos"]:
        video_name = str(video["video_name"])
        qp = video_config.qp_for_stream(video_name)
        input_raw = sequence_dir(model) / str(video["sequence_file"])
        output_bs = out_dir / str(video["bitstream_file"])
        if output_bs.exists() and not force:
            continue
        run(
            [
                tools.encoder_bin,
                "-i",
                input_raw,
                "-o",
                output_bs,
                "-s",
                f"{metadata['frame_width']}x{metadata['frame_height']}",
                "-if",
                "yuv444",
                "-codec",
                "hevc",
                "-preset",
                video_config.preset,
                "-tuninginfo",
                video_config.tuninginfo,
                "-rc",
                "constqp",
                "-constqp",
                f"{qp},{qp},{qp}",
                "-fps",
                str(video_config.fps),
                "-gop",
                str(video_config.gop),
                "-bf",
                str(video_config.bf),
                "-gpu",
                str(video_config.gpu),
            ],
            cwd=gs_root,
            env=env,
            log_path=model / "video" / "encode_logs" / f"{video_name}.log",
        )
    (out_dir / ".encoded_done").write_text("done\n", encoding="utf-8")
    return sync_standard_layout(model, video_config=video_config)


def _multifile_compatible(metadata: dict, tools: ToolPaths) -> tuple[bool, str]:
    if not tools.multi_decoder_bin.is_file():
        return False, f"AppDecMultiFiles not found: {tools.multi_decoder_bin}"
    videos = metadata.get("videos", [])
    if not videos:
        return False, "metadata has no videos"
    if str(metadata.get("raw_pixel_format", "")) != "yuv444p":
        return False, "only yuv444p is supported by the current multifile layout"
    if any(Path(str(v.get("bitstream_file", ""))).suffix.lower() not in {".hevc", ".h264"} for v in videos):
        return False, "bitstreams do not share a supported video codec family"
    return True, ""


def _write_multifile_list(metadata: dict, model: Path, out_dir: Path) -> Path:
    """Write the NVIDIA AppDecMultiFiles list without changing bundle metadata."""
    list_path = out_dir / ".appdec_multifiles.txt"
    lines: list[str] = []
    for video in metadata["videos"]:
        lines.extend((
            f"infile {bitstream_dir(model) / str(video['bitstream_file'])}",
            f"outfile {out_dir / str(video['decoded_file'])}",
            "outplanar 1",
            "",
        ))
    list_path.write_text("\n".join(lines), encoding="utf-8")
    return list_path


def decode_bundle(*, model: Path, tools: ToolPaths, force: bool = False, backend: str = "auto") -> dict:
    """Decode HEVC bitstreams into raw YUV444 sequences."""

    env = tools.env()
    gs_root = tools.resolved_gs_root()
    metadata = read_json(sequence_metadata_path(model))
    out_dir = decoded_dir(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    (model / "video" / "decode_logs").mkdir(parents=True, exist_ok=True)
    link_or_copy(sequence_metadata_path(model), out_dir / "metadata.json", overwrite=True)

    valid_backends = {"auto", "serial", "nvdec_multifile", "cpu_ffmpeg", "cpu_ffmpeg_parallel"}
    if backend not in valid_backends:
        raise ValueError(f"unsupported decode backend: {backend}")
    compatible, reason = _multifile_compatible(metadata, tools)
    # For this small four-stream bundle CPU software decode in four one-thread
    # workers is faster than NVDEC session startup and host-frame round trips.
    selected = "cpu_ffmpeg_parallel" if backend == "auto" else backend
    fallback_reason = ""
    if selected == "nvdec_multifile" and not compatible:
        if backend == "nvdec_multifile":
            raise RuntimeError(reason)
        selected, fallback_reason = "serial", reason
    begin = time.perf_counter()
    if selected == "nvdec_multifile":
        # All streams in the bundle use the same frame dimensions. Passing
        # these bounds avoids reserving for the decoder's device-wide limits.
        width, height = int(metadata["frame_width"]), int(metadata["frame_height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid NVDEC frame dimensions: {width}x{height}")
        list_path = _write_multifile_list(metadata, model, out_dir)
        run([tools.multi_decoder_bin, "-filelist", list_path, "-gpu", "0", "-usereconfigure", "1",
             "-maxwidth", str(width), "-maxheight", str(height)],
            cwd=gs_root, env=env, log_path=model / "video" / "decode_logs" / "multifile.log")
        list_path.unlink(missing_ok=True)
    elif selected == "cpu_ffmpeg_parallel":
        processes = []
        for video in metadata["videos"]:
            bitstream = bitstream_dir(model) / str(video["bitstream_file"])
            decoded = out_dir / str(video["decoded_file"])
            processes.append(subprocess.Popen(
                [str(tools.ffmpeg_bin), "-y", "-v", "error", "-threads", "1", "-i", str(bitstream),
                 "-map", "0:v:0", "-pix_fmt", "yuv444p", "-f", "rawvideo", str(decoded)],
                cwd=str(gs_root), env=env,
                stdout=(model / "video" / "decode_logs" / f"{video['video_name']}.log").open("a"),
                stderr=subprocess.STDOUT,
            ))
        for process in processes:
            if process.wait() != 0:
                raise RuntimeError("parallel CPU FFmpeg decode failed")
    else:
        for video in metadata["videos"]:
            bitstream = bitstream_dir(model) / str(video["bitstream_file"])
            decoded = out_dir / str(video["decoded_file"])
            if decoded.exists() and not force:
                continue
            if selected == "cpu_ffmpeg":
                run([tools.ffmpeg_bin, "-y", "-v", "error", "-threads", "1", "-i", bitstream,
                     "-map", "0:v:0", "-pix_fmt", "yuv444p", "-f", "rawvideo", decoded],
                    cwd=gs_root, env=env, log_path=model / "video" / "decode_logs" / f"{video['video_name']}.log")
            else:
                run([tools.decoder_bin, "-i", bitstream, "-o", decoded, "-outplanar", "-gpu", "0"],
                    cwd=gs_root, env=env, log_path=model / "video" / "decode_logs" / f"{video['video_name']}.log")
    elapsed = time.perf_counter() - begin
    missing = [str(v["decoded_file"]) for v in metadata["videos"] if not (out_dir / str(v["decoded_file"])).is_file()]
    if missing:
        raise RuntimeError(f"decoder did not create: {missing}")
    (out_dir / ".decoded_done").write_text("done\n", encoding="utf-8")
    manifest = sync_standard_layout(model)
    manifest["decode"] = {"backend": selected, "requested_backend": backend, "fallback_reason": fallback_reason,
                          "elapsed_seconds": elapsed, "streams": len(metadata["videos"]),
                          "raw_bytes": sum((out_dir / str(v["decoded_file"])).stat().st_size for v in metadata["videos"])}
    write_json(model / "manifest.json", manifest)
    return manifest


def reconstruct_bundle(
    *,
    model: Path,
    tools: ToolPaths,
    out: Path | None = None,
    reference_npz: Path | None = None,
    force: bool = False,
) -> Path:
    """Reconstruct the runtime NPZ from decoded video, xyz, and metadata."""

    metadata = read_json(sequence_metadata_path(model))
    iteration = int(metadata.get("iteration", 30000))
    xyz_file = str(metadata.get("xyz_file", "xyz_fp16.npy"))
    out_npz = out if out is not None else point_cloud_dir(model, iteration) / "point_cloud_mixed.npz"
    if out_npz.exists() and not force:
        sync_standard_layout(model)
        return out_npz

    cmd: list[str | Path] = [
        tools.python_bin,
        "tmu_sh/bc1_video_hybrid.py",
        "reconstruct",
        "--metadata",
        sequence_metadata_path(model),
        "--decoded-dir",
        decoded_dir(model),
        "--xyz",
        point_cloud_dir(model, iteration) / xyz_file,
        "--out",
        out_npz,
    ]
    if reference_npz is not None:
        cmd.extend(["--reference-npz", reference_npz])
    run(
        cmd,
        cwd=tools.resolved_gs_root(),
        env=tools.env(),
        log_path=model / "reconstruct.log",
    )
    sync_standard_layout(model)
    return out_npz


def report_bundle(*, model: Path, original_bytes: int | None, out: Path | None = None) -> dict:
    """Report final compressed model size using the standard size policy."""

    metadata = read_json(sequence_metadata_path(model))
    iteration = int(metadata.get("iteration", 30000))
    xyz_file = str(metadata.get("xyz_file", "xyz_fp16.npy"))
    sh_codec = str(read_json(root_metadata_path(model)).get("sh_codec", "bc1")) if root_metadata_path(model).exists() else "bc1"
    breakdown = {
        "xyz": byte_size(point_cloud_dir(model, iteration) / xyz_file),
        f"sh1_15_{sh_codec}": file_size_sum(
            standard_texture_dir(model),
            lambda p: p.suffix == ".dds" or p.name == "normalization.json",
        ),
        "video_bitstreams": file_size_sum(bitstream_dir(model), lambda p: p.suffix in {".hevc", ".h264"}),
        "metadata_manifest": sum(byte_size(path) for path in (root_metadata_path(model), model / "manifest.json") if path.exists()),
    }
    total = sum(breakdown.values())
    report = {
        "schema": "tmu_codec.size_report.v1",
        "model": str(model),
        "size_policy": (
            "xyz npy + DDS files/normalization + HEVC/H264 bitstreams + "
            "metadata.json/manifest.json; raw/decoded sequences and logs excluded"
        ),
        "breakdown_bytes": breakdown,
        "breakdown_mb": {key: value / MI_B for key, value in breakdown.items()},
        "total_bytes": total,
        "total_mb": total / MI_B,
        "original_bytes": original_bytes,
        "original_mb": None if original_bytes is None else original_bytes / MI_B,
        "actual_ratio_percent": None if not original_bytes else total / original_bytes * 100.0,
    }
    out_path = out if out is not None else model / "size_report.json"
    write_json(out_path, report)
    return report


def original_bytes_from_ply(path: Path | None, explicit_bytes: int | None) -> int | None:
    if explicit_bytes is not None:
        return int(explicit_bytes)
    if path is not None:
        return path.stat().st_size
    return None


def run_legacy(script_name: str, argv: list[str]) -> None:
    """Dispatch old experiment drivers from the new CLI without changing their semantics."""

    legacy_dir = Path(__file__).resolve().parent / "legacy"
    script_path = legacy_dir / script_name
    if not script_path.exists():
        raise FileNotFoundError(script_path)
    old_argv = sys.argv[:]
    old_path = sys.path[:]
    try:
        sys.argv = [str(script_path), *argv]
        sys.path.insert(0, str(legacy_dir))
        sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
