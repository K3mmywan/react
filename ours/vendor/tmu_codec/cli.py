from __future__ import annotations

import argparse
from pathlib import Path

from .config import CodecConfig, ToolPaths, VideoConfig, repo_root
from .pipeline import (
    decode_bundle,
    encode_bundle,
    original_bytes_from_ply,
    prepare_bundle,
    reconstruct_bundle,
    report_bundle,
    run_legacy,
    sync_standard_layout,
)


LEGACY_MODES = {
    "bc1-qps": "run_tmu_bc1_video_qp_sweep.py",
    "bc7-fp32-lossless": "run_tmu_bc7_fp32_lossless.py",
    "lg-pruned": "run_lg_pruned_tmu_targets.py",
}


def add_tool_args(parser: argparse.ArgumentParser) -> None:
    defaults = ToolPaths()
    parser.add_argument("--repo-root", type=Path, default=repo_root())
    parser.add_argument("--gs-root", type=Path, default=None)
    parser.add_argument("--python-bin", type=Path, default=defaults.python_bin)
    parser.add_argument("--encoder-bin", type=Path, default=defaults.encoder_bin)
    parser.add_argument("--decoder-bin", type=Path, default=defaults.decoder_bin)
    parser.add_argument("--multi-decoder-bin", type=Path, default=defaults.multi_decoder_bin)
    parser.add_argument("--ffmpeg-bin", type=Path, default=defaults.ffmpeg_bin)


def make_tools(args: argparse.Namespace) -> ToolPaths:
    return ToolPaths(
        repo_root=args.repo_root,
        gs_root=args.gs_root,
        python_bin=args.python_bin,
        encoder_bin=args.encoder_bin,
        decoder_bin=args.decoder_bin,
        multi_decoder_bin=args.multi_decoder_bin,
        ffmpeg_bin=args.ffmpeg_bin,
    )


def add_codec_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sh-codec", choices=("bc1", "bc6h", "bc7"), default="bc1")
    parser.add_argument("--sort-key", choices=("none", "xyz", "sh0_rgb", "random"), default="xyz")
    parser.add_argument("--random-seed", type=int, default=None,
                        help="Required with --sort-key random; recorded with the permutation metadata.")
    parser.add_argument("--xyz-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--attr-pack-mode", choices=("legacy", "compact3"), default="compact3")
    parser.add_argument("--sh0-color-transform", choices=("rgb", "yuv"), default="rgb")
    parser.add_argument("--opacity-domain", choices=("logit", "alpha"), default="logit")
    parser.add_argument("--quant-bits", type=int, choices=(8, 16), default=8)
    parser.add_argument("--frame-count", type=int, default=16)
    parser.add_argument("--frame-width", type=int, default=None)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--sh-quality", choices=("fastest", "normal", "production", "highest"), default="normal")
    parser.add_argument("--sh-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--scale-clip-percentile", type=float, nargs=2, default=None)
    parser.add_argument("--rotation-normalize", action=argparse.BooleanOptionalAction, default=True)


def make_codec_config(args: argparse.Namespace) -> CodecConfig:
    scale_clip = None
    if args.scale_clip_percentile is not None:
        scale_clip = (float(args.scale_clip_percentile[0]), float(args.scale_clip_percentile[1]))
    return CodecConfig(
        sh_codec=args.sh_codec,
        sort_key=args.sort_key,
        random_seed=args.random_seed,
        xyz_dtype=args.xyz_dtype,
        attr_pack_mode=args.attr_pack_mode,
        sh0_color_transform=args.sh0_color_transform,
        opacity_domain=args.opacity_domain,
        quant_bits=args.quant_bits,
        frame_count=args.frame_count,
        frame_width=args.frame_width,
        iteration=args.iteration,
        sh_quality=args.sh_quality,
        sh_device=args.sh_device,
        scale_clip_percentile=scale_clip,
        rotation_normalize=args.rotation_normalize,
    )


def make_video_config(args: argparse.Namespace) -> VideoConfig:
    return VideoConfig(
        mode=args.mode,
        qp_sh0=args.qp_sh0,
        qp_scale=args.qp_scale,
        qp_rotation=args.qp_rotation,
        qp_packed=args.qp_packed,
        preset=args.preset,
        fps=args.fps,
        gop=args.gop,
        bf=args.bf,
        gpu=args.gpu,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified TMU texture/video codec pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prepare = sub.add_parser("prepare", help="PLY -> order, DDS textures, raw YUV sequences, metadata")
    prepare.add_argument("--ply", required=True, type=Path)
    prepare.add_argument("--out-model", required=True, type=Path)
    prepare.add_argument("--source-model", type=Path, default=None)
    prepare.add_argument("--force", action="store_true")
    add_codec_args(prepare)
    add_tool_args(prepare)

    encode = sub.add_parser("encode", help="raw YUV sequences -> HEVC bitstreams")
    encode.add_argument("--model", required=True, type=Path)
    encode.add_argument("--mode", choices=("lossless", "constqp"), default="lossless")
    encode.add_argument("--qp-sh0", type=int, default=0)
    encode.add_argument("--qp-scale", type=int, default=0)
    encode.add_argument("--qp-rotation", type=int, default=0)
    encode.add_argument("--qp-packed", type=int, default=0)
    encode.add_argument("--preset", default="p3")
    encode.add_argument("--fps", type=int, default=30)
    encode.add_argument("--gop", type=int, default=250)
    encode.add_argument("--bf", type=int, default=2)
    encode.add_argument("--gpu", type=int, default=0)
    encode.add_argument("--force", action="store_true")
    add_tool_args(encode)

    decode = sub.add_parser("decode", help="HEVC bitstreams -> decoded raw YUV sequences")
    decode.add_argument("--model", required=True, type=Path)
    decode.add_argument("--force", action="store_true")
    decode.add_argument("--decode-backend", choices=("auto", "serial", "nvdec_multifile", "cpu_ffmpeg", "cpu_ffmpeg_parallel"), default="auto")
    add_tool_args(decode)

    reconstruct = sub.add_parser("reconstruct", help="decoded sequences + xyz -> runtime NPZ")
    reconstruct.add_argument("--model", required=True, type=Path)
    reconstruct.add_argument("--out", type=Path, default=None)
    reconstruct.add_argument("--reference-npz", type=Path, default=None)
    reconstruct.add_argument("--force", action="store_true")
    add_tool_args(reconstruct)

    report = sub.add_parser("report", help="write final model size report")
    report.add_argument("--model", required=True, type=Path)
    report.add_argument("--out", type=Path, default=None)
    report.add_argument("--original-ply", type=Path, default=None)
    report.add_argument("--original-bytes", type=int, default=None)

    run_targets = sub.add_parser("run-targets", help="dispatch preserved experiment sweep scripts")
    run_targets.add_argument("--mode", required=True, choices=tuple(LEGACY_MODES))
    run_targets.add_argument("legacy_args", nargs=argparse.REMAINDER)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "prepare":
        prepare_bundle(
            ply=args.ply,
            out_model=args.out_model,
            source_model=args.source_model,
            config=make_codec_config(args),
            tools=make_tools(args),
            force=args.force,
        )
        return

    if args.cmd == "encode":
        encode_bundle(
            model=args.model,
            video_config=make_video_config(args),
            tools=make_tools(args),
            force=args.force,
        )
        return

    if args.cmd == "decode":
        decode_bundle(model=args.model, tools=make_tools(args), force=args.force, backend=args.decode_backend)
        return

    if args.cmd == "reconstruct":
        reconstruct_bundle(
            model=args.model,
            tools=make_tools(args),
            out=args.out,
            reference_npz=args.reference_npz,
            force=args.force,
        )
        return

    if args.cmd == "report":
        sync_standard_layout(args.model)
        report_bundle(
            model=args.model,
            original_bytes=original_bytes_from_ply(args.original_ply, args.original_bytes),
            out=args.out,
        )
        return

    if args.cmd == "run-targets":
        legacy_args = list(args.legacy_args)
        if legacy_args and legacy_args[0] == "--":
            legacy_args = legacy_args[1:]
        run_legacy(LEGACY_MODES[args.mode], legacy_args)
        return

    parser.error(f"unsupported command {args.cmd!r}")


if __name__ == "__main__":
    main()
