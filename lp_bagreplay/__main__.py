"""CLI: python -m lp_bagreplay {info,extract,detect} ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lp_bagreplay import bag
from lp_perception.owlv2 import DEFAULT_MODEL, DetectorUnavailable, OWLv2Detector


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lp_bagreplay")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="print topics, counts and duration as JSON")
    p_info.add_argument("bag", type=Path)
    p_info.add_argument("--work-dir", type=Path, default=None,
                        help="where zstd bags are decompressed temporarily (default: cwd)")

    p_ext = sub.add_parser("extract", help="write RGB frames and frames.json")
    p_ext.add_argument("bag", type=Path)
    p_ext.add_argument("--out", required=True, type=Path)
    p_ext.add_argument("--every-s", type=float, default=1.0)
    p_ext.add_argument("--start", type=float, default=0.0, help="seconds from bag start")
    p_ext.add_argument("--duration", type=float, default=None, help="seconds; default to end")
    p_ext.add_argument("--topic", default=bag.RGB_TOPIC)
    p_ext.add_argument("--format", dest="image_format", choices=["png", "jpg"], default="png")
    p_ext.add_argument("--work-dir", type=Path, default=None)

    p_det = sub.add_parser("detect", help="run the OWLv2 detector over extracted frames")
    p_det.add_argument("frames", type=Path)
    p_det.add_argument("--profile", default="real-recording")
    p_det.add_argument("--model", default=DEFAULT_MODEL, help="HF id or local model directory")
    p_det.add_argument("--device", default="cpu")
    p_det.add_argument("--out", type=Path, default=None, help="default: FRAMES/detections.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "info":
            print(json.dumps(bag.info(args.bag, args.work_dir), indent=2))
        elif args.command == "extract":
            meta = bag.extract(
                args.bag, args.out, every_s=args.every_s, start_s=args.start,
                duration_s=args.duration, topic=args.topic, image_format=args.image_format,
                work_dir=args.work_dir,
            )
            print(f"wrote {len(meta['frames'])} frames to {args.out}")
        else:
            detector = OWLv2Detector(args.model, profile_name=args.profile, device=args.device)
            out = args.out or args.frames / "detections.json"
            result = bag.detect(args.frames, out, detector, profile=args.profile)
            print(f"wrote {len(result['frames'])} frame results to {out}")
    except (bag.BagError, DetectorUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
