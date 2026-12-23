"""Read rosbag2 sqlite bags (plain or zstd-compressed .db3.zstd) and replay RGB frames to detections."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

import numpy as np
from PIL import Image
import yaml

RGB_TOPIC = "/camera_depth/head/color/image_raw"
IMAGE_TYPE = "sensor_msgs/msg/Image"
NS = 1_000_000_000
INSTALL_HINT = "reading bags needs rosbags and zstandard; install with: pip install -e '.[bags]'"
_TYPESTORE = None


class BagError(RuntimeError):
    """The bag or its requested content cannot be replayed."""


def _reader(path: Path):
    try:
        from rosbags.rosbag2 import Reader
    except ImportError as exc:
        raise BagError(INSTALL_HINT) from exc
    return Reader(path)


def _typestore():
    global _TYPESTORE
    if _TYPESTORE is None:
        from rosbags.typesys import Stores, get_typestore

        _TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)
    return _TYPESTORE


def _decompress(src: Path, dst: Path) -> None:
    try:
        import zstandard
    except ImportError as exc:
        raise BagError(INSTALL_HINT) from exc
    with src.open("rb") as fin, dst.open("wb") as fout:
        zstandard.ZstdDecompressor().copy_stream(fin, fout)


@contextmanager
def staged(bag_path: str | Path, work_dir: str | Path | None = None) -> Iterator[Path]:
    """Yield a readable bag directory. Zstd files are decompressed into a temp copy, never in place."""
    source = Path(bag_path)
    if not (source / "metadata.yaml").is_file():
        raise BagError(f"not a rosbag2 directory: {source}")
    compressed = sorted(source.glob("*.db3.zstd"))
    if not compressed:
        yield source
        return
    base = Path(work_dir) if work_dir else Path.cwd()
    base.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="lp_bagreplay-", dir=base))
    try:
        meta = yaml.safe_load((source / "metadata.yaml").read_text(encoding="utf-8"))
        info = meta["rosbag2_bagfile_information"]
        for path in compressed:
            _decompress(path, temp / path.name[: -len(".zstd")])
        info["relative_file_paths"] = [p[: -len(".zstd")] for p in info["relative_file_paths"]]
        for entry in info.get("files", []):
            entry["path"] = entry["path"][: -len(".zstd")]
        info.pop("compression_format", None)
        info.pop("compression_mode", None)
        (temp / "metadata.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
        yield temp
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def info(bag_path: str | Path, work_dir: str | Path | None = None) -> dict[str, Any]:
    with staged(bag_path, work_dir) as root, _reader(root) as reader:
        topics = [
            {"topic": name, "type": topic.msgtype, "count": topic.msgcount}
            for name, topic in sorted(reader.topics.items())
        ]
        return {
            "topics": topics,
            "message_count": reader.message_count,
            "start_ns": reader.start_time,
            "end_ns": reader.end_time,
            "duration_s": reader.duration / NS,
        }


def _rgb_array(msg: Any) -> np.ndarray:
    encoding = msg.encoding
    if encoding not in ("rgb8", "bgr8"):
        raise BagError(f"unsupported image encoding {encoding!r}; expected rgb8 or bgr8")
    height, width, step = int(msg.height), int(msg.width), int(msg.step)
    data = np.asarray(msg.data, dtype=np.uint8).reshape(height, step)
    rgb = data[:, : width * 3].reshape(height, width, 3)
    return rgb[..., ::-1].copy() if encoding == "bgr8" else rgb.copy()


def extract(
    bag_path: str | Path,
    out_dir: str | Path,
    *,
    every_s: float = 1.0,
    start_s: float = 0.0,
    duration_s: float | None = None,
    topic: str = RGB_TOPIC,
    image_format: str = "png",
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write one frame per `every_s` seconds from `topic`, with offsets from the bag start."""
    if every_s <= 0:
        raise BagError("every_s must be positive")
    if image_format not in ("png", "jpg"):
        raise BagError("image_format must be png or jpg")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames: list[dict[str, Any]] = []
    with staged(bag_path, work_dir) as root, _reader(root) as reader:
        if topic not in reader.topics:
            raise BagError(f"no topic {topic!r} in bag")
        if reader.topics[topic].msgtype != IMAGE_TYPE:
            raise BagError(f"topic {topic!r} is {reader.topics[topic].msgtype}, not {IMAGE_TYPE}")
        bag_start = reader.start_time
        window_start = bag_start + round(start_s * NS)
        window_end = None if duration_s is None else window_start + round(duration_s * NS)
        every_ns = round(every_s * NS)
        next_due = window_start
        connections = [c for c in reader.connections if c.topic == topic]
        store = _typestore()
        for connection, stamp, raw in reader.messages(connections=connections):
            if stamp < window_start:
                continue
            if window_end is not None and stamp >= window_end:
                break
            if stamp < next_due:
                continue
            next_due = window_start + ((stamp - window_start) // every_ns + 1) * every_ns
            msg = store.deserialize_cdr(raw, IMAGE_TYPE)
            rgb = _rgb_array(msg)
            name = f"frame_{len(frames):05d}.{image_format}"
            image = Image.fromarray(rgb)
            if image_format == "jpg":
                image.save(out / name, quality=95)
            else:
                image.save(out / name)
            frames.append(
                {
                    "file": name,
                    "timestamp_ns": int(stamp),
                    "offset_ns": int(stamp - bag_start),
                    "width": int(msg.width),
                    "height": int(msg.height),
                    "encoding": msg.encoding,
                }
            )
    meta = {"topic": topic, "every_s": every_s, "bag_start_ns": int(bag_start), "frames": frames}
    (out / "frames.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def detect(
    frames_dir: str | Path,
    out_path: str | Path,
    detector: Any,
    *,
    profile: str | None = None,
) -> dict[str, Any]:
    """Run `detector.detect(rgb, None, None)` on each extracted frame and write detections.json."""
    frames_dir = Path(frames_dir)
    meta_path = frames_dir / "frames.json"
    if not meta_path.is_file():
        raise BagError(f"no frames.json in {frames_dir}; run extract first")
    frames_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    results = []
    for frame in frames_meta["frames"]:
        rgb = np.asarray(Image.open(frames_dir / frame["file"]).convert("RGB"), dtype=np.uint8)
        detections = detector.detect(rgb, None, None)
        results.append(
            {
                "file": frame["file"],
                "timestamp_ns": frame["timestamp_ns"],
                "offset_ns": frame["offset_ns"],
                "detections": detections,
            }
        )
    output = {
        "profile": profile,
        "identity": detector.identity,
        "topic": frames_meta.get("topic"),
        "frames": results,
    }
    Path(out_path).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output
