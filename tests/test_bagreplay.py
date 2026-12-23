"""Bag info/extract/detect on tiny rosbag2 bags written into tmp_path."""

import hashlib
import json
import sys

import numpy as np
import pytest
from PIL import Image as PILImage
from rosbags.rosbag2 import Writer
from rosbags.rosbag2.enums import CompressionFormat, CompressionMode
from rosbags.typesys import Stores, get_typestore

from lp_bagreplay import bag
from lp_bagreplay.__main__ import main

RGB = "/camera_depth/head/color/image_raw"
CUSTOM = "/vendor/status"
NS = 1_000_000_000
BASE = 10 * NS
WIDTH, HEIGHT = 16, 8


def _make_bag(path, *, zstd=False, encoding="rgb8", frames=21, period_ns=NS // 4):
    """Frame i has red = 10*i, green = 50, blue = 200 (in RGB order)."""
    store = get_typestore(Stores.ROS2_HUMBLE)
    image_t = store.types["sensor_msgs/msg/Image"]
    header_t = store.types["std_msgs/msg/Header"]
    time_t = store.types["builtin_interfaces/msg/Time"]
    writer = Writer(path, version=Writer.VERSION_LATEST)
    if zstd:
        writer.set_compression(CompressionMode.FILE, CompressionFormat.ZSTD)
    step = WIDTH * 3 + 4  # row stride with padding bytes that must be ignored
    with writer:
        rgb_conn = writer.add_connection(RGB, image_t.__msgtype__, typestore=store)
        custom_conn = writer.add_connection(
            CUSTOM, "vendor_msgs/msg/Status", msgdef="uint8 x\n", rihs01="RIHS01_" + "0" * 64
        )
        writer.write(custom_conn, BASE, b"\x00\x01\x02not-cdr")
        for i in range(frames):
            pixels = np.zeros((HEIGHT, step), np.uint8)
            pixels[:, WIDTH * 3 :] = 255
            body = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
            body[..., 0] = 10 * i
            body[..., 1] = 50
            body[..., 2] = 200
            if encoding == "bgr8":
                body = body[..., ::-1]
            pixels[:, : WIDTH * 3] = body.reshape(HEIGHT, WIDTH * 3)
            msg = image_t(
                header=header_t(stamp=time_t(sec=0, nanosec=0), frame_id="head"),
                height=HEIGHT,
                width=WIDTH,
                encoding=encoding,
                is_bigendian=0,
                step=step,
                data=pixels.reshape(-1),
            )
            writer.write(rgb_conn, BASE + i * period_ns, store.serialize_cdr(msg, image_t.__msgtype__))
    return path


def _tree_digest(root):
    digest = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            digest.update(str(p.relative_to(root)).encode())
            digest.update(p.read_bytes())
    return digest.hexdigest()


@pytest.fixture(params=[False, True], ids=["plain", "zstd"])
def bag_path(request, tmp_path):
    return _make_bag(tmp_path / "bag", zstd=request.param)


def test_info_lists_rgb_topic_and_counts(bag_path, capsys):
    assert main(["info", str(bag_path), "--work-dir", str(bag_path.parent)]) == 0
    out = json.loads(capsys.readouterr().out)
    topics = {t["topic"]: t["count"] for t in out["topics"]}
    assert topics[RGB] == 21
    assert topics[CUSTOM] == 1
    assert out["duration_s"] == pytest.approx(5.0)


def test_extract_every_second_png_is_exact_and_source_untouched(bag_path, tmp_path):
    before = _tree_digest(bag_path)
    out = tmp_path / "frames"
    work = tmp_path / "work"
    work.mkdir()
    assert main(["extract", str(bag_path), "--out", str(out), "--every-s", "1",
                 "--work-dir", str(work)]) == 0
    assert _tree_digest(bag_path) == before
    assert list(work.iterdir()) == []  # temp staging removed

    meta = json.loads((out / "frames.json").read_text())
    assert [f["offset_ns"] for f in meta["frames"]] == [s * NS for s in range(6)]
    for k, frame in enumerate(meta["frames"]):
        rgb = np.asarray(PILImage.open(out / frame["file"]).convert("RGB"))
        assert rgb.shape == (HEIGHT, WIDTH, 3)
        assert rgb[0, 0].tolist() == [40 * k, 50, 200]  # source frame 4k


def test_extract_window_and_jpg_format(bag_path, tmp_path):
    out = tmp_path / "frames"
    assert main(["extract", str(bag_path), "--out", str(out), "--every-s", "1",
                 "--start", "1", "--duration", "2", "--format", "jpg",
                 "--work-dir", str(tmp_path)]) == 0
    meta = json.loads((out / "frames.json").read_text())
    assert [f["offset_ns"] for f in meta["frames"]] == [1 * NS, 2 * NS]
    rgb = np.asarray(PILImage.open(out / meta["frames"][1]["file"]).convert("RGB"))
    assert abs(int(rgb[0, 0, 0]) - 80) <= 12  # source frame 8 (JPEG tolerance)


def test_bgr8_is_converted_to_rgb(tmp_path):
    src = _make_bag(tmp_path / "bgr", encoding="bgr8", frames=1)
    out = tmp_path / "frames"
    bag.extract(src, out, every_s=1.0, work_dir=tmp_path)
    rgb = np.asarray(PILImage.open(out / "frame_00000.png").convert("RGB"))
    assert rgb[0, 0].tolist() == [0, 50, 200]


def test_missing_rgb_topic_is_an_error(tmp_path):
    src = _make_bag(tmp_path / "bag", frames=1)
    with pytest.raises(bag.BagError, match="no topic"):
        bag.extract(src, tmp_path / "frames", every_s=1.0, topic="/nope", work_dir=tmp_path)


class _FakeDetector:
    identity = {"backend": "fake"}

    def __init__(self):
        self.seen = []

    def detect(self, rgb, depth=None, K=None):
        self.seen.append(rgb.shape)
        return [{"box_xyxy": [0, 0, 4, 4], "confidence": float(rgb[0, 0, 0]) / 255.0,
                 "label": "ladder", "tags": []}]


def test_detect_writes_detections_json(tmp_path):
    src = _make_bag(tmp_path / "bag", frames=4)
    frames = tmp_path / "frames"
    bag.extract(src, frames, every_s=1.0, work_dir=tmp_path)
    detector = _FakeDetector()
    result = tmp_path / "detections.json"
    bag.detect(frames, result, detector, profile="real-recording")
    data = json.loads(result.read_text())
    assert data["profile"] == "real-recording"
    assert data["identity"] == {"backend": "fake"}
    assert len(data["frames"]) == 1
    assert data["frames"][0]["offset_ns"] == 0
    assert data["frames"][0]["detections"][0]["confidence"] == pytest.approx(0.0)
    assert detector.seen == [(HEIGHT, WIDTH, 3)]


def test_cli_detect_reports_missing_torch(tmp_path, monkeypatch, capsys):
    src = _make_bag(tmp_path / "bag", frames=1)
    frames = tmp_path / "frames"
    bag.extract(src, frames, every_s=1.0, work_dir=tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(["detect", str(frames), "--profile", "real-recording"]) == 2
    assert "pip install" in capsys.readouterr().err


def test_reading_a_bag_without_rosbags_gives_an_install_hint(tmp_path, monkeypatch, capsys):
    src = _make_bag(tmp_path / "bag", frames=1)
    monkeypatch.setitem(sys.modules, "rosbags.rosbag2", None)
    assert main(["info", str(src)]) == 2
    assert ".[bags]" in capsys.readouterr().err
