import importlib.util
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "check_ros_sensors.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_ros_sensors", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_intrinsics_from_camera_info_uses_k_matrix():
    checker = load_checker()
    info = SimpleNamespace(k=[1.0, 9.0, 2.0, 9.0, 3.0, 4.0, 9.0, 9.0, 1.0])
    assert checker.intrinsics_from_camera_info(info) == {
        "fx": 1.0, "fy": 3.0, "cx": 2.0, "cy": 4.0,
    }


def test_compare_intrinsics_checks_bag_focal_lengths_and_image_centre():
    checker = load_checker()
    expected = {"fx": 10.0, "fy": 20.0, "cx": 323.5, "cy": 241.75}
    actual = {"fx": 11.0, "fy": 19.0, "cx": 320.0, "cy": 240.0}
    rows = checker.compare_intrinsics(
        actual, expected, width=640, height=480, focal_tolerance_px=1.0,
        centre_tolerance_px=0.5,
    )
    assert all(row["pass"] for row in rows)
    cx = next(row for row in rows if row["name"] == "cx")
    assert cx["bag_principal_offset_px"] == pytest.approx(3.5)
    assert cx["expected"] == 320.0
    cy = next(row for row in rows if row["name"] == "cy")
    assert cy["bag_principal_offset_px"] == pytest.approx(1.75)


def test_compare_intrinsics_rejects_focal_or_centre_over_limit():
    checker = load_checker()
    expected = {"fx": 10.0, "fy": 20.0, "cx": 323.5, "cy": 241.75}
    focal_bad = checker.compare_intrinsics(
        {"fx": 11.01, "fy": 20.0, "cx": 320.0, "cy": 240.0},
        expected, width=640, height=480,
    )
    assert not next(row for row in focal_bad if row["name"] == "fx")["pass"]
    centre_bad = checker.compare_intrinsics(
        {"fx": 10.0, "fy": 20.0, "cx": 320.51, "cy": 240.0},
        expected, width=640, height=480,
    )
    assert not next(row for row in centre_bad if row["name"] == "cx")["pass"]


def test_compare_dimensions_rejects_camera_info_for_different_image():
    checker = load_checker()
    assert checker.compare_dimensions(
        SimpleNamespace(width=640, height=480),
        SimpleNamespace(width=640, height=480),
    )["pass"]
    mismatch = checker.compare_dimensions(
        SimpleNamespace(width=640, height=480),
        SimpleNamespace(width=1280, height=720),
    )
    assert not mismatch["pass"]


def test_save_rgb_frame_writes_pixel_rows_without_transport_padding(tmp_path):
    checker = load_checker()
    msg = SimpleNamespace(
        width=2, height=1, encoding="bgr8", step=8,
        data=bytes([3, 2, 1, 6, 5, 4, 99, 99]),
    )
    out = checker.save_rgb_frame(msg, tmp_path / "rgb.ppm")
    assert out.read_bytes() == b"P6\n2 1\n255\n" + bytes([1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize("encoding", ["32FC1", "16UC1"])
def test_save_depth_frame_records_encoding_and_visualizes_depth(tmp_path, encoding):
    checker = load_checker()
    if encoding == "32FC1":
        data = struct.pack("<ff", 1.0, 3.0)
        step = 8
    else:
        data = struct.pack("<HH", 1000, 3000)
        step = 4
    msg = SimpleNamespace(
        width=2, height=1, encoding=encoding, step=step, is_bigendian=False, data=data,
    )
    metadata = checker.save_depth_frame(msg, tmp_path / "depth.pgm")
    assert metadata["encoding"] == encoding
    assert metadata["min"] == pytest.approx(1.0 if encoding == "32FC1" else 1000.0)
    assert metadata["max"] == pytest.approx(3.0 if encoding == "32FC1" else 3000.0)
    assert (tmp_path / "depth.pgm").read_bytes().startswith(b"P5\n2 1\n255\n")
