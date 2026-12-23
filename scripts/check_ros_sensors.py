#!/usr/bin/env python3
"""Check live ROS camera calibration and save one RGB and depth frame.

The ROS imports intentionally happen in ``main`` so the pure frame/calibration helpers remain
testable in the ordinary project Python environment.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path


def intrinsics_from_camera_info(msg) -> dict[str, float]:
    """Extract fx, fy, cx, cy from a ROS sensor_msgs/CameraInfo K matrix."""
    return {"fx": float(msg.k[0]), "fy": float(msg.k[4]),
            "cx": float(msg.k[2]), "cy": float(msg.k[5])}


def compare_intrinsics(actual: dict[str, float], bag: dict[str, float], width: int, height: int,
                       focal_tolerance_px: float = 1.0,
                       centre_tolerance_px: float = 0.5) -> list[dict]:
    """Check focal terms against the bag and principal point against the image centre."""
    expected = {
        "fx": float(bag["fx"]), "fy": float(bag["fy"]),
        "cx": float(width) / 2.0, "cy": float(height) / 2.0,
    }
    rows = []
    for name in ("fx", "fy", "cx", "cy"):
        delta = abs(float(actual[name]) - float(expected[name]))
        tolerance = focal_tolerance_px if name in ("fx", "fy") else centre_tolerance_px
        row = {"name": name, "actual": float(actual[name]),
               "expected": float(expected[name]), "delta": delta, "tolerance": tolerance,
               "pass": delta <= tolerance}
        if name in ("cx", "cy"):
            row["bag_principal_offset_px"] = abs(float(bag[name]) - float(expected[name]))
        rows.append(row)
    return rows


def compare_dimensions(frame, camera_info) -> dict:
    """Prove CameraInfo describes the captured image resolution."""
    frame_size = [int(frame.width), int(frame.height)]
    info_size = [int(camera_info.width), int(camera_info.height)]
    return {"frame": frame_size, "camera_info": info_size, "pass": frame_size == info_size}


def _rows(msg, bytes_per_pixel: int):
    required = msg.width * bytes_per_pixel
    if msg.step < required:
        raise ValueError(f"image step {msg.step} is smaller than width*channels {required}")
    for row in range(msg.height):
        start = row * msg.step
        yield bytes(msg.data[start:start + required])


def save_rgb_frame(msg, path: Path) -> Path:
    encoding = str(msg.encoding)
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported RGB encoding {encoding}")
    payload = bytearray()
    for source in _rows(msg, channels):
        for offset in range(0, len(source), channels):
            pixel = source[offset:offset + channels]
            if encoding.startswith("bgr"):
                pixel = bytes((pixel[2], pixel[1], pixel[0], *pixel[3:]))
            payload.extend(pixel[:3])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"P6\n{msg.width} {msg.height}\n255\n".encode() + payload)
    return path


def save_depth_frame(msg, path: Path) -> dict:
    """Save a visual PGM frame and describe the source ROS depth representation."""
    endian = ">" if bool(msg.is_bigendian) else "<"
    if msg.encoding == "32FC1":
        sample, item_size = lambda row: struct.iter_unpack(endian + "f", row), 4
    elif msg.encoding == "16UC1":
        sample, item_size = lambda row: struct.iter_unpack(endian + "H", row), 2
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding}")
    values = []
    for row in _rows(msg, item_size):
        values.extend(unpacked[0] for unpacked in sample(row))
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        raise ValueError("depth frame has no finite samples")
    lo, hi = min(finite), max(finite)
    span = hi - lo
    pixels = bytearray()
    for value in values:
        value = float(value)
        if not math.isfinite(value):
            pixels.append(0)
        elif span == 0:
            pixels.append(255)
        else:
            pixels.append(max(0, min(255, round((value - lo) * 255.0 / span))))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"P5\n{msg.width} {msg.height}\n255\n".encode() + pixels)
    return {"encoding": str(msg.encoding), "width": int(msg.width), "height": int(msg.height),
            "min": lo, "max": hi, "units": "metres" if msg.encoding == "32FC1"
            else "millimetres"}


def _print_camera(name: str, rows: list[dict]) -> None:
    values = " ".join(f'{row["name"]}={row["actual"]:.6f}' for row in rows)
    print(f"## camera {name} {values} match={str(all(row['pass'] for row in rows)).lower()}")
    for row in rows:
        suffix = ""
        if "bag_principal_offset_px" in row:
            suffix = f" bag_principal_offset_px={row['bag_principal_offset_px']:.6f}"
        print(f"## camera {name} {row['name']}: expected={row['expected']:.6f} "
              f"actual={row['actual']:.6f} delta_px={row['delta']:.6f} pass={row['pass']}"
              f"{suffix}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=45.0)
    parser.add_argument("--focal-tolerance-px", type=float, default=1.0)
    parser.add_argument("--centre-tolerance-px", type=float, default=0.5)
    args = parser.parse_args(argv)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    from lp_sim.sensor_profile import build_profile

    profile = build_profile()
    required = {}

    class Collector(Node):
        def __init__(self):
            super().__init__("lp_ros_sensor_check")
            qos = qos_profile_sensor_data
            self.create_subscription(Image, profile["rgb"]["topic"],
                                     lambda msg: required.setdefault("rgb_frame", msg), qos)
            self.create_subscription(CameraInfo, profile["rgb"]["info_topic"],
                                     lambda msg: required.setdefault("rgb_info", msg), qos)
            self.create_subscription(Image, profile["depth"]["topic"],
                                     lambda msg: required.setdefault("depth_frame", msg), qos)
            self.create_subscription(CameraInfo, profile["depth"]["info_topic"],
                                     lambda msg: required.setdefault("depth_info", msg), qos)

    rclpy.init()
    node = Collector()
    deadline = time.monotonic() + args.timeout_s
    try:
        while len(required) < 4 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.25)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    missing = sorted({"rgb_frame", "rgb_info", "depth_frame", "depth_info"} - required.keys())
    if missing:
        print(f"## sensor evidence ERROR missing={','.join(missing)}")
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb_frame(required["rgb_frame"], args.out / "rgb_ros.ppm")
    depth_meta = save_depth_frame(required["depth_frame"], args.out / "depth_ros.pgm")
    (args.out / "depth_ros.json").write_text(
        json.dumps(depth_meta, indent=2, sort_keys=True) + "\n"
    )
    print(f"## depth encoding={depth_meta['encoding']} units={depth_meta['units']} "
          f"min={depth_meta['min']:.6f} max={depth_meta['max']:.6f}")

    passed = True
    all_results = {}
    for name in ("rgb", "depth"):
        frame = required[f"{name}_frame"]
        info = required[f"{name}_info"]
        dimensions = compare_dimensions(frame, info)
        print(f"## camera {name} dimensions frame={dimensions['frame']} "
              f"camera_info={dimensions['camera_info']} pass={dimensions['pass']}")
        passed = passed and dimensions["pass"]
        actual = intrinsics_from_camera_info(info)
        rows = compare_intrinsics(
            actual, profile[name]["intrinsics"], frame.width, frame.height,
            args.focal_tolerance_px, args.centre_tolerance_px,
        )
        all_results[name] = rows
        _print_camera(name, rows)
        passed = passed and all(row["pass"] for row in rows)
    (args.out / "camera_intrinsics.json").write_text(
        json.dumps({"focal_tolerance_px": args.focal_tolerance_px,
                    "centre_tolerance_px": args.centre_tolerance_px,
                    "results": all_results},
                   indent=2, sort_keys=True) + "\n"
    )
    print(f"## sensor evidence rgb={args.out / 'rgb_ros.ppm'} depth={args.out / 'depth_ros.pgm'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
