"""Dependency-light sensor fusion for camera boxes and 3D points."""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from lp_perception.fit import OrientedBox, fit_oriented_box


def _clean_box(box, width: int, height: int) -> tuple[float, float, float, float] | None:
    if len(box) != 4:
        return None
    x0, y0, x1, y1 = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        return None
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(width), x1), min(float(height), y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def points_in_image_box(
    points_camera: np.ndarray,
    camera_K: np.ndarray,
    box_xyxy,
    *,
    image_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Select projected points in a box; without image_size, assume a centered principal point."""

    points = np.asarray(points_camera, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points must be an Nx3 camera-frame array")
    K = np.asarray(camera_K, dtype=float)
    if K.shape != (3, 3):
        raise ValueError("camera_K must be 3x3")
    clean = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0.0)]
    if not len(clean):
        return np.empty((0, 3), dtype=float)
    if image_size is None:
        width = max(1, int(round(2.0 * K[0, 2])))
        height = max(1, int(round(2.0 * K[1, 2])))
    else:
        width, height = (int(value) for value in image_size)
    bounds = _clean_box(box_xyxy, width, height)
    if bounds is None:
        return np.empty((0, 3), dtype=float)
    projected = (clean @ K.T) / clean[:, 2:3]
    x0, y0, x1, y1 = bounds
    selected = (
        (projected[:, 0] >= x0)
        & (projected[:, 0] < x1)
        & (projected[:, 1] >= y0)
        & (projected[:, 1] < y1)
    )
    return clean[selected]


def depth_points_in_box(
    depth: np.ndarray,
    box_xyxy,
    *,
    rgb_size: tuple[int, int],
    camera_K: np.ndarray,
    rgb_camera_K: np.ndarray | None = None,
    sample_step: int = 4,
    front_span_m: float = 0.6,
    front_filter: bool = True,
    min_depth_m: float = 0.1,
    max_depth_m: float = 10.0,
) -> np.ndarray:
    """Back-project valid depth points under an RGB detector box.

    Depth and colour are assumed to share a camera pose. If colour intrinsics
    are unavailable, image-size scaling is used. Keeping only the
    nearest compact layer by default preserves the previous wall/background
    behavior; observers can disable it to cluster separate range layers.
    """

    image = np.asarray(depth)
    if image.ndim != 2:
        raise ValueError("depth must be a 2D image")
    rgb_width, rgb_height = (int(value) for value in rgb_size)
    bounds = _clean_box(box_xyxy, rgb_width, rgb_height)
    if bounds is None:
        return np.empty((0, 3), dtype=float)
    K = np.asarray(camera_K, dtype=float)
    if K.shape != (3, 3):
        raise ValueError("camera_K must be 3x3")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if not np.isfinite((fx, fy, cx, cy)).all() or min(fx, fy) <= 0.0:
        raise ValueError("camera intrinsics must be finite with positive focal lengths")
    if rgb_camera_K is None:
        scale_x, scale_y = image.shape[1] / rgb_width, image.shape[0] / rgb_height
        offset_x, offset_y = 0.0, 0.0
        lower_bound = math.floor
    else:
        rgb_K = np.asarray(rgb_camera_K, dtype=float)
        if rgb_K.shape != (3, 3):
            raise ValueError("rgb_camera_K must be 3x3")
        rgb_fx, rgb_fy, rgb_cx, rgb_cy = (
            rgb_K[0, 0], rgb_K[1, 1], rgb_K[0, 2], rgb_K[1, 2]
        )
        if not np.isfinite((rgb_fx, rgb_fy, rgb_cx, rgb_cy)).all() or min(rgb_fx, rgb_fy) <= 0.0:
            raise ValueError("RGB intrinsics must be finite with positive focal lengths")
        scale_x, scale_y = fx / rgb_fx, fy / rgb_fy
        offset_x, offset_y = cx - rgb_cx * scale_x, cy - rgb_cy * scale_y
        lower_bound = math.ceil
    x0, y0, x1, y1 = (
        max(0, min(image.shape[1], lower_bound(bounds[0] * scale_x + offset_x))),
        max(0, min(image.shape[0], lower_bound(bounds[1] * scale_y + offset_y))),
        max(0, min(image.shape[1], math.ceil(bounds[2] * scale_x + offset_x))),
        max(0, min(image.shape[0], math.ceil(bounds[3] * scale_y + offset_y))),
    )
    values = np.asarray(image[y0:y1:sample_step, x0:x1:sample_step], dtype=float)
    valid_mask = np.isfinite(values) & (values > 0)
    # Isaac publishes 16UC1 millimetres; accept metre-valued float fixtures too.
    values_m = values * (0.001 if image.dtype == np.uint16 else 1.0)
    valid_mask &= (values_m >= min_depth_m) & (values_m <= max_depth_m)
    if not valid_mask.any():
        return np.empty((0, 3), dtype=float)
    if front_filter:
        nearest = float(np.percentile(values_m[valid_mask], 10.0))
        valid_mask &= values_m <= nearest + max(0.01, float(front_span_m))

    rows, columns = np.nonzero(valid_mask)
    rows = rows * max(1, int(sample_step)) + y0
    columns = columns * max(1, int(sample_step)) + x0
    z = values_m[valid_mask]
    return np.column_stack(((columns - cx) * z / fx, (rows - cy) * z / fy, z))


def front_surface_points(
    points_camera: np.ndarray, *, span_m: float = 1.2
) -> np.ndarray:
    """Keep the nearest compact depth layer and reject room/background returns."""

    points = np.asarray(points_camera, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points must be an Nx3 camera-frame array")
    clean = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0.0)]
    if not len(clean):
        return np.empty((0, 3), dtype=float)
    near = float(np.percentile(clean[:, 2], 10.0))
    return clean[clean[:, 2] <= near + max(0.01, float(span_m))]


def split_depth_clusters(
    points_camera: np.ndarray,
    *,
    min_gap_m: float = 0.75,
    min_points: int = 8,
) -> list[np.ndarray]:
    """Split camera points at substantial gaps in range, preserving near-to-far order."""

    points = np.asarray(points_camera, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points must be an Nx3 camera-frame array")
    clean = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0.0)]
    if min_gap_m <= 0.0:
        raise ValueError("min_gap_m must be positive")
    if min_points < 1:
        raise ValueError("min_points must be positive")
    if len(clean) < min_points:
        return [clean] if len(clean) else []
    order = np.argsort(clean[:, 2], kind="stable")
    ordered = clean[order]
    splits = np.flatnonzero(np.diff(ordered[:, 2]) >= float(min_gap_m)) + 1
    output = []
    for cluster in np.split(ordered, splits):
        if len(cluster) >= min_points:
            output.append(cluster)
    return output


def voxel_component_labels(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """Label XYZ points in 26-connected occupied voxels without allocating a dense grid."""

    cells, inverse = np.unique(
        np.floor(points / voxel_m).astype(np.int64), axis=0, return_inverse=True
    )
    labels = np.empty(len(cells), dtype=np.intp)
    pending_cells = {tuple(cell): index for index, cell in enumerate(cells.tolist())}
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx or dy or dz
    ]
    for label, cell in enumerate(map(tuple, cells.tolist())):
        index = pending_cells.pop(cell, None)
        if index is None:
            continue
        labels[index] = label
        stack = [cell]
        while stack:
            x, y, z = stack.pop()
            for dx, dy, dz in offsets:
                neighbour = (x + dx, y + dy, z + dz)
                index = pending_cells.pop(neighbour, None)
                if index is not None:
                    labels[index] = label
                    stack.append(neighbour)
    return labels[inverse]


def connected_xy_components(points: np.ndarray, radius_m: float = 0.18) -> list[np.ndarray]:
    """Group a point cloud into connected XY grid neighborhoods."""

    radius = max(0.01, float(radius_m))
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, point in enumerate(np.floor(np.asarray(points)[:, :2] / radius).astype(np.int64)):
        buckets.setdefault(tuple(point), []).append(index)
    remaining = set(buckets)
    components = []
    while remaining:
        pending = [remaining.pop()]
        component = []
        while pending:
            cell = pending.pop()
            component.extend(buckets[cell])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbour = (cell[0] + dx, cell[1] + dy)
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        pending.append(neighbour)
        components.append(np.asarray(points)[component])
    return components


def has_sensor_ladder_evidence(
    depth_points_world: np.ndarray,
    lidar_points_world: np.ndarray,
    *,
    min_rail_height_m: float = 0.8,
    min_lidar_points: int = 8,
    correspondence_m: float = 0.18,
) -> bool:
    """Require two vertical depth rail columns corroborated by nearby lidar returns."""

    depth = np.asarray(depth_points_world, dtype=float)
    lidar = np.asarray(lidar_points_world, dtype=float)
    for points in (depth, lidar):
        if points.ndim != 2 or points.shape[1:] != (3,):
            raise ValueError("sensor points must be Nx3 arrays")
    depth = depth[np.isfinite(depth).all(axis=1)]
    lidar = lidar[np.isfinite(lidar).all(axis=1)]
    if len(depth) < 8 or len(lidar) < min_lidar_points:
        return False

    height = float(np.ptp(depth[:, 2]))
    if height < min_rail_height_m:
        return False
    columns = [
        component
        for component in connected_xy_components(depth)
        if len(component) >= 3
        and float(np.ptp(component[:, 2])) >= min_rail_height_m
    ]
    if len(columns) < 2:
        return False
    centres = [np.median(component[:, :2], axis=0) for component in columns]
    pairs = [
        (i, j) for i in range(len(columns)) for j in range(i + 1, len(columns))
        if 0.2 <= np.linalg.norm(centres[i] - centres[j]) <= 1.2
    ]
    if not pairs:
        return False

    def cells(points):
        return set(map(tuple, np.floor(points / correspondence_m).astype(np.int64).tolist()))

    lidar_cells = cells(lidar)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    support = {}
    for i in {index for pair in pairs for index in pair}:
        depth_cells = cells(columns[i])
        support[i] = {
            (x, y, z) for x, y, z in lidar_cells
            if any((x + dx, y + dy, z + dz) in depth_cells for dx, dy, dz in offsets)
        }
    for left, right in pairs:
        # A shared hit between close rails cannot independently support either rail.
        left_only = support[left] - support[right]
        right_only = support[right] - support[left]
        if len({z for _, _, z in left_only}) >= 2 and len({z for _, _, z in right_only}) >= 2:
            return True
    return False


def object_point_sets(
    lidar_points: np.ndarray,
    depth_points: np.ndarray,
    *,
    min_points: int = 8,
) -> list[tuple[np.ndarray, str]]:
    """Return independent sensor fits in stable order for unbiased fusion."""

    depth = np.asarray(depth_points, dtype=float)
    lidar = np.asarray(lidar_points, dtype=float)
    output = []
    if len(lidar) >= min_points:
        output.append((lidar, "lidar"))
    if len(depth) >= min_points:
        output.append((depth, "depth"))
    return output


def base_pin_from_points(world_points: np.ndarray, *, height_quantile: float = 30.0) -> np.ndarray:
    """Estimate a ladder's ground pin from its low 3D returns."""

    points = np.asarray(world_points, dtype=float)
    clean = points[np.isfinite(points).all(axis=1)]
    if not len(clean):
        raise ValueError("world points must contain finite XYZ values")
    cutoff = float(np.percentile(clean[:, 2], height_quantile))
    low = clean[clean[:, 2] <= cutoff]
    return np.asarray(low[:, :2].mean(axis=0), dtype=float)


def fit_detection(
    detection: dict[str, Any],
    lidar_points_camera: np.ndarray,
    camera_K: np.ndarray,
    depth_points: np.ndarray | None = None,
    *,
    min_points: int = 8,
    max_depth_m: float = 10.0,
) -> OrientedBox | None:
    """Fit an oriented box from in-box lidar and optional depth points."""

    box = detection.get("box_xyxy")
    if box is None:
        return None
    lidar = points_in_image_box(lidar_points_camera, camera_K, box)
    arrays = [lidar] if len(lidar) else []
    if depth_points is not None and len(depth_points):
        depth_selected = np.asarray(depth_points, dtype=float)
        if depth_selected.ndim != 2 or depth_selected.shape[1:] != (3,):
            raise ValueError("depth points must be Nx3")
        finite = depth_selected[
            np.isfinite(depth_selected).all(axis=1)
            & (depth_selected[:, 2] > 0.0)
            & (depth_selected[:, 2] <= max_depth_m)
        ]
        if len(finite):
            arrays.append(finite)
    if not arrays:
        return None
    points = np.concatenate(arrays)
    if len(points) < min_points:
        return None
    fitted = fit_oriented_box(points)
    if fitted.dimensions[2] < 0.5:
        return None
    return fitted


def decode_image(data, width: int, height: int, encoding: str) -> np.ndarray:
    """Decode the ROS sensor image encodings used by the B2 simulation."""

    raw = bytes(data)
    if encoding == "rgb8":
        image = np.frombuffer(raw, dtype=np.uint8).copy().reshape(height, width, 3)
        return image
    if encoding == "rgba8":
        return np.frombuffer(raw, dtype=np.uint8).copy().reshape(height, width, 4)[..., :3]
    if encoding == "bgr8":
        return np.frombuffer(raw, dtype=np.uint8).copy().reshape(height, width, 3)[..., ::-1]
    if encoding == "16UC1":
        return np.frombuffer(raw, dtype=np.uint16).copy().reshape(height, width)
    if encoding == "32FC1":
        return np.frombuffer(raw, dtype="<f4").copy().reshape(height, width)
    raise ValueError(f"unsupported image encoding {encoding!r}")


def save_rgb_png(path: str | Path, rgb: np.ndarray) -> None:
    """Write an RGB uint8 frame without OpenCV/Pillow dependencies."""

    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rgb must be HxWx3 uint8")

    rows = bytearray()
    for row in image:
        rows.append(0)
        rows.extend(row.tobytes())

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    height, width = image.shape[:2]
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(rows), 6))
        + chunk(b"IEND", b"")
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(png)
