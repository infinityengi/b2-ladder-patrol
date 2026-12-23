"""Dependency-light 3D oriented-box fitting for segmented point clouds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose3:
    x: float
    y: float
    z: float
    yaw: float


@dataclass(frozen=True)
class OrientedBox:
    pose: Pose3
    dimensions: tuple[float, float, float]
    footprint: np.ndarray


def _clean_points(points) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1:] != (3,) or len(array) < 3:
        raise ValueError("points must contain at least 3 finite XYZ points")
    if not np.isfinite(array).all():
        raise ValueError("points must contain only finite XYZ values")
    return array


def fit_oriented_box(points) -> OrientedBox:
    """Fit a PCA-aligned box to XYZ points; return length, width, height."""

    array = _clean_points(points)
    xy = array[:, :2]
    center_xy = xy.mean(axis=0)
    centered = xy - center_xy
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    long_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    norm = float(np.linalg.norm(long_axis))
    if norm == 0.0:
        raise ValueError("point cloud has no finite XY orientation")
    long_axis /= norm
    short_axis = np.array([-long_axis[1], long_axis[0]])
    projections = centered @ np.column_stack((long_axis, short_axis))
    minimum = projections.min(axis=0)
    maximum = projections.max(axis=0)
    dimensions_xy = maximum - minimum
    box_center_local = (minimum + maximum) / 2
    box_center_xy = center_xy + np.column_stack((long_axis, short_axis)) @ box_center_local

    half_length, half_width = dimensions_xy / 2
    corners_local = np.array(
        [
            [-half_length, -half_width],
            [half_length, -half_width],
            [half_length, half_width],
            [-half_length, half_width],
        ]
    )
    footprint = box_center_xy + corners_local @ np.column_stack(
        (long_axis, short_axis)
    ).T
    z_min = float(array[:, 2].min())
    z_max = float(array[:, 2].max())
    yaw = float(np.arctan2(long_axis[1], long_axis[0]))
    return OrientedBox(
        pose=Pose3(
            x=float(box_center_xy[0]),
            y=float(box_center_xy[1]),
            z=(z_min + z_max) / 2,
            yaw=yaw,
        ),
        dimensions=(float(dimensions_xy[0]), float(dimensions_xy[1]), z_max - z_min),
        footprint=footprint,
    )
