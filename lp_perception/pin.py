"""Ladder pin estimators over world-frame points (no ground truth at runtime).

Definition (matches ``lp_sim.gt_export``): the ground-truth ladder pose is the ladder origin, which
is the XY of the *top* of the ladder: the wall/support contact for leaning and extension ladders
and the apex centre for A-frames and platform ladders.  The feet are up to ``foot_offset`` metres
away, so a pin taken from the low points of a view is biased by up to half a metre or more.
"""
from __future__ import annotations

import numpy as np

from lp_perception.pipeline import connected_xy_components

METHODS = ("top", "low", "centre")
DENSE_LIDAR_POINTS = 128


def _finite(points) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("points must be Nx3")
    return array[np.isfinite(array).all(axis=1)]


def estimate_pin(
    points,
    method: str = "top",
    *,
    top_band_m: float = 0.35,
    top_quantile: float = 97.0,
    base_z: float = 0.0,
) -> tuple[float, float]:
    """XY candidate from observed world points.

    A ``top`` result is provisional.  Point-count selection can be biased by
    dense lower returns or clustered high returns, so callers must not publish
    it as a certified top without separate evidence.
    """

    cloud = _finite(points)
    if not len(cloud):
        raise ValueError("no finite points")
    if top_band_m <= 0.0:
        raise ValueError("top_band_m must be positive")
    if method == "low":
        cutoff = np.percentile(cloud[:, 2], 30.0)
        chosen = cloud[cloud[:, 2] <= cutoff]
    elif method == "centre":
        chosen = cloud
    elif method == "top":
        reference = np.percentile(cloud[:, 2], top_quantile)
        chosen = cloud[cloud[:, 2] >= reference - top_band_m]
    else:
        raise ValueError(f"unknown pin method {method!r}")
    return float(np.median(chosen[:, 0])), float(np.median(chosen[:, 1]))


def estimate_consensus_top_pin(
    view_points,
    *,
    cell_m: float = 0.2,
) -> tuple[float, float] | None:
    """Return a top pin supported by at least two distinct sensor views.

    Point count is not independent evidence: repeated samples or a clustered
    return can be numerous but still represent one erroneous observation.  The
    caller supplies one cloud per distinct robot viewpoint.  No expected
    ladder height is used, so a single partial or truncated view is reported
    as unsupported.
    """

    if cell_m <= 0.0:
        raise ValueError("cell_m must be positive")
    estimates = []
    for points in view_points:
        cloud = _finite(points)
        if len(cloud) < 3:
            continue
        estimates.append(estimate_rail_top_pin(cloud) or estimate_pin(cloud, "top"))
    if len(estimates) < 2:
        return None

    supported = []
    for x, y in estimates:
        nearby = [
            estimate
            for estimate in estimates
            if np.hypot(estimate[0] - x, estimate[1] - y) <= 1.5 * cell_m
        ]
        supported.append((len(nearby), np.asarray(nearby)))
    supported.sort(key=lambda item: item[0], reverse=True)
    count, values = supported[0]
    if count < 2:
        return None
    return float(np.median(values[:, 0])), float(np.median(values[:, 1]))


def estimate_rail_top_pin(
    points,
    *,
    min_rail_span_m: float = 0.2,
    min_rail_width_m: float = 0.2,
    max_rail_width_m: float = 1.2,
    top_band_m: float = 0.12,
) -> tuple[float, float] | None:
    """Estimate the top midpoint from two independently visible vertical rails."""

    cloud = _finite(points)
    if len(cloud) < 6:
        return None
    if float(np.ptp(cloud[:, 2])) < min_rail_span_m:
        return None

    components = [
        values
        for values in connected_xy_components(cloud)
        if len(values) >= 3 and np.ptp(values[:, 2]) >= min_rail_span_m
    ]
    if len(components) < 2:
        return None

    tips = []
    for first in range(len(components)):
        for second in range(first + 1, len(components)):
            left, right = components[first], components[second]
            separation = float(
                np.linalg.norm(
                    np.median(left[:, :2], axis=0) - np.median(right[:, :2], axis=0)
                )
            )
            if not min_rail_width_m <= separation <= max_rail_width_m:
                continue
            left_top = float(np.max(left[:, 2]))
            right_top = float(np.max(right[:, 2]))
            if abs(left_top - right_top) > 0.2:
                continue
            left_tip = left[left[:, 2] >= left_top - top_band_m]
            right_tip = right[right[:, 2] >= right_top - top_band_m]
            if len(left_tip) and len(right_tip):
                tips.append(
                    (
                        np.median(left_tip[:, :2], axis=0)
                        + np.median(right_tip[:, :2], axis=0)
                    )
                    / 2.0
                )
    if not tips:
        return None
    return float(tips[0][0]), float(tips[0][1])


def estimate_detection_pin(
    lidar_points,
    depth_points,
    method: str = "top",
) -> tuple[float, float]:
    """Prefer a dense lidar fit to depth samples when the latter include near-field outliers."""

    lidar = _finite(lidar_points)
    depth = _finite(depth_points)
    if len(lidar) >= DENSE_LIDAR_POINTS:
        return estimate_pin(lidar, method)
    combined = np.concatenate((lidar, depth), axis=0) if len(lidar) or len(depth) else lidar
    return estimate_pin(combined, method)
