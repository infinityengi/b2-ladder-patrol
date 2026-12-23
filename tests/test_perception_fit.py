import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_perception.fit import fit_oriented_box  # noqa: E402


def _box_points(yaw: float) -> np.ndarray:
    local = np.array(
        [
            [-0.75, -0.25, -0.5],
            [0.75, -0.25, -0.5],
            [0.75, 0.25, -0.5],
            [-0.75, 0.25, -0.5],
            [-0.75, -0.25, 0.5],
            [0.75, -0.25, 0.5],
            [0.75, 0.25, 0.5],
            [-0.75, 0.25, 0.5],
        ]
    )
    rotation = np.array(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    )
    local[:, :2] = local[:, :2] @ rotation.T
    return local + np.array([4.0, -3.0, 1.0])


def test_fit_recovers_oriented_box_pose_footprint_and_dimensions():
    yaw = math.radians(35)
    fitted = fit_oriented_box(_box_points(yaw))

    expected_axis = abs((fitted.pose.yaw - yaw + math.pi / 2) % math.pi - math.pi / 2)
    assert expected_axis < 1e-6
    assert fitted.pose.x == 4.0
    assert fitted.pose.y == -3.0
    assert fitted.pose.z == 1.0
    assert np.allclose(fitted.dimensions, (1.5, 0.5, 1.0))
    assert np.allclose(fitted.footprint.shape, (4, 2))

    center = fitted.footprint.mean(axis=0)
    assert np.allclose(center, (4.0, -3.0))
    assert np.allclose(
        sorted(np.linalg.norm(fitted.footprint - center, axis=1)),
        sorted([math.hypot(0.75, 0.25)] * 4),
    )


def test_fit_rejects_non_finite_or_insufficient_points():
    for points in (np.empty((0, 3)), np.ones((2, 3)), [[0.0, 0.0, math.nan]] * 3):
        try:
            fit_oriented_box(points)
        except ValueError as error:
            assert "point" in str(error).lower()
        else:
            raise AssertionError("invalid point cloud was accepted")
