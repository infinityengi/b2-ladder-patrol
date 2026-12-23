import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping import pose_history  # noqa: E402
from lp_mapping.pose_history import PoseHistory  # noqa: E402


def test_interpolates_position_and_unwraps_yaw():
    history = PoseHistory()
    history.add(1.0, (0.0, 0.0, math.pi - 0.1))
    history.add(2.0, (2.0, 4.0, -math.pi + 0.1))
    x, y, yaw = history.at(1.5)
    assert (x, y) == (1.0, 2.0)
    assert abs(abs(yaw) - math.pi) < 1e-9


def test_refuses_stamps_outside_the_buffer_and_drops_stale_samples():
    history = PoseHistory(max_samples=3, tolerance_s=0.1)
    for index in range(5):
        history.add(float(index), (float(index), 0.0, 0.0))
    history.add(2.0, (99.0, 0.0, 0.0))  # out of order: ignored
    assert len(history) == 3
    assert history.at(1.5) is None  # fell off the front
    assert history.at(2.5) == (2.5, 0.0, 0.0)
    assert history.at(4.05) == (4.0, 0.0, 0.0)  # inside tolerance: clamped
    assert history.at(4.5) is None


def test_transform_history_returns_nearest_production_frame_transform():
    history = pose_history.TransformHistory(tolerance_s=0.1)
    first, second = np.eye(4), np.eye(4)
    first[0, 3] = 1.0
    second[0, 3] = 2.0
    history.add(10.0, first)
    history.add(10.1, second)

    assert np.array_equal(history.at(10.049), first)
    assert np.array_equal(history.at(10.051), second)
    assert np.array_equal(history.at(10.19), second)
    assert history.at(10.21) is None
