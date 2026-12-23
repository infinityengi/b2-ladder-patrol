"""Time-stamped planar pose buffer so slow sensor frames use the pose they were taken at.

The simulator publishes odometry at a high rate, but the single-threaded explorer can process
it seconds late.  Using "the latest pose" for a camera frame then smears every world point by
the motion in between (a 0.5 rad/s look-around turns that into metres at 4 m range).  The buffer
is keyed by message header stamps, so lag in the Python callback queue does not matter.
"""
from __future__ import annotations

import bisect
import math
import threading

import numpy as np


class PoseHistory:
    """Thread-safe (stamp, x, y, yaw) history with linear interpolation (yaw unwrapped)."""

    def __init__(self, max_samples: int = 20000, tolerance_s: float = 0.15):
        self.max_samples = int(max_samples)
        self.tolerance_s = float(tolerance_s)
        self._times: list[float] = []
        self._poses: list[tuple[float, float, float]] = []
        self._lock = threading.Lock()

    def add(self, stamp_s: float, pose) -> None:
        stamp = float(stamp_s)
        value = (float(pose[0]), float(pose[1]), float(pose[2]))
        with self._lock:
            if self._times and stamp <= self._times[-1]:
                return  # out-of-order or duplicate sample
            self._times.append(stamp)
            self._poses.append(value)
            if len(self._times) > self.max_samples:
                del self._times[: len(self._times) - self.max_samples]
                del self._poses[: len(self._poses) - self.max_samples]

    def __len__(self) -> int:
        with self._lock:
            return len(self._times)

    @property
    def latest_stamp(self) -> float | None:
        with self._lock:
            return self._times[-1] if self._times else None

    def at(self, stamp_s: float) -> tuple[float, float, float] | None:
        """Pose at ``stamp_s``; ``None`` if the buffer does not cover it (within tolerance)."""

        stamp = float(stamp_s)
        with self._lock:
            if not self._times:
                return None
            if stamp < self._times[0] - self.tolerance_s or stamp > self._times[-1] + self.tolerance_s:
                return None
            if stamp <= self._times[0]:
                return self._poses[0]
            if stamp >= self._times[-1]:
                return self._poses[-1]
            index = bisect.bisect_right(self._times, stamp)
            t0, t1 = self._times[index - 1], self._times[index]
            p0, p1 = self._poses[index - 1], self._poses[index]
        fraction = (stamp - t0) / (t1 - t0) if t1 > t0 else 0.0
        delta_yaw = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
        return (
            p0[0] + fraction * (p1[0] - p0[0]),
            p0[1] + fraction * (p1[1] - p0[1]),
            p0[2] + fraction * delta_yaw,
        )


class TransformHistory:
    """Bounded history of rigid 4x4 transforms keyed by sensor stamp."""

    def __init__(self, max_samples: int = 20000, tolerance_s: float = 0.15):
        self.max_samples = int(max_samples)
        self.tolerance_s = float(tolerance_s)
        self._times: list[float] = []
        self._transforms: list[np.ndarray] = []
        self._lock = threading.Lock()

    def add(self, stamp_s: float, transform) -> None:
        stamp = float(stamp_s)
        value = np.asarray(transform, dtype=float)
        if value.shape != (4, 4) or not np.isfinite(value).all():
            raise ValueError("transform must be a finite 4x4 matrix")
        with self._lock:
            if self._times and stamp <= self._times[-1]:
                return
            self._times.append(stamp)
            self._transforms.append(value.copy())
            if len(self._times) > self.max_samples:
                del self._times[: len(self._times) - self.max_samples]
                del self._transforms[: len(self._transforms) - self.max_samples]

    def at(self, stamp_s: float) -> np.ndarray | None:
        """Return the closest transform, or ``None`` beyond the stamp tolerance."""

        stamp = float(stamp_s)
        with self._lock:
            if not self._times:
                return None
            index = bisect.bisect_left(self._times, stamp)
            candidates = range(
                max(0, index - 1), min(len(self._times), index + 1)
            )
            nearest = min(candidates, key=lambda item: abs(self._times[item] - stamp))
            if abs(self._times[nearest] - stamp) > self.tolerance_s:
                return None
            return self._transforms[nearest].copy()
