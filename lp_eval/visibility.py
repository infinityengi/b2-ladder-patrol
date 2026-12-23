"""CPU diagnosis of whether GT ladder geometry entered an RGB camera frustum."""
from __future__ import annotations

import math
from typing import Iterable


def visible_world_points(
    points: Iterable[tuple[float, float, float]],
    robot_pose: tuple[float, float, float],
    *,
    camera_z: float,
    camera_forward: float,
    camera_K: tuple[float, float, float, float],
    width: int,
    height: int,
    max_range_m: float = 6.0,
) -> list[tuple[float, float, float]]:
    """Project world points into a level, forward-looking RGB camera."""

    x, y, yaw = robot_pose
    fx, fy, cx, cy = camera_K
    camera_x = x + camera_forward * math.cos(yaw)
    camera_y = y + camera_forward * math.sin(yaw)
    visible: list[tuple[float, float, float]] = []
    cosine, sine = math.cos(yaw), math.sin(yaw)
    for point in points:
        wx, wy, wz = (float(value) for value in point)
        dx, dy = wx - camera_x, wy - camera_y
        body_x = cosine * dx + sine * dy
        body_y = -sine * dx + cosine * dy
        optical_z, optical_x, optical_y = body_x, -body_y, -(wz - camera_z)
        if optical_z <= 0.0 or optical_z > max_range_m:
            continue
        u = fx * optical_x / optical_z + cx
        v = fy * optical_y / optical_z + cy
        if 0.0 <= u < width and 0.0 <= v < height:
            visible.append((wx, wy, wz))
    return visible


class CameraDiagnosis:
    """Accumulate per-ladder frustum evidence from trajectory samples."""

    def __init__(
        self,
        ground_truth: dict,
        camera_K: tuple[float, float, float, float],
        width: int,
        height: int,
        *,
        camera_forward: float,
        camera_z: float,
        max_range_m: float = 6.0,
        min_visible_points: int = 2,
    ) -> None:
        self.ground_truth = ground_truth
        self.camera_K = camera_K
        self.width = width
        self.height = height
        self.camera_forward = camera_forward
        self.camera_z = camera_z
        self.max_range_m = max_range_m
        self.min_visible_points = min_visible_points
        self.observations = {
            ladder["gt_id"]: {
                "type": ladder["type"],
                "visible": False,
                "visible_samples": 0,
                "visible_points_max": 0,
                "closest_visible_m": None,
            }
            for ladder in ground_truth.get("ladders", [])
        }

    @staticmethod
    def _wall_clear(point: tuple[float, float], world_size: tuple[float, float]) -> bool:
        width, depth = world_size
        return (
            -width / 2 <= point[0] <= width / 2
            and -depth / 2 <= point[1] <= depth / 2
        )

    def observe(self, robot_poses: Iterable[tuple[float, float, float]]) -> None:
        world_size = tuple(self.ground_truth["size"])
        for pose in robot_poses:
            for ladder in self.ground_truth.get("ladders", []):
                points = [
                    (point[0], point[1], z)
                    for point in ladder["footprint"]
                    for z in (0.1, float(ladder["height_m"]))
                ]
                visible = visible_world_points(
                    points,
                    pose,
                    camera_z=self.camera_z,
                    camera_forward=self.camera_forward,
                    camera_K=self.camera_K,
                    width=self.width,
                    height=self.height,
                    max_range_m=self.max_range_m,
                )
                visible = [point for point in visible if self._wall_clear(point[:2], world_size)]
                if len(visible) < self.min_visible_points:
                    continue
                row = self.observations[ladder["gt_id"]]
                row["visible"] = True
                row["visible_samples"] += 1
                row["visible_points_max"] = max(row["visible_points_max"], len(visible))
                distance = min(
                    math.hypot(point[0] - pose[0], point[1] - pose[1])
                    for point in visible
                )
                if row["closest_visible_m"] is None or distance < row["closest_visible_m"]:
                    row["closest_visible_m"] = round(distance, 3)

    def report(self) -> dict:
        return self.observations
