"""Camera-view coverage and safe 360-degree goal look-around state."""
from __future__ import annotations

import math
import time
from typing import Iterable

from lp_mapping.grid import FREE, OCCUPIED, Cell


class CameraCoverage:
    """Track known occupied cells that entered a forward camera frustum."""

    def __init__(
        self,
        grid,
        *,
        max_range_m: float = 6.0,
        min_visible_range_m: float = 0.3,
    ) -> None:
        self.grid = grid
        self.max_range_m = float(max_range_m)
        self.min_visible_range_m = float(min_visible_range_m)
        self.viewed: set[tuple[int, int]] = set()
        self.obstacles: set[tuple[int, int]] = set()

    def _visible_obstacles(self, pose: tuple[float, float, float], half_fov_rad: float):
        x, y, yaw = pose
        for col, row in self.obstacles:
                point = self.grid.cell_to_world(Cell(col, row))
                dx, dy = point[0] - x, point[1] - y
                distance = math.hypot(dx, dy)
                if not self.min_visible_range_m <= distance <= self.max_range_m:
                    continue
                error = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
                if abs(error) <= half_fov_rad and self._line_of_sight((x, y), point):
                    yield col, row

    def _line_of_sight(self, start, goal) -> bool:
        start_cell = self.grid.world_to_cell(*start)
        goal_cell = self.grid.world_to_cell(*goal)
        if start_cell is None or goal_cell is None:
            return False
        for cell in self.grid._ray(start_cell, goal_cell):
            if cell == goal_cell:
                continue
            if self.grid.data[cell.y, cell.x] == OCCUPIED:
                return False
        return True

    def observe(
        self,
        pose: tuple[float, float, float],
        horizontal_fov_rad: float,
        half_fov_rad_unused: float | None = None,
        *unused,
    ) -> None:
        self.obstacles = {
            (col, row)
            for row in range(self.grid.height)
            for col in range(self.grid.width)
            if self.grid.data[row, col] == OCCUPIED
        }
        self.viewed.update(self._visible_obstacles(pose, horizontal_fov_rad / 2.0))

    def gain_at(self, pose: tuple[float, float, float]) -> int:
        """Count currently-unseen obstacle cells within the 6 m view cone."""
        if not self.obstacles:
            self.obstacles = {
                (col, row)
                for row in range(self.grid.height)
                for col in range(self.grid.width)
                if self.grid.data[row, col] == OCCUPIED
            }
        return sum(
            cell not in self.viewed
            for cell in self._visible_obstacles(pose, math.radians(45.0))
        )

    def report(self) -> dict[str, float | int]:
        known_obstacles = self.obstacles
        viewed = len(self.viewed & known_obstacles)
        return {
            "camera_viewed_obstacle_cells": viewed,
            "camera_obstacle_cells": len(known_obstacles),
            "camera_view_coverage_pct": (
                100.0 * viewed / len(known_obstacles) if known_obstacles else 0.0
            ),
        }


class LookAround:
    """Produce a bounded full turn in place, split into eight goal sectors."""

    def __init__(self, *, sector_s: float = 1.65, angular_speed: float = 0.5):
        self.sector_s = float(sector_s)
        self.angular_speed = float(angular_speed)
        self.started: float | None = None
        self.completed = False

    def reset(self) -> None:
        self.started = None
        self.completed = False

    def command(
        self, *, at_goal, now: float | None = None
    ) -> tuple[float, float, float] | None:
        del at_goal
        now = time.monotonic() if now is None else float(now)
        if self.started is None:
            self.started = now
        if self.completed or now - self.started + 1e-9 >= 8 * self.sector_s:
            self.completed = True
            return None
        return 0.0, 0.0, self.angular_speed
