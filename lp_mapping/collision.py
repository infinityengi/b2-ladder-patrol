"""Ground-truth clearance monitor for a robot moving in a simulated world."""
from __future__ import annotations

import math
from collections import deque

import ast
import re
from pathlib import Path

from lp_assets.primitives import corners, dist_point_rect, polys_overlap
from lp_mapping.grid import UNKNOWN, Cell


# Oriented B2 body footprint in the base frame (xmin, xmax, ymin, ymax), from the URDF at
# b2/models/robot/b2_description: trunk box 0.50 x 0.28, head box at x=+0.41 (to +0.43), tail box
# at x=-0.405 (to -0.4175), hip+thigh offsets put the legs at |y|=0.072+0.12=0.19; plus 0.05 m
# leg/foot margin on every side.
FOOTPRINT_MARGIN_M = 0.05
B2_BODY_FOOTPRINT = (
    -0.4175 - FOOTPRINT_MARGIN_M,
    0.43 + FOOTPRINT_MARGIN_M,
    -0.19 - FOOTPRINT_MARGIN_M,
    0.19 + FOOTPRINT_MARGIN_M,
)


def footprint_hits_world(world, point: tuple[float, float], yaw: float) -> bool:
    """True when the oriented body footprint overlaps a GT obstacle or leaves the room."""
    body = corners(B2_BODY_FOOTPRINT, point[0], point[1], yaw)
    half_w, half_d = world.size[0] / 2.0, world.size[1] / 2.0
    if any(abs(x) > half_w or abs(y) > half_d for x, y in body):
        return True
    for item in [*world.ladders, *world.props]:
        if hasattr(item, "footprint") and polys_overlap(
            body, corners(item.footprint, item.x, item.y, item.yaw)
        ):
            return True
    return False


class CollisionMonitor:
    """Count entries into contact, not every sampled control tick."""

    def __init__(self, world, robot_radius_m: float):
        self.world = world
        self.robot_radius_m = float(robot_radius_m)
        self.collisions = 0  # entries into the robot_radius disc: a near-miss proxy, not contact
        self.in_collision = False
        self.footprint_collisions = 0  # entries into real body-footprint contact
        self.in_footprint_contact = False
        self.last_min_clearance_m = math.inf
        self.min_observed_clearance_m = math.inf

    def minimum_clearance(self, point: tuple[float, float]) -> float:
        x, y = point
        width, depth = self.world.size
        clearances = [
            width / 2.0 - abs(x),
            depth / 2.0 - abs(y),
        ]
        for item in [*self.world.ladders, *self.world.props]:
            clearances.append(
                dist_point_rect(x, y, item.footprint, item.x, item.y, item.yaw)
                if hasattr(item, "footprint")
                else math.inf
            )
        return min(clearances)

    @property
    def near_misses_disc(self) -> int:
        return self.collisions

    def observe(self, point: tuple[float, float], yaw: float | None = None) -> int:
        """Observe a simulated base pose and return the cumulative contact count."""
        self.last_min_clearance_m = self.minimum_clearance(point)
        self.min_observed_clearance_m = min(
            self.min_observed_clearance_m, self.last_min_clearance_m
        )
        colliding = self.last_min_clearance_m < self.robot_radius_m
        if colliding and not self.in_collision:
            self.collisions += 1
        self.in_collision = colliding
        if yaw is not None:
            contact = footprint_hits_world(self.world, point, yaw)
            if contact and not self.in_footprint_contact:
                self.footprint_collisions += 1
            self.in_footprint_contact = contact
        return self.collisions


def first_blocked_point(
    monitor: CollisionMonitor,
    start: tuple[float, float],
    goal: tuple[float, float],
    sample_step_m: float,
    required_m: float | None = None,
) -> tuple[float, float] | None:
    """Return the first segment point below the monitor's required GT clearance."""
    required = monitor.robot_radius_m if required_m is None else float(required_m)
    distance = math.dist(start, goal)
    steps = max(1, int(math.ceil(distance / max(float(sample_step_m), 1e-6))))
    for index in range(steps + 1):
        fraction = index / steps
        point = (
            start[0] + fraction * (goal[0] - start[0]),
            start[1] + fraction * (goal[1] - start[1]),
        )
        if monitor.minimum_clearance(point) < required:
            return point
    return None


def reachable_zone_stats(grid, world, robot_radius_m: float) -> dict:
    """Coverage counts for the world-GT-connected robot-radius-clear zone."""
    monitor = CollisionMonitor(world, robot_radius_m)
    blocked = set()
    for row in range(grid.height):
        for column in range(grid.width):
            if monitor.minimum_clearance(grid.cell_to_world(Cell(column, row))) < robot_radius_m:
                blocked.add((column, row))
    start = grid.world_to_cell(world.spawn["x"], world.spawn["y"])
    if start is None or (start.x, start.y) in blocked:
        raise ValueError("world spawn is outside the clear reachable zone")
    queue = deque([start])
    reachable = {(start.x, start.y)}
    while queue:
        cell = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            key = (cell.x + dx, cell.y + dy)
            if (
                0 <= key[0] < grid.width
                and 0 <= key[1] < grid.height
                and key not in blocked
                and key not in reachable
            ):
                reachable.add(key)
                queue.append(Cell(*key))
    known = sum(int(grid.data[row, column]) != UNKNOWN for column, row in reachable)
    return {
        "known_cells": known,
        "reachable_cells": len(reachable),
        "coverage_pct": round(100.0 * known / len(reachable), 2) if reachable else 0.0,
    }


def reachable_zone_coverage(grid, world, robot_radius_m: float) -> float:
    """Percent of GT-reachable grid cells that the scan map has observed."""
    return reachable_zone_stats(grid, world, robot_radius_m)["coverage_pct"]


def recompute_from_telemetry(log_path, world, robot_radius_m: float = 0.5) -> dict:
    """Replay ``explore telemetry`` poses from a job log through the footprint and disc metrics."""
    monitor = CollisionMonitor(world, robot_radius_m)
    samples = 0
    for line in Path(log_path).read_text(errors="replace").splitlines():
        match = re.search(r"explore telemetry: (\{.*\})\s*$", line)
        if not match:
            continue
        try:
            pose = ast.literal_eval(match.group(1)).get("pose")
        except (ValueError, SyntaxError):
            continue
        if not pose:
            continue
        monitor.observe((float(pose[0]), float(pose[1])), float(pose[2]))
        samples += 1
    return {
        "samples": samples,
        "footprint_collisions": monitor.footprint_collisions,
        "near_misses_disc_0p5": monitor.near_misses_disc,
        "min_clearance_m": round(monitor.min_observed_clearance_m, 3)
        if math.isfinite(monitor.min_observed_clearance_m)
        else None,
    }
