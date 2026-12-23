"""Dependency-light 2D occupancy grid and frontier selection."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Iterable
import zlib

import numpy as np

from lp_mapping.io import atomic_replace

UNKNOWN = -1
FREE = 0
OCCUPIED = 100


@dataclass(frozen=True)
class Cell:
    x: int
    y: int


class OccupancyGrid2D:
    """Logically orthogonal 2D map populated from local-frame XYZ scans."""

    def __init__(
        self,
        size: tuple[float, float],
        resolution: float,
        origin: tuple[float, float],
        *,
        max_range_m: float = 5.0,
        min_z_m: float = 0.05,
        max_z_m: float = 3.0,
        terrain_model: str = "flat_floor",
        ground_z_m: float = 0.0,
        ground_tolerance_m: float = 0.05,
    ):
        width, height = float(size[0]), float(size[1])
        if width <= 0 or height <= 0 or resolution <= 0:
            raise ValueError("grid size and resolution must be positive")
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.width = int(math.ceil(width / self.resolution))
        self.height = int(math.ceil(height / self.resolution))
        self.max_range_m = float(max_range_m)
        self.min_z_m = float(min_z_m)
        self.max_z_m = float(max_z_m)
        if terrain_model != "flat_floor":
            raise ValueError("occupancy mapping currently supports only terrain_model='flat_floor'")
        self.terrain_model = str(terrain_model)
        self.ground_z_m = float(ground_z_m)
        if not math.isfinite(self.ground_z_m):
            raise ValueError("ground_z_m must be finite")
        self.ground_tolerance_m = float(ground_tolerance_m)
        self.data = np.full((self.height, self.width), UNKNOWN, dtype=np.int8)
        self.keepout: set[tuple[int, int]] = set()
        self.depth_obstacles: set[tuple[int, int]] = set()
        self.ladder_keepout: set[tuple[int, int]] = set()
        self.ladder_extents: dict[str, tuple[tuple[tuple[float, float], ...], float]] = {}
        self._ladder_center_masks: dict[float, np.ndarray] = {}
        self.ladder_keepout_stamps: dict[str, float] = {}

    def world_to_cell(self, x: float, y: float) -> Cell | None:
        column = int(math.floor((x - self.origin[0]) / self.resolution))
        row = int(math.floor((y - self.origin[1]) / self.resolution))
        if 0 <= column < self.width and 0 <= row < self.height:
            return Cell(column, row)
        return None

    def cell_to_world(self, cell: Cell | tuple[int, int]) -> tuple[float, float]:
        x, y = cell.x, cell.y  # type: ignore[union-attr]
        return (
            self.origin[0] + (x + 0.5) * self.resolution,
            self.origin[1] + (y + 0.5) * self.resolution,
        )

    def value_at(self, x: float, y: float) -> int:
        cell = self.world_to_cell(x, y)
        if cell is None:
            raise IndexError("point is outside occupancy grid")
        return int(self.data[cell.y, cell.x])

    def mark(self, x: float, y: float, value: int) -> bool:
        cell = self.world_to_cell(x, y)
        if cell is None:
            return False
        self.data[cell.y, cell.x] = value
        return True

    def mark_circle(self, center: tuple[float, float], radius: float, value: int) -> None:
        for y in range(self.height):
            for x in range(self.width):
                world = self.cell_to_world(Cell(x, y))
                if math.dist(world, center) <= radius:
                    self.data[y, x] = value

    def mark_rectangle(
        self, minimum: tuple[float, float], maximum: tuple[float, float], value: int
    ) -> None:
        for y in range(self.height):
            for x in range(self.width):
                world = self.cell_to_world(Cell(x, y))
                if minimum[0] <= world[0] <= maximum[0] and minimum[1] <= world[1] <= maximum[1]:
                    self.data[y, x] = value

    @staticmethod
    def _ray(start: Cell, end: Cell) -> Iterable[Cell]:
        """Yield a Bresenham line, including the two endpoints."""
        x0, y0 = start.x, start.y
        x1, y1 = end.x, end.y
        dx = abs(x1 - x0)
        sx = 1 if x0 < x1 else -1
        dy = -abs(y1 - y0)
        sy = 1 if y0 < y1 else -1
        error = dx + dy
        while True:
            yield Cell(x0, y0)
            if x0 == x1 and y0 == y1:
                return
            twice_error = 2 * error
            if twice_error >= dy:
                error += dy
                x0 += sx
            if twice_error <= dx:
                error += dx
                y0 += sy

    def integrate_scan(
        self,
        points_xyz: np.ndarray | Iterable[Iterable[float]],
        pose: tuple[float, float, float] | None = None,
        *,
        self_exclusion_m: float = 0.0,
        sensor_to_world: np.ndarray | None = None,
    ) -> int:
        """Integrate local-frame points, optionally transformed into the production map frame.

        Height is classified relative to the configured flat ground plane when
        ``sensor_to_world`` is supplied. Rays start at that transform's sensor origin.
        Ground returns carve free cells but never become occupied.
        """
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_xyz must be an Nx3 local-frame point array")
        if not np.isfinite(points).all():
            points = points[np.isfinite(points).all(axis=1)]
        integrated = 0
        hits: list[Cell] = []
        transform = None
        if sensor_to_world is not None:
            transform = np.asarray(sensor_to_world, dtype=float)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("sensor_to_world must be a finite 4x4 transform")
            homogeneous = np.column_stack((points, np.ones(len(points))))
            transformed = homogeneous @ transform.T
            world_points = transformed[:, :3]
            start_xy = transform[:2, 3]
        else:
            if pose is None:
                raise ValueError("pose is required when sensor_to_world is not supplied")
            world_points = np.empty((0, 3))
            start_xy = (pose[0], pose[1])
        start = self.world_to_cell(*start_xy)
        if start is None:
            return 0
        self.data[start.y, start.x] = FREE
        if pose is not None:
            cosine, sine = math.cos(pose[2]), math.sin(pose[2])
        for index, (local_x, local_y, local_z) in enumerate(points):
            if transform is None:
                assert pose is not None
                world_x = pose[0] + cosine * local_x - sine * local_y
                world_y = pose[1] + sine * local_x + cosine * local_y
                z = local_z
            else:
                world_x, world_y, z = world_points[index]
            distance = math.hypot(local_x, local_y)
            if distance < self_exclusion_m:
                continue
            height_above_ground = z - self.ground_z_m
            if (
                height_above_ground > self.max_z_m
                or height_above_ground < -self.ground_tolerance_m
            ):
                continue
            is_obstacle = height_above_ground >= self.min_z_m
            beyond_range = distance > self.max_range_m
            if beyond_range:  # carve free space up to the range limit only
                fraction = self.max_range_m / distance
                if transform is None:
                    world_x = pose[0] + fraction * (world_x - pose[0])
                    world_y = pose[1] + fraction * (world_y - pose[1])
                else:
                    sensor_origin = transform[:3, 3]
                    world_x = sensor_origin[0] + fraction * (world_x - sensor_origin[0])
                    world_y = sensor_origin[1] + fraction * (world_y - sensor_origin[1])
            end = self.world_to_cell(world_x, world_y)
            if end is None:
                continue
            line = list(self._ray(start, end))
            for ray_cell in line[1:] if beyond_range or not is_obstacle else line[1:-1]:
                # In-band rays clear stale hits. Ground rays may pass above a low
                # obstacle, so they reveal unknown floor without erasing measured hits.
                if is_obstacle or self.data[ray_cell.y, ray_cell.x] == UNKNOWN:
                    self.data[ray_cell.y, ray_cell.x] = FREE
            if not beyond_range and is_obstacle:
                hits.append(end)
            integrated += 1
        for end in hits:  # hits last so one scan's rays never erase its own returns
            self.data[end.y, end.x] = OCCUPIED
        return integrated

    def add_keepout(self, x: float, y: float) -> None:
        """Forbid driving through one cell (ground-truth guard) without faking an obstacle."""
        cell = self.world_to_cell(x, y)
        if cell is not None:
            self.keepout.add((cell.x, cell.y))

    def project_ladder_keepouts(self, records, *, stamp_s: float = 0.0) -> bool:
        """Update static world-frame registry extents, independent of raw occupancy."""
        if not math.isfinite(stamp_s):
            return False
        changed = False
        for record in records:
            if stamp_s <= self.ladder_keepout_stamps.get(record.tag, -math.inf):
                continue
            polygon = np.asarray(record.footprint, dtype=float)
            if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                    or not np.isfinite(polygon).all()):
                continue  # pins alone provide no stance geometry
            xy_covariance = np.asarray(record.covariance, dtype=float).reshape(4, 4)[:2, :2]
            uncertainty = math.sqrt(max(0.0, np.linalg.eigvalsh((xy_covariance + xy_covariance.T) / 2)[-1]))
            extent = (tuple(map(tuple, polygon)), uncertainty)
            changed |= self.ladder_extents.get(record.tag) != extent
            self.ladder_extents[record.tag] = extent
            self.ladder_keepout_stamps[record.tag] = stamp_s
        if changed:
            self._ladder_center_masks.clear()
            # Raster for diagnostics; motion checks the continuous polygon at the
            # requested safety radius instead of dilating already rasterized cells.
            y, x = np.where(self.ladder_blocked_centers(self.resolution / math.sqrt(2)))
            self.ladder_keepout = set(zip(x.tolist(), y.tolist()))
        return changed

    def ladder_blocked_at(self, points: np.ndarray, radius: float) -> np.ndarray:
        blocked = np.zeros(len(points), dtype=bool)
        for vertices, uncertainty in self.ladder_extents.values():
            polygon = np.asarray(vertices)
            pad = radius + uncertainty
            indices = np.flatnonzero(
                ~blocked & np.all(points >= polygon.min(axis=0) - pad, axis=-1)
                & np.all(points <= polygon.max(axis=0) + pad, axis=-1)
            )
            if not len(indices):
                continue
            xy = points[indices]
            inside = np.zeros(len(xy), dtype=bool)
            edge = inside.copy()
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                delta = b - a
                if delta[1] != 0:
                    inside ^= ((a[1] > xy[:, 1]) != (b[1] > xy[:, 1])) & (
                        xy[:, 0] < a[0] + (xy[:, 1] - a[1]) * delta[0] / delta[1]
                    )
                offset = xy - a
                length2 = delta @ delta
                if length2:
                    fraction = np.clip(np.sum(offset * delta, axis=1) / length2, 0, 1)
                    offset -= fraction[:, None] * delta
                edge |= np.sum(offset ** 2, axis=1) <= pad ** 2
            blocked[indices] |= inside | edge
        return blocked

    def ladder_blocked_centers(self, radius: float) -> np.ndarray:
        if radius not in self._ladder_center_masks:
            if not self.ladder_extents:
                self._ladder_center_masks[radius] = np.zeros_like(self.data, dtype=bool)
            else:
                y, x = np.indices(self.data.shape)
                centers = self.origin + (np.column_stack((x.ravel(), y.ravel())) + 0.5) * self.resolution
                self._ladder_center_masks[radius] = self.ladder_blocked_at(centers, radius).reshape(self.data.shape)
        return self._ladder_center_masks[radius]

    def integrate_depth_obstacles(self, xyz, *, sensor_origin, min_returns: int = 1) -> int:
        """Fuse low, above-ground depth endpoints, not floor/free-space rays.

        Only static, flat-ground mapping is supported. Preserve depth
        provenance separately so higher lidar rays cannot erase low hits.
        """
        points = np.asarray(xyz, dtype=float)
        origin = np.asarray(sensor_origin, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or origin.shape != (3,):
            raise ValueError("depth points and camera origin must be world-frame XYZ")
        if not np.isfinite(origin).all():
            raise ValueError("depth camera origin must be finite")
        height = points[:, 2] - self.ground_z_m
        distance = np.linalg.norm(points - origin, axis=1)
        valid = (np.isfinite(points).all(axis=1)
                 & (height >= max(0.02, self.min_z_m)) & (height <= min(0.25, self.max_z_m))
                 & (distance >= 0.1) & (distance <= self.max_range_m))
        xy = np.floor((points[valid, :2] - self.origin) / self.resolution).astype(int)
        cells, counts = np.unique(xy, axis=0, return_counts=True)
        before = len(self.depth_obstacles)
        self.depth_obstacles.update(
            (int(x), int(y)) for (x, y), count in zip(cells, counts)
            if count >= min_returns and 0 <= x < self.width and 0 <= y < self.height
        )
        return len(self.depth_obstacles) - before

    def depth_obstacle_mask(self) -> np.ndarray:
        blocked = np.zeros_like(self.data, dtype=bool)
        if self.depth_obstacles:
            x, y = zip(*self.depth_obstacles)
            blocked[y, x] = True
        return blocked

    def clear_at(self, point: tuple[float, float], robot_radius_m: float) -> bool:
        cell = self.world_to_cell(*point)
        if cell is None or self.data[cell.y, cell.x] != FREE:
            return False
        if (cell.x, cell.y) in self.keepout:
            return False
        cell_radius = int(math.ceil(robot_radius_m / self.resolution))
        for dy in range(-cell_radius, cell_radius + 1):
            for dx in range(-cell_radius, cell_radius + 1):
                if math.hypot(dx, dy) * self.resolution > robot_radius_m:
                    continue
                x, y = cell.x + dx, cell.y + dy
                if not (0 <= x < self.width and 0 <= y < self.height):
                    return False
                if self.data[y, x] != FREE or (x, y) in self.depth_obstacles:
                    return False
        return not self.ladder_extents or not self.ladder_blocked_at(np.asarray([point]), robot_radius_m)[0]

    def segment_clear(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        robot_radius_m: float,
    ) -> bool:
        """Check the robot footprint along the complete straight drive segment."""
        distance = math.dist(start, goal)
        steps = max(1, int(math.ceil(distance / max(self.resolution / 2.0, 1e-6))))
        for index in range(steps + 1):
            fraction = index / steps
            point = (
                start[0] + fraction * (goal[0] - start[0]),
                start[1] + fraction * (goal[1] - start[1]),
            )
            if not self.clear_at(point, robot_radius_m):
                return False
        return True

    def _frontier(self, cell: Cell, robot_radius_m: float = 0.0) -> bool:
        if self.data[cell.y, cell.x] != FREE:
            return False
        inner = max(0.0, float(robot_radius_m))
        outer = inner + math.sqrt(2.0) * self.resolution
        reach = int(math.ceil(outer / self.resolution))
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                distance = math.hypot(dx, dy) * self.resolution
                if not inner < distance <= outer:
                    continue
                x, y = cell.x + dx, cell.y + dy
                if 0 <= x < self.width and 0 <= y < self.height:
                    if self.data[y, x] == UNKNOWN:
                        return True
        return False

    def closest_frontier(
        self, robot_pose: tuple[float, float, float], robot_radius_m: float
    ) -> tuple[float, float] | None:
        """Return the nearest free, reachable, robot-clear frontier world point."""
        start = self.world_to_cell(robot_pose[0], robot_pose[1])
        if start is None or self.data[start.y, start.x] != FREE:
            return None
        queue = deque([start])
        visited = {(start.x, start.y)}
        candidates: list[tuple[float, tuple[float, float]]] = []
        while queue:
            cell = queue.popleft()
            point = self.cell_to_world(cell)
            if (
                self._frontier(cell, robot_radius_m)
                and self.clear_at(point, robot_radius_m)
                and self.segment_clear(robot_pose[:2], point, robot_radius_m)
            ):
                candidates.append((math.dist(point, robot_pose[:2]), point))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = cell.x + dx, cell.y + dy
                key = (x, y)
                if (
                    0 <= x < self.width
                    and 0 <= y < self.height
                    and key not in visited
                    and self.data[y, x] == FREE
                ):
                    if self.clear_at(self.cell_to_world(Cell(x, y)), robot_radius_m):
                        visited.add(key)
                        queue.append(Cell(x, y))
        return min(candidates)[1] if candidates else None

    def path_to_closest_frontier(
        self,
        robot_pose: tuple[float, float, float],
        robot_radius_m: float,
        camera_coverage=None,
        excluded_cells: set[tuple[int, int]] | None = None,
    ) -> list[tuple[float, float]]:
        """Return a radius-clear shortest grid path to the closest reachable frontier."""
        start = self.world_to_cell(robot_pose[0], robot_pose[1])
        if start is None or self.data[start.y, start.x] != FREE:
            return []
        queue = deque([start])
        parents: dict[tuple[int, int], tuple[int, int] | None] = {
            (start.x, start.y): None
        }
        excluded = excluded_cells or set()
        candidates = []
        while queue:
            cell = queue.popleft()
            point = self.cell_to_world(cell)
            if (
                cell != start
                and (cell.x, cell.y) not in excluded
                and self._frontier(cell, robot_radius_m)
                and self.clear_at(point, robot_radius_m)
            ):
                distance = math.dist(point, robot_pose[:2])
                gain = (
                    camera_coverage.gain_at((*point, robot_pose[2]))
                    if camera_coverage is not None
                    else 0
                )
                candidates.append((distance - 0.02 * min(gain, 100), distance, cell))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = cell.x + dx, cell.y + dy
                key = (x, y)
                if (
                    0 <= x < self.width
                    and 0 <= y < self.height
                    and key not in parents
                    and self.data[y, x] == FREE
                    and self.clear_at(self.cell_to_world(Cell(x, y)), robot_radius_m)
                ):
                    parents[key] = (cell.x, cell.y)
                    queue.append(Cell(x, y))
        if not candidates:
            return []
        _, _, goal = min(candidates, key=lambda item: (item[0], item[1]))
        cells = []
        key: tuple[int, int] | None = (goal.x, goal.y)
        while key is not None:
            cells.append(Cell(*key))
            key = parents[key]
        cells.reverse()
        return [self.cell_to_world(cell) for cell in cells]

    def path_to_goal(
        self,
        robot_pose: tuple[float, float, float],
        goal: tuple[float, float],
        robot_radius_m: float,
    ) -> list[tuple[float, float]]:
        """Return the radius-clear shortest path to the nearest clear goal cell."""

        start = self.world_to_cell(robot_pose[0], robot_pose[1])
        goal_cell = self.world_to_cell(goal[0], goal[1])
        if start is None or goal_cell is None or self.data[start.y, start.x] != FREE:
            return []
        candidates = []
        reach = 1
        while not candidates and reach <= 8:
            for dy in range(-reach, reach + 1):
                for dx in range(-reach, reach + 1):
                    if abs(dx) != reach and abs(dy) != reach:
                        continue
                    candidate = Cell(goal_cell.x + dx, goal_cell.y + dy)
                    if (
                        0 <= candidate.x < self.width
                        and 0 <= candidate.y < self.height
                        and self.data[candidate.y, candidate.x] == FREE
                        and self.clear_at(self.cell_to_world(candidate), robot_radius_m)
                    ):
                        candidates.append(candidate)
            reach += 1
        exact_goal = (
            self.clear_at(goal, robot_radius_m)
            and self.data[goal_cell.y, goal_cell.x] == FREE
        )
        if exact_goal:
            candidates = [goal_cell]
        if not candidates:
            return []
        targets = {candidate: math.dist(self.cell_to_world(candidate), goal) for candidate in candidates}
        queue = deque([start])
        parents: dict[tuple[int, int], tuple[int, int] | None] = {
            (start.x, start.y): None
        }
        found = None
        while queue:
            cell = queue.popleft()
            if cell in targets:
                found = cell
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                candidate = Cell(cell.x + dx, cell.y + dy)
                key = (candidate.x, candidate.y)
                if (
                    0 <= candidate.x < self.width
                    and 0 <= candidate.y < self.height
                    and key not in parents
                    and self.data[candidate.y, candidate.x] == FREE
                    and self.clear_at(self.cell_to_world(candidate), robot_radius_m)
                ):
                    parents[key] = (cell.x, cell.y)
                    queue.append(candidate)
        if found is None:
            return []
        cells = []
        key: tuple[int, int] | None = (found.x, found.y)
        while key is not None:
            cells.append(Cell(*key))
            key = parents[key]
        cells.reverse()
        path = [self.cell_to_world(cell) for cell in cells]
        if path and exact_goal:
            path[-1] = tuple(float(value) for value in goal)
        return path

    def save_png(self, path: str | Path, trajectory=None, marks=None, pins=None) -> None:
        """Write the occupancy grid as a dependency-free RGB PNG."""
        palette = {UNKNOWN: (80, 80, 80), FREE: (238, 238, 232), OCCUPIED: (220, 45, 40)}
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for value, colour in palette.items():
            image[self.data == value] = colour
        for (x0, y0), (x1, y1) in zip(trajectory or [], (trajectory or [])[1:]):
            start, end = self.world_to_cell(x0, y0), self.world_to_cell(x1, y1)
            if start is None or end is None:
                continue
            for cell in self._ray(start, end):
                image[cell.y, cell.x] = (30, 90, 230)
        for mx, my in marks or []:  # stall evidence: obstacles seen around a stuck robot
            cell = self.world_to_cell(mx, my)
            if cell is not None:
                image[cell.y, cell.x] = (255, 160, 0)
        for pin in pins or []:
            pose = pin.get("pose") if isinstance(pin, dict) else None
            if not isinstance(pose, dict):
                continue
            cell = self.world_to_cell(pose.get("x"), pose.get("y"))
            if cell is None:
                continue
            # Magenta 3x3 crosses make pins distinguishable in the raw map evidence.
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    row, col = cell.y + dy, cell.x + dx
                    if 0 <= col < self.width and 0 <= row < self.height:
                        if abs(dx) + abs(dy) <= 2:
                            image[row, col] = (225, 40, 210)
        rows = bytearray()
        for row in image[::-1]:
            rows.append(0)  # PNG filter: None
            rows.extend(row.tobytes())

        def chunk(kind: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + kind
                + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
            )

        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b"")
        )
        atomic_replace(Path(path), png, binary=True)
