"""Sensor-only frontier routing with separate drive and stationary-turn clearance."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from lp_mapping.grid import Cell, FREE, OCCUPIED, UNKNOWN


# Allow for the unobserved material outside a measured return (for example,
# a ladder's feet outside the rail cross-section) plus cell quantization.
_SILHOUETTE_ALLOWANCE_M = 0.20
_SPARSE_ALLOWANCE_M = 0.40
_NEIGHBORS = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))
_BRIDGE_HEADINGS = tuple(
    (x, y) for y in range(-3, 4) for x in range(-3, 4)
    if math.gcd(x, y) == 1
)


def _disc_clear(blocked, radius, resolution):
    n = math.ceil(radius / resolution)
    padded = np.pad(blocked, n, constant_values=True)
    h, w = blocked.shape
    mask = np.ones_like(blocked)
    for y in range(-n, n + 1):
        for x in range(-n, n + 1):
            if math.hypot(x, y) * resolution <= radius:
                mask &= ~padded[n+y:n+y+h, n+x:n+x+w]
    return mask


@dataclass(frozen=True)
class RouteMask:
    sensor: np.ndarray
    centers: np.ndarray
    radius: float


def route_masks(grid, drive_min, turn_min):
    depth = grid.depth_obstacle_mask()
    drive = _disc_clear((grid.data != FREE) | depth, drive_min, grid.resolution)
    occupied = grid.data == OCCUPIED
    # An observed polygon already accounts for stance extent and uncertainty.
    # Keep ordinary turn clearance on all returns, but apply the extra
    # unobserved-material allowances only to otherwise unexplained returns.
    unexplained = occupied & ~grid.ladder_blocked_centers(0)
    half = round(0.5 / grid.resolution)
    totals = np.pad(occupied, half).cumsum(0).cumsum(1)
    totals = np.pad(totals, ((1, 0), (1, 0)))
    width = 2 * half + 1
    support = totals[width:, width:] - totals[:-width, width:] - totals[width:, :-width] + totals[:-width, :-width]
    sparse = unexplained & (support < max(2, round(0.8 / grid.resolution)))
    turn = drive & _disc_clear((grid.data != FREE) | depth, turn_min, grid.resolution) & _disc_clear(
        unexplained, turn_min + _SILHOUETTE_ALLOWANCE_M, grid.resolution,
    ) & _disc_clear(sparse, turn_min + _SPARSE_ALLOWANCE_M, grid.resolution)
    for x, y in grid.keepout:
        if 0 <= x < grid.width and 0 <= y < grid.height:
            drive[y, x] = turn[y, x] = False
    return (RouteMask(drive, drive & ~grid.ladder_blocked_centers(drive_min), drive_min),
            RouteMask(turn, turn & ~grid.ladder_blocked_centers(turn_min), turn_min))


def mask_at(grid, mask, point):
    cell = grid.world_to_cell(*point)
    return (cell is not None and bool(mask.sensor[cell.y, cell.x])
            and (not grid.ladder_extents or not grid.ladder_blocked_at(np.asarray([point]), mask.radius)[0]))


def mask_segment(grid, mask, start, end):
    steps = max(1, math.ceil(math.dist(start, end) / (grid.resolution / 3)))
    if not grid.ladder_extents:
        return all(mask_at(grid, mask, tuple(a + (b - a) * i / steps for a, b in zip(start, end)))
                   for i in range(steps + 1))
    points = np.linspace(start, end, steps + 1)
    x, y = np.floor((points - grid.origin) / grid.resolution).astype(int).T
    return (np.all((x >= 0) & (x < grid.width) & (y >= 0) & (y < grid.height))
            and np.all(mask.sensor[y, x]) and not grid.ladder_blocked_at(points, mask.radius).any())


def _relocation(grid, pose, drive, turn):
    candidates = []
    for sign in (1, -1):
        for distance in (0.3, 0.4, 0.5, 0.6):
            endpoint = tuple(
                value + sign * distance * direction
                for value, direction in zip(pose, (math.cos(pose[2]), math.sin(pose[2])))
            )
            if mask_at(grid, turn, endpoint) and mask_segment(grid, drive, pose[:2], endpoint):
                candidates.append((distance, endpoint))
                break
    return [pose[:2], min(candidates)[1]] if candidates else []


def _visible_unknown(grid, cells):
    phi = np.arange(48) * math.tau / 48
    steps = np.arange(1, math.ceil(grid.max_range_m / grid.resolution) + 1)
    ray_x = np.rint(np.cos(phi[:, None]) * steps).astype(int)
    ray_y = np.rint(np.sin(phi[:, None]) * steps).astype(int)
    gain = []
    for start in range(0, len(cells), 96):
        xy = np.array(cells[start:start + 96])
        x = xy[:, 0, None, None] + ray_x
        y = xy[:, 1, None, None] + ray_y
        valid = (x >= 0) & (x < grid.width) & (y >= 0) & (y < grid.height)
        samples = grid.data[y.clip(0, grid.height - 1), x.clip(0, grid.width - 1)]
        visible = valid & ~np.maximum.accumulate(samples == OCCUPIED, axis=-1)
        gain.extend(np.sum(visible & (samples == UNKNOWN), axis=(1, 2)))
    return gain


def _bridge_offsets(resolution):
    for x, y in _BRIDGE_HEADINGS:
        length = math.hypot(x, y)
        offsets = []
        for step in range(1, round(2.5 / resolution) * 2 + 1):
            point = round(x * step / (2 * length)), round(y * step / (2 * length))
            if point != (0, 0) and (not offsets or offsets[-1] != point):
                offsets.append(point)
        yield offsets


def _bridge_neighbors(grid, source, drive, turn, offsets):
    x, y = source
    origin = grid.cell_to_world(Cell(x, y))
    for ray in offsets:
        crossed = False
        for dx, dy in ray:
            u, v = x + dx, y + dy
            if not (0 <= u < grid.width and 0 <= v < grid.height and drive.centers[v, u]):
                break
            if not turn.centers[v, u]:
                crossed = True
            elif crossed:
                if mask_segment(grid, drive, origin, grid.cell_to_world(Cell(u, v))):
                    yield u, v
                break


def _straighten(grid, drive, path):
    segments = [path[0]]
    index = 0
    while index < len(path) - 1:
        next_index = index + 1
        for i in range(index + 2, len(path)):
            if math.dist(path[index], path[i]) > 2.5:
                break
            if mask_segment(grid, drive, path[index], path[i]):
                next_index = i
        segments.append(path[next_index])
        index = next_index
    return segments


def feasible_frontier_path(grid, pose, drive_min, turn_min, excluded):
    """Return a turnable route, or one straight relocation into the turnable region."""
    drive, turn = route_masks(grid, drive_min, turn_min)
    if not mask_at(grid, turn, pose[:2]):
        return _relocation(grid, pose, drive, turn), True
    cell = grid.world_to_cell(*pose[:2])
    start = cell.x, cell.y
    parents = {start: None}
    queue = deque([start])
    if not np.any(grid.data == UNKNOWN):
        return [], False
    candidates = []
    stride = max(1, round(0.25 / grid.resolution))
    bridge_offsets = tuple(_bridge_offsets(grid.resolution))
    near_tight = ~_disc_clear(drive.centers & ~turn.centers, 0.25, grid.resolution)
    distance_by_cell = {start: 0.0}
    while queue:
        x, y = queue.popleft()
        dx, dy = x - start[0], y - start[1]
        distance = math.hypot(dx, dy) * grid.resolution
        if distance >= 0.8 and (x, y) not in excluded and x % stride == 0 and y % stride == 0:
            error = abs(math.remainder(math.atan2(dy, dx) - pose[2], math.tau))
            candidates.append((distance + 0.15 * distance_by_cell[x, y] + 0.35 * error, x, y))
        for sx, sy in _NEIGHBORS:
            u, v = x + sx, y + sy
            if (
                0 <= u < grid.width and 0 <= v < grid.height
                and (u, v) not in parents and turn.centers[v, u] and turn.centers[v, x] and turn.centers[y, u]
            ):
                if (x, y) == start and not mask_segment(
                    grid, turn, pose[:2], grid.cell_to_world(Cell(u, v)),
                ):
                    continue
                parents[u, v] = x, y
                distance_by_cell[u, v] = distance_by_cell[x, y] + grid.resolution * math.hypot(sx, sy)
                queue.append((u, v))
        if near_tight[y, x]:
            for u, v in _bridge_neighbors(grid, (x, y), drive, turn, bridge_offsets):
                if (u, v) in parents:
                    continue
                if (x, y) == start and not mask_segment(
                    grid, drive, pose[:2], grid.cell_to_world(Cell(u, v)),
                ):
                    continue
                parents[u, v] = x, y
                distance_by_cell[u, v] = distance_by_cell[x, y] + grid.resolution * math.hypot(u-x, v-y)
                queue.append((u, v))
    if not candidates:
        return [], False
    gains = _visible_unknown(grid, [(x, y) for _, x, y in candidates])
    scored = [
        (cost - 0.05 * gain, x, y)
        for (cost, x, y), gain in zip(candidates, gains) if gain
    ]
    if not scored:
        return [], False
    _, x, y = min(scored)
    path = []
    node = x, y
    while node != start:
        path.append(grid.cell_to_world(Cell(*node)))
        node = parents[node]
    return _straighten(grid, drive, [pose[:2], *reversed(path)]), False
