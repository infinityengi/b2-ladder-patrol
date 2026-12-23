"""CPU-only room-4 exploration rehearsal; no ROS or robot command transport.

Run ``python3 -m lp_mapping.room4_rehearsal --recorded-stall --seeds 0``
for the recorded-pose repro, or ``--check`` for the 600 s spawn-to-deadline
acceptance gates on seeds 0–4. Planning is synchronous in virtual time:
this exercises frontier safety and liveness, not ROS scheduling, the real
detector, revisit, or real gait and odometry. A modeled forward camera
supplies noisy ladder base observations; the real detector is not run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math

import numpy as np

from lp_mapping.camera_coverage import CameraCoverage
from lp_mapping.collision import CollisionMonitor, reachable_zone_stats
from lp_mapping.explore import (
    FrontierNonProgress,
    GoalProgress,
    NoPathScan,
    PathLength,
    abandon_guarded_frontier,
    discard_planner_result,
    goal_stall_blacklist_allowed,
    handle_frontier_non_progress,
    mark_visited_frontier,
    parse as parse_explore,
    plan_step_from_result,
)
from lp_mapping.grid import OccupancyGrid2D
from lp_mapping.planner import _plan, make_planner_request
from lp_memory.registry import LadderRecord
from lp_sim.worlds import build_world


# Past poses from bp-m3-4-20261219T174334 only warm the scanner's map. All
# motion after the recorded stall pose uses the controller and ideal dynamics.
_WARMUP = (
    (4.615, -1.172, -2.236),
    (4.205, -1.286, -3.447),
    (3.634, -1.300, -3.064),
    (3.170, -1.213, -3.071),
    (2.535, -1.243, -3.108),
    (1.800, -1.248, -3.127),
    (1.043, -1.378, -2.852),
)
_STALL_POSE = (0.9164217633790943, -1.6202504597947822, -0.4929167861129975)
_DT = 0.1
_GT_VETO = {"gt_guard", "gt_turn_guard_blocked"}


def _rect(center, size):
    x, y = center[:2]
    w, d = size[:2]
    return x - w / 2, x + w / 2, y - d / 2, y + d / 2


def _scan_rects(world):
    for wall in world.walls:
        yield _rect(wall.pos, wall.size), 0.0, 0.0, 0.0
    # Use a solid projected silhouette for props. Ladders instead expose the
    # narrow rail cross-sections at sensor height and any solid support.
    for prop in world.props:
        yield prop.footprint, prop.x, prop.y, prop.yaw
    plane_z = world.spawn["z"] + 0.1785
    for ladder in world.ladders:
        for primitive in ladder.prims:
            if primitive.attrs.get("support"):
                rect = _rect(primitive.pos, primitive.size)
            elif primitive.attrs.get("foot"):
                x, y = primitive.pos[:2]
                x *= 1.0 - plane_z / ladder.height_m
                rect = _rect((x, y), (0.07, 0.07))
            else:
                continue
            yield rect, ladder.x, ladder.y, ladder.yaw


class Lidar2D:
    """Ideal first-return planar lidar with 360° azimuth and range clipping."""

    def __init__(self, rects, *, max_range_m, beams=720):
        self.rects = tuple(rects)
        self.max_range_m = max_range_m
        angles = np.arange(beams) * (math.tau / beams)
        self.directions = np.column_stack((np.cos(angles), np.sin(angles)))

    def scan(self, pose):
        ranges = np.full(len(self.directions), np.inf)
        for (xmin, xmax, ymin, ymax), x, y, yaw in self.rects:
            c, s = math.cos(yaw), math.sin(yaw)
            ox = (pose[0] - x) * c + (pose[1] - y) * s
            oy = (pose[1] - y) * c - (pose[0] - x) * s
            c, s = math.cos(pose[2] - yaw), math.sin(pose[2] - yaw)
            dx = self.directions[:, 0] * c - self.directions[:, 1] * s
            dy = self.directions[:, 0] * s + self.directions[:, 1] * c
            # Give axis-parallel rays a neutral slab when inside, no hit otherwise.
            def slab(origin, direction, low, high):
                parallel = np.abs(direction) < 1e-12
                denominator = np.where(parallel, 1.0, direction)
                a, b = (low - origin) / denominator, (high - origin) / denominator
                return (
                    np.where(parallel, -np.inf, np.minimum(a, b)),
                    np.where(parallel, np.inf if low <= origin <= high else -np.inf, np.maximum(a, b)),
                )

            x_near, x_far = slab(ox, dx, xmin, xmax)
            y_near, y_far = slab(oy, dy, ymin, ymax)
            near, far = np.maximum(x_near, y_near), np.minimum(x_far, y_far)
            hit = np.where(near >= 0, near, far)
            ranges = np.minimum(ranges, np.where((near <= far) & (hit >= 0), hit, np.inf))
        obstacle = ranges <= self.max_range_m
        # Move a real hit just inside its surface to avoid float-sensitive cell boundaries.
        ranges = np.minimum(ranges + 1e-6, self.max_range_m)
        return np.column_stack((ranges[:, None] * self.directions, np.where(obstacle, 0.2, 0.0)))


def _modeled_camera_scene(world):
    """Renderer inputs: physical primitive surfaces, never registry/GT footprints."""
    features = []
    blockers = [(_rect(w.pos, w.size), 0.0, 0.0, 0.0, 0.0, w.size[2]) for w in world.walls]
    for prop in world.props:
        for prim in prop.prims:
            if prim.kind == "box" and not any(prim.rot):
                blockers.append((_rect(prim.pos, prim.size), prop.x, prop.y, prop.yaw,
                                 max(0.0, prim.pos[2] - prim.size[2] / 2),
                                 prim.pos[2] + prim.size[2] / 2))
    for ladder in world.ladders:
        points = []
        c, s = math.cos(ladder.yaw), math.sin(ladder.yaw)
        for prim in ladder.prims:
            if not (prim.attrs.get("foot") or prim.attrs.get("support")):
                continue
            xmin, xmax, ymin, ymax = _rect(prim.pos, prim.size)
            z = prim.pos[2] + prim.size[2] / 2 if prim.attrs.get("foot") else 0.16
            for u, v in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
                points.append((ladder.x + c * u - s * v, ladder.y + s * u + c * v, z))
        features.append(np.asarray(points, dtype=float).reshape(-1, 3))
    return features, blockers


def _occluded(origin, points, blockers):
    hidden = np.zeros(len(points), dtype=bool)
    for (xmin, xmax, ymin, ymax), x, y, yaw, bottom, top in blockers:
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        local_origin = (origin - (x, y, 0)) @ rotation
        direction = (points - origin) @ rotation
        low, high = np.array((xmin, ymin, bottom)), np.array((xmax, ymax, top))
        parallel = np.abs(direction) < 1e-10
        denominator = np.where(parallel, 1.0, direction)
        a, b = (low - local_origin) / denominator, (high - local_origin) / denominator
        near = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1)
        far = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1)
        misses = np.any(parallel & ((local_origin < low) | (local_origin > high)), axis=1)
        hidden |= ~misses & (np.maximum(0, near) <= np.minimum(far, 0.995))
    return hidden


def _measured_rectangle(xy):
    """Minimum-area rectangle over candidate axes from measured point pairs."""
    delta = (xy[:, None, :] - xy[None, :, :]).reshape(-1, 2)
    length = np.linalg.norm(delta, axis=1)
    axes = delta[length >= 0.05] / length[length >= 0.05, None]
    if len(axes) == 0:
        return None
    frame = np.stack((axes, np.column_stack((-axes[:, 1], axes[:, 0]))), axis=1)
    local = xy @ frame.transpose(0, 2, 1)
    low, high = local.min(axis=1), local.max(axis=1)
    area = np.prod(high - low, axis=1)
    i = int(np.argmin(area))
    (x, y), (u, v) = low[i], high[i]
    return np.array(((x, y), (u, y), (u, v), (x, v))) @ frame[i]


class ModeledLadderCamera:
    """Sparse pinhole RGB-D/keypoint rehearsal model, not an Isaac detector.

    Instance grouping is modeled; only in-frustum, in-range surface features
    not occluded by modeled solid boxes are observed. Own-ladder self-occlusion,
    detector classification errors, and depth/pose calibration are not modeled.
    """

    def __init__(self, targets, blockers, *, seed, camera_z, max_range=5.0):
        self.targets = tuple(targets)
        self.blockers = tuple(blockers)
        self.camera_z = camera_z
        self.max_range = max_range
        self.rng = np.random.default_rng(seed)
        self.samples = [{} for _ in self.targets]

    def observe(self, pose):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        origin = np.array((pose[0] + 0.35 * c, pose[1] + 0.35 * s, self.camera_z))
        # Modeled 90° x 70° forward view, pitched 15° down to watch the ground ahead.
        pitch = math.radians(15)
        basis = np.array(((-s, c, 0), (c * math.sin(pitch), s * math.sin(pitch), math.cos(pitch)),
                          (c * math.cos(pitch), s * math.cos(pitch), -math.sin(pitch))))
        depth = []
        records = []
        for i, points in enumerate(self.targets):
            relative = points - origin
            lateral, vertical, forward = (relative @ basis.T).T
            visible = np.flatnonzero((forward > 0) & (np.abs(lateral) <= forward)
                                     & (np.abs(vertical) <= forward * math.tan(math.radians(35)))
                                     & (np.linalg.norm(relative, axis=1) <= self.max_range))
            if len(visible) == 0:
                continue
            visible = visible[~_occluded(origin, points[visible], self.blockers)]
            samples = self.samples[i]
            new = [index for index in visible if index not in samples]
            if not new:
                continue
            measurements = points[new] + np.clip(
                self.rng.normal(scale=(0.025, 0.025, 0.004), size=(len(new), 3)),
                (-0.06, -0.06, -0.01), (0.06, 0.06, 0.01),
            )
            samples.update(zip(new, measurements))
            depth.extend(measurements)
            if len(samples) < 3:
                continue
            xy = np.asarray(list(samples.values()))[:, :2]
            if np.linalg.norm(np.ptp(xy, axis=0)) < 0.25:
                continue  # one foot by itself is depth evidence, not a stance
            footprint = _measured_rectangle(xy)
            if footprint is not None:
                x, y = footprint.mean(axis=0)
                records.append(LadderRecord(
                    tag=f"MODELED-{i + 1:03}", ladder_type="modeled_camera",
                    pose=(x, y, 0.0, 0.0), covariance=tuple((np.eye(4) * 0.08**2).ravel()),
                    footprint=tuple(map(tuple, footprint)), observations=len(samples),
                ))
        return origin, np.asarray(depth).reshape(-1, 3), records


def _integrate(pose, command):
    x, y, yaw = pose
    vx, vy, yaw_rate = command
    vx = vx if abs(vx) >= 0.1 else 0.0
    yaw_rate = yaw_rate if abs(yaw_rate) >= 0.13 else 0.0
    if vy:
        raise ValueError("lateral motion is outside this rehearsal's gait model")
    half_angle = yaw_rate * _DT / 2
    distance = vx * _DT * (math.sin(half_angle) / half_angle if half_angle else 1.0)
    return (
        x + distance * math.cos(yaw + half_angle),
        y + distance * math.sin(yaw + half_angle),
        math.remainder(yaw + 2 * half_angle, math.tau),
    )


@dataclass(frozen=True)
class RehearsalResult:
    seed: int
    elapsed_s: float
    path_m: float
    coverage_pct: float
    known_cells: int
    reachable_cells: int
    footprint_contacts: int
    longest_veto_stall_s: float
    terminal_source: str | None
    final_pose: tuple[float, float, float]
    reasons: dict[str, int]
    modeled_camera_keepout_cells: int
    modeled_camera_low_depth_cells: int
    recovery_stops: dict[str, int]

    @property
    def passes(self):
        return (
            self.elapsed_s >= 600
            and self.terminal_source is None
            and self.footprint_contacts == 0
            and self.longest_veto_stall_s <= 10
            and self.path_m >= 15
            and self.coverage_pct >= 80
        )


def rehearse(seed, *, duration_s=600, recorded_stall=False):
    if recorded_stall and seed != 0:
        raise ValueError("the recorded stall fixture belongs to seed 0")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration must be a positive finite number")
    world = build_world("room-4", seed)
    defaults = parse_explore(["--out", ".", "--world", "room-4", "--seed", str(seed)])
    radius = defaults.robot_radius_m
    plan_radius = radius + defaults.plan_margin_m
    turn_min = radius + defaults.turn_margin_m
    grid = OccupancyGrid2D(
        defaults.size, defaults.resolution, defaults.origin,
        max_range_m=defaults.max_range_m, min_z_m=defaults.min_obstacle_z_m,
    )
    lidar = Lidar2D(_scan_rects(world), max_range_m=grid.max_range_m)
    modeled_camera = ModeledLadderCamera(
        *_modeled_camera_scene(world), seed=seed, camera_z=world.spawn["z"] + 0.35,
        max_range=grid.max_range_m,
    )

    def sense(pose, stamp_s):
        before = grid.data.copy()
        grid.integrate_scan(lidar.scan(pose), pose, self_exclusion_m=0.9)
        origin, depth, records = modeled_camera.observe(pose)
        depth_updated = grid.integrate_depth_obstacles(depth, sensor_origin=origin)
        keepout_updated = grid.project_ladder_keepouts(records, stamp_s=stamp_s)
        return bool(depth_updated or keepout_updated or not np.array_equal(before, grid.data))

    if recorded_stall:
        for index, past in enumerate(_WARMUP, start=-len(_WARMUP)):
            sense(past, index * defaults.scan_period_s)
    pose = _STALL_POSE if recorded_stall else tuple(world.spawn[k] for k in ("x", "y", "yaw"))
    guard = CollisionMonitor(world, radius + defaults.guard_margin_m)
    guard.observe(pose[:2], pose[2])
    tracker = FrontierNonProgress(defaults.frontier_stall_s)
    scan_fallback = NoPathScan()
    goal_progress = GoalProgress()
    trajectory = PathLength()
    trajectory.update(pose[:2])
    camera = CameraCoverage(grid)
    reasons = Counter()
    recovery_stops = Counter()
    excluded = set()
    version = request_id = 0
    last_goal = result = None
    previous_scanned_pose = None
    planned_key = planned_result = None
    validated_key = validated_step = None
    veto_start = veto_anchor = None
    longest_veto = 0.0
    scan_ticks = round(defaults.scan_period_s / _DT)
    elapsed = 0.0
    for tick in range(math.ceil(duration_s / _DT)):
        now = tick * _DT
        if tick % scan_ticks == 0 and pose != previous_scanned_pose:
            version += int(sense(pose, now))
            previous_scanned_pose = pose
            camera.observe(pose, math.pi / 2)
        if result is None:
            key = version, pose, len(excluded)
            if key != planned_key:
                request_id += 1
                planned_result = _plan(make_planner_request(
                    request_id=request_id, grid=grid, grid_version=version, pose=pose,
                    pose_version=tick, camera_coverage=camera, coverage_version=version,
                    excluded=excluded, settings=defaults,
                ))
                if planned_result.error is not None:
                    raise RuntimeError(planned_result.error)
                planned_key = key
            result = planned_result
        mode = result.mode
        recovery = getattr(grid, "_frontier_recovery", None)
        key = (result.request_id, version, pose, last_goal, now if recovery and recovery.active else None)
        if key != validated_key:
            # Revalidation is pure for unchanged inputs in this simulated world.
            validated_step = plan_step_from_result(
                result, expected_request_id=request_id, grid=grid, grid_version=version,
                coverage_version=version, pose=pose, radius_m=plan_radius,
                guard_monitor=guard, resolution=grid.resolution, last_goal=last_goal,
                retreat_below_m=radius + defaults.retreat_margin_m, turn_min_m=turn_min, now=now,
            )
            validated_key = key
        step = validated_step.copy()
        if step.get("recovery_status"):
            recovery_stops[step["recovery_status"]] += 1
        if veto_anchor is not None and math.dist(veto_anchor, pose[:2]) >= 0.2:
            veto_start = veto_anchor = None
        if step["reason"] in _GT_VETO and veto_start is None:
            veto_start, veto_anchor = now, pose[:2]
        if veto_start is not None:
            longest_veto = max(longest_veto, now - veto_start)
        result, _, _, terminal = handle_frontier_non_progress(
            tracker, step, planner_mode=mode, pose=pose, now=now,
            planner_result=result, lookaround=None, lookaround_goal=None, grid=grid,
        )
        elapsed = now
        if terminal:
            reasons[step["reason"]] += 1
            break
        abandon_guarded_frontier(step, mode, grid, excluded)
        mark_visited_frontier(step, result, grid, excluded)
        scan = scan_fallback.command(
            no_path=step["reason"] == "no_path",
            allowed=guard.minimum_clearance(pose[:2]) >= turn_min,
            now=now, pose=pose,
        )
        if scan is not None:
            step.update(cmd=scan, reason="no_path_scan", blocked=0)
        if goal_stall_blacklist_allowed(revisit_phase=False, step=step) and goal_progress.stalled(
            step["goal"], pose, now,
        ):
            cell = grid.world_to_cell(*step["goal"])
            if cell is not None:
                excluded.add((cell.x, cell.y))
            step.update(cmd=(0.0, 0.0, 0.0), reason="goal_abandoned", last_goal=None)
        if discard_planner_result(step) or step["reason"] == "no_path_scan":
            result = None
        last_goal = step["last_goal"]
        reasons[step["reason"] or "tracking"] += 1
        pose = _integrate(pose, step["cmd"])
        elapsed = now + _DT
        guard.observe(pose[:2], pose[2])
        if (tick + 1) % round(1 / _DT) == 0:
            trajectory.update(pose[:2])
    stats = reachable_zone_stats(grid, world, radius)
    return RehearsalResult(
        seed=seed, elapsed_s=round(elapsed, 6), path_m=trajectory.total_m,
        **stats, footprint_contacts=guard.footprint_collisions,
        longest_veto_stall_s=round(longest_veto, 6),
        terminal_source=tracker.source_reason if tracker.terminal_non_success else None,
        final_pose=pose, reasons=dict(reasons),
        modeled_camera_keepout_cells=len(grid.ladder_keepout),
        modeled_camera_low_depth_cells=len(grid.depth_obstacles),
        recovery_stops=dict(recovery_stops),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(5))
    parser.add_argument("--duration-s", type=float, default=600)
    parser.add_argument("--recorded-stall", action="store_true")
    parser.add_argument("--check", action="store_true", help="exit nonzero on any failed acceptance gate")
    args = parser.parse_args(argv)
    passed = True
    for seed in args.seeds:
        result = rehearse(seed, duration_s=args.duration_s, recorded_stall=args.recorded_stall)
        print(json.dumps({**asdict(result), "passes": result.passes}, sort_keys=True), flush=True)
        passed &= result.passes
    return int(args.check and not passed)


if __name__ == "__main__":
    raise SystemExit(main())
