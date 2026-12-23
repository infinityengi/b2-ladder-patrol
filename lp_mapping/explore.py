"""ROS 2 CPU exploration sidecar driven by an occupancy grid and /cmd_vel."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np

from lp_mapping.collision import (
    CollisionMonitor,
    first_blocked_point,
    reachable_zone_stats,
)
from lp_mapping.camera_coverage import CameraCoverage, LookAround
from lp_mapping.grid import OCCUPIED, UNKNOWN, Cell, OccupancyGrid2D
from lp_mapping.io import atomic_replace
from lp_mapping.pose_history import PoseHistory, TransformHistory
from lp_mapping.planner import (
    PlannerClient,
    PlannerResult,
    RevisitSnapshot,
    make_planner_request,
)
from lp_mapping.stamp_pairing import StampBuffer, pair_nearest
from lp_mapping.turn_feasible import mask_at, mask_segment, route_masks
from lp_perception.pipeline import decode_image, depth_points_in_box
from lp_perception.observer import LadderObserver
from lp_sim.sensor_profile import build_profile
from lp_sim.sim_sensors import sensor_poses
from lp_sim.worlds import build_world


def point_cloud_xyz(
    message, *, max_points: int = 1500
) -> list[tuple[float, float, float]]:
    """Read packed XYZ float fields from a sensor_msgs/PointCloud2 without ROS helpers."""
    fields = {field.name: field for field in message.fields}
    try:
        offsets = tuple(fields[name].offset for name in ("x", "y", "z"))
        datatypes = tuple(fields[name].datatype for name in ("x", "y", "z"))
    except KeyError as error:
        raise ValueError(f"point cloud is missing field {error}") from error
    if datatypes != (7, 7, 7):  # FLOAT32
        raise ValueError("point cloud XYZ fields must be FLOAT32")
    endian = ">" if message.is_bigendian else "<"
    raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
    stride = int(message.point_step)
    if stride < max(offsets) + 4:
        raise ValueError("point cloud point_step is too small")
    width, height = int(message.width), int(message.height)
    total = width * height
    sample_stride = max(1, math.ceil(total / max(1, max_points)))
    index = np.arange(0, total, sample_stride, dtype=np.int64)
    base = (index // width) * int(message.row_step) + (index % width) * stride
    if len(base) and int(base.max()) + max(offsets) + 4 > len(raw):
        raise ValueError("truncated point cloud data")
    columns = []
    for offset in offsets:
        gathered = raw[base[:, None] + offset + np.arange(4)]
        columns.append(
            np.ascontiguousarray(gathered).view(endian + "f4").reshape(-1).astype(float)
        )
    array = np.column_stack(columns) if columns and len(base) else np.empty((0, 3))
    array = array[np.isfinite(array).all(axis=1)]
    return [tuple(row) for row in array.tolist()]


def write_json_atomic(path: Path, value: dict) -> None:
    atomic_replace(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def odom_pose_to_world(
    odom_pose: tuple[float, float, float], spawn: dict
) -> tuple[float, float, float]:
    """Transform relative Isaac odometry into the procedural world's frame."""
    yaw = float(spawn["yaw"])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    x, y = odom_pose[:2]
    return (
        float(spawn["x"]) + cosine * x - sine * y,
        float(spawn["y"]) + sine * x + cosine * y,
        yaw + odom_pose[2],
    )


def odom_state_to_world_transform(odom_state, spawn: dict) -> np.ndarray:
    """Build a production-frame odom/base transform from ``(x,y,z,qx,qy,qz,qw)``.

    The spawn rotation/translation is the map->odom convention already used by
    :func:`odom_pose_to_world`; no scene geometry participates in the transform.
    """

    if len(odom_state) != 7:
        raise ValueError("odom state must be (x, y, z, qx, qy, qz, qw)")
    x, y, z, qx, qy, qz, qw = (float(value) for value in odom_state)
    quaternion = np.array([qx, qy, qz, qw], dtype=float)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("odom quaternion must be finite and non-zero")
    qx, qy, qz, qw = quaternion / norm
    rotation = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )
    yaw = float(spawn["yaw"])
    map_from_odom = np.eye(4)
    map_from_odom[:3, :3] = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0],
         [math.sin(yaw), math.cos(yaw), 0.0],
         [0.0, 0.0, 1.0]]
    )
    map_from_odom[:3, 3] = (
        float(spawn["x"]),
        float(spawn["y"]),
        float(spawn.get("z", 0.0)),
    )
    odom_from_base = np.eye(4)
    odom_from_base[:3, :3] = rotation
    odom_from_base[:3, 3] = (x, y, z)
    return map_from_odom @ odom_from_base


def integrate_stamped_scan(
    grid: OccupancyGrid2D,
    points_xyz,
    *,
    stamp_s: float,
    base_transform_history: TransformHistory,
    lidar_in_base: np.ndarray,
    self_exclusion_m: float = 0.0,
) -> tuple[int, str | None]:
    """Integrate a scan only when its own production-frame transform is covered."""

    base_to_world = base_transform_history.at(float(stamp_s))
    if base_to_world is None:
        return 0, "pose_not_covered"
    lidar_to_world = base_to_world @ np.asarray(lidar_in_base, dtype=float)
    integrated = grid.integrate_scan(
        points_xyz,
        self_exclusion_m=self_exclusion_m,
        sensor_to_world=lidar_to_world,
    )
    return integrated, None


def integrate_stamped_depth(
    grid, depth, camera_K, *, stamp_s, latest_pose_stamp_s, base_transform_history,
    depth_in_base, max_age_s, min_returns=1,
) -> int:
    if (latest_pose_stamp_s is None or not math.isfinite(stamp_s)
            or latest_pose_stamp_s - stamp_s > max_age_s):
        return 0
    base_to_world = base_transform_history.at(stamp_s)
    if base_to_world is None:
        return 0
    h, w = depth.shape
    optical = depth_points_in_box(
        depth, (0, 0, w, h), rgb_size=(w, h), camera_K=camera_K,
        sample_step=2, front_filter=False, max_depth_m=grid.max_range_m,
    )
    depth_to_world = base_to_world @ depth_in_base
    points = optical @ depth_to_world[:3, :3].T + depth_to_world[:3, 3]
    return grid.integrate_depth_obstacles(
        points, sensor_origin=depth_to_world[:3, 3], min_returns=min_returns,
    )


def choose_planned_path(revisit_phase, revisit_queue, revisit_current, revisit_path):
    """Use an explicit revisit path only while that tour still has work."""

    if not revisit_phase or (not revisit_queue and revisit_current is None):
        return None  # let the normal frontier planner continue
    return revisit_path()


def select_revisit_records(records, limit: int = 8, views=None):
    """Tracks with fewer than two viewpoints first, then tentative before confirmed ones."""

    views = views or {}
    return sorted(
        records,
        key=lambda record: (
            views.get(record.tag, 0) >= 2,
            record.observations >= 2,
            -record.observations,
        ),
    )[:limit]


def observation_skip_reason(
    *, ready, due, busy, rgb_stamp, depth_stamp, lidar_stamp, camera_pose, lidar_pose,
    max_rgb_depth_gap_s: float = 0.2,
):
    """Why a camera frame was not sent to the detector (None = go); counted in the metrics."""

    if not ready or rgb_stamp is None or depth_stamp is None or lidar_stamp is None:
        return "inputs_missing"
    if not due:
        return "not_due"
    if busy:
        return "detector_busy"
    if abs(depth_stamp - rgb_stamp) > max_rgb_depth_gap_s:
        return "rgb_depth_stamp_gap"
    if camera_pose is None or lidar_pose is None:
        return "pose_not_covered"
    return None


def gap_summary(gaps):
    """Min/median/max of the paired rgb-depth stamp gaps, for choosing the tolerance from data."""

    if not gaps:
        return None
    ordered = sorted(gaps)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "max": ordered[-1],
    }


def _qos_value(value):
    """Turn common rclpy QoS policy values into stable JSON primitives."""

    name = getattr(value, "name", None)
    if name is not None:
        return str(name)
    nanoseconds = getattr(value, "nanoseconds", None)
    if nanoseconds is not None:
        return int(nanoseconds)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _qos_profile_report(profile):
    if profile is None:
        return None
    keys = (
        "reliability",
        "durability",
        "history",
        "depth",
        "liveliness",
        "deadline",
        "lifespan",
        "liveliness_lease_duration",
        "avoid_ros_namespace_conventions",
    )
    return {
        key: _qos_value(getattr(profile, key))
        for key in keys
        if hasattr(profile, key)
    }


def sensor_qos_report(node, topic: str, subscription):
    """Snapshot requested and currently offered QoS without changing subscriptions."""

    profile = getattr(subscription, "qos_profile", None)
    if profile is None:
        profile = getattr(subscription, "_qos_profile", None)
    offered = []
    error = None
    try:
        for endpoint in node.get_publishers_info_by_topic(topic):
            offered.append(
                {
                    "node_name": getattr(endpoint, "node_name", None),
                    "node_namespace": getattr(endpoint, "node_namespace", None),
                    "topic_type": getattr(endpoint, "topic_type", None),
                    "qos_profile": _qos_profile_report(
                        getattr(endpoint, "qos_profile", None)
                    ),
                }
            )
    except Exception as exc:  # diagnostics must not interfere with shutdown
        error = f"{type(exc).__name__}: {exc}"
    result = {
        "topic": str(topic),
        "requested": _qos_profile_report(profile),
        "offered": offered,
    }
    if error is not None:
        result["offered_error"] = error
    return result


class SensorCallbackTelemetry:
    """Bounded timing/count evidence for sensor callbacks on the production executor."""

    def __init__(self, max_samples_per_topic: int = 512):
        self.max_samples_per_topic = int(max_samples_per_topic)
        self._topics: dict[str, dict] = {}

    def _state(self, topic: str):
        return self._topics.setdefault(
            topic,
            {
                "count": 0,
                "first_stamp_s": None,
                "last_stamp_s": None,
                "outcomes": {},
                "duration_min_s": None,
                "duration_max_s": None,
                "duration_sum_s": 0.0,
                "duration_count": 0,
                "last_callback_start_s": None,
                "interval_min_s": None,
                "interval_max_s": None,
                "interval_sum_s": 0.0,
                "interval_count": 0,
                "samples": deque(maxlen=self.max_samples_per_topic),
            },
        )

    def begin(self, topic: str, *, stamp_s, now_s: float):
        state = self._state(topic)
        state["count"] += 1
        stamp = None if stamp_s is None else float(stamp_s)
        if stamp is not None:
            if state["first_stamp_s"] is None:
                state["first_stamp_s"] = stamp
            state["last_stamp_s"] = stamp
        now = float(now_s)
        if state["last_callback_start_s"] is not None:
            interval = max(0.0, now - float(state["last_callback_start_s"]))
            state["interval_count"] += 1
            state["interval_sum_s"] += interval
            state["interval_min_s"] = (
                interval
                if state["interval_min_s"] is None
                else min(state["interval_min_s"], interval)
            )
            state["interval_max_s"] = (
                interval
                if state["interval_max_s"] is None
                else max(state["interval_max_s"], interval)
            )
        state["last_callback_start_s"] = now
        return {
            "topic": topic,
            "index": state["count"],
            "stamp_s": stamp,
            "start_s": float(now_s),
        }

    def finish(self, token, *, now_s: float, outcome: str = "ok"):
        state = self._state(str(token["topic"]))
        duration = max(0.0, float(now_s) - float(token["start_s"]))
        outcomes = state["outcomes"]
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        state["duration_count"] += 1
        state["duration_sum_s"] += duration
        state["duration_min_s"] = (
            duration
            if state["duration_min_s"] is None
            else min(state["duration_min_s"], duration)
        )
        state["duration_max_s"] = (
            duration
            if state["duration_max_s"] is None
            else max(state["duration_max_s"], duration)
        )
        state["samples"].append(
            {
                "index": int(token["index"]),
                "message_stamp_s": token["stamp_s"],
                "callback_start_s": round(float(token["start_s"]), 6),
                "callback_duration_s": round(duration, 6),
                "outcome": str(outcome),
            }
        )

    def report(self):
        output = {}
        for topic, state in self._topics.items():
            count = int(state["duration_count"])
            output[topic] = {
                "count": int(state["count"]),
                "first_stamp_s": state["first_stamp_s"],
                "last_stamp_s": state["last_stamp_s"],
                "outcomes": dict(state["outcomes"]),
                "duration_s": {
                    "min": (
                        round(float(state["duration_min_s"]), 6)
                        if state["duration_min_s"] is not None
                        else None
                    ),
                    "max": (
                        round(float(state["duration_max_s"]), 6)
                        if state["duration_max_s"] is not None
                        else None
                    ),
                    "mean": (
                        round(float(state["duration_sum_s"]) / count, 6)
                        if count
                        else None
                    ),
                },
                "callback_interval_s": {
                    "min": (
                        round(float(state["interval_min_s"]), 6)
                        if state["interval_min_s"] is not None
                        else None
                    ),
                    "max": (
                        round(float(state["interval_max_s"]), 6)
                        if state["interval_max_s"] is not None
                        else None
                    ),
                    "mean": (
                        round(
                            float(state["interval_sum_s"])
                            / int(state["interval_count"]),
                            6,
                        )
                        if state["interval_count"]
                        else None
                    ),
                },
                "samples": list(state["samples"]),
            }
        return {"sensor_callback_telemetry": output}


class ObservationTelemetry:
    """Bounded callback-gate evidence without changing observation scheduling."""

    def __init__(self, max_samples: int = 2000):
        self.max_samples = int(max_samples)
        self.gate_counts: dict[str, int] = {}
        self.callback_gaps: list[float] = []
        self.accepted_gaps: list[float] = []
        self.stamp_rejected_gaps: list[float] = []
        self.callback_samples: list[dict] = []
        self._candidate_stamps: set[tuple[float, float]] = set()
        self._accepted_stamps: set[tuple[float, float]] = set()
        self._rejected_stamps: set[tuple[float, float]] = set()

    @staticmethod
    def _append_unique(target, seen, stamp_pair, value, limit):
        if len(target) >= limit or stamp_pair in seen:
            return
        seen.add(stamp_pair)
        target.append(round(float(value), 4))

    def record(
        self,
        *,
        reason,
        now_s,
        rgb_stamp,
        depth_stamp,
        rgb_received_s,
        depth_received_s,
        due_remaining_s,
    ):
        gate = "accepted" if reason is None else str(reason)
        self.gate_counts[gate] = self.gate_counts.get(gate, 0) + 1
        if rgb_stamp is None or depth_stamp is None:
            gap = None
            stamp_pair = None
        else:
            gap = abs(float(depth_stamp) - float(rgb_stamp))
            stamp_pair = (float(rgb_stamp), float(depth_stamp))
            self._append_unique(
                self.callback_gaps,
                self._candidate_stamps,
                stamp_pair,
                gap,
                self.max_samples,
            )
            if reason is None:
                self._append_unique(
                    self.accepted_gaps,
                    self._accepted_stamps,
                    stamp_pair,
                    gap,
                    self.max_samples,
                )
            elif reason == "rgb_depth_stamp_gap":
                self._append_unique(
                    self.stamp_rejected_gaps,
                    self._rejected_stamps,
                    stamp_pair,
                    gap,
                    self.max_samples,
                )
        if len(self.callback_samples) < self.max_samples:
            self.callback_samples.append(
                {
                    "gate": gate,
                    "rgb_stamp": rgb_stamp,
                    "depth_stamp": depth_stamp,
                    "rgb_depth_gap_s": gap,
                    "rgb_callback_age_s": (
                        max(0.0, round(float(now_s) - float(rgb_received_s), 4))
                        if rgb_received_s is not None
                        else None
                    ),
                    "depth_callback_age_s": (
                        max(0.0, round(float(now_s) - float(depth_received_s), 4))
                        if depth_received_s is not None
                        else None
                    ),
                    "detector_due_remaining_s": round(float(due_remaining_s), 4),
                }
            )

    def report(self):
        return {
            "observation_gate_counts": dict(self.gate_counts),
            "rgb_depth_candidate_gap_s": gap_summary(self.callback_gaps),
            "rgb_depth_accepted_gap_s": gap_summary(self.accepted_gaps),
            "rgb_depth_stamp_rejected_gap_s": gap_summary(self.stamp_rejected_gaps),
            "observation_callback_samples": list(self.callback_samples),
            "observation_schedule_clock": "time.monotonic (wall elapsed)",
            "sensor_stamp_clock": "ROS header stamps (sim time when /use_sim_time is set)",
        }


def revisit_expired(started, now, budget_s: float) -> bool:
    """A blocked or unreachable revisit target must not eat the whole tour."""

    return started is not None and now - started > budget_s


def expire_revisit_state(
    *,
    current,
    unconfirmed,
    started_at,
    now,
    budget_s: float,
    planner_result,
    lookaround,
    lookaround_goal,
):
    """Expire one revisit atomically, including cached and lookaround state."""

    if current is None or not revisit_expired(started_at, now, budget_s):
        return (
            current,
            started_at,
            planner_result,
            lookaround,
            lookaround_goal,
            False,
        )
    unconfirmed.append(current["tag"])
    return None, None, None, None, None, True


def abandon_guarded_revisit(current, unconfirmed, *, reason, planner_mode, goal=None):
    """Skip a revisit whose motion is vetoed by the final safety geometry."""

    if (
        current is None
        or reason != "gt_guard"
        or planner_mode != "revisit"
        or goal is None
    ):
        return current, False
    unconfirmed.append(current["tag"])
    return None, True


def abandon_guarded_frontier(
    step, planner_mode, grid, excluded_cells, radius_m: float = 1.5
) -> bool:
    """Exclude vetoed goals for the legacy frontier controller only."""

    if (
        step.get("reason") != "gt_guard"
        or step.get("final_veto")
        or planner_mode != "frontier"
        or step.get("goal") is None
    ):
        return False
    center = grid.world_to_cell(*step["goal"])
    if center is None:
        return False
    span = int(math.ceil(radius_m / grid.resolution))
    limit = radius_m / grid.resolution
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            if math.hypot(dx, dy) <= limit:
                excluded_cells.add((center.x + dx, center.y + dy))
    return True


class PathLength:
    """Sum of distances between successive (about one per second) pose samples."""

    def __init__(self, min_step_m: float = 0.0):
        self.min_step_m = float(min_step_m)
        self.total_m = 0.0
        self.trajectory: list[tuple[float, float]] = []

    def update(self, point) -> None:
        point = (float(point[0]), float(point[1]))
        if self.trajectory:
            step = math.dist(self.trajectory[-1], point)
            if step < self.min_step_m:
                return
            self.total_m += step
        self.trajectory.append(point)


class GoalProgress:
    """Bound the time spent on one goal without monotonic progress toward it."""

    def __init__(self, stall_budget_s: float = 60.0, progress_epsilon_m: float = 0.2):
        self.stall_budget_s = float(stall_budget_s)
        self.progress_epsilon_m = float(progress_epsilon_m)
        self.goal: tuple[float, float] | None = None
        self.best_distance_m: float | None = None
        self.last_progress_t: float | None = None

    @staticmethod
    def _key(goal) -> tuple[float, float]:
        return round(float(goal[0]), 3), round(float(goal[1]), 3)

    def stalled(self, goal, pose, now: float) -> bool:
        key = self._key(goal)
        distance = math.dist(key, pose[:2])
        if key != self.goal:
            self.goal = key
            self.best_distance_m = distance
            self.last_progress_t = float(now)
            return False
        if distance + self.progress_epsilon_m <= float(self.best_distance_m):
            self.best_distance_m = distance
            self.last_progress_t = float(now)
        return (
            self.last_progress_t is not None
            and float(now) - self.last_progress_t >= self.stall_budget_s
        )

    def reset(self) -> None:
        self.goal = None
        self.best_distance_m = None
        self.last_progress_t = None


class FrontierNonProgress:
    """Latch a terminal pose-level stall without blacklisting its frontier goal."""

    source_reasons = frozenset(
        {
            "gt_guard",
            "gt_turn_guard_blocked",
            "sensor_recovery_unavailable",
            "frontier_lookaround_unsafe",
        }
    )

    def __init__(self, stall_budget_s: float = 60.0):
        self.progress = GoalProgress(stall_budget_s=stall_budget_s)
        self.terminal_counts: dict[str, int] = {}
        self.episode_started: float | None = None
        self.episode_anchor_pose: tuple[float, float] | None = None
        self.recovery_motion_ticks = 0
        self.recovery_anchor_pose: tuple[float, float] | None = None
        self.episode_progress: tuple[int, int] | None = None
        self.progress_highwater: tuple[int, int] | None = None
        self.seen_observation_tags: set[str] = set()
        self.progress_resets = {"map": 0, "observation": 0}
        self.progress_updates_without_refresh = {"map": 0, "observation": 0}
        self.last_assessed_at: float | None = None
        self.source_reason: str | None = None
        self.terminal_reason: str | None = None
        self.terminal_non_success = False

    def _latch_output(self, step: dict) -> None:
        step.update(
            cmd=(0.0, 0.0, 0.0),
            blocked=1,
            last_goal=None,
            reason=self.terminal_reason or "frontier_safety_timeout",
            terminal_source_reason=self.source_reason,
            success=False,
        )

    def assess(
        self,
        step: dict,
        *,
        planner_mode,
        pose,
        now: float,
        map_progress: int | None = None,
        observation_progress: int | None = None,
    ) -> bool:
        self.last_assessed_at = float(now)
        if self.terminal_non_success:
            self._latch_output(step)
            return True
        source = step.get("reason")
        position = (float(pose[0]), float(pose[1]))
        progress = (
            None
            if map_progress is None and observation_progress is None
            else (
                int(map_progress or 0),
                int(observation_progress or 0),
            )
        )
        if progress is not None:
            self.progress_highwater = (
                progress
                if self.progress_highwater is None
                else tuple(
                    max(current, previous)
                    for current, previous in zip(progress, self.progress_highwater)
                )
            )
        if self.episode_started is None:
            if (
                (
                    planner_mode != "frontier"
                    and source != "frontier_lookaround_unsafe"
                )
                or source not in self.source_reasons
                or (step.get("goal") is None and source != "gt_guard")
            ):
                return False
            self.episode_started = float(now)
            self.episode_anchor_pose = position
            self.episode_progress = self.progress_highwater
            self.source_reason = source
            return False
        made_progress = progress is not None and (
            self.episode_progress is None
            or any(
                current > previous
                for current, previous in zip(progress, self.episode_progress)
            )
        )
        if made_progress:
            if self.episode_progress is not None:
                for index, name in enumerate(("map", "observation")):
                    if progress[index] > self.episode_progress[index]:
                        self.progress_updates_without_refresh[name] += 1
            self.episode_progress = self.progress_highwater
        if source in self.source_reasons:
            self.source_reason = source
            self.recovery_anchor_pose = None
            self.recovery_motion_ticks = 0
        else:
            command = step.get("cmd") or (0.0, 0.0, 0.0)
            active_translation = (
                step.get("blocked", 0) == 0
                and (abs(float(command[0])) > 0.0 or abs(float(command[1])) > 0.0)
            )
            if not active_translation:
                self.recovery_anchor_pose = None
                self.recovery_motion_ticks = 0
            elif self.recovery_anchor_pose is None:
                self.recovery_anchor_pose = position
            else:
                outside_episode_anchor = (
                    self.episode_anchor_pose is not None
                    and math.dist(position, self.episode_anchor_pose) + 1e-12
                    >= self.progress.progress_epsilon_m
                )
                self.recovery_motion_ticks = (
                    self.recovery_motion_ticks + 1
                    if outside_episode_anchor
                    else 0
                )
                if (
                    self.recovery_motion_ticks >= 2
                    or progress is None
                    and (
                        math.dist(position, self.recovery_anchor_pose) + 1e-12
                        >= self.progress.progress_epsilon_m
                    )
                ):
                    self.reset()
                    return False
        if float(now) - self.episode_started < self.progress.stall_budget_s:
            return False
        source = self.source_reason or "unknown_frontier_non_progress"
        self.terminal_reason = (
            "frontier_lookaround_timeout"
            if source == "frontier_lookaround_unsafe"
            else "frontier_safety_timeout"
        )
        self._latch_output(step)
        self.terminal_counts[source] = self.terminal_counts.get(source, 0) + 1
        self.terminal_non_success = True
        return True

    def reset(self) -> None:
        self.progress.reset()
        self.episode_started = None
        self.episode_anchor_pose = None
        self.recovery_motion_ticks = 0
        self.recovery_anchor_pose = None
        self.episode_progress = None
        self.source_reason = None
        self.terminal_reason = None

    def report(self) -> dict[str, int]:
        return dict(sorted(self.terminal_counts.items()))

    def diagnostics(self) -> dict:
        """Report elapsed time at the last assessment, not at report generation."""
        return {
            "episode_active": self.episode_started is not None,
            "episode_elapsed_at_last_assessment_s": (
                self.last_assessed_at - self.episode_started
                if self.episode_started is not None and self.last_assessed_at is not None
                else None
            ),
            "source_reason": self.source_reason,
            "progress_refreshes_by_signal": dict(self.progress_resets),
            "progress_updates_without_refresh_by_signal": dict(
                self.progress_updates_without_refresh
            ),
            "progress_highwater": (
                dict(zip(("map", "observation"), self.progress_highwater))
                if self.progress_highwater is not None
                else None
            ),
            "terminal_non_success": self.terminal_non_success,
        }


def handle_frontier_non_progress(
    tracker: FrontierNonProgress,
    step: dict,
    *,
    planner_mode,
    pose,
    now: float,
    planner_result,
    lookaround,
    lookaround_goal,
    grid: OccupancyGrid2D | None = None,
    map_progress: int | None = None,
    observation_progress: int | None = None,
    observation_tags: tuple[str, ...] | None = None,
):
    """Apply one production control-flow tick and clear terminal work."""

    if grid is not None:
        if map_progress is not None:
            raise ValueError("specify grid or map_progress, not both")
        map_progress = int(np.count_nonzero(grid.data != UNKNOWN))
    if observation_tags is not None:
        if observation_progress is not None:
            raise ValueError("specify observation_tags or observation_progress, not both")
        tracker.seen_observation_tags.update(observation_tags)
        observation_progress = len(tracker.seen_observation_tags)
    terminal = tracker.assess(
        step,
        planner_mode=planner_mode,
        pose=pose,
        now=now,
        map_progress=map_progress,
        observation_progress=observation_progress,
    )
    if terminal:
        return None, None, None, True
    return planner_result, lookaround, lookaround_goal, False


def exploration_exit_code(metrics: dict, *, stop_reason: str = "deadline") -> int:
    """Terminal frontier stalls and interrupted exploration are run failures."""

    return 1 if metrics or stop_reason != "deadline" else 0


def goal_stall_blacklist_allowed(*, revisit_phase: bool, step: dict) -> bool:
    """Pose-local safety failures do not prove that a map goal is invalid."""

    return (
        not revisit_phase
        and step.get("goal") is not None
        and step.get("blocked", 0) == 0
        and step.get("reason")
        not in {"gt_turn_guard_blocked", "sensor_recovery_unavailable"}
    )


def goal_lookaround_allowed(step: dict) -> bool:
    """Blocked motion must never be converted into a goal-look spin."""

    return (
        step.get("blocked") == 0
        and step.get("goal") is not None
        and step.get("reason")
        not in {
            "gt_guard",
            "gt_turn_guard_blocked",
            "sensor_recovery_unavailable",
            "map_segment",
        }
    )


class NoPathScan:
    """One bounded in-place sensor sweep for a start footprint shadowed from the scan."""

    def __init__(
        self,
        duration_s: float = 13.2,
        angular_speed: float = 0.5,
        rearm_distance_m: float = 0.25,
    ):
        self.duration_s = float(duration_s)
        self.angular_speed = float(angular_speed)
        self.rearm_distance_m = float(rearm_distance_m)
        self.started: float | None = None
        self.start_position: tuple[float, float] | None = None
        self.completed = False

    def command(
        self,
        *,
        no_path: bool,
        allowed: bool,
        now: float,
        pose: tuple[float, float, float],
    ) -> tuple[float, float, float] | None:
        position = (float(pose[0]), float(pose[1]))
        if self.start_position is not None and math.dist(
            position, self.start_position
        ) >= self.rearm_distance_m:
            self.started = None
            self.start_position = None
            self.completed = False
        if not no_path:
            return None
        if not allowed or self.completed:
            return None
        if self.started is None:
            self.started = float(now)
            self.start_position = position
        if float(now) - self.started >= self.duration_s:
            self.completed = True
            return None
        return 0.0, 0.0, self.angular_speed


def stall_snapshot(grid, pose, goal, t_s: float, radius_m: float = 3.0) -> dict:
    """Occupied/unknown cells within ``radius_m`` of a stalled robot, for diagnosis."""
    occupied, unknown = [], 0
    centre = grid.world_to_cell(pose[0], pose[1])
    reach = int(math.ceil(radius_m / grid.resolution))
    if centre is not None:
        for row in range(max(0, centre.y - reach), min(grid.height, centre.y + reach + 1)):
            for col in range(max(0, centre.x - reach), min(grid.width, centre.x + reach + 1)):
                point = grid.cell_to_world(Cell(col, row))
                if math.dist(point, pose[:2]) > radius_m:
                    continue
                value = int(grid.data[row, col])
                if value == OCCUPIED:
                    occupied.append([round(point[0], 3), round(point[1], 3)])
                elif value == UNKNOWN:
                    unknown += 1
    return {
        "t_s": round(float(t_s), 1),
        "pose": [round(float(v), 3) for v in pose],
        "goal": None if goal is None else [round(float(v), 3) for v in goal],
        "radius_m": radius_m,
        "occupied_count": len(occupied),
        "unknown_count": unknown,
        "keepout_count": len(grid.keepout),
        "occupied": occupied,
    }


def plan_step(
    grid, pose, radius_m, guard_monitor, resolution, last_goal, retreat_below_m=None,
    turn_min_m=None, camera_coverage=None, planned_path=None,
    excluded_frontier_cells=None,
) -> dict:
    """One planning tick: frontier path, map-clearance and GT-clearance guards, command."""
    out = {
        "cmd": (0.0, 0.0, 0.0), "goal": None, "target": None, "path_length": 0,
        "blocked": 0, "new_goal": 0, "last_goal": last_goal, "reason": None,
    }
    if retreat_below_m is not None and guard_monitor.minimum_clearance(pose[:2]) < retreat_below_m:
        # This GT check is a final veto only. Never turn its obstacle geometry into a plan.
        out.update(blocked=1, reason="gt_guard")
        return out

    path = (
        planned_path
        if planned_path is not None
        else grid.path_to_closest_frontier(
            pose,
            radius_m,
            camera_coverage=camera_coverage,
            excluded_cells=excluded_frontier_cells,
        )
    )
    if not path:
        out["reason"] = "no_path"
        return out
    goal = path[-1]
    if goal != last_goal:
        out["new_goal"] = 1
        out["last_goal"] = goal
    # Longest straight look-ahead (<= 0.75 m) whose footprint is map-clear. Path cells are
    # individually radius-clear, so the first cell is always an acceptable fallback; this
    # avoids corner-cutting shortcuts that blocked every segment in the 600 s run.
    target = path[1] if len(path) > 1 else goal
    for point in path[1:]:
        if math.dist(pose[:2], point) > 0.75:
            break
        if grid.segment_clear(pose[:2], point, radius_m):
            target = point
    out.update(goal=goal, target=target, path_length=len(path))
    if len(path) > 1 and math.dist(pose[:2], target) > 0.5 and not grid.segment_clear(
        pose[:2], target, radius_m
    ):
        out.update(blocked=1, last_goal=None, reason="map_segment")
        return out
    gt_block = first_blocked_point(
        guard_monitor,
        pose[:2],
        target,
        sample_step_m=resolution / 2.0,
        required_m=guard_monitor.robot_radius_m,
    )
    if gt_block is not None:
        out.update(blocked=1, last_goal=None, reason="gt_guard")
        return out
    heading = math.atan2(target[1] - pose[1], target[0] - pose[0])
    error = (heading - pose[2] + math.pi) % (2 * math.pi) - math.pi
    if abs(error) > 0.2:
        if turn_min_m is not None and guard_monitor.minimum_clearance(pose[:2]) < turn_min_m:
            candidate = sensor_straight_recovery_candidate(
                grid,
                pose,
                radius_m,
                target=target,
            )
            if candidate is None:
                out.update(blocked=1, reason="sensor_recovery_unavailable")
                return out
            recovery = guarded_straight_recovery_candidate(
                candidate,
                pose,
                guard_monitor,
                resolution,
                turn_min_m,
            )
            if recovery is not None:
                out.update(
                    cmd=recovery,
                    reason="straight_recovery",
                )
                return out
            # This is pose-local, not goal-local. Keep the planner result and goals
            # unchanged so an unresolvable tight pose does not churn or exhaust frontiers.
            out.update(blocked=1, reason="gt_turn_guard_blocked")
            return out
        out["cmd"] = (0.0, 0.0, max(-0.5, min(0.5, 1.5 * error)))
    else:  # keep correcting heading while driving so the base does not arc into walls
        out["cmd"] = (0.4, 0.0, max(-0.5, min(0.5, 1.5 * error)))
    return out


def sensor_straight_recovery_candidate(
    grid,
    pose,
    radius_m: float,
    distance_m: float = 0.3,
    target: tuple[float, float] | None = None,
):
    """Choose one map-clear straight candidate, preferring the target hemisphere."""

    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    directions = ((1.0, 0.0), (-1.0, 0.0))
    if target is not None:
        target_heading = math.atan2(target[1] - pose[1], target[0] - pose[0])
        if math.cos(target_heading - pose[2]) < 0.0:
            directions = tuple(reversed(directions))
    for body_x, body_y in directions:
        world_dx = cosine * body_x - sine * body_y
        world_dy = sine * body_x + cosine * body_y
        endpoint = (
            pose[0] + distance_m * world_dx,
            pose[1] + distance_m * world_dy,
        )
        if not grid.segment_clear(pose[:2], endpoint, radius_m):
            continue
        return body_x, body_y, endpoint
    return None


def guarded_straight_recovery_candidate(
    candidate,
    pose,
    guard_monitor,
    resolution: float,
    turn_min_m: float,
    speed_m_s: float = 0.2,
) -> tuple[float, float, float] | None:
    """Apply one final GT veto to an already sensor-selected candidate."""

    if candidate is None:
        return None
    body_x, body_y, endpoint = candidate
    if first_blocked_point(
        guard_monitor,
        pose[:2],
        endpoint,
        sample_step_m=resolution / 2.0,
        required_m=guard_monitor.robot_radius_m,
    ) is not None:
        return None
    if guard_monitor.minimum_clearance(endpoint) < turn_min_m:
        return None
    return speed_m_s * body_x, speed_m_s * body_y, 0.0


def straight_recovery(
    grid,
    pose,
    radius_m: float,
    guard_monitor,
    resolution: float,
    turn_min_m: float,
    distance_m: float = 0.3,
    speed_m_s: float = 0.2,
) -> tuple[float, float, float] | None:
    """Choose one sensor candidate, then apply the independent final veto."""

    candidate = sensor_straight_recovery_candidate(
        grid, pose, radius_m, distance_m=distance_m
    )
    return guarded_straight_recovery_candidate(
        candidate,
        pose,
        guard_monitor,
        resolution,
        turn_min_m,
        speed_m_s=speed_m_s,
    )


class FrontierRecovery:
    """Bound longitudinal recovery by distance, time, and fresh planner evidence."""

    def __init__(self):
        self.anchor = None
        self.active = None
        self.attempted = {}
        self.attempts = 0
        self.interrupted = None
        self.vetoed = None

    @staticmethod
    def _veto_stop(step, result, version, reason, status):
        return {**step, "cmd": (0.0, 0.0, 0.0), "blocked": 1, "reason": reason,
                "final_veto": True, "recovery_status": status,
                "recovery_replan": result.grid_version < version}

    def stop_after_veto(self, step, result, version, reason):
        self.active = None
        self.vetoed = (version, result.request_id, reason)
        return self._veto_stop(step, result, version, reason, "safety_veto")

    def hold_for_fresh_plan(self, step, result, version):
        if self.vetoed is None:
            return None
        evidence_version, request_id, reason = self.vetoed
        if result.grid_version > evidence_version and result.request_id > request_id:
            self.vetoed = None
            return None
        return self._veto_stop(step, result, version, reason, "waiting_for_fresh_plan")

    def apply(
        self, step, result, grid, version, pose, guard, resolution, retreat_min,
        turn_min, now, *, preferred=None,
    ):
        if self.active is None and self.anchor is not None and math.dist(self.anchor, pose[:2]) >= 0.2:
            self.anchor = None
            self.attempted.clear()
            self.attempts = 0
            self.interrupted = None
        drive, turn = grid._route_masks

        def swept_candidate(candidate):
            sign, _, endpoint = candidate
            heading = math.atan2(endpoint[1] - pose[1], endpoint[0] - pose[0])
            error = math.remainder(heading - pose[2] - (math.pi if sign < 0 else 0), math.tau)
            if abs(error) > 0.15 or not mask_at(grid, turn, endpoint):
                return None
            stop = endpoint
            if abs(error) > 1e-6:
                distance = math.dist(pose[:2], endpoint)
                stop = (pose[0] + sign * distance * math.cos(pose[2]),
                        pose[1] + sign * distance * math.sin(pose[2]))
            if mask_at(grid, turn, stop) and mask_segment(grid, drive, pose[:2], stop):
                return sign, 0.0, stop
            return None

        def veto(candidate):
            if retreat_min is not None and guard.minimum_clearance(pose[:2]) < retreat_min:
                return None
            return guarded_straight_recovery_candidate(candidate, pose, guard, resolution, turn_min)

        def stopped(reason, goal, detail):
            return {**step, "cmd": (0.0, 0.0, 0.0), "blocked": 1, "reason": reason,
                    "goal": goal, "recovery_status": detail, "recovery_replan": result.grid_version < version}

        def moving(command, endpoint, goal):
            return {**step, "cmd": command, "target": endpoint, "goal": goal,
                    "blocked": 0, "reason": "straight_recovery", "last_goal": None}

        if self.active is not None:
            candidate, deadline, goal, last_clear_version = self.active
            sign, _, endpoint = candidate
            if math.dist(pose[:2], endpoint) <= 0.04 and mask_at(grid, turn, pose[:2]):
                self.active = None
                return {**step, "reason": "recovery_complete", "last_goal": None}
            swept = swept_candidate(candidate) if now < deadline else None
            if swept is not None:
                command = veto(swept)
                if command is not None:
                    self.active = (candidate, deadline, goal, version)
                    return moving(command, endpoint, goal)
                return self.stop_after_veto({**step, "goal": goal}, result, version, "gt_turn_guard_blocked")
            self.active = None
            detail = "motion_deadline" if now >= deadline else "sensor_path_changed"
            # A changed map can invalidate an endpoint without any GT veto.
            # Replan using that new evidence, not a second yet-unseen frame.
            checked_version = last_clear_version if detail == "sensor_path_changed" else version
            self.interrupted = self.attempted[sign] = (checked_version, result.request_id)
            return stopped("sensor_recovery_unavailable", goal, detail)

        if self.interrupted is not None:
            evidence_version, request_id = self.interrupted
            if result.grid_version <= evidence_version or result.request_id <= request_id:
                return stopped("sensor_recovery_unavailable", step["goal"], "waiting_for_fresh_plan")
            self.interrupted = None

        self.anchor = self.anchor if self.anchor is not None else pose[:2]
        if self.attempts >= 4:
            return stopped("sensor_recovery_unavailable", step["goal"], "attempt_budget")
        signs = (preferred[0], -preferred[0]) if preferred else (1, -1)
        for sign in signs:
            previous = self.attempted.get(sign)
            if previous is not None and (result.grid_version <= previous[0] or result.request_id <= previous[1]):
                continue
            if preferred and sign == preferred[0]:
                candidate = preferred
                swept = swept_candidate(candidate)
            else:
                for distance in (0.6, 0.5, 0.4, 0.3):
                    endpoint = (pose[0] + sign * distance * math.cos(pose[2]),
                                pose[1] + sign * distance * math.sin(pose[2]))
                    candidate = (sign, 0.0, endpoint)
                    swept = swept_candidate(candidate)
                    if swept is not None:
                        break
            if swept is None:
                continue
            # The first sensor-feasible direction is the only one submitted to the guard.
            self.attempted[sign] = (version, result.request_id)
            self.attempts += 1
            command = veto(swept)
            if command is None:
                return self.stop_after_veto(step, result, version, "gt_turn_guard_blocked")
            self.active = (candidate, now + 5.0, step["goal"], version)
            return moving(command, candidate[2], step["goal"])
        return stopped("sensor_recovery_unavailable", step["goal"], "no_fresh_sensor_candidate")


def plan_step_from_result(
    result: PlannerResult | None,
    *,
    expected_request_id: int,
    grid,
    grid_version: int,
    coverage_version: int,
    pose,
    radius_m: float,
    guard_monitor,
    resolution: float,
    last_goal,
    retreat_below_m=None,
    turn_min_m=None,
    now=None,
) -> dict:
    """Revalidate one immutable planner result against the current safety state.

    Version drift is not unsafe by itself. Recheck the complete remaining path
    and the commanded motion against current state before allowing movement.
    Camera coverage only biases frontier selection, but a stale frontier goal
    must still be a frontier on the current map.
    """

    pending = {
        "cmd": (0.0, 0.0, 0.0),
        "goal": None,
        "target": None,
        "path_length": 0,
        "blocked": 0,
        "new_goal": 0,
        "last_goal": last_goal,
        "reason": "planner_pending",
    }
    if result is None:
        return pending
    if result.request_id != expected_request_id or result.error is not None:
        pending["reason"] = "planner_stale" if result.error is None else "planner_error"
        return pending
    recovery = getattr(grid, "_frontier_recovery", None)
    if result.mode == "frontier" and recovery is not None:
        hold = recovery.hold_for_fresh_plan(pending, result, grid_version)
        if hold is not None:
            return hold
    path = [tuple(float(value) for value in point) for point in result.path]
    if path and any(
        len(point) != 2 or not all(math.isfinite(value) for value in point)
        for point in path
    ):
        pending["reason"] = "planner_unsafe"
        return pending
    if path and result.turn_feasible:
        return follow_feasible_frontier(
            result, path, pending, grid, grid_version, pose, radius_m,
            guard_monitor, resolution, last_goal, retreat_below_m, turn_min_m,
            time.monotonic() if now is None else now,
        )
    if path:
        nearest = min(
            range(len(path)), key=lambda index: math.dist(pose[:2], path[index])
        )
        if math.dist(pose[:2], path[nearest]) > max(0.5, 4.0 * grid.resolution):
            pending["reason"] = "planner_stale"
            return pending
        path = [(float(pose[0]), float(pose[1])), *path[nearest + 1 :]]
        if len(path) == 1:
            pending.update(reason="at_goal", blocked=0)
            return pending
        for start, goal in zip(path, path[1:]):
            distance = math.dist(start, goal)
            steps = max(1, int(math.ceil(distance / max(grid.resolution / 2.0, 1e-6))))
            # The current footprint may already be inside newly inflated map
            # geometry. Permit an immediate escape, but validate every sampled
            # point after the first; later segments retain the normal full check.
            valid = grid.clear_at(goal, radius_m)
            for index in range(1, steps + 1):
                fraction = index / steps
                point = (
                    start[0] + fraction * (goal[0] - start[0]),
                    start[1] + fraction * (goal[1] - start[1]),
                )
                if not grid.clear_at(point, radius_m):
                    valid = False
                    break
            if not valid:
                pending["reason"] = "planner_unsafe"
                return pending
        if result.mode == "frontier" and result.grid_version != int(grid_version):
            goal_cell = grid.world_to_cell(*path[-1])
            if goal_cell is None or not grid._frontier(goal_cell, radius_m):
                pending.update(reason="frontier_explored", blocked=0)
                return pending
    return plan_step(
        grid,
        pose,
        radius_m,
        guard_monitor,
        resolution,
        last_goal,
        retreat_below_m=retreat_below_m,
        turn_min_m=turn_min_m,
        planned_path=path,
    )


def follow_feasible_frontier(
    result, path, pending, grid, version, pose, radius, guard, resolution,
    last_goal, retreat_min, turn_min, now,
):
    key = version, radius, turn_min
    if getattr(grid, "_route_mask_key", None) != key:
        grid._route_masks = route_masks(grid, radius, turn_min)
        grid._route_mask_key = key
    drive, turn = grid._route_masks
    if not hasattr(grid, "_frontier_recovery"):
        grid._frontier_recovery = FrontierRecovery()
    recovery = grid._frontier_recovery

    def recover(step, preferred=None):
        return recovery.apply(step, result, grid, version, pose, guard, resolution,
                              retreat_min, turn_min, now, preferred=preferred)

    if recovery.active is not None:
        return recover(pending)
    goal = path[-1]
    turnable = mask_at(grid, turn, pose[:2])
    if turnable and math.dist(pose[:2], goal) <= (0.04 if result.relocation else 0.15):
        return {**pending, "reason": "at_goal", "goal": goal}
    if result.relocation:
        heading = math.atan2(goal[1] - pose[1], goal[0] - pose[0])
        error = math.remainder(heading - pose[2], math.tau)
        if (
            min(abs(error), math.pi - abs(error)) > 0.15
            or not mask_at(grid, turn, goal)
            or not mask_segment(grid, drive, pose[:2], goal)
        ):
            return {**pending, "reason": "planner_unsafe"}
        sign = 1 if abs(error) < math.pi / 2 else -1
        return recover({**pending, "goal": goal, "target": goal, "reason": "gt_turn_guard_blocked"},
                       preferred=(sign, 0.0, goal))
    route_key = result.request_id, result.started_pose, result.path
    active_key, index = getattr(grid, "_active_frontier_leg", (None, 1))
    if active_key != route_key:
        index = 1
    arrived = math.dist(pose[:2], path[index]) <= 0.09
    if (arrived and turnable and index + 1 < len(path)
            and mask_segment(grid, drive, pose[:2], path[index + 1])):
        index += 1
    grid._active_frontier_leg = route_key, index
    target = path[index]
    if not mask_segment(grid, drive, pose[:2], target):
        return {**pending, "reason": "planner_unsafe"}
    distance = math.dist(pose[:2], target)
    head = math.atan2(target[1] - pose[1], target[0] - pose[0])
    error = math.remainder(head - pose[2], math.tau)
    out = {
        **pending, "goal": goal, "target": target, "path_length": len(path),
        "last_goal": goal, "new_goal": int(last_goal != goal), "reason": None,
    }
    # The controller commands body-forward motion, not the ideal line to the
    # waypoint. Check the actual heading before entering a narrow straight leg.
    projected_stop = (pose[0] + distance * math.cos(pose[2]),
                      pose[1] + distance * math.sin(pose[2]))
    swept_clear = (abs(error) <= 0.2 and mask_at(grid, turn, projected_stop)
                   and mask_segment(grid, drive, pose[:2], projected_stop))
    if turnable and (abs(error) > 0.025 or not swept_clear) and abs(error) > 1e-6:
        if guard.minimum_clearance(pose[:2]) >= turn_min:
            return {**out, "cmd": (0.0, 0.0, math.copysign(min(0.5, max(0.15, 1.5 * abs(error))), error))}
        return recovery.stop_after_veto(out, result, version, "gt_turn_guard_blocked")
    if not swept_clear:
        return {**out, "reason": "planner_unsafe", "blocked": 1}
    if first_blocked_point(
        guard, pose[:2], projected_stop, sample_step_m=resolution / 2,
        required_m=max(guard.robot_radius_m, retreat_min or 0),
    ) is not None:
        return recovery.stop_after_veto(out, result, version, "gt_guard")
    return {**out, "cmd": (0.35, 0.0, 0.0)}


def mark_visited_frontier(step, result, grid, excluded):
    if (
        step["reason"] != "at_goal" or result is None
        or not result.turn_feasible or result.relocation
    ):
        return
    cell = grid.world_to_cell(*step["goal"])
    span = math.ceil(0.9 / grid.resolution)
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            if math.hypot(dx, dy) * grid.resolution <= 0.9:
                excluded.add((cell.x + dx, cell.y + dy))


def discard_planner_result(step: dict) -> bool:
    """Whether the cached plan must be thrown away so the next tick replans."""

    if step.get("final_veto"):
        return bool(step.get("recovery_replan"))
    return bool(step.get("recovery_replan")) or step.get("reason") in {
        "gt_guard",
        "map_segment",
        "planner_error",
        "planner_stale",
        "planner_unsafe",
        "no_path",
        "goal_abandoned",
        "recovery_complete",
        "at_goal",
        "frontier_explored",
        "frontier_safety_timeout",
        "frontier_lookaround_timeout",
    }


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--world", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-s", type=float, default=600.0)
    parser.add_argument("--size", type=float, nargs=2, default=(32.0, 22.0))
    parser.add_argument("--origin", type=float, nargs=2, default=(-16.0, -11.0))
    parser.add_argument("--resolution", type=float, default=0.1)
    parser.add_argument("--robot-radius-m", type=float, default=0.5)
    parser.add_argument("--guard-margin-m", type=float, default=0.1)
    parser.add_argument("--retreat-margin-m", type=float, default=0.12)
    parser.add_argument("--turn-margin-m", type=float, default=0.25)
    parser.add_argument("--plan-margin-m", type=float, default=0.15)
    parser.add_argument("--max-range-m", type=float, default=5.0)
    parser.add_argument("--min-obstacle-z-m", type=float, default=0.025)
    parser.add_argument("--ground-tolerance-m", type=float, default=0.05)
    parser.add_argument("--terrain-model", default="flat_floor", choices=("flat_floor",))
    parser.add_argument("--ground-z-m", type=float, default=0.0)
    parser.add_argument("--detector-socket", default=None)
    parser.add_argument("--detect-every-s", type=float, default=3.0)
    parser.add_argument("--revisit-s", type=float, default=240.0)
    parser.add_argument("--revisit-target-s", type=float, default=60.0)
    parser.add_argument("--frontier-stall-s", type=float, default=60.0)
    parser.add_argument("--scan-period-s", type=float, default=0.7)
    parser.add_argument("--scan-max-points", type=int, default=4000)
    return parser.parse_args(argv)


def spin_odom_executor(executor, shutdown_exception) -> None:
    try:
        executor.spin()
    except shutdown_exception:
        pass


def publish_stop_if_context_available(publisher, message, context) -> bool:
    if not context.ok():
        return False
    try:
        publisher.publish(message)
    except Exception:
        if context.ok():
            raise
        return False
    return True


def run_exploration_loop(
    node,
    *,
    deadline: float,
    rclpy,
    now=time.monotonic,
    after_tick=None,
) -> str:
    """Drive until the deadline, terminal non-success, or ROS shutdown."""

    executor_module = getattr(rclpy, "executors", None)
    external_shutdown = getattr(executor_module, "ExternalShutdownException", KeyboardInterrupt)
    next_log = 0.0
    try:
        while rclpy.ok():
            remaining = deadline - now()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(0.05, remaining))
            if not rclpy.ok():
                return "ros_shutdown"
            if now() >= deadline:
                break
            node.drive()
            current = now()
            if current >= next_log:
                diagnostic = getattr(node, "last_diagnostic", None)
                if node.odom_received:
                    node.path.update(node.pose[:2])
                node.get_logger().info(f"explore telemetry: {diagnostic}")
                next_log = current + 1.0
            if node.frontier_non_progress.terminal_non_success:
                return "frontier_non_success"
            if after_tick is not None:
                after_tick()
        return "deadline" if rclpy.ok() else "ros_shutdown"
    except (KeyboardInterrupt, external_shutdown):
        return "ros_shutdown"


def main(argv=None) -> int:
    args = parse(argv)
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2

    class ExploreNode(Node):
        def __init__(self):
            super().__init__("lp_frontier_explorer")
            self.grid = OccupancyGrid2D(
                size=args.size,
                resolution=args.resolution,
                origin=args.origin,
                max_range_m=args.max_range_m,
                min_z_m=args.min_obstacle_z_m,
                terrain_model=args.terrain_model,
                ground_z_m=args.ground_z_m,
                ground_tolerance_m=args.ground_tolerance_m,
            )
            self.grid_version = 0
            self.coverage_version = 0
            self.pose_version = 0
            self.planner = PlannerClient()
            self.planner_result = None
            self.planner_next_id = 0
            self.planner_submissions = 0
            self.planner_submission_s: list[float] = []
            self.planner_results_s: list[float] = []
            self.pose = (0.0, 0.0, 0.0)
            self.initial_odom_pose = None
            self.initial_world_pose = None
            self.odom_received = False
            self.scan_count = 0
            self.scan_sync_rejections = {}
            self.goal_count = 0
            self.last_goal = None
            self.goal_progress = GoalProgress(args.frontier_stall_s)
            self.frontier_non_progress = FrontierNonProgress(args.frontier_stall_s)
            self.abandoned_frontier_cells = set()
            self.no_path_scan = NoPathScan()
            self.blocked_segments = 0
            self.path = PathLength()
            self.stall_dumps = 0
            self.stall_since = None
            self.last_stall_dump = -1e9
            self.stall_marks = []
            self.t0 = time.monotonic()
            self.world_gt = build_world(args.world, args.seed)
            self.collision_monitor = CollisionMonitor(
                self.world_gt, robot_radius_m=args.robot_radius_m
            )
            self.guard_monitor = CollisionMonitor(
                self.world_gt, robot_radius_m=args.robot_radius_m + args.guard_margin_m
            )
            self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
            self.pose_history = PoseHistory()
            self.transform_history = TransformHistory()
            self.pose_lock = threading.Lock()
            sensor_profile = build_profile()
            self.sensor_profile = sensor_profile
            self.depth_in_base = sensor_poses(sensor_profile)["depth_optical"]
            self.lidar_in_base = np.eye(4)
            self.lidar_in_base[:3, 3] = np.asarray(
                sensor_profile["mounts"]["lidar_xyz_m"], dtype=float
            )
            # Odometry gets its own node and thread: the mapping callbacks below can block the
            # main executor for seconds, and a stale pose smears every camera frame and command.
            self.odom_node = rclpy.create_node("lp_odom_listener")
            self.odom_node.create_subscription(Odometry, "/odom", self.on_odom, 200)
            self.odom_executor = SingleThreadedExecutor()
            self.odom_executor.add_node(self.odom_node)
            self.odom_thread = threading.Thread(
                target=spin_odom_executor,
                args=(self.odom_executor, ExternalShutdownException),
                daemon=True,
            )
            self.odom_thread.start()
            self.scan_subscription = self.create_subscription(
                PointCloud2, "/scan_cloud", self.on_scan, 10
            )
            self.last_scan_integration = -math.inf
            self.last_depth_mapping = -math.inf
            self.last_depth_mapping_stamp = -math.inf
            self.registry_footprints = deque(maxlen=4)
            self.lidar_stamp = self.rgb_stamp = self.depth_stamp = None
            self.rgb = self.rgb_K = self.depth = self.depth_K = None
            self.rgb_buffer, self.depth_buffer = StampBuffer(8), StampBuffer(8)
            self.pair_gaps = []
            self.observation_telemetry = ObservationTelemetry()
            self.sensor_callback_telemetry = SensorCallbackTelemetry()
            self.lidar_points = np.empty((0, 3))
            self.observer = None
            self.detector_busy = False
            self.detector_thread = None
            self.camera_coverage = CameraCoverage(self.grid)
            self.last_camera_coverage_t = -math.inf
            self.goal_lookaround = None
            self.lookaround_goal = None
            self.completed_lookarounds = set()
            self.skip_counts = {}
            self.revisit_queue = []
            self.revisit_current = None
            self.revisit_completed = []
            self.revisit_unconfirmed = []
            self.revisit_started = False
            if args.detector_socket:
                from modules.perception.ladder_remote import RemoteDetector

                detector = RemoteDetector(
                    args.detector_socket,
                    ready_timeout=240.0,
                    request_timeout=60.0,
                )
                self.observer = LadderObserver(
                    detector,
                    Path(args.out) / "memory.sqlite",
                    out_path=Path(args.out) / "ladders.json",
                    base_z_m=float(self.world_gt.spawn["z"]),
                    detect_every_s=args.detect_every_s,
                    diagnostic_dir=Path(args.out)
                    / f"detector_frames-{os.environ.get('RK_JOB_ID', 'local')}",
                    snapshot_dir=Path(args.out)
                    / f"snapshots-{os.environ.get('RK_JOB_ID', 'local')}",
                )
                self.rgb_subscription = self.create_subscription(
                    Image, "/camera_depth/head/color/image_raw", self.on_rgb, 5
                )
                self.create_subscription(
                    CameraInfo,
                    "/camera_depth/head/color/camera_info",
                    self.on_rgb_info,
                    5,
                )
            self.depth_subscription = self.create_subscription(
                Image, "/camera_depth/head/depth/image_rect_raw", self.on_depth, 5
            )
            self.create_subscription(
                CameraInfo,
                "/camera_depth/head/depth/camera_info",
                self.on_depth_info,
                5,
            )

        def on_odom(self, message):
            position = message.pose.pose.position
            orientation = message.pose.pose.orientation
            sine = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
            cosine = 1.0 - 2.0 * (orientation.y**2 + orientation.z**2)
            odom_pose = (position.x, position.y, math.atan2(sine, cosine))
            if self.initial_odom_pose is None:
                self.initial_odom_pose = odom_pose
            world_pose = odom_pose_to_world(odom_pose, self.world_gt.spawn)
            stamp = message.header.stamp
            stamp_s = stamp.sec + 1e-9 * stamp.nanosec
            self.pose_history.add(stamp_s, world_pose)
            base_to_world = odom_state_to_world_transform(
                (
                    position.x,
                    position.y,
                    position.z,
                    orientation.x,
                    orientation.y,
                    orientation.z,
                    orientation.w,
                ),
                self.world_gt.spawn,
            )
            self.transform_history.add(stamp_s, base_to_world)
            with self.pose_lock:
                self.pose = world_pose
                self.pose_version += 1
                if self.initial_world_pose is None:
                    self.initial_world_pose = world_pose
                self.collision_monitor.observe(world_pose[:2], world_pose[2])
            self.odom_received = True

        def on_scan(self, message):
            stamp = message.header.stamp
            stamp_s = stamp.sec + 1e-9 * stamp.nanosec
            token = self.sensor_callback_telemetry.begin(
                "lidar", stamp_s=stamp_s, now_s=time.monotonic()
            )
            outcome = "exception"
            try:
                if not self.odom_received:
                    outcome = "odom_not_ready"
                    return
                local_points = point_cloud_xyz(message, max_points=20000)
                self.lidar_points = np.asarray(local_points, dtype=float)
                self.lidar_stamp = stamp_s
                now = time.monotonic()
                if now - self.last_scan_integration < args.scan_period_s:
                    outcome = "integration_throttled"
                    return  # mapping at ~1 Hz is plenty; every scan starved odometry
                self.last_scan_integration = now
                step = max(1, len(local_points) // args.scan_max_points)
                before = self.grid.data.copy()
                integrated, sync_reason = integrate_stamped_scan(
                    self.grid,
                    local_points[::step],
                    stamp_s=self.lidar_stamp,
                    base_transform_history=self.transform_history,
                    lidar_in_base=self.lidar_in_base,
                    self_exclusion_m=0.9,
                )
                if sync_reason is not None:
                    self.scan_sync_rejections[sync_reason] = (
                        self.scan_sync_rejections.get(sync_reason, 0) + 1
                    )
                    outcome = f"sync_{sync_reason}"
                    return
                if not np.array_equal(before, self.grid.data):
                    self.grid_version += 1
                outcome = "ok"
            except ValueError as error:
                outcome = "invalid_scan"
                self.get_logger().warning(f"ignored invalid scan: {error}")
                return
            finally:
                if "integrated" in locals():
                    self.scan_count += integrated
                self.sensor_callback_telemetry.finish(
                    token, now_s=time.monotonic(), outcome=outcome
                )

        def on_rgb_info(self, message):
            self.rgb_K = np.asarray(message.k, dtype=float).reshape(3, 3)

        def on_depth_info(self, message):
            self.depth_K = np.asarray(message.k, dtype=float).reshape(3, 3)

        def on_depth(self, message):
            stamp = message.header.stamp
            stamp_s = stamp.sec + 1e-9 * stamp.nanosec
            token = self.sensor_callback_telemetry.begin(
                "depth", stamp_s=stamp_s, now_s=time.monotonic()
            )
            outcome = "exception"
            try:
                self.depth = decode_image(
                    message.data, message.width, message.height, message.encoding
                )
                self.depth_stamp = stamp_s
                now = time.monotonic()
                self.depth_buffer.add(self.depth_stamp, (self.depth, now))
                if (self.depth_K is not None and self.odom_received
                        and stamp_s > self.last_depth_mapping_stamp
                        and now - self.last_depth_mapping >= args.scan_period_s):
                    self.last_depth_mapping = now
                    self.last_depth_mapping_stamp = stamp_s
                    if integrate_stamped_depth(
                        self.grid, self.depth, self.depth_K, stamp_s=stamp_s,
                        latest_pose_stamp_s=self.pose_history.latest_stamp,
                        base_transform_history=self.transform_history, depth_in_base=self.depth_in_base,
                        max_age_s=2 * args.scan_period_s, min_returns=2,
                    ):
                        self.grid_version += 1
                self.try_observe()
                outcome = "ok"
            except ValueError as error:
                outcome = "invalid_image"
                self.get_logger().warning(f"ignored invalid depth image: {error}")
            finally:
                self.sensor_callback_telemetry.finish(
                    token, now_s=time.monotonic(), outcome=outcome
                )

        def on_rgb(self, message):
            stamp = message.header.stamp
            stamp_s = stamp.sec + 1e-9 * stamp.nanosec
            token = self.sensor_callback_telemetry.begin(
                "rgb", stamp_s=stamp_s, now_s=time.monotonic()
            )
            outcome = "exception"
            try:
                try:
                    self.rgb = decode_image(
                        message.data, message.width, message.height, message.encoding
                    )
                except ValueError as error:
                    outcome = "invalid_image"
                    self.get_logger().warning(f"ignored invalid rgb image: {error}")
                    return
                self.rgb_stamp = stamp_s
                self.rgb_buffer.add(self.rgb_stamp, (self.rgb, time.monotonic()))
                now = time.monotonic()
                if now - self.last_camera_coverage_t >= 2.0 and self.odom_received:
                    if self.rgb_K is not None:
                        fov = 2.0 * math.atan2(message.width, 2.0 * self.rgb_K[0, 0])
                        before = (frozenset(self.camera_coverage.viewed), frozenset(self.camera_coverage.obstacles))
                        self.camera_coverage.observe(self.pose, fov)
                        after = (frozenset(self.camera_coverage.viewed), frozenset(self.camera_coverage.obstacles))
                        if before != after:
                            self.coverage_version += 1
                    self.last_camera_coverage_t = now
                self.try_observe()
                outcome = "ok"
            finally:
                self.sensor_callback_telemetry.finish(
                    token, now_s=time.monotonic(), outcome=outcome
                )

        def try_observe(self):
            if self.observer is None:
                return
            ready = (
                self.odom_received
                and self.rgb_K is not None
                and self.depth_K is not None
                and self.depth is not None
                and len(self.lidar_points) > 0
            )
            lidar_stamp = self.lidar_stamp
            pair = pair_nearest(self.rgb_buffer, self.depth_buffer, 0.2)
            rgb_stamp = depth_stamp = rgb_image = depth_image = None
            rgb_received_s = depth_received_s = None
            if pair is not None:
                (rgb_stamp, rgb_payload), (depth_stamp, depth_payload), gap, _ = pair
                rgb_image, rgb_received_s = rgb_payload
                depth_image, depth_received_s = depth_payload
                pair_key = (rgb_stamp, depth_stamp)
                if len(self.pair_gaps) < 2000 and pair_key not in getattr(
                    self, "_reported_pair_keys", set()
                ):
                    self.pair_gaps.append(round(gap, 4))
                    if not hasattr(self, "_reported_pair_keys"):
                        self._reported_pair_keys = set()
                    self._reported_pair_keys.add(pair_key)
            camera_pose = lidar_pose = None
            if ready and rgb_stamp is not None and lidar_stamp is not None:
                camera_pose = self.pose_history.at(rgb_stamp)
                lidar_pose = self.pose_history.at(lidar_stamp)
            now_s = time.monotonic()
            reason = observation_skip_reason(
                ready=ready,
                due=self.observer.due(now_s),
                busy=self.detector_busy,
                rgb_stamp=rgb_stamp,
                depth_stamp=depth_stamp,
                lidar_stamp=lidar_stamp,
                camera_pose=camera_pose,
                lidar_pose=lidar_pose,
            )
            self.observation_telemetry.record(
                reason=reason,
                now_s=now_s,
                rgb_stamp=rgb_stamp,
                depth_stamp=depth_stamp,
                rgb_received_s=rgb_received_s,
                depth_received_s=depth_received_s,
                due_remaining_s=max(
                    0.0,
                    self.observer.last_detection_t
                    + self.observer.detect_every_s
                    - now_s,
                ),
            )
            if reason is not None:
                self.skip_counts[reason] = self.skip_counts.get(reason, 0) + 1
                return
            self.detector_busy = True
            snapshot = (
                rgb_image.copy(),
                self.rgb_K.copy(),
                depth_image.copy(),
                self.depth_K.copy(),
                self.lidar_points.copy(),
                tuple(camera_pose),
                tuple(lidar_pose),
                rgb_stamp,
            )
            self.detector_thread = threading.Thread(
                target=self.observe_async, args=snapshot, daemon=True
            )
            self.detector_thread.start()

        def observe_async(
            self, rgb, rgb_K, depth, depth_K, lidar_points, pose, lidar_pose, stamp_s
        ):
            try:
                frame = self.observer.observe_frame(
                    rgb,
                    rgb_K,
                    depth,
                    depth_K,
                    lidar_points,
                    pose,
                    lidar_pose=lidar_pose,
                )
                if frame:
                    records = tuple(self.observer.registry.get(tag) for tag in {item["tag"] for item in frame})
                    self.registry_footprints.append((stamp_s, records))
                    self.get_logger().info(
                        "ladder observations: "
                        + ", ".join(
                            f"{item['tag']} source={item['source']['points']} "
                            f"revisit={item['revisit_count']}"
                            for item in frame
                        )
                    )
            except Exception as error:
                self.get_logger().warning(f"ladder detector frame failed: {error}")
            finally:
                self.detector_busy = False

        def _finish_lookaround(self, now):
            command = self.goal_lookaround.command(at_goal=True, now=now)
            if command is not None:
                return command
            goal = self.lookaround_goal
            self.goal_lookaround = None
            self.lookaround_goal = None
            if goal is not None:
                self.completed_lookarounds.add(tuple(round(value, 1) for value in goal))
            if self.revisit_current is not None:
                record = self.observer.registry.get(self.revisit_current["tag"])
                views = len(self.observer.viewpoints.get(record.tag, []))
                if views > self.revisit_current["views_before"]:
                    self.revisit_completed.append(record.tag)
                else:
                    self.revisit_unconfirmed.append(record.tag)
                self.revisit_current = None
            self.last_goal = None
            return 0.0, 0.0, 0.0

        def _start_revisit_tour(self):
            self.revisit_started = True
            records = self.observer.registry.all() if self.observer is not None else []
            self.revisit_queue = [
                {
                    "tag": record.tag,
                    "pose": record.pose,
                    "observations_before": record.observations,
                    "views_before": len(self.observer.viewpoints.get(record.tag, [])),
                }
                for record in select_revisit_records(
                    records,
                    views={t: len(v) for t, v in self.observer.viewpoints.items()},
                )
            ]

        def _revisit_snapshot(self):
            if not self.revisit_queue and self.revisit_current is None:
                return None
            if self.revisit_current is not None and revisit_expired(
                getattr(self, "revisit_started_at", None),
                time.monotonic(),
                args.revisit_target_s,
            ):
                self.revisit_unconfirmed.append(self.revisit_current["tag"])
                self.revisit_current = None
                if not self.revisit_queue:
                    return None
            if self.revisit_current is None:
                if not self.revisit_queue:
                    return None
                self.revisit_current = min(
                    self.revisit_queue,
                    key=lambda item: (
                        item["views_before"] >= 2,
                        math.dist(self.pose[:2], item["pose"][:2]),
                    ),
                )
                self.revisit_queue.remove(self.revisit_current)
                self.revisit_started_at = time.monotonic()
            pin = self.revisit_current["pose"]
            previous = (
                self.observer.viewpoints.get(self.revisit_current["tag"], [])
                if self.observer is not None
                else []
            )
            return RevisitSnapshot(
                tag=str(self.revisit_current["tag"]),
                pin=tuple(float(value) for value in pin[:3]),
                previous_viewpoints=tuple(
                    (float(view[0]), float(view[1])) for view in previous
                ),
            )

        def _submit_plan(self, revisit_phase):
            if self.planner.busy or self.planner_result is not None:
                return
            started = time.monotonic()
            revisit = self._revisit_snapshot() if revisit_phase else None
            self.planner_next_id += 1
            request = make_planner_request(
                request_id=self.planner_next_id, grid=self.grid, grid_version=self.grid_version,
                pose=self.pose, pose_version=self.pose_version, camera_coverage=self.camera_coverage,
                coverage_version=self.coverage_version, excluded=self.abandoned_frontier_cells,
                settings=args, revisit=revisit,
            )
            if self.planner.submit(request):
                self.planner_submissions += 1
                self.planner_submission_s.append(time.monotonic() - started)
                if len(self.planner_submission_s) > 512:
                    del self.planner_submission_s[0]

        def drive(self):
            while self.registry_footprints:
                stamp_s, records = self.registry_footprints.popleft()
                if self.grid.project_ladder_keepouts(records, stamp_s=stamp_s):
                    self.grid_version += 1
            if not self.odom_received:
                self.last_diagnostic = {"pose": None, "goal": None}
                self.cmd.publish(Twist())
                return
            elapsed = time.monotonic() - self.t0
            revisit_phase = elapsed >= max(0.0, args.run_s - args.revisit_s)
            if revisit_phase and not self.revisit_started:
                self._start_revisit_tour()
            (
                self.revisit_current,
                self.revisit_started_at,
                self.planner_result,
                self.goal_lookaround,
                self.lookaround_goal,
                revisit_expired_now,
            ) = expire_revisit_state(
                current=self.revisit_current,
                unconfirmed=self.revisit_unconfirmed,
                started_at=getattr(self, "revisit_started_at", None),
                now=time.monotonic(),
                budget_s=args.revisit_target_s,
                planner_result=self.planner_result,
                lookaround=self.goal_lookaround,
                lookaround_goal=self.lookaround_goal,
            )
            if revisit_expired_now:
                # Invalidate a request that may still be inside the planner worker.
                # The one-tick stop is an explicit bounded failure, not an escape
                # claim based on stale or mismatched evidence.
                self.planner_next_id += 1
                self.last_goal = None
                self.last_diagnostic = {
                    "pose": self.pose,
                    "goal": None,
                    "cmd": (0.0, 0.0, 0.0),
                    "blocked": "revisit_expired",
                }
                self.cmd.publish(Twist())
                return
            if self.goal_lookaround is not None:
                now = time.monotonic()
                safe_turn = (
                    self.guard_monitor.minimum_clearance(self.pose[:2])
                    >= args.robot_radius_m + args.turn_margin_m
                    and self.grid.clear_at(
                        self.pose[:2],
                        args.robot_radius_m + args.plan_margin_m,
                    )
                )
                if safe_turn:
                    command = self._finish_lookaround(now)
                    lookaround_terminal = None
                else:
                    command = (0.0, 0.0, 0.0)
                    lookaround_step = {
                        "cmd": command,
                        "goal": self.lookaround_goal,
                        "blocked": 1,
                        "reason": "frontier_lookaround_unsafe",
                        "last_goal": self.last_goal,
                    }
                    (
                        self.planner_result,
                        self.goal_lookaround,
                        self.lookaround_goal,
                        terminal,
                    ) = handle_frontier_non_progress(
                        self.frontier_non_progress,
                        lookaround_step,
                        planner_mode="frontier" if not revisit_phase else "revisit",
                        pose=self.pose,
                        now=now,
                        planner_result=self.planner_result,
                        lookaround=self.goal_lookaround,
                        lookaround_goal=self.lookaround_goal,
                        grid=self.grid,
                        observation_tags=(
                            tuple(ladder["tag"] for ladder in self.observer.document()["ladders"])
                            if self.observer is not None
                            else ()
                        ),
                    )
                    if terminal:
                        self.last_goal = None
                    lookaround_terminal = lookaround_step if terminal else None
                blocked_reason = (
                    lookaround_terminal["reason"]
                    if lookaround_terminal is not None
                    else None if safe_turn else "frontier_lookaround_unsafe"
                )
                self.last_diagnostic = {
                    "pose": self.pose,
                    "goal": (
                        lookaround_terminal["goal"]
                        if lookaround_terminal is not None
                        else self.lookaround_goal
                    ),
                    "phase": "revisit_look" if revisit_phase else "goal_look",
                    "cmd": command,
                    "blocked": blocked_reason,
                    "terminal_non_success": lookaround_terminal is not None,
                    "terminal_source_reason": (
                        lookaround_terminal.get("terminal_source_reason")
                        if lookaround_terminal is not None
                        else None
                    ),
                    "success": (
                        False if lookaround_terminal is not None else None
                    ),
                }
                twist = Twist()
                twist.linear.x, twist.linear.y, twist.angular.z = command
                self.cmd.publish(twist)
                return
            completed = self.planner.poll()
            if completed is not None:
                if (
                    completed.mode == "revisit"
                    and completed.error is None
                    and not completed.path
                    and self.revisit_current is not None
                ):
                    self.revisit_unconfirmed.append(
                        self.revisit_current["tag"]
                    )
                    self.revisit_current = None
                    self.planner_result = None
                else:
                    self.planner_result = completed
                self.planner_results_s.append(float(completed.planning_s))
                if len(self.planner_results_s) > 512:
                    del self.planner_results_s[0]
            if (
                self.planner_result is None
                and not self.planner.busy
            ):
                self._submit_plan(revisit_phase)
            step = plan_step_from_result(
                self.planner_result,
                expected_request_id=self.planner_next_id,
                grid=self.grid,
                grid_version=self.grid_version,
                coverage_version=self.coverage_version,
                pose=self.pose,
                radius_m=args.robot_radius_m + args.plan_margin_m,
                guard_monitor=self.guard_monitor,
                resolution=args.resolution,
                last_goal=self.last_goal,
                retreat_below_m=args.robot_radius_m + args.retreat_margin_m,
                turn_min_m=args.robot_radius_m + args.turn_margin_m,
            )
            (
                self.planner_result,
                _,
                _,
                frontier_terminal,
            ) = handle_frontier_non_progress(
                self.frontier_non_progress,
                step,
                planner_mode=(
                    self.planner_result.mode
                    if self.planner_result is not None
                    else None
                ),
                pose=self.pose,
                now=time.monotonic(),
                planner_result=self.planner_result,
                lookaround=self.goal_lookaround,
                lookaround_goal=self.lookaround_goal,
                grid=self.grid,
                observation_tags=(
                    tuple(ladder["tag"] for ladder in self.observer.document()["ladders"])
                    if self.observer is not None
                    else ()
                ),
            )
            self.revisit_current, revisit_advanced = abandon_guarded_revisit(
                self.revisit_current,
                self.revisit_unconfirmed,
                reason=step["reason"],
                planner_mode=(
                    self.planner_result.mode
                    if self.planner_result is not None
                    else None
                ),
                goal=step["goal"],
            )
            if revisit_advanced:
                self.planner_result = None
            abandon_guarded_frontier(
                step,
                self.planner_result.mode if self.planner_result is not None else None,
                self.grid,
                self.abandoned_frontier_cells,
            )
            if step["reason"] in ("planner_stale", "planner_error", "planner_unsafe"):
                if (
                    self.planner_result is not None
                    and self.planner_result.mode == "revisit"
                    and self.planner_result.error is None
                    and not self.planner_result.path
                    and self.revisit_current is not None
                ):
                    self.revisit_unconfirmed.append(self.revisit_current["tag"])
                    self.revisit_current = None
                self.planner_result = None
            scan_command = self.no_path_scan.command(
                no_path=(
                    step["reason"] == "no_path"
                    and (
                        self.planner_result is None
                        or self.planner_result.mode == "frontier"
                    )
                ),
                allowed=(
                    self.guard_monitor.minimum_clearance(self.pose[:2])
                    >= args.robot_radius_m + args.turn_margin_m
                ),
                now=time.monotonic(),
                pose=self.pose,
            )
            if scan_command is not None:
                step.update(
                    cmd=scan_command,
                    blocked=0,
                    reason="no_path_scan",
                )
            if (
                goal_stall_blacklist_allowed(
                    revisit_phase=revisit_phase,
                    step=step,
                )
                and self.goal_progress.stalled(
                    step["goal"], self.pose, time.monotonic()
                )
            ):
                abandoned = self.grid.world_to_cell(*step["goal"])
                if abandoned is not None:
                    self.abandoned_frontier_cells.add((abandoned.x, abandoned.y))
                self.last_goal = None
                step.update(
                    cmd=(0.0, 0.0, 0.0),
                    blocked=1,
                    last_goal=None,
                    reason="goal_abandoned",
                )
            mark_visited_frontier(step, self.planner_result, self.grid, self.abandoned_frontier_cells)
            if discard_planner_result(step):
                self.planner_result = None
            if (
                goal_lookaround_allowed(step)
                and math.dist(self.pose[:2], step["goal"]) < 0.6
                and tuple(round(value, 1) for value in step["goal"])
                not in self.completed_lookarounds
                and self.grid.clear_at(self.pose[:2], 1.4)
                and self.guard_monitor.minimum_clearance(self.pose[:2])
                >= args.robot_radius_m + args.turn_margin_m
            ):
                self.goal_lookaround = LookAround()
                self.lookaround_goal = tuple(step["goal"])
                self.planner_result = None
                step["cmd"] = (
                    self._finish_lookaround(time.monotonic()) or (0.0, 0.0, 0.0)
                )
                step["reason"] = "goal_lookaround"
            self.last_goal = step["last_goal"]
            self.note_stall(step)
            self.goal_count += step["new_goal"]
            self.blocked_segments += step["blocked"]
            command = Twist()
            command.linear.x, command.linear.y, command.angular.z = step["cmd"]
            self.cmd.publish(command)
            self.last_diagnostic = {
                "pose": self.pose,
                "goal": step["goal"],
                "target": step["target"],
                "path_length": step["path_length"],
                "cmd": step["cmd"],
                "blocked": step["reason"],
                "recovery_status": step.get("recovery_status"),
                "terminal_non_success": step.get("success") is False,
                "terminal_source_reason": step.get("terminal_source_reason"),
                "success": step.get("success"),
                "clearance_m": self.collision_monitor.last_min_clearance_m,
            }
            if frontier_terminal:
                self.last_goal = None

        def note_stall(self, step):
            """Write up to 3 stall dumps (first no-path tick, then at most one per 60 s)."""
            now = time.monotonic()
            if step["reason"] != "no_path":
                self.stall_since = None
                return
            if getattr(self, "stall_since", None) is None:
                self.stall_since = now
            if (
                self.stall_dumps >= 3
                or now - self.stall_since < 5.0
                or now - self.last_stall_dump < 60.0
            ):
                return
            t_s = now - self.t0
            snapshot = stall_snapshot(self.grid, self.pose, self.last_goal, t_s)
            write_json_atomic(Path(args.out) / f"stall_{int(t_s)}.json", snapshot)
            self.stall_dumps += 1
            self.last_stall_dump = now
            self.stall_marks.extend(snapshot["occupied"])

        def report(self):
            coverage = reachable_zone_stats(
                self.grid, self.world_gt, args.robot_radius_m
            )
            return {
                "schema": "lp.explore/v1",
                "world": args.world,
                "seed": args.seed,
                "scans_integrated": self.scan_count,
                "scan_sync_rejections": dict(self.scan_sync_rejections),
                "planner": {
                    "max_request_s": self.planner.max_request_s,
                    "submissions": self.planner_submissions,
                    "submission_s": {
                        "max": (
                            max(self.planner_submission_s)
                            if self.planner_submission_s
                            else None
                        ),
                        "mean": (
                            sum(self.planner_submission_s)
                            / len(self.planner_submission_s)
                            if self.planner_submission_s
                            else None
                        ),
                    },
                    "planning_s": {
                        "max": (
                            max(self.planner_results_s)
                            if self.planner_results_s
                            else None
                        ),
                        "mean": (
                            sum(self.planner_results_s)
                            / len(self.planner_results_s)
                            if self.planner_results_s
                            else None
                        ),
                    },
                    "at_most_one_in_flight": True,
                },
                "frontiers_selected": self.goal_count,
                "blocked_segments": self.blocked_segments,
                "terminal_frontier_non_success": self.frontier_non_progress.report(),
                "frontier_safety_diagnostics": self.frontier_non_progress.diagnostics(),
                "path_length_m": round(self.path.total_m, 3),
                "max_range_m": args.max_range_m,
                "height_filter": {
                    "frame": "production map / odom Z-up",
                    "min_obstacle_z_m": self.grid.min_z_m,
                    "max_obstacle_z_m": self.grid.max_z_m,
                    "ground_tolerance_m": self.grid.ground_tolerance_m,
                    "lidar_mount_xyz_in_base_m": self.lidar_in_base[:3, 3].tolist(),
                    "terrain_model": self.grid.terrain_model,
                    "ground_z_m": self.grid.ground_z_m,
                    "scope": (
                        "one configured flat floor only; slopes and spatially varying "
                        "raised floors are unsupported"
                    ),
                },
                "collisions": self.collision_monitor.footprint_collisions,
                "collision_metric": "oriented B2 body footprint (URDF boxes + legs + 0.05 m) vs GT obstacles/walls",
                "near_misses_disc_0p5": self.collision_monitor.near_misses_disc,
                **coverage,
                "initial_odom_pose": self.initial_odom_pose,
                "expected_spawn": (
                    self.world_gt.spawn["x"],
                    self.world_gt.spawn["y"],
                    self.world_gt.spawn["yaw"],
                ),
                "initial_pose_delta_m": (
                    round(
                        math.dist(
                            self.initial_odom_pose[:2],
                            (self.world_gt.spawn["x"], self.world_gt.spawn["y"]),
                        ),
                        3,
                    )
                    if self.initial_odom_pose is not None
                    else None
                ),
                "min_clearance_m": round(self.collision_monitor.last_min_clearance_m, 3)
                if math.isfinite(self.collision_monitor.last_min_clearance_m)
                else None,
                "min_observed_clearance_m": round(
                    self.collision_monitor.min_observed_clearance_m, 3
                )
                if math.isfinite(self.collision_monitor.min_observed_clearance_m)
                else None,
                "grid": {"width": self.grid.width, "height": self.grid.height},
                "observation_skips": dict(self.skip_counts),
                "rgb_depth_gap_s": gap_summary(self.pair_gaps),
                **self.observation_telemetry.report(),
                **self.sensor_callback_telemetry.report(),
                "sensor_qos": {
                    "lidar": sensor_qos_report(
                        self, "/scan_cloud", self.scan_subscription
                    ),
                    **(
                        {
                            "rgb": sensor_qos_report(
                                self,
                                "/camera_depth/head/color/image_raw",
                                self.rgb_subscription,
                            ),
                            "depth": sensor_qos_report(
                                self,
                                "/camera_depth/head/depth/image_rect_raw",
                                self.depth_subscription,
                            ),
                        }
                        if self.observer is not None
                        else {}
                    ),
                },
                "sensor_producer_instrumentation": {
                    "available": False,
                    "limitation": (
                        "Isaac camera and lidar producers are ROS2CameraHelper / "
                        "ROS2RtxLidarHelper OmniGraph nodes with no per-publication "
                        "Python callback in this runner; adding a producer counter "
                        "requires replacing or extending those graph nodes."
                    ),
                    "configured_rate_hz": {
                        "rgb": self.sensor_profile["rgb"]["rate_hz"],
                        "depth": self.sensor_profile["depth"]["rate_hz"],
                        "lidar": self.sensor_profile["lidar"]["rate_hz"],
                    },
                },
                "detector_calls": (
                    self.observer.detector_calls if self.observer is not None else 0
                ),
                "detector_failures": (
                    self.observer.detector_failures if self.observer is not None else 0
                ),
                "ladder_count": (
                    len(self.observer.registry.all()) if self.observer is not None else 0
                ),
                "navigation_observations": {
                    "registry_keepout_cells": len(self.grid.ladder_keepout),
                    "low_depth_obstacle_cells": len(self.grid.depth_obstacles),
                },
                **self.camera_coverage.report(),
                "completed_goal_lookarounds": len(self.completed_lookarounds),
                "revisit_completed_tags": sorted(self.revisit_completed),
                "revisit_unconfirmed_tags": sorted(self.revisit_unconfirmed),
            }

    rclpy.init()
    node = ExploreNode()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.run_s
    stop_reason = "error"
    stop_error = None
    try:
        stop_reason = run_exploration_loop(node, deadline=deadline, rclpy=rclpy)
    finally:
        try:
            stop_publish_returned = publish_stop_if_context_available(node.cmd, Twist(), rclpy)
        except Exception as exc:
            stop_error = exc
            stop_publish_returned = False
            stop_reason = "stop_publish_error"
        if not stop_publish_returned and stop_reason == "deadline":
            stop_reason = "ros_shutdown"
        node.planner.shutdown(timeout_s=1.0)
        if node.detector_thread is not None:
            node.detector_thread.join(timeout=65.0)
        metrics = node.report()
        metrics["loop_stop_reason"] = stop_reason
        metrics["final_stop_publish_returned"] = stop_publish_returned
        write_json_atomic(output / "explore_metrics.json", metrics)
        if node.observer is not None:
            node.observer.write()
        node.grid.save_png(
            output / "map.png",
            trajectory=node.path.trajectory,
            marks=node.stall_marks,
            pins=node.observer.document()["ladders"] if node.observer is not None else [],
        )
        node.odom_executor.shutdown()
        node.odom_thread.join(timeout=1.0)
        node.odom_node.destroy_node()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if stop_error is not None:
        raise stop_error
    return exploration_exit_code(node.frontier_non_progress.report(), stop_reason=stop_reason)


if __name__ == "__main__":
    raise SystemExit(main())
