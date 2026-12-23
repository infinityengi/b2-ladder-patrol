"""Camera-driven ladder observations persisted through the spatial-memory registry.

Tags accumulate world-frame points associated by cloud overlap or pin proximity. When
an RGB box contains a spatially isolated foreground ladder, only its depth component is
fitted; otherwise depth and lidar are layered using their respective sensor poses. Top pins
are provisional unless agreeing observations of the uppermost region come from distinct
viewpoints. No ground truth is read at runtime.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from lp_mapping.io import atomic_replace
from lp_memory.registry import DEFAULT_COVARIANCE, LadderRegistry
from lp_perception.fit import fit_oriented_box
from lp_perception.pin import (
    estimate_detection_pin,
    estimate_pin,
)
from lp_perception.pipeline import (
    connected_xy_components,
    depth_points_in_box,
    front_surface_points,
    has_sensor_ladder_evidence,
    points_in_image_box,
    save_rgb_png,
    split_depth_clusters,
    voxel_component_labels,
)
from lp_sim.sensor_profile import build_profile
from lp_sim.sim_sensors import sensor_poses, transform

VOXEL_M = 0.06
ASSOCIATION_CELL_M = 0.2
MAX_TRACK_POINTS = 40000

SEPARATION_VOXEL_M = 0.12
TOP_HEIGHT_TOLERANCE_M = 0.45
VIEW_SEPARATION_M = 0.75
MAX_LADDER_FOOTPRINT_M = 2.4


@dataclass(frozen=True)
class _TopObservation:
    viewpoint: tuple[float, float]
    pin: tuple[float, float]
    upper_z: float


@dataclass(frozen=True)
class _SurfaceComponent:
    points: np.ndarray
    center: np.ndarray
    normal: np.ndarray
    spans: np.ndarray
    rise: np.ndarray
    range_m: float


class _Track:
    """Accumulated world points of one tagged ladder (voxel-deduplicated)."""

    def __init__(self) -> None:
        self.voxels: dict[tuple[int, int, int], np.ndarray] = {}
        self.cells: set[tuple[int, int, int]] = set()
        self.scores: list[float] = []
        self.top_observations: list[_TopObservation] = []

    def add(self, points: np.ndarray) -> None:
        keys = np.floor(points / VOXEL_M).astype(np.int64)
        for key, point in zip(map(tuple, keys.tolist()), points):
            if key not in self.voxels and len(self.voxels) < MAX_TRACK_POINTS:
                self.voxels[key] = point
        self.cells.update(self.association_cells(points))

    def points(self) -> np.ndarray:
        return np.asarray(list(self.voxels.values()), dtype=float).reshape(-1, 3)

    def consensus_top_pin(self) -> tuple[float, float] | None:
        if len(self.top_observations) < 2:
            return None
        highest = max(obs.upper_z for obs in self.top_observations)
        # First discard lower fragments, then give each independent viewpoint one robust vote.
        views: list[tuple[tuple[float, float], list[_TopObservation]]] = []
        for obs in self.top_observations:
            if obs.upper_z < highest - TOP_HEIGHT_TOLERANCE_M:
                continue
            for viewpoint, members in views:
                if math.dist(obs.viewpoint, viewpoint) < VIEW_SEPARATION_M:
                    members.append(obs)
                    break
            else:
                views.append((obs.viewpoint, [obs]))
        representatives = []
        for viewpoint, members in views:
            x, y = np.median([obs.pin for obs in members], axis=0)
            representatives.append(
                _TopObservation(viewpoint, (float(x), float(y)), max(obs.upper_z for obs in members))
            )
        representatives.sort(key=lambda obs: obs.upper_z, reverse=True)
        best: list[_TopObservation] = []
        for anchor in representatives:
            support = [
                obs for obs in representatives
                if math.dist(obs.pin, anchor.pin) <= 1.5 * ASSOCIATION_CELL_M
            ]
            if len(support) > len(best):
                best = support
        if len(best) < 2:
            return None
        x, y = np.median([obs.pin for obs in best], axis=0)
        return float(x), float(y)

    @staticmethod
    def association_cells(points: np.ndarray) -> set[tuple[int, int, int]]:
        return set(map(tuple, np.floor(points / ASSOCIATION_CELL_M).astype(np.int64).tolist()))

    def overlap(self, cells: set[tuple[int, int, int]]) -> float:
        """Fraction of the detection's 3D cells that fall within one cell of this track."""

        if not cells:
            return 0.0
        hits = sum(
            1
            for cx, cy, cz in cells
            if any(
                (cx + dx, cy + dy, cz + dz) in self.cells
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            )
        )
        return hits / len(cells)


class LadderObserver:
    """Turn camera detections and sensor points into stable world-frame pins."""

    def __init__(
        self,
        detector: Callable,
        registry_path: str | Path,
        *,
        out_path: str | Path,
        base_z_m: float = 0.55,
        detect_every_s: float = 2.0,
        merge_distance_m: float = 0.8,
        diagnostic_dir: str | Path | None = None,
        snapshot_dir: str | Path | None = None,
        pin_method: str = "top",
        min_height_m: float = 0.9,
        min_overlap: float = 0.3,
    ) -> None:
        self.detector = detector
        self.registry = LadderRegistry(registry_path)
        self.out_path = Path(out_path)
        self.base_z_m = float(base_z_m)
        self.detect_every_s = float(detect_every_s)
        self.merge_distance_m = float(merge_distance_m)
        self.pin_method = pin_method
        self.min_height_m = float(min_height_m)
        self.min_overlap = float(min_overlap)
        profile = build_profile()
        poses = sensor_poses(profile)
        self.camera_from_base = np.linalg.inv(poses["rgb_optical"])
        self.lidar_in_base = poses["lidar"]
        self.camera_from_lidar = self.camera_from_base @ poses["lidar"]
        self.last_detection_t = -math.inf
        self.sightings: list[dict] = []
        self.viewpoints: dict[str, list[tuple[float, float]]] = {}
        self.revisit_counts: dict[str, int] = {}
        self.reliable_pins: dict[str, tuple[float, float]] = {}
        self.tracks: dict[str, _Track] = {}
        for record in self.registry.all():  # persisted tags without clouds associate by pin
            self.tracks[record.tag] = _Track()
        self.frame_index = 0
        self.detector_calls = 0
        self.detector_failures = 0
        self.diagnostic_dir = Path(diagnostic_dir) if diagnostic_dir else None
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None

    @staticmethod
    def _transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        if not len(values):
            return np.empty((0, 3), dtype=float)
        return (matrix @ np.column_stack((values, np.ones(len(values)))).T).T[:, :3]

    @staticmethod
    def _base_to_world(robot_pose: tuple[float, float, float], base_z_m: float) -> np.ndarray:
        yaw = float(robot_pose[2])
        cosine, sine = math.cos(yaw), math.sin(yaw)
        return transform(
            (float(robot_pose[0]), float(robot_pose[1]), base_z_m),
            np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]),
        )

    @staticmethod
    def _pose_dict(pose: Iterable[float]) -> dict[str, float]:
        x, y, z, yaw = (float(value) for value in pose)
        return {"x": x, "y": y, "z": z, "yaw": yaw}

    @staticmethod
    def _is_wall_plane(points: np.ndarray) -> bool:
        cloud = np.asarray(points, dtype=float)
        clean = cloud[np.isfinite(cloud).all(axis=1)]
        if len(clean) < 8 or np.ptp(clean[:, 2]) < 0.9:
            return False
        xy = clean[:, :2] - np.median(clean[:, :2], axis=0)
        _, singular, axes = np.linalg.svd(xy, full_matrices=False)
        if len(singular) < 2 or singular[0] <= 0.0:
            return False
        along = xy @ axes[0]
        across = xy @ axes[1]
        width = float(np.percentile(along, 95.0) - np.percentile(along, 5.0))
        thickness = float(np.percentile(across, 95.0) - np.percentile(across, 5.0))
        return width >= 0.25 and thickness <= max(0.08, 0.2 * width)

    @classmethod
    def _is_solid_lidar_wall(cls, points: np.ndarray) -> bool:
        if len(points) < 32 or not cls._is_wall_plane(points):
            return False
        xy = points[:, :2] - np.median(points[:, :2], axis=0)
        _, _, axes = np.linalg.svd(xy, full_matrices=False)
        along = xy @ axes[0]
        spans = np.ptp(np.column_stack((along, points[:, 2])), axis=0)
        sections, levels = (int(span / 0.16) for span in spans)
        if sections < 5 or levels < 5:
            return False
        cells, _, _ = np.histogram2d(along, points[:, 2], bins=(sections, levels))
        return bool(np.mean(cells[1:-1] > 0) >= 0.85)

    @staticmethod
    def _has_compact_depth_rails(points: np.ndarray) -> bool:
        """Two narrow, separable uprights with a common top, not two wall patches."""

        rails = []
        for component in connected_xy_components(points):
            if len(component) < 4 or np.ptp(component[:, 2]) < 0.8:
                continue
            if max(fit_oriented_box(component).dimensions[:2]) <= 0.2:
                rails.append((np.median(component[:, :2], axis=0), np.max(component[:, 2])))
        return any(
            abs(top - other_top) <= 0.25 and 0.25 <= np.linalg.norm(xy - other_xy) <= 1.2
            for i, (xy, top) in enumerate(rails) for other_xy, other_top in rails[i + 1 :]
        )

    def _isolated_foreground(
        self, depth_points_camera: np.ndarray, world_from_camera: np.ndarray
    ) -> list[np.ndarray]:
        """Find volumetric ladder shapes spatially separate from a rear wall in the box."""

        if len(depth_points_camera) < 96:
            return []
        xyz = self._transform(depth_points_camera, world_from_camera)
        # Low floor pixels otherwise connect the object's feet directly to the background.
        above_floor = xyz[:, 2] > SEPARATION_VOXEL_M
        xyz = xyz[above_floor]
        if len(xyz) < 96:
            return []
        ranges = depth_points_camera[above_floor, 2]
        labels = voxel_component_labels(xyz, SEPARATION_VOXEL_M)
        foreground = []
        walls = []
        for label, count in zip(*np.unique(labels, return_counts=True)):
            if count < max(32, 0.06 * len(xyz)):
                continue
            selected = labels == label
            component = xyz[selected]
            if np.ptp(component[:, 2]) < self.min_height_m:
                continue
            component_ranges = ranges[selected]
            if self._is_wall_plane(component):
                walls.append((component, float(np.percentile(component_ranges, 10))))
            elif self._has_compact_taper(component):
                foreground.append((component, float(np.percentile(component_ranges, 90))))

        output = []
        for component, far_range in foreground:
            lower_xy = component[:, :2].min(axis=0) - 0.25
            upper_xy = component[:, :2].max(axis=0) + 0.25
            rear_wall = False
            for wall, near_range in walls:
                if np.any(np.all((wall[:, :2] >= lower_xy) & (wall[:, :2] <= upper_xy), axis=1)):
                    # Wall-contact ladders still need the corroborated range-layer fallback.
                    rear_wall = False
                    break
                if near_range > far_range + 0.30:
                    rear_wall = True
            if rear_wall:
                output.append(component)
        return output

    @staticmethod
    def _has_compact_taper(points: np.ndarray) -> bool:
        """Reject plane fragments and prefer a compact body narrowing toward its top."""

        narrow, wide = sorted(fit_oriented_box(points).dimensions[:2])
        if narrow < 0.25 or wide > 1.7:
            return False
        centered = points - points.mean(axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        normal_span = np.ptp(np.percentile(centered @ axes[-1], (5, 95)))
        if normal_span < 0.20:
            return False
        _, _, xy_axes = np.linalg.svd(centered[:, :2], full_matrices=False)
        z = points[:, 2]
        low, high = np.percentile(z, (5, 95))
        base = centered[z <= low + 0.35, :2] @ xy_axes.T
        top = centered[z >= high - 0.35, :2] @ xy_axes.T
        base_span = np.ptp(np.percentile(base, (5, 95), axis=0), axis=0)
        top_span = np.ptp(np.percentile(top, (5, 95), axis=0), axis=0)
        return bool(max(base_span) >= 0.40 and max(base_span - top_span) >= 0.20)

    def _surface_components(
        self, camera_points: np.ndarray, world_from_camera: np.ndarray
    ) -> list[_SurfaceComponent]:
        """Describe connected returns independently for each sensor."""

        cloud = self._transform(camera_points, world_from_camera)
        above_floor = cloud[:, 2] > SEPARATION_VOXEL_M
        cloud, ranges = cloud[above_floor], camera_points[above_floor, 2]
        labels = voxel_component_labels(cloud, SEPARATION_VOXEL_M)
        components = []
        for label, count in zip(*np.unique(labels, return_counts=True)):
            if count < 8:
                continue
            selected = labels == label
            points = cloud[selected]
            z = points[:, 2]
            if np.ptp(z) < 0.75:
                continue
            center = points.mean(axis=0)
            centered = points - center
            _, _, axes = np.linalg.svd(centered, full_matrices=False)
            spans = np.ptp(np.percentile(centered @ axes.T, (5, 95), axis=0), axis=0)
            low_z, high_z = np.percentile(z, (20, 80))
            bottom = np.median(points[z <= low_z], axis=0)
            top = np.median(points[z >= high_z], axis=0)
            if top[2] <= bottom[2]:
                continue
            components.append(
                _SurfaceComponent(
                    points, center, axes[-1], spans, (top - bottom) / (top[2] - bottom[2]),
                    float(np.median(ranges[selected])),
                )
            )
        return sorted(components, key=lambda comp: comp.range_m)

    @staticmethod
    def _rail_meets_backing(rail: _SurfaceComponent, backing: _SurfaceComponent) -> bool:
        """Require a separate inclined component converging toward the back surface."""

        if not 0.30 < backing.range_m - rail.range_m < 1.6 or rail.spans[2] > 0.10:
            return False
        normal_xy = backing.normal[:2]
        gap = (backing.center[:2] - rail.center[:2]) @ normal_xy
        approach = rail.rise[:2] @ normal_xy
        if gap * approach <= 0 or abs(approach) < 0.12:
            return False
        rise_m = gap / approach
        if not 0 < rise_m < 3.5:
            return False
        contact_xy = rail.center[:2] + rail.rise[:2] * rise_m
        across = np.array([-normal_xy[1], normal_xy[0]])
        return bool(abs((contact_xy - backing.center[:2]) @ across) <= backing.spans[1] / 2 + 0.15)

    def _corroborated_wall_recovery(
        self, lidar: np.ndarray, depth: np.ndarray, world_from_camera: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Recover a thin rail or its backing only with independent spatial evidence."""

        if not len(lidar) or len(depth) < 32:
            return []
        lidar_components = self._surface_components(lidar, world_from_camera)
        depth_components = self._surface_components(depth, world_from_camera)
        empty = np.empty((0, 3))
        narrow_rail = None
        for d in depth_components:
            for l in lidar_components:
                if (
                    abs(l.range_m - d.range_m) > 0.25
                    or np.linalg.norm(d.center[:2] - l.center[:2]) > 0.30
                ):
                    continue
                # Measurement-scale thickness distinguishes a solid plane from rail geometry.
                if d.spans[2] < 0.025 and l.spans[2] < 0.025:
                    if abs(d.normal[2]) >= 0.10 or abs(l.normal[2]) >= 0.10:
                        continue
                    if any(self._rail_meets_backing(r, d) for r in depth_components):
                        return [(l.points, empty)]
                elif (
                    narrow_rail is None
                    and d.spans[1] < 0.35 and l.spans[1] < 0.35
                    and d.spans[2] > 0.025 and l.spans[2] > 0.025
                ):
                    narrow_rail = d.points
        return [(empty, narrow_rail)] if narrow_rail is not None else []

    def _sensor_clusters(
        self,
        lidar_points_camera: np.ndarray,
        depth_points_camera: np.ndarray,
        world_from_camera: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Isolate clear foreground objects before falling back to sensor range layers."""

        foreground = self._isolated_foreground(depth_points_camera, world_from_camera)
        if foreground:
            # In-box lidar can still be dominated by the wall. Do not reintroduce those points.
            return [(np.empty((0, 3)), component) for component in foreground]

        lidar_clusters = split_depth_clusters(lidar_points_camera)
        depth_clusters = split_depth_clusters(depth_points_camera)
        if not depth_clusters:
            lidar = front_surface_points(lidar_points_camera)
            if len(lidar) < 8:
                return []
            world = self._transform(lidar, world_from_camera)
            if self._is_solid_lidar_wall(world):
                return []
            return [(world, np.empty((0, 3)))]

        output = []
        for index, depth in enumerate(depth_clusters):
            depth_world = self._transform(depth, world_from_camera)
            candidates = [
                cluster
                for cluster in lidar_clusters
                if abs(
                    float(np.median(cluster[:, 2]))
                    - float(np.median(depth[:, 2]))
                )
                <= 0.9
            ]
            lidar = np.concatenate(candidates) if candidates else np.empty((0, 3))
            lidar_world = self._transform(lidar, world_from_camera)
            ladder_evidence = has_sensor_ladder_evidence(depth_world, lidar_world)
            if not ladder_evidence and (
                index > 0 or len(lidar_world) >= 8 or not self._has_compact_depth_rails(depth_world)
            ):
                continue
            output.append((lidar_world, depth_world))
        return output or self._corroborated_wall_recovery(
            lidar_points_camera, depth_points_camera, world_from_camera
        )

    def due(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else float(now)
        return now - self.last_detection_t >= self.detect_every_s

    def _save_snapshot(self, rgb, rgb_K, depth, depth_K, lidar, pose, lidar_pose, detections):
        if self.snapshot_dir is None:
            return
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.snapshot_dir / f"snap_{self.frame_index:06d}.npz",
            rgb_shape=np.asarray(rgb.shape),
            rgb_K=np.asarray(rgb_K),
            depth=np.asarray(depth) if depth is not None else np.empty((0, 0)),
            depth_K=np.asarray(depth_K) if depth_K is not None else np.eye(3),
            lidar=np.asarray(lidar, dtype=np.float32),
            pose=np.asarray(pose, dtype=float),
            lidar_pose=np.asarray(lidar_pose, dtype=float),
            detections=np.asarray(json.dumps(detections, sort_keys=True)),
        )

    def observe_frame(
        self,
        rgb: np.ndarray,
        rgb_K: np.ndarray,
        depth: np.ndarray | None,
        depth_K: np.ndarray | None,
        lidar_points_local: np.ndarray,
        robot_pose: tuple[float, float, float],
        *,
        lidar_pose: tuple[float, float, float] | None = None,
        now: float | None = None,
    ) -> list[dict]:
        """Detect one camera image, fuse in-box points, and update registry state."""

        now = time.monotonic() if now is None else float(now)
        if not self.due(now):
            return []
        self.last_detection_t = now
        self.frame_index += 1
        self.detector_calls += 1
        lidar_pose = robot_pose if lidar_pose is None else lidar_pose
        try:
            detections = self.detector(rgb, None, rgb_K)
        except Exception:
            self.detector_failures += 1
            raise
        if self.diagnostic_dir is not None:
            self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
            save_rgb_png(
                self.diagnostic_dir / f"frame_{self.frame_index:06d}.png", rgb
            )
            with (self.diagnostic_dir / "detections.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "frame": self.frame_index,
                            "robot_pose": list(robot_pose),
                            "lidar_pose": list(lidar_pose),
                            "detections": detections,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        if detections:
            self._save_snapshot(
                rgb, rgb_K, depth, depth_K, lidar_points_local, robot_pose, lidar_pose, detections
            )
        return self.process(
            rgb.shape, rgb_K, depth, depth_K, lidar_points_local, robot_pose, lidar_pose, detections
        )

    def process(
        self, rgb_shape, rgb_K, depth, depth_K, lidar_points_local, robot_pose, lidar_pose, detections
    ) -> list[dict]:
        """Fuse one frame's detections (separate from the detector call so it can be replayed)."""

        world_from_base_camera = self._base_to_world(robot_pose, self.base_z_m)
        world_from_camera = world_from_base_camera @ np.linalg.inv(self.camera_from_base)
        world_from_lidar = self._base_to_world(lidar_pose, self.base_z_m) @ self.lidar_in_base
        lidar_world = self._transform(np.asarray(lidar_points_local), world_from_lidar)
        lidar_camera = self._transform(lidar_world, np.linalg.inv(world_from_camera))
        frame_sightings: list[dict] = []
        seen_tags: set[str] = set()
        for detection in detections:
            box = detection.get("box_xyxy")
            if box is None:
                continue
            lidar_selected = points_in_image_box(
                lidar_camera,
                rgb_K,
                box,
                image_size=(int(rgb_shape[1]), int(rgb_shape[0])),
            )
            depth_selected = np.empty((0, 3))
            if depth is not None and depth_K is not None and np.size(depth):
                depth_selected = depth_points_in_box(
                    depth,
                    box,
                    rgb_size=(int(rgb_shape[1]), int(rgb_shape[0])),
                    camera_K=depth_K,
                    rgb_camera_K=rgb_K,
                    sample_step=4,
                    front_filter=False,
                )
            score = float(detection.get("confidence", detection.get("score", 0.0)))
            clusters = self._sensor_clusters(
                lidar_selected, depth_selected, world_from_camera
            )
            for lidar_world, depth_world in clusters:
                parts = [
                    points
                    for points in (lidar_world, depth_world)
                    if len(points) >= 8
                ]
                if not parts:
                    continue
                world_points = np.concatenate(parts)
                fitted = fit_oriented_box(world_points)
                if fitted.dimensions[2] < self.min_height_m:
                    continue
                if max(fitted.dimensions[:2]) > MAX_LADDER_FOOTPRINT_M and len(world_points) >= 32:
                    # Reject room-scale returns without making one stray point decide the fit.
                    c, s = math.cos(fitted.pose.yaw), math.sin(fitted.pose.yaw)
                    xy = world_points[:, :2] @ np.array([[c, -s], [s, c]])
                    if np.ptp(np.percentile(xy, (5, 95), axis=0), axis=0).max() > MAX_LADDER_FOOTPRINT_M:
                        continue
                detection_pin = estimate_detection_pin(
                    lidar_world, depth_world, self.pin_method
                )
                tag = self._associate(world_points, detection_pin)
                created = tag is None
                if created:
                    record = self.registry.create(
                        "ladder",
                        (detection_pin[0], detection_pin[1], fitted.pose.z, fitted.pose.yaw),
                        covariance=self._covariance(1),
                        footprint=fitted.footprint.tolist(),
                        height_m=fitted.dimensions[2],
                    )
                    tag = record.tag
                    self.tracks[tag] = _Track()
                track = self.tracks[tag]
                robot_xy = (float(robot_pose[0]), float(robot_pose[1]))
                track.add(world_points)
                first_in_frame = tag not in seen_tags
                if first_in_frame:
                    seen_tags.add(tag)
                    track.scores.append(score)
                cloud = track.points()
                pin = detection_pin
                if self.pin_method == "top":
                    track.top_observations.append(
                        _TopObservation(
                            robot_xy, detection_pin, float(np.percentile(world_points[:, 2], 97))
                        )
                    )
                    consensus_pin = track.consensus_top_pin()
                    if consensus_pin is None:
                        self.reliable_pins.pop(tag, None)
                    else:
                        pin = consensus_pin
                        self.reliable_pins[tag] = consensus_pin
                elif len(cloud) >= 8:
                    pin = estimate_pin(cloud, self.pin_method)
                    self.reliable_pins[tag] = pin
                whole = fit_oriented_box(cloud) if len(cloud) >= 8 else fitted
                record = self.registry.update(
                    tag,
                    (pin[0], pin[1], whole.pose.z, whole.pose.yaw),
                    covariance=self._covariance(len(track.scores)),
                    footprint=whole.footprint.tolist(),
                    height_m=whole.dimensions[2],
                    count_observation=first_in_frame and not created,
                )
                viewpoints = self.viewpoints.setdefault(record.tag, [])
                if all(math.dist(robot_xy, previous) >= VIEW_SEPARATION_M for previous in viewpoints):
                    if viewpoints:
                        self.revisit_counts[record.tag] = (
                            self.revisit_counts.get(record.tag, 0) + 1
                        )
                    viewpoints.append(robot_xy)
                sighting = {
                    "frame": self.frame_index,
                    "tag": record.tag,
                    "type": "ladder",
                    "pose": self._pose_dict(record.pose),
                    "pin_status": (
                        "cross_view_candidate_unverified_top"
                        if record.tag in self.reliable_pins
                        else "provisional_no_cross_view_support"
                    ),
                    "detection_pin": [float(detection_pin[0]), float(detection_pin[1])],
                    "footprint": [list(point) for point in record.footprint],
                    "height_m": record.height_m,
                    "viewpoint": list(robot_xy),
                    "revisit_count": self.revisit_counts.get(record.tag, 0),
                    "box_xyxy": [float(value) for value in box],
                    "score": score,
                    "source": {
                        "detection": "camera_image",
                        "points": (
                            "lidar+depth" if len(parts) == 2
                            else "lidar" if len(lidar_world) >= 8
                            else "depth"
                        ),
                        "point_count": int(len(world_points)),
                    },
                }
                self.sightings.append(sighting)
                frame_sightings.append(sighting)
        self.write()
        return frame_sightings

    @staticmethod
    def _covariance(observations: int) -> list[float]:
        covariance = list(DEFAULT_COVARIANCE)
        covariance[0] = covariance[5] = max(0.01, 0.09 / max(1, observations))
        return covariance

    def _associate(self, world_points: np.ndarray, pin: tuple[float, float]) -> str | None:
        """Use nearby pins first; rescue an occluded tip with strong shared body geometry."""

        cells = _Track.association_cells(world_points)
        shared_body = []
        best_overlap: tuple[float, str] | None = None
        best_distance: tuple[float, str] | None = None
        for record in self.registry.all():
            track = self.tracks.get(record.tag)
            distance = math.hypot(pin[0] - record.pose[0], pin[1] - record.pose[1])
            if track is not None and track.cells:
                overlap = track.overlap(cells)
                if self.merge_distance_m < distance <= self.merge_distance_m + 2 * ASSOCIATION_CELL_M:
                    common = len(cells & track.cells)
                    if common >= 8 and 2 * common > len(cells | track.cells):
                        shared_body.append(record.tag)
                if overlap >= self.min_overlap and distance <= self.merge_distance_m and (
                    best_overlap is None or overlap > best_overlap[0]
                ):
                    best_overlap = (overlap, record.tag)
            if distance <= self.merge_distance_m and (
                best_distance is None or distance < best_distance[0]
            ):
                best_distance = (distance, record.tag)
        if best_overlap is not None:
            return best_overlap[1]
        if best_distance is not None:
            return best_distance[1]
        # Do not pick among several plausible identities outside the usual pin radius.
        return shared_body[0] if len(shared_body) == 1 else None

    def document(self) -> dict:
        ladders = []
        published = [
            record
            for record in self.registry.all()
            if record.observations >= 2
        ]
        for record in published:
            ladders.append(
                {
                    "tag": record.tag,
                    "type": record.ladder_type,
                    "pose": self._pose_dict(record.pose),
                    "covariance": list(record.covariance),
                    "footprint": [list(point) for point in record.footprint],
                    "observations": record.observations,
                    "revisit_count": self.revisit_counts.get(record.tag, 0),
                    "height_m": record.height_m,
                    "viewpoints": [list(point) for point in self.viewpoints.get(record.tag, [])],
                    "pin_status": (
                        "cross_view_candidate_unverified_top"
                        if self.pin_method == "top" and record.tag in self.reliable_pins
                        else (
                            "provisional_no_cross_view_support"
                            if self.pin_method == "top"
                            else "supported"
                        )
                    ),
                    "mean_score": (
                        float(np.mean(self.tracks[record.tag].scores))
                        if self.tracks.get(record.tag) and self.tracks[record.tag].scores
                        else None
                    ),
                }
            )
        return {
            "schema": "lp.ladders/v1",
            "detector_backend": "owlv2 (remote)",
            "detector_calls": self.detector_calls,
            "detector_failures": self.detector_failures,
            "detection_source": "camera RGB only",
            "ground_truth_used": False,
            "pin_method": self.pin_method,
            "ladders": ladders,
            "pin_candidates": [
                {
                    "tag": tag,
                    "pose": {"x": pin[0], "y": pin[1]},
                    "status": "cross_view_candidate_unverified_top",
                    "observations": self.registry.get(tag).observations,
                }
                for tag, pin in sorted(self.reliable_pins.items())
                if self.pin_method == "top"
            ],
            "sightings": [
                sighting
                for sighting in self.sightings
                if any(sighting["tag"] == record.tag for record in published)
            ],
        }

    def write(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(
            self.out_path,
            json.dumps(self.document(), indent=2, sort_keys=True) + "\n",
        )
