"""Bounded process isolation for occupancy-grid planning."""
from __future__ import annotations

from dataclasses import dataclass
import math
import multiprocessing
import queue
import time
import zlib

import numpy as np

from lp_mapping.camera_coverage import CameraCoverage
from lp_mapping.grid import OccupancyGrid2D
from lp_mapping.turn_feasible import feasible_frontier_path


@dataclass(frozen=True)
class GridSnapshot:
    """A pickle-safe, immutable copy of every input needed to reconstruct a grid."""

    version: int
    shape: tuple[int, int]
    data: bytes
    resolution: float
    origin: tuple[float, float]
    size: tuple[float, float]
    max_range_m: float
    min_z_m: float
    max_z_m: float
    terrain_model: str
    ground_z_m: float
    ground_tolerance_m: float
    keepout: frozenset[tuple[int, int]]
    ladder_keepout: frozenset[tuple[int, int]] = frozenset()
    depth_obstacles: frozenset[tuple[int, int]] = frozenset()
    ladder_extents: tuple[tuple[str, tuple, float], ...] = ()

    @classmethod
    def from_grid(cls, grid: OccupancyGrid2D, *, version: int) -> "GridSnapshot":
        data = np.ascontiguousarray(grid.data, dtype=np.int8).tobytes()
        return cls(
            version=int(version),
            shape=tuple(int(value) for value in grid.data.shape),
            data=zlib.compress(data, level=1),
            resolution=float(grid.resolution),
            origin=(float(grid.origin[0]), float(grid.origin[1])),
            size=(float(grid.width * grid.resolution), float(grid.height * grid.resolution)),
            max_range_m=float(grid.max_range_m),
            min_z_m=float(grid.min_z_m),
            max_z_m=float(grid.max_z_m),
            terrain_model=str(grid.terrain_model),
            ground_z_m=float(grid.ground_z_m),
            ground_tolerance_m=float(grid.ground_tolerance_m),
            keepout=frozenset(grid.keepout),
            ladder_keepout=frozenset(grid.ladder_keepout),
            depth_obstacles=frozenset(grid.depth_obstacles),
            ladder_extents=tuple((tag, *grid.ladder_extents[tag]) for tag in sorted(grid.ladder_extents)),
        )

    def to_grid(self) -> OccupancyGrid2D:
        raw = zlib.decompress(self.data)
        expected = int(np.prod(self.shape, dtype=np.int64))
        if len(raw) != expected:
            raise ValueError("grid snapshot byte length does not match its shape")
        grid = OccupancyGrid2D(
            size=self.size,
            resolution=self.resolution,
            origin=self.origin,
            max_range_m=self.max_range_m,
            min_z_m=self.min_z_m,
            max_z_m=self.max_z_m,
            terrain_model=self.terrain_model,
            ground_z_m=self.ground_z_m,
            ground_tolerance_m=self.ground_tolerance_m,
        )
        grid.data = np.frombuffer(raw, dtype=np.int8).reshape(self.shape).copy()
        grid.keepout = set(self.keepout)
        grid.ladder_keepout = set(self.ladder_keepout)
        grid.depth_obstacles = set(self.depth_obstacles)
        grid.ladder_extents = {tag: (polygon, uncertainty) for tag, polygon, uncertainty in self.ladder_extents}
        return grid


@dataclass(frozen=True)
class CoverageSnapshot:
    version: int
    viewed: frozenset[tuple[int, int]] = frozenset()
    obstacles: frozenset[tuple[int, int]] = frozenset()


@dataclass(frozen=True)
class RevisitSnapshot:
    tag: str
    pin: tuple[float, float, float]
    previous_viewpoints: tuple[tuple[float, float], ...]
    standoffs_m: tuple[float, ...] = (2.5, 2.2, 2.8)
    offsets_rad: tuple[float, ...] = (
        math.pi / 2,
        -math.pi / 2,
        math.pi / 4,
        -math.pi / 4,
        0.0,
        3 * math.pi / 4,
        -3 * math.pi / 4,
    )


@dataclass(frozen=True)
class PlannerRequest:
    request_id: int
    mode: str
    grid: GridSnapshot
    pose: tuple[float, float, float]
    pose_version: int
    coverage: CoverageSnapshot
    robot_radius_m: float
    excluded_frontier_cells: frozenset[tuple[int, int]]
    revisit: RevisitSnapshot | None
    turn_min_m: float | None = None


def make_planner_request(
    *, request_id, grid, grid_version, pose, pose_version, camera_coverage,
    coverage_version, excluded, settings, revisit=None,
) -> PlannerRequest:
    """Build the same frontier request in live exploration and CPU rehearsal."""
    return PlannerRequest(
        request_id=request_id,
        mode="revisit" if revisit is not None else "frontier",
        grid=GridSnapshot.from_grid(grid, version=grid_version),
        pose=tuple(float(value) for value in pose),
        pose_version=pose_version,
        coverage=CoverageSnapshot(
            coverage_version, frozenset(camera_coverage.viewed),
            frozenset(camera_coverage.obstacles),
        ),
        robot_radius_m=settings.robot_radius_m + settings.plan_margin_m,
        excluded_frontier_cells=frozenset(excluded),
        revisit=revisit,
        turn_min_m=(settings.robot_radius_m + settings.turn_margin_m
                    if revisit is None else None),
    )


@dataclass(frozen=True)
class PlannerResult:
    request_id: int
    mode: str
    grid_version: int
    pose_version: int
    coverage_version: int
    path: tuple[tuple[float, float], ...]
    started_pose: tuple[float, float, float]
    planning_s: float
    error: str | None
    turn_feasible: bool = False
    relocation: bool = False


def _plan(request: PlannerRequest) -> PlannerResult:
    started = time.monotonic()
    path: list[tuple[float, float]] = []
    error = None
    turn_feasible = request.mode == "frontier" and request.turn_min_m is not None
    relocation = False
    try:
        grid = request.grid.to_grid()
        if turn_feasible:
            path, relocation = feasible_frontier_path(
                grid, request.pose, request.robot_radius_m, request.turn_min_m,
                request.excluded_frontier_cells,
            )
        elif request.mode == "frontier":
            coverage = CameraCoverage(grid)
            coverage.viewed = set(request.coverage.viewed)
            coverage.obstacles = set(request.coverage.obstacles)
            path = grid.path_to_closest_frontier(
                request.pose,
                request.robot_radius_m,
                camera_coverage=coverage,
                excluded_cells=set(request.excluded_frontier_cells),
            )
        elif request.mode == "revisit":
            if request.revisit is None:
                raise ValueError("revisit request is missing its immutable target")
            revisit = request.revisit
            pin = revisit.pin
            angle = math.atan2(request.pose[1] - pin[1], request.pose[0] - pin[0])
            choices = []
            for standoff in revisit.standoffs_m:
                for offset in revisit.offsets_rad:
                    target = (
                        pin[0] + standoff * math.cos(angle + offset),
                        pin[1] + standoff * math.sin(angle + offset),
                    )
                    if any(
                        math.dist(target, view) < 1.0
                        for view in revisit.previous_viewpoints
                    ):
                        continue
                    candidate = grid.path_to_goal(
                        request.pose,
                        target,
                        request.robot_radius_m,
                    )
                    if candidate:
                        choices.append(candidate)
            path = min(choices, key=len) if choices else []
        else:
            raise ValueError(f"unsupported planner mode: {request.mode}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return PlannerResult(
        request_id=request.request_id,
        mode=request.mode,
        grid_version=request.grid.version,
        pose_version=request.pose_version,
        coverage_version=request.coverage.version,
        path=tuple((float(point[0]), float(point[1])) for point in path),
        started_pose=tuple(float(value) for value in request.pose),
        planning_s=float(time.monotonic() - started),
        error=error,
        turn_feasible=turn_feasible,
        relocation=relocation,
    )


def _planner_worker(requests, results, parent_pid: int) -> None:
    import os
    while True:
        try:
            request = requests.get(timeout=0.2) if parent_pid else None
        except queue.Empty:
            request = ...
        if parent_pid and os.getppid() != parent_pid:
            return
        if request is ...:
            continue
        if request is None:
            return
        results.put(_plan(request))


class PlannerClient:
    """At-most-one asynchronous planner with no shared mutable planning state."""

    def __init__(
        self,
        *,
        start_method: str = "spawn",
        max_request_s: float = 12.0,
    ) -> None:
        self._context = multiprocessing.get_context(start_method)
        self.max_request_s = float(max_request_s)
        self._request_id = 0
        self._busy = False
        self._inflight: PlannerRequest | None = None
        self._inflight_started_s: float | None = None
        self._closed = False
        self._start_worker()

    def _start_worker(self) -> None:
        import os
        self._requests = self._context.Queue(maxsize=1)
        self._results = self._context.Queue(maxsize=1)
        self._process = self._context.Process(
            target=_planner_worker,
            args=(self._requests, self._results, os.getpid()),
            name="lp-frontier-planner",
            daemon=True,
        )
        self._process.start()

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def request_id(self) -> int:
        return self._request_id

    @property
    def daemon(self) -> bool:
        return bool(self._process.daemon)

    @property
    def process_pid(self) -> int:
        return int(self._process.pid or -1)

    def is_process_alive(self) -> bool:
        return bool(self._process.is_alive())

    def submit(self, request: PlannerRequest) -> bool:
        if self._closed or self._busy or self._process is None:
            return False
        if not self._process.is_alive():
            self._replace_worker()
        self._request_id = max(self._request_id, int(request.request_id))
        try:
            self._requests.put_nowait(request)
        except queue.Full:
            return False
        self._inflight = request
        self._inflight_started_s = time.monotonic()
        self._busy = True
        return True

    def poll(self) -> PlannerResult | None:
        if self._closed:
            return None
        try:
            result = self._results.get_nowait()
        except queue.Empty:
            request = self._inflight
            timed_out = (
                request is not None
                and self._inflight_started_s is not None
                and time.monotonic() - self._inflight_started_s
                >= self.max_request_s
            )
            if timed_out:
                self._replace_worker()
                return PlannerResult(
                    request_id=request.request_id,
                    mode=request.mode,
                    grid_version=request.grid.version,
                    pose_version=request.pose_version,
                    coverage_version=request.coverage.version,
                    path=(),
                    started_pose=request.pose,
                    planning_s=self.max_request_s,
                    error="planner_timeout",
                )
            if not self._process.is_alive() and request is not None:
                self._inflight = None
                self._inflight_started_s = None
                self._busy = False
                return PlannerResult(
                    request_id=request.request_id,
                    mode=request.mode,
                    grid_version=request.grid.version,
                    pose_version=request.pose_version,
                    coverage_version=request.coverage.version,
                    path=(),
                    started_pose=request.pose,
                    planning_s=0.0,
                    error=f"planner_process_exited:{self._process.exitcode}",
                )
            if not self._process.is_alive() and request is None:
                self._replace_worker()
            return None
        self._busy = False
        self._inflight = None
        self._inflight_started_s = None
        return result

    def _replace_worker(self) -> None:
        self._stop_worker(timeout_s=0.2)
        self._inflight = None
        self._inflight_started_s = None
        self._busy = False
        if not self._closed:
            self._start_worker()

    def _stop_worker(self, timeout_s: float) -> None:
        if getattr(self, "_process", None) is not None and self._process.is_alive():
            self._process.terminate()
            self._process.join(max(0.0, float(timeout_s)))
        for name in ("_requests", "_results"):
            channel = getattr(self, name, None)
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()

    def shutdown(self, timeout_s: float = 1.0) -> None:
        if self._closed:
            return
        self._closed = True
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        if self._process is not None and self._process.is_alive():
            try:
                self._requests.put_nowait(None)
            except queue.Full:
                pass
            remaining = max(0.0, deadline - time.monotonic())
            self._process.join(remaining)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(max(0.0, deadline - time.monotonic()))
        self._stop_worker(timeout_s=max(0.0, deadline - time.monotonic()))
