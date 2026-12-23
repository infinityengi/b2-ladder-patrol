import ast
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.explore import (  # noqa: E402
    discard_planner_result,
    plan_step_from_result,
)
from lp_mapping.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid2D  # noqa: E402
from lp_mapping.planner import (  # noqa: E402
    CoverageSnapshot,
    GridSnapshot,
    PlannerClient,
    PlannerRequest,
    PlannerResult,
)


def test_drive_passes_latest_request_id_to_planner_result_validation():
    source = Path(plan_step_from_result.__module__.replace(".", "/") + ".py")
    module = ast.parse((Path(__file__).resolve().parents[1] / source).read_text())
    drive = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "drive"
    )
    validation_call = next(
        node
        for node in ast.walk(drive)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "plan_step_from_result"
    )
    expected_request_id = next(
        keyword.value
        for keyword in validation_call.keywords
        if keyword.arg == "expected_request_id"
    )

    assert ast.dump(expected_request_id) == ast.dump(
        ast.parse("self.planner_next_id", mode="eval").body
    )


class RoomyGuard:
    robot_radius_m = 0.6

    @staticmethod
    def minimum_clearance(point):
        return 100.0


def _grid(size=6.0):
    grid = OccupancyGrid2D(size=(size, size), resolution=0.1, origin=(-size / 2, -size / 2))
    grid.data.fill(FREE)
    return grid


def _frontier_grid(size=6.0):
    grid = _grid(size)
    grid.mark_rectangle((1.4, -size / 2), (size / 2, size / 2), UNKNOWN)
    return grid


def _result(
    path, *, request_id=7, grid_version=3, coverage_version=4, mode="frontier",
    error=None
):
    return PlannerResult(
        request_id=request_id,
        mode=mode,
        grid_version=grid_version,
        pose_version=11,
        coverage_version=coverage_version,
        path=tuple(tuple(float(value) for value in point) for point in path),
        started_pose=(0.0, 0.0, 0.0),
        planning_s=0.1,
        error=error,
    )


def _step(
    result,
    *,
    grid,
    grid_version=3,
    coverage_version=4,
    pose=(0.0, 0.0, 0.0),
    guard=None,
):
    return plan_step_from_result(
        result,
        expected_request_id=7,
        grid=grid,
        grid_version=grid_version,
        coverage_version=coverage_version,
        pose=pose,
        radius_m=0.3,
        guard_monitor=guard or RoomyGuard(),
        resolution=0.1,
        last_goal=None,
    )


def test_grid_snapshot_is_an_immutable_value_copy():
    grid = _grid()
    snapshot = GridSnapshot.from_grid(grid, version=9)

    grid.mark(1.0, 0.0, OCCUPIED)
    restored = snapshot.to_grid()

    assert snapshot.version == 9
    assert restored.value_at(1.0, 0.0) == FREE
    assert grid.value_at(1.0, 0.0) == OCCUPIED


def test_planner_rejects_parallel_requests_without_waiting_for_planning(monkeypatch):
    grid = _grid(size=20.0)
    client = PlannerClient()
    try:
        first = PlannerRequest(
            request_id=1,
            mode="frontier",
            grid=GridSnapshot.from_grid(grid, version=1),
            pose=(0.0, 0.0, 0.0),
            pose_version=1,
            coverage=CoverageSnapshot(version=1),
            robot_radius_m=0.3,
            excluded_frontier_cells=frozenset(),
            revisit=None,
        )
        before = time.monotonic()
        assert client.submit(first)
        assert time.monotonic() - before < 0.1
        assert not client.submit(
            PlannerRequest(
                **{**first.__dict__, "request_id": 2}
            )
        )
    finally:
        started = time.monotonic()
        client.shutdown(timeout_s=0.5)
        assert time.monotonic() - started < 1.0


def test_scan_like_ingress_continues_while_frontier_planning_is_active():
    grid = _grid(size=32.0)
    client = PlannerClient()
    try:
        request = PlannerRequest(
            request_id=5,
            mode="frontier",
            grid=GridSnapshot.from_grid(grid, version=1),
            pose=(0.0, 0.0, 0.0),
            pose_version=1,
            coverage=CoverageSnapshot(version=1),
            robot_radius_m=0.3,
            excluded_frontier_cells=frozenset(),
            revisit=None,
        )
        assert client.submit(request)
        callback_durations = []
        for _ in range(100):
            started = time.monotonic()
            grid.integrate_scan(
                np.asarray([[1.0 + 0.001 * _, 0.0, 0.2]]),
                pose=(0.0, 0.0, 0.0),
            )
            callback_durations.append(time.monotonic() - started)
            assert client.busy
        assert grid.value_at(1.0, 0.0) == OCCUPIED
        assert max(callback_durations) < 0.05
    finally:
        client.shutdown(timeout_s=0.5)


def test_planner_request_has_a_bounded_runtime_and_returns_an_error_result():
    grid = _grid(size=32.0)
    client = PlannerClient(max_request_s=0.05)
    try:
        request = PlannerRequest(
            request_id=9,
            mode="frontier",
            grid=GridSnapshot.from_grid(grid, version=1),
            pose=(0.0, 0.0, 0.0),
            pose_version=1,
            coverage=CoverageSnapshot(version=1),
            robot_radius_m=0.3,
            excluded_frontier_cells=frozenset(),
            revisit=None,
        )
        assert client.submit(request)
        deadline = time.monotonic() + 1.0
        result = None
        while result is None and time.monotonic() < deadline:
            result = client.poll()
            time.sleep(0.005)
        assert result is not None
        assert result.error == "planner_timeout"
        assert not client.busy
    finally:
        client.shutdown(timeout_s=0.5)


def test_missing_planner_result_commands_zero():
    step = plan_step_from_result(
        None,
        expected_request_id=7,
        grid=_grid(),
        grid_version=3,
        coverage_version=4,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.3,
        guard_monitor=RoomyGuard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_pending"


def test_coverage_stale_result_is_revalidated_and_followed():
    step = _step(
        _result([(0.0, 0.0), (0.5, 0.0)], coverage_version=4),
        grid=_grid(),
        coverage_version=5,
    )

    assert step["reason"] is None
    assert step["cmd"][0] > 0.0
    assert not discard_planner_result(step)


def test_grid_stale_result_is_followed_while_its_frontier_goal_is_still_open():
    step = _step(
        _result([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)], grid_version=3),
        grid=_frontier_grid(),
        grid_version=4,
    )

    assert step["reason"] is None
    assert step["goal"] == (1.0, 0.0)
    assert step["cmd"][0] > 0.0
    assert not discard_planner_result(step)


def test_grid_stale_frontier_goal_that_is_now_mapped_is_discarded():
    step = _step(
        _result([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)], grid_version=3),
        grid=_grid(),
        grid_version=4,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "frontier_explored"
    assert discard_planner_result(step)


def test_grid_stale_result_rechecks_a_newly_blocked_later_segment():
    grid = _frontier_grid()
    grid.mark_rectangle((0.8, -0.5), (0.9, 0.5), OCCUPIED)

    step = _step(
        _result([(0.0, 0.0), (0.4, 0.0), (1.0, 0.0)], grid_version=3),
        grid=grid,
        grid_version=4,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_unsafe"
    assert discard_planner_result(step)


def test_grid_stale_result_keeps_live_clearance_guard():
    class BlockingGuard(RoomyGuard):
        @staticmethod
        def minimum_clearance(point):
            return 0.1 if point[0] >= 0.25 else 100.0

    step = _step(
        _result([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)], grid_version=3),
        grid=_frontier_grid(),
        grid_version=4,
        guard=BlockingGuard(),
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "gt_guard"


def test_request_id_mismatch_is_rejected_even_with_stale_versions():
    step = plan_step_from_result(
        _result([(0.0, 0.0), (0.5, 0.0)], request_id=6, grid_version=3),
        expected_request_id=7,
        grid=_frontier_grid(),
        grid_version=4,
        coverage_version=5,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.3,
        guard_monitor=RoomyGuard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_stale"


def test_planner_error_is_rejected_even_with_stale_versions():
    step = _step(
        _result(
            [(0.0, 0.0), (0.5, 0.0)],
            grid_version=3,
            error="planner_timeout",
        ),
        grid=_frontier_grid(),
        grid_version=4,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_error"


def test_non_finite_stale_path_is_rejected_as_unsafe():
    step = _step(
        _result([(0.0, 0.0), (math.nan, 0.0), (1.0, 0.0)], grid_version=3),
        grid=_frontier_grid(),
        grid_version=4,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_unsafe"


def test_stale_path_far_from_current_pose_is_rejected():
    step = _step(
        _result([(-2.0, 0.0), (-1.5, 0.0), (1.0, 0.0)], grid_version=3),
        grid=_frontier_grid(),
        grid_version=4,
        pose=(0.0, 1.5, 0.0),
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_stale"


def test_reached_goal_result_is_discarded_for_replanning():
    step = _step(_result([(0.0, 0.0)]), grid=_grid())

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "at_goal"
    assert discard_planner_result(step)


def test_current_map_revalidates_every_remaining_path_segment_each_tick():
    grid = _grid()
    grid.mark_rectangle((0.45, -0.5), (0.55, 0.5), OCCUPIED)

    step = plan_step_from_result(
        _result([(0.0, 0.0), (1.0, 0.0)]),
        expected_request_id=7,
        grid=grid,
        grid_version=3,
        coverage_version=4,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.3,
        guard_monitor=RoomyGuard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "planner_unsafe"


def test_current_gt_guard_still_vetoes_a_current_worker_path():
    class BlockingGuard(RoomyGuard):
        @staticmethod
        def minimum_clearance(point):
            return 0.1 if point[0] >= 0.25 else 100.0

    step = plan_step_from_result(
        _result([(0.0, 0.0), (1.0, 0.0)]),
        expected_request_id=7,
        grid=_grid(),
        grid_version=3,
        coverage_version=4,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.3,
        guard_monitor=BlockingGuard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "gt_guard"


def test_terminal_path_point_commands_zero_instead_of_forward_motion():
    step = plan_step_from_result(
        _result([(0.0, 0.0)]),
        expected_request_id=7,
        grid=_grid(),
        grid_version=3,
        coverage_version=4,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.3,
        guard_monitor=RoomyGuard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["reason"] == "at_goal"


def test_valid_path_can_escape_an_overinflated_current_footprint():
    grid = _grid()
    grid.mark_rectangle((0.35, -1.0), (0.45, 1.0), OCCUPIED)

    step = plan_step_from_result(
        _result([(0.0, 0.0), (-0.5, 0.0)]),
        expected_request_id=7,
        grid=grid,
        grid_version=3,
        coverage_version=4,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.3,
        guard_monitor=RoomyGuard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["reason"] is None
    assert step["cmd"][2] != 0


def test_blocked_or_abandoned_cached_plan_is_discarded_for_replanning():
    assert discard_planner_result({"reason": "gt_guard"})
    assert discard_planner_result({"reason": "goal_abandoned"})
    assert discard_planner_result({"reason": "no_path"})
    assert not discard_planner_result({"reason": None})


def test_dead_planner_worker_is_replaced_and_accepts_new_request():
    client = PlannerClient()
    try:
        client._process.terminate()
        client._process.join(2.0)
        assert client.poll() is None
        request = PlannerRequest(
            request_id=2,
            mode="frontier",
            grid=GridSnapshot.from_grid(_grid(), version=2),
            pose=(0.0, 0.0, 0.0),
            pose_version=1,
            coverage=CoverageSnapshot(version=1),
            robot_radius_m=0.3,
            excluded_frontier_cells=frozenset(),
            revisit=None,
        )
        assert client.submit(request)
        assert client.process_pid != -1
    finally:
        client.shutdown(timeout_s=0.5)


def test_planner_worker_is_daemonic_and_shutdown_leaves_no_child():
    client = PlannerClient()
    pid = client.process_pid
    assert client.daemon
    client.shutdown(timeout_s=0.5)
    assert not client.is_process_alive()
    assert pid > 0
