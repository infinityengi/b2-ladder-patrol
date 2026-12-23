import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.explore import (  # noqa: E402
    FrontierNonProgress,
    abandon_guarded_frontier,
    abandon_guarded_revisit,
    discard_planner_result,
    exploration_exit_code,
    handle_frontier_non_progress,
    plan_step_from_result,
    sensor_straight_recovery_candidate,
    straight_recovery,
    run_exploration_loop,
)
from lp_mapping.grid import FREE, OCCUPIED, OccupancyGrid2D  # noqa: E402
from lp_mapping.planner import PlannerResult  # noqa: E402


def _turn_recovery_step(grid, guard, path):
    result = PlannerResult(
        request_id=1,
        mode="revisit",
        grid_version=1,
        pose_version=1,
        coverage_version=1,
        path=tuple(path),
        started_pose=(0.0, 0.0, 0.0),
        planning_s=0.01,
        error=None,
    )
    return plan_step_from_result(
        result,
        expected_request_id=1,
        grid=grid,
        grid_version=1,
        coverage_version=1,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.65,
        guard_monitor=guard,
        resolution=0.1,
        last_goal=None,
        turn_min_m=0.75,
    )


def test_sensor_straight_recovery_without_target_preserves_forward_first():
    grid = OccupancyGrid2D(size=(8.0, 8.0), resolution=0.1, origin=(-4.0, -4.0))
    grid.data.fill(FREE)

    candidate = sensor_straight_recovery_candidate(
        grid,
        (0.0, 0.0, 0.0),
        radius_m=0.65,
    )

    assert candidate[:2] == (1.0, 0.0)


def test_turn_guard_recovery_prefers_reverse_for_target_behind():
    class DirectionalClearance:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.8 if point[0] < -0.05 else 0.7

    grid = OccupancyGrid2D(size=(8.0, 8.0), resolution=0.1, origin=(-4.0, -4.0))
    grid.data.fill(FREE)

    step = _turn_recovery_step(
        grid,
        DirectionalClearance(),
        ((0.0, 0.0), (-1.0, 0.0)),
    )

    assert step["reason"] == "straight_recovery"
    assert step["cmd"] == (-0.2, 0.0, 0.0)


def test_turn_guard_recovery_prefers_forward_for_target_ahead():
    class DirectionalClearance:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.8 if point[0] > 0.05 else 0.7

    grid = OccupancyGrid2D(size=(8.0, 8.0), resolution=0.1, origin=(-4.0, -4.0))
    grid.data.fill(FREE)

    step = _turn_recovery_step(
        grid,
        DirectionalClearance(),
        ((0.0, 0.0), (0.1, 0.45)),
    )

    assert step["reason"] == "straight_recovery"
    assert step["cmd"] == (0.2, 0.0, 0.0)


def test_turn_guard_recovery_uses_sensor_clear_alternative():
    class DirectionalClearance:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.8 if abs(point[0]) > 0.05 else 0.7

    grid = OccupancyGrid2D(size=(8.0, 8.0), resolution=0.1, origin=(-4.0, -4.0))
    grid.data.fill(FREE)
    obstacle = grid.world_to_cell(0.8, 0.0)
    grid.data[obstacle.y, obstacle.x] = OCCUPIED

    step = _turn_recovery_step(
        grid,
        DirectionalClearance(),
        ((0.0, 0.0), (0.1, 0.45)),
    )

    assert step["reason"] == "straight_recovery"
    assert step["cmd"] == (-0.2, 0.0, 0.0)


def test_turn_guard_recovery_does_not_retry_after_final_guard_veto():
    class DirectionalClearance:
        robot_radius_m = 0.6

        def __init__(self):
            self.sampled_x = []

        def minimum_clearance(self, point):
            self.sampled_x.append(point[0])
            return 0.7 if point[0] <= 0.0 else 0.8

    grid = OccupancyGrid2D(size=(8.0, 8.0), resolution=0.1, origin=(-4.0, -4.0))
    grid.data.fill(FREE)
    guard = DirectionalClearance()

    step = _turn_recovery_step(
        grid,
        guard,
        ((0.0, 0.0), (-1.0, 0.0)),
    )

    assert step["reason"] == "gt_turn_guard_blocked"
    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert guard.sampled_x
    assert max(guard.sampled_x) <= 0.0


def test_revisit_safety_veto_advances_target_instead_of_replanning_same_path():
    current = {"tag": "LAD-005"}
    unconfirmed = []

    current, advanced = abandon_guarded_revisit(
        current,
        unconfirmed,
        reason="gt_guard",
        planner_mode="revisit",
        goal=(1.0, 1.0),
    )

    assert advanced is True
    assert current is None
    assert unconfirmed == ["LAD-005"]


def test_pose_veto_does_not_abandon_revisit_target_before_expiry():
    current = {"tag": "LAD-005"}
    unconfirmed = []

    current, advanced = abandon_guarded_revisit(
        current,
        unconfirmed,
        reason="gt_guard",
        planner_mode="revisit",
        goal=None,
    )

    assert advanced is False
    assert current == {"tag": "LAD-005"}
    assert not unconfirmed


def test_map_selects_one_longitudinal_candidate_before_gt_veto():
    class TightOnlyHere:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.7 if point[0] < 0.05 else 0.8

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    grid.data.fill(FREE)
    result = PlannerResult(
        request_id=7,
        mode="revisit",
        grid_version=1,
        pose_version=1,
        coverage_version=1,
        path=((0.0, 0.0), (0.0, 1.0)),
        started_pose=(0.0, 0.0, 0.0),
        planning_s=0.01,
        error=None,
    )

    step = plan_step_from_result(
        result,
        expected_request_id=7,
        grid=grid,
        grid_version=1,
        coverage_version=1,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.65,
        guard_monitor=TightOnlyHere(),
        resolution=0.1,
        last_goal=None,
        turn_min_m=0.75,
    )

    assert step["reason"] == "straight_recovery"
    assert step["cmd"] == (0.2, 0.0, 0.0)
    assert step["goal"] == (0.0, 1.0)
    assert discard_planner_result(step) is False


def test_gt_veto_does_not_choose_a_different_recovery_direction():
    class ForwardVeto:
        robot_radius_m = 0.6
        sampled_x = []

        def minimum_clearance(self, point):
            self.sampled_x.append(point[0])
            return 0.1 if point[0] > 0.0 else 2.0

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    grid.data.fill(FREE)
    guard = ForwardVeto()

    command = straight_recovery(
        grid,
        (0.0, 0.0, 0.0),
        radius_m=0.65,
        guard_monitor=guard,
        resolution=0.1,
        turn_min_m=0.75,
    )

    assert command is None
    assert guard.sampled_x
    assert min(guard.sampled_x) >= 0.0


def test_repeated_blocked_ticks_are_zero_motion_and_do_not_blacklist_pose_veto():
    class NoRoomToTurn:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.7

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    grid.data.fill(FREE)
    result = PlannerResult(
        request_id=8, mode="frontier", grid_version=1, pose_version=1,
        coverage_version=1, path=((0.0, 0.0), (0.0, 1.0)),
        started_pose=(0.0, 0.0, 0.0), planning_s=0.01, error=None,
    )
    steps = []
    excluded = set()
    for _ in range(3):
        step = plan_step_from_result(
            result,
            expected_request_id=8,
            grid=grid,
            grid_version=1,
            coverage_version=1,
            pose=(0.0, 0.0, 0.0),
            radius_m=0.65,
            guard_monitor=NoRoomToTurn(),
            resolution=0.1,
            last_goal=None,
            turn_min_m=0.75,
        )
        assert abandon_guarded_frontier(step, "frontier", grid, excluded) is False
        steps.append(step)

    assert all(step["reason"] == "gt_turn_guard_blocked" for step in steps)
    assert all(step["cmd"] == (0.0, 0.0, 0.0) for step in steps)
    assert not excluded
    assert all(discard_planner_result(step) is False for step in steps)


def test_frontier_pose_veto_production_control_terminates_cached_plan():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    planner_result = object()
    lookaround = None
    lookaround_goal = None

    for index, (now, source) in enumerate(
        (
            (100.0, "gt_turn_guard_blocked"),
            (130.0, "straight_recovery"),
            (160.0, "sensor_recovery_unavailable"),
        )
    ):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (1.0, 1.0),
            "last_goal": (1.0, 1.0),
            "blocked": int(source != "straight_recovery"),
            "reason": source,
        }
        (
            planner_result,
            lookaround,
            lookaround_goal,
            terminal,
        ) = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=now,
            planner_result=planner_result,
            lookaround=lookaround,
            lookaround_goal=lookaround_goal,
        )
        if index < 2:
            assert terminal is False
            assert planner_result is not None

    assert terminal is True
    assert planner_result is None
    assert tracker.terminal_non_success is True
    assert step["reason"] == "frontier_safety_timeout"
    assert step["terminal_source_reason"] == "sensor_recovery_unavailable"
    assert step["success"] is False
    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert discard_planner_result(step) is True
    assert tracker.report()["sensor_recovery_unavailable"] == 1
    assert exploration_exit_code(tracker.report()) == 1

    subsequent = {
        "cmd": (0.2, 0.0, 0.0),
        "goal": (2.0, 1.0),
        "last_goal": (2.0, 1.0),
        "blocked": 0,
        "reason": "straight_recovery",
    }
    planner_result, lookaround, lookaround_goal, terminal = (
        handle_frontier_non_progress(
            tracker,
            subsequent,
            planner_mode="frontier",
            pose=(0.25, 0.0, 0.0),
            now=170.0,
            planner_result=object(),
            lookaround=object(),
            lookaround_goal=(2.0, 1.0),
        )
    )
    assert terminal is True
    assert (planner_result, lookaround, lookaround_goal) == (None, None, None)
    assert subsequent["cmd"] == (0.0, 0.0, 0.0)
    assert subsequent["reason"] == "frontier_safety_timeout"


def test_frontier_no_progress_bounds_repeated_position_oscillation():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    step = {
        "goal": (1.0, 0.0),
        "blocked": 1,
        "reason": "gt_turn_guard_blocked",
    }

    terminal_at = None
    for tick, now in enumerate(range(0, 401, 10)):
        terminal = tracker.assess(
            dict(step),
            planner_mode="frontier",
            pose=(0.25 if tick % 2 else 0.0, 0.0, 0.0),
            now=float(now),
        )
        if terminal:
            terminal_at = now
            break

    assert terminal_at == 60
    assert tracker.report() == {"gt_turn_guard_blocked": 1}


def test_active_0_25m_oscillation_cannot_reset_frontier_safety_episode():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    terminal_at = None

    for tick, now in enumerate(range(0, 401, 10)):
        if tick == 0:
            step = {
                "goal": (1.0, 0.0),
                "blocked": 1,
                "reason": "gt_turn_guard_blocked",
            }
        else:
            step = {
                "goal": (1.0, 0.0),
                "blocked": 0,
                "reason": None,
                "cmd": (0.2, 0.0, 0.0),
            }

        if tracker.assess(
            dict(step),
            planner_mode="frontier",
            pose=(0.25 if tick % 2 else 0.0, 0.0, 0.0),
            now=float(now),
            map_progress=7,
            observation_progress=2,
        ):
            terminal_at = now
            break

    assert terminal_at == 60
    assert tracker.report() == {"gt_turn_guard_blocked": 1}


def test_sensor_map_progress_does_not_reset_fixed_pose_frontier_episode():
    tracker = FrontierNonProgress(stall_budget_s=60.0)

    assert tracker.assess(
        {
            "goal": (1.0, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked",
            "cmd": (0.0, 0.0, 0.0),
        },
        planner_mode="frontier",
        pose=(0.0, 0.0, 0.0),
        now=0.0,
        map_progress=7,
        observation_progress=2,
    ) is False

    assert tracker.assess(
        {
            "goal": (1.0, 0.0),
            "blocked": 0,
            "reason": None,
            "cmd": (0.2, 0.0, 0.0),
        },
        planner_mode="frontier",
        pose=(0.0, 0.0, 0.0),
        now=10.0,
        map_progress=8,
        observation_progress=2,
    ) is False
    assert tracker.episode_started == 0.0

    assert tracker.assess(
        {
            "goal": (1.0, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked",
            "cmd": (0.0, 0.0, 0.0),
        },
        planner_mode="frontier",
        pose=(0.0, 0.0, 0.0),
        now=60.0,
        map_progress=8,
        observation_progress=2,
    ) is True


def test_frontier_control_times_out_when_known_cells_only_change_occupancy():
    grid = OccupancyGrid2D(size=(2.0, 2.0), resolution=0.1, origin=(-1.0, -1.0))
    grid.mark(0.0, 0.0, FREE)
    grid.mark(0.5, 0.0, FREE)
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    terminal = False

    for now in range(0, 61):
        grid.mark(0.5, 0.0, FREE if now % 2 == 0 else OCCUPIED)
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked" if now % 2 == 0 else "planner_pending",
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            grid=grid,
            observation_progress=0,
        )
        if terminal:
            break

    assert terminal is True
    assert now == 60
    assert step["reason"] == "frontier_safety_timeout"


def test_frontier_control_records_stationary_map_observation_without_refreshing():
    grid = OccupancyGrid2D(size=(2.0, 2.0), resolution=0.1, origin=(-1.0, -1.0))
    grid.mark(0.0, 0.0, FREE)
    tracker = FrontierNonProgress(stall_budget_s=60.0)

    for now, reason in (
        (0, "gt_turn_guard_blocked"),
        (59, "planner_pending"),
        (60, "planner_pending"),
    ):
        if now:
            grid.mark(0.5, 0.0, FREE)
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": reason,
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            grid=grid,
            observation_progress=0,
        )
        assert terminal is (now == 60)
    assert tracker.diagnostics()["progress_updates_without_refresh_by_signal"][
        "map"
    ] == 1


def test_frontier_control_does_not_refresh_for_map_updates_during_safety_veto():
    grid = OccupancyGrid2D(size=(2.0, 2.0), resolution=0.1, origin=(-1.0, -1.0))
    grid.mark(0.0, 0.0, FREE)
    tracker = FrontierNonProgress(stall_budget_s=60.0)

    for now in (0, 59, 60):
        if now == 59:
            grid.mark(0.5, 0.0, FREE)
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked",
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            grid=grid,
            observation_progress=0,
        )
        assert terminal is (now == 60)


def test_frontier_control_does_not_refresh_for_ladders_during_safety_veto():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now in (0, 59, 60):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked",
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=1,
            observation_progress=int(now >= 59),
        )
        assert terminal is (now == 60)


def test_stationary_sensor_updates_cannot_refresh_frontier_timeout():
    cases = ("source_map_growth", "pending_map_growth", "novel_tags")

    for case in cases:
        grid = OccupancyGrid2D(
            size=(2.0, 2.0), resolution=0.1, origin=(-1.0, -1.0)
        )
        grid.data.flat[0] = FREE
        tracker = FrontierNonProgress(stall_budget_s=60.0)
        tags = []
        terminal_at = None

        for now in range(181):
            source = case != "pending_map_growth" or now % 2 == 0
            if case == "source_map_growth" and now and now % 2 == 0:
                grid.data.flat[1 + now // 2] = FREE
            if case == "pending_map_growth" and not source:
                grid.data.flat[1 + now // 2] = FREE
            if case == "novel_tags" and now and now % 59 == 0:
                tags.append(f"LAD-{now:03d}")
            step = {
                "cmd": (0.0, 0.0, 0.0),
                "goal": (0.5, 0.0),
                "blocked": 1,
                "reason": (
                    "gt_turn_guard_blocked" if source else "planner_pending"
                ),
            }
            _, _, _, terminal = handle_frontier_non_progress(
                tracker,
                step,
                planner_mode="frontier",
                pose=(0.0, 0.0, 0.0),
                now=float(now),
                planner_result=None,
                lookaround=None,
                lookaround_goal=None,
                grid=grid,
                observation_tags=tuple(tags),
            )
            if terminal:
                terminal_at = now
                break

        assert terminal_at == 60, (case, tracker.diagnostics())


def test_frontier_control_does_not_count_ladder_removal_as_progress():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, reason, ladders in (
        (0, "gt_turn_guard_blocked", 2),
        (30, "planner_pending", 1),
        (60, "planner_pending", 2),
    ):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": reason,
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=1,
            observation_progress=ladders,
        )
    assert terminal is True
    assert step["reason"] == "frontier_safety_timeout"


def test_frontier_control_keeps_ladder_high_water_mark_after_map_progress():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, cells, ladders in ((0, 1, 2), (10, 2, 1), (20, 2, 2), (70, 2, 2)):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked",
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=cells,
            observation_progress=ladders,
        )
    assert terminal is True
    assert step["reason"] == "frontier_safety_timeout"


def test_frontier_control_bounds_ladder_count_oscillation_across_episodes():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    terminal_at = None

    for now in range(0, 121):
        source = now % 2 == 0
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": "gt_turn_guard_blocked" if source else "planner_pending",
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=1,
            observation_progress=0 if source else 1,
        )
        if terminal:
            terminal_at = now
            break

    assert terminal_at == 60
    assert step["reason"] == "frontier_safety_timeout"


def test_frontier_control_records_new_high_ladder_count_without_resetting():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, reason, ladders in (
        (0, "gt_turn_guard_blocked", 0),
        (1, "planner_pending", 1),
        (2, "gt_turn_guard_blocked", 0),
        (3, "planner_pending", 2),
    ):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": reason,
        }
        handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=1,
            observation_progress=ladders,
        )
    assert tracker.episode_started == 0.0
    assert tracker.progress_highwater == (1, 2)


def test_frontier_control_tracks_new_tag_without_resetting_stationary_episode():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, reason, tags in (
        (0, "gt_turn_guard_blocked", ("LAD-001", "LAD-002")),
        (30, "planner_pending", ("LAD-001",)),
        (59, "planner_pending", ("LAD-001", "LAD-003")),
    ):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": reason,
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=1,
            observation_tags=tags,
        )
        assert terminal is False
    assert tracker.episode_started == 0.0
    assert tracker.progress_highwater == (1, 3)


def test_frontier_control_does_not_count_reappearing_tag_as_new():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, reason, tags in (
        (0, "gt_turn_guard_blocked", ("LAD-001", "LAD-002")),
        (30, "planner_pending", ("LAD-001",)),
        (60, "planner_pending", ("LAD-001", "LAD-002")),
    ):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": reason,
        }
        _, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            planner_result=None,
            lookaround=None,
            lookaround_goal=None,
            map_progress=1,
            observation_tags=tags,
        )
    assert terminal is True
    assert step["reason"] == "frontier_safety_timeout"


def test_frontier_diagnostics_capture_ignored_progress_and_active_episode():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, reason, cells, ladders in (
        (0, "gt_turn_guard_blocked", 1, 0),
        (30, "gt_turn_guard_blocked", 1, 1),
        (31, "planner_pending", 2, 1),
        (32, "gt_turn_guard_blocked", 2, 1),
        (40, "planner_pending", 2, 1),
    ):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.5, 0.0),
            "blocked": 1,
            "reason": reason,
        }
        tracker.assess(
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            map_progress=cells,
            observation_progress=ladders,
        )

    diagnostic = tracker.diagnostics()
    assert diagnostic["episode_active"] is True
    assert diagnostic["episode_elapsed_at_last_assessment_s"] == 40.0
    assert diagnostic["source_reason"] == "gt_turn_guard_blocked"
    assert diagnostic["progress_refreshes_by_signal"] == {
        "map": 0,
        "observation": 0,
    }
    assert diagnostic["progress_updates_without_refresh_by_signal"] == {
        "map": 1,
        "observation": 1,
    }
    assert diagnostic["progress_highwater"] == {"map": 2, "observation": 1}
    assert diagnostic["terminal_non_success"] is False


def test_frontier_diagnostics_capture_simultaneous_progress_and_timeout():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now, cells, ladders in ((0, 1, 1), (10, 2, 2), (70, 2, 2)):
        tracker.assess(
            {
                "cmd": (0.0, 0.0, 0.0),
                "goal": (0.5, 0.0),
                "blocked": 1,
                "reason": "gt_turn_guard_blocked",
            },
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=float(now),
            map_progress=cells,
            observation_progress=ladders,
        )

    diagnostic = tracker.diagnostics()
    assert diagnostic["episode_elapsed_at_last_assessment_s"] == 70.0
    assert diagnostic["progress_refreshes_by_signal"] == {"map": 0, "observation": 0}
    assert diagnostic["progress_updates_without_refresh_by_signal"] == {
        "map": 1,
        "observation": 1,
    }
    assert diagnostic["episode_active"] is True
    assert diagnostic["terminal_non_success"] is True


def test_production_control_bounds_stationary_alternating_goals():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    planner_result = object()
    terminal_at = None

    for tick, now in enumerate(range(0, 401, 10)):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (1.0, 0.0) if tick % 2 == 0 else (-1.0, 0.0),
            "last_goal": None,
            "blocked": 1,
            "reason": "gt_turn_guard_blocked",
        }
        planner_result, lookaround, lookaround_goal, terminal = (
            handle_frontier_non_progress(
                tracker,
                step,
                planner_mode="frontier",
                pose=(0.0, 0.0, 0.0),
                now=float(now),
                planner_result=planner_result,
                lookaround=None,
                lookaround_goal=None,
            )
        )
        if terminal:
            terminal_at = now
            break

    assert terminal_at == 60
    assert (planner_result, lookaround, lookaround_goal) == (None, None, None)
    assert step["reason"] == "frontier_safety_timeout"
    assert exploration_exit_code(tracker.report()) == 1


def test_production_control_bounds_blocked_pose_during_planner_pending():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    planner_result = object()
    terminal_at = None

    for now in range(0, 401, 10):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": None if now else (1.0, 0.0),
            "last_goal": None,
            "blocked": int(now == 0),
            "reason": "gt_turn_guard_blocked" if now == 0 else "planner_pending",
        }
        planner_result, _, _, terminal = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier" if now == 0 else None,
            pose=(5.253566, -1.268535, -0.84482),
            now=float(now),
            planner_result=planner_result,
            lookaround=None,
            lookaround_goal=None,
        )
        if terminal:
            terminal_at = now
            break

    assert terminal_at == 60
    assert planner_result is None
    assert step["reason"] == "frontier_safety_timeout"


def test_frontier_retreat_guard_without_goal_fails_when_planner_keeps_waiting():
    class TooClose:
        robot_radius_m = 0.5

        def minimum_clearance(self, point):
            return 0.55

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    grid.data.fill(FREE)
    result = PlannerResult(
        request_id=1, mode="frontier", grid_version=1, pose_version=1,
        coverage_version=1, path=((0.0, 0.0), (1.0, 0.0)),
        started_pose=(0.0, 0.0, 0.0), planning_s=0.01, error=None,
    )
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    pose = (0.0, 0.0, 0.0)

    for now in range(0, 61, 10):
        current = result if now == 0 else None
        step = plan_step_from_result(
            current, expected_request_id=1, grid=grid, grid_version=1,
            coverage_version=1, pose=pose, radius_m=0.65,
            guard_monitor=TooClose(), resolution=0.1, last_goal=None,
            retreat_below_m=0.62,
        )
        if now == 0:
            assert step["reason"] == "gt_guard"
            assert step["goal"] is None
            assert step["cmd"] == (0.0, 0.0, 0.0)
        _, _, _, terminal = handle_frontier_non_progress(
            tracker, step, planner_mode="frontier" if current else None,
            pose=pose, now=float(now), planner_result=current,
            lookaround=None, lookaround_goal=None,
        )

    assert terminal is True
    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert exploration_exit_code(tracker.report()) == 1


def test_revisit_retreat_guard_does_not_start_frontier_timeout():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    for now in range(0, 121, 10):
        step = {"cmd": (0.0, 0.0, 0.0), "goal": None, "blocked": 1, "reason": "gt_guard"}
        assert not tracker.assess(step, planner_mode="revisit", pose=(0, 0, 0), now=now)
    assert exploration_exit_code(tracker.report()) == 0


def test_frontier_guarded_goal_churn_terminates_without_motion():
    class BlockedPaths:
        robot_radius_m = 0.5

        def minimum_clearance(self, point):
            return 0.3 if abs(point[0]) >= 0.3 else 2.0

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    grid.data.fill(FREE)
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    pose = (0.0, 0.0, 0.0)
    for now in range(0, 61, 10):
        x = 1.0 if (now // 10) % 2 == 0 else -1.0
        result = PlannerResult(
            request_id=1, mode="frontier", grid_version=1, pose_version=1,
            coverage_version=1, path=((0.0, 0.0), (x, 0.0)),
            started_pose=pose, planning_s=0.01, error=None,
        )
        step = plan_step_from_result(
            result, expected_request_id=1, grid=grid, grid_version=1,
            coverage_version=1, pose=pose, radius_m=0.65,
            guard_monitor=BlockedPaths(), resolution=0.1, last_goal=None,
            retreat_below_m=0.62,
        )
        assert step["reason"] == "gt_guard"
        assert step["goal"] == (x, 0.0)
        assert step["cmd"] == (0.0, 0.0, 0.0)
        _, _, _, terminal = handle_frontier_non_progress(
            tracker, step, planner_mode="frontier", pose=pose, now=float(now),
            planner_result=result, lookaround=None, lookaround_goal=None,
        )

    assert terminal is True
    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert exploration_exit_code(tracker.report()) == 1


def test_goal_and_reason_churn_cannot_reset_oscillating_pose_episode():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    terminal_at = None

    for tick, now in enumerate(range(0, 401, 10)):
        step = {
            "cmd": (0.2, 0.0, 0.0) if tick % 2 else (0.0, 0.0, 0.0),
            "goal": (float(tick % 3), 0.0),
            "blocked": int(tick % 2 == 0),
            "reason": (
                "gt_turn_guard_blocked"
                if tick % 2 == 0
                else "straight_recovery"
            ),
        }
        if handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.25 if tick % 2 else 0.0, 0.0, 0.0),
            now=float(now),
            planner_result=object(),
            lookaround=None,
            lookaround_goal=None,
        )[3]:
            terminal_at = now
            break

    assert terminal_at == 60
    assert step["terminal_source_reason"] == "gt_turn_guard_blocked"


def test_frontier_no_progress_accepts_continuous_goal_progress():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    planner_result = object()

    for tick in range(8):
        step = {
            "cmd": (0.2, 0.0, 0.0),
            "goal": (10.0, 0.0),
            "blocked": 0,
            "reason": None,
        }
        planner_result, lookaround, lookaround_goal, terminal = (
            handle_frontier_non_progress(
                tracker,
                step,
                planner_mode="frontier",
                pose=(0.25 * tick, 0.0, 0.0),
                now=float(10 * tick),
                planner_result=planner_result,
                lookaround=None,
                lookaround_goal=None,
            )
        )
        assert terminal is False
        assert planner_result is not None
        assert (lookaround, lookaround_goal) == (None, None)
        assert step["cmd"] == (0.2, 0.0, 0.0)

    assert tracker.terminal_non_success is False
    assert tracker.report() == {}


def test_frontier_no_progress_accepts_continuous_progress_after_goal_change():
    tracker = FrontierNonProgress(stall_budget_s=60.0)

    for now, goal, pose in (
        (0.0, (1.0, 0.0), (0.0, 0.0, 0.0)),
        (30.0, (-3.0, 0.0), (-0.25, 0.0, 0.0)),
        (60.0, (-3.0, 0.0), (-0.5, 0.0, 0.0)),
        (90.0, (-3.0, 0.0), (-0.75, 0.0, 0.0)),
    ):
        assert tracker.assess(
            {
                "goal": goal,
                "cmd": (0.2, 0.0, 0.0),
                "blocked": 0 if now else 1,
                "reason": "gt_turn_guard_blocked" if now == 0 else None,
            },
            planner_mode="frontier",
            pose=pose,
            now=now,
        ) is False

    assert tracker.terminal_non_success is False
    assert tracker.report() == {}


def test_nonblocked_continuous_progress_ends_episode_before_later_return():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    blocked = {
        "cmd": (0.0, 0.0, 0.0),
        "goal": (1.0, 0.0),
        "blocked": 1,
        "reason": "gt_turn_guard_blocked",
    }
    planner_result = object()

    for now, pose, step in (
        (0.0, (0.0, 0.0, 0.0), blocked),
        (
            10.0,
            (0.25, 0.0, 0.0),
            {
                "cmd": (0.2, 0.0, 0.0),
                "goal": (1.0, 0.0),
                "blocked": 0,
                "reason": "straight_recovery",
            },
        ),
        (
            20.0,
            (0.5, 0.0, 0.0),
            {
                "cmd": (0.4, 0.0, 0.0),
                "goal": (2.0, 0.0),
                "blocked": 0,
                "reason": None,
            },
        ),
    ):
        planner_result, _, _, terminal = handle_frontier_non_progress(
            tracker,
            dict(step),
            planner_mode="frontier",
            pose=pose,
            now=now,
            planner_result=planner_result,
            lookaround=None,
            lookaround_goal=None,
        )
        assert terminal is False
        assert planner_result is not None

    returned = dict(blocked)
    assert tracker.assess(
        returned,
        planner_mode="frontier",
        pose=(0.0, 0.0, 0.0),
        now=100.0,
    ) is False
    assert tracker.terminal_non_success is False


def test_latched_frontier_non_progress_zeroes_every_subsequent_step():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    blocked = {
        "goal": (1.0, 0.0),
        "blocked": 1,
        "reason": "gt_turn_guard_blocked",
    }
    assert tracker.assess(
        blocked, planner_mode="frontier", pose=(0.0, 0.0, 0.0), now=0.0
    ) is False
    first_terminal = dict(blocked)
    assert tracker.assess(
        first_terminal,
        planner_mode="frontier",
        pose=(0.0, 0.0, 0.0),
        now=60.0,
    ) is True

    subsequent = {
        "cmd": (0.2, 0.1, 0.3),
        "goal": (2.0, 0.0),
        "last_goal": (2.0, 0.0),
        "blocked": 0,
        "reason": "straight_recovery",
    }
    assert tracker.assess(
        subsequent,
        planner_mode="frontier",
        pose=(0.25, 0.0, 0.0),
        now=70.0,
    ) is True

    assert subsequent["cmd"] == (0.0, 0.0, 0.0)
    assert subsequent["blocked"] == 1
    assert subsequent["last_goal"] is None
    assert subsequent["reason"] == first_terminal["reason"]
    assert subsequent["terminal_source_reason"] == "gt_turn_guard_blocked"
    assert subsequent["success"] is False
    assert tracker.report() == {"gt_turn_guard_blocked": 1}


def test_unsafe_frontier_lookaround_production_control_terminates_run():
    tracker = FrontierNonProgress(stall_budget_s=60.0)
    planner_result = object()
    lookaround = object()
    lookaround_goal = (0.2, 0.0)

    for now in (200.0, 230.0, 260.0):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": lookaround_goal,
            "last_goal": lookaround_goal,
            "blocked": 1,
            "reason": "frontier_lookaround_unsafe",
        }
        (
            planner_result,
            lookaround,
            lookaround_goal,
            terminal,
        ) = handle_frontier_non_progress(
            tracker,
            step,
            planner_mode="frontier",
            pose=(0.0, 0.0, 0.0),
            now=now,
            planner_result=planner_result,
            lookaround=lookaround,
            lookaround_goal=lookaround_goal,
        )

    assert terminal is True
    assert planner_result is None
    assert lookaround is None
    assert lookaround_goal is None
    assert tracker.terminal_non_success is True
    assert step["reason"] == "frontier_lookaround_timeout"
    assert step["success"] is False
    assert step["cmd"] == (0.0, 0.0, 0.0)


def test_terminal_frontier_failure_gates_scoring(tmp_path):
    import json
    from lp_mapping.finalize import main as finalize

    (tmp_path / "explore_metrics.json").write_text(
        json.dumps(
            {
                "world": "room-4",
                "seed": 0,
                "collisions": 0,
                "path_length_m": 20.0,
                "coverage_pct": 90.0,
                "terminal_frontier_non_success": {
                    "sensor_recovery_unavailable": 1
                },
            }
        )
    )
    (tmp_path / "metrics.json").write_text(json.dumps({"fell": False, "collisions": 0}))

    assert finalize([str(tmp_path)]) == 1
    metrics = json.loads((tmp_path / "explore_metrics.json").read_text())
    assert any(
        failure == "terminal frontier non-success: sensor_recovery_unavailable"
        for failure in metrics["gate_failures"]
    )


def test_production_loop_bounds_reviewer_oscillation_and_exits_nonzero():
    class Clock:
        now = 100.0

        def __call__(self):
            return self.now

    class Ros:
        def __init__(self):
            self.running = True

        def ok(self):
            return self.running

        def spin_once(self, node, timeout_sec):
            assert timeout_sec == 0.05

    class Path:
        def __init__(self):
            self.samples = []

        def update(self, point):
            self.samples.append(point)

    class Logger:
        def info(self, message):
            pass

    class Node:
        def __init__(self):
            self.frontier_non_progress = FrontierNonProgress(stall_budget_s=60.0)
            self.odom_received = True
            self.pose = (0.0, 0.0, 0.0)
            self.path = Path()
            self.last_diagnostic = {}
            self.drive_count = 0
            self.logger = Logger()

        def drive(self):
            self.drive_count += 1
            self.pose = (
                0.25 if self.drive_count % 2 == 0 else 0.0,
                0.0,
                0.0,
            )
            source = (
                "gt_turn_guard_blocked"
                if self.drive_count % 2
                else "straight_recovery"
            )
            step = {
                "goal": (1.0, 0.0),
                "blocked": int(source != "straight_recovery"),
                "reason": source,
            }
            handle_frontier_non_progress(
                self.frontier_non_progress,
                step,
                planner_mode="frontier",
                pose=self.pose,
                now=clock(),
                planner_result=object(),
                lookaround=None,
                lookaround_goal=None,
            )
            self.last_diagnostic = step

        def get_logger(self):
            return self.logger

    clock = Clock()
    ros = Ros()
    node = Node()

    def advance():
        clock.now += 10.0
        return clock.now

    run_exploration_loop(
        node,
        deadline=1000.0,
        rclpy=ros,
        now=clock,
        after_tick=advance,
    )

    assert node.drive_count == 7
    assert node.frontier_non_progress.terminal_non_success is True
    assert node.last_diagnostic["reason"] == "frontier_safety_timeout"
    assert exploration_exit_code(node.frontier_non_progress.report()) == 1


def test_deadline_during_ros_spin_does_not_send_another_drive():
    from types import SimpleNamespace

    clock = [0.98]
    commands = []
    waits = []

    class Ros:
        def ok(self):
            return True

        def spin_once(self, node, timeout_sec):
            waits.append(timeout_sec)
            clock[0] = 1.0

    node = SimpleNamespace(
        drive=lambda: commands.append("drive"),
        odom_received=False,
        get_logger=lambda: SimpleNamespace(info=lambda _msg: None),
        frontier_non_progress=FrontierNonProgress(),
    )
    stop_reason = run_exploration_loop(
        node, deadline=1.0, rclpy=Ros(), now=lambda: clock[0]
    )

    assert stop_reason == "deadline"
    assert commands == []
    assert 0 < waits[0] <= 0.021


def test_ros_shutdown_during_spin_stops_drive_and_fails_run():
    class Ros:
        running = True

        def ok(self):
            return self.running

        def spin_once(self, node, timeout_sec):
            self.running = False

    class Logger:
        def info(self, message):
            pass

    class Node:
        def __init__(self):
            self.frontier_non_progress = FrontierNonProgress()
            self.odom_received = False
            self.last_diagnostic = {}
            self.drive_count = 0

        def drive(self):
            self.drive_count += 1

        def get_logger(self):
            return Logger()

    node, ros = Node(), Ros()
    stop_reason = run_exploration_loop(node, deadline=100.0, rclpy=ros, now=lambda: 0.0)

    assert stop_reason == "ros_shutdown"
    assert node.drive_count == 0
    assert exploration_exit_code(node.frontier_non_progress.report(), stop_reason=stop_reason) == 1


def test_keyboard_interrupt_during_ros_spin_is_reported_as_shutdown():
    class Ros:
        def ok(self):
            return True

        def spin_once(self, node, timeout_sec):
            raise KeyboardInterrupt

    try:
        reason = run_exploration_loop(None, deadline=100.0, rclpy=Ros(), now=lambda: 0.0)
    except KeyboardInterrupt:
        reason = "uncaught"
    assert reason == "ros_shutdown"
    assert exploration_exit_code({}, stop_reason=reason) == 1


def test_external_ros_shutdown_exception_is_reported_as_shutdown():
    class ExternalShutdown(Exception):
        pass

    class Ros:
        class executors:
            ExternalShutdownException = ExternalShutdown

        def ok(self):
            return True

        def spin_once(self, node, timeout_sec):
            raise ExternalShutdown

    try:
        reason = run_exploration_loop(None, deadline=100.0, rclpy=Ros(), now=lambda: 0.0)
    except ExternalShutdown:
        reason = "uncaught"
    assert reason == "ros_shutdown"
    assert exploration_exit_code({}, stop_reason=reason) == 1


def test_odom_executor_handles_shutdown_without_hiding_other_errors():
    import pytest
    from lp_mapping import explore

    class ExternalShutdown(Exception):
        pass

    class Executor:
        def __init__(self, error):
            self.error = error

        def spin(self):
            raise self.error

    spin = getattr(explore, "spin_odom_executor", None)
    assert spin is not None
    spin(Executor(ExternalShutdown()), ExternalShutdown)
    with pytest.raises(ValueError):
        spin(Executor(ValueError()), ExternalShutdown)


def test_stop_publisher_tolerates_context_closing_during_publish():
    from lp_mapping import explore

    class Context:
        running = True

        def ok(self):
            return self.running

    class Publisher:
        def publish(self, message):
            context.running = False
            raise RuntimeError("publisher context closed")

    context = Context()
    stop = getattr(explore, "publish_stop_if_context_available", None)
    assert stop is not None
    assert stop(Publisher(), object(), context) is False


def test_stop_publisher_does_not_hide_unrelated_publish_failure():
    import pytest
    from lp_mapping import explore

    class Context:
        def ok(self):
            return True

    class Publisher:
        def publish(self, message):
            raise ValueError("unrelated failure")

    stop = getattr(explore, "publish_stop_if_context_available", None)
    assert stop is not None
    with pytest.raises(ValueError):
        stop(Publisher(), object(), Context())


def test_stop_publisher_attempts_zero_only_with_live_context():
    from lp_mapping import explore

    class Context:
        running = True

        def ok(self):
            return self.running

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    publisher, context = Publisher(), Context()
    message = object()
    assert explore.publish_stop_if_context_available(publisher, message, context) is True
    context.running = False
    assert explore.publish_stop_if_context_available(publisher, message, context) is False
    assert publisher.messages == [message]


def test_exploration_finalizer_rejects_ros_shutdown():
    from lp_mapping.finalize import gate_failures

    failures = gate_failures({
        "path_length_m": 20.0,
        "coverage_pct": 90.0,
        "collisions": 0,
        "loop_stop_reason": "ros_shutdown",
    })

    assert "exploration interrupted by ROS shutdown" in failures


def test_exploration_finalizer_rejects_loop_error():
    from lp_mapping.finalize import gate_failures

    failures = gate_failures({
        "path_length_m": 20.0,
        "coverage_pct": 90.0,
        "collisions": 0,
        "loop_stop_reason": "error",
    })

    assert failures


def test_normal_deadline_does_not_count_as_interruption():
    class Ros:
        def ok(self):
            return True

    reason = run_exploration_loop(None, deadline=100.0, rclpy=Ros(), now=lambda: 100.0)
    assert exploration_exit_code({}, stop_reason=reason) == 0


def test_unsafe_lookaround_does_not_depend_on_revisit_target_expiry():
    tracker = FrontierNonProgress(stall_budget_s=60.0)

    for now in (300.0, 330.0, 360.0):
        step = {
            "cmd": (0.0, 0.0, 0.0),
            "goal": (0.2, 0.0),
            "blocked": 1,
            "reason": "frontier_lookaround_unsafe",
        }
        terminal = tracker.assess(
            step,
            planner_mode="revisit",
            pose=(0.0, 0.0, 0.0),
            now=now,
        )

    assert terminal is True
    assert step["reason"] == "frontier_lookaround_timeout"
    assert step["success"] is False


def test_pose_veto_is_not_eligible_for_stall_blacklisting():
    import lp_mapping.explore as explore

    for reason in ("gt_turn_guard_blocked", "sensor_recovery_unavailable"):
        assert explore.goal_stall_blacklist_allowed(
            revisit_phase=False,
            step={"reason": reason, "goal": (1.0, 1.0)},
        ) is False
    assert explore.goal_stall_blacklist_allowed(
        revisit_phase=False,
        step={"reason": None, "goal": (1.0, 1.0)},
    ) is True


def test_blocked_step_cannot_start_goal_lookaround_motion():
    import lp_mapping.explore as explore

    for reason in (
        "gt_guard",
        "gt_turn_guard_blocked",
        "sensor_recovery_unavailable",
        "map_segment",
        "goal_abandoned",
    ):
        assert explore.goal_lookaround_allowed(
            {"reason": reason, "goal": (0.1, 0.0), "blocked": 1}
        ) is False
    assert explore.goal_lookaround_allowed(
        {"reason": None, "goal": (0.1, 0.0), "blocked": 0}
    ) is True


def test_sensor_unknown_recovery_is_conservative_and_never_lateral():
    class Guard:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 2.0

    class LongitudinalUnknown:
        def segment_clear(self, start, goal, radius_m):
            assert radius_m == 0.65
            # A map made up for this test knows only lateral space.
            return abs(goal[0] - start[0]) < 1e-9

    command = straight_recovery(
        LongitudinalUnknown(),
        (0.0, 0.0, 0.0),
        radius_m=0.65,
        guard_monitor=Guard(),
        resolution=0.1,
        turn_min_m=0.75,
    )

    assert command is None


def test_no_map_clear_longitudinal_candidate_reports_sensor_blocker():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.7 if point == (0.0, 0.0) else 2.0

    class UnknownLongitudinalMap:
        resolution = 0.1

        def segment_clear(self, start, goal, radius_m):
            assert radius_m == 0.65
            # The planned target is sensor-clear; neither recovery direction is.
            return abs(goal[0] - start[0]) < 1e-9 and goal[1] > 0.5

    step = plan_step(
        UnknownLongitudinalMap(),
        (0.0, 0.0, 0.0),
        0.65,
        Guard(),
        0.1,
        None,
        turn_min_m=0.75,
        planned_path=((0.0, 0.0), (0.0, 1.0)),
    )

    assert step["reason"] == "sensor_recovery_unavailable"
    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert step["blocked"] == 1


def test_expiry_clears_cached_plan_and_active_lookaround():
    import lp_mapping.explore as explore

    cached_plan = object()
    lookaround = object()
    current = {"tag": "LAD-005"}
    unconfirmed = []

    state = explore.expire_revisit_state(
        current=current,
        unconfirmed=unconfirmed,
        started_at=100.0,
        now=161.0,
        budget_s=60.0,
        planner_result=cached_plan,
        lookaround=lookaround,
        lookaround_goal=(1.0, 2.0),
    )

    assert state == (
        None,
        None,
        None,
        None,
        None,
        True,
    )
    assert unconfirmed == ["LAD-005"]


def test_production_flow_stays_blocked_when_recovery_candidate_is_vetoed():
    class NoRoomToTurn:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.7

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    grid.data.fill(FREE)
    result = PlannerResult(
        request_id=8,
        mode="frontier",
        grid_version=1,
        pose_version=1,
        coverage_version=1,
        path=((0.0, 0.0), (0.0, 1.0)),
        started_pose=(0.0, 0.0, 0.0),
        planning_s=0.01,
        error=None,
    )
    step = plan_step_from_result(
        result, expected_request_id=8, grid=grid, grid_version=1,
        coverage_version=1, pose=(0.0, 0.0, 0.0), radius_m=0.65,
        guard_monitor=NoRoomToTurn(), resolution=0.1, last_goal=None,
        turn_min_m=0.75,
    )

    assert step["reason"] == "gt_turn_guard_blocked"
    assert step["cmd"] == (0.0, 0.0, 0.0)
    assert discard_planner_result(step) is False


def test_planner_wait_is_not_reported_as_a_blocked_motion_segment():
    class Guard:
        robot_radius_m = 0.6

    grid = OccupancyGrid2D(
        size=(6.0, 6.0),
        resolution=0.1,
        origin=(-3.0, -3.0),
    )
    grid.data.fill(FREE)

    step = plan_step_from_result(
        None,
        expected_request_id=1,
        grid=grid,
        grid_version=1,
        coverage_version=1,
        pose=(0.0, 0.0, 0.0),
        radius_m=0.65,
        guard_monitor=Guard(),
        resolution=0.1,
        last_goal=None,
    )

    assert step["reason"] == "planner_pending"
    assert step["blocked"] == 0



def test_frontier_safety_veto_excludes_the_vetoed_goal_neighbourhood():
    from lp_mapping.explore import abandon_guarded_frontier

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    excluded = set()
    step = {"reason": "gt_guard", "goal": (-1.15, -2.75)}

    assert abandon_guarded_frontier(step, "frontier", grid, excluded) is True

    goal_cell = grid.world_to_cell(-1.15, -2.75)
    near_cell = grid.world_to_cell(-1.15, -1.95)
    far_cell = grid.world_to_cell(1.0, 1.0)
    assert (goal_cell.x, goal_cell.y) in excluded
    assert (near_cell.x, near_cell.y) in excluded
    assert (far_cell.x, far_cell.y) not in excluded


def test_frontier_turn_veto_does_not_permanently_exclude_goal():
    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    excluded = set()
    step = {"reason": "gt_turn_guard_blocked", "goal": (1.0, 1.0)}

    assert abandon_guarded_frontier(step, "frontier", grid, excluded) is False
    assert not excluded


def test_frontier_veto_ignores_revisit_mode_retreat_and_other_reasons():
    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    excluded = set()
    for step, mode in (
        ({"reason": "gt_guard", "goal": (0.0, 0.0)}, "revisit"),
        ({"reason": "gt_guard", "goal": None}, "frontier"),
        ({"reason": "map_segment", "goal": (0.0, 0.0)}, "frontier"),
    ):
        assert abandon_guarded_frontier(step, mode, grid, excluded) is False
    assert not excluded


def test_repeated_frontier_veto_excludes_goal_on_next_plan_but_keeps_distant_one():
    import lp_mapping.explore as explore
    from lp_mapping.explore import plan_step

    class VetoNearWest:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            return 0.3 if point[0] < -1.5 else 2.0

    grid = OccupancyGrid2D(size=(8.0, 4.0), resolution=0.1, origin=(-4.0, -2.0))
    # Free corridor whose west end (guard-vetoed) and east end are frontiers.
    for row in range(grid.height):
        for column in range(grid.width):
            world_y = -2.0 + (row + 0.5) * 0.1
            world_x = -4.0 + (column + 0.5) * 0.1
            if abs(world_y) < 0.7 and abs(world_x) < 3.5:
                cell = grid.world_to_cell(-4.0 + (column + 0.5) * 0.1, world_y)
                grid.data[cell.y, cell.x] = FREE if abs(world_y) < 0.4 else OCCUPIED
    pose = (-1.0, 0.0, 0.0)
    excluded = set()

    def tick():
        step = plan_step(
            grid, pose, 0.2, VetoNearWest(), 0.1, None, excluded_frontier_cells=excluded
        )
        explore.abandon_guarded_frontier(step, "frontier", grid, excluded)
        return step

    first = tick()
    assert first["reason"] == "gt_guard"
    vetoed_goal = first["goal"]
    assert vetoed_goal[0] < -3.0

    second = tick()
    assert second["goal"] != vetoed_goal
    assert second["goal"][0] > 3.0


def test_vetoed_frontier_goal_is_not_written_as_map_geometry():
    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    before = grid.data.copy()
    excluded = set()

    step = {"reason": "gt_turn_guard_blocked", "goal": (1.0, 1.0)}
    assert abandon_guarded_frontier(step, "frontier", grid, excluded) is False

    assert not excluded
    assert (grid.data == before).all()
