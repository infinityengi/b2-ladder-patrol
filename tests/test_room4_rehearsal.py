import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_recorded_room4_pose_escapes_without_a_turn_veto():
    from lp_mapping.room4_rehearsal import rehearse

    result = rehearse(0, duration_s=61, recorded_stall=True)

    assert result.terminal_source is None, result
    assert result.longest_veto_stall_s <= 10, result
    assert result.path_m >= 0.3, result
    assert result.footprint_contacts == 0


def test_seed_one_translates_instead_of_turning_and_replanning_in_place():
    from lp_mapping.room4_rehearsal import rehearse

    result = rehearse(1, duration_s=13)

    assert result.path_m >= 1.0, result
    assert result.footprint_contacts == 0


def test_seed_three_does_not_plan_a_turn_next_to_an_underobserved_ladder():
    from lp_mapping.room4_rehearsal import rehearse

    result = rehearse(3, duration_s=40)

    assert result.longest_veto_stall_s <= 5, result
    assert result.path_m >= 5, result
    assert result.footprint_contacts == 0


@pytest.mark.xfail(strict=True, reason="seed three still falls short of the full rehearsal gate")
def test_seed_three_passes_the_full_rehearsal():
    from lp_mapping.room4_rehearsal import rehearse

    result = rehearse(3)

    assert result.passes, result


def test_no_return_carves_free_space_without_an_occupied_endpoint():
    from lp_mapping.grid import FREE, OccupancyGrid2D
    from lp_mapping.room4_rehearsal import Lidar2D

    grid = OccupancyGrid2D((20, 20), 0.1, (-10, -10))
    scan = Lidar2D([], max_range_m=5).scan((0, 0, 0))
    grid.integrate_scan(scan, (0, 0, 0), self_exclusion_m=0.9)

    assert grid.value_at(5, 0) == FREE
    assert grid.value_at(5.2, 0) != FREE


def test_live_and_rehearsal_planner_requests_match(monkeypatch):
    import ast
    from types import SimpleNamespace

    from lp_mapping import explore, room4_rehearsal
    from lp_mapping.camera_coverage import CameraCoverage

    class RequestCaptured(Exception):
        pass

    captured = []

    def capture(request):
        captured.append(request)
        raise RequestCaptured

    monkeypatch.setattr(room4_rehearsal, "_plan", capture)
    with pytest.raises(RequestCaptured):
        room4_rehearsal.rehearse(0, duration_s=0.1)
    rehearsal = captured.pop()

    # Execute the real submission method in isolation; its surrounding node
    # requires ROS. The planner boundary is the only substituted behavior.
    module = ast.parse(Path(explore.__file__).read_text())
    submit = next(node for node in ast.walk(module)
                  if isinstance(node, ast.FunctionDef) and node.name == "_submit_plan")
    args = explore.parse(["--out", ".", "--world", "room-4", "--seed", "0"])
    namespace = {**vars(explore), "args": args}
    exec(compile(ast.Module(body=[submit], type_ignores=[]), explore.__file__, "exec"), namespace)
    grid = rehearsal.grid.to_grid()
    coverage = CameraCoverage(grid)
    coverage.viewed = set(rehearsal.coverage.viewed)
    coverage.obstacles = set(rehearsal.coverage.obstacles)
    node = SimpleNamespace(
        grid=grid, pose=rehearsal.pose, planner_result=None,
        planner_next_id=rehearsal.request_id - 1, grid_version=rehearsal.grid.version,
        pose_version=rehearsal.pose_version, coverage_version=rehearsal.coverage.version,
        camera_coverage=coverage, abandoned_frontier_cells=set(),
        planner=SimpleNamespace(busy=False, submit=capture),
    )
    with pytest.raises(RequestCaptured):
        namespace["_submit_plan"](node, False)
    (live,) = captured
    assert live == rehearsal
    assert live.turn_min_m == pytest.approx(0.75)


def test_modeled_camera_limits_keepout_evidence_to_visible_noisy_returns():
    import math

    import numpy as np

    from lp_mapping.room4_rehearsal import ModeledLadderCamera

    feet = np.array([[2, -0.3, 0.06], [2, 0.3, 0.06], [2.4, 0.3, 0.06], [2.4, -0.3, 0.06]])
    occluder = ((0.8, 1.2, -0.6, 0.6), 0.0, 0.0, 0.0, 0.0, 1.5)

    def camera(blockers=()):
        return ModeledLadderCamera((feet,), blockers, seed=7, camera_z=0.8, max_range=4)

    assert not camera().observe((0.0, 0.0, math.pi))[2]
    assert not camera().observe((-3.0, 0.0, 0.0))[2]
    assert not camera((occluder,)).observe((0.0, 0.0, 0.0))[2]
    _, depth, records = camera().observe((0.0, 0.0, 0.0))
    assert len(records) == 1
    assert not np.array_equal(depth, feet)
    np.testing.assert_allclose(depth, feet, atol=0.1)
    assert np.max(np.abs(np.asarray(records[0].footprint)[:, 1])) < 0.4
