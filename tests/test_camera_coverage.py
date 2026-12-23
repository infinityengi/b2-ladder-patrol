import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.camera_coverage import CameraCoverage, LookAround  # noqa: E402
from lp_mapping.grid import OccupancyGrid2D, OCCUPIED  # noqa: E402


def _grid():
    grid = OccupancyGrid2D(size=(10.0, 10.0), resolution=1.0, origin=(-5.0, -5.0))
    grid.data[5, 7] = OCCUPIED
    grid.data[5, 8] = OCCUPIED
    return grid


def test_camera_coverage_marks_only_front_wall_cells_in_frustum():
    grid = _grid()
    coverage = CameraCoverage(grid, max_range_m=6.0, min_visible_range_m=0.3)

    coverage.observe((0.0, 0.0, 0.0), 2.0, 500.0, 5.0)

    assert coverage.report()["camera_viewed_obstacle_cells"] >= 1
    assert coverage.report()["camera_view_coverage_pct"] > 0.0


def test_camera_goal_score_prefers_a_pose_with_more_unseen_obstacles():
    grid = _grid()
    coverage = CameraCoverage(grid)

    rich = coverage.gain_at((0.0, 0.0, 0.0))
    poor = coverage.gain_at((0.0, 4.0, math.pi / 2))

    assert rich > poor


def test_look_around_finishes_full_turn_after_eight_goal_sectors():
    turn = LookAround(sector_s=0.2)

    commands = [turn.command(at_goal=0.0, now=0.0)]
    for i in range(1, 9):
        commands.append(turn.command(at_goal=i, now=i * 0.2))

    assert commands[0] == (0.0, 0.0, 0.5)
    assert all(command[2] == 0.5 for command in commands[:-1])
    assert commands[-1] is None
