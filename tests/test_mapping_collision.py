import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.collision import (  # noqa: E402
    CollisionMonitor,
    first_blocked_point,
    reachable_zone_stats,
)
from lp_sim.worlds import build_world  # noqa: E402


def test_collision_monitor_counts_contact_transitions_from_world_ground_truth():
    world = build_world("room-4", 0)
    obstacle = world.ladders[0]
    monitor = CollisionMonitor(world, robot_radius_m=0.5)
    clear = (obstacle.x + obstacle.footprint[1] + 2.0, obstacle.y)

    assert monitor.observe(clear) == 0
    assert monitor.observe((obstacle.x, obstacle.y)) == 1
    assert monitor.observe((obstacle.x + 0.1, obstacle.y)) == 1
    assert monitor.observe(clear) == 1


def test_collision_monitor_rejects_wall_penetration():
    world = build_world("room-4", 0)
    monitor = CollisionMonitor(world, robot_radius_m=0.5)

    assert monitor.observe((world.size[0] / 2 - 0.1, 0.0)) == 1
    assert math.isfinite(monitor.last_min_clearance_m)


def test_gt_guard_finds_an_obstacle_before_the_robot_enters_it():
    world = build_world("room-4", 0)
    obstacle = world.ladders[0]
    monitor = CollisionMonitor(world, robot_radius_m=0.7)
    start = (obstacle.x + max(obstacle.footprint) + 1.5, obstacle.y)

    blocked = first_blocked_point(monitor, start, (obstacle.x, obstacle.y), 0.05)

    assert blocked is not None
    assert monitor.minimum_clearance(blocked) < 0.7


def test_coverage_reports_the_explicit_reachable_cell_denominator():
    from lp_mapping.grid import FREE, OccupancyGrid2D

    world = build_world("room-4", 0)
    grid = OccupancyGrid2D(
        size=world.size, resolution=0.5, origin=(-world.size[0] / 2, -world.size[1] / 2)
    )
    grid.mark_circle((world.spawn["x"], world.spawn["y"]), 1.0, FREE)

    stats = reachable_zone_stats(grid, world, robot_radius_m=0.5)

    assert stats["reachable_cells"] > 0
    assert stats["known_cells"] > 0
    assert stats["coverage_pct"] == round(100 * stats["known_cells"] / stats["reachable_cells"], 2)
