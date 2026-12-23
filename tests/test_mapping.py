import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping import explore  # noqa: E402
from lp_mapping.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid2D  # noqa: E402
from lp_mapping.explore import (  # noqa: E402
    GoalProgress,
    NoPathScan,
    odom_pose_to_world,
    plan_step,
    point_cloud_xyz,
    write_json_atomic,
)
from lp_mapping.pose_history import TransformHistory  # noqa: E402


def test_scan_projects_local_xyz_using_odom_and_marks_ray_free_and_end_occupied():
    grid = OccupancyGrid2D(size=(4.0, 4.0), resolution=0.25, origin=(-2.0, -2.0))
    points = np.array([[0.0, 0.75, 0.2], [0.0, 1.25, 0.2]])

    grid.integrate_scan(points, pose=(0.0, 0.0, math.pi / 2))

    assert grid.value_at(-0.75, 0.0) == OCCUPIED
    assert grid.value_at(-1.25, 0.0) == OCCUPIED
    assert grid.value_at(-0.25, 0.0) == FREE


def test_scan_transforms_sensor_points_before_height_classification():
    grid = OccupancyGrid2D(
        size=(4.0, 4.0),
        resolution=0.25,
        origin=(-2.0, -2.0),
        min_z_m=0.025,
        max_z_m=3.0,
    )
    base_to_world = explore.odom_state_to_world_transform(
        (0.0, 0.0, 0.54, 0.0, 0.0, 0.0, 1.0),
        {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
    )
    lidar_in_base = np.eye(4)
    lidar_in_base[2, 3] = 0.1785
    sensor_to_world = base_to_world @ lidar_in_base

    integrated = grid.integrate_scan(
        np.array([[1.0, 0.0, -0.67]]),
        pose=(0.0, 0.0, 0.0),
        sensor_to_world=sensor_to_world,
    )

    assert integrated == 1
    assert grid.value_at(1.0, 0.0) == OCCUPIED


def test_stamped_scan_fails_closed_without_a_matching_pose_transform():
    grid = OccupancyGrid2D(size=(4.0, 4.0), resolution=0.25, origin=(-2.0, -2.0))
    history = TransformHistory(tolerance_s=0.05)
    transform = np.eye(4)
    transform[:2, 3] = (1.0, 1.0)
    history.add(10.0, transform)
    before = grid.data.copy()

    integrated, reason = explore.integrate_stamped_scan(
        grid,
        np.array([[1.0, 0.0, 0.2]]),
        stamp_s=20.0,
        base_transform_history=history,
        lidar_in_base=np.eye(4),
    )

    assert integrated == 0
    assert reason == "pose_not_covered"
    assert np.array_equal(grid.data, before)


def test_stamped_scan_uses_the_transform_at_the_sensor_stamp():
    grid = OccupancyGrid2D(size=(4.0, 4.0), resolution=0.25, origin=(-2.0, -2.0))
    history = TransformHistory(tolerance_s=0.02)
    old = np.eye(4)
    old[:2, 3] = (-1.0, 0.0)
    current = np.eye(4)
    current[:2, 3] = (1.0, 0.0)
    history.add(10.0, old)
    history.add(11.0, current)

    integrated, reason = explore.integrate_stamped_scan(
        grid,
        np.array([[0.5, 0.0, 0.2]]),
        stamp_s=10.01,
        base_transform_history=history,
        lidar_in_base=np.eye(4),
    )

    assert (integrated, reason) == (1, None)
    assert grid.value_at(-0.5, 0.0) == OCCUPIED
    assert grid.value_at(1.5, 0.0) == UNKNOWN


def test_transformed_scan_ray_starts_at_tilted_lidar_origin_not_base_xy():
    grid = OccupancyGrid2D(
        size=(4.0, 4.0),
        resolution=0.1,
        origin=(-2.0, -2.0),
    )
    pitch = math.radians(60.0)
    base_to_world = explore.odom_state_to_world_transform(
        (0.0, 0.0, 0.55, 0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)),
        {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
    )
    lidar_in_base = np.eye(4)
    lidar_in_base[2, 3] = 0.2
    lidar_to_world = base_to_world @ lidar_in_base
    lidar_origin = lidar_to_world[:2, 3]

    grid.integrate_scan(
        np.array([[0.8, 0.0, 0.5]]),
        sensor_to_world=lidar_to_world,
    )

    assert lidar_origin[0] > 0.15
    assert grid.value_at(lidar_origin[0], lidar_origin[1]) == FREE
    assert grid.value_at(0.0, 0.0) == UNKNOWN


def test_flat_floor_height_is_explicit_and_referenced_in_world_coordinates():
    grid = OccupancyGrid2D(
        size=(4.0, 4.0),
        resolution=0.25,
        origin=(-2.0, -2.0),
        terrain_model="flat_floor",
        ground_z_m=0.2,
        min_z_m=0.025,
    )
    transform = np.eye(4)
    transform[2, 3] = 0.2

    grid.integrate_scan(np.array([[1.0, 0.0, 0.0]]), sensor_to_world=transform)

    assert grid.value_at(1.0, 0.0) == FREE
    assert grid.ground_z_m == 0.2
    assert grid.terrain_model == "flat_floor"


def test_unsupported_terrain_is_rejected_instead_of_mapping_with_a_flat_floor():
    with pytest.raises(ValueError, match="flat_floor"):
        OccupancyGrid2D(
            size=(4.0, 4.0),
            resolution=0.25,
            origin=(-2.0, -2.0),
            terrain_model="sloped_floor",
            ground_z_m=0.0,
        )


def test_ground_returns_carve_but_are_not_projected_as_obstacles():
    grid = OccupancyGrid2D(
        size=(4.0, 4.0),
        resolution=0.25,
        origin=(-2.0, -2.0),
        min_z_m=0.025,
        max_z_m=3.0,
    )
    transform = np.eye(4)
    transform[2, 3] = 0.72

    integrated = grid.integrate_scan(
        np.array([[1.0, 0.0, -0.72]]),
        pose=(0.0, 0.0, 0.0),
        sensor_to_world=transform,
    )

    assert integrated == 1
    assert grid.value_at(1.0, 0.0) == FREE
    assert grid.value_at(0.5, 0.0) == FREE


def test_ground_ray_does_not_erase_measured_low_obstacle():
    grid = OccupancyGrid2D(
        size=(4.0, 4.0),
        resolution=0.25,
        origin=(-2.0, -2.0),
        min_z_m=0.025,
    )
    transform = np.eye(4)
    transform[2, 3] = 0.72
    grid.integrate_scan(
        np.array([[1.0, 0.0, -0.67]]),
        pose=(0.0, 0.0, 0.0),
        sensor_to_world=transform,
    )
    assert grid.value_at(1.0, 0.0) == OCCUPIED

    grid.integrate_scan(
        np.array([[1.5, 0.0, -0.72]]),
        pose=(0.0, 0.0, 0.0),
        sensor_to_world=transform,
    )

    assert grid.value_at(1.0, 0.0) == OCCUPIED


def test_high_return_does_not_carve_unmeasured_lower_space():
    grid = OccupancyGrid2D(
        size=(4.0, 4.0),
        resolution=0.25,
        origin=(-2.0, -2.0),
        max_z_m=3.0,
    )
    transform = np.eye(4)
    transform[2, 3] = 0.72

    integrated = grid.integrate_scan(
        np.array([[1.5, 0.0, 2.5]]),
        pose=(0.0, 0.0, 0.0),
        sensor_to_world=transform,
    )

    assert integrated == 0
    assert grid.value_at(1.0, 0.0) == UNKNOWN


def test_odom_transform_applies_sensor_tilt_to_world_height():
    pitch = math.radians(10.0)
    base_to_world = explore.odom_state_to_world_transform(
        (0.0, 0.0, 0.54, 0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)),
        {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
    )
    lidar_in_base = np.eye(4)
    lidar_in_base[2, 3] = 0.1785
    transform = base_to_world @ lidar_in_base
    sensor_point = np.array([[1.0, 0.0, -0.75, 1.0]])

    world = transform @ sensor_point.T

    assert float(world[2, 0]) == pytest.approx(
        0.54 - math.sin(pitch) + (0.1785 - 0.75) * math.cos(pitch),
        abs=1e-6,
    )


def test_relative_odom_pose_is_transformed_from_world_spawn():
    pose = odom_pose_to_world(
        (1.0, 2.0, math.pi / 4),
        spawn={"x": 4.0, "y": 5.0, "yaw": math.pi / 2},
    )

    assert pose == pytest.approx((2.0, 6.0, 3 * math.pi / 4))


def test_scan_ignores_points_inside_robot_footprint():
    grid = OccupancyGrid2D(size=(4.0, 4.0), resolution=0.25, origin=(-2.0, -2.0))
    grid.integrate_scan(
        np.array([[0.3, 0.0, 0.2], [1.0, 0.0, 0.2]]),
        pose=(0.0, 0.0, 0.0),
        self_exclusion_m=0.6,
    )

    assert grid.value_at(0.25, 0.0) != OCCUPIED
    assert grid.value_at(1.0, 0.0) == OCCUPIED


def test_frontier_selector_rejects_unknown_goal_without_reachable_free_boundary():
    grid = OccupancyGrid2D(size=(4.0, 4.0), resolution=0.5, origin=(-2.0, -2.0))
    grid.mark_circle((0.0, 0.0), 0.5, FREE)
    grid.mark_circle((1.5, 0.0), 0.5, OCCUPIED)

    goal = grid.closest_frontier((0.0, 0.0), robot_radius_m=0.3)

    assert goal is not None
    distance_to_obstacle = math.hypot(goal[0] - 1.5, goal[1])
    assert distance_to_obstacle >= 0.8
    assert grid.clear_at(goal, robot_radius_m=0.3)


def test_frontier_selector_returns_none_when_free_space_cannot_reach_unknown():
    grid = OccupancyGrid2D(size=(2.0, 2.0), resolution=0.25, origin=(-1.0, -1.0))
    grid.mark_rectangle((-1.0, -1.0), (1.0, 1.0), OCCUPIED)
    grid.mark_circle((0.0, 0.0), 0.3, FREE)

    assert grid.closest_frontier((0.0, 0.0), robot_radius_m=0.2) is None


def test_straight_segment_clearance_checks_every_robot_footprint():
    grid = OccupancyGrid2D(size=(6.0, 2.0), resolution=0.2, origin=(-3.0, -1.0))
    grid.mark_rectangle((-3.0, -1.0), (3.0, 1.0), FREE)
    grid.mark_rectangle((0.4, -0.8), (0.6, 0.0), OCCUPIED)

    assert not grid.segment_clear((-2.0, 0.0), (2.0, 0.0), robot_radius_m=0.4)
    assert grid.segment_clear((-2.0, 0.6), (2.0, 0.6), robot_radius_m=0.1)


def test_clearance_rejects_unknown_cells_inside_robot_footprint_and_path():
    grid = OccupancyGrid2D(size=(4.0, 4.0), resolution=0.5, origin=(-2.0, -2.0))
    grid.mark_rectangle((-2.0, -2.0), (2.0, 2.0), FREE)
    grid.mark(0.5, 0.5, UNKNOWN)

    assert not grid.clear_at((0.0, 0.5), robot_radius_m=0.7)
    assert not grid.segment_clear((-1.0, 0.5), (1.0, 0.5), robot_radius_m=0.7)


def test_ground_truth_guard_veto_does_not_feed_geometry_back_into_the_map():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.8

        def minimum_clearance(self, point):
            return 0.5 if point[0] > 0.2 else 5.0

    grid = OccupancyGrid2D(size=(3.0, 3.0), resolution=0.1, origin=(-1.5, -1.5))
    grid.mark_rectangle((-1.5, -1.5), (1.5, 1.5), FREE)
    grid.mark_rectangle((1.2, -1.5), (1.5, 1.5), UNKNOWN)
    before = set(grid.keepout)

    step = plan_step(grid, (0.0, 0.0, 0.0), 0.3, Guard(), 0.1, None)

    assert step["reason"] == "gt_guard"
    assert grid.keepout == before


def test_goal_progress_abandons_only_after_a_bounded_stall():
    progress = GoalProgress(stall_budget_s=5.0, progress_epsilon_m=0.2)
    goal = (2.0, 0.0)

    assert not progress.stalled(goal, (0.0, 0.0), now=0.0)
    assert not progress.stalled(goal, (0.1, 0.0), now=4.9)
    assert progress.stalled(goal, (0.1, 0.0), now=5.1)
    assert not progress.stalled(goal, (0.3, 0.0), now=5.2)
    assert not progress.stalled((3.0, 0.0), (0.3, 0.0), now=5.3)


def test_no_path_recovery_rearms_only_after_meaningful_translation():
    scan = NoPathScan(duration_s=5.0, angular_speed=0.5)
    start = (0.0, 0.0, 0.0)

    assert scan.command(no_path=True, allowed=True, now=10.0, pose=start) == (
        0.0,
        0.0,
        0.5,
    )
    assert scan.command(no_path=True, allowed=True, now=14.9, pose=start) == (
        0.0,
        0.0,
        0.5,
    )
    assert scan.command(no_path=True, allowed=True, now=15.0, pose=start) is None

    # A single planner flicker must not permit another stationary sweep.
    assert scan.command(no_path=False, allowed=True, now=16.0, pose=start) is None
    assert scan.command(no_path=True, allowed=True, now=16.1, pose=start) is None

    assert scan.command(
        no_path=False, allowed=True, now=20.0, pose=(0.25, 0.0, 0.0)
    ) is None
    assert scan.command(
        no_path=True, allowed=True, now=20.1, pose=(0.25, 0.0, 0.0)
    ) == (0.0, 0.0, 0.5)
    assert scan.command(
        no_path=True, allowed=False, now=21.0, pose=(0.25, 0.0, 0.0)
    ) is None


def test_saved_startup_shadow_recovers_after_scan_rotation_with_live_planner():
    fixture = Path(__file__).with_name("fixtures") / "startup_shadow_233819.npz"
    with np.load(fixture, allow_pickle=False) as snapshot:
        assert str(snapshot["source_job"]) == "bp-m3-4-20261217T233819"
        lidar = np.asarray(snapshot["lidar"], dtype=float)
        startup_pose = tuple(float(value) for value in snapshot["lidar_pose"])

    class NoGeometryGuard:
        robot_radius_m = 0.6

        @staticmethod
        def minimum_clearance(point):
            return 100.0

    grid = OccupancyGrid2D(
        size=(32.0, 22.0),
        resolution=0.1,
        origin=(-16.0, -11.0),
    )
    grid.integrate_scan(lidar, startup_pose, self_exclusion_m=0.9)
    initial = plan_step(
        grid,
        startup_pose,
        0.65,
        NoGeometryGuard(),
        0.1,
        None,
        retreat_below_m=0.72,
        turn_min_m=0.75,
    )

    assert initial["reason"] == "no_path"
    assert not grid.clear_at(startup_pose[:2], 0.65)

    scan = NoPathScan()
    now = 1.0
    scan_command = scan.command(
        no_path=True, allowed=True, now=now, pose=startup_pose
    )
    assert scan_command == (0.0, 0.0, 0.5)
    now += 0.7
    rotated_pose = (
        startup_pose[0],
        startup_pose[1],
        startup_pose[2] + scan_command[2] * 0.7,
    )
    grid.integrate_scan(lidar, rotated_pose, self_exclusion_m=0.9)
    recovered = plan_step(
        grid,
        rotated_pose,
        0.65,
        NoGeometryGuard(),
        0.1,
        None,
        retreat_below_m=0.72,
        turn_min_m=0.75,
    )

    assert grid.clear_at(rotated_pose[:2], 0.65)
    assert recovered["reason"] is None
    assert recovered["path_length"] > 1
    assert scan.command(
        no_path=False, allowed=True, now=now, pose=rotated_pose
    ) is None
    # A later planner flicker at the original deadline must not start a second episode.
    assert scan.command(
        no_path=True,
        allowed=True,
        now=14.2,
        pose=rotated_pose,
    ) is None


def test_saved_low_lidar_return_maps_as_obstacle_in_production_frame():
    fixture = Path(__file__).with_name("fixtures") / "startup_shadow_233819.npz"
    with np.load(fixture, allow_pickle=False) as snapshot:
        lidar = np.asarray(snapshot["lidar"], dtype=float)
        pose = np.asarray(snapshot["lidar_pose"], dtype=float)
    low_foot = lidar[np.where((lidar[:, 2] >= -0.68) & (lidar[:, 2] <= -0.66))[0][0]]
    yaw = float(pose[2])
    base_to_world = explore.odom_state_to_world_transform(
        (
            float(pose[0]),
            float(pose[1]),
            0.54,
            0.0,
            0.0,
            math.sin(yaw / 2),
            math.cos(yaw / 2),
        ),
        {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
    )
    lidar_in_base = np.eye(4)
    lidar_in_base[2, 3] = 0.1785
    lidar_to_world = base_to_world @ lidar_in_base
    grid = OccupancyGrid2D(
        size=(32.0, 22.0),
        resolution=0.1,
        origin=(-16.0, -11.0),
        min_z_m=0.025,
    )

    history = TransformHistory(tolerance_s=0.01)
    history.add(10.0, base_to_world)
    integrated, reason = explore.integrate_stamped_scan(
        grid,
        np.asarray([low_foot]),
        stamp_s=10.0,
        base_transform_history=history,
        lidar_in_base=lidar_in_base,
    )
    world_point = lidar_to_world @ np.array([*low_foot, 1.0])

    assert (integrated, reason) == (1, None)
    assert 0.025 < world_point[2] < 0.07
    assert grid.value_at(world_point[0], world_point[1]) == OCCUPIED


def test_frontier_selector_rejects_goal_whose_direct_drive_crosses_obstacle():
    grid = OccupancyGrid2D(size=(6.0, 4.0), resolution=0.25, origin=(-3.0, -2.0))
    grid.mark_rectangle((-3.0, -2.0), (3.0, 2.0), FREE)
    grid.mark_rectangle((-0.3, -2.0), (-0.05, -0.6), OCCUPIED)
    grid.mark_rectangle((2.2, -0.6), (2.4, 0.6), UNKNOWN)

    goal = grid.closest_frontier((1.0, 0.0), robot_radius_m=0.3)

    assert goal is not None
    assert not (goal[0] < -0.3 and goal[1] < -0.6)
    assert grid.segment_clear((1.0, 0.0), goal, robot_radius_m=0.3)


def test_frontier_path_routes_around_an_obstacle_when_the_direct_line_is_blocked():
    grid = OccupancyGrid2D(size=(6.0, 4.0), resolution=0.25, origin=(-3.0, -2.0))
    grid.mark_rectangle((-3.0, -2.0), (3.0, 2.0), FREE)
    grid.mark_rectangle((-0.3, -2.0), (-0.05, -0.5), OCCUPIED)
    grid.mark_rectangle((-1.6, -0.4), (-1.0, 0.4), UNKNOWN)

    path = grid.path_to_closest_frontier((1.0, 0.0, 0.0), robot_radius_m=0.2)

    assert path
    assert any(point[1] > 0.0 for point in path)
    assert all(
        grid.segment_clear(a, b, robot_radius_m=0.2)
        for a, b in zip(path, path[1:])
    )


def test_frontier_path_uses_camera_gain_for_unseen_obstacle_views():
    grid = OccupancyGrid2D(size=(7.0, 3.0), resolution=0.5, origin=(-3.5, -1.5))
    grid.mark_rectangle((-1.0, -1.0), (1.0, 1.0), FREE)

    class PreferEast:
        @staticmethod
        def gain_at(pose):
            return 20 if pose[0] > 0.0 else 0

    path = grid.path_to_closest_frontier(
        (0.0, 0.0, 0.0), robot_radius_m=0.2, camera_coverage=PreferEast()
    )

    assert path[-1][0] > 0.0


def test_frontier_planner_excludes_an_abandoned_goal_without_changing_map_cells():
    grid = OccupancyGrid2D(size=(6.0, 3.0), resolution=0.25, origin=(-3.0, -1.5))
    grid.mark_rectangle((-1.25, -1.0), (1.25, 1.0), FREE)

    original = grid.path_to_closest_frontier((0.0, 0.0, 0.0), robot_radius_m=0.2)
    abandoned = grid.world_to_cell(*original[-1])
    values_before = grid.data.copy()

    alternate = grid.path_to_closest_frontier(
        (0.0, 0.0, 0.0),
        robot_radius_m=0.2,
        excluded_cells={(abandoned.x, abandoned.y)},
    )

    assert alternate and alternate[-1] != original[-1]
    assert np.array_equal(grid.data, values_before)


def test_path_to_goal_routes_through_radius_clear_free_cells():
    grid = OccupancyGrid2D(size=(5.0, 3.0), resolution=0.25, origin=(-2.5, -1.5))
    grid.mark_rectangle((-2.5, -1.5), (2.5, 1.5), FREE)
    grid.mark_rectangle((-0.2, -1.5), (0.2, 0.5), OCCUPIED)

    path = grid.path_to_goal(
        (-0.8, -1.0, 0.0), (2.0, 1.0), robot_radius_m=0.3
    )

    assert path and path[-1] == (2.0, 1.0)
    assert all(grid.segment_clear(a, b, 0.3) for a, b in zip(path, path[1:]))


def test_save_png_writes_a_real_indexed_map_image(tmp_path):
    grid = OccupancyGrid2D(size=(2.0, 2.0), resolution=1.0, origin=(-1.0, -1.0))
    grid.mark(-0.5, -0.5, FREE)
    grid.mark(0.5, 0.5, OCCUPIED)
    path = tmp_path / "map.png"
    path.write_bytes(b"stale")
    path.chmod(0o444)

    grid.save_png(path)

    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert path.stat().st_size > 50
    assert path.stat().st_mode & 0o777 == 0o666


def test_atomic_json_is_world_writable_after_replacement(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text('{"stale": true}')
    path.chmod(0o444)

    write_json_atomic(path, {"fresh": True})

    assert path.read_text() == '{\n  "fresh": true\n}\n'
    assert path.stat().st_mode & 0o777 == 0o666


def test_point_cloud_xyz_reads_packed_float32_points():
    fields = [
        type("Field", (), {"name": "x", "offset": 0, "datatype": 7})(),
        type("Field", (), {"name": "y", "offset": 4, "datatype": 7})(),
        type("Field", (), {"name": "z", "offset": 8, "datatype": 7})(),
    ]
    message = type(
        "Cloud",
        (),
        {
            "fields": fields,
            "is_bigendian": False,
            "point_step": 12,
            "row_step": 24,
            "width": 2,
            "height": 1,
            "data": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype="<f4").tobytes(),
        },
    )()

    assert point_cloud_xyz(message) == [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]


def test_point_cloud_xyz_caps_dense_clouds_without_materializing_every_point():
    fields = [
        type("Field", (), {"name": "x", "offset": 0, "datatype": 7})(),
        type("Field", (), {"name": "y", "offset": 4, "datatype": 7})(),
        type("Field", (), {"name": "z", "offset": 8, "datatype": 7})(),
    ]
    data = np.arange(12, dtype="<f4").tobytes()
    message = type(
        "Cloud",
        (),
        {
            "fields": fields,
            "is_bigendian": False,
            "point_step": 12,
            "row_step": len(data),
            "width": 4,
            "height": 1,
            "data": data,
        },
    )()

    points = point_cloud_xyz(message, max_points=2)

    assert points == [(0.0, 1.0, 2.0), (6.0, 7.0, 8.0)]


def _navigation_grid():
    grid = OccupancyGrid2D((7, 6), 0.1, (-3, -3))
    grid.data.fill(FREE)
    return grid


class _ClearGuard:
    def __init__(self, radius=0.6):
        self.robot_radius_m = radius

    def minimum_clearance(self, point):
        return 3.0


def _frontier_step(grid, path, *, guard=None, pose=(0.0, 0.0, 0.0), radius=0.65,
                   retreat=0.62, turn=0.75, version=1, plan_version=1,
                   request_id=1, relocation=False, now=0.0):
    from lp_mapping.planner import PlannerResult

    result = PlannerResult(
        request_id, "frontier", plan_version, 1, 1, path, (*path[0], pose[2]),
        0.0, None, turn_feasible=True, relocation=relocation,
    )
    return explore.plan_step_from_result(
        result, expected_request_id=request_id, grid=grid, grid_version=version,
        coverage_version=1, pose=pose, radius_m=radius, guard_monitor=guard or _ClearGuard(),
        resolution=grid.resolution, last_goal=None, retreat_below_m=retreat, turn_min_m=turn, now=now,
    )


def test_keepout_from_registry_blocks_ladder_base_cells(tmp_path):
    from lp_mapping.turn_feasible import mask_at, route_masks
    from lp_memory.registry import LadderRegistry

    grid = _navigation_grid()
    registry = LadderRegistry(tmp_path / "ladders.sqlite")
    registry.observe(
        "A-frame", (0.0, 0.0, 0.0, 0.0), covariance=[0.0] * 16,
        footprint=((-0.4, -0.3), (0.4, -0.3), (0.4, 0.3), (-0.4, 0.3)),
    )
    grid.project_ladder_keepouts(registry.all())
    grid.integrate_scan([[2, 0, 0.2]], (-1, 0, 0))

    assert grid.value_at(0.25, 0.05) == FREE
    assert not grid.clear_at((0.25, 0.05), 0.1)
    assert not grid.clear_at((0.85, 0.05), 0.55)
    drive, turn = route_masks(grid, 0.5, 0.75)
    assert not mask_at(grid, drive, (0.85, 0.05))
    assert not mask_at(grid, turn, (0.85, 0.05))
    assert mask_at(grid, drive, (-1.5, 0.05))


class _ForwardVeto(_ClearGuard):
    def minimum_clearance(self, point):
        x, _ = point
        return 0.5 if x > 0.05 else 1.0


def test_recovery_veto_cannot_choose_the_opposite_direction():
    path = ((0.0, 0.0), (0.4, 0.0))
    assert _frontier_step(_navigation_grid(), path, relocation=True)["cmd"][0] > 0

    grid = _navigation_grid()
    vetoed = _frontier_step(grid, path, guard=_ForwardVeto(), relocation=True)
    assert vetoed["cmd"] == (0.0, 0.0, 0.0)
    assert vetoed["reason"] == "gt_turn_guard_blocked"


def test_drive_veto_does_not_trigger_recovery_or_blacklist_the_goal():
    path = ((0.0, 0.0), (1.0, 0.0))
    assert _frontier_step(_navigation_grid(), path)["cmd"] == (0.35, 0.0, 0.0)

    grid = _navigation_grid()
    vetoed = _frontier_step(grid, path, guard=_ForwardVeto())
    assert vetoed["cmd"] == (0.0, 0.0, 0.0)
    assert vetoed["reason"] == "gt_guard"
    excluded = set()
    assert not explore.abandon_guarded_frontier(vetoed, "frontier", grid, excluded)
    assert not excluded
    assert not explore.discard_planner_result(vetoed)

    path_back = ((0.0, 0.0), (-0.4, 0.0))
    # Even a new request must not pivot into recovery using the same evidence.
    assert _frontier_step(grid, path_back, request_id=2, relocation=True)["cmd"] == (0.0, 0.0, 0.0)
    grid.mark(0.9, 0.0, OCCUPIED)
    waiting = _frontier_step(grid, path_back, request_id=2, version=2, relocation=True)
    assert waiting["cmd"] == (0.0, 0.0, 0.0)
    assert explore.discard_planner_result(waiting)
    assert _frontier_step(
        grid, path_back, request_id=3, version=2, plan_version=2, relocation=True,
    )["cmd"][0] < 0


@pytest.mark.parametrize("goal", [(1.0, 0.06), (0.0, 1.0)])
def test_turn_veto_does_not_choose_a_translation(goal):
    class TurnVeto(_ClearGuard):
        def minimum_clearance(self, point):
            return 0.7 if abs(point[0]) <= 0.05 else 1.0

    path = ((0.0, 0.0), goal)
    assert _frontier_step(_navigation_grid(), path)["cmd"][2] > 0
    vetoed = _frontier_step(_navigation_grid(), path, guard=TurnVeto())
    assert vetoed["cmd"] == (0.0, 0.0, 0.0)
    assert vetoed["reason"] == "gt_turn_guard_blocked"


def test_turn_feasible_follower_finishes_waypoint_before_unsafe_corner_cut():
    grid = _navigation_grid()
    grid.mark(0.75, 0.25, OCCUPIED)

    step = _frontier_step(
        grid, ((0.0, 0.5), (0.0, 0.095), (2.5, 0.095)), pose=(0.0, 0.175, -math.pi / 2),
        guard=_ClearGuard(0.1), radius=0.1, retreat=0.1, turn=0.2,
    )
    assert step["target"] == (0.0, 0.095)
    assert step["cmd"][0] > 0


def test_registry_clearance_uses_measured_geometry_not_twice_rasterized_cells(tmp_path):
    from lp_mapping.turn_feasible import mask_segment, route_masks
    from lp_memory.registry import LadderRegistry

    grid = _navigation_grid()
    registry = LadderRegistry(tmp_path / "ladders.sqlite")
    registry.observe("ladder", (0.0, 0.0, 0.0, 0.0), covariance=[0.0] * 16,
                     footprint=((-0.3, -0.5), (0.31, -0.5), (0.31, 0.5), (-0.3, 0.5)))
    grid.project_ladder_keepouts(registry.all())
    drive, _ = route_masks(grid, 0.65, 0.75)

    assert mask_segment(grid, drive, (0.98, 0.0), (0.98, 0.2))
    assert not mask_segment(grid, drive, (0.94, 0.0), (0.94, 0.2))


def test_frontier_relocation_does_not_repeat_a_veto_without_a_fresh_plan():
    grid = _navigation_grid()
    checked = []

    class VetoBothEnds:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):
            checked.append(point)
            return 0.5 if abs(point[0]) > 0.1 else 0.7

    def step(version, plan_version, request_id):
        return _frontier_step(
            grid, ((0.0, 0.0), (0.4, 0.0)), guard=VetoBothEnds(), relocation=True,
            version=version, plan_version=plan_version, request_id=request_id,
        )

    assert step(1, 1, 1)["cmd"] == (0.0, 0.0, 0.0)
    assert any(p[0] > 0.1 for p in checked) and not any(p[0] < -0.1 for p in checked)
    checked.clear()
    assert step(1, 1, 1)["cmd"] == (0.0, 0.0, 0.0)
    assert step(2, 1, 1)["cmd"] == (0.0, 0.0, 0.0)
    assert not checked
    assert step(2, 2, 2)["cmd"] == (0.0, 0.0, 0.0)
    assert any(p[0] > 0.1 for p in checked) and not any(p[0] < -0.1 for p in checked)


def test_frontier_relocation_stops_if_motion_does_not_progress():
    grid = _navigation_grid()

    def step(now):
        return _frontier_step(grid, ((0.0, 0.0), (0.4, 0.0)), relocation=True, now=now)

    assert step(0.0)["cmd"][0] > 0
    timed_out = step(6.0)
    assert timed_out["cmd"] == (0.0, 0.0, 0.0)
    assert timed_out["recovery_status"] == "motion_deadline"
    waiting = step(7.0)
    assert waiting["cmd"] == (0.0, 0.0, 0.0)
    assert waiting["recovery_status"] == "waiting_for_fresh_plan"


def test_turn_feasible_follower_aligns_with_the_swept_leg_before_driving():
    grid = _navigation_grid()
    grid.mark(1.55, 0.25, OCCUPIED)

    pose = (0.0, 0.095, 0.02)
    step = _frontier_step(
        grid, (pose[:2], (2.5, 0.095)), pose=pose,
        guard=_ClearGuard(0.1), radius=0.1, retreat=0.1, turn=0.2,
    )
    assert step["cmd"][0] == 0.0
    assert step["cmd"][2] < 0.0


def test_turn_clearance_uses_observed_ladder_extent_and_keeps_unexplained_lidar_padding(tmp_path):
    from lp_mapping.turn_feasible import mask_at, route_masks
    from lp_memory.registry import LadderRegistry

    grid = _navigation_grid()
    grid.mark(0.05, 0.05, OCCUPIED)
    grid.mark(-1.85, 0.05, OCCUPIED)
    registry = LadderRegistry(tmp_path / "ladders.sqlite")
    registry.observe("ladder", (0.0, 0.0, 0.0, 0.0), covariance=[0.0] * 16,
                     footprint=((-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)))
    grid.project_ladder_keepouts(registry.all())
    _, turn = route_masks(grid, 0.65, 0.75)

    assert mask_at(grid, turn, (0.95, 0.05))
    assert not mask_at(grid, turn, (0.85, 0.05))
    assert not mask_at(grid, turn, (-1.85, 0.95))  # unexplained sparse return


def test_turn_requires_observed_space_across_the_turn_sweep():
    from lp_mapping.turn_feasible import mask_at, route_masks

    grid = _navigation_grid()
    grid.mark(0.75, 0.05, UNKNOWN)
    drive, turn = route_masks(grid, 0.65, 0.75)

    assert mask_at(grid, drive, (0.05, 0.05))
    assert not mask_at(grid, turn, (0.05, 0.05))


def test_fresh_map_that_invalidates_recovery_can_supply_a_new_stop():
    grid = _navigation_grid()

    def step(version, plan_version, request_id, goal, now):
        return _frontier_step(
            grid, ((0.0, 0.0), goal), relocation=True, version=version,
            plan_version=plan_version, request_id=request_id, now=now,
        )

    assert step(1, 1, 1, (0.6, 0.0), 0.0)["cmd"][0] > 0
    # A previously unseen low obstacle rules out the original stopping pose.
    grid.integrate_depth_obstacles([[1.25, 0, 0.12]], sensor_origin=(0, 0, 0.7))
    rejected = step(2, 1, 1, (0.6, 0.0), 0.1)
    assert rejected["cmd"] == (0.0, 0.0, 0.0)
    assert rejected["recovery_status"] == "sensor_path_changed"
    assert step(2, 2, 2, (0.3, 0.0), 0.2)["cmd"][0] > 0


def test_active_recovery_stops_when_heading_drifts_toward_a_low_obstacle():
    grid = _navigation_grid()
    grid.integrate_depth_obstacles([[0.35, 0.25, 0.12]], sensor_origin=(0, 0, 0.7))
    path = ((0.0, 0.095), (0.6, 0.095))

    def step(yaw):
        return _frontier_step(
            grid, path, pose=(0.0, 0.095, yaw), relocation=True,
            guard=_ClearGuard(0.1), radius=0.1, retreat=0.1, turn=0.2,
        )

    assert step(0.0)["cmd"][0] > 0
    assert step(0.14)["cmd"] == (0.0, 0.0, 0.0)
