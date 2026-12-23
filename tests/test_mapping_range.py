import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.finalize import main as finalize  # noqa: E402
from lp_mapping.grid import FREE, OCCUPIED, UNKNOWN, OccupancyGrid2D  # noqa: E402
from lp_mapping.explore import (  # noqa: E402
    PathLength,
    choose_planned_path,
    observation_skip_reason,
    revisit_expired,
    select_revisit_records,
)


def test_default_range_is_five_metres_and_far_return_is_not_marked():
    grid = OccupancyGrid2D(size=(20.0, 4.0), resolution=0.25, origin=(-2.0, -2.0))
    assert grid.max_range_m == 5.0
    grid.integrate_scan(np.array([[8.0, 0.0, 0.2]]), pose=(0.0, 0.0, 0.0))
    assert grid.value_at(8.0, 0.0) == UNKNOWN
    assert grid.value_at(4.0, 0.0) == FREE  # carved up to range only
    assert grid.value_at(6.0, 0.0) == UNKNOWN


def test_near_return_still_marked_and_range_configurable():
    grid = OccupancyGrid2D(size=(20.0, 4.0), resolution=0.25, origin=(-2.0, -2.0), max_range_m=2.0)
    grid.integrate_scan(np.array([[1.5, 0.0, 0.2], [4.0, 0.0, 0.2]]), pose=(0.0, 0.0, 0.0))
    assert grid.value_at(1.5, 0.0) == OCCUPIED
    assert grid.value_at(3.0, 0.0) == UNKNOWN


def test_path_length_sums_steps_and_ignores_jitter():
    tracker = PathLength(min_step_m=0.0)
    for point in [(0, 0), (3, 4), (3, 4), (3, 7)]:
        tracker.update(point)
    assert tracker.total_m == 8.0
    assert len(tracker.trajectory) >= 3


def _run(tmp_path, **explore):
    base = {"collisions": 0, "path_length_m": 20.0, "coverage_pct": 90.0}
    base.update(explore)
    (tmp_path / "explore_metrics.json").write_text(json.dumps(base))
    (tmp_path / "metrics.json").write_text(json.dumps({"fell": False, "collisions": 0}))
    return finalize([str(tmp_path)])


def test_finalize_gates(tmp_path):
    assert _run(tmp_path) == 0
    assert _run(tmp_path, path_length_m=14.9) != 0
    assert _run(tmp_path, coverage_pct=79.9) != 0
    assert _run(tmp_path, collisions=1) != 0
    assert _run(tmp_path, path_length_m=None) != 0
    (tmp_path / "metrics.json").write_text(json.dumps({"fell": True}))
    assert finalize([str(tmp_path)]) != 0


def test_finished_revisit_tour_returns_control_to_frontier_planning():
    calls = []

    def revisit_path():
        calls.append(True)
        return [(1.0, 1.0)]

    assert choose_planned_path(True, [], None, revisit_path) is None
    assert calls == []
    assert choose_planned_path(False, [{"tag": "LAD-001"}], None, revisit_path) is None
    assert calls == []
    assert choose_planned_path(True, [{"tag": "LAD-001"}], None, revisit_path) == [
        (1.0, 1.0)
    ]


def test_revisit_tour_keeps_tentative_tracks_available_for_confirmation():
    class Record:
        def __init__(self, tag, observations):
            self.tag = tag
            self.observations = observations

    records = [Record("LAD-001", 3), Record("LAD-002", 1), Record("LAD-003", 2)]

    assert [record.tag for record in select_revisit_records(records)] == [
        "LAD-002",
        "LAD-001",
        "LAD-003",
    ]


def test_revisit_tour_prefers_tracks_without_a_second_viewpoint():
    class Record:
        def __init__(self, tag, observations):
            self.tag = tag
            self.observations = observations

    records = [Record("LAD-001", 3), Record("LAD-002", 2), Record("LAD-003", 2)]
    views = {"LAD-001": 2, "LAD-002": 1, "LAD-003": 1}

    ordered = [r.tag for r in select_revisit_records(records, views=views)]
    assert ordered[-1] == "LAD-001"  # already seen from two viewpoints: last


def test_revisit_target_gives_up_after_its_budget():
    assert not revisit_expired(100.0, 130.0, 60.0)
    assert revisit_expired(100.0, 161.0, 60.0)
    assert not revisit_expired(None, 500.0, 60.0)


def test_guard_block_marks_keepout_not_a_fake_obstacle_that_traps_the_robot():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.8

        def minimum_clearance(self, point):  # GT: every point east of x=0.75 is "too close"
            return 0.5 if point[0] > 0.75 else 5.0

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    for x in np.arange(-3.0, 3.0, 0.1):
        for y in np.arange(-3.0, 3.0, 0.1):
            if x < 1.2:
                grid.mark(x, y, FREE)
    step = plan_step(grid, (0.0, 0.0, 0.0), 0.3, Guard(), 0.1, None)
    assert step["reason"] in (None, "gt_guard")
    # Nothing around the robot becomes OCCUPIED, so planning is never stuck at its own pose.
    assert not (grid.data == OCCUPIED).any()
    assert grid.clear_at((0.0, 0.0), 0.3)
    again = plan_step(grid, (0.0, 0.0, 0.0), 0.3, Guard(), 0.1, None)
    assert again["path_length"] > 0


def test_robot_inside_final_guard_margin_is_stopped_even_if_a_path_leads_away():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):  # wall at x = -0.55 -> clearance grows with x
            return point[0] + 0.55

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    for x in np.arange(-3.0, 3.0, 0.1):
        for y in np.arange(-3.0, 3.0, 0.1):
            if x < 2.0:
                grid.mark(x, y, FREE)
    # start at clearance 0.55 (< guard 0.6): moving +x is allowed, moving -x is not.
    away = plan_step(grid, (0.0, 0.0, 0.0), 0.3, Guard(), 0.1, None)
    assert away["reason"] == "gt_guard"
    assert away["cmd"] == (0.0, 0.0, 0.0)


def test_later_free_ray_clears_a_stale_ghost_obstacle():
    grid = OccupancyGrid2D(size=(8.0, 4.0), resolution=0.25, origin=(-2.0, -2.0))
    grid.mark(1.0, 0.0, OCCUPIED)  # ghost return
    grid.integrate_scan(np.array([[3.0, 0.0, 0.2]]), pose=(0.0, 0.0, 0.0))
    assert grid.value_at(1.0, 0.0) == FREE
    assert grid.value_at(3.0, 0.0) == OCCUPIED


def test_stall_snapshot_lists_cells_near_robot_and_png_marks_them(tmp_path):
    from lp_mapping.explore import stall_snapshot

    grid = OccupancyGrid2D(size=(8.0, 8.0), resolution=0.5, origin=(-4.0, -4.0))
    grid.mark(1.0, 0.0, OCCUPIED)
    grid.mark(0.0, 0.0, FREE)
    grid.mark(3.8, 3.8, OCCUPIED)  # farther than 3 m
    snap = stall_snapshot(grid, (0.0, 0.0, 0.0), goal=(2.0, 2.0), t_s=12.0, radius_m=3.0)
    assert snap["pose"] == [0.0, 0.0, 0.0] and snap["goal"] == [2.0, 2.0]
    assert [1.25, 0.25] in snap["occupied"] and [3.75, 3.75] not in snap["occupied"]
    assert snap["unknown_count"] > 0 and snap["occupied_count"] == 1
    path = tmp_path / "map.png"
    grid.save_png(path, trajectory=[(0, 0), (1, 1)], marks=[(c[0], c[1]) for c in snap["occupied"]])
    assert path.read_bytes().startswith(b"\x89PNG")


def test_repeated_guard_vetoes_do_not_write_gt_geometry_into_the_map():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.8

        def minimum_clearance(self, point):  # a GT obstacle the map cannot see, around (1, 0)
            return max(0.0, math.hypot(point[0] - 1.0, point[1]) - 0.1)

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    for x in np.arange(-3.0, 3.0, 0.1):
        for y in np.arange(-3.0, 3.0, 0.1):
            if x < 2.0:
                grid.mark(x, y, FREE)
    map_before = grid.data.copy()
    targets = []
    for _ in range(40):
        step = plan_step(grid, (0.0, 0.0, 0.0), 0.3, Guard(), 0.1, None)
        targets.append((step["reason"], step["target"]))
    blocked_targets = [t for r, t in targets if r == "gt_guard"]
    assert len(blocked_targets) == 40
    assert len(set(blocked_targets)) == 1
    assert np.array_equal(grid.data, map_before)
    assert grid.keepout == set()


def test_robot_too_close_to_gt_obstacle_stops_at_the_final_guard():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.6

        def minimum_clearance(self, point):  # wall at x = -0.55
            return point[0] + 0.55

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    for x in np.arange(-3.0, 3.0, 0.1):
        for y in np.arange(-3.0, 3.0, 0.1):
            if x < 2.0:
                grid.mark(x, y, FREE)
    step = plan_step(grid, (0.0, 0.0, 0.0), 0.3, Guard(), 0.1, None, retreat_below_m=0.6)
    assert step["reason"] == "gt_guard"
    assert step["cmd"] == (0.0, 0.0, 0.0)


def test_no_in_place_turn_when_footprint_swing_would_touch_wall():
    from lp_mapping.explore import plan_step

    class Guard:
        robot_radius_m = 0.5

        def minimum_clearance(self, point):  # wall at x = -0.65
            return point[0] + 0.65

    grid = OccupancyGrid2D(size=(6.0, 6.0), resolution=0.1, origin=(-3.0, -3.0))
    for x in np.arange(-3.0, 3.0, 0.1):
        for y in np.arange(-3.0, 3.0, 0.1):
            if x < 2.0:
                grid.mark(x, y, FREE)
    # Frontier is to the left (+y) of a robot facing +x: needs a turn, but only 0.65 m of room.
    step = plan_step(grid, (0.0, 0.0, -1.5), 0.3, Guard(), 0.1, None, turn_min_m=0.75)
    assert step["cmd"][2] == 0.0
    assert step["reason"] in (
        "gt_turn_guard",
        "gt_turn_guard_blocked",
        "straight_recovery",
        None,
        "no_path",
        "gt_guard",
    )
    roomy = plan_step(grid, (1.0, 0.0, -1.5), 0.3, Guard(), 0.1, None, turn_min_m=0.75)
    assert roomy["reason"] != "gt_turn_guard"


def test_observation_skip_reason_names_the_gate():
    base = dict(
        ready=True, due=True, busy=False, rgb_stamp=10.0, depth_stamp=10.05,
        lidar_stamp=10.0, camera_pose=(0, 0, 0), lidar_pose=(0, 0, 0),
    )
    assert observation_skip_reason(**base) is None
    assert observation_skip_reason(**{**base, "ready": False}) == "inputs_missing"
    assert observation_skip_reason(**{**base, "due": False}) == "not_due"
    assert observation_skip_reason(**{**base, "busy": True}) == "detector_busy"
    assert observation_skip_reason(**{**base, "depth_stamp": 10.5}) == "rgb_depth_stamp_gap"
    assert observation_skip_reason(**{**base, "camera_pose": None}) == "pose_not_covered"


def test_observation_gate_accepts_exact_rgb_depth_boundary():
    from lp_mapping.explore import observation_skip_reason

    base = dict(
        ready=True, due=True, busy=False, rgb_stamp=10.0, depth_stamp=10.2,
        lidar_stamp=10.0, camera_pose=(0, 0, 0), lidar_pose=(0, 0, 0),
    )
    assert observation_skip_reason(**base) is None
    assert observation_skip_reason(
        **{**base, "depth_stamp": 10.2001}
    ) == "rgb_depth_stamp_gap"


def test_observation_telemetry_counts_not_due_and_separates_pair_outcomes():
    from lp_mapping.explore import ObservationTelemetry

    telemetry = ObservationTelemetry()
    common = dict(
        now_s=20.0,
        rgb_stamp=10.0,
        depth_stamp=10.05,
        rgb_received_s=19.8,
        depth_received_s=19.9,
        due_remaining_s=1.5,
    )
    telemetry.record(reason="not_due", **common)
    telemetry.record(reason=None, **common)
    telemetry.record(
        reason="rgb_depth_stamp_gap",
        **{**common, "rgb_stamp": 11.0, "depth_stamp": 11.3},
    )
    report = telemetry.report()

    assert report["observation_gate_counts"] == {
        "not_due": 1,
        "accepted": 1,
        "rgb_depth_stamp_gap": 1,
    }
    assert report["rgb_depth_candidate_gap_s"] == {
        "n": 2, "min": 0.05, "median": 0.3, "max": 0.3
    }
    assert report["rgb_depth_accepted_gap_s"]["n"] == 1
    assert report["rgb_depth_stamp_rejected_gap_s"]["n"] == 1
    assert report["observation_callback_samples"][0]["rgb_callback_age_s"] == 0.2


def test_observation_telemetry_caps_deduplication_state():
    from lp_mapping.explore import ObservationTelemetry

    telemetry = ObservationTelemetry(max_samples=2)
    for index in range(10):
        common = dict(
            now_s=20.0,
            rgb_stamp=float(index),
            depth_stamp=float(index) + 0.05,
            rgb_received_s=19.9,
            depth_received_s=19.9,
            due_remaining_s=0.0,
        )
        telemetry.record(reason=None, **common)
        telemetry.record(
            reason="rgb_depth_stamp_gap",
            **{**common, "depth_stamp": float(index) + 0.3},
        )

    assert len(telemetry._candidate_stamps) == 2
    assert len(telemetry._accepted_stamps) == 2
    assert len(telemetry._rejected_stamps) == 2
    assert len(telemetry.report()["observation_callback_samples"]) == 2


def test_sensor_callback_telemetry_is_bounded_but_counts_every_callback():
    from lp_mapping.explore import SensorCallbackTelemetry

    telemetry = SensorCallbackTelemetry(max_samples_per_topic=2)
    for index in range(5):
        token = telemetry.begin("rgb", stamp_s=float(index), now_s=10.0 + index)
        telemetry.finish(token, now_s=10.1 + index, outcome="ok")

    report = telemetry.report()["sensor_callback_telemetry"]
    rgb = report["rgb"]

    assert rgb["count"] == 5
    assert rgb["outcomes"] == {"ok": 5}
    assert rgb["first_stamp_s"] == 0.0
    assert rgb["last_stamp_s"] == 4.0
    assert rgb["duration_s"] == {"min": 0.1, "max": 0.1, "mean": 0.1}
    assert len(rgb["samples"]) == 2
    assert rgb["samples"][-1]["index"] == 5
    assert rgb["callback_interval_s"] == {
        "min": 1.0, "max": 1.0, "mean": 1.0
    }


def test_sensor_callback_telemetry_preserves_exception_outcomes():
    from lp_mapping.explore import SensorCallbackTelemetry

    telemetry = SensorCallbackTelemetry()
    token = telemetry.begin("depth", stamp_s=12.5, now_s=30.0)
    telemetry.finish(token, now_s=30.2, outcome="exception")

    report = telemetry.report()["sensor_callback_telemetry"]["depth"]
    assert report["outcomes"] == {"exception": 1}
    assert report["samples"][0]["outcome"] == "exception"


def test_sensor_qos_report_records_requested_and_offered_profiles_without_ros_changes():
    from lp_mapping.explore import sensor_qos_report

    class Policy:
        name = "BEST_EFFORT"

    class QoS:
        reliability = Policy()
        durability = Policy()
        history = Policy()
        depth = 7
        avoid_ros_namespace_conventions = False

    class Endpoint:
        node_name = "camera"
        qos_profile = QoS()

    class Subscription:
        qos_profile = QoS()

    class Node:
        def get_publishers_info_by_topic(self, topic):
            assert topic == "/rgb"
            return [Endpoint()]

    report = sensor_qos_report(Node(), "/rgb", Subscription())
    assert report["requested"]["reliability"] == "BEST_EFFORT"
    assert report["requested"]["depth"] == 7
    assert report["offered"][0]["node_name"] == "camera"
    assert report["offered"][0]["qos_profile"]["history"] == "BEST_EFFORT"


def test_observer_cadence_is_inclusive_at_exact_boundary(tmp_path):
    from lp_perception.observer import LadderObserver

    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "ladders.json",
        detect_every_s=3.0,
    )
    observer.last_detection_t = 10.0

    assert not observer.due(12.999999)
    assert observer.due(13.0)


def test_nearest_stamp_pairing_recovers_frames_the_latest_only_rule_rejected():
    from lp_mapping.explore import gap_summary
    from lp_mapping.stamp_pairing import StampBuffer, pair_nearest

    rgb, depth = StampBuffer(8), StampBuffer(8)
    for k in range(6):  # depth ~24 Hz, rgb ~20 Hz; the callback queue delivers depth 0.4 s late
        depth.add(10.0 + k * 0.042, f"d{k}")
    rgb.add(10.09, "rgb")
    latest = depth.latest()
    assert abs(latest[0] - 10.09) > 0.1  # latest-only would pair across this skew
    _, paired_depth, gap, ok = pair_nearest(rgb, depth, 0.2)
    assert paired_depth[1] == "d2" and ok and gap < 0.025
    # a genuinely stale depth stream is still rejected (freshness preserved)
    rgb.add(11.0, "rgb2")
    *_, gap, ok = pair_nearest(rgb, depth, 0.2)
    assert not ok and gap > 0.2
    assert pair_nearest(StampBuffer(), depth, 0.2) is None
    assert gap_summary([0.01, 0.03, 0.02])["median"] == 0.02


def test_low_depth_return_marks_obstacle_above_ground():
    grid = OccupancyGrid2D((8, 8), 0.1, (-4, -4), min_z_m=0.025)
    grid.data.fill(FREE)
    grid.integrate_depth_obstacles(
        [[1.05, 0.05, 0.09], [1.05, 1.05, 0.01], [1.05, -1.05, 0.32],
         [8.05, 0.05, 0.09], [2.05, 0.05, np.nan]],
        sensor_origin=(0.0, 0.0, 0.7),
    )
    # A lidar ray over the foot updates lidar occupancy, not the independent depth hit.
    grid.integrate_scan([[2.05, 0.05, 0.2]], (0.0, 0.0, 0.0))

    assert not grid.clear_at((1.05, 0.05), 0.0)
    assert grid.clear_at((1.05, 1.05), 0.0)
    assert grid.clear_at((1.05, -1.05), 0.0)
    assert grid.clear_at((3.05, 0.05), 0.0)


def test_stale_depth_frame_cannot_add_an_obstacle():
    from lp_mapping.explore import integrate_stamped_depth
    from lp_mapping.pose_history import TransformHistory

    grid = OccupancyGrid2D((8, 8), 0.1, (-4, -4), min_z_m=0.025)
    grid.data.fill(FREE)
    history = TransformHistory(tolerance_s=0.1)
    optical = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.09], [0, 0, 0, 1.]])
    history.add(10.0, np.eye(4))
    history.add(12.0, np.eye(4))
    image = np.full((2, 2), 1.0, dtype=np.float32)
    intrinsics = np.diag([100.0, 100.0, 1.0])

    def integrate(stamp):
        return integrate_stamped_depth(
            grid, image, intrinsics, stamp_s=stamp, latest_pose_stamp_s=12.0,
            base_transform_history=history, depth_in_base=optical, max_age_s=1.0,
        )

    assert integrate(10.0) == 0  # Old transforms can still be in the history.
    assert integrate(11.5) == 0  # Recent stamp but no matching transform.
    assert grid.clear_at((1.0, 0.0), 0.0)
    assert integrate(12.0) > 0
    assert not grid.clear_at((1.0, 0.0), 0.0)
