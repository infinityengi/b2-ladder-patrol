import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_sim import isaac_walk, ros_bridge, sim_sensors  # noqa: E402
from lp_sim.sensor_profile import TOPICS, build_profile  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/sim.yaml").read_text())
MOVE_LIMITS = CFG["sport_mode"]["move_limits"]
EULER_LIMITS = CFG["sport_mode"]["euler_limits"]


# --- intrinsics -> Isaac camera -------------------------------------------------------------

@pytest.mark.parametrize("key", ["rgb", "depth"])
def test_sim_camera_is_centred_with_square_pixels_from_bag_fx(key):
    cam = build_profile()[key]
    i = cam["intrinsics"]
    p = sim_sensors.isaac_camera_params(i["fx"], i["fy"], i["cx"], i["cy"],
                                        cam["width_px"], cam["height_px"])
    assert p["resolution"] == (cam["width_px"], cam["height_px"])
    back = sim_sensors.intrinsics_from_camera_params(p)
    assert back["fx"] == pytest.approx(i["fx"], abs=1e-9)
    assert back["fy"] == pytest.approx(i["fx"], abs=1e-9)
    assert back["cx"] == pytest.approx(cam["width_px"] / 2.0, abs=1e-9)
    assert back["cy"] == pytest.approx(cam["height_px"] / 2.0, abs=1e-9)
    assert p["horizontalApertureOffset"] == 0.0
    assert p["verticalApertureOffset"] == 0.0
    assert p["focalLength"] == pytest.approx(cam["usd"]["focal_length_mm"])


def test_principal_point_offsets_are_not_applied_to_sim_cameras():
    p = sim_sensors.isaac_camera_params(600, 610, 650, 350, 1280, 720)
    assert p["horizontalApertureOffset"] == 0 and p["verticalApertureOffset"] == 0
    back = sim_sensors.intrinsics_from_camera_params(p)
    assert back["fx"] == pytest.approx(600.0)
    assert back["fy"] == pytest.approx(600.0)
    assert (back["cx"], back["cy"]) == (640.0, 360.0)


# --- mounts ---------------------------------------------------------------------------------

def test_level_camera_looks_forward():
    poses = sim_sensors.sensor_poses(build_profile())
    usd, optical = poses["rgb_usd"], poses["rgb_optical"]
    assert np.allclose(usd[:3, :3] @ [0, 0, -1], [1, 0, 0])  # USD camera looks down -z
    assert np.allclose(usd[:3, :3] @ [0, 1, 0], [0, 0, 1])   # with +y up
    assert np.allclose(optical[:3, :3] @ [0, 0, 1], [1, 0, 0])  # optical z forward
    assert np.allclose(optical[:3, :3] @ [0, 1, 0], [0, 0, -1])  # optical y down
    m = build_profile()["mounts"]
    assert np.allclose(usd[:3, 3], m["camera_xyz_m"]) and np.allclose(optical[:3, 3],
                                                                      m["camera_xyz_m"])
    assert np.allclose(poses["lidar"][:3, 3], m["lidar_xyz_m"])


def test_positive_pitch_tilts_the_camera_down():
    profile = build_profile()
    profile["mounts"]["camera_rpy_deg"] = [0.0, 12.7, 0.0]
    view = sim_sensors.sensor_poses(profile)["rgb_optical"][:3, :3] @ [0, 0, 1]
    assert view[2] == pytest.approx(-np.sin(np.radians(12.7)))


def test_rotations_are_proper_and_quaternions_match():
    for rpy in ([0, 0, 0], [0.1, -0.4, 2.0], [3.0, 0.2, -1.0]):
        r = sim_sensors.rpy_matrix(*rpy)
        assert np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)
        x, y, z, w = sim_sensors.quat_xyzw(r)
        assert sim_sensors.quat_wxyz(r) == [w, x, y, z]
        from lp_sim.b2 import quat_matrix
        assert np.allclose(quat_matrix(np.array([w, x, y, z])), r)


def test_static_transforms_follow_frames_yaml():
    frames = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/frames.yaml")
                            .read_text())
    want = {(p["parent"], p["child"]) for p in frames["publishers"]}
    rows = sim_sensors.static_transforms(build_profile())
    assert {(r["parent"], r["child"]) for r in rows} == want
    optical = next(r for r in rows if r["child"] == "camera_color_optical_frame")
    assert np.allclose(optical["xyz"], 0) and np.allclose(optical["quat_xyzw"],
                                                          [-0.5, 0.5, -0.5, 0.5])


# --- topic table ----------------------------------------------------------------------------

def test_topic_table_matches_the_profile():
    profile = build_profile()
    t = ros_bridge.topic_table(profile)
    assert t["rgb"]["topic"] == TOPICS["rgb"] == profile["rgb"]["topic"]
    assert t["rgb_info"]["topic"] == profile["rgb"]["info_topic"]
    assert t["depth"]["topic"] == profile["depth"]["topic"]
    assert t["depth_info"]["topic"] == profile["depth"]["info_topic"]
    assert t["lidar"]["topic"] == profile["lidar"]["topic"] == "/scan_cloud"
    assert t["imu"]["topic"] == profile["imu"]["topic"]
    for key in ("rgb", "depth", "lidar", "imu"):
        assert t[key]["frame"] == profile[key]["frame"]
        assert t[key]["rate_hz"] == profile[key]["rate_hz"]
    assert t["rgb_info"]["frame"] == profile["rgb"]["frame"]
    assert {k for k, v in t.items() if v["direction"] == "sub"} == {"cmd_vel", "body_pitch"}
    assert t["cmd_vel"]["type"] == "geometry_msgs/msg/Twist"
    assert {t[k]["topic"] for k in ("clock", "joint_states", "odom", "tf")} == {
        "/clock", "/joint_states", "/odom", "/tf"}
    topics = [v["topic"] for v in t.values()]
    assert len(topics) == len(set(topics))


# --- cmd_vel -> Move ------------------------------------------------------------------------

def test_twist_is_clamped_to_the_b2_limits():
    assert ros_bridge.twist_to_move(5, -5, 9, MOVE_LIMITS) == {
        "x": MOVE_LIMITS[0], "y": -MOVE_LIMITS[1], "z": MOVE_LIMITS[2]}
    assert ros_bridge.twist_to_move(0.2, 0.1, -0.3, MOVE_LIMITS) == {"x": 0.2, "y": 0.1, "z": -0.3}
    assert ros_bridge.twist_to_move(float("nan"), float("inf"), 0, MOVE_LIMITS) == {
        "x": 0.0, "y": 0.0, "z": 0.0}
    assert ros_bridge.clamp_pitch(1.5, EULER_LIMITS) == EULER_LIMITS[1]
    assert ros_bridge.clamp_pitch(-0.2, EULER_LIMITS) == -0.2


def test_follower_resends_move_at_10_hz_and_stops_when_stale():
    f = ros_bridge.CmdVelFollower(MOVE_LIMITS, EULER_LIMITS)
    assert f.due(0.0) == []  # nothing until a Twist arrives
    f.twist(0.4, 0.0, 0.0, 1.0)
    sent = []
    for k in range(36):  # 1.0 .. 1.7 s at 50 Hz
        t = 1.0 + k / 50
        sent += [(round(t, 3), r) for r in f.due(t)]
    moves = [s for s in sent if s[1][1]["x"] != 0.0]
    assert len(moves) == 6  # 1.0 .. 1.5 s every 0.1 s
    assert sent[-1][1] == ("move", {"x": 0.0, "y": 0.0, "z": 0.0})
    assert f.due(t) == []  # the stop goes out once


def test_follower_zero_twist_stops_and_pitch_goes_once():
    f = ros_bridge.CmdVelFollower(MOVE_LIMITS, EULER_LIMITS)
    f.twist(0.3, 0, 0.5, 0.0)
    assert f.due(0.0) == [("move", {"x": 0.3, "y": 0.0, "z": 0.5})]
    f.twist(0, 0, 0, 0.05)
    f.pitch(0.35, 0.05)
    assert f.due(0.06) == [("pitch", {"y": 0.35}), ("move", {"x": 0.0, "y": 0.0, "z": 0.0})]
    assert f.due(0.2) == []


# --- flags ----------------------------------------------------------------------------------

def test_new_flags_default_off():
    a = isaac_walk.parse([])
    assert (a.sensors, a.ros, a.teleop, a.static_tf, a.video) == (False,) * 5
    assert a.run_s == isaac_walk.END_S
    assert a.lidar_config is None  # avoid Isaac 5.1's remote USD lookup in offline GPU jobs
    a = isaac_walk.parse(["--sensors", "--ros", "--teleop"])
    assert a.sensors and a.ros and a.teleop


def test_ros_check_keeps_sim_alive_until_sidecar_stops_it():
    assert isaac_walk.simulation_end_s(27.0, ros_check=True) == float("inf")
    assert isaac_walk.simulation_end_s(27.0, ros_check=False) == 27.0


def test_teleop_needs_ros():
    with pytest.raises(SystemExit):
        isaac_walk.parse(["--teleop"])


def test_teleop_timeline_only_stands_and_deadline_leaves_margin():
    assert [n for _, n, _ in isaac_walk.TELEOP_TIMELINE] == ["stand_up", "balance"]
    assert isaac_walk.wall_deadline(100.0, 600.0) == 100.0 + 600.0 - isaac_walk.TIMEOUT_MARGIN_S
    assert isaac_walk.wall_deadline(100.0, None) == float("inf")
