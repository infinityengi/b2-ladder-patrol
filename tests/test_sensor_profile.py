import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_core.sensor_spec import load_sensor_spec  # noqa: E402
from lp_sim.sensor_profile import TOPICS, build_profile, usd_camera  # noqa: E402


def test_profile_matches_the_bag_spec():
    spec, p = load_sensor_spec(), build_profile()
    assert (p["rgb"]["width_px"], p["rgb"]["height_px"]) == (1280, 720)
    assert (p["depth"]["width_px"], p["depth"]["height_px"]) == (848, 480)
    assert p["rgb"]["intrinsics"]["fx"] == spec["rgb"]["fx"]["value"]
    assert p["depth"]["intrinsics"]["cy"] == spec["depth"]["cy"]["value"]
    assert p["rgb"]["intrinsics"]["d"][0] == spec["rgb"]["d0"]["value"]
    assert p["lidar"]["rate_hz"] == 10 and p["imu"]["rate_hz"] == 100
    assert p["depth"]["registered_to_rgb"] is False


def test_topics_are_the_bags():
    assert TOPICS["lidar"] == "/scan_cloud"
    assert TOPICS["rgb_info"] == "/camera_depth/head/color/camera_info"
    assert TOPICS["depth"] == "/camera_depth/head/depth/image_rect_raw"


def test_usd_camera_is_centred_square_pixel_and_bag_fx_based():
    c = usd_camera(645.5665, 644.8285, 643.4974, 361.9570, 1280, 720)
    fx = c["focal_length_mm"] / c["horizontal_aperture_mm"] * 1280
    fy = c["focal_length_mm"] / c["vertical_aperture_mm"] * 720
    assert abs(fx - 645.5665) < 1e-6 and abs(fy - 645.5665) < 1e-6
    dx, dy = c["principal_point_offset_px"]
    assert dx == 0.0 and dy == 0.0


def test_mount_provenance_is_carried():
    m = build_profile()["mounts"]
    assert m["camera_xyz_m"][0] == 0.39079 and m["provenance"]["camera_forward"] == "cad"
    assert m["provenance"]["camera_up"] == "unverified"
    assert m["lidar_xyz_m"][2] == 0.1785
