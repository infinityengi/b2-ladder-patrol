import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_core.tf_authority import (  # noqa: E402
    check_tf_authority,
    load_frames,
    parse_launch_static_tfs,
)


def test_shipped_frames_pass():
    frames = load_frames()
    assert check_tf_authority(frames["publishers"]) == []
    children = {p["child"] for p in frames["publishers"]}
    assert {"imu_link", "lidar_link", "camera_link",
            "camera_color_optical_frame", "camera_depth_optical_frame"} <= children


def test_two_nodes_same_transform_fail():
    pubs = [
        {"node": "robot_state_publisher", "parent": "base_link", "child": "lidar_link"},
        {"node": "sim_bridge", "parent": "base_link", "child": "lidar_link"},
    ]
    errs = check_tf_authority(pubs)
    assert errs and "lidar_link" in errs[0]


def test_same_node_twice_fails():
    pub = {"node": "a", "parent": "base_link", "child": "x"}
    assert check_tf_authority([pub, dict(pub)]) != []


def test_child_with_two_parents_fails():
    pubs = [
        {"node": "a", "parent": "base_link", "child": "x"},
        {"node": "a", "parent": "odom", "child": "x"},
    ]
    assert any("two parents" in e for e in check_tf_authority(pubs))


def test_parse_launch_style_arguments():
    text = """
    Node(package='tf2_ros', executable='static_transform_publisher', name='sim_bridge',
         arguments=['--x','0','--frame-id','base_link','--child-frame-id','lidar_link'])
    Node(package='tf2_ros', executable='static_transform_publisher', name='rsp',
         arguments=['0','0','0','0','0','0','base_link','imu_link'])
    """
    pubs = parse_launch_static_tfs(text)
    assert {"node": "sim_bridge", "parent": "base_link", "child": "lidar_link"} in pubs
    assert {"node": "rsp", "parent": "base_link", "child": "imu_link"} in pubs
