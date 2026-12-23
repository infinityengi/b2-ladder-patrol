"""The simulated sensor set, generated from config/sensor_spec.yaml (the real bag), not typed twice.

Every number here is the bag's: image sizes, intrinsics, rates, mounts. The spec keeps each value's
provenance; build_profile carries the mount provenance along so a video or a report can say which
mount numbers are CAD, estimated or assumed. Pure Python: no Isaac Sim needed.
"""

from __future__ import annotations

from lp_core.sensor_spec import load_sensor_spec

# The bag's topic names (realsense2_camera namespace /camera_depth/head, rslidar_sdk, imu driver).
TOPICS = {
    'rgb': '/camera_depth/head/color/image_raw',
    'rgb_info': '/camera_depth/head/color/camera_info',
    'depth': '/camera_depth/head/depth/image_rect_raw',
    'depth_info': '/camera_depth/head/depth/camera_info',
    'lidar': '/scan_cloud',
    'imu': '/imu/data',
}

# A USD camera's horizontal aperture in mm; the focal length is derived so fx matches the bag.
HORIZONTAL_APERTURE_MM = 20.955


def _v(entry):
    return entry['value'] if isinstance(entry, dict) and 'value' in entry else entry


def usd_camera(fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> dict:
    """Return centred, square-pixel USD attributes based on the bag's fx.

    The original bag intrinsics remain in ``intrinsics``. The simulated camera intentionally uses
    a centred projection because Isaac Sim 5.1's ROS CameraInfoHelper ignores aperture offsets.
    """
    focal_mm = fx * HORIZONTAL_APERTURE_MM / width
    return {
        'focal_length_mm': focal_mm,
        'horizontal_aperture_mm': HORIZONTAL_APERTURE_MM,
        'vertical_aperture_mm': height * HORIZONTAL_APERTURE_MM / width,
        'principal_point_offset_px': (0.0, 0.0),
    }


def _camera(spec_cam: dict, topic: str, info_topic: str) -> dict:
    width, height = int(_v(spec_cam['width'])), int(_v(spec_cam['height']))
    fx, fy = float(_v(spec_cam['fx'])), float(_v(spec_cam['fy']))
    cx, cy = float(_v(spec_cam['cx'])), float(_v(spec_cam['cy']))
    return {
        'frame': spec_cam['frame'],
        'topic': topic,
        'info_topic': info_topic,
        'width_px': width,
        'height_px': height,
        'rate_hz': round(float(_v(spec_cam['rate_hz']))),
        'intrinsics': {'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
                       'model': spec_cam['distortion_model'],
                       'd': [float(_v(spec_cam[f'd{i}'])) for i in range(5)]},
        'usd': usd_camera(fx, fy, cx, cy, width, height),
    }


def build_profile(spec: dict | None = None) -> dict:
    """Return the simulated sensor profile for the spec (default: config/sensor_spec.yaml)."""
    spec = spec or load_sensor_spec()
    mounts = spec['mounts']
    lidar_z = mounts['base_link_to_lidar']['z_m']
    forward = mounts['base_link_to_camera']['forward_m']
    up = mounts['base_link_to_camera']['real_yaml_up_m']
    return {
        'rgb': _camera(spec['rgb'], TOPICS['rgb'], TOPICS['rgb_info']),
        'depth': {
            **_camera(spec['depth'], TOPICS['depth'], TOPICS['depth_info']),
            'registered_to_rgb': bool(spec['depth']['registered_to_rgb']),
            'unit': '16UC1 millimetres',
        },
        'lidar': {
            'frame': spec['lidar_3d']['frame'],
            'topic': TOPICS['lidar'],
            'rate_hz': round(float(_v(spec['lidar_3d']['rate_hz']))),
            'point_step': int(_v(spec['lidar_3d']['point_step'])),
            'fields': [dict(f) for f in spec['lidar_3d']['point_fields']],
        },
        'imu': {
            'frame': spec['imu']['frame'],
            'topic': TOPICS['imu'],
            'rate_hz': round(float(_v(spec['imu']['rate_hz']))),
        },
        # Level camera (the data prefer one roughly level with the lidar); the camera height above
        # base_link is real.yaml's assumption and stays flagged.
        'mounts': {
            'camera_xyz_m': [float(_v(forward)), 0.0, float(_v(up))],
            'camera_rpy_deg': [0.0, 0.0, 0.0],
            'lidar_xyz_m': [0.0, 0.0, float(_v(lidar_z))],
            'imu_xyz_m': [0.0, 0.0, 0.0],
            'provenance': {
                'camera_forward': forward['provenance'],
                'camera_up': up['provenance'],
                'camera_pitch': 'estimated: level (data reject -12.7 deg)',
                'lidar_z': lidar_z['provenance'],
                'imu': 'unverified placeholder',
            },
        },
    }
