"""Pure maths for the simulated sensors: bag intrinsics -> USD camera, mounts -> transforms.

No Isaac Sim needed; lp_sim/isaac_ros.py applies these numbers to the stage. Conventions:

* body frame (base_link, *_link): x forward, y left, z up (REP-103);
* optical frame (*_optical_frame, what camera_info describes): z forward, x right, y down (REP-103);
* USD camera: looks down -z, +y up, +x right.
"""

from __future__ import annotations

import numpy as np

from lp_sim.sensor_profile import HORIZONTAL_APERTURE_MM

# Columns: the optical / USD-camera axes expressed in the link (body) frame.
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
R_LINK_USDCAM = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def isaac_camera_params(fx: float, fy: float, cx: float, cy: float, width: int, height: int,
                        horizontal_aperture_mm: float = HORIZONTAL_APERTURE_MM) -> dict:
    """Centred USD camera attributes with square pixels based on the bag's fx.

    Isaac Sim 5.1's ROS CameraInfoHelper publishes the image centre and ignores USD aperture
    offsets. Keep the rendered projection and published K matrix consistent instead: apply no
    principal-point offsets and use fx for both axes. ``fy``, ``cx`` and ``cy`` remain arguments so
    callers can pass the unchanged bag profile and the checker can report the documented offsets.
    """
    focal = fx * horizontal_aperture_mm / width
    vertical = height * horizontal_aperture_mm / width
    return {
        'resolution': (int(width), int(height)),
        'focalLength': focal,
        'horizontalAperture': horizontal_aperture_mm,
        'verticalAperture': vertical,
        'horizontalApertureOffset': 0.0,
        'verticalApertureOffset': 0.0,
    }


def intrinsics_from_camera_params(p: dict) -> dict:
    """Inverse of :func:`isaac_camera_params` (for tests and for checking a built stage)."""
    width, height = p['resolution']
    fx = p['focalLength'] * width / p['horizontalAperture']
    fy = p['focalLength'] * height / p['verticalAperture']
    cx = width / 2.0 - p['horizontalApertureOffset'] * width / p['horizontalAperture']
    cy = height / 2.0 + p['verticalApertureOffset'] * height / p['verticalAperture']
    return {'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy}


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation (radians, fixed axes x-y-z, R = Rz Ry Rx) as in URDF and tf2."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz, rotation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, np.asarray(xyz, dtype=float)
    return out


def mount_matrix(xyz_m, rpy_deg=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 pose of a sensor link in base_link from a profile mount (metres, degrees)."""
    return transform(xyz_m, rpy_matrix(*np.radians(np.asarray(rpy_deg, dtype=float))))


def quat_xyzw(rotation: np.ndarray) -> list[float]:
    """Unit quaternion (x, y, z, w) of a rotation matrix, w >= 0."""
    m = np.asarray(rotation, dtype=float)
    w = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = np.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0
    y = np.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0
    z = np.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0
    x, y, z = np.copysign(x, m[2, 1] - m[1, 2]), np.copysign(y, m[0, 2] - m[2, 0]), \
        np.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([x, y, z, w])
    return (q / np.linalg.norm(q)).tolist()


def quat_wxyz(rotation: np.ndarray) -> list[float]:
    x, y, z, w = quat_xyzw(rotation)
    return [w, x, y, z]


def sensor_poses(profile: dict) -> dict:
    """Pose in base_link of every simulated sensor prim and ROS frame, from the profile mounts.

    Keys: ``camera_link`` (body convention), ``rgb_usd`` / ``depth_usd`` (USD camera prims, which
    look down -z), ``rgb_optical`` / ``depth_optical`` (REP-103 optical frames), ``lidar``, ``imu``.
    Depth shares the colour mount: the bag's depth is not registered, but no extrinsic between the
    two imagers is known yet (flagged in the profile provenance).
    """
    m = profile['mounts']
    cam = mount_matrix(m['camera_xyz_m'], m.get('camera_rpy_deg', (0, 0, 0)))
    usd, optical = cam @ transform((0, 0, 0), R_LINK_USDCAM), cam @ transform((0, 0, 0),
                                                                             R_LINK_OPTICAL)
    return {
        'camera_link': cam,
        'rgb_usd': usd, 'depth_usd': usd.copy(),
        'rgb_optical': optical, 'depth_optical': optical.copy(),
        'lidar': mount_matrix(m['lidar_xyz_m']),
        'imu': mount_matrix(m['imu_xyz_m']),
    }


def static_transforms(profile: dict) -> list[dict]:
    """The static TF tree of the sensors as config/frames.yaml lays it out (parent, child, pose)."""
    poses = sensor_poses(profile)
    cam = poses['camera_link']
    to_cam = np.linalg.inv(cam)
    rows = [
        ('base_link', profile['imu']['frame'], poses['imu']),
        ('base_link', profile['lidar']['frame'], poses['lidar']),
        ('base_link', 'camera_link', cam),
        ('camera_link', profile['rgb']['frame'], to_cam @ poses['rgb_optical']),
        ('camera_link', profile['depth']['frame'], to_cam @ poses['depth_optical']),
    ]
    return [{'parent': p, 'child': c, 'xyz': t[:3, 3].tolist(), 'quat_xyzw': quat_xyzw(t[:3, :3])}
            for p, c, t in rows]
