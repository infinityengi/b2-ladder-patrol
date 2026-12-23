"""ROS 2 side of the Isaac walk: the topic table and /cmd_vel -> sport-mode requests. Pure Python.

Interface (all names relative to the ROS namespace, ROS_DOMAIN_ID from the environment):

* published: /clock, /joint_states, /odom (+ /tf odom -> base_link), the bag's IMU, colour, depth,
  camera_info and lidar topics (lp_sim/sensor_profile.TOPICS);
* subscribed: /cmd_vel (geometry_msgs/Twist: linear.x, linear.y m/s, angular.z rad/s -> sport
  Move x, y, z) and /b2/body_pitch (std_msgs/Float32, rad, positive = nose down as in the sport
  Euler request; accepted only while the B2 balances, as on the real robot).

A Twist older than CMD_STALE_S stops the robot (one zero Move), like a teleop that went quiet.
"""

from __future__ import annotations

import math

from lp_sim.isaac_walk import MOVE_RESEND_S

CMD_VEL_TOPIC = '/cmd_vel'
BODY_PITCH_TOPIC = '/b2/body_pitch'
CMD_STALE_S = 0.5
ODOM_FRAME, BASE_FRAME = 'odom', 'base_link'


def topic_table(profile: dict) -> dict:
    """Name -> {topic, type, frame, direction} for everything the sim bridge speaks."""
    rgb, depth, lidar, imu = profile['rgb'], profile['depth'], profile['lidar'], profile['imu']
    pub, sub = 'pub', 'sub'
    return {
        'clock': {'topic': '/clock', 'type': 'rosgraph_msgs/msg/Clock', 'frame': None,
                  'direction': pub},
        'joint_states': {'topic': '/joint_states', 'type': 'sensor_msgs/msg/JointState',
                         'frame': None, 'direction': pub},
        'odom': {'topic': '/odom', 'type': 'nav_msgs/msg/Odometry', 'frame': ODOM_FRAME,
                 'child_frame': BASE_FRAME, 'direction': pub},
        'tf': {'topic': '/tf', 'type': 'tf2_msgs/msg/TFMessage', 'frame': ODOM_FRAME,
               'child_frame': BASE_FRAME, 'direction': pub},
        'imu': {'topic': imu['topic'], 'type': 'sensor_msgs/msg/Imu', 'frame': imu['frame'],
                'rate_hz': imu['rate_hz'], 'direction': pub},
        'rgb': {'topic': rgb['topic'], 'type': 'sensor_msgs/msg/Image', 'frame': rgb['frame'],
                'rate_hz': rgb['rate_hz'], 'direction': pub},
        'rgb_info': {'topic': rgb['info_topic'], 'type': 'sensor_msgs/msg/CameraInfo',
                     'frame': rgb['frame'], 'rate_hz': rgb['rate_hz'], 'direction': pub},
        'depth': {'topic': depth['topic'], 'type': 'sensor_msgs/msg/Image',
                  'frame': depth['frame'], 'rate_hz': depth['rate_hz'], 'direction': pub},
        'depth_info': {'topic': depth['info_topic'], 'type': 'sensor_msgs/msg/CameraInfo',
                       'frame': depth['frame'], 'rate_hz': depth['rate_hz'], 'direction': pub},
        'lidar': {'topic': lidar['topic'], 'type': 'sensor_msgs/msg/PointCloud2',
                  'frame': lidar['frame'], 'rate_hz': lidar['rate_hz'], 'direction': pub},
        'cmd_vel': {'topic': CMD_VEL_TOPIC, 'type': 'geometry_msgs/msg/Twist', 'frame': None,
                    'direction': sub},
        'body_pitch': {'topic': BODY_PITCH_TOPIC, 'type': 'std_msgs/msg/Float32', 'frame': None,
                       'direction': sub},
    }


def _finite(v) -> float:
    v = float(v)
    return v if math.isfinite(v) else 0.0


def twist_to_move(vx: float, vy: float, wz: float, move_limits) -> dict:
    """Twist -> sport Move arguments, clamped to the B2's move limits; NaN/inf count as 0."""
    lx, ly, lz = (abs(float(v)) for v in move_limits)
    return {'x': min(max(_finite(vx), -lx), lx), 'y': min(max(_finite(vy), -ly), ly),
            'z': min(max(_finite(wz), -lz), lz)}


def clamp_pitch(y: float, euler_limits) -> float:
    lim = abs(float(euler_limits[1]))
    return min(max(_finite(y), -lim), lim)


class CmdVelFollower:
    """Turn the latest /cmd_vel and /b2/body_pitch into sport-mode requests at sim time ``t_s``.

    Same request names as isaac_walk.TIMELINE ('move', 'pitch'); Move is resent every
    MOVE_RESEND_S while a fresh non-zero Twist stands, one zero Move ends it.
    """

    def __init__(self, move_limits, euler_limits, stale_s: float = CMD_STALE_S) -> None:
        self.move_limits, self.euler_limits, self.stale_s = move_limits, euler_limits, stale_s
        self.cmd = None
        self.cmd_t = -math.inf
        self.sent_t = -math.inf
        self.moving = False
        self.pitch_goal = None

    def twist(self, vx: float, vy: float, wz: float, t_s: float) -> None:
        self.cmd, self.cmd_t = twist_to_move(vx, vy, wz, self.move_limits), t_s
        self.sent_t = -math.inf  # a new command goes out on the next step

    def pitch(self, y: float, t_s: float) -> None:  # noqa: ARG002 - same signature as twist
        self.pitch_goal = clamp_pitch(y, self.euler_limits)

    def due(self, t_s: float) -> list[tuple[str, dict]]:
        out = []
        if self.pitch_goal is not None:
            out.append(('pitch', {'y': self.pitch_goal}))
            self.pitch_goal = None
        fresh = self.cmd is not None and t_s - self.cmd_t <= self.stale_s
        active = fresh and any(v != 0.0 for v in self.cmd.values())
        if active and t_s - self.sent_t >= MOVE_RESEND_S - 1e-9:
            out.append(('move', dict(self.cmd)))
            self.sent_t, self.moving = t_s, True
        elif not active and self.moving:
            out.append(('move', {'x': 0.0, 'y': 0.0, 'z': 0.0}))
            self.moving = False
        return out
