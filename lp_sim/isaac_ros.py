"""Isaac Sim 5.1 side of --sensors and --ros. Every Isaac import is inside a function.

The numbers come from sim_sensors / ros_bridge (pure, unit-tested); this file only applies them.
"""

from __future__ import annotations

import logging

import numpy as np

from lp_sim import ros_bridge, sim_sensors

GRAPH = '/World/ROS2Graph'


def find_link(stage, under: str, name: str = 'base_link') -> str:
    """Path of the first prim called ``name`` below ``under`` (the imported URDF's base link)."""
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(under) and prim.GetName() == name:
            return path
    raise RuntimeError(f'No prim named {name} below {under}')


def _set_local_pose(prim, matrix: np.ndarray) -> None:
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    # Gf matrices are row-major with the translation in the last row: pass the transpose.
    xform.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(matrix, dtype=float).T.ravel().tolist()))


def _camera(stage, path: str, cam: dict, pose: np.ndarray):
    """Define a USD camera with the bag intrinsics and wrap it in isaacsim.sensors.camera.Camera."""
    from isaacsim.sensors.camera import Camera
    from pxr import UsdGeom

    i = cam['intrinsics']
    params = sim_sensors.isaac_camera_params(i['fx'], i['fy'], i['cx'], i['cy'],
                                             cam['width_px'], cam['height_px'])
    usd = UsdGeom.Camera.Define(stage, path)
    for name in ('focalLength', 'horizontalAperture', 'verticalAperture',
                 'horizontalApertureOffset', 'verticalApertureOffset'):
        usd.GetPrim().GetAttribute(name).Set(float(params[name]))
    usd.GetClippingRangeAttr().Set((0.05, 50.0))
    _set_local_pose(usd.GetPrim(), pose)
    sensor = Camera(prim_path=path, resolution=params['resolution'], frequency=cam['rate_hz'])
    sensor.initialize()
    return sensor, params


def create_sensors(stage, base_link: str, profile: dict, lidar_config: str) -> dict:
    """Colour and depth cameras plus the RTX lidar, children of the B2 base link.

    Returns prim paths and render products, which the ROS graph and --video reuse.
    """
    import omni.kit.commands
    import omni.replicator.core as rep
    from pxr import Gf

    poses = sim_sensors.sensor_poses(profile)
    out = {}
    for key in ('rgb', 'depth'):
        path = f'{base_link}/sim_{key}_camera'
        sensor, params = _camera(stage, path, profile[key], poses[f'{key}_usd'])
        out[key] = {'path': path, 'sensor': sensor, 'params': params,
                    'render_product': sensor.get_render_product_path()}
        if key == 'depth':
            sensor.add_distance_to_image_plane_to_frame()
        logging.info('sensor %s at %s: %s', key, path, params)
    lidar_pose = poses['lidar']
    _, lidar_prim = omni.kit.commands.execute(
        'IsaacSensorCreateRtxLidar', path='sim_lidar', parent=base_link, config=lidar_config,
        translation=Gf.Vec3d(*lidar_pose[:3, 3].tolist()),
        orientation=Gf.Quatd(*sim_sensors.quat_wxyz(lidar_pose[:3, :3])))
    lidar_path = str(lidar_prim.GetPath())
    product = rep.create.render_product(lidar_path, [1, 1], name='sim_lidar')
    out['lidar'] = {'path': lidar_path, 'render_product': product.path}
    logging.info('sensor lidar at %s (config %s)', lidar_path, lidar_config)
    return out


def enable_bridge() -> None:
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension('isaacsim.ros2.bridge')


def build_graph(articulation: str, base_link: str, profile: dict, sensors: dict | None,
                render_hz: float = 60.0) -> None:
    """OmniGraph ROS 2 publishers: clock, joint states, odom + TF odom->base_link, sensors."""
    import omni.graph.core as og

    topics = ros_bridge.topic_table(profile)
    keys = og.Controller.Keys
    nodes = [
        ('Tick', 'omni.graph.action.OnPlaybackTick'),
        ('Context', 'isaacsim.ros2.bridge.ROS2Context'),
        ('SimTime', 'isaacsim.core.nodes.IsaacReadSimulationTime'),
        ('Clock', 'isaacsim.ros2.bridge.ROS2PublishClock'),
        ('Joints', 'isaacsim.ros2.bridge.ROS2PublishJointState'),
        ('ComputeOdom', 'isaacsim.core.nodes.IsaacComputeOdometry'),
        ('Odom', 'isaacsim.ros2.bridge.ROS2PublishOdometry'),
        ('OdomTF', 'isaacsim.ros2.bridge.ROS2PublishRawTransformTree'),
    ]
    values = [
        ('Clock.inputs:topicName', topics['clock']['topic'].lstrip('/')),
        ('Joints.inputs:topicName', topics['joint_states']['topic'].lstrip('/')),
        ('Joints.inputs:targetPrim', articulation),
        ('ComputeOdom.inputs:chassisPrim', base_link),
        ('Odom.inputs:topicName', topics['odom']['topic'].lstrip('/')),
        ('Odom.inputs:odomFrameId', ros_bridge.ODOM_FRAME),
        ('Odom.inputs:chassisFrameId', ros_bridge.BASE_FRAME),
        ('OdomTF.inputs:topicName', 'tf'),
        ('OdomTF.inputs:parentFrameId', ros_bridge.ODOM_FRAME),
        ('OdomTF.inputs:childFrameId', ros_bridge.BASE_FRAME),
    ]
    links = [('Tick.outputs:tick', f'{n}.inputs:execIn')
             for n in ('Clock', 'Joints', 'ComputeOdom', 'Odom', 'OdomTF')]
    for n in ('Clock', 'Joints', 'Odom', 'OdomTF'):
        links += [('Context.outputs:context', f'{n}.inputs:context'),
                  ('SimTime.outputs:simulationTime', f'{n}.inputs:timeStamp')]
    links += [('ComputeOdom.outputs:position', 'Odom.inputs:position'),
              ('ComputeOdom.outputs:orientation', 'Odom.inputs:orientation'),
              ('ComputeOdom.outputs:linearVelocity', 'Odom.inputs:linearVelocity'),
              ('ComputeOdom.outputs:angularVelocity', 'Odom.inputs:angularVelocity'),
              ('ComputeOdom.outputs:position', 'OdomTF.inputs:translation'),
              ('ComputeOdom.outputs:orientation', 'OdomTF.inputs:rotation')]
    if sensors:
        for name, kind, key in (('Rgb', 'rgb', 'rgb'), ('Depth', 'depth', 'depth')):
            for node, typ, topic in ((name, kind, topics[key]),
                                     (f'{name}Info', None, topics[f'{key}_info'])):
                nodes.append((node, 'isaacsim.ros2.bridge.ROS2CameraInfoHelper' if typ is None
                              else 'isaacsim.ros2.bridge.ROS2CameraHelper'))
                values += [(f'{node}.inputs:renderProductPath', sensors[key]['render_product']),
                           (f'{node}.inputs:topicName', topic['topic'].lstrip('/')),
                           (f'{node}.inputs:frameId', topic['frame']),
                           (f'{node}.inputs:frameSkipCount',
                            max(0, round(render_hz / topic['rate_hz']) - 1))]
                if typ is not None:
                    values.append((f'{node}.inputs:type', typ))
                links += [('Tick.outputs:tick', f'{node}.inputs:execIn'),
                          ('Context.outputs:context', f'{node}.inputs:context')]
        nodes.append(('Lidar', 'isaacsim.ros2.bridge.ROS2RtxLidarHelper'))
        values += [('Lidar.inputs:renderProductPath', sensors['lidar']['render_product']),
                   ('Lidar.inputs:topicName', topics['lidar']['topic'].lstrip('/')),
                   ('Lidar.inputs:frameId', topics['lidar']['frame']),
                   ('Lidar.inputs:type', 'point_cloud'),
                   ('Lidar.inputs:fullScan', True)]
        links += [('Tick.outputs:tick', 'Lidar.inputs:execIn'),
                  ('Context.outputs:context', 'Lidar.inputs:context')]
    og.Controller.edit({'graph_path': GRAPH, 'evaluator_name': 'execution'},
                       {keys.CREATE_NODES: nodes, keys.SET_VALUES: values,
                        keys.CONNECT: links})
    logging.info('ROS 2 graph %s: %d nodes', GRAPH, len(nodes))


def init_rclpy(rclpy) -> None:
    """rclpy.init without rclpy's SIGINT/SIGTERM handlers.

    Its handlers shut the context down on `docker stop`, so the next spin raised RCLError before
    isaac_walk.py could leave its loop and write metrics.json; isaac_walk.py owns SIGTERM.
    """
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)


class RclpyIO:
    """rclpy (bundled with isaacsim.ros2.bridge) for the inputs, the IMU and optional static TF.

    The IMU comes from B2Sim's own estimate (gyro and specific force in the base frame, which is
    what the policy sees) so the bridge needs no physics IMU prim.
    """

    def __init__(self, profile: dict, follower: ros_bridge.CmdVelFollower, clock,
                 static_tf: bool = False) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Float32

        init_rclpy(rclpy)
        self.rclpy, self.clock = rclpy, clock
        self.node = rclpy.create_node('lp_isaac_walk')
        topics = ros_bridge.topic_table(profile)
        self.imu_frame = topics['imu']['frame']
        self.imu_pub = self.node.create_publisher(Imu, topics['imu']['topic'], 10)
        self.node.create_subscription(
            Twist, topics['cmd_vel']['topic'],
            lambda m: follower.twist(m.linear.x, m.linear.y, m.angular.z, clock()), 10)
        self.node.create_subscription(Float32, topics['body_pitch']['topic'],
                                      lambda m: follower.pitch(m.data, clock()), 10)
        if static_tf:
            from geometry_msgs.msg import TransformStamped
            from tf2_msgs.msg import TFMessage

            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            pub = self.node.create_publisher(TFMessage, '/tf_static', qos)
            msg = TFMessage()
            for row in sim_sensors.static_transforms(profile):
                t = TransformStamped()
                t.header.frame_id, t.child_frame_id = row['parent'], row['child']
                (t.transform.translation.x, t.transform.translation.y,
                 t.transform.translation.z) = row['xyz']
                (t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z,
                 t.transform.rotation.w) = row['quat_xyzw']
                msg.transforms.append(t)
            pub.publish(msg)
            self._static = pub  # keep alive

    def publish_imu(self, t_s: float, quat_wxyz, gyro, accel) -> None:
        from sensor_msgs.msg import Imu

        m = Imu()
        m.header.frame_id = self.imu_frame
        m.header.stamp.sec, m.header.stamp.nanosec = int(t_s), int((t_s % 1.0) * 1e9)
        w, x, y, z = (float(v) for v in quat_wxyz)
        m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = w, x, y, z
        (m.angular_velocity.x, m.angular_velocity.y,
         m.angular_velocity.z) = (float(v) for v in gyro)
        (m.linear_acceleration.x, m.linear_acceleration.y,
         m.linear_acceleration.z) = (float(v) for v in accel)
        self.imu_pub.publish(m)

    def spin(self) -> None:
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self) -> None:
        self.node.destroy_node()
        self.rclpy.try_shutdown()
