"""Walks the B2 in Isaac Sim 5.1 on a flat floor: stand, body pitch up and down, walk, turn.

Integration reference for Isaac Sim with external assets and the project on PYTHONPATH:

    /isaac-sim/python.sh lp_sim/isaac_walk.py --out b2/runs/lp_sim/m1 [--video]

Writes ``metrics.json`` (pose, height and tilt per second, fall flag, walked distance) and, with
``--video``, a chase-camera PNG sequence in ``frames/`` for ffmpeg.

Optional (all default off, so the plain walk is unchanged):

* ``--sensors``: colour + depth cameras and the RTX lidar from lp_sim/sensor_profile (bag
  intrinsics and mounts), children of the B2 base link;
* ``--ros``: isaacsim.ros2.bridge publishes /clock, /joint_states, /odom, /tf (odom->base_link),
  the IMU and, with --sensors, the bag's camera and lidar topics; /cmd_vel and /b2/body_pitch
  drive the sport mode (see lp_sim/ros_bridge.py);
* ``--teleop`` (needs --ros): stand up, then follow /cmd_vel only, until LP_TIMEOUT_S nears.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(os.environ.get('LP_ROOT', Path(__file__).resolve().parents[1]))
# (start time s, what): sport API requests as Unitree's client sends them.
TIMELINE = [
    (0.0, 'stand_up', {}),
    (2.0, 'balance', {}),
    (3.0, 'pitch', {'y': 0.35}),
    (6.0, 'pitch', {'y': -0.35}),
    (9.0, 'pitch', {'y': 0.0}),
    (10.5, 'move', {'x': 0.4, 'y': 0.0, 'z': 0.0}),
    (18.5, 'move', {'x': 0.3, 'y': 0.0, 'z': 0.5}),
    (24.0, 'move', {'x': 0.0, 'y': 0.0, 'z': 0.0}),
]
END_S = 27.0
#: A teleop client streams Move; the sport mode stops after its move_timeout_s without one.
MOVE_RESEND_S = 0.1
CHASE_MAX_FPS = 12


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(ROOT / 'b2/runs/lp_sim/m1'))
    p.add_argument('--config', default=str(ROOT / 'config/sim.yaml'))
    p.add_argument('--video', action='store_true')
    p.add_argument('--metrics-file', default='metrics.json',
                   help='metrics filename within --out')
    p.add_argument('--frames-dir', default='frames',
                   help='frame directory within --out (chase PNGs)')
    p.add_argument('--run-s', type=float, default=END_S)
    p.add_argument('--sensors', action='store_true', help='cameras + lidar from the bag profile')
    p.add_argument('--ros', action='store_true', help='ROS 2 Jazzy bridge (topics, /cmd_vel)')
    p.add_argument('--teleop', action='store_true',
                   help='with --ros: no scripted demo, follow /cmd_vel until LP_TIMEOUT_S')
    p.add_argument('--static-tf', action='store_true',
                   help='with --ros: also publish /tf_static of the sensors (only when no '
                        'robot_state_publisher runs; frames.yaml names it the authority)')
    p.add_argument('--lidar-config', default=None,
                   help='optional Isaac RTX lidar USD name; omit for the local generic model')
    p.add_argument('--world', default=None, help='procedural lp_sim world name, e.g. room-4')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--world-usd', default=None, help='generated world USDA to reference')
    args = p.parse_args(argv)
    if (args.teleop or args.static_tf) and not args.ros:
        p.error('--teleop and --static-tf need --ros')
    return args


#: Teleop: stand, balance, then only /cmd_vel and /b2/body_pitch act.
TELEOP_TIMELINE = TIMELINE[:2]
#: Wall seconds kept free before LP_TIMEOUT_S to write metrics.json and close Kit.
TIMEOUT_MARGIN_S = 90.0


def wall_deadline(start_s: float, timeout_s: float | None, margin_s: float = TIMEOUT_MARGIN_S):
    """Wall-clock time at which a teleop run stops by itself, before the job timeout kills it."""
    return start_s + max(0.0, float(timeout_s) - margin_s) if timeout_s else float('inf')


def motion_timeline(teleop: bool, ros_check: bool):
    """External commands need the spawn heading, not the demo's scripted turn."""
    return TELEOP_TIMELINE if teleop or ros_check else TIMELINE


def simulation_end_s(run_s: float, ros_check: bool) -> float:
    """A ROS-check sidecar owns the stop after checking the bridge."""
    return float('inf') if ros_check else float(run_s)


def install_stop_handler(stop: threading.Event | None = None) -> threading.Event:
    """SIGTERM (e.g. ``docker stop`` after the ROS check) ends the loop cleanly.

    The main loop checks the returned event, so metrics.json is still written and Kit closed.
    """
    stop = stop or threading.Event()

    def on_term(signum, _frame):
        logging.warning('signal %s: stopping the run, metrics.json follows', signum)
        stop.set()

    signal.signal(signal.SIGTERM, on_term)
    return stop


def resolve(cfg: dict) -> None:
    """Make the config's relative paths absolute against the repo root.

    Set LP_B2_DIR to use an external mount for the b2/ data tree.
    """
    b2_dir = os.environ.get('LP_B2_DIR')
    for section, key in (('robot', 'urdf'), ('robot', 'usd_cache'), ('policy', 'model')):
        text = cfg[section][key]
        if b2_dir and text.startswith('b2/'):
            text = f'{b2_dir}/{text[3:]}'
        value = Path(text)
        cfg[section][key] = str(value if value.is_absolute() else ROOT / value)


def due(t_s: float, state: dict, timeline=TIMELINE) -> list[tuple[str, dict]]:
    """Return the requests due at ``t_s``: timeline entries reached, and the active Move resent."""
    out = []
    while state['next'] < len(timeline) and t_s >= timeline[state['next']][0]:
        _, name, params = timeline[state['next']]
        out.append((name, params))
        state['next'] += 1
        if name == 'move':
            state['move'] = params if any(params.values()) else None
            state['sent'] = t_s
    if not out and state.get('move') is not None and t_s - state['sent'] >= MOVE_RESEND_S - 1e-9:
        out.append(('move', state['move']))
        state['sent'] = t_s
    return out


def save_chase_frame(directory: Path, stamps, index: int, stamp: float, pixels) -> int:
    from PIL import Image

    rgba = np.asarray(pixels)
    if not rgba.size:  # The annotator can be empty during render-product warmup.
        return index
    Image.fromarray(rgba[..., :3]).save(directory / f'rgb_{index:04d}.png', compress_level=1)
    stamps.write(json.dumps({'t_s': stamp}) + '\n')
    return index + 1


def main() -> None:
    wall_start = time.time()
    args = parse()
    ros_check = args.ros and os.environ.get('LP_ROS_CHECK') == '1'
    timeline = motion_timeline(args.teleop, ros_check)
    run_s = simulation_end_s(float('inf') if args.teleop else args.run_s, ros_check)
    deadline = wall_deadline(wall_start, float(os.environ.get('LP_TIMEOUT_S', '0')) or None) \
        if args.teleop else float('inf')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    resolve(cfg)
    logging.basicConfig(level=logging.INFO)
    stop = install_stop_handler()

    from isaacsim import SimulationApp

    app = SimulationApp({'headless': True, 'renderer': 'RayTracedLighting'})
    install_stop_handler(stop)  # again: Kit may have replaced the SIGTERM handler
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import add_reference_to_stage

    if args.ros:
        from lp_sim import isaac_ros

        isaac_ros.enable_bridge()  # before the stage is built, so the OmniGraph node types exist
    from pxr import Gf, UsdGeom, UsdLux

    from lp_locomotion import sport_mode as sm
    from lp_sim.b2 import B2Sim, find_articulation_root
    from lp_sim.robot import import_robot, use_force_drives

    urdf = Path(cfg['robot']['urdf'])
    usd, _ = import_robot(urdf, Path(cfg['robot']['usd_cache']),
                          {'b2_description': str(urdf.parents[1])})
    hz, render_hz = float(cfg['app']['physics_hz']), float(cfg['app']['render_hz'])
    world = World(physics_dt=1.0 / hz, rendering_dt=1.0 / render_hz, stage_units_in_meters=1.0)
    # Local plane: the default one loads from the remote asset server, and the job has no network.
    gt_world = collision_monitor = None
    if args.world:
        if not args.world_usd:
            raise ValueError('--world needs --world-usd')
        from lp_mapping.collision import CollisionMonitor
        from lp_sim.worlds import build_world

        gt_world = build_world(args.world, args.seed)
        collision_monitor = CollisionMonitor(gt_world, robot_radius_m=0.5)
    else:
        world.scene.add_ground_plane(size=50.0, static_friction=1.0, dynamic_friction=1.0,
                                     restitution=0.0, color=np.array([0.45, 0.45, 0.45]))
    stage = omni.usd.get_context().get_stage()
    if args.world_usd:
        add_reference_to_stage(str(Path(args.world_usd)), '/World/Environment')
    light = UsdLux.DistantLight.Define(stage, '/World/Sun')
    light.CreateIntensityAttr(3000.0)
    add_reference_to_stage(usd, '/World/B2')
    drives = use_force_drives(stage, '/World/B2')
    if len(drives) != 12:
        raise RuntimeError(f'Expected 12 leg drives below /World/B2, found {drives}')
    world.reset()
    b2 = B2Sim(cfg, find_articulation_root(stage, '/World/B2'))
    b2.ensure()
    if gt_world is not None:
        spawn = gt_world.spawn
        b2.put_standing((spawn['x'], spawn['y']), spawn['yaw'])

    profile = sensors = rosio = follower = None
    if args.sensors or args.ros:
        from lp_sim import isaac_ros
        from lp_sim.sensor_profile import build_profile

        profile = build_profile()
        base_link = isaac_ros.find_link(stage, '/World/B2')
    if args.sensors:
        sensors = isaac_ros.create_sensors(stage, base_link, profile, args.lidar_config)
    if args.ros:
        from lp_sim.ros_bridge import CmdVelFollower

        isaac_ros.build_graph(find_articulation_root(stage, '/World/B2'), base_link, profile,
                              sensors, render_hz)
        follower = CmdVelFollower(cfg['sport_mode']['move_limits'],
                                  cfg['sport_mode']['euler_limits'])
        rosio = isaac_ros.RclpyIO(profile, follower, lambda: state['t'], args.static_tf)

    requests = {
        'stand_up': lambda **p: b2.request(sm.STAND_UP),
        'balance': lambda **p: b2.request(sm.BALANCE_STAND),
        'pitch': lambda y=0.0, **p: b2.request(sm.EULER, x=0.0, y=y, z=0.0),
        'move': lambda **p: b2.request(sm.MOVE, **p),
    }
    state = {'t': 0.0, 'next': 0}

    def on_step(step_size: float) -> None:
        state['t'] += step_size
        before = state['next']
        todo = due(state['t'], state, timeline)
        if follower is not None:
            todo += follower.due(state['t'])  # a live /cmd_vel overrides the script while fresh
        for name, params in todo:
            code = requests[name](**params)
            if code != 0 or state['next'] != before:  # resends are routine; log only failures
                logging.info('t=%.2f %s %s -> code %s', state['t'], name, params, code)
        b2.step(state['t'])
        if collision_monitor is not None:
            collision_monitor.observe(b2.position[:2])
        state['steps'] = state.get('steps', 0) + 1
        if rosio is not None and state['steps'] % imu_every == 0:
            rosio.publish_imu(state['t'], b2.quat, b2.gyro, b2.accel)

    imu_every = max(1, round(hz / profile['imu']['rate_hz'])) if profile else 1
    world.add_physics_callback('b2', on_step)

    camera = None
    capture_times = None
    if args.video:
        import omni.replicator.core as rep

        cam_path = '/World/ChaseCam'
        UsdGeom.Camera.Define(stage, cam_path)
        camera = UsdGeom.Camera(stage.GetPrimAtPath(cam_path))
        camera.GetFocalLengthAttr().Set(18.0)
        product = rep.create.render_product(cam_path, (1280, 720))
        # Read the normal playback render. Global Replicator stepping also gates the RTX lidar.
        chase = rep.AnnotatorRegistry.get_annotator('rgb')
        chase.attach([product])
        capture_index = 0
        (out / args.frames_dir).mkdir(parents=True, exist_ok=True)
        capture_times = (out / args.frames_dir / 'timestamps.jsonl').open('w', buffering=1)
    capture_every = max(1, int(np.ceil(render_hz / CHASE_MAX_FPS)))

    def place_camera() -> None:
        eye = b2.position + np.array([-2.2, -2.6, 1.3])
        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*(b2.position + [0, 0, 0.3])),
                                       Gf.Vec3d(0, 0, 1)).GetInverse()
        xform = UsdGeom.Xformable(camera)
        xform.ClearXformOpOrder()
        xform.AddTransformOp().Set(look)

    world.play()
    samples, wall0, frames = [], time.time(), 0
    loop_error = None
    try:
        while state['t'] < run_s and time.time() < deadline and app.is_running() and not stop.is_set():
            frames += 1
            capture = camera is not None and frames % capture_every == 0
            if capture:
                place_camera()
            world.step(render=True)
            if capture:
                capture_index = save_chase_frame(out / args.frames_dir, capture_times, capture_index,
                                                 world.current_time, chase.get_data())
            if rosio is not None:
                rosio.spin()
            if frames % int(render_hz) == 0:
                samples.append({'t_s': round(state['t'], 2), 'position': b2.position.round(3).tolist(),
                                'height_m': round(float(b2.position[2]), 3),
                                'tilt_deg': round(float(np.degrees(b2.tilt_rad)), 2),
                                'phase': b2.sport.phase.value})
                logging.info('%s', samples[-1])
    except Exception as exc:  # noqa: BLE001 - metrics.json is still written, then the run fails
        logging.exception('run loop failed')
        loop_error = exc
    finally:
        if capture_times is not None:
            capture_times.close()
    start = samples[0]['position'] if samples else [0, 0, 0]
    end = b2.position.tolist()
    result = {
        'sim_s': round(state['t'], 2), 'wall_s': round(time.time() - wall0, 1),
        'fell': any(s['phase'] == 'fallen' for s in samples) or b2.tilt_rad > 1.05,
        'walked_m': round(float(np.hypot(end[0] - start[0], end[1] - start[1])), 3),
        'final_height_m': round(end[2], 3), 'error': b2.error, 'samples': samples,
        'flags': {'sensors': args.sensors, 'ros': args.ros, 'teleop': args.teleop},
        'collisions': collision_monitor.collisions if collision_monitor is not None else None,
        'world': args.world,
        'seed': args.seed,
        'stopped_by_signal': stop.is_set(),
    }
    if args.video:
        result['video_fps'] = render_hz / capture_every
    if sensors:
        result['sensors'] = {k: {'path': v['path'], 'params': v.get('params')}
                             for k, v in sensors.items()}
    if loop_error is not None:
        result['error'] = result['error'] or f'loop: {loop_error!r}'
    (out / args.metrics_file).write_text(json.dumps(result, indent=1))
    logging.info('result: fell=%s walked=%.2f m', result['fell'], result['walked_m'])
    if rosio is not None:
        rosio.close()
    if loop_error is not None:
        raise loop_error
    app.close()


def exit_code(fn) -> int:
    """Run ``fn`` and turn any exception into exit code 1.

    An exception that escapes while Kit is up leaves its threads alive and the process hangs, so the
    caller must leave with ``os._exit`` instead of letting the exception unwind.
    """
    try:
        fn()
        return 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    except BaseException:  # noqa: BLE001 - KeyboardInterrupt must also end the run
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    code = exit_code(main)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
