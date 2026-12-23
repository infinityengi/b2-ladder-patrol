"""The B2 in Isaac Sim: physics views, Unitree's motor law, the sport mode. No ROS here.

Ported from SightHound's simulator.B2 (see NOTICE) for Isaac Sim 5.1: the DDS interface is gone, the
sport mode is driven through ``request`` (Unitree's sport API ids) and the published quantities
(pose, velocity, IMU, joint state) are plain attributes the ROS bridge layer reads.
Needs Isaac Sim's Python (omni.physics.tensors); the maths helpers import without it.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from lp_locomotion import legs
from lp_locomotion import sport_mode as sm
from lp_locomotion.policy import WalkPolicy

log = logging.getLogger('lp_sim.b2')
GRAVITY = np.array([0.0, 0.0, -9.81])


def quat_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    """Return the rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def find_articulation_root(stage, under: str) -> str:
    """Return the prim path of the first articulation root below a prim."""
    from pxr import UsdPhysics

    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(under) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            return str(prim.GetPath())
    raise RuntimeError(f'No articulation root below {under}')


class B2Sim:
    """The B2's articulation and sport mode, stepped from the physics callback.

    Args:
        cfg: The whole config/sim.yaml.
        root: Prim path of the articulation root.
        policy: A walking policy (``WalkPolicy``); built from cfg['policy'] when None.
    """

    def __init__(self, cfg: dict, root: str, policy=None) -> None:
        self.cfg = cfg
        self.root = root
        self.dt = 1.0 / float(cfg['app']['physics_hz'])
        self.limits = np.asarray(cfg['robot']['torque_limits'], dtype=float)
        pcfg = cfg['policy']
        self.default_q = np.asarray(pcfg['default_q'], dtype=float)
        self.sport = sm.SportMode(cfg['sport_mode'], policy or WalkPolicy(pcfg), self.default_q,
                                  pcfg['decimation'])
        self.view = None
        self.gains = None
        self.prev_lin = np.zeros(3)
        self.tau = np.zeros(12)
        # Latest state for the ROS layer: world position, quaternion (w, x, y, z), velocities,
        # IMU (body frame), joint positions in Unitree order.
        self.position = np.zeros(3)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.lin = np.zeros(3)
        self.ang = np.zeros(3)
        self.gyro = np.zeros(3)
        self.accel = np.zeros(3)
        self.q = self.default_q.copy()
        self.error = ''

    def ensure(self) -> None:
        """Build the physics view and put the robot standing."""
        import omni.physics.tensors as tensors
        import omni.usd

        # Isaac Sim 5.1: (frontend_name, stage_id); PhysX is the only backend, there is no kwarg.
        sim_view = tensors.create_simulation_view(
            'numpy', stage_id=omni.usd.get_context().get_stage_id())
        sim_view.set_subspace_roots('/')
        view = sim_view.create_articulation_view(self.root)
        names = list(view.shared_metatype.dof_names)
        missing = [n for n in legs.JOINT_NAMES if n not in names]
        if missing:
            raise RuntimeError(f'The articulation lacks the joints {missing}: it has {names}')
        self.sim_view, self.view = sim_view, view
        self.index = np.array([names.index(n) for n in legs.JOINT_NAMES])
        self.num_dofs = len(names)
        self.indices = np.array([0], dtype=np.int32)
        self.put_standing(view.get_root_transforms()[0][:2])
        log.info('B2 articulation ready: %d joints, mapped to Unitree order', self.num_dofs)

    def put_standing(self, xy, yaw: float | None = None, ground_m: float = 0.0) -> None:
        """Set the robot upright at the default pose and at rest, feet just above the ground."""
        r = self.cfg['robot']
        yaw = float(r['start_yaw']) if yaw is None else yaw
        pose = np.array([[xy[0], xy[1], ground_m + float(r['start_height']),
                          0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)]], dtype=np.float32)
        q = np.zeros((1, self.num_dofs), dtype=np.float32)
        q[0, self.index] = self.default_q
        self.view.set_root_transforms(pose, self.indices)
        self.view.set_root_velocities(np.zeros((1, 6), dtype=np.float32), self.indices)
        self.view.set_dof_positions(q, self.indices)
        self.view.set_dof_velocities(np.zeros((1, self.num_dofs), dtype=np.float32), self.indices)

    def request(self, api_id: int, **params) -> int:
        """Send a sport API request (Unitree's ids, see lp_locomotion.sport_mode); return its code."""
        return self.sport.request(api_id, json.dumps(params))

    def step(self, t_s: float) -> None:
        """One physics step of control; a failure drops the view and is logged once."""
        if self.view is None:
            return
        try:
            self._step(t_s)
        except Exception as error:  # noqa: BLE001 - the physics callback must survive
            if str(error) != self.error:
                self.error = str(error)
                log.exception('B2 step failed')
            self.view = None

    def _step(self, t_s: float) -> None:
        view = self.view
        q = view.get_dof_positions()[0][self.index].astype(float)
        dq = view.get_dof_velocities()[0][self.index].astype(float)
        pose = view.get_root_transforms()[0].astype(float)
        velocity = view.get_root_velocities()[0].astype(float)
        quat = np.array([pose[6], pose[3], pose[4], pose[5]])
        rotation = quat_matrix(quat)
        lin, ang = velocity[:3], velocity[3:]
        self.position, self.quat, self.lin, self.ang, self.q = pose[:3], quat, lin, ang, q
        self.gyro = rotation.T @ ang
        self.accel = rotation.T @ ((lin - self.prev_lin) / self.dt - GRAVITY)
        self.prev_lin = lin

        if self.sport.reset_requested:
            log.info('Recovery: putting the B2 back on its feet (a reset in simulation)')
            self.put_standing(self.position[:2])
            self.sport.recovered()
            return
        command = self.sport.step(sm.State(t_s=t_s, q=q, dq=dq, quat_wxyz=quat,
                                           gyro_body=self.gyro))
        tau = command.tau_ff + command.kp * (command.q - q) + command.kd * (command.dq - dq)
        self.tau = np.clip(tau, -self.limits, self.limits)
        forces = np.zeros((1, self.num_dofs), dtype=np.float32)
        if command.implicit:
            self._set_gains(command.kp, command.kd)
            view.set_dof_position_targets(self._sim_order(command.q), self.indices)
            view.set_dof_velocity_targets(self._sim_order(command.dq), self.indices)
            forces[0, self.index] = command.tau_ff
        else:
            self._set_gains(np.zeros(12), np.zeros(12))
            forces[0, self.index] = self.tau
        view.set_dof_actuation_forces(forces, self.indices)

    def _sim_order(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros((1, self.num_dofs), dtype=np.float32)
        out[0, self.index] = values
        return out

    def _set_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        if self.gains is not None and np.array_equal(self.gains[0], kp) and np.array_equal(
                self.gains[1], kd):
            return
        self.view.set_dof_stiffnesses(self._sim_order(kp), self.indices)
        self.view.set_dof_dampings(self._sim_order(kd), self.indices)
        self.gains = (np.array(kp, dtype=float), np.array(kd, dtype=float))

    @property
    def tilt_rad(self) -> float:
        """Angle between the trunk's up axis and the world's."""
        return float(np.arccos(np.clip(quat_matrix(self.quat)[2, 2], -1.0, 1.0)))
