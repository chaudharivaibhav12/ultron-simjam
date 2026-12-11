"""Stream A. The one Sim everything shares: scene + chosen robot + physics switch.

Interface (do not change without telling the team):
    sim = Sim()
    sim.reset(seed=1, physics="space", robot="panda")
    sim.step(action)                  # action = Action(arm_q=..., gripper=0..1) or None
    sim.jolt()                        # thruster jolt on every loose part
    sim.render("front_cam")           # HxWx3 uint8
    sim.g_vec                         # (3,) gravity, read it from here, never from XML
    sim.tcp_pose()                    # (pos(3), quat wxyz(4)) of robot/tcp
    sim.true_pose(obj)                # ground truth, ONLY for fake skills / expert recorder
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import mujoco
import numpy as np

from rover import robots
from rover.paths import ASSETS
from rover.sim import space_physics

LOOSE = ["battery", "antenna", "sensor_cube", "spare_wheel"]  # + screw_1..3 once A adds them
SLOTS = {"battery": "slot_battery", "antenna": "slot_antenna", "sensor_cube": "slot_sensor", "spare_wheel": "slot_wheel"}


@dataclass
class Action:
    arm_q: np.ndarray | None = None   # joint position targets (rad), len = arm DOF
    gripper: float | None = None      # 0 = open, 1 = closed


class Sim:
    def __init__(self, scene: str = "rover_bench.xml"):
        self.scene_path = ASSETS / scene
        self.lock = threading.Lock()  # the camera renders from another thread
        self.model = self.data = None
        self.robot: robots.RobotSpec | None = None
        self.physics = "earth"
        self.effects: dict = {}
        self._renderer = None

    # ---------- lifecycle ----------
    def reset(self, seed: int = 0, physics: str = "earth", robot: str = "panda", effects: dict | None = None):
        with self.lock:
            if self.robot is None or self.robot.name != robot:
                spec = mujoco.MjSpec.from_file(str(self.scene_path))
                self.robot = robots.load(robot)
                robots.attach(spec, self.robot)
                self.model = spec.compile()
                self._renderer = None
            self.data = mujoco.MjData(self.model)
            self.rng = np.random.default_rng(seed)
            self.physics = physics
            self.effects = space_physics.set_world(self.model, self.data, physics, effects)
            self.loose_body_ids = [self.model.body(n).id for n in LOOSE if _has_body(self.model, n)]
            self.jolt_until, self.jolt_dir = -1.0, {}
            self._arm_qadr = [self.model.joint(j).qposadr[0] for j in self.robot.arm_joints]
            self._arm_act = [self.model.actuator(a).id for a in self.robot.arm_actuators]
            self._grip_act = self.model.actuator(self.robot.gripper_actuator).id
            home = np.array(self.robot.home_rad)
            self.data.qpos[self._arm_qadr] = home
            self.data.ctrl[self._arm_act] = home
            self.data.ctrl[self._grip_act] = self.robot.gripper_open
            if physics != "earth":  # loose parts start floating a little above the bench
                for b in self.loose_body_ids:
                    adr = self.model.jnt_qposadr[self.model.body_jntadr[b]]
                    self.data.qpos[adr + 2] += 0.03 + 0.02 * self.rng.random()
            mujoco.mj_forward(self.model, self.data)

    def step(self, action: Action | None = None, n: int = 10):
        with self.lock:
            if action is not None:
                if action.arm_q is not None:
                    self.data.ctrl[self._arm_act] = action.arm_q
                if action.gripper is not None:
                    r = self.robot
                    self.data.ctrl[self._grip_act] = r.gripper_open + action.gripper * (r.gripper_closed - r.gripper_open)
            for _ in range(n):
                self.data.xfrc_applied[:] = 0.0
                space_physics.apply_effects(self, self.rng)
                mujoco.mj_step(self.model, self.data)

    def jolt(self):
        with self.lock:
            self.jolt_until = self.data.time + space_physics.JOLT_S
            for b in self.loose_body_ids:
                d = self.rng.normal(size=3)
                self.jolt_dir[b] = d / np.linalg.norm(d)

    # ---------- reads ----------
    @property
    def g_vec(self) -> np.ndarray:
        return np.array(self.model.opt.gravity)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self._arm_qadr].copy()

    def tcp_pose(self):
        s = self.data.site("robot/tcp")
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, s.xmat)
        return s.xpos.copy(), q

    def site_pos(self, name: str) -> np.ndarray:
        return self.data.site(name).xpos.copy()

    def true_pose(self, obj: str):
        b = self.data.body(obj)
        return b.xpos.copy(), b.xquat.copy(), b.cvel[3:].copy()

    def set_obj_pose(self, obj: str, pos, quat=(1, 0, 0, 0)):
        """Teleport a loose part (used by fake skills only)."""
        with self.lock:
            j = self.model.body(obj).jntadr[0]
            a, v = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
            self.data.qpos[a:a + 7] = [*pos, *quat]
            self.data.qvel[v:v + 6] = 0
            mujoco.mj_forward(self.model, self.data)

    def render(self, camera: str | int = -1, width: int = 640, height: int = 480) -> np.ndarray:
        with self.lock:
            if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
                self._renderer = mujoco.Renderer(self.model, height, width)
            cam = camera if _has_camera(self.model, camera) else -1
            self._renderer.update_scene(self.data, camera=cam)
            return self._renderer.render()


def _has_body(m, n):
    try:
        m.body(n)
        return True
    except KeyError:
        return False


def _has_camera(m, c):
    if isinstance(c, int):
        return True
    try:
        m.camera(c)
        return True
    except KeyError:
        return False


# One shared Sim per process: the simjam-test service and the scene camera both use it.
SIM = Sim()
