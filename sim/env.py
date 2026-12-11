"""The simulator. One class: Sim, with reset, step, jolt, render and g_vec."""
import mujoco
import numpy as np

from . import hud
from .fetch_assets import ensure
from .scene import ASSETS, LOOSE, PANDA_BASE, SLOT, START
from .space_physics import Effects, set_world

HOME = np.array([0, 0, 0, -1.5708, 0, 1.5708, -0.7853])
CONTROL_STEPS = 10  # physics steps (2 ms) per control step: 50 Hz
LATCH_M, LATCH_DEG = 0.008, 10


class Sim:
    def __init__(self):
        ensure()
        spec = mujoco.MjSpec.from_file(str(ASSETS / "rover_bench.xml"))
        panda = mujoco.MjSpec.from_file(str(ASSETS / "franka_emika_panda" / "panda.xml"))
        for key in list(panda.keys):
            panda.delete(key)
        for body in panda.bodies[1:]:
            body.gravcomp = 1  # the real arm holds itself up in any gravity
        hand = panda.body("hand")
        hand.add_site(name="tcp", pos=[0, 0, 0.1034])
        hand.add_camera(name="wrist_cam", pos=[0.07, 0, 0.02], quat=[0, 0.7071, 0.7071, 0], fovy=60)
        spec.attach(panda, prefix="panda/", frame=spec.worldbody.add_frame(pos=PANDA_BASE))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array([m.joint(f"panda/joint{i}").qposadr[0] for i in range(1, 8)])
        self.vadr = np.array([m.joint(f"panda/joint{i}").dofadr[0] for i in range(1, 8)])
        self.fingers = np.array([m.joint(f"panda/finger_joint{i}").qposadr[0] for i in (1, 2)])
        self.arm_act = np.array([m.actuator(f"panda/actuator{i}").id for i in range(1, 8)])
        self.grip_act = m.actuator("panda/actuator8").id
        self.tcp = m.site("panda/tcp").id
        self.led = m.geom("status_led").id
        self.eq = {"battery": m.equality("eq_battery").id}
        self.joint_range = m.jnt_range[[m.joint(f"panda/joint{i}").id for i in range(1, 8)]]
        self.renderers = {}
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self, seed=0, physics="space", effects=None):
        m, d = self.model, self.data
        set_world(m, physics)
        mujoco.mj_resetData(m, d)
        self.physics, self.seed = physics, seed
        self.effects = Effects(m, seed, effects)
        rng = np.random.default_rng(seed)
        for name in LOOSE:
            pos, quat = START[physics][name]
            adr = m.joint(f"{name}_free").qposadr[0]
            jitter = rng.uniform(-0.02, 0.02, 2) if name == "battery" else (0, 0)
            d.qpos[adr:adr+3] = np.array(pos) + [*jitter, 0]
            d.qpos[adr+3:adr+7] = np.array(quat) / np.linalg.norm(quat)
        d.qpos[self.qadr], d.ctrl[self.arm_act] = HOME, HOME
        d.qpos[self.fingers], d.ctrl[self.grip_act] = 0.04, 255
        self.set_led("red")
        self.hud = {"task": "Replace the rover's battery", "step": "Ready", "state": "BROKEN"}
        mujoco.mj_forward(m, d)

    def step(self, action):
        """One control step (20 ms). action: 7 joint targets (rad) and the gripper, 0 closed to 1 open."""
        action = np.asarray(action, float)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("action must be 8 finite numbers")
        lo, hi = self.joint_range.T
        self.data.ctrl[self.arm_act] = np.clip(action[:7], lo, hi)
        self.data.ctrl[self.grip_act] = 255 * np.clip(action[7], 0, 1)
        for _ in range(CONTROL_STEPS):
            self.effects.apply(self.data)
            mujoco.mj_step(self.model, self.data)

    def jolt(self, speed=0.06):
        """Thruster kick. speed: how fast loose objects end up moving, m/s."""
        return self.effects.jolt(self.data.time, speed)

    @property
    def time(self):
        return self.data.time

    @property
    def g_vec(self):
        return self.model.opt.gravity.copy()

    @property
    def q(self):
        return self.data.qpos[self.qadr].copy()

    @property
    def finger_gap(self):
        return float(self.data.qpos[self.fingers].sum())

    @property
    def tcp_pos(self):
        return self.data.site_xpos[self.tcp].copy()

    def pos(self, name):
        return self.data.body(name).xpos.copy()

    def vel(self, name):
        adr = self.model.joint(f"{name}_free").dofadr[0]
        return self.data.qvel[adr:adr+3].copy()

    # -- battery slot --------------------------------------------------------
    def slot_error(self):
        """Battery distance (m) and rotation (deg) from its seat."""
        quat = self.data.body("battery").xquat
        deg = np.degrees(2 * np.arccos(np.clip(abs(quat[0]), 0, 1)))
        return float(np.linalg.norm(self.pos("battery") - SLOT)), float(deg)

    def latch_battery(self):
        """The slot's magnet holds the battery, but only if it is really in place."""
        dist, deg = self.slot_error()
        ok = dist < LATCH_M and deg < LATCH_DEG
        if ok:
            self.data.eq_active[self.eq["battery"]] = 1
            self.set_led("green")
        return ok

    def set_led(self, color):
        self.model.geom_matid[self.led] = self.model.material(color).id

    # -- pictures ------------------------------------------------------------
    def render(self, cam="overview_cam", width=1280, height=720, with_hud=True):
        size = (width, height)
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, height, width)
        r = self.renderers[size]
        r.update_scene(self.data, f"panda/{cam}" if cam == "wrist_cam" else cam)
        img = r.render()
        return hud.draw(img, self) if with_hud and cam == "overview_cam" else img
