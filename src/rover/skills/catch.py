"""Catch a part that may be drifting, and seat the battery in the rover. Works on any robot YAML.

Everything the robot knows about the parts comes from perception (cameras + YOLO + depth +
tracker + memory) and about itself from its own joints and gripper. Nothing is read from the
simulator's world state here; only the test's grader does that.
"""
from __future__ import annotations

import mujoco
import numpy as np

from rover import perception
from rover.sim.env import Action
from rover.skills import SkillResult

DT = 0.02
GRASP_UP = 0.006  # hold the battery slightly above its middle
# gripper pointing straight down, fingers closing along world X (the battery's 35 mm side)
GRIP = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
FLIP = np.diag([-1.0, -1.0, 1.0])


class Fail(Exception):
    pass


class Arm:
    """Steers the gripper with velocity control at 50 Hz, keeping it pointed down."""

    def __init__(self, sim, time_limit):
        self.sim, self.deadline = sim, sim.time + time_limit
        m = sim.model
        ids = [m.joint(j).id for j in sim.robot.arm_joints]
        self.vadr = np.array([m.jnt_dofadr[i] for i in ids])
        self.lo = np.array([m.jnt_range[i][0] if m.jnt_limited[i] else -1e3 for i in ids]) + 0.02
        self.hi = np.array([m.jnt_range[i][1] if m.jnt_limited[i] else 1e3 for i in ids]) - 0.02
        self.tcp = m.site("robot/tcp").id
        self.home = np.array(sim.robot.home_rad)
        self.q, self.grip = sim.arm_q(), 0.0  # grip: 0 open, 1 closed
        self.scratch = mujoco.MjData(m)
        self._fk(self.home)
        R = self.scratch.site_xmat[self.tcp].reshape(3, 3)
        self.rot = max((GRIP, GRIP @ FLIP), key=lambda g: np.trace(g.T @ R))  # whichever is nearer home
        self.home_rot = self.rot

    @property
    def pos(self):
        return self.sim.tcp_pose()[0]

    def _fk(self, q):
        d = self.scratch
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.sim._arm_qadr] = q
        mujoco.mj_kinematics(self.sim.model, d)
        mujoco.mj_comPos(self.sim.model, d)
        return d.site_xpos[self.tcp].copy()

    def toward(self, target, vmax=0.25, feed=None):
        """One control step toward target; feed is the target's own velocity."""
        target = np.asarray(target, float)
        if not np.isfinite(target).all():
            raise Fail("out_of_reach")
        m, d = self.sim.model, self.scratch
        commanded = self._fk(self.q)
        if feed is not None:  # aim ahead by however far the real arm trails its command
            lag = commanded - self.pos
            target = target + lag * min(1.0, 0.03 / max(1e-9, np.linalg.norm(lag)))
        v = 5.0 * (target - commanded)
        n = np.linalg.norm(v)
        if n > vmax:
            v *= vmax / n
        if feed is not None:
            v = v + feed
        R = d.site_xmat[self.tcp].reshape(3, 3)
        w = 1.5 * sum(np.cross(R[:, i], self.rot[:, i]) for i in range(3))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
        J = np.vstack([jp, jr])[:, self.vadr]
        pinv = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6))
        qd = pinv @ np.hstack([v, w])
        qd += (np.eye(len(self.q)) - pinv @ J) @ (self.home - self.q)  # spare joints stay near home
        qd *= min(1.0, 1.5 / max(1e-9, np.abs(qd).max()))
        self.q = np.clip(self.q + qd * DT, self.lo, self.hi)
        self.tick()

    def tick(self):
        if self.sim.time > self.deadline:
            raise Fail("timeout")
        self.sim.step(Action(arm_q=self.q, gripper=self.grip), n=10)
        if self.sim.guard:
            self.sim.guard.tick()  # may interrupt, to rescue something

    def go(self, target, tol=0.006, vmax=0.25, limit=8.0):
        end = self.sim.time + limit
        while np.linalg.norm(self.pos - target) > tol:
            if self.sim.time > end:
                raise Fail("out_of_reach")
            self.toward(target, vmax)

    def wait(self, seconds):
        for _ in range(int(seconds / DT)):
            self.tick()


def _finger(sim):
    """(joint qpos address, fully-closed value, range) of the gripper's first finger joint."""
    m = sim.model
    for j in range(m.njnt):
        n = m.joint(j).name
        if n.startswith("robot/") and ("finger_joint1" in n or "left_driver_joint" in n):
            lo, hi = m.jnt_range[j]
            closed = hi if sim.robot.gripper_closed > sim.robot.gripper_open else lo
            return m.jnt_qposadr[j], closed, hi - lo
    return None


def held(sim, obj) -> bool:
    """Gripper encoder: closed command but the fingers stopped early, so something is between
    them; and perception puts obj at the hand. (No contact or pose reads from the simulator.)"""
    f = _finger(sim)
    if f is None:
        return False
    adr, closed, span = f
    gap = abs(float(sim.data.qpos[adr]) - closed)   # the robot's own joint encoder
    s = perception.see(sim, obj)
    near = s is not None and np.linalg.norm(s[0] - sim.tcp_pose()[0]) < 0.05
    return gap > 0.1 * span and near


def _see(sim, obj):
    s = perception.see(sim, obj)
    if s is None:
        raise Fail("not_seen")
    return s


def _turn(arm, obj):
    """Turn the gripper so its fingers close across the part's narrow side."""
    A = _see(arm.sim, obj)[2]   # perceived axes: longest, middle, shortest
    if A is None:
        return
    # the direction the fingers close along: the battery's 35 mm side, across the antenna, through the wheel
    close = {"battery": A[:, 1], "antenna": np.cross(A[:, 0], [0, 0, 1]), "spare_wheel": A[:, 2]}.get(obj, A[:, 1])[:2]
    if np.linalg.norm(close) < 0.3:
        return
    cx, cy = close / np.linalg.norm(close)
    g = np.array([[-cy, cx, 0], [cx, cy, 0], [0, 0, -1]], float)
    now = arm.rot
    arm.rot = max((g, g @ FLIP), key=lambda r: np.trace(r.T @ now))


def _grab(arm, obj, jolt) -> tuple[bool, bool]:
    """Match the part's motion from above, close in, and grip. Returns (held, it was drifting)."""
    sim = arm.sim
    arm.rot = arm.home_rot
    _turn(arm, obj)
    offset, steady, jolt_at, drifting = 0.11, 0, None, False
    base = sim.site_pos("robot_base")
    arm.grip = 0.0
    end = sim.time + 12
    while True:
        p, vel, _ = _see(sim, obj)
        drifting = drifting or np.linalg.norm(vel) > 0.01
        goal = p + [0, 0, offset + GRASP_UP]
        err = np.linalg.norm(arm.pos - goal)
        if jolt and jolt_at is None and err < 0.05:
            sim.jolt(jolt)
            jolt_at, steady = sim.time, 0
            sim.set_state("REPAIRING", f"THRUSTER JOLT! {obj.replace('_', ' ').capitalize()} drifting")
        settling = jolt_at is not None and sim.time < jolt_at + 1.0
        if jolt_at is not None and not settling:
            sim.set_state("REPAIRING", f"Catching the {obj.replace('_', ' ')} mid-air")
        steady = steady + 1 if err < 0.012 and not settling else 0
        if offset > 0 and (steady > 5 or (offset < 0.11 and err < 0.025)):
            offset = max(0.0, offset - 0.16 * DT)
            if sim.guard:
                sim.guard.committed = True
        elif offset == 0 and err < 0.006:
            break
        if sim.time > end or np.linalg.norm(p - base) > 1.0:
            raise Fail("out_of_reach")
        arm.toward(goal, vmax=0.5, feed=vel)
    vel = _see(sim, obj)[1]
    arm.grip = 1.0
    for k in range(40):  # keep moving with it while the fingers close
        here = arm.pos if k > 15 else _see(sim, obj)[0] + [0, 0, GRASP_UP]
        arm.toward(here, vmax=0.1, feed=vel * max(0, 1 - k / 15))
    for _ in range(50):  # give slow fingers up to a second to close
        if held(sim, obj):
            break
        arm.tick()
    ok = held(sim, obj)
    if ok:
        perception.get().grasped(sim, obj)   # it moves with the hand now
    if sim.guard:
        sim.guard.committed = False
        if ok:
            sim.guard.holding = obj
    return ok, drifting


def catch(sim, obj, jolt=0.0, time_limit=60, arm=None) -> SkillResult:
    """Grab obj, whether it is resting or drifting."""
    start = sim.time
    sim.set_state("REPAIRING", f"Reaching for the {obj.replace('_', ' ')}")
    try:
        arm = arm or Arm(sim, time_limit)
        for attempt in range(3):
            ok, drifting = _grab(arm, obj, jolt if attempt == 0 else 0.0)
            if ok:
                name = obj.replace("_", " ").capitalize()
                sim.set_state("REPAIRING", f"{name} caught!" if drifting else f"{name} secured")
                return SkillResult(True, "done", sim.time - start, [obj])
        raise Fail("lost_grip")
    except Fail as e:
        return SkillResult(False, str(e), sim.time - start, [obj])


_BAT_R = {}


def _battery_R(sim):
    """The battery's orientation as the cameras last saw it (before the hand covered it)."""
    A = _see(sim, "battery")[2]
    if A is None:
        return _BAT_R.get("last")
    # perceived axes (longest, middle, shortest) -> the battery's own frame (x 35 mm, y 60 mm, z 25 mm)
    R = np.column_stack([A[:, 1], A[:, 0], A[:, 2]])
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    _BAT_R["last"] = R
    return R


def replace_battery(sim, jolt=0.0, time_limit=60, arm=None) -> SkillResult:
    """jolt (m/s): kick the station as the arm reaches for the battery. 0 for no kick."""
    start = sim.time
    arm = arm or Arm(sim, time_limit)
    got = catch(sim, "battery", jolt, arm=arm)
    if not got.ok:
        return got
    if sim.guard:
        sim.guard.holding = "battery"
    slot = perception.slot_pos("slot_battery")
    try:
        arm.wait(0.1)
        here = arm.pos
        arm.go([here[0], here[1], max(here[2], slot[2] + 0.12)], tol=0.02, vmax=0.35)
        sim.set_state("REPAIRING", "Carrying it to the rover")
        # turn the hand so the battery ends up level and lined up with its slot (either way round fits)
        bat = _battery_R(sim)            # perceived, measured just before it was grasped
        hand = perception._tcp(sim)[1]   # from the arm's own joints
        if bat is not None:
            arm.rot = max((np.eye(3), FLIP), key=lambda r: np.trace(r.T @ bat)) @ bat.T @ hand
            for _ in range(150):
                arm.toward(arm._fk(arm.q))
                if np.linalg.norm(arm.rot - perception._tcp(sim)[1]) < 0.05:
                    break
        hold = arm.pos - _see(sim, "battery")[0]
        arm.go(slot + hold + [0, 0, 0.12], tol=0.01, vmax=0.4)
        arm.go(slot + hold + [0, 0, 0.04], tol=0.006, vmax=0.3)
        if not held(sim, "battery"):
            raise Fail("lost_grip")
        sim.set_state("REPAIRING", "Seating the battery")
        hold = arm.pos - _see(sim, "battery")[0]
        end = sim.time + 6
        while np.linalg.norm(_see(sim, "battery")[0] - slot) > 0.004 and sim.time < end:
            arm.toward(slot + hold, vmax=0.1)
        sim.latch_battery()   # the rover's slot magnet: it only holds if the battery is really in place
        if sim.guard:
            sim.guard.holding = None
        arm.grip = 0.0
        perception.get().released("battery")
        arm.wait(0.3)
        arm.go(arm.pos + [0, 0, 0.15], tol=0.03, vmax=0.35)
        arm.wait(0.4)   # let the cameras get a clear look now the hand is out of the way
        if perception.perceive(sim)["battery"].in_slot is None:
            raise Fail("not_seated")
        return SkillResult(True, "done", sim.time - start, ["battery"])
    except Fail as e:
        return SkillResult(False, str(e), sim.time - start, ["battery"])
