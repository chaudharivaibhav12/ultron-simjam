"""Scripted battery repair: fetch it, catch it if it drifts, seat it in the rover.

Uses the simulator's true object positions for now; perception can replace
sim.pos and sim.vel later without changing the logic here.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from sim.env import HOME
from sim.scene import SLOT

DT = 0.02
GRASP_UP = 0.006  # hold the battery slightly above its middle


@dataclass
class SkillResult:
    ok: bool
    reason: str  # "done", "lost_grip", "out_of_reach", "timeout", "not_seated"
    duration_s: float
    touched: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class Fail(Exception):
    pass


class Arm:
    """Moves the gripper, pointing straight down, by stepping joint targets."""

    def __init__(self, sim, deadline, on_frame=None):
        self.sim, self.deadline, self.on_frame = sim, deadline, on_frame
        self.q, self.grip = sim.q, 1.0
        self.scratch = mujoco.MjData(sim.model)
        self._fk(HOME)
        self.down = self.scratch.site_xmat[sim.tcp].reshape(3, 3).copy()

    def _fk(self, q):
        d = self.scratch
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.sim.qadr] = q
        mujoco.mj_kinematics(self.sim.model, d)
        mujoco.mj_comPos(self.sim.model, d)
        return d.site_xpos[self.sim.tcp].copy()

    def toward(self, target, vmax=0.25, feed=None):
        """One control step toward target; feed is the target's own velocity."""
        target = np.asarray(target, float)
        if not np.isfinite(target).all():
            raise Fail("out_of_reach")
        sim, d = self.sim, self.scratch
        p = self._fk(self.q)
        v = 5.0 * (target - p)
        n = np.linalg.norm(v)
        if n > vmax:
            v *= vmax / n
        if feed is not None:
            v = v + feed
        R = d.site_xmat[sim.tcp].reshape(3, 3)
        w = 1.5 * sum(np.cross(R[:, i], self.down[:, i]) for i in range(3))
        jp, jr = np.zeros((3, sim.model.nv)), np.zeros((3, sim.model.nv))
        mujoco.mj_jacSite(sim.model, d, jp, jr, sim.tcp)
        J = np.vstack([jp, jr])[:, sim.vadr]
        pinv = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6))
        qd = pinv @ np.hstack([v, w])
        qd += (np.eye(7) - pinv @ J) @ (HOME - self.q)  # stay near the home posture
        qd *= min(1.0, 1.5 / max(1e-9, np.abs(qd).max()))
        lo, hi = sim.joint_range.T
        self.q = np.clip(self.q + qd * DT, lo + 0.02, hi - 0.02)
        self.tick()

    def tick(self):
        if self.sim.time > self.deadline:
            raise Fail("timeout")
        self.sim.step(np.append(self.q, self.grip))
        if self.on_frame:
            self.on_frame()

    def go(self, target, tol=0.004, vmax=0.25, limit=8.0):
        target = np.asarray(target, float)
        end = self.sim.time + limit
        while np.linalg.norm(self.sim.tcp_pos - target) > tol:
            if self.sim.time > end:
                raise Fail("out_of_reach")
            self.toward(target, vmax)

    def wait(self, seconds):
        for _ in range(int(seconds / DT)):
            self.tick()


def replace_battery(sim, jolt_speed=None, time_limit=60, on_frame=None):
    """jolt_speed (m/s): kick the station as the arm reaches for the battery. None for no kick."""
    start, catches, attempts = sim.time, 0, 0
    arm = Arm(sim, start + time_limit, on_frame)
    base = sim.pos("panda/link0")
    jolt_at = None

    def say(step, state="REPAIRING"):
        sim.hud.update(step=step, state=state)

    def held():
        return sim.finger_gap > 0.02 and np.linalg.norm(sim.pos("battery") - sim.tcp_pos) < 0.03

    def grab():
        """Match the battery's motion from above, close in, and grip."""
        nonlocal jolt_at
        offset, steady = 0.11, 0
        arm.grip = 1.0
        end = sim.time + 20
        while True:
            obj, vel = sim.pos("battery"), sim.vel("battery")
            goal = obj + [0, 0, offset + GRASP_UP]
            err = np.linalg.norm(sim.tcp_pos - goal)
            if jolt_speed and jolt_at is None and err < 0.05:
                sim.jolt(jolt_speed)
                jolt_at, steady = sim.time, 0
                say("THRUSTER JOLT! Battery drifting")
            if jolt_at is not None and sim.time > jolt_at + 1.0:
                say("Catching the battery mid-air")
            settling = jolt_at is not None and sim.time < jolt_at + 1.0
            steady = steady + 1 if err < 0.012 and not settling else 0
            if offset > 0 and (steady > 8 or (offset < 0.11 and err < 0.025)):
                offset = max(0.0, offset - 0.10 * DT)
            elif offset == 0 and err < 0.006:
                break
            if sim.time > end or np.linalg.norm(obj - base) > 1.0:
                raise Fail("out_of_reach")
            arm.toward(goal, vmax=0.35, feed=vel)
        vel = sim.vel("battery")
        arm.grip = 0.0
        for k in range(40):  # keep moving with it while the fingers close
            arm.toward(sim.tcp_pos if k > 15 else sim.pos("battery") + [0, 0, GRASP_UP], vmax=0.1, feed=vel * max(0, 1 - k / 15))
        return held()

    try:
        say("Reaching for the battery")
        for attempts in range(1, 4):
            moving = np.linalg.norm(sim.vel("battery")) > 0.01
            if grab():
                catches = int(jolt_at is not None or moving)
                break
        else:
            raise Fail("lost_grip")
        say("Battery caught!" if catches else "Battery secured")
        arm.wait(0.4)
        carry_z = SLOT[2] + 0.12
        here = sim.tcp_pos
        arm.go([here[0], here[1], max(here[2], carry_z)], tol=0.01)
        say("Carrying it to the rover")
        hold = sim.tcp_pos - sim.pos("battery")
        arm.go(np.array(SLOT) + hold + [0, 0, 0.12], tol=0.006)
        if not held():
            raise Fail("lost_grip")
        say("Seating the battery")
        arm.wait(0.2)
        hold = sim.tcp_pos - sim.pos("battery")
        end = sim.time + 6
        while sim.slot_error()[0] > 0.004 and sim.time < end:
            arm.toward(np.array(SLOT) + hold, vmax=0.06)
        if not sim.latch_battery():
            raise Fail("not_seated")
        arm.grip = 1.0
        arm.wait(0.5)
        arm.go(sim.tcp_pos + [0, 0, 0.15], tol=0.01)
        arm.wait(0.5)
        ok = sim.slot_error()[0] < 0.008 and np.linalg.norm(sim.vel("battery")) < 0.01
        reason = "done" if ok else "not_seated"
    except Fail as e:
        ok, reason = False, str(e)
    if ok:
        say("Rover repaired", "REPAIRED")
    else:
        say(f"Failed: {reason.replace('_', ' ')}", "FAILED")
        sim.set_led("red")
    metrics = {
        "sim_time_s": round(sim.time - start, 2),
        "catches": catches,
        "grab_attempts": attempts,
        "battery_error_mm": round(sim.slot_error()[0] * 1000, 1),
    }
    return SkillResult(ok, reason, metrics["sim_time_s"], ["battery"], metrics)
