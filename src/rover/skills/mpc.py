"""MPC policy (MPPI): no waypoints and no IK. Every 40 ms it samples K joint-target sequences,
rolls each one out in a copy of the MuJoCo model (the simulator is the world model), scores
them, and executes the first step of the weighted best. The rollouts simulate the battery too,
so after a jolt the arm aims at where the battery WILL be, without any hand-written prediction.

Only the grasp is planned this way. Seating reuses the same code as `scripted`, so the
table compares how each policy catches. Works on any robot YAML unchanged.
"""
from __future__ import annotations

import mujoco
import numpy as np
from mujoco import rollout

from rover.sim.env import LOOSE, Action
from rover.skills import SkillResult, catch, openloop, scripted

K = 48          # sampled plans per decision
H = 10          # knots per plan
SUB = 20        # physics steps per knot: 20 x 2 ms = 40 ms, a 0.32 s look-ahead
SIGMA = 0.06    # rad of exploration noise on joint targets


class Planner:
    def __init__(self, sim, rot, threads: int = 4):
        m = sim.model
        self.sim, self.rot = sim, rot
        self.datas = [mujoco.MjData(m) for _ in range(threads)]
        self.arm = np.array(sim._arm_act)
        lo, hi = m.actuator_ctrlrange[self.arm].T
        lim = m.actuator_ctrllimited[self.arm].astype(bool)
        self.lo, self.hi = np.where(lim, lo, -np.inf), np.where(lim, hi, np.inf)
        self.U = np.tile(sim.data.ctrl[self.arm], (H, 1))
        a = lambda n: slice(m.sensor(n).adr[0], m.sensor(n).adr[0] + 3)  # noqa: E731
        self.s_tcp, self.s_x, self.s_z = a("mpc_tcp_pos"), a("mpc_tcp_x"), a("mpc_tcp_z")
        self.a = a
        self.state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.rng = np.random.default_rng(0)
        self.err = 1.0

    def step(self, obj: str, offset, gripper: float) -> float:
        """One decision, executed for 40 ms. Goal: tcp at (predicted obj position + offset)."""
        sim, m = self.sim, self.sim.model
        r = sim.robot
        sigma = SIGMA * float(np.clip(self.err / 0.08, 0.3, 1.0))      # explore less when close
        eps = self.rng.normal(0, sigma, (K, H, len(self.arm)))
        eps[0] = 0.0
        U = np.clip(self.U[None] + eps, self.lo, self.hi)
        ctrl = np.tile(sim.data.ctrl, (K, H * SUB, 1))
        ctrl[:, :, self.arm] = np.repeat(U, SUB, axis=1)
        ctrl[:, :, sim._grip_act] = r.gripper_open + gripper * (r.gripper_closed - r.gripper_open)
        st = np.empty(mujoco.mj_stateSize(m, self.state))
        mujoco.mj_getState(m, sim.data, st, self.state)
        if sim.tracker is not None:     # vision mode: the world model starts from what the cameras see
            for o in LOOSE:
                try:
                    p, q, v = sim.true_pose(o)
                except LookupError:
                    continue
                j = m.joint(f"{o}_free")
                st[1 + j.qposadr[0]:1 + j.qposadr[0] + 7] = np.concatenate([p, q])
                st[1 + m.nq + j.dofadr[0]:1 + m.nq + j.dofadr[0] + 6] = np.concatenate([v, np.zeros(3)])
        _, sens = rollout.rollout(m, self.datas, np.tile(st, (K, 1)), ctrl)
        sens = sens[:, SUB - 1::SUB]                                    # (K, H, nsensordata)
        goal = sens[..., self.a(f"mpc_{obj}_pos")] + offset             # predicted, not current
        cost = (10 * np.sum((sens[..., self.s_tcp] - goal) ** 2, -1)
                + 0.5 * np.sum((sens[..., self.s_z] - self.rot[:, 2]) ** 2, -1)
                + 0.3 * np.sum((sens[..., self.s_x] - self.rot[:, 0]) ** 2, -1))
        rel = np.diff(sens[..., self.s_tcp] - goal, axis=1)              # match the part's velocity
        cost[:, 1:] += 30 * np.sum(rel ** 2, -1)
        c = cost.sum(1) + 3 * cost[:, -1]
        c = c - c.min()
        w = np.exp(-c / (0.1 * np.median(c) + 1e-9))
        self.U = np.einsum("k,khj->hj", w / w.sum(), U)
        sim.step(Action(arm_q=self.U[0], gripper=gripper), n=SUB)
        self.U = np.vstack([self.U[1:], self.U[-1:]])                   # warm start
        self.err = float(np.linalg.norm(sim.tcp_pose()[0] - (sim.true_pose(obj)[0] + offset)))
        return self.err


def _grab(sim, obj, jolt, time_limit=20.0):
    rot = catch.Arm(sim, time_limit).rot            # same gripper orientation as scripted
    P = Planner(sim, rot)
    end, jolted = sim.time + time_limit, not jolt
    up = np.array([0, 0, catch.GRASP_UP])
    sim.set_state("REPAIRING", f"Planning a reach for the {obj.replace('_', ' ')}")
    for height, tol in ((0.11, 0.02), (0.05, 0.012), (0.0, 0.007)):
        steady = 0
        while steady < 4:
            e = P.step(obj, up + [0, 0, height], 0.0)
            if not jolted and e < 0.05:
                sim.jolt(jolt)
                jolted = True
                sim.set_state("REPAIRING", "THRUSTER JOLT! MPC re-planning")
            steady = steady + 1 if e < tol else 0
            if sim.time > end:
                return False
    for _ in range(12):                              # close while still tracking it
        P.step(obj, up, 1.0)
    for _ in range(25):
        if catch.held(sim, obj):
            break
        sim.step(Action(arm_q=sim.data.ctrl[P.arm].copy(), gripper=1.0), n=20)
    return catch.held(sim, obj)


def pick_place(sim, world, obj: str, target: str = "", jolt: float = 0.0, **kw):
    if obj != "battery":
        return scripted.pick_place(sim, world, obj, target, jolt, **kw)
    return openloop.with_rescue(sim, obj, lambda first: _attempt(sim, obj, jolt if first else 0.0))


def _attempt(sim, obj, jolt):
    start = sim.time
    if not _grab(sim, obj, jolt):
        return SkillResult(False, "grasp_missed", sim.time - start, [obj])
    arm = catch.Arm(sim, 60)
    arm.grip = 1.0
    return catch.replace_battery(sim, arm=arm, grabbed=True)


catch_midair = pick_place
screw, open_lid, close_lid = scripted.screw, scripted.open_lid, scripted.close_lid
