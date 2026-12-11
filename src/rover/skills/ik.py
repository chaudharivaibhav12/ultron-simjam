"""Robot-agnostic IK: damped least squares on the arm joints only, driving site robot/tcp.
Works for any robot YAML (7-DOF Panda, 6-DOF UR5e, ...). Swap for mink later if you want."""
from __future__ import annotations

import mujoco
import numpy as np

from rover.sim.env import Action

DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)  # tcp z-axis points at the floor


def solve(sim, pos, rot=DOWN, iters: int = 60, damping: float = 1e-2):
    m, d0 = sim.model, sim.data
    d = mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    site = m.site("robot/tcp").id
    qadr = np.array(sim._arm_qadr)
    dofs = np.array([m.jnt_dofadr[m.joint(j).id] for j in sim.robot.arm_joints])
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err_p = pos - d.site_xpos[site]
        R = d.site_xmat[site].reshape(3, 3)
        err_r = 0.5 * (np.cross(R[:, 0], rot[:, 0]) + np.cross(R[:, 1], rot[:, 1]) + np.cross(R[:, 2], rot[:, 2]))
        err = np.concatenate([err_p, err_r])
        if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, dofs], jr[:, dofs]])
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
        q = d.qpos[qadr] + dq
        lo, hi = m.jnt_range[[m.joint(j).id for j in sim.robot.arm_joints]].T
        lim = m.jnt_limited[[m.joint(j).id for j in sim.robot.arm_joints]].astype(bool)
        q[lim] = np.clip(q[lim], lo[lim], hi[lim])
        d.qpos[qadr] = q
    ok = np.linalg.norm(err_p) < 5e-3
    return d.qpos[qadr].copy(), ok


def move_to(sim, pos, gripper=None, max_rad_s: float = 0.8, timeout_s: float = 6.0):
    """Interpolate joint targets to the IK solution, then settle. Returns ok."""
    q_goal, ok = solve(sim, np.asarray(pos, float))
    if not ok:
        return False
    q0 = sim.arm_q()
    steps = max(int(np.max(np.abs(q_goal - q0)) / max_rad_s / 0.02), 1)
    for i in range(1, steps + 1):
        sim.step(Action(arm_q=q0 + (q_goal - q0) * i / steps, gripper=gripper), n=10)  # 10 x 2 ms
    t_end = sim.time + timeout_s
    while sim.time < t_end and np.linalg.norm(sim.tcp_pose()[0] - pos) > 8e-3:
        sim.step(Action(arm_q=q_goal, gripper=gripper), n=10)
    return True


def hold(sim, seconds: float, gripper=None):
    q = sim.data.ctrl[sim._arm_act].copy()
    for _ in range(int(seconds / 0.02)):
        sim.step(Action(arm_q=q, gripper=gripper), n=10)
