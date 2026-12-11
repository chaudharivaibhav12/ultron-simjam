"""Vision-only state for the policies: with perception="vision", sim.true_pose(obj) answers from
the cameras, so no policy (scripted, openloop, mpc) reads the simulator's pose of a part.

Position and velocity come from the team's perception stack (perception.get(): RGB-D cameras,
detector, Kalman tracker with physics-aware prediction). That stack has no orientation, so
this adds one: the same frames' depth points for each part are fitted with a box of the part's
known size (fit_box), which gives its rotation. No extra rendering.

The referee (latch and PASS/FAIL) still uses the truth via sim.exact_pose.
"""
from __future__ import annotations

import mujoco
import numpy as np

from rover import perception
from rover.sim.env import LOOSE


def box_dims(model, obj):
    """(half sizes, box centre) of a part in its own frame, from its geoms: the part's CAD model."""
    ids = np.where(model.geom_bodyid == model.body(obj).id)[0]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in ids:
        h = model.geom_aabb[g][3:]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        ext = np.abs(R.reshape(3, 3)) @ h
        lo, hi = np.minimum(lo, model.geom_pos[g] - ext), np.maximum(hi, model.geom_pos[g] + ext)
    return (hi - lo) / 2, (hi + lo) / 2


class VisionTracker:
    """sim.tracker in vision mode: pose(obj) -> (position, quat wxyz, velocity), all from cameras."""

    def __init__(self, sim, **_):
        self.sim = sim
        self.P = perception.get()
        self.dims = {o: box_dims(sim.model, o) for o in LOOSE}
        self.rot: dict[str, np.ndarray] = {}
        self._fitted_at = None
        self._obs = {}

    def _observe(self):
        P, sim = self.P, self.sim
        period = 1.0 / float(P.cfg.get("rate_hz", 10))
        t = P.tracker.t if P.tracker is not None else None
        fresh = t is not None and P.model is sim.model and 0 <= sim.time - t < period
        self._obs = P.states(sim) if fresh else P.update(sim)
        if P.tracker.t != self._fitted_at:          # new frames: refit orientations
            self._fitted_at = P.tracker.t
            self._fit_orientations()

    def _fit_orientations(self):
        pts = {}
        for fr in self.P.last_frames:
            for d in self.P.last_dets.get(fr.cam, []):
                v, u = np.nonzero(d.mask)
                dep = fr.depth[v, u]
                ok = (dep > 0.01) & (dep < 20)
                if ok.sum() >= 6:
                    pts.setdefault(d.label, []).append(fr.backproject(v[ok], u[ok], dep[ok]))
        for o, chunks in pts.items():
            if o not in self._obs or o not in self.dims:
                continue
            half, centre_off = self.dims[o]
            prev = self.rot.get(o)
            starts = [prev] if prev is not None else [_rotvec(np.array([0, 0, a])) for a in (0.0, 0.4, 0.8, 1.2)]
            R0 = starts[0]
            _, R = fit_box(np.vstack(chunks), half, self._obs[o].pos + R0 @ centre_off, starts)
            self.rot[o] = R

    def pose(self, obj):
        self._observe()
        st = self._obs.get(obj)
        if st is None:
            raise LookupError(f"the cameras have not seen the {obj} yet")
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.rot.get(obj, np.eye(3)).ravel())
        return st.pos.copy(), q, st.vel.copy()

    def error_mm(self, obj) -> float:
        return float(np.linalg.norm(self.pose(obj)[0] - self.sim.exact_pose(obj)[0]) * 1000)

    def angle_error_deg(self, obj) -> float:
        """Rotation between the estimate and the truth, allowing the box's symmetric flips."""
        self._observe()
        Rt, R = self.sim.data.body(obj).xmat.reshape(3, 3), self.rot.get(obj, np.eye(3))
        best = 180.0
        for sx in (1, -1):
            for sy in (1, -1):
                c = (np.trace((R @ np.diag([sx, sy, sx * sy])).T @ Rt) - 1) / 2
                best = min(best, float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
        return best

    def close(self):
        pass


def _rotvec(w):
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, w / (np.linalg.norm(w) + 1e-12), np.linalg.norm(w))
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _box_cost(pts, half, c, R):
    """Mean squared distance from the seen points to the surface of a box of known size."""
    q = np.abs((pts - c) @ R) - half
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(1), 0)
    return float(np.mean((outside + inside) ** 2))


def fit_box(pts, half, c0, starts, iters: int = 40):
    """Pose of a box of known size that best explains the seen surface points (pattern search
    over centre and rotation, from each starting guess)."""
    best = None
    for R0 in starts:
        c, R = np.array(c0, float), R0.copy()
        cost = _box_cost(pts, half, c, R)
        step_m, step_r = 0.004, 0.08
        for _ in range(iters):
            improved = False
            for k in range(6):
                for sgn in (1, -1):
                    if k < 3:
                        c2, R2 = c.copy(), R
                        c2[k] += sgn * step_m
                    else:
                        w = np.zeros(3)
                        w[k - 3] = sgn * step_r
                        c2, R2 = c, _rotvec(w) @ R
                    c2cost = _box_cost(pts, half, c2, R2)
                    if c2cost < cost:
                        c, R, cost, improved = c2, R2, c2cost, True
            if not improved:
                step_m, step_r = step_m / 2, step_r / 2
                if step_r < 0.002:
                    break
        if best is None or cost < best[0]:
            best = (cost, c, R)
    return best[1], best[2]
