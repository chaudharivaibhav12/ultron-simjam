"""Camera-based state estimate: where each loose part is, and how fast it moves, from the
ceiling and side cameras only. Swapped in with perception="vision"; every policy then sees
this estimate through sim.true_pose(), with no change to the policies.

Per camera, 10 times a second: a segmentation mask says which pixels are the part (a stand-in
for a trained detector), the depth image places those pixels in 3D (pixel_to_world), plus
optional depth noise. The two cameras' points are averaged, then an alpha-beta filter
estimates velocity and predicts between frames and while the part is hidden (e.g. in the hand).
Orientation comes from the same points (PCA matched to the part's known box size).
Nothing here reads the simulator's pose of a part; only the referee (scoring) does.
"""
from __future__ import annotations

import mujoco
import numpy as np

from rover.sim.env import LOOSE

CAMERAS = ("top_cam", "side_cam")   # wrist_cam was tried: close up it sees only part of the battery and made things worse
W, H = 320, 240
PERIOD_S = 0.04         # 25 Hz camera
ALPHA, BETA = 0.7, 0.3  # filter gains: position, velocity
MIN_PIXELS = 4


class VisionTracker:
    def __init__(self, sim, noise_mm: float = 2.0, seed: int = 0):
        self.sim, self.noise = sim, noise_mm / 1000
        m = sim.model
        self.rng = np.random.default_rng(seed)
        self.geoms = {o: set(np.where(m.geom_bodyid == m.body(o).id)[0]) for o in LOOSE}
        self.half_size, self.box_center = {}, {}
        for o, ids in self.geoms.items():   # rough box around each part's geoms, in its own frame
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            for g in ids:
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                ext = np.abs(R.reshape(3, 3)) @ h
                lo, hi = np.minimum(lo, m.geom_pos[g] - ext), np.maximum(hi, m.geom_pos[g] + ext)
            self.half_size[o] = (hi - lo) / 2
            self.box_center[o] = (hi + lo) / 2   # the box centre is not always the body's origin
        self.depth_r, self.seg_r = mujoco.Renderer(m, H, W), mujoco.Renderer(m, H, W)
        self.depth_r.enable_depth_rendering()
        self.seg_r.enable_segmentation_rendering()
        self.state = {}     # obj -> [pos, vel, t]
        self.full, self.hidden = {}, {}   # most pixels seen per (camera, part), and whether it is cut off now
        self.rot = {}       # obj -> estimated rotation matrix
        self.last = -1.0
        self.u, self.v = np.meshgrid(np.arange(W), np.arange(H))

    def _points(self, cam):
        """Per part: its visible surface points in world coordinates, from one camera."""
        name = "robot/wrist_cam" if cam == "wrist_cam" else cam
        self.depth_r.update_scene(self.sim.data, camera=name)
        depth = self.depth_r.render()
        self.seg_r.update_scene(self.sim.data, camera=name)
        seg = self.seg_r.render()
        f, pos, rot = self.sim._camera(cam, H)
        out = {}
        for o, ids in self.geoms.items():
            mask = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[..., 0], list(ids))
            n = int(mask.sum())
            if n < MIN_PIXELS:
                continue
            if o in self.state:   # partly hidden (e.g. behind the arm)? its visible centre is biased: skip
                key = (cam, o)
                self.full[key] = self._expected_pixels(cam, o)
                self.hidden[key] = n < 0.6 * self.full[key]
                if self.hidden[key]:
                    continue
            z = depth[mask] + self.rng.normal(0, self.noise, n)
            local = np.stack([(self.u[mask] + 0.5 - W / 2) * z / f, -(self.v[mask] + 0.5 - H / 2) * z / f, -z])
            out[o] = ((rot @ local).T + pos, pos)
        return out

    def _orientation(self, obj, views):
        """Box axes from the best-seen face: its plane gives one axis (the normal), its long and
        short directions give the others, matched to the part's known dimensions. Kept
        consistent with the last estimate so the axes don't flip."""
        pts = max((p for p, _ in views), key=len)
        prev = self.rot.get(obj)
        if len(pts) < 12:
            return prev
        c = pts - pts.mean(0)
        val, vec = np.linalg.eigh(c.T @ c / len(pts))       # spread: normal, short, long
        ext = 2 * np.sqrt(3 * np.maximum(val, 0))           # full length of a uniformly seen side
        size = 2 * self.half_size[obj]
        best = None
        for k in range(3):                                  # which box axis is the face normal
            i, j = [a for a in range(3) if a != k]
            big, small = (i, j) if size[i] >= size[j] else (j, i)
            err = abs(ext[2] - size[big]) + abs(ext[1] - size[small])
            if best is None or err < best[0]:
                best = (err, k, big, small)
        _, k, big, small = best
        R = np.zeros((3, 3))
        R[:, k], R[:, small], R[:, big] = vec[:, 0], vec[:, 1], vec[:, 2]
        if prev is not None:
            for a in range(3):
                if R[:, a] @ prev[:, a] < 0:
                    R[:, a] *= -1
        if np.linalg.det(R) < 0:
            R[:, k] *= -1
        if prev is not None:   # light smoothing, then re-orthonormalise
            U, _, Vt = np.linalg.svd(0.5 * R + 0.5 * prev)
            R = U @ Vt
        return R

    def _centre(self, obj, surface_pts, cam_pos, R):
        """Cameras see the near surface; the part's size is known (its CAD model), so step half
        its thickness along the view ray, then from the box centre to the body origin."""
        surface = surface_pts.mean(0)
        view = surface - cam_pos
        view /= np.linalg.norm(view)
        half = float(np.abs(R.T @ view) @ self.half_size[obj]) * 0.6   # faces are usually seen at an angle
        return surface + view * half - R @ self.box_center[obj]

    def _expected_pixels(self, cam, obj) -> float:
        """Roughly how many pixels the part would cover if nothing hid it (its known size, projected)."""
        p, R = self.state[obj][0], self.rot.get(obj, np.eye(3))
        c, h = self.box_center[obj], self.half_size[obj]
        corners = [p + R @ (c + h * np.array(s)) for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)]
        px = np.array([self.sim.world_to_pixel(cam, p, W, H)[:2] for p in corners])
        return float(np.prod(px.max(0) - px.min(0)))

    def update(self):
        t = self.sim.time
        if t - self.last < PERIOD_S - 1e-9:
            return
        dt, self.last = (t - self.last if self.last >= 0 else PERIOD_S), t
        views = {}
        for cam in CAMERAS:
            for o, v in self._points(cam).items():
                views.setdefault(o, []).append(v)
        for o in LOOSE:
            meas = None
            if o in views:
                R = self._orientation(o, views[o])
                if R is not None:
                    guess = np.mean([self._centre(o, pts, cam, R) for pts, cam in views[o]], 0)
                    starts = [R] + ([self.rot[o]] if o in self.rot else [_rotvec(np.array([0, 0, a])) for a in (0.0, 0.4, 0.8, 1.2)])
                    centre, R = fit_box(np.vstack([pts for pts, _ in views[o]]), self.half_size[o],
                                        guess + R @ self.box_center[o], starts)
                    self.rot[o] = R
                    meas = centre - R @ self.box_center[o]
            if o not in self.state:
                if meas is not None:
                    self.state[o] = [meas, np.zeros(3), t]
                continue
            p, v, _ = self.state[o]
            pred = p + v * dt
            if meas is not None:
                r = meas - pred
                p, v = pred + ALPHA * r, v + BETA * r / dt
            else:
                p, v = pred, v * 0.8          # hidden: coast, and trust the old speed less
            self.state[o] = [p, v, t]

    def pose(self, obj):
        """(position, orientation quat wxyz, velocity): all from the cameras."""
        self.update()
        if obj not in self.state:
            raise LookupError(f"the cameras have not seen the {obj} yet")
        p, v, t = self.state[obj]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.rot[obj].ravel())
        return p + v * (self.sim.time - t), q, v.copy()

    def angle_error_deg(self, obj) -> float:
        """Rotation between the estimate and the truth, allowing the box's symmetric flips."""
        Rt = self.sim.data.body(obj).xmat.reshape(3, 3)
        R = self.rot[obj]
        best = 180.0
        for sx in (1, -1):
            for sy in (1, -1):
                F = np.diag([sx, sy, sx * sy])
                c = (np.trace((R @ F).T @ Rt) - 1) / 2
                best = min(best, float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
        return best

    def error_mm(self, obj) -> float:
        return float(np.linalg.norm(self.pose(obj)[0] - self.sim.exact_pose(obj)[0]) * 1000)

    def close(self):
        self.depth_r.close()
        self.seg_r.close()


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
