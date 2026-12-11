"""RGB-D(+segmentation) frames from named MuJoCo cameras, with the camera's pose and intrinsics,
so pixels + depth can be turned into world points. Same maths as Sim.pixel_to_world, batched."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class Frame:
    cam: str
    t: float
    rgb: np.ndarray | None   # HxWx3 uint8 (only when keep_rgb or a detector needs it)
    depth: np.ndarray        # HxW float32, metres along the optical axis
    seg: np.ndarray | None   # HxW int32 body id per pixel (-1 = background); sim only
    K: np.ndarray            # 3x3 intrinsics
    cam_pos: np.ndarray      # (3,) world
    cam_rot: np.ndarray      # 3x3 camera-to-world (MuJoCo: x right, y up, looks along -z)

    @property
    def view_dir(self) -> np.ndarray:
        return -self.cam_rot[:, 2]

    def backproject(self, v: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Pixels (row v, col u) with depth d -> Nx3 world points."""
        fx, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        xc = (u + 0.5 - cx) / fx * d
        yc = -(v + 0.5 - cy) / fx * d
        pc = np.stack([xc, yc, -d], axis=1)
        return self.cam_pos + pc @ self.cam_rot.T

    def project(self, p: np.ndarray):
        """World point -> (u, v) pixel, or None if behind the camera."""
        pc = self.cam_rot.T @ (np.asarray(p) - self.cam_pos)
        if pc[2] >= -1e-6:
            return None
        fx, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        return cx + fx * pc[0] / -pc[2], cy - fx * pc[1] / -pc[2]


class CameraRig:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.w, self.h = int(cfg.get("width", 320)), int(cfg.get("height", 240))
        self._model = None
        self._r = self._rd = self._rs = None
        self.noise = float(cfg.get("depth_noise_m", 0.0))
        self.rng = np.random.default_rng(0)

    def _ensure(self, model):
        if self._model is model:
            return
        for r in (self._r, self._rd, self._rs):
            if r is not None:
                r.close()
        self._r = mujoco.Renderer(model, self.h, self.w)
        self._rd = mujoco.Renderer(model, self.h, self.w)
        self._rd.enable_depth_rendering()
        self._rs = mujoco.Renderer(model, self.h, self.w)
        self._rs.enable_segmentation_rendering()
        self._model = model

    def cameras(self, model) -> list[str]:
        names = []
        for c in self.cfg.get("cameras", []):
            try:
                model.camera(c)
                names.append(c)
            except KeyError:
                pass
        return names

    @staticmethod
    def _cheap(r):
        """Perception renders don't need shadows, reflections or the sky (much faster on CPU)."""
        for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
            r.scene.flags[f] = 0

    def capture(self, sim, cams: list[str] | None = None, with_seg: bool = True, with_rgb: bool | None = None) -> list[Frame]:
        with_rgb = self.cfg.get("keep_rgb", False) if with_rgb is None else with_rgb
        out = []
        with sim.lock:
            m, d = sim.model, sim.data
            self._ensure(m)
            for c in cams or self.cameras(m):
                cid = m.camera(c).id
                rgb = None
                if with_rgb:
                    self._r.update_scene(d, camera=c)
                    rgb = self._r.render().copy()
                self._rd.update_scene(d, camera=c)
                self._cheap(self._rd)
                depth = self._rd.render().astype(np.float32).copy()
                seg = None
                if with_seg:
                    self._rs.update_scene(d, camera=c)
                    self._cheap(self._rs)
                    s = self._rs.render()
                    geom = np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), s[..., 0], -1)
                    seg = np.where(geom >= 0, m.geom_bodyid[np.clip(geom, 0, None)], -1).astype(np.int32)
                f = 0.5 * self.h / np.tan(np.radians(m.cam_fovy[cid]) / 2)
                K = np.array([[f, 0, self.w / 2], [0, f, self.h / 2], [0, 0, 1]])
                out.append(Frame(c, float(d.time), rgb, depth, seg, K, d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()))
        if self.noise > 0:
            for fr in out:
                fr.depth = fr.depth + self.rng.normal(0, 1, fr.depth.shape).astype(np.float32) * self.noise * fr.depth ** 2
        return out
