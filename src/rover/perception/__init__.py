"""Stream C perception: cameras (RGB-D) -> detector -> 3D localisation -> Kalman tracker ->
trajectory prediction. Same outputs as the old ground-truth stub (perceive / predict / is_in_slot),
so the brain and skills don't change.

    ROVER_PERCEPTION=vision   (default) cameras + detector + tracker
    ROVER_PERCEPTION=truth    the simulator's true poses (old behaviour, for debugging)

Settings (camera names, detector, rate, horizons) are in perception/config.yaml.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from rover.perception.cameras import CameraRig
from rover.perception.detectors import SimSegDetector, YoloDetector
from rover.perception.tracker import Tracker, localize
from rover.sim.env import LOOSE, SLOTS

CONFIG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
ROOT = Path(__file__).resolve().parents[3]          # repo root (models/ lives there)
SLOTS_AT = {k: np.array(v, float) for k, v in CONFIG.get("slots", {}).items()}   # from the rover's drawing


def slot_pos(name: str) -> np.ndarray:
    """Where a slot is, from the spec (what a real robot would know), not from the simulator."""
    return SLOTS_AT[name].copy()
MODE = os.environ.get("ROVER_PERCEPTION", "vision")
if os.environ.get("ROVER_DETECTOR"):          # e.g. ROVER_DETECTOR=sim_seg to compare
    CONFIG["detector"] = os.environ["ROVER_DETECTOR"]

SLOT_TOL_M = {"battery": 0.012}  # vision is good to a few mm; other parts use 0.03 until they have real slots
STILL_M_S = 0.03
HELD_M = 0.05
BENCH_TOP = 0.40



@dataclass
class ObjState:
    pos: np.ndarray
    vel: np.ndarray
    last_seen: float
    conf: float
    in_slot: str | None
    status: str = "seen"            # seen | occluded | lost | held
    mode: str = "supported"         # supported | ballistic | drifting
    depth: dict = field(default_factory=dict)   # camera -> median depth of the object's pixels (m)
    cams: list = field(default_factory=list)
    predictions: list = field(default_factory=list)  # [{"in_s", "at_t", "pos"}]
    axes: np.ndarray | None = None  # 3x3, columns = longest, middle, shortest direction (from the 3D points)


def support_z(p) -> float:
    return BENCH_TOP if abs(p[0]) < 0.5 and abs(p[1]) < 0.4 else 0.0


class Perception:
    def __init__(self, cfg: dict = CONFIG):
        self.cfg = cfg
        self.rig = CameraRig(cfg)
        self.model = None
        self.on_update = None
        self.attached = {}
        self.custom_detector = None   # set_detector(ViamVisionDetector(robot, CONFIG["viam"])) to use YOLO on a machine
        self.last_frames = []
        self.last_dets = {}

    def _reset(self, sim):
        self.model = sim.model
        objs = self.cfg.get("objects") or LOOSE
        self.objects = [o for o in objs if _has_body(sim.model, o)]
        sizes = self.cfg.get("parts", {})
        self.half = {o: np.array(sizes.get(o, [0.02] * 3), float) / 2 for o in self.objects}
        self.offset = {}
        self.attached = {}   # obj -> offset in the gripper frame, while the gripper holds it
        self.detector = self.custom_detector or self._make_detector(sim)
        self.tracker = Tracker(sim.g_vec, support_z)
        world = "space" if np.linalg.norm(sim.g_vec) < 1e-6 else "earth"
        self.tracker.remembered = {k: np.array(v, float) for k, v in (self.cfg.get("remembered", {}).get(world) or {}).items()}
        self.t0 = sim.time

    def _make_detector(self, sim):
        kind = self.cfg.get("detector", "yolo")
        if kind == "yolo":
            if self._yolo is None:
                self._yolo = YoloDetector(self.cfg, self.cfg.get("parts", {}), ROOT)
            return self._yolo
        return SimSegDetector(sim.model, self.objects)   # debug only: reads the simulator's masks

    _yolo = None

    # ---------- what the gripper holds (known from the robot's own grasp, not from the sim) ----------
    def grasped(self, sim, obj):
        """The gripper closed on obj: from now on it moves with the hand until released."""
        if self.tracker is None or obj not in self.tracker.tracks:
            return
        p, R = _tcp(sim)
        tr = self.tracker.tracks[obj]
        self.attached[obj] = (R.T @ (tr.pos - p), None if tr.axes is None else R.T @ tr.axes)

    def released(self, obj):
        self.attached.pop(obj, None)

    def set_detector(self, det):
        self.custom_detector = det
        self.model = None   # rebuild on next update

    def update(self, sim) -> dict[str, ObjState]:
        if self.model is not sim.model or self.tracker is None or (self.tracker.t is not None and sim.time < self.tracker.t) \
                or not np.allclose(self.tracker.g, sim.g_vec):
            self._reset(sim)
        frames = self.rig.capture(sim, with_seg=self.detector.name == "sim_seg",
                                  with_rgb=self.detector.name != "sim_seg" or self.cfg.get("keep_rgb", False))
        dets = {f.cam: [d for d in self.detector.detect(f) if d.mask.sum() >= self.cfg.get("min_pixels", 12)] for f in frames}
        self.last_frames, self.last_dets = frames, dets
        meas = localize(frames, dets, self.half, self.offset)
        if self.attached and gripper_opening(sim) > 0.6:   # the hand opened: it let go
            self.attached.clear()
        p, R = _tcp(sim)
        for o, (off, rel) in self.attached.items():   # a held part moves with the hand; cameras barely see it
            meas[o] = {**meas.get(o, {"depth": {}, "cams": []}), "pos": p + R @ off, "axes": None if rel is None else R @ rel}
        self.tracker.update(sim.time, meas, self.half)
        return self.states(sim)

    def states(self, sim) -> dict[str, ObjState]:
        out = {}
        tcp = sim.tcp_pose()[0]
        for o, tr in self.tracker.tracks.items():
            age = sim.time - tr.last_seen
            ahead = max(0.0, sim.time - tr.t)
            pos = self.tracker.predict(tr, ahead) if ahead > 0 else tr.pos.copy()
            status = "seen" if age < 1e-6 else ("lost" if age > 2.0 else "occluded")
            if o in self.attached:
                status = "held"
            slot = SLOTS.get(o)
            seated = bool(slot) and np.linalg.norm(pos - slot_pos(slot)) < SLOT_TOL_M.get(o, 0.03) and np.linalg.norm(tr.vel) < STILL_M_S
            preds = [{"in_s": h, "at_t": round(tr.t + h, 3), "pos": np.round(self.tracker.predict(tr, h), 4).tolist()}
                     for h in self.cfg.get("predict_horizons_s", [0.5, 1.0])]
            conf = float(np.exp(-age / 1.0)) * float(min(1.0, tr.n_seen / 3))
            out[o] = ObjState(pos, tr.vel.copy(), tr.last_seen, round(conf, 3), slot if seated else None,
                              status, tr.mode, dict(tr.depth), list(tr.cams), preds,
                              None if tr.axes is None else tr.axes.copy())
        return out

    def attach(self, sim, on_update=None):
        """Track continuously while the sim runs (rate_hz of simulated time)."""
        self.on_update = on_update
        if getattr(sim, "_perception_attached", None) is self:
            return
        prev = sim.on_step
        period = 1.0 / float(self.cfg.get("rate_hz", 10))
        state = {"next": -1.0}

        def tick():
            if prev:
                prev()
            if sim.time + 1e-9 >= state["next"] or (self.tracker is not None and self.tracker.t is not None and sim.time < self.tracker.t):
                state["next"] = sim.time + period
                obs = self.update(sim)
                if self.on_update:
                    self.on_update(obs)
        sim.on_step = tick
        sim._perception_attached = self

    tracker = None


def _tcp(sim):
    """The hand's pose from the robot's own joint encoders (forward kinematics)."""
    p, q = sim.tcp_pose()
    R = np.zeros(9)
    import mujoco
    mujoco.mju_quat2Mat(R, q)
    return p, R.reshape(3, 3)


def gripper_opening(sim) -> float:
    """0 = fully closed, 1 = fully open, from the gripper's own finger encoder."""
    m = sim.model
    for j in range(m.njnt):
        n = m.joint(j).name
        if n.startswith("robot/") and ("finger_joint1" in n or "left_driver_joint" in n):
            lo, hi = m.jnt_range[j]
            closed = hi if sim.robot.gripper_closed > sim.robot.gripper_open else lo
            return float(abs(sim.data.qpos[m.jnt_qposadr[j]] - closed) / (hi - lo))
    return 1.0


def _has_body(m, name):
    try:
        m.body(name)
        return True
    except KeyError:
        return False


_P = Perception()


def get() -> Perception:
    return _P


def perceive(sim) -> dict[str, ObjState]:
    """Fresh camera update, unless the last one is younger than 1/rate_hz of sim time: then the
    tracks are extrapolated (cameras run at rate_hz, callers may ask far more often)."""
    if MODE == "truth":
        return _truth(sim)
    t = _P.tracker.t if _P.tracker is not None else None
    period = 1.0 / float(_P.cfg.get("rate_hz", 10))
    if t is not None and _P.model is sim.model and 0 <= sim.time - t < period and np.allclose(_P.tracker.g, sim.g_vec):
        return _P.states(sim)
    return _P.update(sim)


def _truth(sim) -> dict[str, ObjState]:
    out = {}
    for o in LOOSE:
        pos, _, vel = sim.true_pose(o)
        slot = SLOTS.get(o)
        seated = slot and np.linalg.norm(pos - slot_pos(slot)) < 0.008 and np.linalg.norm(vel) < 0.02
        R = sim.data.body(o).xmat.reshape(3, 3)
        out[o] = ObjState(pos, vel, sim.time, 1.0, slot if seated else None, axes=_axes_from_R(o, R))
    return out


def _axes_from_R(obj, R):
    """Truth mode only: the body's axes in the same longest/middle/shortest order perception uses."""
    local = {"battery": (1, 0, 2), "antenna": (2, 0, 1), "sensor_cube": (2, 0, 1), "spare_wheel": (0, 1, 2)}.get(obj, (0, 1, 2))
    v = R[:, list(local)].copy()
    if v[2, 2] < 0:
        v[:, 2] *= -1
    if v[1, 0] < 0:
        v[:, 0] *= -1
    v[:, 1] = np.cross(v[:, 2], v[:, 0])
    return v


def see(sim, obj):
    """What the robot knows about obj right now: (pos, vel, axes), or None if never seen."""
    s = perceive(sim).get(obj)
    return None if s is None else (np.asarray(s.pos, float), np.asarray(s.vel, float), s.axes)


def predict(state: ObjState, dt: float) -> np.ndarray:
    for p in state.predictions:
        if abs(p["in_s"] - dt) < 1e-6:
            return np.array(p["pos"])
    if _P.tracker and state.mode:
        for name, tr in _P.tracker.tracks.items():
            if np.allclose(tr.pos, state.pos):
                return _P.tracker.predict(tr, dt)
    return state.pos + state.vel * dt


def is_in_slot(obs: dict[str, ObjState], obj: str) -> bool:
    return obj in obs and obs[obj].in_slot is not None
