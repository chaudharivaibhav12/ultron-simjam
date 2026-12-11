"""The physics switch: Earth, Moon or space, with one on/off flag per effect."""
import numpy as np

from .scene import LOOSE

GRAVITY = {"earth": (0, 0, -9.81), "moon": (0, 0, -1.62), "space": (0, 0, 0)}
DEFAULT_EFFECTS = {"drift": False}
DRIFT_N = 0.002
JOLT_S = 0.05


def set_world(model, world):
    if world not in GRAVITY:
        raise ValueError(f"world must be one of {sorted(GRAVITY)}, not {world!r}")
    model.opt.gravity[:] = GRAVITY[world]


class Effects:
    """Forces on the loose objects. Call apply() before every physics step."""

    def __init__(self, model, seed, flags=None):
        self.rng = np.random.default_rng(seed)
        self.flags = {**DEFAULT_EFFECTS, **(flags or {})}
        self.ids = np.array([model.body(n).id for n in LOOSE])
        self.mass = model.body_mass[self.ids][:, None]
        self.jolt_until, self.jolt_force = -1.0, 0

    def jolt(self, now, speed):
        """A thruster kick: every loose object gets the same velocity change, in a seeded direction."""
        d = np.array([self.rng.uniform(-1, 1), self.rng.uniform(-1, 1), self.rng.uniform(0.2, 0.8)])
        dv = speed * d / np.linalg.norm(d)
        self.jolt_force, self.jolt_until = self.mass * dv / JOLT_S, now + JOLT_S
        return dv

    def apply(self, data):
        data.xfrc_applied[:] = 0
        if data.time < self.jolt_until:
            data.xfrc_applied[self.ids, :3] += self.jolt_force
        if self.flags["drift"]:
            data.xfrc_applied[self.ids, :3] += self.rng.normal(0, DRIFT_N, (len(self.ids), 3))
