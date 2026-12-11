"""Stream C (later). Today: ground-truth poses so everything else can run.
Replace perceive() with segmentation + depth + Kalman; keep the same outputs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover.sim.env import LOOSE, SLOTS

SLOT_TOL_M = {"battery": 0.008}  # other parts use 0.03 until they have real slots
STILL_M_S = 0.02


@dataclass
class ObjState:
    pos: np.ndarray
    vel: np.ndarray
    last_seen: float
    conf: float
    in_slot: str | None


def perceive(sim) -> dict[str, ObjState]:
    out = {}
    for o in LOOSE:
        pos, _, vel = sim.true_pose(o)
        slot = SLOTS.get(o)
        seated = slot and np.linalg.norm(pos - sim.site_pos(slot)) < SLOT_TOL_M.get(o, 0.03) and np.linalg.norm(vel) < STILL_M_S
        out[o] = ObjState(pos, vel, sim.time, 1.0, slot if seated else None)
    return out


def predict(state: ObjState, dt: float) -> np.ndarray:
    return state.pos + state.vel * dt


def is_in_slot(obs: dict[str, ObjState], obj: str) -> bool:
    return obs[obj].in_slot is not None
