"""Stream A. Earth / Moon / Space switch. Only loose parts feel the effects; the arm is
position-controlled, so it holds its pose in any gravity.

Rules: clear xfrc_applied each step, then add effect forces, then mj_step (Sim.step does this).
"""
from __future__ import annotations

import numpy as np

GRAVITY = {"earth": -9.81, "moon": -1.62, "space": 0.0}
DEFAULT_EFFECTS = {
    "earth": {"drift": False, "bounce": False, "magnetic_tray": False},
    "moon": {"drift": False, "bounce": False, "magnetic_tray": False},
    "space": {"drift": True, "bounce": False, "magnetic_tray": True},
}
DRIFT_N = 0.002      # tiny random force per loose object, each step
JOLT_N = 0.5         # thruster jolt: one push on every loose object
JOLT_S = 0.05


def set_world(model, data, world: str, effects: dict | None = None) -> dict:
    """Apply gravity and return the active effect flags."""
    if world not in GRAVITY:
        raise ValueError(f"physics must be one of {list(GRAVITY)}")
    model.opt.gravity[:] = (0.0, 0.0, GRAVITY[world])
    return {**DEFAULT_EFFECTS[world], **(effects or {})}


def apply_effects(sim, rng: np.random.Generator) -> None:
    """Called by Sim.step after xfrc_applied is cleared."""
    if sim.effects.get("drift"):
        for b in sim.loose_body_ids:
            sim.data.xfrc_applied[b, :3] += rng.normal(0.0, DRIFT_N, 3)
    if sim.jolt_until > sim.data.time:
        for b in sim.loose_body_ids:
            sim.data.xfrc_applied[b, :3] += sim.jolt_dir[b] * JOLT_N
    # TODO(A): bounce (solref on loose geoms), magnetic tray (stick parts released on the tray)
