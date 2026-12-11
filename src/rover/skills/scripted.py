"""Scripted skills on top of ik.py. Same code for every robot; Space differs only in how we release."""
import time

import numpy as np

from rover.sim.env import SLOTS
from rover.skills import SkillResult, catch
from rover.skills.ik import hold, move_to

ABOVE = 0.10   # m above the grasp / place point


def pick_place(sim, world, obj: str, target: str = "", jolt: float = 0.0, **_):
    if obj == "battery":  # catches it if it drifts, seats it exactly
        return sim.guard.repair_battery(jolt) if sim.guard else catch.replace_battery(sim, jolt)
    if obj in SLOTS:  # the other parts: catch, carry, set down
        from rover.skills.openloop import with_rescue
        return with_rescue(sim, obj, lambda first: catch.stow_part(sim, obj, jolt if first else 0.0))
    if jolt:
        sim.jolt(jolt)
    t0 = time.monotonic()
    target = target or SLOTS.get(obj, "tray")
    p = world["objects"][obj]["pos"] if obj in world.get("objects", {}) else sim.true_pose(obj)[0]
    p = np.asarray(p, float)
    goal = sim.site_pos(target) + np.array([0, 0, 0.015])
    steps = [(p + [0, 0, ABOVE], 0.0), (p + [0, 0, -0.002], 0.0)]
    for pos, g in steps:
        if not move_to(sim, pos, gripper=g):
            return SkillResult(False, "ik_fail", time.monotonic() - t0, [obj])
    hold(sim, 0.6, gripper=1.0)                                   # close
    for pos in (p + [0, 0, ABOVE], goal + [0, 0, ABOVE], goal):
        if not move_to(sim, pos, gripper=1.0):
            return SkillResult(False, "ik_fail", time.monotonic() - t0, [obj])
    if sim.physics == "space":
        hold(sim, 0.5, gripper=1.0)                               # come to a full stop first
    hold(sim, 0.6, gripper=0.0)                                   # release
    move_to(sim, goal + [0, 0, ABOVE], gripper=0.0)
    return SkillResult(True, "done", time.monotonic() - t0, [obj])


def catch_midair(sim, world, obj: str, **_):
    return catch.catch(sim, obj)


def screw(sim, world, **_):
    return SkillResult(False, "not_implemented")  # TODO(B), stretch


def open_lid(sim, world, **_):
    return SkillResult(True, "done")  # TODO(B) once A adds the lid; no-op until then


def close_lid(sim, world, **_):
    return SkillResult(True, "done")  # TODO(B)
