"""Teleporting skills: always succeed. Only for wiring the brain / module / grid early."""
from rover.sim.env import SLOTS
from rover.skills import SkillResult


def pick_place(sim, world, obj: str, target: str = "", **_):
    target = target or SLOTS.get(obj, "tray")
    if obj == "battery":
        sim.set_obj_pose(obj, sim.site_pos(target))
        sim.latch_battery()
        sim.step(None, n=50)
        return SkillResult(True, "done", 0.5, [obj])
    lying = (0.7071, 0.7071, 0, 0) if obj in ("antenna", "spare_wheel") else (1, 0, 0, 0)
    sim.set_obj_pose(obj, sim.site_pos(target) + [0, 0, 0.02], lying)
    sim.step(None, n=50)
    return SkillResult(True, "done", 0.5, [obj])


def catch_midair(sim, world, obj: str, **_):
    return SkillResult(True, "done", 0.5, [obj])


def screw(sim, world, **_):
    return SkillResult(True, "done", 0.5, [])


def open_lid(sim, world, **_):
    return SkillResult(True, "done", 0.5, [])


def close_lid(sim, world, **_):
    return SkillResult(True, "done", 0.5, [])
