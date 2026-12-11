"""One episode, and the robots x physics grid. Used by demo.py and by the Viam module."""
from __future__ import annotations

import time

import numpy as np

from rover import skills as skill_registry
from rover.brain.loop import run_command
from rover.guard import Guard
from rover.memory import Memory
from rover.sim.env import LOOSE, SIM, SLOTS
from rover.sim.space_physics import JOLT_M_S

DEFAULTS = {
    "robot": "panda",
    "policy": "scripted",
    "physics": "space",
    "jolt": JOLT_M_S,  # m/s, space only; 0 or false for none
    "parts": ["battery"],  # any of battery, antenna, sensor_cube, spare_wheel
    "seed": 1,
    "memory": True,
    "rescue": True,
    "perception": "truth",  # truth: the simulator's exact poses; vision: estimated from top_cam + side_cam  # space only: rescue objects about to drift out of reach
    "command": "Replace the rover's battery",
}

WATCH_S = 30.0  # a space run lasts at least this long, so drifting objects have time to escape


def run_episode(**overrides) -> dict:
    c = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    t0 = time.monotonic()
    parts = list(c["parts"])
    if not parts or set(parts) - set(LOOSE):
        raise ValueError(f"parts must be one or more of {LOOSE}")
    jolt = JOLT_M_S if c["jolt"] is True else float(c["jolt"])
    if not 0 <= jolt <= 2:
        raise ValueError("jolt must be between 0 and 2 m/s")
    SIM.reset(seed=int(c["seed"]), physics=c["physics"], robot=c["robot"])
    SIM.hud["task"] = c["command"]
    if c["perception"] == "vision":
        from rover.perception.vision import VisionTracker
        SIM.tracker = VisionTracker(SIM, seed=int(c["seed"]))
    elif c["perception"] != "truth":
        raise ValueError("perception must be truth or vision")
    SIM.step(None, n=200)
    guard = SIM.guard = Guard(SIM, bool(c["rescue"])) if c["physics"] == "space" else None
    began = SIM.time
    out = run_command(c["command"], SIM, skill_registry.get(c["policy"]), Memory(bool(c["memory"])), parts, jolt)
    # the referee: seated or not is judged from the simulator's truth, never from the robot's cameras
    out["seated"] = [o for o in parts if _truly_seated(o)]
    n, total = len(out["seated"]), len(parts)
    if guard:
        if n == total:
            SIM.set_state("REPAIRED", "Watching for drifting parts")
        guard.watch(max(3.0, WATCH_S - (SIM.time - began)))
        out["lost"] = sorted(guard.lost)
    lost = out.get("lost", [])
    passed = n == total and not lost
    if passed:
        SIM.set_state("REPAIRED", "Rover repaired")
    else:
        why = f"lost the {', '.join(lost)}" if lost else out["failures"][-1]["reason"] if out["failures"] else "not seated"
        SIM.set_state("FAILED", f"Failed: {why.replace('_', ' ')}")
    tag = f"{c['policy']} {c['robot']} {c['physics']}" + (" vision" if c["perception"] == "vision" else "")
    return {
        "passed": passed,
        "summary": f"{'PASS' if passed else 'FAIL'} {tag}: {n}/{total} parts seated" + (f", {len(lost)} lost" if guard else ""),
        "metrics": {"seated": n, "total": total, "battery_error_mm": round(SIM.slot_error()[0] * 1000, 1), "retries": out["retries"], "lost": lost, "rescues": guard.rescues if guard else 0, "sim_time_s": round(SIM.time, 1),
                    "wall_s": round(time.monotonic() - t0, 1), "failures": out["failures"][:5],
                    "events": guard.events[:20] if guard else []},
        "config": c,
    }


def _truly_seated(obj: str) -> bool:
    if obj == "battery":
        return SIM.slot_error()[0] < 0.008
    return float(np.linalg.norm(SIM.exact_pose(obj)[0] - SIM.site_pos(SLOTS[obj]))) < 0.03


def run_grid(robots: list[str], physics: list[str], **overrides) -> dict:
    rows = [run_episode(robot=r, physics=p, **overrides) for r in robots for p in physics]
    passed = all(r["passed"] for r in rows)
    return {
        "passed": passed,
        "summary": " | ".join(r["summary"] for r in rows),
        "metrics": {"rows": [{"robot": r["config"]["robot"], "physics": r["config"]["physics"], "passed": r["passed"],
                              "seated": r["metrics"]["seated"], "total": r["metrics"]["total"]} for r in rows]},
    }
