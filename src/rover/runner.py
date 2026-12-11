"""One episode, and the robots x physics grid. Used by demo.py and by the Viam module."""
from __future__ import annotations

import time

from rover import skills as skill_registry
from rover.brain.loop import run_command
from rover.memory import Memory
from rover.sim.env import LOOSE, SIM
from rover.sim.space_physics import JOLT_M_S

DEFAULTS = {
    "robot": "panda",
    "policy": "scripted",
    "physics": "space",
    "jolt": JOLT_M_S,  # m/s, space only; 0 or false for none
    "parts": ["battery"],  # any of battery, antenna, sensor_cube, spare_wheel
    "seed": 1,
    "memory": True,
    "command": "Replace the rover's battery",
}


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
    SIM.step(None, n=200)
    out = run_command(c["command"], SIM, skill_registry.get(c["policy"]), Memory(bool(c["memory"])), parts, jolt)
    n, total = len(out["seated"]), len(parts)
    passed = n == total
    if passed:
        SIM.set_state("REPAIRED", "Rover repaired")
    else:
        why = out["failures"][-1]["reason"] if out["failures"] else "not seated"
        SIM.set_state("FAILED", f"Failed: {why.replace('_', ' ')}")
    tag = f"{c['policy']} {c['robot']} {c['physics']}"
    return {
        "passed": passed,
        "summary": f"{'PASS' if passed else 'FAIL'} {tag}: {n}/{total} parts seated",
        "metrics": {"seated": n, "total": total, "battery_error_mm": round(SIM.slot_error()[0] * 1000, 1), "retries": out["retries"], "sim_time_s": round(SIM.time, 1),
                    "wall_s": round(time.monotonic() - t0, 1), "failures": out["failures"][:5]},
        "config": c,
    }


def run_grid(robots: list[str], physics: list[str], **overrides) -> dict:
    rows = [run_episode(robot=r, physics=p, **overrides) for r in robots for p in physics]
    passed = all(r["passed"] for r in rows)
    return {
        "passed": passed,
        "summary": " | ".join(r["summary"] for r in rows),
        "metrics": {"rows": [{"robot": r["config"]["robot"], "physics": r["config"]["physics"], "passed": r["passed"],
                              "seated": r["metrics"]["seated"], "total": r["metrics"]["total"]} for r in rows]},
    }
