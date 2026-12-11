"""One episode, and the robots x physics grid. Used by demo.py and by the Viam module."""
from __future__ import annotations

import time

from rover import skills as skill_registry
from rover.brain.loop import run_command
from rover.memory import Memory
from rover.sim.env import LOOSE, SIM

DEFAULTS = {
    "robot": "panda",
    "policy": "scripted",
    "physics": "space",
    "jolt": False,
    "seed": 1,
    "memory": True,
    "command": "Install all parts and close the rover",
}


def run_episode(**overrides) -> dict:
    c = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    t0 = time.monotonic()
    SIM.reset(seed=int(c["seed"]), physics=c["physics"], robot=c["robot"])
    SIM.step(None, n=200)
    out = run_command(c["command"], SIM, skill_registry.get(c["policy"]), Memory(bool(c["memory"])),
                      jolt_at_step=3 if c["jolt"] else None)
    n, total = len(out["seated"]), len(LOOSE)
    passed = n == total
    tag = f"{c['policy']} {c['robot']} {c['physics']}"
    return {
        "passed": passed,
        "summary": f"{'PASS' if passed else 'FAIL'} {tag}: {n}/{total} parts seated",
        "metrics": {"seated": n, "total": total, "retries": out["retries"], "sim_time_s": round(SIM.time, 1),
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
                              "seated": r["metrics"]["seated"]} for r in rows]},
    }
