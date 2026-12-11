"""Stream D. The brain: plan -> run skill -> check -> retry. Rule planner by default;
set OPENAI_API_KEY and llm=True to let brain/llm.py plan instead (optional, not needed to run)."""
from __future__ import annotations

from rover import perception
from rover.memory import Memory
from rover.sim.env import LOOSE, SLOTS

MAX_RETRIES = 2


def rule_plan(command: str) -> list[dict]:
    steps = [{"skill": "open_lid", "args": {}}]
    steps += [{"skill": "pick_place", "args": {"obj": o, "target": SLOTS[o]}} for o in LOOSE]
    steps += [{"skill": "close_lid", "args": {}}]
    return steps


def run_command(command: str, sim, skills: dict, mem: Memory, jolt_at_step: int | None = None) -> dict:
    mem.start_task(command, rule_plan(command))
    retries = 0
    i = 0
    while (step := mem.next_step()) is not None:
        i += 1
        if jolt_at_step is not None and i == jolt_at_step and sim.physics == "space":
            sim.jolt()
        obs = perception.perceive(sim)
        mem.update_world(obs)
        res = skills[step["skill"]](sim, mem.world, **step["args"])
        sim.step(None, n=250)  # let things settle 0.5 s
        obs = perception.perceive(sim)
        mem.update_world(obs)
        obj = step["args"].get("obj")
        ok = res.ok and (obj is None or perception.is_in_slot(obs, obj))
        if ok:
            mem.mark(step, "done")
        elif retries < MAX_RETRIES and mem.enabled:
            retries += 1
            mem.failures.append({"step": step["skill"], "obj": obj, "reason": res.reason})
        else:
            mem.mark(step, "failed", res.reason if not res.ok else "not_in_slot")
            mem.failures.append({"step": step["skill"], "obj": obj, "reason": res.reason})
    obs = perception.perceive(sim)
    seated = [o for o in LOOSE if perception.is_in_slot(obs, o)]
    return {"seated": seated, "failures": mem.failures, "steps": len(mem.plan), "retries": retries}
