"""Stream D. The brain: plan -> run skill -> check -> retry. Rule planner by default;
set OPENAI_API_KEY and llm=True to let brain/llm.py plan instead (optional, not needed to run)."""
from __future__ import annotations

from rover import perception
from rover.memory import Memory
from rover.monitor import SceneMonitor
from rover.sim.env import SLOTS

MAX_RETRIES = 2


def rule_plan(command: str, parts: list[str]) -> list[dict]:
    steps = [{"skill": "open_lid", "args": {}}]
    steps += [{"skill": "pick_place", "args": {"obj": o, "target": SLOTS[o]}} for o in parts]
    steps += [{"skill": "close_lid", "args": {}}]
    return steps


def run_command(command: str, sim, skills: dict, mem: Memory, parts: list[str], jolt: float = 0.0, on_step=None,
                jeopardize: float = 0.0) -> dict:
    """on_step(step, ok, reason): called once each step is finished for good (after any retries), and with ok=None
    when something knocks a fitted part out.
    jeopardize: chance (0..1) that each part, once fitted, gets knocked out of its slot again. With memory on, the
    brain checks every finished step is still true before going on, notices, and puts the part back."""
    # The policy tracks parts with its own perception (perception.get()). Separately, the scene monitor watches
    # the scene with YOLO + depth (5 times a second, even while a skill runs), keeps memory's world up to date,
    # and reopens a done task in memory as soon as its part leaves its slot.
    monitor = SceneMonitor(mem, on_reopen=(lambda st, msg: on_step(st, None, msg)) if on_step else None)
    yolo = perception.scene_camera() if perception.MODE == "vision" else None

    def look():
        return yolo.update(sim) if yolo else perception.perceive(sim)

    def seated(obs, obj):
        """Done if YOLO sees the part in its slot. If YOLO can't see it at all, trust the policy's own cameras."""
        if perception.is_in_slot(obs, obj):
            return True
        unseen = obj not in obs or obs[obj].status != "seen"
        return bool(yolo) and unseen and perception.is_in_slot(perception.perceive(sim), obj)

    if yolo:
        perception.get().attach(sim)
        yolo.attach(sim, on_update=lambda o: monitor.on_frame(o, sim.time, sim) if mem.enabled
                    else mem.update_world(o, sim.time, sim))
    mem.update_world(look(), sim.time, sim)
    mem.start_task(command, rule_plan(command, parts))
    retries = 0
    knocked = set()
    while True:
        if mem.enabled:  # one more look before choosing the next task (the arm is still, so one frame is enough)
            monitor.on_frame(look(), sim.time, sim, frames_needed=1)
        step = mem.next_step()
        if step is None:
            break
        extra = {}
        if jolt and sim.physics == "space" and step["skill"] == "pick_place":
            extra, jolt = {"jolt": jolt}, 0.0  # kick the station once, as the arm reaches for the first part
        res = skills[step["skill"]](sim, mem.world, **step["args"], **extra)
        sim.step(None, n=250)  # let things settle 0.5 s
        obs = look()            # YOLO decides whether the task is really done
        mem.update_world(obs, sim.time, sim)
        obj = step["args"].get("obj")
        ok = res.ok and (obj is None or seated(obs, obj))
        if ok:
            mem.mark(step, "done")
            if on_step:
                on_step(step, True, "done")
            if obj and jeopardize and obj not in knocked and sim.rng.random() < jeopardize:
                knocked.add(obj)
                how = sim.knock_out(obj)
                if on_step:
                    on_step(step, None, how)
        elif retries < MAX_RETRIES and mem.enabled:
            retries += 1
            mem.failures.append({"step": step["skill"], "obj": obj, "reason": res.reason})
        else:
            mem.mark(step, "failed", res.reason if not res.ok else "not_in_slot")
            mem.failures.append({"step": step["skill"], "obj": obj, "reason": res.reason})
            if on_step:
                on_step(step, False, res.reason if not res.ok else "not_in_slot")
    obs = look()
    mem.update_world(obs, sim.time, sim)
    seated_parts = [o for o in parts if seated(obs, o)]
    mem.finish_task("done" if len(seated_parts) == len(parts) else "failed")
    return {"seated": seated_parts, "failures": mem.failures, "steps": len(mem.plan), "retries": retries}

