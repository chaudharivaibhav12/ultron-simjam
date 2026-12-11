"""Stream C memory: one JSON document the brain reads and writes.

    world.objects[name]   where each object is (tracked pos/vel, per-camera depth, which cameras
                          see it, status seen/occluded/lost/held, in which slot) and where it will be
                          (predictions at t + X s, with the motion model used)
    task                  the whole command, its plan, what is done, what is running, what is next,
                          and every replan with its reason
    failures, lessons     what went wrong (kept for retries and for the LLM brain), lessons later
    events                short log of notable changes (object started moving, got lost, step done)

Objects that drop out of view keep their last known position (status "occluded" then "lost"),
so a part that fell or drifted away is still remembered until someone recovers it.
Plain dicts only, so snapshot() is the JSON the LLM sees and save() writes it to disk.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

MAX_EVENTS = 200
MOVING_M_S = 0.03


def _r(v, n=4):
    return np.round(np.asarray(v, float), n).tolist()


class Memory:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.world: dict = {"t": 0.0, "physics": None, "gravity": None, "objects": {}}
        self.task: dict = {"command": None, "status": "idle", "plan": [], "current": None,
                           "completed": [], "next": [], "replans": []}
        self.failures: list[dict] = []
        self.lessons: list[str] = []
        self.events: list[dict] = []
        self._ids = 0

    # ---------- task state ----------
    @property
    def plan(self) -> list[dict]:
        return self.task["plan"]

    @property
    def command(self):
        return self.task["command"]

    def _new_step(self, s: dict) -> dict:
        self._ids += 1
        return {"id": self._ids, "skill": s["skill"], "args": dict(s.get("args", {})), "status": "todo",
                "attempts": 0, "reason": ""}

    def start_task(self, command: str, plan: list[dict]):
        self.task = {"command": command, "status": "running", "plan": [self._new_step(s) for s in plan],
                     "current": None, "completed": [], "next": [], "replans": [], "started_t": self.world["t"]}
        self.failures = []
        self._refresh_task()
        self.log("task_started", command=command, steps=len(plan))

    def next_step(self):
        s = next((s for s in self.plan if s["status"] in ("todo", "running")), None)
        if s is not None and s["status"] == "todo":
            s["status"] = "running"
            s["attempts"] += 1
            self.task["current"] = s["id"]
        elif s is not None:
            s["attempts"] += 1
        self._refresh_task()
        return s

    def mark(self, step, status, reason=""):
        step["status"], step["reason"] = status, reason
        step["t"] = self.world["t"]
        if status in ("done", "failed", "skipped") and self.task.get("current") == step["id"]:
            self.task["current"] = None
        self.log(f"step_{status}", step=step["id"], skill=step["skill"], reason=reason)
        self._refresh_task()

    def replan(self, new_steps: list[dict], reason: str, keep_done: bool = True):
        """Replace everything not yet done with new_steps (e.g. from the LLM brain)."""
        old = [self._brief(s) for s in self.plan if s["status"] not in ("done",)]
        kept = [s for s in self.plan if s["status"] == "done"] if keep_done else []
        for s in self.plan:
            if s["status"] in ("todo", "running"):
                s["status"] = "dropped"
        self.task["plan"] = kept + [self._new_step(s) for s in new_steps]
        self.task["current"] = None
        self.task["replans"].append({"t": self.world["t"], "reason": reason, "old": old,
                                     "new": [self._brief(s) for s in new_steps]})
        self.log("replanned", reason=reason, steps=len(new_steps))
        self._refresh_task()

    def finish_task(self, status: str):
        self.task["status"] = status
        self.log("task_" + status)

    def _brief(self, s):
        a = s.get("args", {})
        return s["skill"] + (f"({', '.join(f'{k}={v}' for k, v in a.items())})" if a else "")

    def _refresh_task(self):
        p = self.plan
        self.task["completed"] = [self._brief(s) for s in p if s["status"] == "done"]
        self.task["next"] = [self._brief(s) for s in p if s["status"] in ("todo", "running")]
        if p and all(s["status"] in ("done", "failed", "skipped") for s in p) and self.task["status"] == "running":
            self.task["status"] = "done" if all(s["status"] == "done" for s in p) else "failed"

    # ---------- world state ----------
    def update_world(self, obs: dict, t: float | None = None, sim=None):
        """obs: perception output {name: ObjState}. Objects not in obs keep their last entry."""
        if t is None:
            t = max((float(getattr(o, "last_seen", 0)) for o in obs.values()), default=self.world["t"])
        self.world["t"] = round(float(t), 3)
        if sim is not None:
            self.world["physics"], self.world["gravity"] = sim.physics, _r(sim.g_vec, 2)
        objs = self.world["objects"]
        for name, o in obs.items():
            prev = objs.get(name, {})
            speed = float(np.linalg.norm(o.vel))
            moving = speed > MOVING_M_S
            entry = {
                "pos": _r(o.pos), "vel": _r(o.vel), "speed": round(speed, 4),
                "depth_m": dict(getattr(o, "depth", {}) or {}), "seen_by": list(getattr(o, "cams", []) or []),
                "status": getattr(o, "status", "seen"), "motion": getattr(o, "mode", "supported"),
                "moving": moving, "in_slot": o.in_slot, "conf": o.conf, "last_seen": round(float(o.last_seen), 3),
                "predicted": list(getattr(o, "predictions", []) or []),
                "home": prev.get("home", _r(o.pos)),   # where we first saw it
            }
            if prev:
                if moving != prev.get("moving"):
                    self.log("started_moving" if moving else "came_to_rest", obj=name, pos=entry["pos"])
                if entry["status"] != prev.get("status") and entry["status"] in ("lost", "held", "occluded") or \
                        (prev.get("status") in ("lost", "occluded") and entry["status"] == "seen"):
                    self.log(f"obj_{entry['status']}", obj=name, pos=entry["pos"])
                if entry["in_slot"] != prev.get("in_slot"):
                    self.log("seated" if entry["in_slot"] else "unseated", obj=name, slot=entry["in_slot"] or prev.get("in_slot"))
            objs[name] = entry

    def where_is(self, name: str):
        o = self.world["objects"].get(name)
        return None if o is None else o["pos"]

    def predicted(self, name: str, in_s: float):
        o = self.world["objects"].get(name, {})
        return next((p["pos"] for p in o.get("predicted", []) if abs(p["in_s"] - in_s) < 1e-6), None)

    # ---------- log, lessons, IO ----------
    def log(self, kind: str, **kw):
        self.events.append({"t": self.world["t"], "event": kind, **kw})
        del self.events[:-MAX_EVENTS]

    def add_lesson(self, text: str):
        if text not in self.lessons:
            self.lessons.append(text)

    def snapshot(self) -> dict:
        return copy.deepcopy({"world": self.world, "task": self.task, "failures": self.failures,
                              "lessons": self.lessons, "events": self.events[-30:]})

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.snapshot(), indent=1))

    @classmethod
    def load(cls, path) -> "Memory":
        d = json.loads(Path(path).read_text())
        m = cls()
        m.world, m.task, m.failures, m.lessons, m.events = d["world"], d["task"], d["failures"], d["lessons"], d["events"]
        m._ids = max((s["id"] for s in m.plan), default=0)
        return m

    def for_llm(self) -> str:
        """Compact text for a planner prompt: objects, task progress, failures, lessons."""
        lines = [f"t={self.world['t']}s physics={self.world['physics']}"]
        for n, o in self.world["objects"].items():
            p = o["predicted"][-1]["pos"] if o["predicted"] else o["pos"]
            lines.append(f"- {n}: at {o['pos']} {o['status']}, {o['motion']}, speed {o['speed']} m/s"
                         + (f", in {o['in_slot']}" if o["in_slot"] else "") + f", in {o['predicted'][-1]['in_s'] if o['predicted'] else 0}s -> {p}")
        lines.append(f"task: {self.command} [{self.task['status']}] done={self.task['completed']} next={self.task['next']}")
        if self.failures:
            lines.append(f"failures: {self.failures[-5:]}")
        if self.lessons:
            lines.append(f"lessons: {self.lessons}")
        return "\n".join(lines)


