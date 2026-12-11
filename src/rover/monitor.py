"""Scene monitor: the cameras (YOLO + depth) watch every part, and memory's task list follows the scene.

- A task "put X in its slot" is marked done by the brain once the robot finishes it and the cameras see X seated.
- The monitor keeps watching. If a done part leaves its slot (knocked out, a jolt, drift), it reopens that task
  in memory, so the robot picks it up again as its next task.
- A part must be SEEN out of its slot for a few camera frames in a row before we believe it (no flicker;
  a part YOLO simply can't see right now does not reopen anything).
"""
from __future__ import annotations

from rover import perception

OUT_FRAMES = 3   # camera frames in a row a part must be seen out of its slot before its task reopens
MAX_REDOS = 2    # how many times one part's task may be reopened
LIVE_FILE = "out/live_memory.json"  # memory, rewritten every second while the mission runs


class SceneMonitor:
    def __init__(self, mem, on_reopen=None):
        self.mem = mem
        self.on_reopen = on_reopen            # called as on_reopen(step, message), to show it in the mission log
        self.out_count: dict[str, int] = {}   # part -> frames in a row seen out of its slot
        self.redos: dict[str, int] = {}       # part -> times its task was reopened
        self.saved_at = -1.0                  # sim time memory was last written to LIVE_FILE

    def on_frame(self, obs: dict, t: float, sim=None, frames_needed: int = OUT_FRAMES):
        """Call with each new perception result. Updates memory's world, then checks every done task."""
        self.mem.update_world(obs, t, sim)
        if t - self.saved_at >= 1.0:          # write memory to disk once a second, to watch it change live
            self.mem.save(LIVE_FILE)
            self.saved_at = t
        for step in self.done_place_steps():
            part = step["args"]["obj"]
            seen = part in obs and obs[part].status == "seen"
            if perception.is_in_slot(obs, part) or not seen:   # only a part we actually SEE out of its slot counts
                self.out_count[part] = 0
                continue
            self.out_count[part] = self.out_count.get(part, 0) + 1
            if self.out_count[part] >= frames_needed:
                self.reopen(step, part)

    def done_place_steps(self):
        return [s for s in self.mem.plan if s["status"] == "done" and s["skill"] == "pick_place"]

    def reopen(self, step: dict, part: str):
        if self.redos.get(part, 0) >= MAX_REDOS:
            return
        self.redos[part] = self.redos.get(part, 0) + 1
        self.out_count[part] = 0
        step["status"], step["redo"] = "todo", self.redos[part]
        where = self.mem.world["objects"].get(part, {}).get("pos")
        self.mem.log("task_reopened", step=step["id"], obj=part, seen_at=where,
                     reason=f"cameras see {part} out of its slot")
        self.mem._refresh_task()
        if self.on_reopen:
            self.on_reopen(step, f"cameras: {part.replace('_', ' ')} is out of its slot, task reopened in memory")
