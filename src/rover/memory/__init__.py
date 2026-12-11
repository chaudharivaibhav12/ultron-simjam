"""Stream C (later). Minimal memory: world snapshot + plan progress + failures."""
from __future__ import annotations


class Memory:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.world: dict = {"objects": {}}
        self.plan: list[dict] = []
        self.failures: list[dict] = []
        self.lessons: list[str] = []

    def start_task(self, command: str, plan: list[dict]):
        self.command, self.plan, self.failures = command, [dict(s, status="todo") for s in plan], []

    def next_step(self):
        return next((s for s in self.plan if s["status"] == "todo"), None)

    def update_world(self, obs):
        self.world["objects"] = {k: {"pos": v.pos.tolist(), "vel": v.vel.tolist(), "in_slot": v.in_slot} for k, v in obs.items()}

    def mark(self, step, status, reason=""):
        step["status"], step["reason"] = status, reason
