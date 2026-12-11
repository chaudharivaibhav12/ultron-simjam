"""The simjam-test service: reset the scene, run the repair once, report PASS/FAIL.

Attributes (all optional) choose robot, policy and physics; any of them can be overridden per run:
    {"command": "run"}
    {"command": "run", "robot": "ur5e", "physics": "earth"}
    {"command": "run", "robot": "xarm7", "policy": "openloop"}   # the hardcoded baseline: FAILs in space
    {"command": "run", "perception": "vision"}   # policies see only the cameras (experimental)
    {"command": "run", "jolt": 0.3}        # a kick too hard to catch: should FAIL
    {"command": "run", "realtime": false}   # as fast as possible, instead of at watchable speed
    {"command": "run", "grid": true}          # every robot x physics in "grid_robots"/"grid_physics"
    {"command": "run", "randomize": true, "seed": 4}   # move and turn every part a little, per seed

The long-horizon mission (battery, then the loose parts, keeping everything within reach), PASS/FAIL per stage:
    {"command": "mission"}
    {"command": "mission", "scenario": "sabotage", "robot": "panda", "policy": "mpc", "perception": "vision"}
    {"command": "options"}                    # every choice, for building a UI's dropdowns
    {"command": "status"}                     # during a mission: stages finished so far
    {"command": "reset"}                      # back to the start, same layout for the same seed
"""

import asyncio
import os
import sys
import time
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rover import robots, skills  # noqa: E402
from rover.runner import DEFAULTS, SCENARIOS, run_episode, run_grid, run_mission  # noqa: E402
from rover.sim.env import SIM  # noqa: E402

LOGGER = getLogger(__name__)
KEYS = ("robot", "policy", "physics", "jolt", "seed", "memory", "parts", "rescue", "perception", "randomize",
        "jeopardize", "jolt_each", "storm")
WORLDS = ["earth", "moon", "space"]
PERCEPTION = ["vision", "truth"]


class SimJamTest(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "gravity-swap"), "simjam-test")

    cfg: dict = {}
    last_result: Optional[dict] = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        a = struct_to_dict(config.attributes)
        if "robot" in a and a["robot"] not in robots.available():
            raise ValueError(f"robot must be one of {robots.available()}")
        if "policy" in a and a["policy"] not in skills.POLICIES:
            raise ValueError(f"policy must be one of {skills.POLICIES}")
        if "perception" in a and a["perception"] not in ("truth", "vision"):
            raise ValueError("perception must be truth or vision")
        if "physics" in a and a["physics"] not in WORLDS:
            raise ValueError("physics must be earth, moon or space")
        if "scenario" in a and a["scenario"] not in SCENARIOS:
            raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
        return [], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        a = struct_to_dict(config.attributes)
        self.attrs = {k: a[k] for k in KEYS if k in a}  # only what the config sets explicitly
        self.cfg = {**DEFAULTS, **self.attrs}
        self.scenario = a.get("scenario", "repair")
        self.live: dict = {"running": False}
        self.realtime = bool(a.get("realtime", True))
        self.busy = getattr(self, "busy", None) or asyncio.Lock()  # one run at a time: they share the simulator
        self.grid_robots = list(a.get("grid_robots", robots.available()))
        self.grid_physics = list(a.get("grid_physics", ["earth", "space"]))

    async def reset(self, overrides: Optional[dict] = None) -> dict:
        c = {**self.cfg, **{k: v for k, v in (overrides or {}).items() if k in KEYS}}
        await asyncio.to_thread(SIM.reset, int(c["seed"]), c["physics"], c["robot"], None, bool(c.get("randomize", False)))
        self.last_result = None
        return {"reset": True, "robot": c["robot"], "physics": c["physics"], "seed": int(c["seed"]),
                "randomize": bool(c.get("randomize", False))}

    @staticmethod
    def options() -> dict:
        """Everything a UI needs to build its dropdowns."""
        return {
            "commands": ["options", "reset", "run", "mission", "status"],
            "robot": robots.available(),
            "policy": [p for p in skills.POLICIES if p != "octo"],
            "physics": WORLDS,
            "perception": PERCEPTION,
            "scenario": [{"name": k, "about": v["about"]} for k, v in SCENARIOS.items()],
            "parts": ["battery", "sensor_cube", "antenna", "spare_wheel"],
            "defaults": {"robot": DEFAULTS["robot"], "policy": DEFAULTS["policy"], "physics": DEFAULTS["physics"],
                         "perception": DEFAULTS["perception"], "scenario": "repair", "seed": 1, "jolt": DEFAULTS["jolt"],
                         "randomize": False, "jeopardize": 0.0, "rescue": True, "realtime": True},
            "ranges": {"seed": [1, 1000], "jolt": [0.0, 0.1], "jeopardize": [0.0, 1.0]},
        }

    async def run_task(self, overrides: dict) -> dict:
        c = {**self.cfg, **{k: overrides[k] for k in KEYS if k in overrides}}
        SIM.realtime = bool(overrides.get("realtime", self.realtime))
        if overrides.get("grid"):
            return await asyncio.to_thread(run_grid, self.grid_robots, self.grid_physics,
                                           **{k: v for k, v in c.items() if k not in ("robot", "physics")})
        if overrides.get("command") == "mission":
            scenario = overrides.get("scenario", self.scenario)
            if scenario not in SCENARIOS:
                raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
            # only options set explicitly (config or this command): the scenario decides the rest
            explicit = {**self.attrs, **{k: overrides[k] for k in KEYS if k in overrides}}
            if "parts" not in overrides:
                explicit.pop("parts", None)
            self.live = {"running": True, "scenario": scenario, "stages": [], "events": []}

            def on_stage(st):
                (self.live["events"] if "event" in st else self.live["stages"]).append(st)
            r = await asyncio.to_thread(run_mission, on_stage, scenario, **explicit)
            self.live["running"] = False
            r["scenario"] = scenario
            st = r["metrics"].get("stages", [])
            r["summary"] = ("MISSION " + ("PASS" if r["passed"] else "FAIL") + f": {sum(x['passed'] for x in st)}/{len(st)} stages | "
                            + " | ".join(f"{'PASS' if x['passed'] else 'FAIL'} {x['stage']}" for x in st))
        else:
            r = await asyncio.to_thread(run_episode, **c)
        r.pop("config", None)
        return r

    async def run(self, overrides: dict) -> dict:
        start = time.monotonic()
        try:
            result = await self.run_task(overrides)
        except Exception as e:
            LOGGER.exception("run_task failed")
            result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        return result

    async def status(self) -> dict:
        """While a mission runs: the stages finished so far. Otherwise: the last result."""
        if self.live.get("running"):
            done = self.live["stages"]
            return {"running": True, "passed": None, "scenario": self.live["scenario"],
                    "summary": f"running: {len(done)} stages done", "stages": done, "events": self.live["events"],
                    "sim_time_s": round(SIM.time, 1), "state": SIM.hud.get("state"), "step": SIM.hud.get("step")}
        return {"running": False, **(self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}})}

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs):
        cmd = command.get("command")
        if cmd == "options":
            return self.options()
        if cmd == "reset":
            async with self.busy:
                return await self.reset(dict(command))
        if cmd in ("run", "mission"):
            async with self.busy:
                return await self.run(dict(command))
        if cmd == "status":
            return await self.status()
        raise ValueError(f"Unknown command {cmd!r}. Use options, reset, run, mission or status.")
