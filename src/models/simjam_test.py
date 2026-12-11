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
    {"command": "mission", "physics": "earth", "robot": "panda"}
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
from rover.runner import DEFAULTS, run_episode, run_grid, run_mission  # noqa: E402
from rover.sim.env import SIM  # noqa: E402

LOGGER = getLogger(__name__)
KEYS = ("robot", "policy", "physics", "jolt", "seed", "memory", "parts", "rescue", "perception", "randomize")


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
        if "physics" in a and a["physics"] not in ("earth", "moon", "space"):
            raise ValueError("physics must be earth, moon or space")
        return [], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        a = struct_to_dict(config.attributes)
        self.cfg = {**DEFAULTS, **{k: a[k] for k in KEYS if k in a}}
        self.realtime = bool(a.get("realtime", True))
        self.busy = getattr(self, "busy", None) or asyncio.Lock()  # one run at a time: they share the simulator
        self.grid_robots = list(a.get("grid_robots", robots.available()))
        self.grid_physics = list(a.get("grid_physics", ["earth", "space"]))

    async def reset(self) -> dict:
        c = self.cfg
        await asyncio.to_thread(SIM.reset, int(c["seed"]), c["physics"], c["robot"], None, bool(c.get("randomize", False)))
        self.last_result = None
        return {"reset": True}

    async def run_task(self, overrides: dict) -> dict:
        c = {**self.cfg, **{k: overrides[k] for k in KEYS if k in overrides}}
        SIM.realtime = bool(overrides.get("realtime", self.realtime))
        if overrides.get("grid"):
            return await asyncio.to_thread(run_grid, self.grid_robots, self.grid_physics,
                                           **{k: v for k, v in c.items() if k not in ("robot", "physics")})
        if overrides.get("command") == "mission":
            c.pop("command", None)
            c["parts"] = overrides.get("parts")  # None: the mission's own list for this world
            r = await asyncio.to_thread(run_mission, None, **c)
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
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs):
        cmd = command.get("command")
        if cmd == "reset":
            async with self.busy:
                return await self.reset()
        if cmd in ("run", "mission"):
            async with self.busy:
                return await self.run(dict(command))
        if cmd == "status":
            return await self.status()
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run, mission or status.")
