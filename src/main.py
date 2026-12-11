import asyncio
import os
import sys

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without a screen

from viam.module.module import Module

from models.scene_cam import SceneCam  # noqa: F401
from models.simjam_test import SimJamTest  # noqa: F401

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
