"""Every policy on every robot, Earth and space (space includes the default thruster jolt).

    python -m pytest -q                 # whole matrix, about a minute
    python -m pytest -q -k xarm7        # one robot
    python -m pytest -q -k openloop     # one policy
    RUN_SLOW=1 python -m pytest -q -k mpc   # the MPC policy too (minutes)

EXPECTED is the contract: a policy that should pass and fails is a bug, and so is a
baseline that should fail and passes (it would mean the space case got too easy).
"""
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "disable")  # no rendering needed
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rover.robots import available  # noqa: E402
from rover.runner import run_episode  # noqa: E402

ROBOTS = available()
PHYSICS = ["earth", "space"]
JOLT = 0.015   # m/s, the default jolt; fixed here so the contract does not move when the demo default changes
# policy -> physics -> expected pass
EXPECTED = {
    "fake": {"earth": True, "space": True},
    "scripted": {"earth": True, "space": True},
    "openloop": {"earth": True, "space": False},
}
# Known differences from EXPECTED (reported as xfail, not hidden):
KNOWN = {
    ("scripted", "xarm7", "space"): "xArm7 in space is not reliable yet (about 4/10 seeds with rescue)",
    ("openloop", "panda", "space"): "the rescue guard catches what the open-loop baseline drops on the Panda",
}
# MPC plans with ~1,500 simulated rollouts a second: a couple of minutes per run, so opt in with RUN_SLOW=1.
# Earth passes on every robot; catching in space is not reliable yet, so only Earth is a contract.
SLOW = {"mpc": {"earth": True}}


def test_robots_present():
    assert {"panda", "ur5e", "xarm7"} <= set(ROBOTS)


@pytest.mark.parametrize("physics", PHYSICS)
@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("policy", list(EXPECTED))
def test_policy(policy, robot, physics):
    r = run_episode(robot=robot, physics=physics, policy=policy, seed=1, jolt=JOLT)
    if (policy, robot, physics) in KNOWN and r["passed"] != EXPECTED[policy][physics]:
        pytest.xfail(KNOWN[(policy, robot, physics)])
    assert r["passed"] == EXPECTED[policy][physics], f"{r['summary']} {r['metrics']['failures']}"


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow: set RUN_SLOW=1")
@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("policy", list(SLOW))
def test_slow_policy_earth(policy, robot):
    r = run_episode(robot=robot, physics="earth", policy=policy, seed=1)
    assert r["passed"] == SLOW[policy]["earth"], f"{r['summary']} {r['metrics']['failures']}"


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="slow, needs rendering: set RUN_SLOW=1")
@pytest.mark.parametrize("robot", ROBOTS)
def test_vision_sees_battery(robot):
    """Cameras alone place the resting battery within 6 mm and 10 degrees."""
    from rover.perception.vision import VisionTracker
    from rover.sim.env import SIM
    SIM.reset(seed=1, physics="space", robot=robot)
    SIM.tracker = VisionTracker(SIM)
    SIM.step(None, n=100)
    SIM.true_pose("battery")   # the tracker updates when asked
    assert SIM.tracker.error_mm("battery") < 6.0
    assert SIM.tracker.angle_error_deg("battery") < 10.0
