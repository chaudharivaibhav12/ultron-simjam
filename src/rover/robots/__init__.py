"""Robot configs: one YAML per arm. Adding a robot = adding a YAML file, nothing else.

The rest of the code only sees: arm joint/actuator names (prefixed "robot/"),
a TCP site called "robot/tcp", a gripper actuator, and the home pose.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import yaml

HERE = Path(__file__).resolve().parent
PREFIX = "robot/"


@dataclass
class RobotSpec:
    name: str
    arm_joints: list[str]
    arm_actuators: list[str]
    gripper_actuator: str
    gripper_open: float
    gripper_closed: float
    home_rad: list[float]
    raw: dict = field(default_factory=dict)


def available() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.yaml"))


def load(name: str) -> RobotSpec:
    path = HERE / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"unknown robot {name!r}; choose one of {available()}")
    c = yaml.safe_load(path.read_text())
    p = lambda xs: [PREFIX + x for x in xs]  # noqa: E731
    return RobotSpec(
        name=c["name"],
        arm_joints=p(c["arm_joints"]),
        arm_actuators=p(c["arm_actuators"]),
        gripper_actuator=PREFIX + c["gripper_actuator"],
        gripper_open=float(c["gripper_open"]),
        gripper_closed=float(c["gripper_closed"]),
        home_rad=list(c["home_rad"]),
        raw=c,
    )


def _mjcf_path(description: str) -> str:
    # "robot_descriptions.panda_mj_description" -> its MJCF_PATH (clones Menagerie once, ~1 min)
    return importlib.import_module(description).MJCF_PATH


def attach(scene: mujoco.MjSpec, robot: RobotSpec) -> None:
    """Attach the robot (and its gripper) to the scene's robot_base site, and add robot/tcp."""
    c = robot.raw
    arm = mujoco.MjSpec.from_file(_mjcf_path(c["description"]))
    if c.get("gripper", "built_in") != "built_in":
        grip = mujoco.MjSpec.from_file(_mjcf_path(c["gripper"]))
        mount = arm.site(c["gripper_mount_site"])
        mount.attach_body(grip.worldbody.first_body(), "gripper/", "")
    if "tcp_body" in c:
        arm.body(c["tcp_body"]).add_site(name="tcp", pos=c.get("tcp_offset_m", [0, 0, 0]), size=[0.005] * 3)
    else:
        tcp = arm.site(c["tcp_site"])
        tcp.parent.add_site(name="tcp", pos=tcp.pos, quat=tcp.quat, size=[0.005] * 3)
    frame = scene.worldbody.add_frame(pos=scene.site("robot_base").pos + c.get("base_pos_m", [0, 0, 0]))
    frame.attach_body(arm.worldbody.first_body(), PREFIX, "")
