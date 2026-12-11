"""Robot configs: one YAML per arm. Adding a robot = adding a YAML file, nothing else.

The rest of the code only sees: arm joint/actuator names (prefixed "robot/"),
a TCP site called "robot/tcp", a gripper actuator, and the home pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import yaml

from rover.sim.fetch_assets import fetch_model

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


def _load(path: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(fetch_model(path)))
    for key in list(spec.keys):
        spec.delete(key)
    for body in spec.bodies[1:]:
        body.gravcomp = 1  # real arms hold themselves up in any gravity
    return spec


def attach(scene: mujoco.MjSpec, robot: RobotSpec) -> None:
    """Attach the robot (and its gripper) to the scene's robot_base site, and add robot/tcp."""
    c = robot.raw
    arm = _load(c["description"])
    k = float(c.get("gripper_strength", 1))
    if k != 1:
        act = arm.actuator(c["gripper_actuator"])
        act.gainprm[0] *= k
        act.biasprm[1] *= k
        act.biasprm[2] *= k ** 0.5
        squeeze = float(c.get("gripper_squeeze_n", 0))  # constant closing force, so thin parts are held too
        act.biasprm[0] -= squeeze
        act.gainprm[0] += squeeze / float(c["gripper_open"])  # still opens fully
    if c.get("gripper", "built_in") != "built_in":
        grip = _load(c["gripper"])
        mount = arm.site(c["gripper_mount_site"])
        mount.attach_body(grip.worldbody.first_body(), "gripper/", "")
    if "tcp_body" in c:
        hand = arm.body(c["tcp_body"])
        hand.add_site(name="tcp", pos=c.get("tcp_offset_m", [0, 0, 0]), size=[0.005] * 3)
    else:
        tcp = arm.site(c["tcp_site"])
        hand = tcp.parent
        hand.add_site(name="tcp", pos=tcp.pos, quat=tcp.quat, size=[0.005] * 3)
    hand.add_camera(name="wrist_cam", pos=[0.07, 0, 0.02], quat=[0, 0.7071, 0.7071, 0], fovy=60)
    frame = scene.worldbody.add_frame(pos=scene.site("robot_base").pos + c.get("base_pos_m", [0, 0, 0]))
    frame.attach_body(arm.worldbody.first_body(), PREFIX, "")
