# gravity-swap: plan

**One brain, two worlds, many robots.** The same repair command runs on different robot arms,
with different policies, on Earth and in zero-g, and every run ends in PASS or FAIL.

## What I'm working on (Vedant)

The robots x policies x physics layer, so any arm and any policy can be tested in either world.

- **Robots are YAML files** in `src/rover/robots/`. Today: `panda` (Franka, MuJoCo Menagerie) and
  `ur5e` (UR5e + Robotiq 2F-85). Adding a robot = adding one YAML, no code.
  The robot is attached to the scene at the `robot_base` site, and the code only ever drives a
  site called `robot/tcp` plus a gripper actuator, so skills work on every arm.
- **Policies** sit behind one interface: every policy offers the same 5 skills
  (`pick_place`, `catch_midair`, `screw`, `open_lid`, `close_lid`), each
  `skill(sim, world, **args) -> SkillResult`.
  - `fake`: teleports parts into place, to check wiring before IK works.
  - `scripted`: IK on any robot.
  - `octo`: pretrained-policy slot (stretch), to show an Earth-trained policy failing in zero-g.
- **Physics**: `earth`, `moon`, `space` (gravity off for loose parts, slight drift, thruster jolt).
- **The grid**: `python demo.py --robots panda,ur5e --physics earth,space --policy scripted`
  prints one PASS/FAIL row per robot and world.

## What needs to be worked on

- **The scene** (`assets/rover_bench.xml`): bench, rover, slots, loose parts, cameras, following
  the scene contract below. A placeholder is already there so the code runs; replace it and keep the names.
- **Space effects** (`src/rover/sim/space_physics.py`): drift and jolt work in a basic form; still
  needed are tuning, bouncy contacts and the magnetic tray.
- **Lid, screws and catching a floating part** (stretch): the lid hinge and screw holes in the
  scene, then the `open_lid`, `close_lid`, `screw` and `catch_midair` skills.
- **Perception** (`src/rover/perception/`): today it reads true poses from the sim. Swap in
  segmentation + depth + tracking with the same outputs.
- **Memory and the brain** (`src/rover/memory/`, `src/rover/brain/`): today a fixed rule plan.
  The LLM planner, replanning and lessons from the team spec go here, and must stay optional
  (no API key needed to run).

## Scene contract (please keep these names)

| Name | Kind | Notes |
| --- | --- | --- |
| `robot_base` | site | Where the arm is bolted on, on the bench top. No robot inside the XML. |
| `workbench`, `rover`, `tool_tray` | fixed bodies | Bench top at z = 0.40 m |
| `slot_battery`, `slot_antenna`, `slot_sensor`, `slot_wheel` | sites | At each slot's mouth; add `<name>_bottom` for depth checks |
| `tray` | site | Where loose parts start and return |
| `battery`, `antenna`, `sensor_cube`, `spare_wheel` | free bodies | `<freejoint/>`, sizes and masses from the team spec |
| `screw_1..3`, `hole_screw_1..3` | free bodies / sites | Stretch |
| `lid`, `lid_hinge`, `lid_handle` | body / hinge / site | Stretch |
| `front_cam`, `wrist_cam`, `overview_cam`, `top_cam` (ceiling), `side_cam` | cameras | `overview_cam` is the demo view |

Rules:
- Keep `<option ... integrator="implicitfast" cone="elliptic" impratio="10"/>`.
- Every part must be reachable from `robot_base`: roughly 0.25 to 0.65 m away, in front of it.
- Give loose parts some grip: `friction="1.5 0.05 0.001" condim="4"` (they slip out of the gripper otherwise).
- Low-poly meshes only; primitives are best. No large meshes in git.
- Earth must work with every Space effect off (our fallback).
- Gravity is read from `sim.g_vec`, never from the XML.

Sim interface (`src/rover/sim/env.py`, working today): `Sim.reset(seed, physics, robot)`,
`step(action)`, `jolt()`, `render(cam)`, `g_vec`, `tcp_pose()`, `true_pose(obj)`.

## Run it locally

```
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python demo.py --list
python demo.py --policy fake                                   # wiring check, should PASS
python demo.py --robots panda,ur5e --physics earth,space        # the grid (scripted)
```
The first run downloads MuJoCo Menagerie (about 1 minute).

## Milestones

| By | What works |
| --- | --- |
| 12:00 | Real scene with bench, rover, slots, 4 parts and cameras |
| 1:30 | Grid runs on the real scene; space effects tuned |
| 2:30 | Scripted pick_place passes on both arms, Earth and Space |
| 3:30 | Code freeze; stretch items only if done |

Cut order if late: octo, screws, lid, catch. Never cut: Earth vs Space on two robots, `demo.py` printing PASS/FAIL.

## How we work

- Branch per person, small PRs into `main`. Pull before push.
- Never commit API keys (`.env` is gitignored).
