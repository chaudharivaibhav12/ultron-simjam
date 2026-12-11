# Gravity Swap: fixing a rover in zero gravity

A robot arm repairs a rover on a space station workbench. It replaces the battery, then puts the loose parts
(sensor cube, antenna, spare wheel) back in their docks. Halfway through, a thruster jolt sends parts drifting, so
the arm has to catch them in mid-air and keep anything from floating out of reach. The same task runs on Earth, the
Moon and in space, on three different robot arms, with several control policies. Each stage of the mission prints
**PASS** or **FAIL**, judged from the simulator's ground truth.

- Simulator: MuJoCo 4.1 on a laptop (Linux or macOS)
- Module: `hackathons:gravity-swap` (a `simjam-test` generic service and `scene-cam` cameras)
- Robots: Franka Panda, UR5e + Robotiq 2F-85, UFactory xArm7 (MuJoCo Menagerie)
- Team: ultron
- Video: TODO

## Quick start (no Viam needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reset.py                       # reset the scene and print the starting layout
python mission.py                     # the full mission, PASS/FAIL per stage (cameras only)
```

The first run downloads the robot models (about 30 s). Example output:

```
MISSION  scripted on xarm7, space, truth, seed 1
  [PASS] t= 17.7s  Replace the battery                  seated
  [ !! ] t= 17.7s  battery knocked out of its slot, drifting      (with --jeopardize)
  [PASS] t= 23.6s  Replace the battery (again)          seated
  [PASS] t= 31.8s  Put the sensor cube back             seated
  [PASS] t= 45.8s  Put the antenna back                 seated
  [PASS] t= 49.3s  Keep every part within reach         nothing lost (1 rescues)
  [PASS] t= 49.3s  Everything still in place at the end 3/3 parts in place
MISSION PASS: 6/6 stages
```

## The mission

| Stage | PASS when |
| --- | --- |
| Replace the battery | the battery is in its slot within 8 mm and its magnet has latched |
| Put the sensor cube back | the cube is docked within 3 cm of its spot |
| Put the antenna back (space) or spare wheel (Earth/Moon) | docked within 3 cm of its spot |
| Keep every part within reach (space only) | no part ever drifted past the outer sphere (45 cm) |
| Everything still in place at the end | every part is still in its slot after a 30 s watch |

The brain (`src/rover/brain/loop.py`) plans the steps, runs a skill for each, checks the result, and retries.
Task memory (`src/rover/memory/`) records what is done. Before each new step the brain checks that every finished
step is *still* true. If a part was knocked out, it puts that part back first (see `--jeopardize`).

In space, a guard (`src/rover/guard.py`) watches three spheres around the rover. If a part is about to drift out of
reach, it interrupts the current step, catches the part, parks it near the rover, and resumes.

## Options

| Flag (mission.py and demo.py) | What it does |
| --- | --- |
| `--robot panda\|ur5e\|xarm7` | which arm |
| `--physics earth\|moon\|space` | gravity, and in space a thruster jolt plus cabin air drag |
| `--policy scripted\|mpc\|openloop\|fake` | how the arm decides what to do (below) |
| `--perception vision\|truth` | `vision`: the robot only sees through the cameras. `truth`: exact positions, as a ceiling |
| `--jeopardize [p]` | after a part is fitted, knock it out again (chance p, default 1); the robot must notice and redo it |
| `--randomize` | move and turn every part a few cm, differently for each seed |
| `--seeds N` | run N seeds and report how many passed |
| `--jolt 0.04` | stronger thruster kick (m/s, space) |
| `--no-rescue` | turn the guard off, to compare |
| `--video out.mp4` | record the run |
| `--scenario repair\|overhaul\|sabotage\|debris` | which long-horizon mission (`python mission.py --list` describes them) |
| `--robots panda,ur5e,xarm7` | run every arm and print a pass-rate table |
| `--view` | afterwards, replay the run in MuJoCo's 3D viewer (on macOS use `mjpython mission.py --view`) |

`demo.py` runs the battery task alone, and runs grids such as `python demo.py --robots panda,ur5e,xarm7 --physics earth,space`.
`mjpython scripts/watch.py --physics space` shows a run live in the 3D viewer, with tracked and predicted positions.

## Policies

| Policy | How it works | What to expect |
| --- | --- | --- |
| `scripted` | closed loop: tracks the part, matches its speed, grabs it, then seats it using the arm's own joint readings | reliable on Earth; good in space |
| `mpc` | sampling MPC (MPPI). Every 40 ms it simulates 48 candidate arm motions 0.4 s ahead, with MuJoCo physics as its world model, and runs the first step of the weighted best. No training, no weights | passes in space with exact positions; with cameras only it catches the battery but seats it less precisely |
| `openloop` | looks once, then reaches for where the part *was* | the FAIL baseline: works on Earth, misses drifting parts in space |
| `fake` | teleports parts, to test the harness | always passes |

## Perception (cameras only)

With `--perception vision` (the default for mission.py) no policy reads the simulator's positions. Three RGB-D
cameras (`top_cam`, `side_cam`, `front_cam`) feed a segmentation detector and a Kalman tracker for position and
velocity (`src/rover/perception/`). A box fit against the depth points gives orientation
(`src/rover/perception/vision.py`). Policies read parts only through `sim.true_pose()`, which in vision mode
returns these estimates. Only the referee that prints PASS/FAIL uses the ground truth.

## Run it on Viam

1. Create a machine in the Viam app. In CONFIGURE, JSON view, paste [`machine-configs/gravity-swap.json`](machine-configs/gravity-swap.json) and save.
2. Install viam-server on the laptop and start it. LOGS shows the `hackathons:gravity-swap` module starting. The first start takes a minute while it downloads the robot models.
3. `scene-cam` shows the workbench live; `top-cam` and `side-cam` are the robot's tracking cameras.

Send these to the `simjam-test` service (CONFIGURE tab, the service's DoCommand box):

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true}`: back to the start, same layout for the same seed |
| `{"command": "mission"}` | `{"passed": ..., "summary": "MISSION PASS: 5/5 stages \| PASS Replace the battery \| ...", "metrics": {"stages": [...]}}` |
| `{"command": "mission", "jeopardize": 1, "perception": "vision"}` | the mission with parts knocked out again, cameras only |
| `{"command": "run"}` | the battery task alone |
| `{"command": "run", "grid": true}` | every robot × world |
| `{"command": "options"}` | every valid choice, for a UI's dropdowns |
| `{"command": "mission", "scenario": "sabotage"}` | one of the four long-horizon missions: repair, overhaul, sabotage, debris |
| `{"command": "status"}` | during a mission: the stages done so far; afterwards: the last result |

Building a UI on top of this? See [`docs/UI_COMMANDS.md`](docs/UI_COMMANDS.md): `{"command": "options"}` lists every choice, and `status` reports stages live during a mission.

Any option above can be added as a key: `robot`, `policy`, `physics`, `perception`, `jolt`, `seed`, `randomize`,
`rescue`, `jeopardize`.

## How the code is laid out

```
mission.py, reset.py, demo.py     command-line entry points
src/models/                       the Viam module: simjam-test service, scene-cam camera
src/rover/runner.py               one episode / mission, and the referee
src/rover/brain/loop.py           plan -> skill -> check -> retry -> re-check finished steps
src/rover/memory/                 world + task memory (what is where, what is done)
src/rover/guard.py                the three spheres: rescue parts about to drift away
src/rover/skills/                 policies: scripted (catch.py), mpc.py, openloop.py, fake.py
src/rover/perception/             cameras, detector, Kalman tracker, box fit
src/rover/sim/                    scene, physics per world, docks, jolts, knock-outs
src/rover/robots/*.yaml           one file per arm: model, joints, gripper, home pose
tests/test_policies.py            policy × robot × world expectations (pytest)
```

Adding a robot means adding one YAML file in `src/rover/robots/`. Adding a policy means adding a module with
`pick_place` in `src/rover/skills/` and listing it in `POLICIES`.

## What can go wrong

- **macOS viewer:** run the viewer with `mjpython`, not `python`. Live viewing (`watch.py`) with `--perception vision`
  can freeze, because the cameras render off the main thread. Use `mission.py --view` (a replay) or `--video` instead.
- `WARNING: ARB_clip_control unavailable` is harmless.
- The camera-only mode is slower and less precise than `truth`. Expect more FAILs; that is the
  honest result.
- Tests: `ROVER_PERCEPTION=truth MUJOCO_GL=disable pytest -q tests`.

## Assets

See [`assets/README.md`](assets/README.md). The robot models come from MuJoCo Menagerie (each folder keeps its
license). The scene is generated by `src/rover/sim/scene.py` (Apache-2.0).

## Develop

| Do | Command, from this directory |
| --- | --- |
| Publish a version | `viam module build start --version 0.1.0 --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
